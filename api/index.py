"""HTTP API for the FraudGuard web demo (deployed as a Vercel Python function).

The model is trained once per cold start on synthetic transactions that share
the Kaggle schema, using the same imbalance-aware pipeline as the Streamlit
app: split first, then scale and rebalance inside the pipeline on training
rows only, and evaluate on a test split that keeps the real fraud rate.

GET  /api/model                      metrics, curves, test scores, examples
POST /api/train    {balancing, fraud_rate}   retrain with other settings
POST /api/predict  {features: {...}, balancing?}  fraud probability per model
GET  /api/health
"""
from __future__ import annotations

import os
import sys
import threading
import time
from functools import lru_cache

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fraudguard.data import make_synthetic_transactions  # noqa: E402
from fraudguard.pipeline import TrainingConfig, predict_one, train_and_evaluate  # noqa: E402

TARGET = "Class"
ROWS = 20_000
CLASS_SEP = 2.0  # about as separable as the real ULB data (PR AUC around 0.85 to 0.9)
MODELS = ("Logistic Regression", "Random Forest", "K-Nearest Neighbors")
BALANCING = ("undersample", "smote", "none")
FRAUD_RATES = (0.002, 0.005, 0.01, 0.02)
PUBLIC_DIR = os.path.join(os.path.dirname(__file__), "..", "public")

app = Flask(__name__, static_folder=None)
_lock = threading.Lock()


def _downsample_curve(x: np.ndarray, y: np.ndarray, n: int = 120) -> list[list[float]]:
    idx = np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).astype(int))
    return [[round(float(x[i]), 4), round(float(y[i]), 4)] for i in idx]


@lru_cache(maxsize=16)
def trained(balancing: str, fraud_rate: float):
    """Train all models for one setting. Cached per warm function instance."""
    started = time.perf_counter()
    df = make_synthetic_transactions(n_rows=ROWS, fraud_rate=fraud_rate, seed=7, class_sep=CLASS_SEP)
    config = TrainingConfig(balancing=balancing, models=MODELS, random_state=7)
    run = train_and_evaluate(df, TARGET, config)

    # Rebuild the exact test split to expose per-row scores for the threshold slider.
    from sklearn.model_selection import train_test_split

    X, y = df.drop(columns=[TARGET]), df[TARGET].astype(int)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=config.test_size, stratify=y, random_state=config.random_state
    )
    best = run.best()
    scores = best.pipeline.predict_proba(X_test)[:, 1]

    fraud_rows = X_test[y_test == 1].head(6)
    legit_rows = X_test[y_test == 0].sample(6, random_state=1)
    examples = [
        {"label": int(lbl), "features": {k: round(float(v), 4) for k, v in row.items()}}
        for lbl, frame in ((1, fraud_rows), (0, legit_rows))
        for _, row in frame.iterrows()
    ]
    rf = run.results.get("Random Forest")
    importance = (
        [[k, round(float(v), 4)] for k, v in rf.feature_importance.head(10).items()]
        if rf is not None and rf.feature_importance is not None
        else []
    )
    payload = {
        "settings": {"balancing": balancing, "fraud_rate": fraud_rate, "rows": ROWS},
        "test_rows": run.test_rows,
        "test_fraud": run.test_fraud,
        "features": run.features,
        "best": best.name,
        "models": [
            {
                "name": r.name,
                "metrics": {k: round(float(v), 4) for k, v in r.metrics.items()},
                "confusion": r.confusion.tolist(),
                "pr": _downsample_curve(*r.pr),
                "roc": _downsample_curve(*r.roc),
            }
            for r in run.results.values()
        ],
        "test_scores": {
            "y": y_test.astype(int).tolist(),
            "p": [round(float(s), 4) for s in scores],
        },
        "importance": importance,
        "examples": examples,
        "train_seconds": round(time.perf_counter() - started, 2),
    }
    return run, payload


def _settings(data: dict) -> tuple[str, float]:
    balancing = data.get("balancing", "undersample")
    if balancing not in BALANCING:
        raise ValueError(f"balancing must be one of {', '.join(BALANCING)}")
    try:
        fraud_rate = float(data.get("fraud_rate", 0.005))
    except (TypeError, ValueError):
        raise ValueError("fraud_rate must be a number")
    if fraud_rate not in FRAUD_RATES:
        raise ValueError(f"fraud_rate must be one of {', '.join(map(str, FRAUD_RATES))}")
    return balancing, fraud_rate


def _get(balancing: str, fraud_rate: float):
    with _lock:
        return trained(balancing, fraud_rate)


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/model")
def model():
    try:
        balancing, fraud_rate = _settings(request.args)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(_get(balancing, fraud_rate)[1])


@app.post("/api/train")
def train():
    try:
        balancing, fraud_rate = _settings(request.get_json(silent=True) or {})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(_get(balancing, fraud_rate)[1])


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        balancing, fraud_rate = _settings(data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    run, _ = _get(balancing, fraud_rate)
    raw = data.get("features")
    if not isinstance(raw, dict):
        return jsonify({"error": "features must be an object of feature name to number"}), 400
    missing = [f for f in run.features if f not in raw]
    if missing:
        return jsonify({"error": f"Missing features: {', '.join(missing[:5])}"}), 400
    try:
        row = {f: float(raw[f]) for f in run.features}
    except (TypeError, ValueError):
        return jsonify({"error": "Every feature must be a number"}), 400
    if not all(np.isfinite(v) for v in row.values()):
        return jsonify({"error": "Every feature must be a finite number"}), 400
    return jsonify({
        "probabilities": {
            name: round(predict_one(result, row, run.features), 4)
            for name, result in run.results.items()
        }
    })


@app.errorhandler(500)
def server_error(_):
    return jsonify({"error": "Something went wrong on the server."}), 500


# Local development only: on Vercel, public/ is served by the CDN.
@app.get("/")
def index():
    return send_from_directory(PUBLIC_DIR, "index.html")


@app.get("/<path:name>")
def static_files(name):
    return send_from_directory(PUBLIC_DIR, name)


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", "5174")))

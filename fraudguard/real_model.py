"""The model trained on the real Kaggle transactions by scripts/train_real.py.

Only the test results, a few example rows and the fitted model are stored here.
The 150 MB dataset itself is not in the repository.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import xgboost as xgb

REAL_DIR = Path(__file__).parent / "real"


@lru_cache(maxsize=1)
def results() -> dict:
    return json.loads((REAL_DIR / "results.json").read_text())


@lru_cache(maxsize=1)
def _model() -> tuple[xgb.Booster, np.ndarray, np.ndarray]:
    booster = xgb.Booster()
    booster.load_model(REAL_DIR / "model.json")
    scaler = json.loads((REAL_DIR / "scaler.json").read_text())
    return booster, np.array(scaler["mean"]), np.array(scaler["scale"])


def predict(row: dict[str, float]) -> float:
    """Fraud probability for one transaction with the features V1..V28 and Amount."""
    booster, mean, scale = _model()
    features = results()["features"]
    x = (np.array([[row[f] for f in features]]) - mean) / scale
    return float(booster.predict(xgb.DMatrix(x, feature_names=booster.feature_names))[0])


@lru_cache(maxsize=1)
def payload() -> dict:
    """The stored results in the shape the web demo draws."""
    r = results()
    best = next(m for m in r["models"] if m["name"] == r["best"])
    return {
        "settings": {
            "data": "real",
            "rows": r["dataset"]["rows"],
            "fraud_rate": r["test_fraud"] / r["test_rows"],
            "threshold": best["threshold"],
        },
        "test_rows": r["test_rows"],
        "test_fraud": r["test_fraud"],
        "features": r["features"],
        "best": r["best"],
        "models": [
            {
                "name": m["name"],
                "balancing": m["balancing"],
                "metrics": {
                    "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                    "PR AUC": m["pr_auc"], "ROC AUC": m["roc_auc"],
                },
                "pr": m["pr"],
            }
            for m in r["models"]
        ],
        "test_scores": r["test_scores"],
        "importance": r["importance"],
        "importance_model": r["best"],
        "examples": r["examples"],
    }

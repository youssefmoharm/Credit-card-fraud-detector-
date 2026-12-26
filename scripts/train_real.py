"""Train and test on the real ULB/Kaggle credit card dataset (284,807 transactions).

    python scripts/train_real.py path/to/creditcard.csv

Protocol, in this order:
1. Drop Time (seconds since the first row, meaningless for a new transaction) and
   every repeated row, so no test row has an identical twin in training.
2. Hold out a stratified 20% as the test set. Nothing below looks at it until step 5.
3. On the other 80%, compare 4 models x 3 balancing methods by 3-fold cross-validated
   PR AUC, and keep the best balancing for each model.
4. Pick each model's decision threshold as the one with the best F1 on the
   cross-validation predictions.
5. Refit on the full 80% and score the test set once.

Extra checks: bootstrap intervals, a split by time (train on the past, test on the
future), and the original project's mistake (undersampling before the split).

Writes fraudguard/real/results.json and fraudguard/real/model.json, which the web demo serves.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fraudguard.pipeline import MODEL_NAMES, TrainingConfig, build_pipeline, pr_points  # noqa: E402

SEED = 42
OUT = ROOT / "fraudguard" / "real"
KAGGLE_ROWS, KAGGLE_FRAUD = 284_807, 492


def pipeline(name: str, balancing: str):
    pipe = build_pipeline(name, TrainingConfig(balancing=balancing, random_state=SEED))
    if name == "Random Forest":
        pipe.set_params(model__n_estimators=100)  # 200 trees double the time for the same score
    return pipe


def best_f1_threshold(y, p) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(np.clip(round(float(thresholds[int(np.argmax(f1[:-1]))]), 2), 0.01, 0.99))  # the demo slider's step


def at_threshold(y, p, t: float) -> dict:
    flag = p >= t
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn = int((y == 1).sum()) - tp
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return {"threshold": t, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def scores(y, p) -> dict:
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p))}


def bootstrap(y, p, t: float, n: int = 1000) -> dict:
    """95% intervals, resampling fraud and legitimate test rows separately."""
    rng = np.random.default_rng(SEED)
    fraud, legit = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rows = []
    for _ in range(n):
        idx = np.r_[rng.choice(fraud, len(fraud)), rng.choice(legit, len(legit))]
        m = at_threshold(y[idx], p[idx], t)
        rows.append((m["precision"], m["recall"], average_precision_score(y[idx], p[idx])))
    lo, hi = np.percentile(rows, [2.5, 97.5], axis=0)
    return {k: [float(a), float(b)] for k, a, b in zip(("precision", "recall", "pr_auc"), lo, hi)}


def original_mistake(X, y) -> dict:
    """Undersample everything, then split: the test set is half fraud and precision looks great."""
    rng = np.random.default_rng(SEED)
    fraud = np.flatnonzero(y == 1)
    keep = np.r_[fraud, rng.choice(np.flatnonzero(y == 0), len(fraud), replace=False)]
    a, b = train_test_split(keep, test_size=0.2, stratify=y[keep], random_state=SEED)
    pipe = pipeline("Random Forest", "none").fit(X.iloc[a], y[a])
    rest = np.r_[b, np.setdiff1d(np.arange(len(y)), keep)]  # the same test fraud among all unused real rows
    # Weight the legitimate rows so the fraud rate equals the real one.
    out = {"balanced_rows": len(b)}
    pred = pipe.predict(X.iloc[b])
    out["balanced_precision"], out["recall"] = float(precision_score(y[b], pred)), float(recall_score(y[b], pred))
    pred = pipe.predict(X.iloc[rest])
    tp = int((pred[y[rest] == 1]).sum())
    fp_rate = float(pred[y[rest] == 0].mean())
    legit_at_real_rate = int(y[b].sum()) * (1 - y.mean()) / y.mean()
    out["false_positive_rate"] = fp_rate
    out["real_rate_precision"] = tp / (tp + fp_rate * legit_at_real_rate)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    raw = pd.read_csv(ap.parse_args().csv)
    if len(raw) != KAGGLE_ROWS or raw["Class"].sum() != KAGGLE_FRAUD:
        sys.exit(f"Expected the Kaggle file with {KAGGLE_ROWS:,} rows and {KAGGLE_FRAUD} frauds, got {len(raw):,} rows")
    OUT.mkdir(exist_ok=True)

    df = raw.drop_duplicates([c for c in raw if c != "Time"]).reset_index(drop=True)
    X, y, when = df.drop(columns=["Time", "Class"]), df["Class"].to_numpy(), df["Time"].to_numpy()
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    Xtr, ytr, Xte, yte = X.iloc[train], y[train], X.iloc[test], y[test]
    print(f"{len(y):,} rows, {y.sum()} fraud; train {len(ytr):,}/{ytr.sum()}, test {len(yte):,}/{yte.sum()}", flush=True)

    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xtr, ytr))
    cv, chosen = [], {}
    for name in MODEL_NAMES:
        for balancing in ("none", "undersample", "smote"):
            t0, oof = time.time(), np.zeros(len(ytr))
            for a, b in folds:
                oof[b] = pipeline(name, balancing).fit(Xtr.iloc[a], ytr[a]).predict_proba(Xtr.iloc[b])[:, 1]
            per_fold = [average_precision_score(ytr[b], oof[b]) for _, b in folds]
            row = {"model": name, "balancing": balancing, "pr_auc": float(np.mean(per_fold)), "sd": float(np.std(per_fold))}
            cv.append(row)
            print(f"CV {name:20s} {balancing:12s} {row['pr_auc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if name not in chosen or row["pr_auc"] > chosen[name]["pr_auc"]:
                chosen[name] = {**row, "threshold": best_f1_threshold(ytr, oof)}
    best = max(chosen, key=lambda n: chosen[n]["pr_auc"])

    models, fitted, test_p = [], {}, {}
    for name, pick in chosen.items():
        fitted[name] = pipeline(name, pick["balancing"]).fit(Xtr, ytr)
        p = test_p[name] = fitted[name].predict_proba(Xte)[:, 1]
        precision, recall, _ = precision_recall_curve(yte, p)
        models.append({
            "name": name, "balancing": pick["balancing"], "cv_pr_auc": pick["pr_auc"],
            **scores(yte, p), **at_threshold(yte, p, pick["threshold"]), "pr": pr_points(recall, precision),
        })
        print("TEST", {k: v for k, v in models[-1].items() if k != "pr"}, flush=True)

    # Past to future: same model and threshold, trained on the first 80% of the two days.
    order = np.argsort(when, kind="stable")
    past, future = order[: int(len(order) * 0.8)], order[int(len(order) * 0.8):]
    p = pipeline(best, chosen[best]["balancing"]).fit(X.iloc[past], y[past]).predict_proba(X.iloc[future])[:, 1]
    by_time = {"rows": len(future), "fraud": int(y[future].sum()), **scores(y[future], p),
               **at_threshold(y[future], p, chosen[best]["threshold"])}

    p = test_p[best]
    pipe = fitted[best]
    importance = pd.Series(pipe.named_steps["model"].feature_importances_, index=X.columns).sort_values(ascending=False)
    fraud_rows, legit_rows = np.flatnonzero(yte == 1)[:6], np.flatnonzero(yte == 0)[:6]
    results = {
        "dataset": {"rows": len(raw), "fraud": int(raw["Class"].sum()), "used_rows": len(y), "used_fraud": int(y.sum()),
                    "source": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"},
        "train_rows": len(ytr), "test_rows": len(yte), "test_fraud": int(yte.sum()),
        "features": list(X.columns), "best": best, "cv": cv, "models": models,
        "interval_95": bootstrap(yte, p, chosen[best]["threshold"]),
        "time_split": by_time, "original_mistake": original_mistake(X, y),
        "importance": [[k, round(float(v), 4)] for k, v in importance.head(10).items()],
        "examples": [{"label": int(yte[i]), "features": {k: float(v) for k, v in Xte.iloc[i].items()}}
                     for i in (*fraud_rows, *legit_rows)],
        "test_scores": {"y": yte.tolist(), "p": [round(float(v), 4) for v in p]},
    }
    print(json.dumps({k: results[k] for k in ("interval_95", "time_split", "original_mistake")}, indent=1))
    (OUT / "results.json").write_text(json.dumps(results, separators=(",", ":")))
    if best == "XGBoost":
        scaler = pipe.named_steps["scale"]
        pipe.named_steps["model"].save_model(OUT / "model.json")
        (OUT / "scaler.json").write_text(json.dumps({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}))


if __name__ == "__main__":
    main()

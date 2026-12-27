"""Training and evaluation.

The key rule: the test set is split off FIRST and keeps the real class ratio.
Resampling (undersampling or SMOTE) and scaling are fitted on the training
split only, inside an imblearn Pipeline, so nothing about the test rows leaks
into training and the reported metrics reflect real-world imbalance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

Balancing = Literal["none", "undersample", "smote"]
MODEL_NAMES = ("Logistic Regression", "Random Forest", "K-Nearest Neighbors", "XGBoost")


@dataclass
class TrainingConfig:
    test_size: float = 0.2
    balancing: Balancing = "undersample"
    models: tuple[str, ...] = MODEL_NAMES
    random_state: int = 42


@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
    metrics: dict[str, float]
    confusion: np.ndarray
    report: dict
    roc: tuple[np.ndarray, np.ndarray]
    pr: tuple[np.ndarray, np.ndarray]
    feature_importance: pd.Series | None = None


@dataclass
class TrainingRun:
    config: TrainingConfig
    features: list[str]
    test_rows: int
    test_fraud: int
    results: dict[str, ModelResult] = field(default_factory=dict)

    def summary(self) -> pd.DataFrame:
        rows = [{"Model": r.name, **r.metrics} for r in self.results.values()]
        return pd.DataFrame(rows).sort_values("PR AUC", ascending=False).reset_index(drop=True)

    def best(self) -> ModelResult:
        return max(self.results.values(), key=lambda r: r.metrics["PR AUC"])


def _estimator(name: str, random_state: int):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, random_state=random_state)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=random_state)
    if name == "K-Nearest Neighbors":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=random_state
        )
    raise ValueError(f"Unknown model: {name}")


def _sampler(balancing: Balancing, random_state: int):
    if balancing == "undersample":
        return RandomUnderSampler(random_state=random_state)
    if balancing == "smote":
        return SMOTE(random_state=random_state)
    return "passthrough"


def build_pipeline(name: str, config: TrainingConfig) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("balance", _sampler(config.balancing, config.random_state)),
            ("model", _estimator(name, config.random_state)),
        ]
    )


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    return {
        "metrics": {
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
            "PR AUC": average_precision_score(y_test, y_prob),
            "ROC AUC": roc_auc_score(y_test, y_prob),
        },
        "confusion": confusion_matrix(y_test, y_pred, labels=[0, 1]),
        "report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
        "roc": (fpr, tpr),
        "pr": (recall, precision),
    }


def train_and_evaluate(df: pd.DataFrame, target: str, config: TrainingConfig | None = None) -> TrainingRun:
    config = config or TrainingConfig()
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, stratify=y, random_state=config.random_state
    )
    run = TrainingRun(config=config, features=list(X.columns), test_rows=len(y_test), test_fraud=int(y_test.sum()))
    for name in config.models:
        pipe = build_pipeline(name, config).fit(X_train, y_train)
        out = evaluate(pipe, X_test, y_test)
        model = pipe.named_steps["model"]
        importance = (
            pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
            if hasattr(model, "feature_importances_")
            else None
        )
        run.results[name] = ModelResult(name=name, pipeline=pipe, feature_importance=importance, **out)
    return run


def pr_points(recall: np.ndarray, precision: np.ndarray) -> list[list[float]]:
    """The precision-recall curve without its redundant points, for plotting.

    Most thresholds sit at near-zero precision, so taking every n-th point would cut
    straight through the interesting part. Keep the ends of each recall step instead.
    """
    points = []
    for r in np.unique(recall)[::-1]:
        at = precision[recall == r]
        points += [[round(float(r), 4), round(float(v), 4)] for v in dict.fromkeys((at.min(), at.max()))]
    return points


def predict_one(result: ModelResult, row: dict[str, float], features: list[str]) -> float:
    """Fraud probability for a single transaction."""
    frame = pd.DataFrame([[row[f] for f in features]], columns=features)
    return float(result.pipeline.predict_proba(frame)[0, 1])

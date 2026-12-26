import numpy as np
import pytest

from fraudguard.data import make_synthetic_transactions
from fraudguard.pipeline import MODEL_NAMES, TrainingConfig, pr_points, predict_one, train_and_evaluate


@pytest.fixture(scope="module")
def data():
    return make_synthetic_transactions(n_rows=8000, fraud_rate=0.01, seed=7)


@pytest.fixture(scope="module")
def run(data):
    return train_and_evaluate(data, "Class", TrainingConfig(test_size=0.25))


def test_test_set_keeps_real_class_ratio(run, data):
    # Regression: the old app undersampled before splitting, so it tested on a 50/50 set.
    assert run.test_rows == pytest.approx(len(data) * 0.25, abs=1)
    assert run.test_fraud / run.test_rows == pytest.approx(data["Class"].mean(), rel=0.1)


def test_all_models_trained_with_sane_metrics(run):
    assert set(run.results) == set(MODEL_NAMES)
    for res in run.results.values():
        for value in res.metrics.values():
            assert 0.0 <= value <= 1.0
        assert res.confusion.sum() == run.test_rows


def test_models_beat_no_skill_baseline(run):
    base_rate = run.test_fraud / run.test_rows
    assert run.best().metrics["PR AUC"] > 5 * base_rate
    assert run.best().metrics["ROC AUC"] > 0.75


def test_feature_importance_only_for_tree_models(run):
    # Regression: the old plot checked hasattr(dict, ...) and never showed importances.
    assert run.results["Random Forest"].feature_importance is not None
    assert run.results["Logistic Regression"].feature_importance is None


def test_summary_sorted_by_pr_auc(run):
    pr = run.summary()["PR AUC"].tolist()
    assert pr == sorted(pr, reverse=True)


@pytest.mark.parametrize("balancing", ["none", "smote"])
def test_other_balancing_modes(data, balancing):
    run = train_and_evaluate(data, "Class", TrainingConfig(balancing=balancing, models=("Logistic Regression",)))
    assert run.results["Logistic Regression"].metrics["ROC AUC"] > 0.7


def test_balancing_only_touches_training_rows(data):
    run = train_and_evaluate(data, "Class", TrainingConfig(models=("Logistic Regression",)))
    pipe = run.results["Logistic Regression"].pipeline
    # The fitted scaler saw only the training split, never the test rows.
    assert pipe.named_steps["scale"].n_samples_seen_ == len(data) - run.test_rows


def test_predict_one(run, data):
    features = run.features
    row = data[data["Class"] == 1].iloc[0][features].to_dict()
    prob = predict_one(run.best(), row, features)
    assert 0.0 <= prob <= 1.0
    assert np.isfinite(prob)


def test_pr_points_keep_the_shape_of_the_curve(run):
    recall, precision = run.best().pr
    points = pr_points(recall, precision)
    assert {r for r, _ in points} == {round(float(r), 4) for r in recall}
    assert len(points) <= 2 * (run.test_fraud + 1)

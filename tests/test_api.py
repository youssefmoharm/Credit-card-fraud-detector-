import pytest

from api.index import app
from fraudguard.pipeline import MODEL_NAMES
from fraudguard.real_model import results


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture(scope="module")
def model(client):
    res = client.get("/api/model?data=synthetic")
    assert res.status_code == 200
    return res.get_json()


def test_health(client):
    assert client.get("/api/health").get_json() == {"status": "ok"}


def test_model_payload(model):
    names = {m["name"] for m in model["models"]}
    assert names == set(MODEL_NAMES)
    assert model["best"] in names
    assert len(model["test_scores"]["y"]) == len(model["test_scores"]["p"]) == model["test_rows"]
    assert sum(model["test_scores"]["y"]) == model["test_fraud"] > 0
    for m in model["models"]:
        assert 0 <= m["metrics"]["PR AUC"] <= 1
        assert len(m["pr"]) > 2
    # The demo data should be learnable: well above the no-skill baseline.
    best = next(m for m in model["models"] if m["name"] == model["best"])
    assert best["metrics"]["PR AUC"] > 10 * model["settings"]["fraud_rate"]


def test_examples_include_both_classes(model):
    labels = {e["label"] for e in model["examples"]}
    assert labels == {0, 1}
    assert set(model["examples"][0]["features"]) == set(model["features"])


def test_predict_returns_probabilities(client, model):
    fraud = next(e for e in model["examples"] if e["label"] == 1)
    res = client.post("/api/predict", json={"data": "synthetic", "features": fraud["features"]})
    assert res.status_code == 200
    probs = res.get_json()["probabilities"]
    assert set(probs) == {m["name"] for m in model["models"]}
    assert all(0 <= p <= 1 for p in probs.values())


def test_predict_validation(client, model):
    feats = dict(model["examples"][0]["features"])
    assert client.post("/api/predict", json={"data": "synthetic"}).status_code == 400
    feats.pop("Amount")
    assert client.post("/api/predict", json={"data": "synthetic", "features": feats}).status_code == 400
    bad = dict(model["examples"][0]["features"], Amount="lots")
    assert client.post("/api/predict", json={"data": "synthetic", "features": bad}).status_code == 400


def test_settings_validation(client):
    assert client.get("/api/model?balancing=magic").status_code == 400
    assert client.get("/api/model?fraud_rate=0.3").status_code == 400
    assert client.post("/api/train", json={"balancing": "none", "fraud_rate": 0.02}).status_code == 200
    assert client.get("/api/model?data=magic").status_code == 400


@pytest.fixture(scope="module")
def real(client):
    return client.get("/api/model").get_json()


def test_real_results_are_the_default(real):
    assert real["settings"]["data"] == "real"
    assert real["settings"]["rows"] == 284_807
    assert {m["name"] for m in real["models"]} == set(MODEL_NAMES)
    assert sum(real["test_scores"]["y"]) == real["test_fraud"]
    assert len(real["test_scores"]["y"]) == len(real["test_scores"]["p"]) == real["test_rows"]


def test_real_metrics_match_the_stored_scores(real):
    # The table must agree with what the threshold slider counts from the same scores.
    best = next(m for m in real["models"] if m["name"] == real["best"])
    t = real["settings"]["threshold"]
    pairs = list(zip(real["test_scores"]["y"], real["test_scores"]["p"]))
    tp = sum(1 for y, p in pairs if y and p >= t)
    fp = sum(1 for y, p in pairs if not y and p >= t)
    assert best["metrics"]["Recall"] == pytest.approx(tp / real["test_fraud"])
    assert best["metrics"]["Precision"] == pytest.approx(tp / (tp + fp))


def test_best_model_was_chosen_by_cross_validation():
    r = results()
    assert r["best"] == max(r["cv"], key=lambda row: row["pr_auc"])["model"]


def test_real_predict_reproduces_the_test_scores(client, real):
    y, p = real["test_scores"]["y"], real["test_scores"]["p"]
    fraud = [e for e in real["examples"] if e["label"] == 1]
    rows = [i for i, label in enumerate(y) if label == 1][: len(fraud)]
    for example, i in zip(fraud, rows):
        res = client.post("/api/predict", json={"features": example["features"]})
        assert res.status_code == 200
        assert res.get_json()["probabilities"][real["best"]] == pytest.approx(p[i], abs=2e-4)
    assert client.post("/api/predict", json={}).status_code == 400

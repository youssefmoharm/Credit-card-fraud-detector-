import pytest

from api.index import app


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture(scope="module")
def model(client):
    res = client.get("/api/model")
    assert res.status_code == 200
    return res.get_json()


def test_health(client):
    assert client.get("/api/health").get_json() == {"status": "ok"}


def test_model_payload(model):
    names = {m["name"] for m in model["models"]}
    assert names == {"Logistic Regression", "Random Forest", "K-Nearest Neighbors"}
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
    res = client.post("/api/predict", json={"features": fraud["features"]})
    assert res.status_code == 200
    probs = res.get_json()["probabilities"]
    assert set(probs) == {m["name"] for m in model["models"]}
    assert all(0 <= p <= 1 for p in probs.values())


def test_predict_validation(client, model):
    feats = dict(model["examples"][0]["features"])
    assert client.post("/api/predict", json={}).status_code == 400
    feats.pop("Amount")
    assert client.post("/api/predict", json={"features": feats}).status_code == 400
    bad = dict(model["examples"][0]["features"], Amount="lots")
    assert client.post("/api/predict", json={"features": bad}).status_code == 400


def test_settings_validation(client):
    assert client.get("/api/model?balancing=magic").status_code == 400
    assert client.get("/api/model?fraud_rate=0.3").status_code == 400
    assert client.post("/api/train", json={"balancing": "none", "fraud_rate": 0.02}).status_code == 200

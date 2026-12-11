import pandas as pd
import pytest
from fastapi.testclient import TestClient
from app import main
from app.model import train
from app.synthetic import make_synthetic

GOOD = {"age": 70, "avg_systolic_bp": 160, "avg_diastolic_bp": 95, "bmi": 27.0, "current_smoker": 1,
        "alcohol_current": 0, "hist_hypertension": 1, "hist_diabetes": 1, "sex": "Men"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("m") / "model.joblib")
    train(make_synthetic(2000), path)
    main._model = None
    import os
    os.environ["MODEL_PATH"] = path
    return TestClient(main.app)


def test_predict_returns_probability(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200 and 0 <= r.json()["risk_score"] <= 1


def test_higher_risk_profile_scores_higher(client):
    low = dict(GOOD, age=25, avg_systolic_bp=110, avg_diastolic_bp=70, current_smoker=0,
               hist_hypertension=0, hist_diabetes=0)
    assert client.post("/predict", json=GOOD).json()["risk_score"] > client.post("/predict", json=low).json()["risk_score"]


def test_validation_rejects_bad_input(client):
    assert client.post("/predict", json=dict(GOOD, age=5)).status_code == 422
    assert client.post("/predict", json=dict(GOOD, sex="X")).status_code == 422


def test_training_metrics_reasonable():
    m = train(make_synthetic(2000))
    assert m["roc_auc"] > 0.6 and m["n_test"] == 400

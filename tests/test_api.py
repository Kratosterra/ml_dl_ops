import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api
from src.train import save_model


@pytest.fixture
def client(fitted_pipeline, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    save_model(fitted_pipeline, path)
    monkeypatch.setattr(api, "MODEL_PATH", path)
    with TestClient(api.app) as test_client:
        yield test_client


@pytest.fixture
def listing():
    return {
        "accommodates": 2,
        "bedrooms": 1,
        "bathrooms": 1,
        "neighbourhood_cleansed": "Haringey",
        "room_type": "Private room",
    }


@pytest.mark.parametrize("overrides", [
    {},
    {"bedrooms": None, "bathrooms": None, "neighbourhood_cleansed": "Havering"},
], ids=["known-listing", "missing-values-and-new-area"])
def test_predict_matches_pipeline(client, fitted_pipeline, listing, overrides):
    payload = {**listing, **overrides}
    expected = fitted_pipeline.predict(pd.DataFrame([payload]))[0]
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"prediction": pytest.approx(expected)}


@pytest.mark.parametrize(("field", "value"), [("accommodates", 0), ("price", 100)])
def test_predict_rejects_invalid_input(client, listing, field, value):
    response = client.post("/predict", json={**listing, field: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]

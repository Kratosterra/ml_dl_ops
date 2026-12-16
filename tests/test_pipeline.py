import pickle

import numpy as np
import pandas as pd
import pytest

from src.train import save_model


@pytest.fixture
def listings():
    return pd.DataFrame({
        "accommodates": [1, 2, 4],
        "bedrooms": [0, "unknown", None],
        "bathrooms": [0, np.inf, 1.5],
        "neighbourhood_cleansed": ["Havering", "Camden", "Haringey"],
        "room_type": ["Private room", "Entire home/apt", "New room type"],
    })


def test_preprocessing_and_predictions(fitted_pipeline, listings):
    cleaned = listings.assign(bedrooms=[0, 2, 2], bathrooms=[0, 1.5, 1.5])
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(listings)
    np.testing.assert_allclose(transformed, preprocessor.transform(cleaned))
    assert np.isfinite(transformed).all()

    prices = fitted_pipeline.predict(listings)
    assert prices.shape == (len(listings),)
    assert np.isfinite(prices).all()
    assert (prices > 0).all()


def test_predictions_survive_serialization(fitted_pipeline, listings, tmp_path):
    expected = fitted_pipeline.predict(listings)
    path = tmp_path / "model.pkl"
    save_model(fitted_pipeline, path)
    with path.open("rb") as file:
        restored = pickle.load(file)
    np.testing.assert_array_equal(restored.predict(listings), expected)

import pandas as pd
import pytest

from src.train import build_pipeline


@pytest.fixture
def fitted_pipeline():
    features = pd.DataFrame({
        "accommodates": [3, 4, 5],
        "bedrooms": [1, 2, 3],
        "bathrooms": [1, 1.5, 2],
        "neighbourhood_cleansed": ["Haringey", "Haringey", "Camden"],
        "room_type": ["Private room", "Entire home/apt", "Entire home/apt"],
    })
    return build_pipeline().fit(features, [50, 100, 200])

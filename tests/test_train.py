from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.train import read_listings, split_by_snapshot, train


def test_read_listings_from_s3_stream(monkeypatch):
    body = BytesIO(
        b"listing_id,snapshot_date,price\n"
        b"00123,2026-03-21,100.50\n"
        b"00456,2026-06-19,200.00\n"
    )
    s3 = Mock()
    s3.get_object.return_value = {"Body": body}
    client = Mock(return_value=s3)
    monkeypatch.setattr("src.train.boto3.client", client)
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://s3.example.test")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "data/listings.csv")

    data = read_listings()

    client.assert_called_once_with("s3", endpoint_url="https://s3.example.test")
    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="data/listings.csv")
    assert body.closed
    assert data["listing_id"].tolist() == ["00123", "00456"]
    assert data["price"].tolist() == [100.5, 200.0]


@pytest.fixture
def snapshots():
    return pd.DataFrame({
        "listing_id": ["a", "a", "a", "b", "c"],
        "snapshot_date": ["2026-09-17", "2026-03-21", "2026-06-19", "2025-03-21", "2026-03-01"],
        "price": ["300", "100", "200", "999", "120"],
    })


def test_selects_month_and_year_even_for_repeated_listings(snapshots):
    training, validation, test = split_by_snapshot(snapshots)
    assert training["price"].tolist() == [100, 120]
    assert validation["price"].tolist() == [200]
    assert test["price"].tolist() == [300]


def test_removes_only_full_duplicates_before_selecting_features(snapshots):
    data = snapshots.assign(beds=1)
    changed = data.iloc[[1]].assign(beds=2)
    copies = pd.concat([data, data, changed], ignore_index=True)
    training, validation, test = split_by_snapshot(copies)
    assert training["beds"].tolist() == [1, 1, 2]
    assert validation["price"].tolist() == [200]
    assert test["price"].tolist() == [300]


def test_excludes_missing_id_and_invalid_prices(snapshots):
    invalid = pd.DataFrame({
        "listing_id": [None, "b", "c", "d", "e", "f"],
        "snapshot_date": "2026-03-21",
        "price": ["150", "nan", "bad", "0", "-1", "inf"],
    })
    training, _, _ = split_by_snapshot(pd.concat([snapshots, invalid], ignore_index=True))
    assert training["price"].tolist() == [100, 120]


@pytest.mark.parametrize("month", ["2026-03", "2026-06", "2026-09"])
def test_requires_usable_rows_in_each_snapshot(snapshots, month):
    snapshots.loc[snapshots["snapshot_date"].str.startswith(month), "price"] = "0"
    with pytest.raises(ValueError, match=month):
        split_by_snapshot(snapshots)


def test_fit_uses_only_march(snapshots):
    data = snapshots.assign(
        accommodates=2, bedrooms=1, bathrooms=1,
        neighbourhood_cleansed="Haringey", room_type="Private room",
    )
    data.loc[0, "room_type"] = "Entire home/apt"
    pipeline = train(data)
    # При одинаковых признаках Ridge на логарифме цены даёт среднее геометрическое.
    predicted = pipeline.predict(data[pipeline.feature_names_in_])
    np.testing.assert_allclose(predicted, np.sqrt(100 * 120))
    encoder = pipeline.named_steps["preprocessor"].named_transformers_["category"][-1]
    assert encoder.categories_[1].tolist() == ["Private room"]

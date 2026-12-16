import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.train import build_pipeline, save_model, split_by_snapshot, train


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.listings = pd.DataFrame({
            "listing_id": ["a", "a", "a", "b", "c"],
            "snapshot_date": ["2026-09-17", "2026-03-21", "2026-06-19", "2025-03-21", "2026-03-01"],
            "price": ["300", "100", "200", "999", "120"],
        })

    def test_selects_month_and_year_even_for_repeated_listings(self):
        training, validation, test = split_by_snapshot(self.listings)
        self.assertEqual(training["price"].tolist(), [100, 120])
        self.assertEqual(validation["price"].tolist(), [200])
        self.assertEqual(test["price"].tolist(), [300])

    def test_removes_only_full_duplicates_before_selecting_features(self):
        data = self.listings.assign(beds=1)
        changed = data.iloc[[1]].assign(beds=2)
        copies = pd.concat([data, data, changed], ignore_index=True)
        training, validation, test = split_by_snapshot(copies)
        self.assertEqual(training["beds"].tolist(), [1, 1, 2])
        self.assertEqual(validation["price"].tolist(), [200])
        self.assertEqual(test["price"].tolist(), [300])

    def test_requires_usable_rows_in_each_snapshot(self):
        for month in ("2026-03", "2026-06", "2026-09"):
            with self.subTest(month=month):
                data = self.listings.copy()
                data.loc[data["snapshot_date"].str.startswith(month), "price"] = "0"
                with self.assertRaisesRegex(ValueError, month):
                    split_by_snapshot(data)

    def test_fit_uses_only_march(self):
        data = self.listings.assign(
            accommodates=2, bedrooms=1, bathrooms=1,
            neighbourhood_cleansed="Haringey", room_type="Private room",
        )
        data.loc[0, "room_type"] = "Entire home/apt"
        pipeline = train(data)
        predicted = pipeline.predict(data[pipeline.feature_names_in_])
        np.testing.assert_allclose(predicted, np.sqrt(100 * 120))
        encoder = pipeline.named_steps["preprocessor"].named_transformers_["category"][-1]
        self.assertEqual(encoder.categories_[1].tolist(), ["Private room"])

    def test_positive_prices_survive_serialization(self):
        X = pd.DataFrame({
            "accommodates": [3, 4, 5],
            "bedrooms": 1,
            "bathrooms": 1,
            "neighbourhood_cleansed": "Haringey",
            "room_type": "Private room",
        })
        pipeline = build_pipeline().fit(X, [50, 100, 200])
        small_room = X.iloc[[0]].assign(
            accommodates=1, bedrooms=0, bathrooms=0, neighbourhood_cleansed="Havering",
        )
        prices = pipeline.predict(small_room)
        self.assertTrue(np.isfinite(prices).all() and (prices > 0).all())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pkl"
            save_model(pipeline, path)
            restored = pickle.loads(path.read_bytes())
            np.testing.assert_array_equal(restored.predict(small_room), prices)

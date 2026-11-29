import os
import pickle
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


NUMERIC_FEATURES = ["accommodates", "bedrooms", "bathrooms"]
CATEGORY_FEATURES = ["neighbourhood_cleansed", "room_type"]


def read_listings() -> pd.DataFrame:
    s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT_URL"])
    response = s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    with closing(response["Body"]) as body:
        return pd.read_csv(body, dtype={"listing_id": "string"})


def build_pipeline() -> Pipeline:
    numeric = make_pipeline(
        FunctionTransformer(pd.DataFrame.apply, kw_args={"func": pd.to_numeric, "errors": "coerce"}),
        FunctionTransformer(pd.DataFrame.replace, kw_args={"to_replace": [np.inf, -np.inf], "value": np.nan}),
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="__missing__"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("category", categorical, CATEGORY_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", Ridge(alpha=1.0, solver="lsqr")),
    ])


def train(listings: pd.DataFrame) -> Pipeline:
    price = pd.to_numeric(listings["price"], errors="coerce")
    valid = listings["listing_id"].notna() & np.isfinite(price) & price.gt(0)
    X = listings.loc[valid, NUMERIC_FEATURES + CATEGORY_FEATURES]
    y = price.loc[valid]
    listing_ids = listings.loc[valid, "listing_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=listing_ids))
    pipeline = build_pipeline()
    pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
    predictions = pipeline.predict(X.iloc[test_idx])
    mae = mean_absolute_error(y.iloc[test_idx], predictions)
    print(f"Train: {len(train_idx):,} строк. Test: {len(test_idx):,} строк.")
    print(f"MAE на test: {mae:.2f} ед. цены за ночь.")
    return pipeline


def save_model(pipeline: Pipeline, path: Path) -> None:
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            pickle.dump(pipeline, temporary, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    model = train(read_listings())
    model_path = Path("/models/model.pkl")
    save_model(model, model_path)
    print(f"Модель сохранена: {model_path}")

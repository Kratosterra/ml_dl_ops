import os
import pickle
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


NUMERIC_FEATURES = ["accommodates", "bedrooms", "bathrooms"]
CATEGORY_FEATURES = ["neighbourhood_cleansed", "room_type"]


def read_listings() -> pd.DataFrame:
    s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT_URL"])
    response = s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    with closing(response["Body"]) as body:
        return pd.read_csv(body, dtype={"listing_id": "string"})


def split_by_snapshot(listings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Вернуть train, validation и test по месяцу снимка Inside Airbnb London."""
    # Сравниваем все исходные поля, включая дату, до преобразования цены и признаков.
    listings = listings.drop_duplicates()
    price = pd.to_numeric(listings["price"], errors="coerce")
    valid = listings["listing_id"].notna() & np.isfinite(price) & price.gt(0)
    data = listings.loc[valid].copy()
    data["price"] = price.loc[valid]
    months = pd.to_datetime(data["snapshot_date"], errors="raise").dt.to_period("M")

    def snapshot(month: str) -> pd.DataFrame:
        rows = data.loc[months == month]
        if rows.empty:
            raise ValueError(f"Нет пригодных строк для снимка {month}")
        return rows

    return snapshot("2026-03"), snapshot("2026-06"), snapshot("2026-09")


def build_regressor() -> TransformedTargetRegressor:
    """Обучать Ridge на логарифме цены и возвращать прогноз в GBP за ночь."""
    return TransformedTargetRegressor(
        regressor=Ridge(alpha=1.0, solver="lsqr"),
        func=np.log,
        inverse_func=np.exp,
    )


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
        ("regressor", build_regressor()),
    ])


def train(listings: pd.DataFrame) -> Pipeline:
    training, validation, test = split_by_snapshot(listings)
    features = NUMERIC_FEATURES + CATEGORY_FEATURES
    print(f"Train: {len(training):,} строк. Validation: {len(validation):,} строк. Test: {len(test):,} строк.")
    pipeline = build_pipeline()
    pipeline.fit(training[features], training["price"])
    for name, sample in [("validation", validation), ("test", test)]:
        predictions = pipeline.predict(sample[features])
        mae = mean_absolute_error(sample["price"], predictions)
        print(f"MAE на {name}: {mae:.2f} GBP за ночь.")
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

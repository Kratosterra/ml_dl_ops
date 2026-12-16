import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field


MODEL_PATH = Path("/models/model.pkl")


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    accommodates: int = Field(gt=0)
    bedrooms: int | None = Field(ge=0)
    bathrooms: float | None = Field(ge=0)
    neighbourhood_cleansed: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


class Prediction(BaseModel):
    prediction: float = Field(gt=0, allow_inf_nan=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    with MODEL_PATH.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(title="Inside Airbnb, прогноз цены за ночь", lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing, request: Request) -> Prediction:
    features = pd.DataFrame([listing.model_dump()])
    price = request.app.state.pipeline.predict(features)[0]
    return Prediction(prediction=float(price))

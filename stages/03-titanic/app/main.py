import pickle
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from features import encode

MODEL_VERSION = "v3.0"
with Path(__file__).with_name("model.pkl").open("rb") as file:
    artifact = pickle.load(file)
model = artifact["model"]
age_median = artifact["age_median"]

app = FastAPI(title="Titanic Inference API", version=MODEL_VERSION)


class Passenger(BaseModel):
    Pclass: Literal[1, 2, 3]
    Sex: Literal["female", "male"]
    Age: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0, allow_inf_nan=False)


class Prediction(BaseModel):
    model_version: str
    variant: str
    survival_probability: float
    survived: bool


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(passenger: Passenger) -> Prediction:
    row = pd.DataFrame([passenger.model_dump()])
    features = encode(row, age_median).reindex(
        columns=model.feature_names_in_, fill_value=0
    )
    probability = float(model.predict_proba(features)[0, 1])
    return Prediction(
        model_version=MODEL_VERSION,
        variant="titanic",
        survival_probability=probability,
        survived=probability >= 0.5,
    )

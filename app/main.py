"""
Melbourne House Price Predictor - FastAPI service.

Run locally:  uvicorn app.main:app --reload
Then open:    http://127.0.0.1:8000        (web form)
              http://127.0.0.1:8000/docs   (interactive API docs)
"""
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
bundle = joblib.load(ROOT / "models" / "house_price_model.joblib")
MODEL = bundle["model"]
FEATURES = bundle["features"]
SUBURBS = json.loads((ROOT / "models" / "suburbs.json").read_text())

# The source data wraps names with spaces in quotes ('Airport West').
# The model was trained on those raw names, so users see clean names
# and we map back to the raw name before predicting.
def clean_label(text: str) -> str:
    return text.strip("'")

RAW_SUBURB = {clean_label(name): name for name in SUBURBS}

# Typical error from the test set (MAPE) - shown to users as a price range
TYPICAL_ERROR = 0.148

app = FastAPI(
    title="Melbourne House Price Predictor",
    description="Predicts a Melbourne home's sale price with an XGBoost model "
    "trained on 13,580 sales (2016-2017).",
    version="1.0",
)


class House(BaseModel):
    suburb: str = Field(examples=["Brunswick"])
    type: Literal["h", "t", "u"] = Field(description="h = house, t = townhouse, u = unit", examples=["h"])
    rooms: int = Field(ge=1, le=10, examples=[3])
    bathroom: int = Field(ge=0, le=8, examples=[1])
    car: int = Field(ge=0, le=10, examples=[1])
    landsize: float | None = Field(default=None, ge=0, le=20000, description="Square metres", examples=[450])
    year_built: int | None = Field(default=None, ge=1850, le=2025, examples=[1950])


class Prediction(BaseModel):
    predicted_price: int
    low: int
    high: int
    suburb_region: str
    distance_to_cbd_km: float
    note: str


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "suburbs": len(SUBURBS)}


@app.get("/suburbs")
def list_suburbs() -> list[str]:
    return sorted(RAW_SUBURB)


@app.post("/predict", response_model=Prediction)
def predict(house: House):
    raw_suburb = RAW_SUBURB.get(clean_label(house.suburb.strip()))
    if raw_suburb is None:
        raise HTTPException(status_code=404, detail=f"Unknown suburb '{house.suburb}'. See /suburbs.")
    info = SUBURBS[raw_suburb]

    row = pd.DataFrame([{
        "Rooms": house.rooms,
        "Bathroom": house.bathroom,
        "Car": house.car,
        "Landsize": house.landsize,
        "YearBuilt": house.year_built,
        "Distance": info["distance"],
        "Type": house.type,
        "Regionname": info["region"],
        "Suburb": raw_suburb,
    }])[FEATURES]
    price = float(MODEL.predict(row)[0])

    return Prediction(
        predicted_price=round(price, -3),
        low=round(price * (1 - TYPICAL_ERROR), -3),
        high=round(price * (1 + TYPICAL_ERROR), -3),
        suburb_region=clean_label(info["region"]),
        distance_to_cbd_km=info["distance"],
        note="Based on 2016-2017 sales. Range shows the model's typical error (about 15%).",
    )

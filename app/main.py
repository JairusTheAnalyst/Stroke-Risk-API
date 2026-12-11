"""FastAPI service. Set MODEL_PATH (default model.joblib). Run `python train.py` first."""
from __future__ import annotations
import os
from typing import Literal
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .features import FEATURES
from .model import load

app = FastAPI(title="Stroke-Risk-API", description="Demonstration service. Not a medical device.")
_model = None


def model():
    global _model
    if _model is None:
        path = os.environ.get("MODEL_PATH", "model.joblib")
        if not os.path.exists(path):
            raise HTTPException(503, f"Model file {path} not found. Run `python train.py`.")
        _model = load(path)
    return _model


class Person(BaseModel):
    age: int = Field(ge=18, le=110)
    avg_systolic_bp: float = Field(ge=60, le=260)
    avg_diastolic_bp: float = Field(ge=30, le=160)
    bmi: float = Field(ge=10, le=70)
    current_smoker: Literal[0, 1]
    alcohol_current: Literal[0, 1]
    hist_hypertension: Literal[0, 1]
    hist_diabetes: Literal[0, 1]
    sex: Literal["Men", "Women"]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(p: Person):
    risk = float(model().predict_proba(pd.DataFrame([p.model_dump()])[FEATURES])[0, 1])
    return {"risk_score": round(risk, 4),
            "disclaimer": "Demonstration only. Not for clinical use. See MODEL_CARD.md."}

"""Prediction API for the website. Run from the project root:  uvicorn src.api:app --port 8000"""
import logging
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.db import log_prediction, public
from src.ecg import strips
from src.explain import LABELS, explain, make_explainer
from src.suggestions import risk_band, suggestions

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
log = logging.getLogger("hdp.api")


class Patient(BaseModel):
    """The 13 inputs. Ranges match the CHECK constraints on the predictions table."""
    age: int = Field(ge=1, le=120)
    sex: Literal[0, 1]
    cp: Literal[0, 1, 2, 3]
    trestbps: int = Field(ge=50, le=250)
    chol: int = Field(ge=50, le=700)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: int = Field(ge=50, le=250)
    exang: Literal[0, 1]
    oldpeak: float = Field(ge=-3, le=7)
    slope: Literal[0, 1, 2]
    ca: Literal[0, 1, 2, 3]
    thal: Literal[1, 2, 3]


@lru_cache
def model():
    bundle = joblib.load(MODEL_PATH)
    return bundle, make_explainer(bundle)


@asynccontextmanager
async def lifespan(_):
    model()   # load at startup so the first request isn't slow, and a missing model fails loudly
    yield


app = FastAPI(title="Heart Disease Prediction API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health")
def health():
    bundle, _ = model()
    return {"status": "ok", "model": bundle["model_name"], "version": bundle["model_version"]}


def log_safely(p: dict, prob: float, band: str, bundle: dict):
    try:
        log_prediction(p, prob, band, bundle)
    except Exception as e:
        log.warning("Could not log prediction: %s", type(e).__name__)


@app.post("/predict")
def predict(patient: Patient, background: BackgroundTasks):
    bundle, explainer = model()
    p = patient.model_dump()
    df = pd.DataFrame([p])[bundle["features"]].astype(float)
    prob = float(bundle["pipeline"].predict_proba(df)[0, 1])
    band = risk_band(prob, bundle["threshold"], bundle["high_risk"])
    base, contrib = explain(explainer, bundle["pipeline"], df)
    # Saved after the response is sent: a slow or down database never delays or blocks the answer.
    if not public():
        background.add_task(log_safely, p, prob, band, bundle)

    order = contrib.abs().sort_values(ascending=False).index
    return {
        "probability": round(prob, 4),
        "risk_band": band,
        "threshold": round(bundle["threshold"], 4),
        "high_risk": bundle["high_risk"],
        "base_value": round(base, 4),
        "contributions": [{"field": f, "label": LABELS[f], "value": round(float(contrib[f]), 4)} for f in order],
        "suggestions": suggestions(p),
        "ecg": strips(p),   # illustrative strips: [{title, svg, caption}], drawn from the inputs
    }

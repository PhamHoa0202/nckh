# api.py
# -*- coding: utf-8 -*-

import os

from fastapi import FastAPI
from pydantic import BaseModel

from inference import SpamDetector


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    label: str
    probability: float


def _prefer_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return paths[0]


def build_detector_from_env() -> SpamDetector:
    backend = os.getenv("SPAM_BACKEND", "tfidf")
    tfidf_path = os.getenv(
        "TFIDF_PATH",
        _prefer_existing(
            ["models/tfidf_updated_6k.pkl", "models/tfidf_model_v2.pkl", "models/tfidf_model.pkl"]
        ),
    )
    phobert_dir = os.getenv(
        "PHOBERT_DIR",
        _prefer_existing(
            ["models/phobert_updated_6k", "models/phobert_model_v2", "models/phobert_model"]
        ),
    )
    threshold = float(os.getenv("SPAM_THRESHOLD", "0.5"))
    return SpamDetector(
        backend=backend,
        tfidf_path=tfidf_path,
        phobert_dir=phobert_dir,
        threshold=threshold,
    )


app = FastAPI(title="Vietnamese SMS Spam Detector")
detector = build_detector_from_env()


@app.get("/health")
def health():
    return {"status": "ok", "backend": detector.backend}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    out = detector.predict(req.text)
    return PredictResponse(label=out["label"], probability=out["probability_spam"])

"""FastAPI service: classify Japanese text and explain the decision."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from jnc.models import explain
from jnc.text import normalize, strip_boilerplate

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.environ.get("JNC_MODEL_PATH", ROOT / "artifacts" / "model.joblib"))
MAX_CHARS = 20_000

app = FastAPI(
    title="Japanese News Topic Classifier",
    version="1.0.0",
    description="Classifies Japanese news text into 9 topics with character n-gram TF-IDF + logistic regression, "
    "and explains each prediction with the terms that drove it.",
)


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Japanese text: a headline, an article, or both")


class TopicScore(BaseModel):
    category: str
    label_en: str
    label_ja: str
    probability: float


class ClassifyResponse(BaseModel):
    prediction: TopicScore
    ranking: list[TopicScore]
    evidence: list[dict]
    model: dict


@lru_cache(maxsize=1)
def load_model() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No model at {MODEL_PATH} — run scripts/train.py")
    return joblib.load(MODEL_PATH)


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/api/model")
def model_info():
    try:
        bundle = load_model()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"meta": bundle["meta"], "categories": bundle["categories"]}


@app.post("/api/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    try:
        bundle = load_model()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    text = normalize(strip_boilerplate(req.text[:MAX_CHARS]))
    if not text:
        raise HTTPException(422, "Text is empty after cleaning")

    pipe, cats = bundle["pipeline"], bundle["categories"]
    proba = pipe.predict_proba([text])[0]
    classes = pipe.named_steps["clf"].classes_
    order = np.argsort(-proba)
    ranking = [
        TopicScore(
            category=classes[i],
            label_en=cats[classes[i]][0],
            label_ja=cats[classes[i]][1],
            probability=round(float(proba[i]), 4),
        )
        for i in order
    ]
    return ClassifyResponse(
        prediction=ranking[0],
        ranking=ranking,
        evidence=explain(pipe, text, int(order[0])),
        model={"features": bundle["meta"]["features"], "test_macro_f1": bundle["meta"]["test_macro_f1"]},
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")

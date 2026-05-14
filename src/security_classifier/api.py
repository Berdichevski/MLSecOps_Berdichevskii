from __future__ import annotations

import os
from typing import Any

from fastapi import Body, Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from security_classifier.inference import load_classifier, predict_records
from security_classifier.labeling import ID_TO_LABEL
from security_classifier.model import SecurityClassifier

DEFAULT_MODEL_PATH = "models/security_classifier.joblib"

app = FastAPI(
    title="Классификатор HTTP-запросов для СЗИ",
    version="0.1.0",
    description="API инференса: принимает HTTP-события и возвращает `event_id` и числовой `label_pred`.",
)


class Prediction(BaseModel):
    event_id: str
    label_pred: int = Field(ge=0)


def get_classifier() -> SecurityClassifier:
    model_path = os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)
    try:
        return load_classifier(model_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _extract_samples(payload: Any) -> list[dict]:
    if isinstance(payload, dict) and "samples" in payload:
        samples = payload["samples"]
    else:
        samples = payload

    if not isinstance(samples, list) or not all(isinstance(item, dict) for item in samples):
        raise HTTPException(status_code=422, detail="Тело запроса должно быть списком объектов или объектом {'samples': [...]}.")
    return samples


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/labels")
def labels() -> dict[int, str]:
    return ID_TO_LABEL


@app.post("/predict", response_model=list[Prediction])
def predict(payload: Any = Body(...), classifier: SecurityClassifier = Depends(get_classifier)) -> list[Prediction]:
    samples = _extract_samples(payload)
    result = predict_records(samples, classifier)
    return [Prediction(event_id=row.event_id, label_pred=int(row.label_pred)) for row in result.itertuples(index=False)]

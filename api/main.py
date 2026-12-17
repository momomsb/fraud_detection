"""API de scoring des demandes d'ouverture de compte.

Lancement local :
    uvicorn api.main:app --reload
Documentation interactive : http://localhost:8000/docs
Métriques Prometheus      : http://localhost:8000/metrics

Variables d'environnement :
    MODEL_PATH           chemin du pipeline joblib    (défaut : models/model.joblib)
    METADATA_PATH        chemin des métadonnées       (défaut : models/metadata.json)
    PREDICTION_LOG_PATH  si défini, journalise chaque requête en JSONL, pour le
                         monitoring de dérive (fraud_detection.monitoring.drift)
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, make_asgi_app

from api.schemas import Application, BatchPrediction, BatchRequest, ModelInfo, Prediction

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS = Counter("fraud_predictions_total", "Nombre de prédictions", ["decision"])
SCORES = Histogram(
    "fraud_score",
    "Distribution des scores de fraude",
    buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0],
)
LATENCY = Histogram("fraud_inference_seconds", "Temps d'inférence", ["endpoint"])

state: dict = {}
_log_lock = threading.Lock()


def load_model() -> None:
    model_path = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.joblib"))
    metadata_path = Path(os.getenv("METADATA_PATH", ROOT / "models" / "metadata.json"))
    state["model"] = joblib.load(model_path)
    state["metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))
    log_path = os.getenv("PREDICTION_LOG_PATH")
    state["log_path"] = Path(log_path) if log_path else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    state.clear()


app = FastAPI(
    title="API de détection de fraude à l'ouverture de compte",
    description="Modèle LightGBM entraîné sur le dataset BAF (Feedzai, NeurIPS 2022).",
    version="0.1.0",
    lifespan=lifespan,
)
app.mount("/metrics", make_asgi_app())


def _log(records: list[dict], scores) -> None:
    if state.get("log_path") is None:
        return
    now = datetime.now(timezone.utc).isoformat()
    state["log_path"].parent.mkdir(parents=True, exist_ok=True)
    with _log_lock, open(state["log_path"], "a", encoding="utf-8") as f:
        for rec, score in zip(records, scores, strict=True):
            f.write(json.dumps({"timestamp": now, "features": rec, "score": float(score)}) + "\n")


def _score(applications: list[Application], endpoint: str) -> list[Prediction]:
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    meta = state["metadata"]
    threshold = float(meta["threshold"])
    records = [a.model_dump() for a in applications]

    start = time.perf_counter()
    scores = state["model"].predict_proba(pd.DataFrame(records))[:, 1]
    LATENCY.labels(endpoint).observe(time.perf_counter() - start)

    _log(records, scores)
    predictions = []
    for score in scores:
        is_fraud = bool(score >= threshold)
        decision = "review" if is_fraud else "accept"
        PREDICTIONS.labels(decision).inc()
        SCORES.observe(float(score))
        predictions.append(
            Prediction(
                fraud_probability=round(float(score), 6),
                is_fraud=is_fraud,
                decision=decision,
                threshold=threshold,
                model_version=meta["model_version"],
            )
        )
    return predictions


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if "model" in state else "model_not_loaded"}


@app.get("/model-info", response_model=ModelInfo)
def model_info() -> ModelInfo:
    meta = state["metadata"]
    return ModelInfo(
        model_version=meta["model_version"],
        mlflow_run_id=meta.get("mlflow_run_id"),
        threshold=meta["threshold"],
        target_fpr=meta["target_fpr"],
        train_months=meta["train_months"],
        input_features=meta["input_features"],
        valid_metrics={k: float(v) for k, v in meta["valid_metrics"].items()},
    )


@app.post("/predict", response_model=Prediction)
def predict(application: Application) -> Prediction:
    return _score([application], "predict")[0]


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(request: BatchRequest) -> BatchPrediction:
    return BatchPrediction(predictions=_score(request.applications, "predict_batch"))

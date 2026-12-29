"""API REST FastAPI de scoring temps réel et batch du churn client télécom.

Lancement en local :
    uvicorn src.api:app --reload
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CATEGORICAL_FEATURES,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    MODEL_PATH,
    NUMERIC_FEATURES,
    configure_logging,
)

logger = configure_logging()

_model_state: dict[str, Any] = {"pipeline": None}


def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Charge le pipeline Scikit-learn sérialisé en mémoire."""
    if _model_state["pipeline"] is None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Artefact modèle introuvable : {model_path}. "
                "Exécutez d'abord `python src/train.py`."
            )
        _model_state["pipeline"] = joblib.load(model_path)
        logger.info("Modèle chargé depuis %s", model_path)
    return _model_state["pipeline"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Précharge le modèle au démarrage de l'application."""
    if MODEL_PATH.exists():
        load_model()
    else:
        logger.warning("Modèle absent au démarrage (%s) : /predict renverra 503.", MODEL_PATH)
    yield


app = FastAPI(
    title="Telecom Churn Prediction Platform API",
    description=(
        "Service REST de scoring temps réel et batch pour anticiper le taux "
        "d'attrition client télécom et déclencher des actions de rétention ciblées."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class CustomerFeatures(BaseModel):
    """Profil abonné télécom soumis au scoring."""

    customer_id: str = Field(..., min_length=2, examples=["TEL-000142"])
    tenure_months: int = Field(..., ge=0, le=240, examples=[4])
    contract_type: Literal["Mensuel", "Annuel", "24 mois"] = Field(..., examples=["Mensuel"])
    monthly_charges_mad: float = Field(..., gt=0, examples=[420.0])
    total_charges_mad: float = Field(..., ge=0, examples=[1680.0])
    support_tickets_3m: int = Field(..., ge=0, le=50, examples=[5])
    data_usage_gb: float = Field(..., ge=0, examples=[22.5])
    payment_method: Literal[
        "Prélèvement bancaire",
        "Carte bancaire",
        "Paiement mobile",
        "Espèces / Agence",
    ] = Field(..., examples=["Espèces / Agence"])


class ChurnPredictionResponse(BaseModel):
    """Résultat individuel du scoring et action de rétention recommandée."""

    customer_id: str
    churn_risk: Literal[0, 1]
    churn_probability_pct: float
    risk_tier: Literal["Faible", "Modéré", "Critique"]
    retention_action: str


class BatchPredictionRequest(BaseModel):
    """Requête batch regroupant plusieurs profils abonnés."""

    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    """Réponse batch contenant le nombre de clients scorés et leurs prédictions."""

    count: int
    predictions: list[ChurnPredictionResponse]


def map_retention_policy(
    probability: float,
) -> tuple[Literal["Faible", "Modéré", "Critique"], str]:
    """Traduit une probabilité de churn en niveau de risque et action métier."""
    if probability >= HIGH_RISK_THRESHOLD:
        return (
            "Critique",
            "Contacter sous 24 h avec une offre de fidélisation personnalisée (remise ou migration contrat annuel).",
        )
    if probability >= MEDIUM_RISK_THRESHOLD:
        return (
            "Modéré",
            "Planifier un suivi proactif du service client et proposer un avantage data ciblé.",
        )
    return (
        "Faible",
        "Aucune action urgente requise : maintenir le suivi relationnel standard.",
    )


def _score_customers(customers: list[CustomerFeatures]) -> list[ChurnPredictionResponse]:
    """Exécute le scoring vectorisé sur une liste de profils validés."""
    try:
        pipeline = load_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    feature_cols = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
    df_input = pd.DataFrame([c.model_dump() for c in customers])[feature_cols]

    preds = pipeline.predict(df_input)
    probas = pipeline.predict_proba(df_input)[:, 1]

    responses: list[ChurnPredictionResponse] = []
    for customer, pred, proba in zip(customers, preds, probas):
        prob_float = float(proba)
        risk_tier, action = map_retention_policy(prob_float)
        responses.append(
            ChurnPredictionResponse(
                customer_id=customer.customer_id,
                churn_risk=1 if int(pred) == 1 else 0,
                churn_probability_pct=round(prob_float * 100.0, 2),
                risk_tier=risk_tier,
                retention_action=action,
            )
        )
    return responses


@app.get("/health", tags=["Monitoring"])
def health_check() -> dict[str, Any]:
    """Retourne l'état opérationnel du service et le statut du modèle."""
    model_file_exists = MODEL_PATH.exists()
    model_loaded = _model_state["pipeline"] is not None
    return {
        "status": "ok" if model_file_exists else "degraded",
        "model_file_present": model_file_exists,
        "model_loaded": model_loaded,
        "model_name": MODEL_PATH.name,
    }


@app.post("/predict", response_model=ChurnPredictionResponse, tags=["Scoring"])
def predict_single(customer: CustomerFeatures) -> ChurnPredictionResponse:
    """Prédit le risque de churn pour un abonné donné."""
    return _score_customers([customer])[0]


@app.post("/predict-batch", response_model=BatchPredictionResponse, tags=["Scoring"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Prédit le risque de churn pour un lot d'abonnés."""
    predictions = _score_customers(payload.customers)
    return BatchPredictionResponse(count=len(predictions), predictions=predictions)

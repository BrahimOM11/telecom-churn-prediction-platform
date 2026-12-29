"""Tests d'intégration sur les endpoints FastAPI (`/health`, `/predict`, `/predict-batch`)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app

HIGH_RISK_PAYLOAD = {
    "customer_id": "TEL-900001",
    "tenure_months": 2,
    "contract_type": "Mensuel",
    "monthly_charges_mad": 480.0,
    "total_charges_mad": 960.0,
    "support_tickets_3m": 6,
    "data_usage_gb": 18.0,
    "payment_method": "Espèces / Agence",
}

LOW_RISK_PAYLOAD = {
    "customer_id": "TEL-900002",
    "tenure_months": 58,
    "contract_type": "24 mois",
    "monthly_charges_mad": 190.0,
    "total_charges_mad": 11020.0,
    "support_tickets_3m": 0,
    "data_usage_gb": 65.0,
    "payment_method": "Prélèvement bancaire",
}


def test_health_endpoint() -> None:
    """L'endpoint /health doit répondre 200 avec le modèle chargé."""
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_file_present"] is True
    assert body["model_loaded"] is True


def test_predict_endpoint_nominal() -> None:
    """L'endpoint /predict doit retourner un score borné et une action métier."""
    with TestClient(app) as client:
        response = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["customer_id"] == "TEL-900001"
    assert body["churn_risk"] in (0, 1)
    assert 0.0 <= body["churn_probability_pct"] <= 100.0
    assert body["risk_tier"] in ("Faible", "Modéré", "Critique")
    assert isinstance(body["retention_action"], str) and len(body["retention_action"]) > 10


def test_predict_batch_endpoint() -> None:
    """L'endpoint /predict-batch doit scorer l'ensemble des clients transmis."""
    with TestClient(app) as client:
        response = client.post(
            "/predict-batch",
            json={"customers": [HIGH_RISK_PAYLOAD, LOW_RISK_PAYLOAD]},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    high_prob = body["predictions"][0]["churn_probability_pct"]
    low_prob = body["predictions"][1]["churn_probability_pct"]
    assert high_prob > low_prob


def test_predict_validation_error() -> None:
    """Une payload invalide (montant négatif) doit renvoyer 422."""
    invalid_payload = {**HIGH_RISK_PAYLOAD, "monthly_charges_mad": -10.0}
    with TestClient(app) as client:
        response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422

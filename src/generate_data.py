"""Génération d'un jeu de données télécom synthétique réaliste (5 000 abonnés).

Les profils intègrent des corrélations métier cohérentes :
  - les contrats courts (`Mensuel`) présentent une attrition plus élevée ;
  - un nombre élevé de tickets support récents augmente la probabilité de départ ;
  - des factures mensuelles élevées et une faible ancienneté renforcent le risque.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    N_CUSTOMERS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    VALID_CONTRACT_TYPES,
    VALID_PAYMENT_METHODS,
    configure_logging,
)

logger = logging.getLogger("telecom_churn.generate_data")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Fonction logistique pour convertir un logit en probabilité."""
    return 1.0 / (1.0 + np.exp(-x))


def generate_telecom_dataset(
    n_customers: int = N_CUSTOMERS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Génère `n_customers` profils clients télécom réalistes et reproductibles."""
    rng = np.random.default_rng(random_state)

    customer_ids = [f"TEL-{i:06d}" for i in range(1, n_customers + 1)]
    contract_types = rng.choice(VALID_CONTRACT_TYPES, size=n_customers, p=[0.52, 0.27, 0.21])
    payment_methods = rng.choice(VALID_PAYMENT_METHODS, size=n_customers, p=[0.36, 0.28, 0.22, 0.14])

    # Ancienneté cohérente avec la nature du contrat
    tenure_months = np.zeros(n_customers, dtype=int)
    for idx, contract in enumerate(contract_types):
        if contract == "Mensuel":
            tenure_months[idx] = int(rng.integers(1, 37))
        elif contract == "Annuel":
            tenure_months[idx] = int(rng.integers(6, 55))
        else:
            tenure_months[idx] = int(rng.integers(12, 73))

    # Facturation mensuelle en MAD selon le type de contrat / offre
    base_monthly = rng.normal(loc=260.0, scale=95.0, size=n_customers)
    monthly_charges = np.clip(np.round(base_monthly, 2), 69.0, 690.0)

    # Facturation totale cohérente avec ancienneté + légère variation d'options
    usage_factor = rng.uniform(0.92, 1.08, size=n_customers)
    total_charges = np.round(np.maximum(monthly_charges, tenure_months * monthly_charges * usage_factor), 2)

    # Consommation data mensuelle (Go) corrélée positivement à la facture
    raw_data_usage = (monthly_charges / 6.5) + rng.normal(0.0, 12.0, size=n_customers)
    data_usage_gb = np.clip(np.round(raw_data_usage, 2), 0.5, 250.0)

    # Tickets support sur 3 mois (plus fréquents sur contrats mensuels ou factures élevées)
    ticket_lambda = np.where(contract_types == "Mensuel", 1.8, 0.9) + (monthly_charges > 360.0) * 0.7
    support_tickets_3m = np.clip(rng.poisson(lam=ticket_lambda), 0, 12).astype(int)

    # Logit de churn : effets métier cumulés + bruit réaliste
    contract_effect = np.select(
        [contract_types == "Mensuel", contract_types == "Annuel"],
        [1.15, -0.35],
        default=-1.35,
    )
    payment_effect = np.select(
        [payment_methods == "Espèces / Agence", payment_methods == "Paiement mobile"],
        [0.45, 0.10],
        default=-0.25,
    )
    logit = (
        -1.65
        + contract_effect
        + payment_effect
        + 0.42 * support_tickets_3m
        + 0.0052 * (monthly_charges - 260.0)
        - 0.032 * tenure_months
        - 0.008 * (data_usage_gb - 35.0)
        + rng.normal(0.0, 0.45, size=n_customers)
    )
    churn_probs = _sigmoid(logit)
    churn = (rng.random(n_customers) < churn_probs).astype(int)

    return pd.DataFrame(
        {
            "customer_id": customer_ids,
            "tenure_months": tenure_months,
            "contract_type": contract_types,
            "monthly_charges_mad": monthly_charges,
            "total_charges_mad": total_charges,
            "support_tickets_3m": support_tickets_3m,
            "data_usage_gb": data_usage_gb,
            "payment_method": payment_methods,
            "churn": churn,
        }
    )


def save_dataset(df: pd.DataFrame, output_path: Path = RAW_DATA_PATH) -> Path:
    """Sauvegarde le DataFrame généré au format CSV UTF-8."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def main() -> None:
    """Point d'entrée CLI pour générer le jeu de données brut."""
    configure_logging()
    df = generate_telecom_dataset()
    output_path = save_dataset(df)
    churn_rate = float(df["churn"].mean() * 100.0)
    logger.info(
        "Dataset généré : %s | lignes=%d | taux_churn=%.2f%%",
        output_path,
        len(df),
        churn_rate,
    )


if __name__ == "__main__":
    main()

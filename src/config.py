"""Configuration centralisée de la plateforme de prédiction du churn télécom."""

from __future__ import annotations

import logging
import os
from pathlib import Path

# Racine du projet calculée dynamiquement (aucun chemin absolu en dur)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Répertoires principaux
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
REPORTS_DIR: Path = DATA_DIR / "reports"
MODELS_DIR: Path = PROJECT_ROOT / "models"
MLRUNS_DIR: Path = PROJECT_ROOT / "mlruns"

# Chemins d'artefacts
RAW_DATA_PATH: Path = RAW_DATA_DIR / "telecom_churn_raw.csv"
MODEL_PATH: Path = MODELS_DIR / "churn_model.joblib"
TRAINING_METRICS_PATH: Path = REPORTS_DIR / "training_metrics.json"
DRIFT_REPORT_PATH: Path = REPORTS_DIR / "drift_report.json"

# Configuration MLflow (backend SQLite local dans mlruns/, compatible MLflow 2.x et 3.x)
MLFLOW_DB_PATH: Path = MLRUNS_DIR / "mlflow.db"
MLFLOW_EXPERIMENT_NAME: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "telecom-churn-prediction")
MLFLOW_TRACKING_URI: str = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}",
)

# Reproductibilité & paramètres de jeu de données
RANDOM_STATE: int = 42
N_CUSTOMERS: int = 5000
TEST_SIZE: float = 0.20

# Seuils métier de risque de churn
HIGH_RISK_THRESHOLD: float = 0.70
MEDIUM_RISK_THRESHOLD: float = 0.40

# Seuil statistique pour le test Kolmogorov-Smirnov (data drift)
DRIFT_ALPHA: float = 0.05

# Schéma de données attendu
REQUIRED_COLUMNS: tuple[str, ...] = (
    "customer_id",
    "tenure_months",
    "contract_type",
    "monthly_charges_mad",
    "total_charges_mad",
    "support_tickets_3m",
    "data_usage_gb",
    "payment_method",
    "churn",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "tenure_months",
    "monthly_charges_mad",
    "total_charges_mad",
    "support_tickets_3m",
    "data_usage_gb",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "contract_type",
    "payment_method",
)

TARGET_COLUMN: str = "churn"

VALID_CONTRACT_TYPES: tuple[str, ...] = (
    "Mensuel",
    "Annuel",
    "24 mois",
)

VALID_PAYMENT_METHODS: tuple[str, ...] = (
    "Prélèvement bancaire",
    "Carte bancaire",
    "Paiement mobile",
    "Espèces / Agence",
)


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure une journalisation structurée et homogène pour les modules."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("telecom_churn")

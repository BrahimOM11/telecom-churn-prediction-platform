"""Contrôle qualité, vérification de schéma et règles métier du dataset churn."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    VALID_CONTRACT_TYPES,
    VALID_PAYMENT_METHODS,
    configure_logging,
)

logger = logging.getLogger("telecom_churn.validate_data")


class DataValidationError(ValueError):
    """Exception explicite levée lorsqu'une règle qualité ou métier échoue."""


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> dict[str, int | float]:
    """Valide le schéma, la complétude, l'unicité et les plages métier.

    Args:
        df: DataFrame à contrôler.
        require_target: Si True, exige et contrôle également la colonne `churn`.

    Returns:
        Dictionnaire synthétisant les statistiques de contrôle qualité.

    Raises:
        DataValidationError: Si au moins une règle critique est violée.
    """
    errors: list[str] = []

    if df.empty:
        raise DataValidationError("Le jeu de données est vide.")

    required = list(REQUIRED_COLUMNS) if require_target else [c for c in REQUIRED_COLUMNS if c != TARGET_COLUMN]
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Colonnes obligatoires manquantes : {missing_cols}")

    # Valeurs manquantes critiques
    null_counts = df[required].isna().sum()
    cols_with_nulls = {col: int(cnt) for col, cnt in null_counts.items() if cnt > 0}
    if cols_with_nulls:
        errors.append(f"Valeurs manquantes détectées : {cols_with_nulls}")

    # Unicité sur customer_id
    duplicate_ids = int(df["customer_id"].duplicated().sum())
    if duplicate_ids > 0:
        errors.append(f"Doublons détectés sur customer_id : {duplicate_ids}")

    # Contrôle des types numériques et valeurs négatives
    for col in NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"La colonne '{col}' doit être numérique.")
            continue
        if (df[col].dropna() < 0).any():
            errors.append(f"Valeurs négatives interdites dans '{col}'.")

    # Plages métier spécifiques
    if pd.api.types.is_numeric_dtype(df["tenure_months"]) and (df["tenure_months"].dropna() > 240).any():
        errors.append("Ancienneté aberrante détectée (tenure_months > 240).")

    if pd.api.types.is_numeric_dtype(df["monthly_charges_mad"]) and (df["monthly_charges_mad"].dropna() == 0).any():
        errors.append("Montant mensuel nul interdit dans 'monthly_charges_mad'.")

    # Domaines catégoriels autorisés
    invalid_contracts = sorted(set(df["contract_type"].dropna().astype(str)) - set(VALID_CONTRACT_TYPES))
    if invalid_contracts:
        errors.append(f"Valeurs invalides dans 'contract_type' : {invalid_contracts}")

    invalid_payments = sorted(set(df["payment_method"].dropna().astype(str)) - set(VALID_PAYMENT_METHODS))
    if invalid_payments:
        errors.append(f"Valeurs invalides dans 'payment_method' : {invalid_payments}")

    # Contrôle de la cible binaire
    if require_target:
        if not pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
            errors.append(f"La colonne cible '{TARGET_COLUMN}' doit être numérique (0/1).")
        else:
            invalid_target = sorted(set(df[TARGET_COLUMN].dropna().unique()) - {0, 1})
            if invalid_target:
                errors.append(f"Valeurs invalides dans '{TARGET_COLUMN}' : {invalid_target}")

    if errors:
        raise DataValidationError(" | ".join(errors))

    summary: dict[str, int | float] = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_ids": duplicate_ids,
    }
    if require_target:
        summary["churn_rate_pct"] = round(float(df[TARGET_COLUMN].mean() * 100.0), 2)
    return summary


def validate_csv(path: Path = RAW_DATA_PATH) -> dict[str, int | float]:
    """Charge un fichier CSV et applique la validation complète."""
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}. Exécutez d'abord `python src/generate_data.py`."
        )
    df = pd.read_csv(path)
    return validate_dataframe(df, require_target=True)


def main() -> None:
    """Point d'entrée CLI pour contrôler le jeu de données brut."""
    configure_logging()
    summary = validate_csv()
    logger.info("Validation réussie : %s", summary)


if __name__ == "__main__":
    main()

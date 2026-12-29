"""Tests unitaires sur la validation de qualité et les règles métier."""

from __future__ import annotations

import pandas as pd
import pytest

from src.generate_data import generate_telecom_dataset
from src.validate_data import DataValidationError, validate_dataframe


@pytest.fixture
def valid_df() -> pd.DataFrame:
    """Jeu de données valide utilisé comme base de référence."""
    return generate_telecom_dataset(n_customers=100, random_state=42)


def test_validate_dataframe_nominal(valid_df: pd.DataFrame) -> None:
    """Le jeu généré doit passer l'ensemble des contrôles sans erreur."""
    summary = validate_dataframe(valid_df, require_target=True)
    assert summary["row_count"] == 100
    assert summary["duplicate_ids"] == 0
    assert 0.0 <= summary["churn_rate_pct"] <= 100.0


def test_validate_missing_column_raises(valid_df: pd.DataFrame) -> None:
    """Une colonne obligatoire manquante doit lever DataValidationError."""
    broken = valid_df.drop(columns=["monthly_charges_mad"])
    with pytest.raises(DataValidationError, match="Colonnes obligatoires manquantes"):
        validate_dataframe(broken)


def test_validate_duplicate_customer_id_raises(valid_df: pd.DataFrame) -> None:
    """Un doublon sur `customer_id` doit être rejeté."""
    broken = pd.concat([valid_df, valid_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError, match="Doublons"):
        validate_dataframe(broken)


def test_validate_negative_charges_raises(valid_df: pd.DataFrame) -> None:
    """Une facture ou consommation négative doit être rejetée."""
    broken = valid_df.copy()
    broken.loc[0, "monthly_charges_mad"] = -150.0
    with pytest.raises(DataValidationError, match="négatives"):
        validate_dataframe(broken)


def test_validate_missing_values_raises(valid_df: pd.DataFrame) -> None:
    """Une valeur manquante dans une colonne critique doit être rejetée."""
    broken = valid_df.copy()
    broken.loc[3, "data_usage_gb"] = None
    with pytest.raises(DataValidationError, match="Valeurs manquantes"):
        validate_dataframe(broken)


def test_validate_invalid_contract_type_raises(valid_df: pd.DataFrame) -> None:
    """Une modalité catégorielle hors référentiel doit lever une exception."""
    broken = valid_df.copy()
    broken.loc[1, "contract_type"] = "Inconnu"
    with pytest.raises(DataValidationError, match="contract_type"):
        validate_dataframe(broken)

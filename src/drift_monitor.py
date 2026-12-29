"""Détection de dérive statistique (data drift) via le test Kolmogorov-Smirnov."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DRIFT_ALPHA,
    DRIFT_REPORT_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    configure_logging,
)

logger = logging.getLogger("telecom_churn.drift_monitor")


def simulate_recent_batch(
    reference_df: pd.DataFrame,
    sample_size: int = 800,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Simule un batch de production récent avec légère hausse tarifaire et support."""
    rng = np.random.default_rng(random_state + 7)
    n = min(sample_size, len(reference_df))
    batch = reference_df.sample(n=n, random_state=random_state + 7).copy().reset_index(drop=True)

    # Légère dérive réaliste (ex. revalorisation tarifaire / campagne support)
    batch["monthly_charges_mad"] = np.round(batch["monthly_charges_mad"] * 1.07, 2)
    batch["support_tickets_3m"] = np.clip(
        batch["support_tickets_3m"] + rng.binomial(1, 0.25, size=n),
        0,
        15,
    )
    return batch


def detect_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_features: tuple[str, ...] = NUMERIC_FEATURES,
    alpha: float = DRIFT_ALPHA,
) -> dict[str, Any]:
    """Compare deux distributions numériques via le test KS (`ks_2samp`)."""
    feature_results: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []

    for col in numeric_features:
        ref_values = reference_df[col].dropna().to_numpy(dtype=float)
        cur_values = current_df[col].dropna().to_numpy(dtype=float)
        stat, p_value = ks_2samp(ref_values, cur_values)
        is_drifted = bool(p_value < alpha)

        if is_drifted:
            drifted_features.append(col)

        feature_results[col] = {
            "ks_statistic": round(float(stat), 5),
            "p_value": round(float(p_value), 6),
            "reference_mean": round(float(np.mean(ref_values)), 2),
            "current_mean": round(float(np.mean(cur_values)), 2),
            "drift_detected": is_drifted,
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test": "kolmogorov_smirnov",
        "alpha_threshold": alpha,
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "drift_detected": len(drifted_features) > 0,
        "drifted_features": drifted_features,
        "features": feature_results,
    }


def run_monitoring(
    reference_path: Path = RAW_DATA_PATH,
    report_path: Path = DRIFT_REPORT_PATH,
) -> dict[str, Any]:
    """Exécute la surveillance de dérive et sauvegarde le rapport JSON."""
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Dataset de référence introuvable : {reference_path}. "
            "Exécutez d'abord `python src/generate_data.py`."
        )

    reference_df = pd.read_csv(reference_path)
    recent_batch = simulate_recent_batch(reference_df)
    report = detect_drift(reference_df, recent_batch)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Rapport de dérive généré : %s | drift_detected=%s | variables=%s",
        report_path,
        report["drift_detected"],
        report["drifted_features"],
    )
    return report


def main() -> None:
    """Point d'entrée CLI pour le monitoring de dérive."""
    configure_logging()
    run_monitoring()


if __name__ == "__main__":
    main()

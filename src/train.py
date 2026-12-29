"""Entraînement du modèle de prédiction de churn avec suivi MLflow."""

from __future__ import annotations

import inspect
import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CATEGORICAL_FEATURES,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MLRUNS_DIR,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    TRAINING_METRICS_PATH,
    configure_logging,
)
from src.validate_data import validate_dataframe

logger = logging.getLogger("telecom_churn.train")

MODEL_PARAMS: dict[str, Any] = {
    "n_estimators": 250,
    "max_depth": 12,
    "min_samples_leaf": 4,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def build_pipeline(params: dict[str, Any] = MODEL_PARAMS) -> Pipeline:
    """Construit le pipeline complet de prétraitement et classification."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(**params)),
        ]
    )


def _log_model_to_mlflow(pipeline: Pipeline, input_example: pd.DataFrame) -> None:
    """Journalise l'artefact modèle en restant compatible MLflow 2.x et 3.x."""
    log_sig = inspect.signature(mlflow.sklearn.log_model)
    safe_example = input_example.copy()
    for col in NUMERIC_FEATURES:
        safe_example[col] = safe_example[col].astype("float64")
    kwargs: dict[str, Any] = {"sk_model": pipeline, "input_example": safe_example}
    if "name" in log_sig.parameters:
        kwargs["name"] = "churn_model"
    else:
        kwargs["artifact_path"] = "churn_model"
    if "skops_trusted_types" in log_sig.parameters:
        kwargs["skops_trusted_types"] = ["sklearn.tree._tree.Tree"]
    mlflow.sklearn.log_model(**kwargs)


def train_and_track(
    data_path: Path = RAW_DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = TRAINING_METRICS_PATH,
) -> dict[str, Any]:
    """Valide les données, entraîne le modèle, journalise dans MLflow et sauvegarde."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Jeu de données introuvable : {data_path}. Exécutez d'abord `python src/generate_data.py`."
        )

    df = pd.read_csv(data_path)
    validation_summary = validate_dataframe(df, require_target=True)
    logger.info("Contrôle qualité validé avant entraînement : %s", validation_summary)

    feature_cols = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
    X = df[feature_cols]
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    pipeline = build_pipeline()

    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="random_forest_baseline") as run:
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        }

        mlflow.log_params(
            {
                **{k: v for k, v in MODEL_PARAMS.items() if k != "n_jobs"},
                "test_size": TEST_SIZE,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
            }
        )
        mlflow.log_metrics(metrics)
        _log_model_to_mlflow(pipeline, input_example=X_train.head(5))
        run_id = run.info.run_id

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    report: dict[str, Any] = {
        "mlflow_run_id": run_id,
        "mlflow_experiment": MLFLOW_EXPERIMENT_NAME,
        "model_type": "RandomForestClassifier",
        "random_state": RANDOM_STATE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate_pct": validation_summary.get("churn_rate_pct"),
        "metrics": metrics,
        "model_path": model_path.relative_to(model_path.parents[1]).as_posix()
        if len(model_path.parents) > 1
        else model_path.name,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("Modèle sauvegardé : %s", model_path)
    logger.info("Métriques test : %s", metrics)
    logger.info("Rapport JSON exporté : %s", metrics_path)
    return report


def main() -> None:
    """Point d'entrée CLI pour exécuter l'entraînement complet."""
    configure_logging()
    train_and_track()


if __name__ == "__main__":
    main()

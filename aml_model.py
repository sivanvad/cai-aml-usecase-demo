"""Load the behavioural model trained by 2a_model_training.py from MLflow.

Used by 2b_risk_scoring.py and 3_edd_enrichment.py.
"""

import os

import mlflow
import mlflow.catboost

EXPERIMENT_NAME = os.getenv("AML_MLFLOW_EXPERIMENT", "AML_Behavioral_Scoring")
TRAINING_RUN_NAME = "CatBoost_Regular_Scoring"


def fetch_latest_model():
    """Return (model, alert cut-off) from the latest completed training run."""
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(
            f"MLflow experiment '{EXPERIMENT_NAME}' was not found. Run 2a_model_training.py first."
        )

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' "
            f"and tags.mlflow.runName = '{TRAINING_RUN_NAME}' "
            "and metrics.ml_alert_threshold >= 0"
        ),
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise RuntimeError(
            f"No completed '{TRAINING_RUN_NAME}' run with an alert threshold found in MLflow. "
            "Run 2a_model_training.py first."
        )

    latest = runs.iloc[0]
    threshold = float(latest["metrics.ml_alert_threshold"])
    print(f"Loading latest MLflow model from Run ID: {latest.run_id} (alert cut-off {threshold:.4f})")
    model = mlflow.catboost.load_model(f"runs:/{latest.run_id}/catboost_model")
    return model, threshold


def model_feature_spec(model):
    """Return (feature names in training order, set of categorical feature names)."""
    names = list(model.feature_names_)
    categorical = {names[i] for i in model.get_cat_feature_indices()}
    return names, categorical


def prepare_model_frame(frame, model):
    """Pandas version of 2b's input preparation: 'Unknown' for missing categories, 0 for missing numbers."""
    import pandas as pd

    names, categorical = model_feature_spec(model)
    prepared = pd.DataFrame(index=frame.index)
    for name in names:
        if name in categorical:
            prepared[name] = frame[name].fillna("Unknown").astype(str)
        else:
            prepared[name] = pd.to_numeric(frame[name], errors="coerce").fillna(0.0).astype("float64")
    return prepared[names]

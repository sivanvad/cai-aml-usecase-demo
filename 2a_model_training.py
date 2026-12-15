"""
2a_model_training.py
Cloudera AI (CAI) AML Pipeline - MLOps Training Phase
-------------------------------------------------------------------
Trains the CatBoost behavioural model and logs it to MLflow for 2b_risk_scoring.py.

- Splits the data 60/20/20 (train / validation / test), keeping the High
  share equal in each part.
- Early-stops on the validation set, then picks the alert cut-off on the
  validation set (the probability that maximises F-beta; beta > 1 favours
  recall, which AML monitoring needs). 2b reads this cut-off from MLflow.
- Reports AUC, PR-AUC and precision/recall at the cut-off on the untouched
  test set. When synthetic_ground_truth exists, it also reports how many
  planted hidden-risk customers the model catches.
- Logs the model with its signature and feature list. Set
  AML_MLFLOW_REGISTERED_MODEL to also register it in the model registry.
"""

import os

import mlflow
import mlflow.catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from mlflow.models import infer_signature
from pyspark.sql import SparkSession
from pyspark.sql.utils import AnalysisException

DATABASE = os.getenv("AML_DATABASE", "aml_demo_db")
EXPERIMENT_NAME = os.getenv("AML_MLFLOW_EXPERIMENT", "AML_Behavioral_Scoring")
RUN_NAME = "CatBoost_Regular_Scoring"
REGISTERED_MODEL_NAME = os.getenv("AML_MLFLOW_REGISTERED_MODEL", "")
SEED = 42
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)
LABEL_COL = "historic_risk"


def env_int(name, default):
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def env_float(name, default, low, high):
    try:
        return min(high, max(low, float(os.getenv(name, str(default)))))
    except ValueError:
        return default


TRAINING_SAMPLE_SIZE = env_int("AML_CATBOOST_TRAINING_SAMPLE_SIZE", 100000)
ALERT_F_BETA = env_float("AML_ML_ALERT_F_BETA", 2.0, 0.1, 10.0)

NUMERIC_FEATURES = [
    # Customer profile
    "age_years",
    "account_age_months",
    "declared_annual_income",
    "occupation_risk",
    "cash_intensive_business",
    "pep_status",
    "sanctions_hit",
    # Transaction behaviour
    "tx_30d_count",
    "tx_30d_volume",
    "tx_30d_avg_size",
    "cash_volume",
    "crypto_volume",
    "cross_border_volume",
    "high_risk_wire_volume",
    "cash_to_total_ratio",
    "crypto_to_total_ratio",
    "tx_volume_peer_deviation",
    "cash_ratio_peer_deviation",
    "structuring_tx_count",
    "cross_border_to_income_ratio",
    # Network
    "shared_ip_count",
    "shared_ip_usage_count",
    "linked_customer_count",
]
CATEGORICAL_FEATURES = ["entity_type", "industry_segment", "country_of_residence", "onboarding_channel"]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def prepare_features(frame):
    """Same preparation 2b applies before scoring: zero-fill numbers, 'Unknown' for missing categories."""
    prepared = pd.DataFrame(index=frame.index)
    for column in NUMERIC_FEATURES:
        prepared[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0).astype("float64")
    for column in CATEGORICAL_FEATURES:
        prepared[column] = frame[column].fillna("Unknown").astype(str)
    return prepared[FEATURE_COLS]


def load_training_data(spark):
    features_df = spark.table(f"{DATABASE}.customer_features_base")
    missing = (set(FEATURE_COLS) | {"customer_id", LABEL_COL}) - set(features_df.columns)
    if missing:
        raise ValueError(
            f"Feature table is missing columns {sorted(missing)}. Re-run 1_feature_engineering.py."
        )

    selected = features_df.select("customer_id", *FEATURE_COLS, LABEL_COL)
    total_rows = selected.count()
    fraction = min(1.0, TRAINING_SAMPLE_SIZE / max(total_rows, 1))
    if fraction < 1.0:
        # A true random sample. limit() alone would keep whichever rows Spark reads first.
        selected = selected.sample(False, fraction, seed=SEED)
    data = selected.toPandas().reset_index(drop=True)
    if data.empty:
        raise ValueError("No rows available to train the behavioural model.")

    print(f"Loaded {len(data)} of {total_rows} customers (sample fraction {fraction:.3f}).")
    return data["customer_id"], prepare_features(data), (data[LABEL_COL] == "High").astype("int8"), fraction


def stratified_split(labels):
    """Return train / validation / test row positions with the same High share in each."""
    rng = np.random.default_rng(SEED)
    parts = [[], [], []]
    for label in np.unique(labels):
        positions = np.flatnonzero(labels == label)
        rng.shuffle(positions)
        n_train = int(round(len(positions) * SPLIT_FRACTIONS[0]))
        n_val = int(round(len(positions) * SPLIT_FRACTIONS[1]))
        parts[0].extend(positions[:n_train])
        parts[1].extend(positions[n_train:n_train + n_val])
        parts[2].extend(positions[n_train + n_val:])
    splits = [np.sort(np.array(part, dtype=int)) for part in parts]
    for name, split in zip(("train", "validation", "test"), splits):
        if len(np.unique(labels[split])) < 2:
            raise ValueError(f"The {name} split needs both High and non-High customers. Generate more data.")
    return splits


def roc_auc(labels, scores):
    labels = np.asarray(labels)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(labels, scores):
    """PR-AUC as average precision: mean precision at the rank of each positive."""
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    ordered = np.asarray(labels)[order]
    n_pos = ordered.sum()
    if n_pos == 0:
        return float("nan")
    precision = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)
    return float((precision * ordered).sum() / n_pos)


def precision_recall_at(labels, scores, threshold):
    labels = np.asarray(labels)
    flagged = np.asarray(scores) >= threshold
    true_positives = int((flagged & (labels == 1)).sum())
    precision = true_positives / flagged.sum() if flagged.sum() else 0.0
    recall = true_positives / labels.sum() if labels.sum() else 0.0
    return float(precision), float(recall), float(flagged.mean())


def choose_alert_threshold(labels, scores, beta):
    """The probability cut-off that maximises F-beta on the validation set."""
    best_f, best_threshold = -1.0, 0.5
    for threshold in np.unique(scores):
        precision, recall, _ = precision_recall_at(labels, scores, threshold)
        if precision + recall == 0:
            continue
        f_beta = (1 + beta ** 2) * precision * recall / (beta ** 2 * precision + recall)
        if f_beta > best_f:
            best_f, best_threshold = f_beta, float(threshold)
    return best_threshold, best_f


def planted_customer_metrics(spark, customer_ids, scores, threshold):
    """Recall on the planted hidden-risk customers in the test set, from synthetic_ground_truth."""
    try:
        truth = spark.table(f"{DATABASE}.synthetic_ground_truth").select("customer_id", "hidden_typology").toPandas()
    except AnalysisException:
        print("synthetic_ground_truth not found; skipping planted-customer metrics.")
        return {}

    frame = pd.DataFrame({"customer_id": customer_ids.to_numpy(), "score": scores}).merge(
        truth, on="customer_id", how="left"
    )
    planted = frame[frame["hidden_typology"].fillna("none") != "none"]
    metrics = {"test_planted_customers": float(len(planted))}
    if len(planted):
        metrics["test_planted_recall"] = float((planted["score"] >= threshold).mean())
        for typology, group in planted.groupby("hidden_typology"):
            metrics[f"test_planted_recall_{typology}"] = float((group["score"] >= threshold).mean())
    return metrics


def main():
    spark = (
        SparkSession.builder.appName("AML_Model_Training")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .enableHiveSupport()
        .getOrCreate()
    )

    try:
        mlflow.set_experiment(EXPERIMENT_NAME)
        print(f"Loading master feature table from {DATABASE}...")
        customer_ids, X, y, sample_fraction = load_training_data(spark)

        train_idx, val_idx, test_idx = stratified_split(y.to_numpy())
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        print(
            f"Split: train={len(train_idx)} validation={len(val_idx)} test={len(test_idx)} "
            f"(High share {y.mean():.1%})"
        )

        print("Training CatBoost Behavioural Engine with early stopping...")
        with mlflow.start_run(run_name=RUN_NAME) as run:
            model = CatBoostClassifier(
                iterations=1000,
                learning_rate=0.05,
                depth=5,
                eval_metric="AUC",
                early_stopping_rounds=50,
                cat_features=CATEGORICAL_FEATURES,
                random_seed=SEED,
                verbose=False,
            )
            model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)

            val_scores = model.predict_proba(X_val)[:, 1]
            threshold, val_f_beta = choose_alert_threshold(y_val.to_numpy(), val_scores, ALERT_F_BETA)

            test_scores = model.predict_proba(X_test)[:, 1]
            test_precision, test_recall, test_alert_rate = precision_recall_at(y_test, test_scores, threshold)

            metrics = {
                "ml_alert_threshold": threshold,
                "best_iteration": float(model.get_best_iteration() or 0),
                "train_samples": float(len(train_idx)),
                "validation_samples": float(len(val_idx)),
                "test_samples": float(len(test_idx)),
                "validation_auc": roc_auc(y_val, val_scores),
                "validation_f_beta": val_f_beta,
                "test_auc": roc_auc(y_test, test_scores),
                "test_pr_auc": average_precision(y_test, test_scores),
                "test_high_share": float(y_test.mean()),
                "test_precision_at_threshold": test_precision,
                "test_recall_at_threshold": test_recall,
                "test_alert_rate_at_threshold": test_alert_rate,
            }
            metrics.update(planted_customer_metrics(spark, customer_ids.iloc[test_idx], test_scores, threshold))
            mlflow.log_metrics(metrics)

            mlflow.log_params({
                "iterations": 1000,
                "learning_rate": 0.05,
                "depth": 5,
                "early_stopping_rounds": 50,
                "alert_f_beta": ALERT_F_BETA,
                "training_sample_limit": TRAINING_SAMPLE_SIZE,
                "training_sample_fraction": round(sample_fraction, 4),
                "split_fractions": "/".join(str(f) for f in SPLIT_FRACTIONS),
            })
            mlflow.log_dict(
                {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
                "features.json",
            )

            example = X_train.head(5)
            signature = infer_signature(example, model.predict_proba(example)[:, 1])
            log_kwargs = {"signature": signature, "input_example": example}
            if REGISTERED_MODEL_NAME:
                log_kwargs["registered_model_name"] = REGISTERED_MODEL_NAME
            mlflow.catboost.log_model(model, artifact_path="catboost_model", **log_kwargs)

            print("Results on the held-out test set:")
            for name in sorted(metrics):
                print(f"  {name:<34} {metrics[name]:.4f}")
            print(f"SUCCESS: Model trained and logged to MLflow (Run ID: {run.info.run_id}).")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()

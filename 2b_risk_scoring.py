"""
2b_risk_scoring.py
Cloudera AI (CAI) AML Pipeline - Dual-Engine Scoring Phase
-------------------------------------------------------------------
This script executes the daily production scoring run. It applies the
deterministic Rules Matrix natively in PySpark, fetches the latest
trained ML model from MLflow, and uses a Pandas UDF to execute
distributed inference. High-risk alerts are routed to the EDD queue.

- The adverse media rule uses the LLM scores from 1b_adverse_media_llm.py.
- The model's feature list comes from the model itself, so it always
  matches what 2a_model_training.py trained on.
- The ML alert cut-off comes from the training run in MLflow. The model
  probability is rescaled so that cut-off lands on EDD_THRESHOLD, which
  keeps rule and ML scores on one 0-100 scale for MAX() blending.
"""

import os

import mlflow
import mlflow.catboost
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
from pyspark.sql.utils import AnalysisException

DATABASE = os.getenv("AML_DATABASE", "aml_demo_db")
EXPERIMENT_NAME = os.getenv("AML_MLFLOW_EXPERIMENT", "AML_Behavioral_Scoring")
TRAINING_RUN_NAME = "CatBoost_Regular_Scoring"
EDD_THRESHOLD = 70.0
SEVERE_MEDIA_THRESHOLD = 0.85  # LLM risk score from 1b_adverse_media_llm.py


def apply_rules_engine(df):
    """Executes the deterministic Rules Matrix natively in Spark SQL."""
    return df.withColumn(
        "rule_score",
        F.when(F.col("sanctions_hit") == 1, 100.0)
        .when(F.col("pep_status") == 2, 95.0)
        .when(F.col("llm_media_risk_score") >= SEVERE_MEDIA_THRESHOLD, 90.0)
        .when(F.col("pep_status") == 1, 75.0)
        .otherwise(0.0)
    ).withColumn(
        "rule_reason",
        F.when(F.col("sanctions_hit") == 1, "Sanctions Match")
        .when(F.col("pep_status") == 2, "Foreign PEP")
        .when(F.col("llm_media_risk_score") >= SEVERE_MEDIA_THRESHOLD, "Severe Adverse Media")
        .when(F.col("pep_status") == 1, "Domestic PEP")
        .otherwise("None")
    )


def load_llm_media_scores(spark):
    """Highest LLM adverse media score per customer, from 1b_adverse_media_llm.py."""
    table = f"{DATABASE}.adverse_media_llm"
    try:
        scores = spark.table(table)
    except AnalysisException as error:
        raise RuntimeError(f"{table} not found. Run 1b_adverse_media_llm.py first.") from error
    return scores.groupBy("customer_id").agg(F.max("llm_risk_score").alias("llm_media_risk_score"))


def fetch_latest_model():
    """Load the latest completed training run's model and its alert cut-off."""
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


def scale_to_edd(probability, cutoff):
    """Map probability to 0-100 so that the training run's cut-off lands exactly on EDD_THRESHOLD."""
    cutoff = min(max(cutoff, 1e-6), 1 - 1e-6)
    return F.round(
        F.when(probability < cutoff, probability / cutoff * EDD_THRESHOLD).otherwise(
            EDD_THRESHOLD + (probability - cutoff) / (1 - cutoff) * (100.0 - EDD_THRESHOLD)
        ),
        2,
    )


def main():
    spark = (
        SparkSession.builder.appName("AML_Dual_Engine_Scoring")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "10000")
        .config("spark.sql.adaptive.enabled", "true")
        .enableHiveSupport()
        .getOrCreate()
    )

    try:
        print(f"Loading master feature table from {DATABASE}...")
        features_df = (
            spark.table(f"{DATABASE}.customer_features_base")
            .join(load_llm_media_scores(spark), on="customer_id", how="left")
            .fillna(0.0, subset=["llm_media_risk_score"])
        )

        # 1. Apply Deterministic Rules Matrix
        print("Executing Rules Matrix...")
        ruled_df = apply_rules_engine(features_df)

        # 2. Setup Behavioral ML Engine
        catboost_model, ml_cutoff = fetch_latest_model()
        feature_names = list(catboost_model.feature_names_)
        categorical_names = {feature_names[i] for i in catboost_model.get_cat_feature_indices()}

        required_columns = set(feature_names) | {
            "customer_id", "entity_type", "industry_segment", "sanctions_hit", "pep_status",
        }
        missing_columns = required_columns - set(features_df.columns)
        if missing_columns:
            raise ValueError(f"Feature table is missing required columns: {sorted(missing_columns)}")

        # Same preparation as training: 'Unknown' for missing categories, 0 for missing numbers.
        model_inputs = F.struct(*[
            F.coalesce(F.col(name).cast("string"), F.lit("Unknown")).alias(name)
            if name in categorical_names
            else F.coalesce(F.col(name).cast("double"), F.lit(0.0)).alias(name)
            for name in feature_names
        ])

        # Broadcast the model to worker nodes once instead of shipping it with every task
        broadcast_model = spark.sparkContext.broadcast(catboost_model)

        @F.pandas_udf(DoubleType())
        def predict_probability(features: pd.DataFrame) -> pd.Series:
            model = broadcast_model.value
            return pd.Series(model.predict_proba(features[feature_names])[:, 1])

        print("Executing distributed ML inference via Pandas UDF...")
        scored_df = ruled_df.withColumn("ml_probability", predict_probability(model_inputs)).withColumn(
            "ml_score", scale_to_edd(F.col("ml_probability"), ml_cutoff)
        )

        # 3. Blend Scores and Apply High-Recall Thresholding
        print("Blending scores and identifying EDD alerts...")
        final_df = scored_df.withColumn(
            "final_risk_score",
            F.greatest(F.col("rule_score"), F.col("ml_score"))
        ).withColumn(
            "routing_decision",
            F.when(F.col("final_risk_score") >= EDD_THRESHOLD, "EDD_Queue")
            .otherwise("Standard_Monitoring")
        )

        output_cols = [
            "customer_id", "entity_type", "industry_segment",
            "rule_score", "rule_reason", "llm_media_risk_score", "ml_probability", "ml_score",
            "final_risk_score", "routing_decision"
        ]
        final_scores_df = final_df.select(output_cols)

        # 4. Write back to Cloudera Data Warehouse
        scores_table = f"{DATABASE}.customer_risk_scores"
        print(f"Writing all scores to {scores_table}...")
        final_scores_df.write.mode("overwrite").saveAsTable(scores_table)

        edd_queue_table = f"{DATABASE}.edd_alerts_queue"
        print(f"Routing high-recall alerts to {edd_queue_table}...")

        # Read from materialized table to avoid DAG double-execution
        edd_df = spark.table(scores_table).filter(F.col("routing_decision") == "EDD_Queue")
        edd_df.write.mode("overwrite").saveAsTable(edd_queue_table)

        summary = edd_df.groupBy(
            F.when(F.col("rule_score") >= EDD_THRESHOLD, "rules").otherwise("ml_only").alias("source")
        ).count().collect()
        counts = {row["source"]: row["count"] for row in summary}
        print(
            f"EDD queue: {sum(counts.values())} customers "
            f"({counts.get('rules', 0)} from rules, {counts.get('ml_only', 0)} caught only by ML)."
        )
        print("SUCCESS: Production scoring complete. EDD queue is ready for Agentic Enrichment.")

    finally:
        spark.stop()

if __name__ == "__main__":
    main()

# AML customer risk scoring on Cloudera AI

A demo anti-money-laundering (AML) pipeline for Cloudera AI. It generates
synthetic bank customers, builds behavioural features in Spark, and scores
every customer with two engines:

- **Rules:** sanctions hits, politically exposed persons (PEPs), and severe
  adverse media as judged by an LLM.
- **ML:** a CatBoost model that finds money-laundering behaviour the rules
  cannot see, such as structuring, crypto turnover, outsized cross-border
  wires and shared-IP rings.

The higher of the two scores decides whether a customer goes to the
Enhanced Due Diligence (EDD) queue. An LLM then turns each alert into a
case file, and investigators record their decisions in a review app.

All data is synthetic. About 4% of customers are planted with hidden
laundering behaviour and have no sanctions or PEP flag, so only the ML
engine can find them.

## Setup

1. Create a Cloudera AI project from this repository, using a Python 3
   runtime with the **Spark Runtime Addon** enabled. The addon provides
   PySpark, so do not pip-install it.
2. In a session, run `pip install -r requirements.txt`. That installs
   `catboost`, `mlflow` and `pyarrow`. If `pip show mlflow` shows that
   MLflow is already provided in your workspace, remove it from the file
   first.
3. Deploy an LLM on **Cloudera AI Inference service** for steps 1b and 3,
   for example an instruction-tuned Llama, and note its endpoint URL and
   model ID.
4. For the review app, you need an **Impala virtual warehouse** in Cloudera
   Data Warehouse that uses the same metastore as your Spark jobs. Add it to
   the project as a Cloudera AI data connection, and note the connection
   name.

## Run order

Run each script as a Cloudera AI job, in this order. Each step reads the
previous step's tables, so after changing step 0 or 1, rerun every step
after it.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 0 | `0_database_setup.py` | — | `customers`, `transactions`, `network_logs`, `adverse_media`, `unstructured_notes`, `compliance_feedback`, `synthetic_ground_truth` |
| 1 | `1_feature_engineering.py` | step 0 tables | `customer_features_base` |
| 1b | `1b_adverse_media_llm.py` | `adverse_media` | `adverse_media_llm` |
| 2a | `2a_model_training.py` | `customer_features_base`, `synthetic_ground_truth` | MLflow run `CatBoost_Regular_Scoring` |
| 2b | `2b_risk_scoring.py` | `customer_features_base`, `adverse_media_llm`, latest 2a run | `customer_risk_scores`, `edd_alerts_queue` |
| 3 | `3_edd_enrichment.py` | `edd_alerts_queue`, `customer_features_base`, `network_logs`, `adverse_media_llm`, `unstructured_notes`, latest 2a run | `edd_case_files` |
| App | `app/launch_review_app.py` | `edd_case_files`, `compliance_feedback` (via Impala) | appends to `compliance_feedback` |

All tables are created in the Hive database named by `AML_DATABASE`.
Step 1b needs only step 0, so it can also run alongside step 1.
`aml_llm.py` and `aml_model.py` are shared modules, not steps.

**Review app:** create a Cloudera AI Application with script
`app/launch_review_app.py` and the settings below. Step 3 makes one LLM call
per case, giving a summary, the suspected typology, key indicators with
evidence, a recommended action and a confidence level. The recommendation
is advice only; the investigator's True Positive / False Positive decision
is what gets recorded. Case IDs (`CASE-<customer_id>`) stay the same when
step 3 reruns, so earlier decisions still match their cases.
Each decision also records who made it: the signed-in Cloudera AI user, which
the platform passes to the app. Keep unauthenticated access turned off for
the application, because without a signed-in user the app does not let
anyone record decisions.

Rerunning step 0 recreates `compliance_feedback` and erases recorded
decisions. To add the `investigator_id` column to an existing table and keep
its decisions, run this in Impala instead:
`ALTER TABLE aml_demo_db.compliance_feedback ADD COLUMNS (investigator_id STRING)`.

## Settings

Set these as environment variables on the project, on each job, or on the
application. The two endpoint settings are required for steps 1b and 3, and
one Impala connection setting is required for the app.

| Variable | Used by | Default | Purpose |
|---|---|---|---|
| `AML_DATABASE` | all | `aml_demo_db` | Hive database for all tables |
| `AML_CUSTOMER_COUNT` | 0 | `5000` | Number of customers |
| `AML_TRANSACTION_COUNT` | 0 | `50000` | Target total transactions; the actual total varies with customer activity |
| `AML_NETWORK_COUNT` | 0 | `5000` | Number of login events |
| `AML_FEEDBACK_COUNT` | 0 | `500` | Number of investigator feedback rows |
| `AML_RANDOM_SEED` | 0 | `42` | Seed for reproducible data |
| `AML_CAII_BASE_URL` | 1b, 3 | **required** | Endpoint base URL, e.g. `https://<domain>/namespaces/serving-default/endpoints/<endpoint-name>/v1` |
| `AML_CAII_MODEL` | 1b, 3 | **required** | Model ID served by the endpoint |
| `AML_CAII_API_KEY` | 1b, 3 | — | CDP token. Falls back to `CDP_TOKEN`, then to the session token in `/tmp/jwt` |
| `AML_LLM_MAX_WORKERS` | 1b, 3 | `4` | Parallel LLM requests |
| `AML_EDD_MAX_CASES` | 3 | `0` (all) | Enrich only the N highest-scoring cases, for quick demo runs |
| `AML_IMPALA_CONNECTION` | app | **required**¹ | Name of the Cloudera AI data connection to Impala |
| `AML_IMPALA_HOST` | app | — | ¹Alternative to a data connection: direct Impala host, with optional `AML_IMPALA_PORT` (`443`), `AML_IMPALA_HTTP_PATH` (`cliservice`), `AML_IMPALA_USER` (defaults to `HADOOP_USER_NAME`) and `WORKLOAD_PASSWORD` |
| `AML_MLFLOW_EXPERIMENT` | 2a, 2b | `AML_Behavioral_Scoring` | MLflow experiment name |
| `AML_CATBOOST_TRAINING_SAMPLE_SIZE` | 2a | `100000` | Maximum customers used for training (random sample) |
| `AML_ML_ALERT_F_BETA` | 2a | `2.0` | Weighting for choosing the ML alert cut-off; above 1 favours recall |
| `AML_MLFLOW_REGISTERED_MODEL` | 2a | — | If set, also registers the model in the model registry under this name |

## What to check after a run

- **Step 0** prints how many hidden-risk customers it planted, by typology.
- **Step 1b** prints each article's LLM score, the subject's role (accused,
  victim, cleared and so on) and a one-line rationale.
- **Step 2a** prints test-set metrics, which are also in MLflow. The most
  telling one is `test_planted_recall`, the share of planted customers the
  model flags.
- **Step 2b** prints how many EDD alerts came from the rules and how many
  were caught only by ML.
- **Step 3** prints how many cases it wrote and how many failed enrichment,
  plus the recommended actions split by alert source. Failed cases stay in
  the table, so investigators can still review them without a summary.

## Not built yet

- Training 2a on investigator decisions from `compliance_feedback` instead
  of the synthetic `historic_risk` label.

## Archive

`archive/` holds earlier scoring scripts that the current pipeline has
replaced. They still use the old keyword media score, and they overwrite
`customer_risk_scores`, so do not run them alongside the current pipeline.

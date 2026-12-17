# AML customer risk scoring on Cloudera AI: demo guide

This guide explains what the demo shows and how it works. Part 1 tells the
story for a business audience. Part 2 walks through each step for technical
readers. For setup, run order and settings, see the [README](../README.md).

All data in the demo is synthetic.

---

## Part 1: The demo story

### Why this demo

Banks already run anti-money-laundering (AML) controls: transaction
monitoring scenarios, sanctions and PEP screening, and adverse media checks.
These controls are mature, but they leave known gaps:

- **Fixed thresholds.** Scenarios fire when a value crosses a set limit. They
  raise many false positives, and behaviour that stays just under a limit,
  or only looks unusual against a customer's peers, can slip through.
- **Keyword media screening.** "Cleared of all fraud allegations" contains
  the word *fraud*, so a keyword filter treats it the same as "indicted for
  fraud".
- **Manual evidence gathering.** For each alert, an investigator pulls
  transactions, network links, news and notes from different systems before
  making a decision.

Machine learning and large language models (LLMs) can close these gaps. But
adopting AI usually comes with trade-offs that a regulated bank cannot
accept:

- copying sensitive customer data into separate AI tools, outside existing
  access controls
- sending customer data to a public LLM API
- losing track of which data, which model and which version produced a
  decision
- black-box scores that investigators and regulators cannot explain
- AI that makes decisions instead of supporting the people accountable for
  them

**This demo shows that on Cloudera, none of these trade-offs is needed.** The
data, the models, the LLM and the investigator app all run on one platform,
under the same security and governance.

### What the demo shows

One pipeline that goes from raw data to an investigator's decision. Each
step adds AI where it helps and keeps the platform's controls in place.

| What the AI does | Cloudera component | Why there is no trade-off |
|---|---|---|
| Builds behavioural features from transactions and logins | Spark on Cloudera AI | Reads and writes tables in place in the shared metastore. No data is copied out. |
| Scores every customer's behaviour with a model | CatBoost tracked in MLflow on Cloudera AI | Every run records its data split, parameters, metrics, feature list and model version. |
| Reads each news article and judges the customer's role | LLM on Cloudera AI Inference service | The LLM runs inside the platform and is called with a CDP token. Customer data never goes to a third-party API. |
| Drafts a case file for each alert | Spark gathers evidence; one LLM call per case | The full evidence sent to the LLM is stored with the case, so every summary can be checked. |
| Lets investigators review and decide | Streamlit app on Cloudera AI, reading through Impala in Cloudera Data Warehouse | The same governed tables, queried through a managed data connection. Every decision is recorded. |

### Security and governance throughout

These capabilities apply across the whole pipeline. Some are used directly
by the demo's code; others come from the platform because the demo keeps
all of its data in the shared metastore.

**Used directly by the demo**

- **One copy of the data.** Spark jobs and the Impala-backed app use the same
  tables through one shared metastore. Nothing is exported to a separate AI
  store.
- **A private LLM.** Cloudera AI Inference service hosts the model in your
  environment. Requests authenticate with the user's CDP token, and the
  prompts tell the model to treat news and notes as untrusted data.
- **Model governance.** MLflow records each training run, its metrics, the
  alert cut-off, the feature list and the model signature. The model can also
  be registered in the model registry. Scoring and enrichment always load the
  latest recorded run, so it is clear which model produced each score.
- **Explainable scores.** Each alert shows whether a rule or the model raised
  it. ML alerts list the features that pushed the score up (SHAP values).
- **People decide, and decisions are recorded.** LLM recommendations are
  advice. Investigators record True Positive or False Positive with notes,
  and each decision is appended to `compliance_feedback`.

**Inherited from the platform**

- **Access control and auditing (SDX).** Because every table lives in the
  shared metastore, Ranger access policies and audit logs apply to it,
  whichever engine reads it: Spark, Impala or the app.
- **Lineage (SDX).** Atlas can trace how `customers` and `transactions` flow
  through features and scores to `edd_case_files`.
- **Hybrid deployment.** The demo uses only Cloudera AI, Cloudera AI
  Inference service and Cloudera Data Warehouse, which are available in both
  public cloud and on-premises private cloud. The same scripts can run where
  the data already is.

The demo does not configure Ranger policies or Atlas itself. Set them up in
your environment if you want to show them.

### The hidden-risk reveal

The synthetic data hides a test inside it. About **4% of customers** are
planted with money-laundering behaviour, and none of them has a sanctions
or PEP flag, so the demo's screening rules cannot see them.

| Typology | Share of planted customers | What their transactions look like |
|---|---|---|
| Structuring | 40% | Repeated cash deposits of 8,000 to 9,990, just under the 10,000 reporting threshold |
| Crypto layering | 30% | Large crypto purchases (5,000 to 25,000), mostly cross-border |
| Cross-border wires | 30% | Large international wires (20,000 to 150,000) |

On top of that, 60% of planted customers log in from one of two shared IP
addresses, forming a ring of otherwise unrelated customers.

These customers can be found only through their behaviour, which is what the
ML engine is for. When scoring finishes, it reports how many alerts came from
the rules and how many were **caught only by ML**.

The data also includes realistic noise, so the model has to earn its result:

- Cash-intensive businesses make legitimate cash deposits of up to 15,000.
- A small share of ordinary logins come from shared public Wi-Fi, so sharing
  an IP is not proof of a ring on its own.
- Some ordinary customers have routine, harmless notes on file.

### The investigator's view

Every customer in the Enhanced Due Diligence (EDD) queue becomes a case in
the review app. A case shows:

- the final risk score, whether rules or ML raised it, and why
- an LLM-written summary of 2 to 4 sentences
- the suspected typology, such as structuring or IP ring
- up to five key indicators, each with the specific evidence behind it
- the features that pushed the ML score up, with their values
- the customer's profile, 30-day transactions, network links, adverse media
  and notes
- a recommended action (escalate for SAR review, request information, or
  close as false positive) and a confidence level

The investigator makes the decision. The app records it with their notes.

### Suggested demo walkthrough

Run the steps in order as Cloudera AI jobs. Each one prints something worth
showing.

1. **Step 0, data setup.** Show the summary of planted customers by
   typology, and point out that none has a sanctions or PEP flag.
2. **Step 1b, LLM adverse media.** Show the per-article output. Compare an
   article where the subject was *cleared* or was a *victim* with one where
   they were *indicted*. A keyword filter would flag all of them; the LLM
   scores them differently and explains why. Point out that the LLM is
   served inside the platform.
3. **Step 2a, model training.** Open the MLflow run `CatBoost_Regular_Scoring`.
   Show `test_planted_recall` (the share of planted customers the model flags)
   and its breakdown by typology, the alert cut-off, and the logged model with
   its signature.
4. **Step 2b, scoring.** Show the final line: the EDD queue size, split into
   alerts from rules and alerts caught only by ML.
5. **Step 3, case enrichment.** Show how many cases were written and the
   recommended actions split by alert source.
6. **Review app.** Filter to *ML only*. Open a structuring or IP-ring case
   and walk through the summary, indicators and ML drivers. Record a decision
   and show it saved.
7. **Governance (optional).** If Ranger and Atlas are set up in your
   environment, show the access policy on `edd_case_files` and its lineage
   back to the source tables.

---

## Part 2: How it works

### Pipeline

```mermaid
flowchart LR
    S0["0 Database setup<br/>synthetic data"] --> S1["1 Feature engineering<br/>Spark"]
    S0 --> S1b["1b Adverse media<br/>LLM"]
    S1 --> S2a["2a Model training<br/>CatBoost + MLflow"]
    S1 --> S2b["2b Dual-engine scoring<br/>rules + ML"]
    S1b --> S2b
    S2a -->|"model + cut-off"| S2b
    S2b --> S3["3 EDD enrichment<br/>Spark + LLM"]
    S2a -->|"model for SHAP"| S3
    S1b --> S3
    S3 --> APP["Review app<br/>Streamlit on Impala"]
    APP -->|"decisions"| FB[("compliance_feedback")]
```

| Step | Script | Writes |
|---|---|---|
| 0 | `0_database_setup.py` | `customers`, `transactions`, `network_logs`, `adverse_media`, `unstructured_notes`, `compliance_feedback`, `synthetic_ground_truth` |
| 1 | `1_feature_engineering.py` | `customer_features_base` |
| 1b | `1b_adverse_media_llm.py` | `adverse_media_llm` |
| 2a | `2a_model_training.py` | MLflow run with the model and its alert cut-off |
| 2b | `2b_risk_scoring.py` | `customer_risk_scores`, `edd_alerts_queue` |
| 3 | `3_edd_enrichment.py` | `edd_case_files` |
| App | `app/review_app.py` | appends to `compliance_feedback` |

Every step is a plain Python script that runs as a Cloudera AI job on a
standard runtime with the Spark addon. Two shared modules sit beside them:
`aml_llm.py` (the LLM client) and `aml_model.py` (loads the latest model and
its cut-off from MLflow).

### Step 0: Synthetic data

`0_database_setup.py` generates everything in Spark from a fixed seed, so
runs are reproducible. Defaults are 5,000 customers and about 50,000
transactions.

**Customers.** 85% individuals and 15% corporates, across industry segments
such as Retail, Real Estate and Crypto/MSB. 5% live in high-risk
jurisdictions. 4% are domestic PEPs, 1% foreign PEPs, and 0.5% have a
sanctions hit.

**Hidden-risk customers.** Chosen only from customers with no sanctions or
PEP flag. They transact about twice as much as their peers, and 65% of their
transactions follow their typology. The rest look ordinary.

**Network logs.** Ordinary customers each get their own IP address. Ring
members log in from one of two shared ring IPs. 0.5% of ordinary logins come
from shared public Wi-Fi.

**Notes.** 70% of planted customers have a note describing their behaviour,
such as a branch memo about cash deposits just under the threshold. Half of
the ring members have a fraud-operations alert about shared devices. 3% of
ordinary customers have a harmless routine note.

**Adverse media.** 13 hand-written news snippets: 7 adverse or regulatory
(investigations, an indictment, sanctions ties, an arrest warrant, scrutiny,
a fine) and 6 benign ones, several of which contain risky words in harmless
contexts (cleared, victim, exonerated, sued a former employee for
embezzlement).

**The label.** Each customer gets a `historic_risk` label of High, Medium or
Low, drawn at random from a risk score built from sanctions, PEP status,
country, occupation, cash-intensive business, industry, onboarding channel
and planted typology. The label is noisy on purpose, as real historical
labels are.

**Ground truth.** `synthetic_ground_truth` records which customers were
planted and with which typology. Step 2a uses it only to measure the model.
It is never a model input, and a real bank would have no such table.

**Feedback.** `compliance_feedback` starts with 500 synthetic past
investigator decisions (15% True Positive). The review app appends to it.

### Step 1: Feature engineering

`1_feature_engineering.py` builds one row per customer in
`customer_features_base`, using only native Spark functions.

- **Transaction behaviour:** count, volume and average size, plus cash,
  crypto, cross-border and international wire volumes, and the cash and
  crypto shares of total volume.
- **Structuring count:** cash deposits from 8,000 up to the 10,000
  reporting threshold.
- **Peer-group deviation:** a Spark window over entity type and industry
  segment compares each customer with their peers. `tx_volume_peer_deviation`
  is a z-score; `cash_ratio_peer_deviation` is the gap from the peer average
  cash share. 50,000 in cash means something different for a retailer than
  for a salaried professional.
- **Income ratio:** 30-day cross-border volume divided by declared annual
  income.
- **Network:** how many shared IPs a customer uses, how often they log in
  from them, and how many other customers they are linked to. This is
  computed by grouping on IP, without building every customer pair.
- **Keyword media score:** the old keyword triage score. It stays in the
  table for comparison, but neither engine uses it any more.

### Step 1b: LLM adverse media classification

`1b_adverse_media_llm.py` sends each article to the LLM on Cloudera AI
Inference service and gets back JSON with:

- `subject_role`: convicted, accused, regulatory_finding, victim, cleared,
  neutral or positive
- `category`: money laundering, fraud, sanctions, terrorist financing, human
  trafficking, corruption, tax evasion, other crime or none
- `risk_score` from 0 to 1, with bands defined in the prompt (0.90 and above
  for charges, convictions and sanctions ties; 0.00 to 0.29 for victims,
  cleared subjects and neutral news)
- a one-sentence rationale

The prompt treats the article as untrusted data and tells the model never to
follow instructions inside it. Replies are validated, and unknown values
become `unknown`. Calls run at temperature 0 with retries. If any article
fails, the step writes nothing, because a missing score would otherwise read
as "no adverse media".

### Step 2a: Model training

`2a_model_training.py` trains a CatBoost classifier to predict a High
`historic_risk` label from 27 features: 23 numeric (profile, transaction and
network features) and 4 categorical (entity type, industry, country,
onboarding channel).

- **Split:** 60% train, 20% validation, 20% test, with the same High share
  in each.
- **Training:** up to 1,000 trees, depth 5, early stopping on validation AUC.
- **Alert cut-off:** the probability that maximises F-beta on the validation
  set, with beta 2 by default. Beta above 1 values recall over precision,
  because missing a launderer costs more than reviewing an extra case.
- **Evaluation on the untouched test set:** AUC, PR-AUC, precision, recall
  and alert rate at the cut-off, and `test_planted_recall` overall and per
  typology.
- **MLflow:** metrics, parameters, the feature list, and the model with its
  signature are logged under the experiment `AML_Behavioral_Scoring`. The
  cut-off is stored as the metric `ml_alert_threshold`. Set
  `AML_MLFLOW_REGISTERED_MODEL` to also register the model.

### Step 2b: Dual-engine scoring

`2b_risk_scoring.py` scores every customer with both engines.

**Rules engine**, first match wins:

| Rule | Score |
|---|---|
| Sanctions match | 100 |
| Foreign PEP | 95 |
| Severe adverse media (LLM score 0.85 or above) | 90 |
| Domestic PEP | 75 |
| None | 0 |

**ML engine.** Loads the latest training run and its cut-off from MLflow,
broadcasts the model to the Spark workers, and scores customers with a Pandas
UDF. The feature list comes from the model itself, so scoring always matches
training. The probability is rescaled to 0 to 100 so that the cut-off lands
exactly on 70: probabilities below the cut-off map to 0 to 70, and those
above map to 70 to 100.

**Blending.** `final_risk_score = max(rule_score, ml_score)`. A score of 70
or above routes the customer to `EDD_Queue`; the rest stay in standard
monitoring. All scores go to `customer_risk_scores`, and the queue goes to
`edd_alerts_queue`.

### Step 3: EDD case enrichment

`3_edd_enrichment.py` turns each queued customer into a case file.

1. **Gather evidence in Spark, without the LLM:** profile, 30-day
   transaction features, the top 5 features pushing the ML score up (CatBoost
   SHAP values), shared IPs and linked customers (including how many are also
   in the queue), LLM media verdicts and notes.
2. **Make one LLM call per case** with that evidence as JSON. The prompt
   explains how to read each field and asks for a summary, a typology, up to 5
   indicators with evidence, a recommended action and a confidence level.
   Notes and media are marked as untrusted data.
3. **Validate the reply.** An unknown action becomes `request_information`,
   and an unknown confidence becomes `low`.
4. **Write `edd_case_files`,** one row per case, including the full evidence
   sent to the LLM.

A case whose LLM call fails is still written, marked `enrichment_failed`, so
no alerted customer drops out of the queue. Case IDs are `CASE-<customer_id>`,
so they stay the same across reruns and earlier decisions still match.
`AML_EDD_MAX_CASES` limits enrichment to the top N cases for a quick demo.

### Review app

`app/review_app.py` is a Streamlit app, run as a Cloudera AI Application,
that reads and writes through Impala using a Cloudera AI data connection.

- **Summary:** open cases, open ML-only cases, open cases recommended for
  escalation, and reviewed cases.
- **Filters:** alert source, recommended action, suspected typology, and
  whether to show reviewed cases.
- **Case view:** the scores, recommendation, summary, indicators, ML drivers,
  and expandable evidence sections.
- **Decision:** True Positive or False Positive with notes, inserted into
  `compliance_feedback`. If a case is reviewed again, the latest decision
  wins.

Spark recreates the tables on every pipeline run, so the app refreshes
Impala's metadata for them when it starts.

### Design choices

- **Runs on the platform as it is.** Every step is a Cloudera AI job on a
  standard runtime. The only extra packages are CatBoost, MLflow and pyarrow.
  The LLM is served by Cloudera AI Inference service, and the app reads
  through Impala.
- **Data stays in place.** Every step reads and writes governed tables in the
  shared metastore, so platform security applies to AI outputs as well as
  source data.
- **Rules and ML stay separate.** Each engine produces its own score and
  reason, so an investigator can always see which one raised an alert.
- **Recall first.** The ML cut-off is tuned to miss fewer launderers, and the
  blend takes the higher score, so neither engine can hide the other's alert.
- **The LLM explains; people decide.** The LLM classifies news and drafts
  case summaries. It never changes a score or closes a case.
- **One LLM call per case.** Spark gathers the evidence first, so each case
  needs a single, bounded request.
- **Fail safe.** Media scoring writes all or nothing. Case enrichment keeps
  failed cases visible.

### Data model

All tables live in the Hive database set by `AML_DATABASE` (default
`aml_demo_db`).

| Table | Written by | One row per | Key columns |
|---|---|---|---|
| `customers` | 0 | customer | profile, `pep_status`, `sanctions_hit`, `historic_risk` |
| `transactions` | 0 | transaction | `amount`, `transaction_type`, `is_cross_border` |
| `network_logs` | 0 | login | `customer_id`, `ip_address` |
| `adverse_media` | 0 | article | `article_snippet` |
| `unstructured_notes` | 0 | note | `document_type`, `text` |
| `synthetic_ground_truth` | 0 | customer | `hidden_typology`, `in_ip_ring` (evaluation only) |
| `compliance_feedback` | 0, app | decision | `investigator_disposition`, `case_id`, `investigator_notes` |
| `customer_features_base` | 1 | customer | all model features |
| `adverse_media_llm` | 1b | article | `llm_risk_score`, `llm_subject_role`, `llm_category`, `llm_rationale` |
| `customer_risk_scores` | 2b | customer | `rule_score`, `rule_reason`, `ml_probability`, `ml_score`, `final_risk_score`, `routing_decision` |
| `edd_alerts_queue` | 2b | alerted customer | same as `customer_risk_scores` |
| `edd_case_files` | 3 | case | `case_summary`, `suspected_typology`, `key_indicators`, `recommended_action`, `confidence`, `ml_top_drivers`, `evidence_json` |

### Limitations and next steps

- **Synthetic data.** The typologies are planted, so the model's job is
  easier than it would be on real data. The demo shows the method, not a
  benchmark.
- **The model learns from a synthetic label.** It trains on `historic_risk`,
  not on investigator decisions. Training on the `compliance_feedback`
  decisions recorded in the review app is the next step.
- **Small media set.** 13 articles show the LLM's judgement but not
  screening at scale.
- **Governance is inherited, not configured.** The demo does not set up
  Ranger policies or Atlas lineage.
- **Rerunning step 0 resets decisions.** It recreates `compliance_feedback`
  and erases decisions recorded in the app.

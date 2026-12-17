"""
EDD case review app (Streamlit, run as a Cloudera AI Application).

Investigators work through the case files written by 3_edd_enrichment.py and
record a decision for each case. Decisions are appended to compliance_feedback.
All reads and writes go through Impala.

Each decision records the signed-in user, which Cloudera AI passes to the app
in the REMOTE-USER header. If the header is missing (for example, when the
application allows unauthenticated access), the app shows cases but does not
let anyone record a decision.

Connection settings (environment variables), either:
  AML_IMPALA_CONNECTION  Name of a Cloudera AI data connection to an Impala
                         virtual warehouse (recommended), or
  AML_IMPALA_HOST        Impala host for a direct connection, with optional
                         AML_IMPALA_PORT (443), AML_IMPALA_HTTP_PATH (cliservice),
                         AML_IMPALA_USER (default HADOOP_USER_NAME) and
                         WORKLOAD_PASSWORD (your CDP workload password).
  AML_DATABASE           Database holding the tables (default aml_demo_db)
"""

import json
import os
import re
import uuid
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

DATABASE = os.getenv("AML_DATABASE", "aml_demo_db")
if not re.fullmatch(r"\w+", DATABASE):
    raise ValueError(f"Invalid database name: {DATABASE!r}")
CASES_TABLE = f"{DATABASE}.edd_case_files"
FEEDBACK_TABLE = f"{DATABASE}.compliance_feedback"
DISPOSITIONS = ["True Positive", "False Positive"]
ACTION_LABELS = {
    "escalate_for_SAR_review": "Escalate for SAR review",
    "request_information": "Request information",
    "close_false_positive": "Close as false positive",
}


@st.cache_resource
def get_connection():
    connection_name = os.getenv("AML_IMPALA_CONNECTION")
    if connection_name:
        import cml.data_v1 as cmldata

        connection = cmldata.get_connection(connection_name).get_base_connection()
    elif os.getenv("AML_IMPALA_HOST"):
        from impala.dbapi import connect

        connection = connect(
            host=os.environ["AML_IMPALA_HOST"],
            port=int(os.getenv("AML_IMPALA_PORT", "443")),
            use_http_transport=True,
            http_path=os.getenv("AML_IMPALA_HTTP_PATH", "cliservice"),
            use_ssl=True,
            auth_mechanism="LDAP",
            user=os.getenv("AML_IMPALA_USER", os.getenv("HADOOP_USER_NAME")),
            password=os.getenv("WORKLOAD_PASSWORD"),
        )
    else:
        raise RuntimeError("Set AML_IMPALA_CONNECTION (a Cloudera AI data connection) or AML_IMPALA_HOST.")

    # Spark recreates these tables on every pipeline run, so refresh Impala's view of them once per app start.
    cursor = connection.cursor()
    for table in (CASES_TABLE, FEEDBACK_TABLE):
        cursor.execute(f"INVALIDATE METADATA {table}")
    cursor.close()
    return connection


def run_query(sql, parameters=None, fetch=True):
    """Run SQL on Impala, reconnecting once if the cached connection has dropped."""
    for attempt in range(2):
        try:
            cursor = get_connection().cursor()
            try:
                cursor.execute(sql, parameters)
                if not fetch:
                    return None
                columns = [column[0] for column in cursor.description]
                return pd.DataFrame(cursor.fetchall(), columns=columns)
            finally:
                cursor.close()
        except Exception:
            if attempt == 1:
                raise
            get_connection.clear()


def current_investigator():
    """The signed-in Cloudera AI user, from the header the platform adds to app requests."""
    user = (st.context.headers.get("REMOTE-USER") or "").strip()
    return user or None


@st.cache_data(ttl=300)
def load_cases():
    return run_query(
        f"""SELECT case_id, customer_id, alert_source, rule_reason, final_risk_score, ml_score,
                   enrichment_status, enrichment_error, case_summary, suspected_typology,
                   key_indicators, recommended_action, confidence, ml_top_drivers, evidence_json,
                   llm_model, enriched_at
            FROM {CASES_TABLE}
            ORDER BY final_risk_score DESC, case_id"""
    )


@st.cache_data(ttl=60)
def load_decisions():
    decisions = run_query(
        f"""SELECT alert_id, case_id, investigator_disposition, review_date, investigator_notes,
                   investigator_id
            FROM {FEEDBACK_TABLE}
            WHERE case_id IS NOT NULL"""
    )
    # alert_id starts with a timestamp, so the last one per case is the latest decision.
    return decisions.sort_values("alert_id").drop_duplicates("case_id", keep="last")


def record_decision(case, disposition, notes, investigator):
    now = datetime.now(timezone.utc)
    run_query(
        f"""INSERT INTO {FEEDBACK_TABLE}
                (alert_id, customer_id, investigator_disposition, review_date, case_id, investigator_notes,
                 investigator_id)
            VALUES (%(alert_id)s, %(customer_id)s, %(disposition)s, %(review_date)s, %(case_id)s, %(notes)s,
                    %(investigator)s)""",
        {
            "alert_id": f"REV-{now:%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}",
            "customer_id": case["customer_id"],
            "disposition": disposition,
            "review_date": f"{now:%Y-%m-%d}",
            "case_id": case["case_id"],
            "notes": notes.strip()[:2000] or None,
            "investigator": investigator,
        },
        fetch=False,
    )
    load_decisions.clear()


def parse_json(text, default):
    try:
        return json.loads(text) if text else default
    except (TypeError, ValueError):
        return default


def show_case(case, decision, investigator):
    evidence = parse_json(case["evidence_json"], {})
    st.subheader(f"{case['case_id']} · {case['customer_id']}")

    columns = st.columns(4)
    columns[0].metric("Final risk score", f"{case['final_risk_score']:.1f}")
    columns[1].metric("Alert source", "Rules" if case["alert_source"] == "rules" else "ML only")
    columns[2].metric("Rule reason", case["rule_reason"])
    columns[3].metric("ML score", f"{case['ml_score']:.1f}")

    if case["enrichment_status"] != "enriched":
        st.warning(f"The LLM could not enrich this case: {case['enrichment_error']}. Review the evidence directly.")
    else:
        st.markdown(f"**Recommendation:** {ACTION_LABELS.get(case['recommended_action'], case['recommended_action'])} "
                    f"(confidence: {case['confidence']}) · **Suspected typology:** {case['suspected_typology']}")
        st.write(case["case_summary"])
        indicators = parse_json(case["key_indicators"], [])
        if indicators:
            st.markdown("**Key indicators**")
            st.table(pd.DataFrame(indicators))
        st.caption(f"Generated by {case['llm_model']} at {case['enriched_at']} UTC. Advice only: you make the decision.")

    drivers = parse_json(case["ml_top_drivers"], [])
    if drivers:
        st.markdown("**What pushed the ML score up**")
        st.table(pd.DataFrame(drivers))

    with st.expander("Customer profile and 30-day transactions"):
        st.json({"customer": evidence.get("customer", {}), "transactions_30d": evidence.get("transactions_30d", {})})
    with st.expander(f"Network links ({evidence.get('network', {}).get('linked_customer_count', 0)} linked customers)"):
        st.json(evidence.get("network", {}))
    with st.expander(f"Adverse media ({len(evidence.get('adverse_media', []))})"):
        for article in evidence.get("adverse_media", []):
            st.markdown(f"- {article.get('article_snippet')}  \n  LLM score {article.get('llm_risk_score')}, "
                        f"role {article.get('llm_subject_role')}: {article.get('llm_rationale')}")
    with st.expander(f"Notes ({len(evidence.get('notes', []))})"):
        for note in evidence.get("notes", []):
            st.markdown(f"- **{note.get('document_type')}:** {note.get('text')}")

    st.divider()
    if decision is not None:
        st.info(f"Last decision: **{decision['investigator_disposition']}** on {decision['review_date']}"
                f" by {decision['investigator_id'] or 'unknown'}"
                + (f". Notes: {decision['investigator_notes']}" if decision["investigator_notes"] else ""))

    if investigator is None:
        st.warning("You can't record decisions because the app can't tell who you are. "
                   "Turn off unauthenticated access for this application in Cloudera AI.")
        return

    with st.form(f"decision-{case['case_id']}", clear_on_submit=True):
        st.markdown("**Record your decision**")
        disposition = st.radio("Disposition", DISPOSITIONS, horizontal=True, index=None)
        notes = st.text_area("Notes", placeholder="What you checked and why you decided this")
        if st.form_submit_button("Save decision"):
            if disposition is None:
                st.error("Choose True Positive or False Positive first.")
                return
            record_decision(case, disposition, notes, investigator)
            st.success(f"Saved {disposition} for {case['case_id']}.")
            st.rerun()


def main():
    st.set_page_config(page_title="EDD case review", layout="wide")
    st.title("EDD case review")
    investigator = current_investigator()

    try:
        cases = load_cases()
        decisions = load_decisions()
    except Exception as error:
        st.error(f"Could not read from Impala: {error}")
        st.stop()

    if cases.empty:
        st.info(f"No cases in {CASES_TABLE}. Run 3_edd_enrichment.py first.")
        st.stop()

    cases = cases.merge(
        decisions[["case_id", "investigator_disposition"]], on="case_id", how="left"
    ).rename(columns={"investigator_disposition": "decision"})

    with st.sidebar:
        if investigator:
            st.caption(f"Signed in as **{investigator}**")
        else:
            st.warning("Not signed in: decisions are disabled.")
        st.header("Filters")
        sources = st.multiselect("Alert source", ["rules", "ml_only"], default=["rules", "ml_only"])
        actions = st.multiselect(
            "Recommended action", sorted(cases["recommended_action"].dropna().unique()),
            format_func=lambda action: ACTION_LABELS.get(action, action),
        )
        typologies = st.multiselect("Suspected typology", sorted(cases["suspected_typology"].dropna().unique()))
        show_reviewed = st.checkbox("Show reviewed cases", value=False)
        if st.button("Reload data"):
            load_cases.clear()
            load_decisions.clear()
            st.rerun()

    view = cases[cases["alert_source"].isin(sources)]
    if actions:
        view = view[view["recommended_action"].isin(actions)]
    if typologies:
        view = view[view["suspected_typology"].isin(typologies)]
    if not show_reviewed:
        view = view[view["decision"].isna()]

    open_cases = cases[cases["decision"].isna()]
    columns = st.columns(4)
    columns[0].metric("Open cases", len(open_cases))
    columns[1].metric("Open, ML only", int((open_cases["alert_source"] == "ml_only").sum()))
    columns[2].metric("Open, recommended escalation",
                      int((open_cases["recommended_action"] == "escalate_for_SAR_review").sum()))
    columns[3].metric("Reviewed", int(cases["decision"].notna().sum()))

    st.dataframe(
        view[["case_id", "customer_id", "alert_source", "rule_reason", "final_risk_score",
              "suspected_typology", "recommended_action", "confidence", "decision"]],
        hide_index=True,
        use_container_width=True,
    )
    if view.empty:
        st.info("No cases match these filters.")
        return

    case_id = st.selectbox(
        "Open a case",
        view["case_id"].tolist(),
        format_func=lambda cid: (
            lambda row: f"{cid} · {row['customer_id']} · score {row['final_risk_score']:.1f} · "
                        f"{ACTION_LABELS.get(row['recommended_action'], row['enrichment_status'])}"
        )(view.set_index("case_id").loc[cid]),
    )
    case = cases[cases["case_id"] == case_id].iloc[0]
    match = decisions[decisions["case_id"] == case_id]
    show_case(case, match.iloc[0] if not match.empty else None, investigator)


main()

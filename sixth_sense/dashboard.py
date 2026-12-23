import pandas as pd
import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Sixth Sense AI",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
}
[data-testid="stMetric"] {
    border: 1px solid #64748b55;
    border-radius: 14px;
    padding: 18px;
}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ Sixth Sense AI")
st.caption("Machine Learning Intelligence & Reliability Platform")


def fetch(endpoint, optional=False):
    try:
        response = requests.get(API + endpoint, timeout=15)

        if optional and response.status_code == 404:
            return None

        response.raise_for_status()
        return response.json()

    except requests.RequestException:
        st.error("Unable to retrieve report. Check the FastAPI server.")
        return None

mode = st.sidebar.radio(
    "Workspace",
    ["Demo scenarios", "Upload CSV"]
)

if mode == "Upload CSV":
    import hashlib
    import json

    st.header("Custom Dataset Monitoring")

    st.caption(
        "Upload customer data matching our model's schema. "
        "Maximum 5000 records and 2 MB."
    )

    template = (
        "customer_id,tenure_months,monthly_charges,"
        "support_tickets,late_payments,contract_type,churned\n"
        "NEW-001,12,65.5,2,1,monthly,0\n"
    )

    st.download_button(
        "Download CSV template",
        template,
        file_name="customer_template.csv"
    )

    uploaded = st.file_uploader(
        "Upload customer dataset",
        type=["csv"]
    )

    include_ai = st.checkbox("Include AI investigation")

    if uploaded is None:
        st.session_state.pop("custom_result", None)
        st.stop()

    payload = uploaded.getvalue()

    if len(payload) > 2 * 1024 * 1024:
        st.error("File exceeds the 2 MB limit.")
        st.stop()

    fingerprint = hashlib.sha256(payload).hexdigest()

    if st.button("Analyze Dataset", type="primary"):
        st.session_state.pop("custom_result", None)

        with st.spinner("Monitoring dataset..."):
            try:
                response = requests.post(
                    API + "/monitor",
                    params={"include_ai": include_ai},
                    data=payload,
                    headers={"Content-Type": "text/csv"},
                    timeout=200
                )

                response.raise_for_status()

                st.session_state.custom_result = {
                    "fingerprint": fingerprint,
                    "include_ai": include_ai,
                    "result": response.json()
                }

            except requests.RequestException as error:
                st.error(f"Analysis failed: {error}")

    saved = st.session_state.get("custom_result")

    if (
        saved
        and saved["fingerprint"] == fingerprint
        and saved["include_ai"] == include_ai
    ):
        result = saved["result"]
        report = result["report"]

        evidence = report["evidence"]
        quality = evidence["quality"]
        drift = evidence["drift"]
        performance = evidence["performance"]

        a, b, c = st.columns(3)

        a.metric("Records", quality["total_rows"])
        b.metric("Data Quality", quality["status"])
        c.metric("Severity", report["severity"])

        st.subheader("Incident: " + report["incident"])

        st.write("Drift status:", drift["status"])
        st.write("Performance status:", performance["status"])

        if quality["issues"]:
            st.subheader("Data Quality Issues")
            st.dataframe(pd.DataFrame(quality["issues"]))

        if drift.get("features"):
            st.subheader("Feature Drift")
            df = pd.DataFrame(drift["features"])
            st.bar_chart(df.set_index("feature")["effect_size"])
            st.dataframe(df)

        if performance.get("metrics"):
            st.subheader("Model Performance")
            st.json(performance["metrics"])

        st.subheader("Recommended Actions")

        for action in report["recommended_actions"]:
            st.write("• " + action)

        if result["analysis"]:
            st.subheader("AI Investigation")
            st.json(result["analysis"])
            st.caption("AI hypotheses require human verification.")

        with st.expander("Complete Monitoring Report"):
            st.json(report)

        st.download_button(
            "Download Analysis Report",
            json.dumps(result, indent=4),
            file_name="monitoring_report.json",
            mime="application/json"
        )

    st.stop()
reports = fetch("/incidents")

if not reports:
    st.stop()

labels = {
    "healthy": "Healthy — Unlabeled",
    "healthy_labeled": "Healthy — Labeled",
    "drifted": "Data Drift",
    "corrupted": "Corrupted Data",
    "degraded_labeled": "Model Degradation"
}

st.sidebar.header("Monitoring Controls")

scenario = st.sidebar.selectbox(
    "Select monitoring scenario",
    list(reports),
    format_func=lambda name: labels.get(name, name)
)

report = reports[scenario]
evidence = report["evidence"]

quality = evidence["quality"]
drift = evidence["drift"]
performance = evidence["performance"]

severity = report["severity"]

st.subheader(labels.get(scenario, scenario))

a, b, c, d = st.columns(4)

a.metric("Records", quality["total_rows"])
b.metric("Data Quality", quality["status"])
c.metric(
    "Drifted Features",
    "N/A" if drift["status"] in ("BLOCKED", "INCONCLUSIVE")
    else len(drift.get("drifted_features", []))
)
d.metric("Severity", severity)

incident = report["incident"].replace("_", " ").title()

if severity == "HIGH":
    st.error(incident)
elif severity == "MEDIUM":
    st.warning(incident)
else:
    st.info(incident)

overview, data, model, ai, mlops = st.tabs([
    "Overview", "Data & Drift", "Model Performance",
    "AI Investigation", "MLOps"
])

with overview:
    st.subheader("Incident Overview")

    for finding in report["findings"]:
        st.write(finding)

    st.subheader("Recommended Actions")

    for action in report["recommended_actions"]:
        st.write("• " + action)

    st.subheader("Monitoring Summary")

    rows = []

    for name, entry in reports.items():
        rows.append({
            "Scenario": labels.get(name, name),
            "Incident": entry["incident"],
            "Severity": entry["severity"]
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )

with data:
    st.subheader("Data Quality")
    st.metric("Affected Records", quality["affected_rows"])

    if quality["issues"]:
        st.dataframe(pd.DataFrame(quality["issues"]))
    else:
        st.success("No row-level quality issues detected.")

    st.subheader("Feature Drift")
    st.write(drift["status"])

    features = drift.get("features", [])

    if features:
        df = pd.DataFrame(features)
        st.bar_chart(df.set_index("feature")["effect_size"])
        st.dataframe(df, hide_index=True)

    with st.expander("Complete Data Quality Report"):
        st.json(quality)

with model:
    st.subheader("Performance Monitoring")

    st.write(performance["status"])

    baseline = fetch("/baseline")

    if baseline:
        metrics = pd.DataFrame({
            "Logistic Regression": baseline["logistic_regression"],
            "Majority Baseline": baseline["majority_baseline"]
        })

        st.bar_chart(metrics.loc[
            ["accuracy", "precision", "recall", "f1", "roc_auc"]
        ].astype(float))

    if performance.get("metrics"):
        st.subheader("Current Performance")
        st.json(performance["metrics"])
    else:
        st.info("Current performance metrics are unavailable.")

    with st.expander("Prediction Monitoring"):
        st.json(performance.get("prediction_monitor", {}))

with ai:
    st.subheader("Agentic AI Investigation")

    result = fetch(
        f"/investigations/{scenario}",
        optional=True
    )

    if st.button("Run AI Investigation", type="primary"):
        with st.spinner("Investigating monitoring evidence..."):
            try:
                response = requests.post(
                    API + f"/investigations/{scenario}",
                    timeout=200
                )
                response.raise_for_status()
                result = response.json()

            except requests.RequestException:
                st.error("Investigation request failed.")

    if result:
        analysis = result["analysis"]

        st.write("Source:", analysis["source"])
        st.write(analysis["summary"])

        st.subheader("Hypotheses")

        for hypothesis in analysis["hypotheses"]:
            st.write("• " + hypothesis)

        st.subheader("Recommended Checks")

        for check in analysis["next_checks"]:
            st.write("• " + check)

        st.caption("AI hypotheses require human verification.")
    else:
        st.info("Run an investigation to generate a report.")

with mlops:
    st.subheader("Champion vs Challenger")

    retraining = fetch("/retraining")

    if retraining:
        comparison = retraining["comparison"]
        st.write("Candidate:", retraining["version"])
        st.write("Decision:", comparison["decision"])

        df = pd.DataFrame({
            "Champion": retraining["champion"],
            "Challenger": retraining["challenger"]
        })

        st.bar_chart(df.loc[
            ["accuracy", "precision", "recall", "f1", "roc_auc"]
        ].astype(float), stack=False)
        st.json(comparison)
        st.caption("Model replacement requires human approval.")
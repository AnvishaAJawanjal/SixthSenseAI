import json
from pathlib import Path

import joblib
import pandas as pd

from sixth_sense.data_quality import assess_quality
from sixth_sense.drift_detection import detect_drift
from sixth_sense.performance_monitor import monitor_performance


def investigate(quality, drift, performance):
    findings = []
    actions = []
    severity = "LOW"
    incident = "NO_INCIDENT_DETECTED"

    if quality["status"] != "PASS":
        severity = "HIGH"
        incident = "DATA_QUALITY_FAILURE"
        findings.append("Input data failed quality validation.")
        actions.append("Correct invalid records before inference.")

    else:
        if drift["status"] == "DRIFT_DETECTED":
            severity = "MEDIUM"
            incident = "DATA_DRIFT"
            findings.append({
                "drifted_features": drift["drifted_features"]
            })
            actions.append("Investigate feature distribution changes.")

        prediction = performance.get("prediction_monitor", {})

        if prediction.get("prediction_shift"):
            severity = "MEDIUM"

            if incident == "NO_INCIDENT_DETECTED":
                incident = "PREDICTION_SHIFT"

            findings.append("Prediction distribution has shifted.")
            actions.append("Review model predictions.")

        if performance["status"] == "DEGRADATION_DETECTED":
            severity = "HIGH"
            incident = "MODEL_DEGRADATION"
            findings.append({
                "degraded_metrics": performance["degraded_metrics"]
            })
            actions.append("Evaluate model and investigate retraining.")

        elif performance["status"] == "LABELS_UNAVAILABLE":
            findings.append("Actual model performance is unverified.")
            actions.append("Collect ground-truth labels.")

        elif performance["status"] in ("INCONCLUSIVE", "BLOCKED"):
            findings.append("Performance evaluation is incomplete.")
            actions.append("Investigate monitoring limitations.")

        if drift["status"] in ("INCONCLUSIVE", "BLOCKED"):
            findings.append("Drift evaluation is incomplete.")

    return {
        "incident": incident,
        "severity": severity,
        "findings": findings,
        "recommended_actions": actions,
        "evidence": {
            "quality": quality,
            "drift": drift,
            "performance": performance
        }
    }


def main():
    root = Path(__file__).resolve().parents[1]

    model = joblib.load(root / "artifacts/churn_model.joblib")

    reference = pd.read_csv(
        root / "data/reference/reference.csv"
    )

    baseline = json.loads(
        (root / "reports/baseline_metrics.json").read_text(
            encoding="utf-8"
        )
    )["logistic_regression"]

    reports = {}

    for name in [
        "healthy",
        "healthy_labeled",
        "drifted",
        "corrupted",
        "degraded_labeled"
    ]:
        current = pd.read_csv(
            root / f"data/monitoring/{name}.csv"
        )

        reports[name] = investigate(
            assess_quality(current),
            detect_drift(reference, current),
            monitor_performance(
                model, reference, current, baseline
            )
        )

        print(name, ":", reports[name]["incident"])
        print("Severity:", reports[name]["severity"])

    (root / "reports/incident_report.json").write_text(
        json.dumps(reports, indent=4),
        encoding="utf-8"
    )


if __name__ == "__main__":
    main()
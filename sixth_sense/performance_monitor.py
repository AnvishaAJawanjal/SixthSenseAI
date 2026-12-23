import json
from pathlib import Path

import joblib
import pandas as pd

from scipy.stats import ks_2samp

from sixth_sense.model import MODEL_FEATURES
from sixth_sense.evaluation import evaluate_model
from sixth_sense.data_quality import assess_quality
from sixth_sense.data_generator import generate_customers


def monitor_performance(
    model, reference, current, baseline,
    drop_threshold=0.10
):
    if (
        assess_quality(reference)["status"] != "PASS"
        or assess_quality(current)["status"] != "PASS"
    ):
        return {
            "status": "BLOCKED",
            "reason": "Data quality validation failed"
        }

    if min(len(reference), len(current)) < 50:
        return {
            "status": "INCONCLUSIVE",
            "reason": "Insufficient sample size"
        }

    positive_index = list(model.classes_).index(1)

    reference_probs = model.predict_proba(
        reference[MODEL_FEATURES]
    )[:, positive_index]

    current_probs = model.predict_proba(
        current[MODEL_FEATURES]
    )[:, positive_index]

    statistic, p_value = ks_2samp(
        reference_probs, current_probs
    )

    report = {
        "prediction_monitor": {
            "reference_mean_probability": float(
                reference_probs.mean()
            ),
            "current_mean_probability": float(
                current_probs.mean()
            ),
            "ks_statistic": float(statistic),
            "p_value": float(p_value),
            "prediction_shift": bool(
                statistic >= 0.10 and p_value < 0.01
            )
        },
        "metrics": None,
        "metric_drops": {},
        "degraded_metrics": []
    }

    # Accuracy cannot be measured without labels
    if "churned" not in current.columns:
        report["status"] = "LABELS_UNAVAILABLE"
        return report

    metrics = evaluate_model(model, current)
    report["metrics"] = metrics

    if current["churned"].nunique() < 2:
        report["status"] = "INCONCLUSIVE"
        report["reason"] = "Only one actual class present"
        return report

    monitored_metrics = [
        "accuracy", "precision", "recall",
        "f1", "roc_auc"
    ]

    for metric in monitored_metrics:
        previous = baseline.get(metric)
        actual = metrics.get(metric)

        if previous is not None and actual is not None:
            drop = float(previous - actual)

            report["metric_drops"][metric] = drop

            if drop >= drop_threshold:
                report["degraded_metrics"].append(metric)

    if not report["metric_drops"]:
        report["status"] = "INCONCLUSIVE"
    elif report["degraded_metrics"]:
        report["status"] = "DEGRADATION_DETECTED"
    else:
        report["status"] = "NO_DEGRADATION_DETECTED"

    return report


def main():
    root = Path(__file__).resolve().parents[1]

    model = joblib.load(
        root / "artifacts" / "churn_model.joblib"
    )

    reference = pd.read_csv(
        root / "data" / "reference" / "reference.csv"
    )

    baseline = json.loads(
        (root / "reports" / "baseline_metrics.json")
        .read_text(encoding="utf-8")
    )["logistic_regression"]

    monitoring_dir = root / "data" / "monitoring"

    # Controlled performance degradation example
    degraded = generate_customers(
        1000, seed=104, id_prefix="P"
    )

    degraded["churned"] = 1 - degraded["churned"]

    degraded.to_csv(
        monitoring_dir / "degraded_labeled.csv",
        index=False
    )

    reports = {}

    for name in [
        "healthy",
        "healthy_labeled",
        "drifted",
        "corrupted",
        "degraded_labeled"
    ]:
        current = pd.read_csv(
            monitoring_dir / f"{name}.csv"
        )

        report = monitor_performance(
            model, reference, current, baseline
        )

        reports[name] = report

        print(f"\n{name}: {report['status']}")

        print(
            "Degraded metrics:",
            report.get("degraded_metrics", [])
        )

    output = root / "reports" / "performance_report.json"

    output.write_text(
        json.dumps(reports, indent=4),
        encoding="utf-8"
    )


if __name__ == "__main__":
    main()
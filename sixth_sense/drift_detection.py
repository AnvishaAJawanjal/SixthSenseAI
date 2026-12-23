import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp, chi2_contingency

from sixth_sense.data_quality import assess_quality
from sixth_sense.model import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


def detect_drift(
    reference,
    current,
    alpha=0.05,
    min_effect=0.10
):
    reference_quality = assess_quality(reference)
    current_quality = assess_quality(current)

    if (
        reference_quality["status"] != "PASS"
        or current_quality["status"] != "PASS"
    ):
        return {
            "status": "BLOCKED",
            "reason": "Data quality validation failed",
            "features": []
        }

    if min(len(reference), len(current)) < 50:
        return {
            "status": "INCONCLUSIVE",
            "reason": "Insufficient sample size",
            "features": []
        }

    results = []

    # Correct for multiple feature comparisons
    threshold = alpha / (
        len(NUMERIC_FEATURES)
        + len(CATEGORICAL_FEATURES)
    )

    # Numerical drift
    for feature in NUMERIC_FEATURES:
        statistic, p_value = ks_2samp(
            reference[feature],
            current[feature]
        )

        drift = (
            p_value < threshold
            and statistic >= min_effect
        )

        results.append({
            "feature": feature,
            "method": "KS",
            "effect_size": float(statistic),
            "p_value": float(p_value),
            "drift": bool(drift)
        })

    # Categorical drift
    for feature in CATEGORICAL_FEATURES:
        categories = sorted(
            set(reference[feature])
            | set(current[feature])
        )

        table = np.array([
            reference[feature].value_counts()
            .reindex(categories, fill_value=0)
            .to_numpy(),

            current[feature].value_counts()
            .reindex(categories, fill_value=0)
            .to_numpy()
        ])

        proportions = (
            table / table.sum(axis=1, keepdims=True)
        )

        effect = 0.5 * np.abs(
            proportions[0] - proportions[1]
        ).sum()

        if len(categories) == 1:
            p_value = 1.0
        else:
            expected = np.outer(
                table.sum(axis=1),
                table.sum(axis=0)
            ) / table.sum()

            if (expected < 5).any():
                p_value = None
            else:
                _, p_value, _, _ = chi2_contingency(
                    table, correction=False
                )

        results.append({
            "feature": feature,
            "method": "Chi-square",
            "effect_size": float(effect),
            "p_value": (
                float(p_value)
                if p_value is not None
                else None
            ),
            "drift": (
                bool(
                    p_value < threshold
                    and effect >= min_effect
                )
                if p_value is not None
                else None
            )
        })

    detected = [
        item["feature"]
        for item in results
        if item["drift"] is True
    ]

    if detected:
        status = "DRIFT_DETECTED"
    elif any(item["drift"] is None for item in results):
        status = "INCONCLUSIVE"
    else:
        status = "NO_DRIFT_DETECTED"

    return {
        "status": status,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "adjusted_significance": threshold,
        "drifted_features": detected,
        "features": results
    }


def main():
    root = Path(__file__).resolve().parents[1]

    reference = pd.read_csv(
        root / "data" / "reference" / "reference.csv"
    )

    reports = {}

    for name in ["healthy", "drifted", "corrupted"]:
        current = pd.read_csv(
            root / "data" / "monitoring" / f"{name}.csv"
        )

        report = detect_drift(reference, current)
        reports[name] = report

        print(f"\n{name}: {report['status']}")

        print(
            "Drifted features:",
            report.get("drifted_features", [])
        )

    output = root / "reports" / "drift_report.json"

    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(reports, indent=4),
        encoding="utf-8"
    )


if __name__ == "__main__":
    main()
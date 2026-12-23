from pathlib import Path
import json

import numpy as np
import pandas as pd

from sixth_sense.schema import (
    FEATURE_COLUMNS,
    NUMERIC_RANGES,
    INTEGER_COLUMNS,
    VALID_CONTRACTS,
    validate_dataset
)


def assess_quality(df):
    data = df.reset_index(drop=True)

    issues = []
    affected = set()

    def add_issue(code, column, mask):
        positions = data.index[mask.fillna(False)].tolist()

        if positions:
            affected.update(positions)

            issues.append({
                "code": code,
                "column": column,
                "severity": "high",
                "count": len(positions),
                "sample_rows": positions[:5]
            })

    missing = [
        col for col in FEATURE_COLUMNS
        if col not in data.columns
    ]

    schema_errors = validate_dataset(
        data, require_labels=False
    )

    # Missing values
    for col in FEATURE_COLUMNS:
        if col in data.columns:
            add_issue(
                "MISSING_VALUES",
                col,
                data[col].isna()
            )

    # Duplicate and blank customer IDs
    if "customer_id" in data.columns:
        ids = data["customer_id"]

        add_issue(
            "DUPLICATE_ID",
            "customer_id",
            ids.notna() & ids.duplicated(keep=False)
        )

        add_issue(
            "EMPTY_ID",
            "customer_id",
            ids.notna() & ids.astype(str).str.strip().eq("")
        )

    # Numeric quality checks
    for col, (minimum, maximum) in NUMERIC_RANGES.items():
        if col not in data.columns:
            continue

        raw = data[col]

        numeric = pd.to_numeric(
            raw, errors="coerce"
        )

        boolean = raw.map(
            lambda value: isinstance(
                value, (bool, np.bool_)
            )
        )

        valid = (
            numeric.notna()
            & np.isfinite(numeric)
            & ~boolean
        )

        add_issue(
            "INVALID_NUMBER",
            col,
            raw.notna() & ~valid
        )

        add_issue(
            "OUT_OF_RANGE",
            col,
            valid & (
                (numeric < minimum)
                | (numeric > maximum)
            )
        )

        if col in INTEGER_COLUMNS:
            add_issue(
                "NON_INTEGER",
                col,
                valid & (numeric % 1 != 0)
            )

    # Category checks
    if "contract_type" in data.columns:
        contracts = data["contract_type"]

        add_issue(
            "INVALID_CATEGORY",
            "contract_type",
            contracts.notna()
            & ~contracts.isin(VALID_CONTRACTS)
        )

    # Optional label checks
    if "churned" in data.columns:
        labels = data["churned"]

        add_issue(
            "INVALID_LABEL",
            "churned",
            ~labels.isin([0, 1])
        )

    total = len(data)

    row_validity = (
        round(100 * (total - len(affected)) / total, 2)
        if total > 0 and not missing
        else None
    )

    return {
        "status": "FAIL" if issues or schema_errors else "PASS",
        "total_rows": total,
        "affected_rows": len(affected),
        "row_validity_pct": row_validity,
        "missing_columns": missing,
        "schema_errors": schema_errors,
        "issues": issues
    }


def main():
    root = Path(__file__).resolve().parents[1]

    reports = {}

    for name in ["healthy", "drifted", "corrupted"]:
        path = (
            root / "data" / "monitoring"
            / f"{name}.csv"
        )

        df = pd.read_csv(path)
        reports[name] = assess_quality(df)

    output = root / "reports" / "data_quality.json"

    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(reports, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(reports, indent=4))


if __name__ == "__main__":
    main()
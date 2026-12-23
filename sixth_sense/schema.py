from pathlib import Path

import pandas as pd


FEATURE_COLUMNS = [
    "customer_id",
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "late_payments",
    "contract_type"
]

TARGET_COLUMN = "churned"

NUMERIC_RANGES = {
    "tenure_months": (0, 120),
    "monthly_charges": (0, 500),
    "support_tickets": (0, 50),
    "late_payments": (0, 6)
}

INTEGER_COLUMNS = [
    "tenure_months",
    "support_tickets",
    "late_payments"
]

VALID_CONTRACTS = {
    "monthly",
    "yearly",
    "two_year"
}


def validate_dataset(df, require_labels=True):
    errors = []

    required = FEATURE_COLUMNS.copy()

    if require_labels:
        required.append(TARGET_COLUMN)

    missing_columns = [
        col for col in required
        if col not in df.columns
    ]

    if missing_columns:
        errors.append(
            f"Missing columns: {missing_columns}"
        )
        return errors

    if df.empty:
        errors.append("Dataset is empty")

    # Missing values
    for col in required:
        if df[col].isna().any():
            errors.append(
                f"Missing values in {col}"
            )

    # Customer identity
    if df["customer_id"].duplicated().any():
        errors.append("Duplicate customer IDs")

    if df["customer_id"].astype(str).str.strip().eq("").any():
        errors.append("Empty customer IDs")

    # Validate numeric features
    for col, (minimum, maximum) in NUMERIC_RANGES.items():
        if (
            not pd.api.types.is_numeric_dtype(df[col])
            or pd.api.types.is_bool_dtype(df[col])
        ):
            errors.append(
                f"Invalid numeric type in {col}"
            )
            continue

        values = df[col].dropna()

        if ((values < minimum) | (values > maximum)).any():
            errors.append(
                f"Out-of-range values in {col}"
            )

        if col in INTEGER_COLUMNS:
            if (values % 1 != 0).any():
                errors.append(
                    f"Non-integer values in {col}"
                )

    # Validate categories
    if not df["contract_type"].isin(
        VALID_CONTRACTS
    ).all():
        errors.append("Invalid contract types")

    # Validate labels when present
    if TARGET_COLUMN in df.columns:
        if not df[TARGET_COLUMN].isin([0, 1]).all():
            errors.append("Invalid churn labels")

    return errors


def main():
    root = Path(__file__).resolve().parents[1]

    df = pd.read_csv(
        root / "data" / "raw" / "customers.csv"
    )

    errors = validate_dataset(df)

    if errors:
        print("Dataset validation failed:")

        for error in errors:
            print("-", error)

        raise SystemExit(1)

    print("Dataset validation passed!")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))


if __name__ == "__main__":
    main()
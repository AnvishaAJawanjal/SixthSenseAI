from pathlib import Path

import numpy as np

from sixth_sense.data_generator import generate_customers
from sixth_sense.schema import validate_dataset


def generate_monitoring_datasets(
    n_rows=1000, seed=100
):
    if n_rows < 32:
        raise ValueError(
            "At least 32 rows are required"
        )

    # Scenario 1: Healthy data
    healthy_labeled = generate_customers(
        n_rows,
        seed=seed + 1,
        id_prefix="H"
    )

    healthy = healthy_labeled.drop(
        columns=["churned"]
    )

    # Scenario 2: Data distribution shift
    drifted = generate_customers(
        n_rows,
        seed=seed + 2,
        id_prefix="D"
    ).drop(columns=["churned"])

    # Simulate higher monthly charges
    drifted["monthly_charges"] = (
        drifted["monthly_charges"] + 35
    ).round(2)

    # Scenario 3: Corrupted data
    corrupted = generate_customers(
        n_rows,
        seed=seed + 3,
        id_prefix="Q"
    ).drop(columns=["churned"])

    # Missing values
    corrupted.loc[
        0:9, "monthly_charges"
    ] = np.nan

    # Invalid numeric strings
    corrupted["monthly_charges"] = (
        corrupted["monthly_charges"].astype(object)
    )

    corrupted.loc[
        10:19, "monthly_charges"
    ] = "invalid"

    # Invalid categories
    corrupted.loc[
        20:24, "contract_type"
    ] = "unknown"

    # Duplicate customer ID
    corrupted.loc[25, "customer_id"] = (
        corrupted.loc[26, "customer_id"]
    )

    # Negative tenure
    corrupted.loc[
        27:31, "tenure_months"
    ] = -1

    return {
        "healthy": healthy,
        "healthy_labeled": healthy_labeled,
        "drifted": drifted,
        "corrupted": corrupted
    }


def main():
    root = Path(__file__).resolve().parents[1]

    output_dir = root / "data" / "monitoring"
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = generate_monitoring_datasets()

    for name, df in datasets.items():
        path = output_dir / f"{name}.csv"

        df.to_csv(path, index=False)

        errors = validate_dataset(
            df, require_labels=False
        )

        status = "VALID" if not errors else "INVALID"

        print(f"\n{name}: {len(df)} rows")
        print("Schema status:", status)

        for error in errors:
            print("-", error)

    print("\nMonitoring datasets generated successfully!")


if __name__ == "__main__":
    main()
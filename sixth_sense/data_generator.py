from pathlib import Path

import numpy as np
import pandas as pd


def generate_customers(n_rows=5000, seed=42, id_prefix="C"):
    if n_rows <= 0:
        raise ValueError("Number of rows must be positive")

    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 73, size=n_rows)

    charges = np.round(
        rng.uniform(20, 120, size=n_rows), 2
    )

    tickets = np.clip(
        rng.poisson(2, size=n_rows), 0, 10
    )

    late_payments = rng.binomial(
        6, 0.15, size=n_rows
    )

    contract = rng.choice(
        ["monthly", "yearly", "two_year"],
        size=n_rows,
        p=[0.55, 0.30, 0.15]
    )

    # Simulated customer churn risk
    risk = (
        -0.9
        - 0.025 * tenure
        + 0.015 * (charges - 70)
        + 0.25 * tickets
        + 0.35 * late_payments
        + 0.7 * (contract == "monthly")
    )

    probability = 1 / (1 + np.exp(-risk))

    churned = rng.binomial(1, probability)

    return pd.DataFrame({
        "customer_id": [
            f"{id_prefix}-{i:06d}"
            for i in range(1, n_rows + 1)
        ],
        "tenure_months": tenure,
        "monthly_charges": charges,
        "support_tickets": tickets,
        "late_payments": late_payments,
        "contract_type": contract,
        "churned": churned
    })


def main():
    root = Path(__file__).resolve().parents[1]

    output = root / "data" / "raw" / "customers.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    df = generate_customers()

    df.to_csv(output, index=False)

    print("Dataset generated successfully!")
    print("Dataset shape:", df.shape)
    print("\nSample data:")
    print(df.head())
    print("\nChurn distribution:")
    print(df["churned"].value_counts())
    print("\nSaved to:", output)


if __name__ == "__main__":
    main()
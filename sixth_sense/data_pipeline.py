from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from sixth_sense.schema import validate_dataset


def split_dataset(df, seed=42):
    errors = validate_dataset(df)

    if errors:
        raise ValueError(
            "Invalid dataset: " + "; ".join(errors)
        )

    train, remaining = train_test_split(
        df,
        test_size=0.40,
        random_state=seed,
        stratify=df["churned"]
    )

    test, reference = train_test_split(
        remaining,
        test_size=0.50,
        random_state=seed,
        stratify=remaining["churned"]
    )

    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True),
        reference.reset_index(drop=True)
    )


def main():
    root = Path(__file__).resolve().parents[1]

    df = pd.read_csv(
        root / "data" / "raw" / "customers.csv"
    )

    train, test, reference = split_dataset(df)

    processed = root / "data" / "processed"
    reference_dir = root / "data" / "reference"

    processed.mkdir(parents=True, exist_ok=True)
    reference_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(
        processed / "train.csv",
        index=False
    )

    test.to_csv(
        processed / "test.csv",
        index=False
    )

    reference.to_csv(
        reference_dir / "reference.csv",
        index=False
    )

    print("Dataset splitting successful!")
    print("Training rows:", len(train))
    print("Testing rows:", len(test))
    print("Reference rows:", len(reference))

    for name, data in [
        ("Training", train),
        ("Testing", test),
        ("Reference", reference)
    ]:
        print(
            f"{name} churn rate: "
            f"{data['churned'].mean():.2%}"
        )


if __name__ == "__main__":
    main()
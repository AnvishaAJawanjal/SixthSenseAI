from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sixth_sense.schema import validate_dataset


NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "late_payments"
]

CATEGORICAL_FEATURES = [
    "contract_type"
]

MODEL_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)


def build_model():
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            )
        ]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])


def train_model(df):
    errors = validate_dataset(df)

    if errors:
        raise ValueError("; ".join(errors))

    X = df[MODEL_FEATURES]
    y = df["churned"]

    if y.nunique() != 2:
        raise ValueError(
            "Training requires both churn classes"
        )

    model = build_model()
    model.fit(X, y)

    return model


def main():
    root = Path(__file__).resolve().parents[1]

    train = pd.read_csv(
        root / "data" / "processed" / "train.csv"
    )

    model = train_model(train)

    output = root / "artifacts" / "churn_model.joblib"
    output.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output)

    print("Model trained successfully!")
    print("Training rows:", len(train))
    print("Input features:", MODEL_FEATURES)
    print("Model saved to:", output)


if __name__ == "__main__":
    main()
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from sixth_sense.model import MODEL_FEATURES
from sixth_sense.schema import validate_dataset


def evaluate_model(model, df):
    errors = validate_dataset(df)

    if errors:
        raise ValueError("; ".join(errors))

    X = df[MODEL_FEATURES]
    y = df["churned"]

    predictions = model.predict(X)

    positive_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(X)[
        :, positive_index
    ]

    return {
        "rows": len(df),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(
                y, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y, predictions, zero_division=0
            )
        ),
        "roc_auc": (
            float(roc_auc_score(y, probabilities))
            if y.nunique() == 2
            else None
        ),
        "confusion_matrix": confusion_matrix(
            y, predictions, labels=[0, 1]
        ).tolist(),
        "churn_rate": float(y.mean()),
        "predicted_churn_rate": float(
            predictions.mean()
        )
    }


def main():
    root = Path(__file__).resolve().parents[1]

    train = pd.read_csv(
        root / "data" / "processed" / "train.csv"
    )

    test = pd.read_csv(
        root / "data" / "processed" / "test.csv"
    )

    # Load our locally trained model
    model = joblib.load(
        root / "artifacts" / "churn_model.joblib"
    )

    dummy = DummyClassifier(
        strategy="most_frequent"
    )

    dummy.fit(
        train[MODEL_FEATURES],
        train["churned"]
    )

    report = {
        "logistic_regression": evaluate_model(
            model, test
        ),
        "majority_baseline": evaluate_model(
            dummy, test
        )
    }

    output = root / "reports" / "baseline_metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("Model evaluation completed!")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
import json
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from sixth_sense.model import train_model
from sixth_sense.evaluation import evaluate_model
from sixth_sense.experiment_tracker import track_model


ROOT = Path(__file__).resolve().parents[1]


def compare_models(champion, challenger):
    improvement = challenger["f1"] - champion["f1"]
    auc_change = challenger["roc_auc"] - champion["roc_auc"]
    recall_change = challenger["recall"] - champion["recall"]

    eligible = (
        improvement >= 0.01
        and auc_change >= -0.01
        and recall_change >= -0.02
    )

    return {
        "decision": "REVIEW_REQUIRED" if eligible else "REJECTED",
        "f1_improvement": improvement,
        "auc_change": auc_change,
        "recall_change": recall_change
    }


def main():
    train = pd.read_csv(
        ROOT / "data/processed/train.csv"
    )

    new_data = pd.read_csv(
        ROOT / "data/monitoring/healthy_labeled.csv"
    )

    test_path = ROOT / "data/processed/test.csv"
    test = pd.read_csv(test_path)

    combined = pd.concat(
        [train, new_data], ignore_index=True
    )

    if set(combined["customer_id"]) & set(test["customer_id"]):
        raise ValueError("Training and test data overlap")

    champion = joblib.load(
        ROOT / "artifacts/churn_model.joblib"
    )

    challenger = train_model(combined)

    champion_metrics = evaluate_model(champion, test)
    challenger_metrics = evaluate_model(challenger, test)

    decision = compare_models(
        champion_metrics, challenger_metrics
    )

    version = "candidate-" + uuid4().hex[:10]

    folder = ROOT / "artifacts" / version
    folder.mkdir(parents=True)

    model_path = folder / "churn_model.joblib"
    train_path = folder / "train.csv"

    joblib.dump(challenger, model_path)
    combined.to_csv(train_path, index=False)

    run_id = track_model(
        model_path, train_path, test_path, version
    )

    report = {
        "version": version,
        "run_id": run_id,
        "champion": champion_metrics,
        "challenger": challenger_metrics,
        "comparison": decision
    }

    (folder / "evaluation.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    (ROOT / "reports/retraining_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(decision, indent=4))
    print("Existing model remains unchanged.")


if __name__ == "__main__":
    main()
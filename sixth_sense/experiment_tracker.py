import hashlib
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from sixth_sense.evaluation import evaluate_model


ROOT = Path(__file__).resolve().parents[1]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_tracking():
    database = ROOT / "artifacts/mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{database.as_posix()}")

    name = "Sixth Sense - Churn Prediction"

    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(
            name,
            artifact_location=(
                ROOT / "artifacts/mlflow_store"
            ).as_uri()
        )

    mlflow.set_experiment(name)


def track_model(model_path, train_path, test_path, version):
    configure_tracking()

    model = joblib.load(model_path)

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    metrics = evaluate_model(model, test)

    with mlflow.start_run(run_name=version) as run:
        mlflow.log_params({
            "model_type": type(
                model.steps[-1][1]
            ).__name__,
            "version": version,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_hash": fingerprint(train_path),
            "test_hash": fingerprint(test_path),
            "model_hash": fingerprint(model_path)
        })

        mlflow.log_metrics({
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        })

        mlflow.log_dict(metrics, "evaluation.json")
        mlflow.log_artifact(str(model_path))

        print("Experiment recorded successfully")
        print("Run ID:", run.info.run_id)

        return run.info.run_id


if __name__ == "__main__":
    track_model(
        ROOT / "artifacts/churn_model.joblib",
        ROOT / "data/processed/train.csv",
        ROOT / "data/processed/test.csv",
        "baseline-v1"
    )
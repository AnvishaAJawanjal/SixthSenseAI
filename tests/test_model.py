import joblib
import numpy as np
import pytest

from sixth_sense.data_generator import generate_customers
from sixth_sense.model import train_model, MODEL_FEATURES
from sixth_sense.evaluation import evaluate_model


@pytest.fixture(scope="module")
def trained_model():
    df = generate_customers(600, seed=42)
    return train_model(df)


@pytest.fixture
def test_data():
    return generate_customers(
        200, seed=123, id_prefix="T"
    )


def test_no_feature_leakage():
    assert "customer_id" not in MODEL_FEATURES
    assert "churned" not in MODEL_FEATURES


def test_predictions(trained_model, test_data):
    predictions = trained_model.predict(
        test_data[MODEL_FEATURES]
    )

    assert len(predictions) == len(test_data)
    assert set(predictions).issubset({0, 1})


def test_probabilities(trained_model, test_data):
    probabilities = trained_model.predict_proba(
        test_data[MODEL_FEATURES]
    )

    assert probabilities.shape == (200, 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    np.testing.assert_allclose(
        probabilities.sum(axis=1), 1
    )


def test_evaluation_metrics(trained_model, test_data):
    metrics = evaluate_model(
        trained_model, test_data
    )

    for name in [
        "accuracy", "precision", "recall",
        "f1", "roc_auc"
    ]:
        assert 0 <= metrics[name] <= 1

    assert np.sum(
        metrics["confusion_matrix"]
    ) == len(test_data)


def test_model_save_load(
    trained_model, test_data, tmp_path
):
    path = tmp_path / "model.joblib"

    joblib.dump(trained_model, path)

    loaded = joblib.load(path)

    np.testing.assert_array_equal(
        trained_model.predict(
            test_data[MODEL_FEATURES]
        ),
        loaded.predict(
            test_data[MODEL_FEATURES]
        )
    )


def test_invalid_training_data():
    df = generate_customers(100)
    df = df.drop(columns=["monthly_charges"])

    with pytest.raises(ValueError):
        train_model(df)


def test_single_class_training():
    df = generate_customers(100)
    df["churned"] = 0

    with pytest.raises(ValueError):
        train_model(df)


def test_single_class_auc(
    trained_model, test_data
):
    test_data["churned"] = 0

    metrics = evaluate_model(
        trained_model, test_data
    )

    assert metrics["roc_auc"] is None
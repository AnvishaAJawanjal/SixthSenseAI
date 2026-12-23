import pandas as pd

from sixth_sense.data_generator import generate_customers
from sixth_sense.monitoring_data import (
    generate_monitoring_datasets
)
from sixth_sense.drift_detection import detect_drift


def test_no_drift():
    reference = generate_customers(1000)

    report = detect_drift(
        reference, reference.copy()
    )

    assert report["status"] == "NO_DRIFT_DETECTED"


def test_numeric_drift():
    reference = generate_customers(1000)

    current = generate_monitoring_datasets()["drifted"]

    report = detect_drift(reference, current)

    assert report["status"] == "DRIFT_DETECTED"
    assert "monthly_charges" in report["drifted_features"]


def test_categorical_drift():
    reference = generate_customers(1000)

    current = reference.copy()
    current["contract_type"] = "monthly"

    report = detect_drift(reference, current)

    assert "contract_type" in report["drifted_features"]


def test_corrupted_data_blocked():
    reference = generate_customers(1000)

    current = generate_monitoring_datasets()["corrupted"]

    report = detect_drift(reference, current)

    assert report["status"] == "BLOCKED"


def test_insufficient_data():
    reference = generate_customers(20)

    report = detect_drift(
        reference, reference.copy()
    )

    assert report["status"] == "INCONCLUSIVE"


def test_rare_category():
    reference = generate_customers(100)

    reference["contract_type"] = "monthly"
    reference.loc[0, "contract_type"] = "yearly"

    report = detect_drift(
        reference, reference.copy()
    )

    assert report["status"] == "INCONCLUSIVE"


def test_original_data_preserved():
    reference = generate_customers(100)

    current = reference.copy()
    original = current.copy(deep=True)

    detect_drift(reference, current)

    pd.testing.assert_frame_equal(current, original)
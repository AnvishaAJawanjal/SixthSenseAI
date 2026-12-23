import pandas as pd

from sixth_sense.data_quality import assess_quality
from sixth_sense.monitoring_data import (
    generate_monitoring_datasets
)


def test_healthy_data():
    data = generate_monitoring_datasets()["healthy"]

    report = assess_quality(data)

    assert report["status"] == "PASS"
    assert report["affected_rows"] == 0
    assert report["row_validity_pct"] == 100.0


def test_drifted_data():
    data = generate_monitoring_datasets()["drifted"]

    report = assess_quality(data)

    assert report["status"] == "PASS"


def test_corrupted_data():
    data = generate_monitoring_datasets()["corrupted"]

    report = assess_quality(data)

    assert report["status"] == "FAIL"
    assert report["affected_rows"] == 32
    assert report["row_validity_pct"] == 96.8

    counts = {
        issue["code"]: issue["count"]
        for issue in report["issues"]
    }

    assert counts["MISSING_VALUES"] == 10
    assert counts["INVALID_NUMBER"] == 10
    assert counts["INVALID_CATEGORY"] == 5
    assert counts["DUPLICATE_ID"] == 2
    assert counts["OUT_OF_RANGE"] == 5


def test_no_double_counting():
    data = generate_monitoring_datasets(100)["healthy"]

    data.loc[0, "tenure_months"] = -1
    data.loc[0, "monthly_charges"] = -50

    report = assess_quality(data)

    assert len(report["issues"]) == 2
    assert report["affected_rows"] == 1


def test_missing_column():
    data = generate_monitoring_datasets(100)["healthy"]

    data = data.drop(columns=["monthly_charges"])

    report = assess_quality(data)

    assert report["status"] == "FAIL"
    assert report["row_validity_pct"] is None


def test_original_data_unchanged():
    data = generate_monitoring_datasets(100)["corrupted"]

    original = data.copy(deep=True)

    assess_quality(data)

    pd.testing.assert_frame_equal(data, original)


def test_empty_dataset():
    data = generate_monitoring_datasets(100)["healthy"]

    report = assess_quality(data.iloc[0:0])

    assert report["status"] == "FAIL"
    assert report["row_validity_pct"] is None


def test_csv_roundtrip(tmp_path):
    data = generate_monitoring_datasets()["corrupted"]

    path = tmp_path / "corrupted.csv"
    data.to_csv(path, index=False)

    report = assess_quality(pd.read_csv(path))

    assert report["affected_rows"] == 32
    assert report["row_validity_pct"] == 96.8


def test_schema_type_failure():
    data = generate_monitoring_datasets(100)["healthy"]

    data["monthly_charges"] = (
        data["monthly_charges"].astype(str)
    )

    report = assess_quality(data)

    assert report["status"] == "FAIL"
    assert report["schema_errors"]
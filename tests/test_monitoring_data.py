import numpy as np
import pandas as pd

from sixth_sense.data_generator import generate_customers
from sixth_sense.monitoring_data import (
    generate_monitoring_datasets
)
from sixth_sense.schema import validate_dataset


def test_healthy_data():
    datasets = generate_monitoring_datasets(100)

    assert validate_dataset(
        datasets["healthy"],
        require_labels=False
    ) == []

    assert validate_dataset(
        datasets["healthy_labeled"]
    ) == []


def test_drifted_data():
    datasets = generate_monitoring_datasets(100)

    original = generate_customers(
        100, seed=102, id_prefix="D"
    )

    drifted = datasets["drifted"]

    np.testing.assert_allclose(
        drifted["monthly_charges"],
        original["monthly_charges"] + 35
    )

    assert validate_dataset(
        drifted, require_labels=False
    ) == []


def test_corrupted_data():
    datasets = generate_monitoring_datasets(100)

    errors = validate_dataset(
        datasets["corrupted"],
        require_labels=False
    )

    expected = {
        "Missing values in monthly_charges",
        "Duplicate customer IDs",
        "Invalid numeric type in monthly_charges",
        "Out-of-range values in tenure_months",
        "Invalid contract types"
    }

    assert expected.issubset(set(errors))


def test_monitoring_ids_are_independent():
    datasets = generate_monitoring_datasets(100)

    original = generate_customers(100)

    groups = [
        set(original["customer_id"]),
        set(datasets["healthy"]["customer_id"]),
        set(datasets["drifted"]["customer_id"]),
        set(datasets["corrupted"]["customer_id"])
    ]

    for i, first in enumerate(groups):
        for second in groups[i + 1:]:
            assert first.isdisjoint(second)


def test_label_separation():
    datasets = generate_monitoring_datasets(100)

    for name in ["healthy", "drifted", "corrupted"]:
        assert "churned" not in datasets[name].columns

    labeled = datasets["healthy_labeled"]

    assert "churned" in labeled.columns

    pd.testing.assert_frame_equal(
        datasets["healthy"],
        labeled.drop(columns=["churned"])
    )


def test_monitoring_reproducibility():
    first = generate_monitoring_datasets(
        100, seed=100
    )

    second = generate_monitoring_datasets(
        100, seed=100
    )

    for name in first:
        pd.testing.assert_frame_equal(
            first[name], second[name]
        )


def test_csv_roundtrip(tmp_path):
    datasets = generate_monitoring_datasets(100)

    for name, df in datasets.items():
        path = tmp_path / f"{name}.csv"

        df.to_csv(path, index=False)
        loaded = pd.read_csv(path)

        errors = validate_dataset(
            loaded, require_labels=False
        )

        if name == "corrupted":
            assert errors
        else:
            assert errors == []
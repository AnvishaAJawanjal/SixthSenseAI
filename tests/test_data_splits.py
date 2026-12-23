import pandas as pd
import pytest

from sixth_sense.data_generator import generate_customers
from sixth_sense.data_pipeline import split_dataset


def test_split_sizes():
    df = generate_customers(1000)

    train, test, reference = split_dataset(df)

    assert len(train) == 600
    assert len(test) == 200
    assert len(reference) == 200


def test_no_data_leakage():
    df = generate_customers(1000)

    train, test, reference = split_dataset(df)

    train_ids = set(train["customer_id"])
    test_ids = set(test["customer_id"])
    reference_ids = set(reference["customer_id"])

    assert train_ids.isdisjoint(test_ids)
    assert train_ids.isdisjoint(reference_ids)
    assert test_ids.isdisjoint(reference_ids)

    assert (
        train_ids | test_ids | reference_ids
        == set(df["customer_id"])
    )


def test_split_reproducibility():
    df = generate_customers(1000)

    first = split_dataset(df, seed=42)
    second = split_dataset(df, seed=42)

    for dataset_a, dataset_b in zip(first, second):
        pd.testing.assert_frame_equal(
            dataset_a, dataset_b
        )


def test_invalid_dataset_rejected():
    df = generate_customers(1000)
    df = df.drop(columns=["monthly_charges"])

    with pytest.raises(ValueError, match="Invalid dataset"):
        split_dataset(df)
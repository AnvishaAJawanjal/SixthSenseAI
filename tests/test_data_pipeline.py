import pandas as pd

from sixth_sense.data_generator import generate_customers
from sixth_sense.schema import validate_dataset


def test_clean_dataset():
    df = generate_customers(100)

    assert df.shape == (100, 7)
    assert validate_dataset(df) == []


def test_reproducibility():
    first = generate_customers(100, seed=42)
    second = generate_customers(100, seed=42)

    pd.testing.assert_frame_equal(first, second)


def test_different_seeds():
    first = generate_customers(100, seed=42)
    second = generate_customers(100, seed=99)

    assert not first.equals(second)


def test_missing_column():
    df = generate_customers(100)
    df = df.drop(columns=["monthly_charges"])

    assert any(
        "Missing columns" in error
        for error in validate_dataset(df)
    )


def test_missing_values():
    df = generate_customers(100)
    df.loc[0, "monthly_charges"] = float("nan")

    assert "Missing values in monthly_charges" in (
        validate_dataset(df)
    )


def test_duplicate_customer():
    df = generate_customers(100)
    df.loc[1, "customer_id"] = df.loc[0, "customer_id"]

    assert "Duplicate customer IDs" in (
        validate_dataset(df)
    )


def test_invalid_numeric_type():
    df = generate_customers(100)

    df["monthly_charges"] = (
        df["monthly_charges"].astype(object)
    )

    df.loc[0, "monthly_charges"] = "invalid"

    assert "Invalid numeric type in monthly_charges" in (
        validate_dataset(df)
    )


def test_out_of_range():
    df = generate_customers(100)
    df.loc[0, "monthly_charges"] = -50

    assert "Out-of-range values in monthly_charges" in (
        validate_dataset(df)
    )


def test_invalid_contract():
    df = generate_customers(100)
    df.loc[0, "contract_type"] = "unknown"

    assert "Invalid contract types" in (
        validate_dataset(df)
    )


def test_invalid_churn_label():
    df = generate_customers(100)
    df.loc[0, "churned"] = 5

    assert "Invalid churn labels" in (
        validate_dataset(df)
    )


def test_unlabelled_monitoring_data():
    df = generate_customers(100)
    df = df.drop(columns=["churned"])

    assert validate_dataset(
        df, require_labels=False
    ) == []

    assert validate_dataset(
        df, require_labels=True
    ) != []
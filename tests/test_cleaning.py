"""Tests for clean(). Run from the repo root:  pytest -v tests/test_cleaning.py"""
import polars as pl
import pytest
from cleaning import clean


@pytest.fixture
def tiny():
    # Small sample dataset with intentional data-quality problems
    return pl.DataFrame({
        "customer_id": ["A", "A", "B", "C"],
        "churn": [1, 1, 0, 0],
        "age": [0, 0, 49, 35],
        "contract_type": [
            "month-to-month",
            "month-to-month",
            "One year",
            "Two year"
        ],
        "payment_method": [
            "Electronic check ",
            "Electronic check ",
            "Credit card",
            "Bank transfer"
        ],
        "total_charges": [None, None, 500.0, 1200.0],
        "monthly_charges": [-25.0, -25.0, 50.0, 75.0]
    })


# step 2: one test per fix, e.g. duplicates are removed
# my code
def test_duplicates_removed(tiny):
    cleaned = clean(tiny)

    assert cleaned.height == 3
    assert cleaned["customer_id"].is_duplicated().sum() == 0

def test_invalid_ages_replaced(tiny):
    cleaned = clean(tiny)

    assert (cleaned["age"] == 0).sum() == 0
    assert cleaned.filter(pl.col("customer_id") == "A")["age"][0] == 42

def test_contract_types_standardized(tiny):
    cleaned = clean(tiny)

    expected = {"Month-to-month", "One year", "Two year"}
    assert set(cleaned["contract_type"].unique()) == expected

def test_payment_methods_standardized(tiny):
    cleaned = clean(tiny)

    expected = {"Electronic check", "Credit card", "Bank transfer"}
    assert set(cleaned["payment_method"].unique()) == expected

def test_missing_total_charges_replaced(tiny):
    cleaned = clean(tiny)

    assert cleaned["total_charges"].null_count() == 0
    assert cleaned.filter(pl.col("customer_id") == "A")["total_charges"][0] == 0  
        
# step 3: clean() does not modify its input
# my code
def test_clean_does_not_modify_input(tiny):
    original = tiny.clone()

    clean(tiny)

    assert tiny.equals(original)


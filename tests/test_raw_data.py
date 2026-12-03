"""What should the raw data look like? Run from the repo root:  pytest -v tests/test_raw_data.py"""
import pytest
from cleaning import load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


# example 1: a test that passes
def test_churn_is_binary(raw):
    assert set(raw["churn"].unique()) <= {0, 1}


# example 2: a test that fails, and says how badly in its message
def test_customer_id_unique(raw):
    n = raw["customer_id"].is_duplicated().sum()
    assert n == 0, f"{n} rows share a customer_id"


# step 1: ages are plausible
# my code
def test_age_is_plausible(raw):
    invalid = ((raw["age"] < 18) | (raw["age"] > 100)).sum()
    assert invalid == 0, f"{invalid} rows have ages outside 18-100"

# step 2: charges make sense
# my code
def test_monthly_charges_nonnegative(raw):
    invalid = (raw["monthly_charges"] < 0).sum()
    assert invalid == 0, f"{invalid} rows have negative monthly charges"

# step 3: category columns only contain the labels you expect (try @pytest.mark.parametrize)
# my code
def test_contract_type_valid(raw):
    expected = {"Month-to-month", "One year", "Two year"}
    invalid = (~raw["contract_type"].is_in(expected)).sum()
    assert invalid == 0, f"{invalid} rows have invalid contract types"

# step 4: your own idea
# my code to check for inconsistencies in payment method labels
def test_payment_method_valid(raw):
    expected = {"Electronic check", "Mailed check", "Credit card", "Bank transfer"}
    invalid = (~raw["payment_method"].is_in(expected)).sum()
    assert invalid == 0, f"{invalid} rows have invalid payment methods"

# step 5: check for missing total charges
def test_total_charges_not_missing(raw):
    missing = raw["total_charges"].null_count()
    assert missing == 0, f"{missing} rows have missing total charges"        
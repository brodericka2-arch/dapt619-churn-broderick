# Customer churn: Amy Broderick

DAPT 619 · Fall 2026 homework. Instructions: `class-material/HW_instructions.md` in the course repo.

## How to run

```bash
git clone https://github.com/brodericka2-arch/dapt619-churn-broderick.git
cd dapt619-churn-broderick
conda create -n churn python=3.12
conda activate churn
pip install -r requirements.txt
pytest -v
python src/app.py
```

Expected: the tests in `tests/test_raw_data.py` that check for the problems below **fail** on the raw file (one per issue); every test in `tests/test_cleaning.py` passes.

## 1. Data issues

| # | Problem | Rows affected | How you found it | What you did about it, and why |
|---|---|---|---|---|
| 1 | Duplicate customer records | 40 rows (20 extra copies removed) | A pytest test identified 40 rows with duplicate customer IDs. Further examination confirmed they were exact duplicate records. | Removed the 20 extra copies while keeping one record per customer. This prevents customers from being counted more than once without losing unique information. |
| 2 | Invalid customer ages | 35 | A pytest test identified 35 customer records with an age of zero. | Since zero is not a plausible age for the assumed adult customer population, I treated these values as missing. I replaced them with the median valid age of 49 rather than removing the records, since they contain other useful information. |
| 3 | Inconsistent contract-type labels | 40 | A pytest test identified 40 customer records where the contract type was entered as `month-to-month` instead of `Month-to-month`. | I standardized these labels to `Month-to-month` so that customers with the same contract type are grouped together correctly during the churn analysis. |
| 4 | Inconsistent payment-method labels | 31 | A pytest test identified 31 customer records with an extra space at the end of `Electronic check`. | I decided to remove the extra spaces to keep the payment-method labels standard. This is so that customers using the same payment method are grouped together correctly without removing any records or changing their meaning. |
| 5 | Missing total charges | 42 | An examination of the data identified 42 customer records with missing total charges. Further investigation showed that all 42 customers had a tenure of zero months. | I decided to replace the missing total charges with zero because these customers have not yet completed their first month of service and may not have accumulated any charges. This allows us to retain their records without estimating charges that may not have occurred. |
| 6 | Negative monthly charges | 4 | A pytest test identified four customer records with negative monthly charges. Further examination showed that all four customers had positive total charges. | I decided to retain these records and treat the negative monthly charges as legitimate account credits or adjustments rather than remove or replace them. This preserves the original billing information, although the assumption would need to be confirmed with the billing team. |

Final `pytest -v` output:

```
collected 13 items

tests/test_cleaning.py::test_duplicates_removed PASSED
tests/test_cleaning.py::test_invalid_ages_replaced PASSED
tests/test_cleaning.py::test_contract_types_standardized PASSED
tests/test_cleaning.py::test_payment_methods_standardized PASSED
tests/test_cleaning.py::test_missing_total_charges_replaced PASSED
tests/test_cleaning.py::test_clean_does_not_modify_input PASSED
tests/test_raw_data.py::test_churn_is_binary PASSED
tests/test_raw_data.py::test_customer_id_unique FAILED
tests/test_raw_data.py::test_age_is_plausible FAILED
tests/test_raw_data.py::test_monthly_charges_nonnegative FAILED
tests/test_raw_data.py::test_contract_type_valid FAILED
tests/test_raw_data.py::test_payment_method_valid FAILED
tests/test_raw_data.py::test_total_charges_not_missing FAILED

6 failed, 7 passed in 0.45s
```

## 2. What drives churn?

### Churn rate by contract type

| Contract type | Customers | Churn rate |
|---|---:|---:|
| Month-to-month | 1,638 | 43.9% |
| One year | 742 | 14.8% |
| Two year | 620 | 6.9% |

There appears to be a clear relationship between contract length and customer churn. Month-to-month customers had the highest churn rate at 43.9%, while customers with on year contracts had a churn rate of 
14.8% compared with the much lower 6.9% for customers with two-year contracts.

This suggests that month-to-month customers are at greater risk of churn and could be a priority for the retention team. Customers with longer contracts were less likely to churn, although this does not establish that contract length is the cause.

### My question:
I am interested in seeing if the type of internet service affects churn rate. So, does customer churn rate differ by type of internet service?

| Internet service | Customers | Churn rate |
|---|---:|---:|
| Fiber optic | 1,286 | 43.5% |
| No internet service | 624 | 19.1% |
| DSL | 1,090 | 17.8% |

The analysis showed that fiber optic customers had the highest churn rate at 43.5%, compared with 19.1% for customers without internet service and 17.8% for DSL customers.

In this dataset, fiber optic customers were more than twice as likely to churn as DSL customers. This suggests that the retention team should investigate why fiber optic customers are leaving at higher rates. Potential factors could include pricing, service expectations, or contract terms, but further analysis is needed to see if these factors are contributing to the different churn rates.


### Lazy query plan


```
SORT BY [descending: [true]] [col("churn_rate")]
  AGGREGATE[maintain_order: false]
    [len().alias("customers"), col("churn").mean().alias("churn_rate")] BY [col("internet_service")]
    FROM
    Csv SCAN [data/raw/churn_raw.csv]
    PROJECT 2/15 COLUMNS
    ESTIMATED ROWS: 2482
```

# What Polars optimized:
Polars used projection pushdown to read only the two columns needed for the analysis (internet_service and churn) instead of all 15 columns, which reduces unnecessary data processing.

## 3. Model comparison

| Model | CV AUC (mean ± sd) | Time |
|---|---|---|
| Logistic regression | 0.8309 ± 0.0014 | 0.07 sec |
| Gradient boosting | 0.8070 ± 0.0042 | 1.02 sec |
| TabICL | 0.8388 ± 0.0061 | 35.44 sec |

# Which model I would deploy, and why:
I would choose logistic regression for deployment because it achieved a mean AUC of 0.8309, which was only slightly lower than TabICL's 
0.8388. Logistic regression also had the lowest variation across the three cross-validation folds and was much faster to evaluate. Although TabICL achieved the highest AUC, I don't think the small improvement is worth the additional computational demands and increased variation across folds.

## 4. App
I created a Gradio app that uses the trained logistic regression model to estimate a customer's probability of churn based on their account information. The screenshots below demonstrate a successful prediction and the error message displayed when someone enters an invalid monthly charge.
![A prediction](screenshots/churn_prediction.png)
![The error message for bad input](screenshots/error_warning.png)

# Customer churn: <your name>

DAPT 619 · Fall 2026 homework. Instructions: `class-material/HW_instructions.md` in the course repo.

## How to run

```bash
git clone <your repo url>
cd <repo>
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
paste here
```

## 2. What drives churn?

### Churn rate by contract type

### My question:

### Lazy query plan

```
paste .explain() output here
```

What Polars optimized:

## 3. Model comparison

| Model | CV AUC (mean ± sd) | Time |
|---|---|---|
| Logistic regression | | |
| Gradient boosting | | |
| TabICL | | |

Which model I would deploy, and why:

## 4. App

![A prediction](screenshots/prediction.png)
![The error message for bad input](screenshots/error.png)

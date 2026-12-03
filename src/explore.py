"""Part 2: what drives churn? Run from the repo root:  python src/explore.py"""
import polars as pl
from cleaning import clean, load_raw

df = clean(load_raw())

# step 1: churn rate by contract type (number of customers and churn rate per contract type)
# my code to calculate customer count and churn rate by contract type
contract_churn = (
    df.group_by("contract_type")
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").mean().alias("churn_rate")
    )
    .sort("churn_rate", descending=True)
)

print("Churn rate by contract type:")
print(contract_churn)

# step 2: your own question for the retention team (combining two columns is a good idea)
# my code to answer-Does customer churn rate differ by type of internet service? 
# Compare churn rates by internet service type
internet_churn = (
    df.group_by("internet_service")
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").mean().alias("churn_rate")
    )
    .sort("churn_rate", descending=True)
)

print("\nChurn rate by internet service type:")
print(internet_churn)

# step 3: one of your queries as a lazy query: start from pl.scan_csv("data/raw/churn_raw.csv"),
#         then print(q.explain())
# my code for a lazy query: churn rate by internet service type
q = (
    pl.scan_csv("data/raw/churn_raw.csv")
    .group_by("internet_service")
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").mean().alias("churn_rate")
    )
    .sort("churn_rate", descending=True)
)

print("\nLazy query execution plan:")
print(q.explain())

import polars as pl


def load_raw(path="data/raw/churn_raw.csv"):
    return pl.read_csv(path)


def clean(df: pl.DataFrame) -> pl.DataFrame:
    """Return a cleaned copy of the raw data. Never modify the raw file."""

    # Remove exact duplicate customer records
    df = df.unique(maintain_order=True)

    # Replace invalid ages (0) with the median valid age
    median_age = df.filter(pl.col("age") > 0)["age"].median()
    df = df.with_columns(
        pl.when(pl.col("age") == 0)
        .then(pl.lit(median_age))
        .otherwise(pl.col("age"))
        .cast(pl.Int64)
        .alias("age")
    )

    # Standardize contract-type labels
    df = df.with_columns(
        pl.col("contract_type")
        .str.replace("month-to-month", "Month-to-month")
        .alias("contract_type")
    )

        # Remove extra spaces from payment-method labels
    df = df.with_columns(
        pl.col("payment_method")
        .str.strip_chars()
        .alias("payment_method")
    )

        # Replace missing total charges with zero
    df = df.with_columns(
        pl.col("total_charges")
        .fill_null(0)
        .alias("total_charges")
    )
    
    return df

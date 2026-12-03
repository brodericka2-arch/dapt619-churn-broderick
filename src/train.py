"""Part 3: compare three models with 3-fold cross-validated AUC. Run from the repo root:  python src/train.py"""
import time

import polars as pl
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier  # if tabicl won't install, see the Google Colab note in Part 3
from cleaning import clean, load_raw

SEED = 314

df = clean(load_raw())

# step 1: build the features X (a pandas DataFrame of numbers) and the target y
#         hint: drop customer_id and churn, one-hot encode the text columns with .to_dummies(),
#         then .to_pandas(); models can't use missing values, so handle any that are left
# my code to: 
# Separate the target from the customer features
y = df["churn"].to_numpy()

# Remove identifiers, the target, and information unavailable before cancellation
features = df.drop(["customer_id", "churn", "cancellation_reason"])

# Identify categorical columns that need one-hot encoding
categorical_columns = [
    col for col, dtype in features.schema.items()
    if dtype == pl.String
]

# Convert categorical columns to numbers while preserving numerical columns
X = (
    features
    .to_dummies(columns=categorical_columns)
    .fill_null(0)
    .to_pandas()
)
print("Feature matrix shape:", X.shape)
print("Target shape:", y.shape)
print("Missing feature values:", X.isna().sum().sum())
# step 2: set up 3-fold stratified cross-validation with shuffle=True and random_state=SEED
# my code to set up 3-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=SEED
)

# step 3: for each of the three models, run cross_val_score(..., scoring="roc_auc"),
#         and print the mean and standard deviation of the AUC and how long it took
# my code to evaluate logistic regression
# Evaluate logistic regression
lr = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000, random_state=SEED)
)

start = time.time()

lr_scores = cross_val_score(
    lr,
    X,
    y,
    cv=cv,
    scoring="roc_auc"
)

lr_time = time.time() - start

print("\nLogistic Regression Results:")
print("Mean AUC:", round(lr_scores.mean(), 4))
print("AUC Standard Deviation:", round(lr_scores.std(), 4))
print("Time (seconds):", round(lr_time, 2))

# Evaluate gradient boosting
gb = HistGradientBoostingClassifier(random_state=SEED)

start = time.time()

gb_scores = cross_val_score(
    gb,
    X,
    y,
    cv=cv,
    scoring="roc_auc"
)

gb_time = time.time() - start

print("\nGradient Boosting Results:")
print("Mean AUC:", round(gb_scores.mean(), 4))
print("AUC Standard Deviation:", round(gb_scores.std(), 4))
print("Time (seconds):", round(gb_time, 2))

# Evaluate TabICL
tabicl = TabICLClassifier()

start = time.time()

tabicl_scores = cross_val_score(
    tabicl,
    X,
    y,
    cv=cv,
    scoring="roc_auc"
)

tabicl_time = time.time() - start

print("\nTabICL Results:")
print("Mean AUC:", round(tabicl_scores.mean(), 4))
print("AUC Standard Deviation:", round(tabicl_scores.std(), 4))
print("Time (seconds):", round(tabicl_time, 2))

# step 4: fit the model you picked on all of X and y, and save it together with its feature columns,
#         so the app can line up a new customer's columns with the ones the model was trained on:
#         joblib.dump({"model": model, "columns": list(X.columns)}, "models/churn_model.joblib")
# my code to: 
# Train the selected model on all cleaned customer records
lr.fit(X, y)

# Save the trained model and its expected feature columns
joblib.dump(
    {"model": lr, "columns": list(X.columns)},
    "models/churn_model.joblib"
)

print("\nLogistic regression model saved successfully.")
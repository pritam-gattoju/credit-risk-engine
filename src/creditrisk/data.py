"""Load, clean and split the Lending Club loan book."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path=config.RAW_DATA) -> pd.DataFrame:
    return pd.read_csv(path)


def monthly_payment(principal, annual_rate, n_months):
    """Standard annuity payment (vectorised)."""
    r = np.asarray(annual_rate) / 12.0
    n = np.asarray(n_months)
    return principal * r / (1 - (1 + r) ** (-n))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["annual_inc"])            # 4 rows
    df["term_months"] = df["term"].str.extract(r"(\d+)").astype(int)
    df = df.drop(columns="term")

    # Rare home-ownership codes collapsed
    df["home_ownership"] = df["home_ownership"].replace({"NONE": "OTHER", "ANY": "OTHER"})

    # Winsorise extreme incomes / utilisation (data-entry outliers)
    df["annual_inc"] = df["annual_inc"].clip(upper=df["annual_inc"].quantile(0.995))
    df["revol_util"] = df["revol_util"].clip(upper=100)

    # Engineered affordability features (do NOT use int_rate -> no price leakage)
    df["loan_to_income"] = df["loan_amnt"] / df["annual_inc"]
    df["emp_length_missing"] = df["emp_length"].isna().astype(int)

    # Contractual economics, used for EAD / profitability only (not in the score)
    df["int_rate_dec"] = df["int_rate"] / 100.0
    df["installment"] = monthly_payment(df["loan_amnt"], df["int_rate_dec"], df["term_months"])
    return df.reset_index(drop=True)


NUMERIC_FEATURES = [
    "loan_amnt", "term_months", "emp_length", "annual_inc", "dti", "delinq_2yrs",
    "revol_util", "total_acc", "longest_credit_length", "loan_to_income",
]
CATEGORICAL_FEATURES = ["home_ownership", "purpose", "verification_status"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def split(df: pd.DataFrame, seed: int = config.SEED):
    """60 / 20 / 20 stratified train / validation / test split."""
    train, temp = train_test_split(df, test_size=0.4, stratify=df[config.TARGET], random_state=seed)
    valid, test = train_test_split(temp, test_size=0.5, stratify=temp[config.TARGET], random_state=seed)
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def load_and_split():
    df = clean(load_raw())
    return (df, *split(df))

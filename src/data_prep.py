"""
Data acquisition, validation, cleaning and feature engineering.

Design rules
------------
* Identifiers (RowNumber, CustomerId, Surname) are dropped - no generalisable signal.
* The target (Exited) is never used to build a feature, so there is no target leakage.
* Every engineered feature is a deterministic function of information available
  *before* the churn decision, so it could realistically be computed in a live bank
  system on the day a retention decision is made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------------------
# Loading & validation
# --------------------------------------------------------------------------------------
def load_raw(path=C.DATA_RAW) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. Run `python -m src.download` or place "
            "Churn_Modelling.csv in data/raw/."
        )
    df = pd.read_csv(path)
    _validate(df)
    return df


def _validate(df: pd.DataFrame) -> None:
    expected = {
        "RowNumber", "CustomerId", "Surname", "CreditScore", "Geography", "Gender",
        "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
        "IsActiveMember", "EstimatedSalary", "Exited",
    }
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")

    nulls = df.isna().sum()
    if nulls.any():
        raise ValueError(f"Dataset contains missing values: {nulls[nulls > 0].to_dict()}")

    if df["CustomerId"].duplicated().any():
        raise ValueError("CustomerId is not unique.")

    if df[C.TARGET].isna().any():
        raise ValueError("Target contains nulls.")

    bad_target = set(df[C.TARGET].unique()) - {0, 1}
    if bad_target:
        raise ValueError(f"Target must be binary 0/1; found {bad_target}")

    if df["Age"].min() < 18:
        raise ValueError("Found customers younger than 18.")

    if not df["NumOfProducts"].between(1, 4).all():
        raise ValueError("NumOfProducts outside the documented 1-4 range.")


# --------------------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add behavioural features that the EDA shows matter, using only pre-outcome data."""
    out = df.copy()

    # ~36% of customers hold a zero balance. That is a structurally different
    # relationship with the bank (transactional rather than deposit-led), not merely
    # "a low balance", so it deserves its own flag.
    out["ZeroBalance"] = (out["Balance"] == 0).astype(int)

    # Deposit intensity relative to income - a proxy for how much of the customer's
    # wealth the bank actually holds.
    out["BalanceToSalary"] = out["Balance"] / (out["EstimatedSalary"] + 1.0)

    # Tenure relative to age: ten years with the bank at 25 is a different
    # relationship from ten years at 60.
    out["TenureRatio"] = out["Tenure"] / out["Age"]

    # The product relationship is strongly non-monotonic (3-4 products churn far more
    # than 2), so collapse the sparse tail into one bucket.
    out["ProductsBin"] = np.where(out["NumOfProducts"] >= 3, "3+", out["NumOfProducts"].astype(str))

    # Activity only matters through the depth of the relationship, so model the
    # interaction explicitly rather than hoping a linear model finds it.
    out["Active_x_Products"] = out["IsActiveMember"] * out["NumOfProducts"]

    return out


def add_eda_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Coarse bands used only for descriptive tables/plots (never as model inputs)."""
    out = df.copy()
    out["AgeBand"] = pd.cut(
        out["Age"],
        bins=[17, 29, 39, 49, 59, 200],
        labels=["18-29", "30-39", "40-49", "50-59", "60+"],
    )
    out["TenureBand"] = pd.cut(
        out["Tenure"], bins=[-1, 2, 5, 8, 10], labels=["0-2 yrs", "3-5 yrs", "6-8 yrs", "9-10 yrs"]
    )
    out["BalanceBand"] = pd.cut(
        out["Balance"],
        bins=[-1, 0, 100_000, 125_000, 150_000, 1e9],
        labels=["Zero", "<100k", "100-125k", "125-150k", "150k+"],
    )
    out["CreditBand"] = pd.cut(
        out["CreditScore"], bins=[0, 579, 719, 850], labels=["Poor (<580)", "Fair (580-719)", "Good (720+)"]
    )
    return out


# --------------------------------------------------------------------------------------
# Public helpers
# --------------------------------------------------------------------------------------
ENGINEERED_FEATURES = [
    "ZeroBalance",
    "BalanceToSalary",
    "TenureRatio",
    "ProductsBin",
    "Active_x_Products",
]


def build_dataset(save: bool = True):
    """Return (X, y, full_df) ready for modelling.

    X contains raw numeric + categorical columns plus engineered features.
    full_df retains everything (including the target) for EDA and exposure analysis.
    """
    raw = load_raw()
    df = engineer_features(raw)

    y = df[C.TARGET].astype(int)
    drop = set(C.ID_COLUMNS) | {C.TARGET}
    X = df[[c for c in df.columns if c not in drop]].copy()

    if save:
        df.to_csv(C.DATA_PROCESSED, index=False)
    return X, y, df


def feature_columns(engineered: bool = True, linear: bool = False) -> tuple[list[str], list[str]]:
    """Return (numeric_features, categorical_features) for a given model family.

    `NumOfProducts` stays a single ordinal column (1-4); a tree can split on the four
    values directly. The *linear* model cannot express that non-monotonic relationship,
    so it additionally receives `ProductsBin` as a one-hot categorical. This is why the
    feature screen shows engineering helping logistic regression far more than boosting.
    """
    numeric = list(C.NUMERIC)
    categorical = list(C.CATEGORICAL)
    if engineered:
        numeric += ["ZeroBalance", "BalanceToSalary", "TenureRatio", "Active_x_Products"]
        if linear:
            categorical += ["ProductsBin"]
    return numeric, categorical


if __name__ == "__main__":
    X, y, df = build_dataset()
    print(f"Rows: {len(X):,} | Columns: {X.shape[1]} | Churn rate: {y.mean():.2%}")
    print(f"Saved cleaned dataset -> {C.DATA_PROCESSED}")

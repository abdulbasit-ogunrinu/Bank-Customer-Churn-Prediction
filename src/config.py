"""
Central configuration: paths, random seeds, column roles and business assumptions.

Every assumption that affects a headline number lives here so that the analysis is
reproducible and the business case can be re-run under different beliefs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "Churn_Modelling.csv"
DATA_PROCESSED = ROOT / "data" / "processed" / "churn_clean.csv"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
MODELS = OUT / "models"
REPORTS = ROOT / "reports"

for _p in (DATA_PROCESSED.parent, FIG, TAB, MODELS, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.20
N_CV_FOLDS = 5
N_ITER_SEARCH = 40  # randomised-search iterations per model

# --------------------------------------------------------------------------------------
# Column roles
# --------------------------------------------------------------------------------------
TARGET = "Exited"

# Dropped before modelling: pure identifiers and a free-text name field.
# They carry no generalisable signal and would only invite leakage / overfitting.
ID_COLUMNS = ["RowNumber", "CustomerId", "Surname"]

CATEGORICAL = ["Geography", "Gender"]
NUMERIC = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

# --------------------------------------------------------------------------------------
# Business / financial assumptions
#
# IMPORTANT: the dataset records *account balances*, not bank revenue or profit.
# Tier-A analysis (balance exposure) needs no assumption at all.
# Tier-B analysis (expected contribution at risk, cost-optimal threshold) needs the
# assumptions below, which are clearly labelled and stress-tested with a sensitivity grid.
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BusinessCase:
    # Cost of a retention intervention per customer contacted (call-centre time,
    # relationship-manager time, fee waiver or rate uplift on a deposit).
    contact_cost: float = 100.0

    # Probability that a genuine churner who is contacted actually stays.
    retention_success_rate: float = 0.25

    # Net interest margin applied to deposit balances (annual, decimal).
    net_margin_rate: float = 0.02

    # Annual non-balance contribution per customer (card and account fees, payments).
    annual_fee_income: float = 50.0

    # Horizon over which contribution is counted as at risk (years). One year is
    # deliberately conservative: it matches an annual retention budget and avoids
    # capitalising an unproven lifetime relationship.
    horizon_years: float = 1.0

    def contribution(self, balance):
        """Annual (or horizon-adjusted) contribution proxy for a customer."""
        return (self.net_margin_rate * balance + self.annual_fee_income) * self.horizon_years

    def break_even_probability(self, value):
        """Smallest churn probability at which contacting a customer pays for itself.

        Targeting is worthwhile when  p * s * V > C
        =>  p* = C / (s * V)

        where V is the contribution at risk, s the retention success rate and C the
        contact cost. Because p* falls as V rises, high-value customers justify a
        *lower* probability threshold - the core of value-weighted prioritisation.
        """
        return self.contact_cost / (self.retention_success_rate * value)


BASE_CASE = BusinessCase()

# Grid used for the threshold sensitivity analysis.
CONTACT_COST_GRID = [25.0, 50.0, 100.0, 150.0, 250.0]
RETENTION_SUCCESS_GRID = [0.10, 0.15, 0.25, 0.35, 0.45]

# Alternative intervention designs. The point of this table is that the optimal
# probability threshold is an output of the *intervention*, not a property of the model.
CHANNELS = [
    ("Digital nudge (email / app)", 25.0, 0.15),
    ("Blended programme (base case)", 100.0, 0.25),
    ("Assisted call + fee waiver", 250.0, 0.45),
]

# Probability thresholds swept when building threshold-comparison tables.
THRESHOLD_GRID = [round(x, 3) for x in np.arange(0.02, 0.96, 0.01)]

# Risk tiers used for segmentation and the exposure waterfall.
RISK_TIERS = [
    ("Very High", 0.60, 1.00),
    ("High", 0.40, 0.60),
    ("Medium", 0.20, 0.40),
    ("Low", 0.00, 0.20),
]

PALETTE = {
    "navy": "#12355B",
    "teal": "#1B998B",
    "amber": "#ED9B40",
    "coral": "#D64550",
    "slate": "#5C6B73",
    "light": "#E8EDF2",
}

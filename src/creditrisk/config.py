"""Central configuration: paths, modelling choices and economic assumptions.

Every assumption that drives a dollar figure lives here so it can be
challenged and changed in one place (and is mirrored as an input cell in
the Excel workbook).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = ROOT / "data" / "raw" / "lending_club_loans.csv.gz"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

SEED = 42
TARGET = "bad_loan"

# Features deliberately EXCLUDED from the scorecard
#  - int_rate: the lender's own risk price; using it would just re-learn
#    Lending Club's model instead of building an independent score.
#    It is used later as the revenue driver in the profitability analysis.
#  - addr_state: geography can proxy for protected classes (ECOA /
#    Reg B fair-lending risk), so it is kept out of the decision model.
EXCLUDED_FROM_MODEL = ["int_rate", "addr_state"]

# ---- Credit-loss assumptions -------------------------------------------
LGD_BASE = 0.85          # unsecured consumer loan, ~15% post-charge-off recovery
LGD_DOWNTURN = 0.92      # downturn LGD used in stress scenarios
COST_OF_FUNDS = 0.045    # annual funding rate on outstanding balance
OPEX_RATE = 0.015        # annual servicing / operating cost on balance
ORIGINATION_FEE = 0.03   # upfront fee as % of principal
HURDLE_RATE = 0.12       # required return on equity capital
TAX_RATE = 0.21

# ---- Basel / portfolio model --------------------------------------------
CONFIDENCE = 0.999       # Basel IRB confidence level
N_SIMULATIONS = 50_000   # Monte Carlo draws of the systematic factor

# Scorecard scaling: 600 points at 50:1 good:bad odds, 20 points to double the odds
BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20

# Stress scenarios expressed as percentiles of the systematic risk factor
# (one-factor Vasicek model). 0.5 = median economy.
SCENARIOS = {
    "Baseline": 0.50,
    "Adverse (1-in-10 yr)": 0.90,
    "Severe (1-in-25 yr)": 0.96,
    "Extreme (1-in-100 yr)": 0.99,
}

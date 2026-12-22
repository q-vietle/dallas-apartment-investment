"""Project configuration: markets, series identifiers, publication lags, paths."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
for _p in (RAW, INTERIM, PROCESSED):
    _p.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg2://apt:apt@localhost:5432/apartment"
)

# ---------------------------------------------------------------------------
# Markets. `focus` = the six markets studied; the others widen the training
# panel for the pooled models (panel FE, Random Forest, XGBoost) only.
# st = state FIPS used by BLS CES/LAUS metro series codes.
# ---------------------------------------------------------------------------
METROS = [
    # key,  display name,        Zillow RegionName,   CBSA,   st,  focus
    ("DAL", "Dallas-Fort Worth", "Dallas, TX",         "19100", "48", True),
    ("AUS", "Austin",            "Austin, TX",         "12420", "48", True),
    ("HOU", "Houston",           "Houston, TX",        "26420", "48", True),
    ("ATL", "Atlanta",           "Atlanta, GA",        "12060", "13", True),
    ("PHX", "Phoenix",           "Phoenix, AZ",        "38060", "04", True),
    ("CLT", "Charlotte",         "Charlotte, NC",      "16740", "37", True),
    ("SAT", "San Antonio",       "San Antonio, TX",    "41700", "48", False),
    ("NSH", "Nashville",         "Nashville, TN",      "34980", "47", False),
    ("RDU", "Raleigh",           "Raleigh, NC",        "39580", "37", False),
    ("ORL", "Orlando",           "Orlando, FL",        "36740", "12", False),
    ("TPA", "Tampa",             "Tampa, FL",          "45300", "12", False),
    ("JAX", "Jacksonville",      "Jacksonville, FL",   "27260", "12", False),
    ("MIA", "Miami",             "Miami, FL",          "33100", "12", False),
    ("LAS", "Las Vegas",         "Las Vegas, NV",      "29820", "32", False),
    ("DEN", "Denver",            "Denver, CO",         "19740", "08", False),
    ("SLC", "Salt Lake City",    "Salt Lake City, UT", "41620", "49", False),
    ("SEA", "Seattle",           "Seattle, WA",        "42660", "53", False),
    ("MSP", "Minneapolis",       "Minneapolis, MN",    "33460", "27", False),
    ("MCI", "Kansas City",       "Kansas City, MO",    "28140", "29", False),
    ("CMH", "Columbus",          "Columbus, OH",       "18140", "39", False),
    ("IND", "Indianapolis",      "Indianapolis, IN",   "26900", "18", False),
    ("CHI", "Chicago",           "Chicago, IL",        "16980", "17", False),
    ("LAX", "Los Angeles",       "Los Angeles, CA",    "31080", "06", False),
    ("RIV", "Riverside",         "Riverside, CA",      "40140", "06", False),
]
METRO_COLS = ["key", "name", "zillow", "cbsa", "st", "focus"]
FOCUS = [m[0] for m in METROS if m[5]]
NAMES = {m[0]: m[1] for m in METROS}

# BLS series templates (CES state & metro, LAUS metro)
def bls_codes(st: str, cbsa: str) -> dict[str, str]:
    return {
        "emp": f"SMS{st}{cbsa}0000000001",    # total nonfarm, SA, thousands
        "ahe": f"SMU{st}{cbsa}0500000003",    # avg hourly earnings, private, NSA
        "unemp": f"LAUMT{st}{cbsa}00000003",  # unemployment rate, NSA
    }

# National BLS series (CPI) - pulled from BLS directly
BLS_NATIONAL = {
    "cpi": "CUSR0000SA0",          # CPI-U all items, SA
    "cpi_rent": "CUSR0000SEHA",    # CPI rent of primary residence, SA
}

# FRED series (with fallbacks implemented in ingest.py)
FRED_SERIES = {
    "mortgage30": "MORTGAGE30US",  # weekly -> monthly mean (fallback: Freddie Mac PMMS)
    "ust10": "DGS10",              # daily -> monthly mean  (fallback: US Treasury)
    "fedfunds": "FEDFUNDS",        # monthly               (fallback: NY Fed EFFR)
    "us_permits_5p": "PERMIT5",    # SAAR thousands         (fallback: Census NRC, NSA)
    "us_starts_5p": "HOUST5F",
    "us_compl_5p": "COMPU5MUSA",
    "us_undercon_5p": "UNDCON5MUSA",
}

# ---------------------------------------------------------------------------
# Publication lags, in months, relative to a forecast origin at the END of
# month T. A lag of L means the latest value usable at origin T is for month
# T-L. Chosen from each agency's release calendar (conservative side).
# ---------------------------------------------------------------------------
PUB_LAG = {
    "zori": 1,        # Zillow publishes month m around mid m+1
    "permits": 2,     # BPS metro (CBSA) monthly file for m posted ~mid/late m+1; use 2
    "emp": 1,         # CES state & metro: ~3rd Friday of m+1
    "ahe": 1,
    "unemp": 2,       # LAUS metro: end of m+1 / early m+2
    "cpi": 1,
    "us_construction": 1,  # New Residential Construction: ~12th business day of m+1
    "rates": 0,       # market rates (mortgage, 10y, fed funds) known at month end
}
# ACS 1-year estimates for year Y are released in September of Y+1.
ACS_RELEASE_MONTH = 9

HORIZONS = [6, 12]
BACKTEST_START = "2018-01"   # first forecast origin evaluated
TRAIN_MIN_MONTHS = 24        # min target-realized history before first fit

# Underwriting assumptions for a hypothetical building
UW = dict(
    units=200,
    rent=1600.0,
    occupancy=0.94,
    opex_ratio=0.40,          # of effective gross income, year 1
    price=38_000_000.0,
    hold_years=5,
    ltv=0.60,
    loan_rate=0.0675,         # 10y UST ~5.0% (Dec-2026) + ~175bp agency spread
    amort_years=30,
    capex_per_unit=300.0,     # replacement reserve, $/unit/yr
    closing_cost_pct=0.015,
    selling_cost_pct=0.02,
    expense_growth=0.03,
    exit_cap_spread=0.0025,   # exit cap = going-in cap + 25 bp (base)
    hurdle=0.10,              # levered IRR hurdle (illustrative)
    min_dscr=1.25,
    min_chance=0.75,          # decision rule: pay no more than the price with this chance of the hurdle
)

# Monte Carlo assumptions set by hand. No data source is behind them;
# underwriting.simulation_checks shows how much the results depend on each.
MC = dict(
    occ_beta=0.35,            # assumption: occupancy moves 0.35 points per point of rent growth above average
    occ_sd=0.010,             # assumption: other variation in occupancy, 1 point
    cap_sd=0.005,             # assumption: resale yield varies by 0.5 points
    cap_rent_corr=-0.3,       # assumption: resale yield falls when rents grow fast
    exp_sd=0.01,              # assumption: expense growth varies by 1 point a year
)

'''
Central config for FE 620 project

All paths and shared default constants are defined here
'''
from datetime import date
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR       = PROJECT_ROOT / "data"
CHAINS_DIR     = DATA_DIR / "chains"
UNDERLYING_DIR = DATA_DIR / "underlying"
RATES_DIR      = DATA_DIR / "rates"
RESULTS_DIR    = PROJECT_ROOT / "results"
FIGURES_DIR    = PROJECT_ROOT / "figures"

SPY_DAILY_CSV     = UNDERLYING_DIR / "spy_daily.csv"
SPY_DIVIDENDS_CSV = UNDERLYING_DIR / "spy_dividends.csv"
TREASURY_CSV      = RATES_DIR / "treasury_yield_curve.csv"

# Base market conventions
TICKER = "SPY"

# Day count:
#   Time to expiry T  -> CALENDAR days / 365.0
#   TRADING_DAYS_PER_YEAR is used ONLY to annualize historical vol
#   from daily returns. Never use 252 for T.
TRADING_DAYS_PER_YEAR  = 252
CALENDAR_DAYS_PER_YEAR = 365.0

# Create directories on import (folder sanity check)
for _d in (DATA_DIR, CHAINS_DIR, UNDERLYING_DIR, RATES_DIR,
           RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Tree defaults
# Everyone use this number
DEFAULT_STEPS = 500
CONVERGENCE_STEPS = [10, 25, 50, 100, 200, 400, 800, 1600, 3200]

# Dummy parameters for tests and validation
# With these inputs q*S < r*K, so early exercise is never optimal for the
# call: American call == European call. The American put is strictly
# greater than the European put because r > 0.
TEST_PARAMS = {
    "S": 100.0,
    "K": 100.0,
    "T": 0.5,
    "r": 0.04,
    "q": 0.012,
    "sigma": 0.20,
}

# q > r so the call's early-exercise branch actually triggers.
# TEST_PARAMS alone never exercises that code path.
TEST_PARAMS_HIGH_DIV = {**TEST_PARAMS, "q": 0.08}

# Option universe filters
# Shared so the pricing, calibration and hedging work all use the same set of contracts.
## ADD LATER HOW MANY CONTRACTS ARE DROPPED
MIN_MATURITY_DAYS = 30
MAX_MATURITY_DAYS = 180
MIN_OPEN_INTEREST = 50
# Moneyness is defined as K / S  (strike divided by spot).
#   K/S < 1  -> strike below spot  (ITM call, OTM put)
#   K/S > 1  -> strike above spot  (OTM call, ITM put)
MONEYNESS_RANGE   = (0.85, 1.15)
# Market price for model-vs-market comparison is the bid-ask mid.
# Quotes with bid <= 0 or ask <= 0 are dropped before taking the mid.
MARKET_PRICE_FIELD  = "mid"
MAX_RELATIVE_SPREAD = 0.25   # drop quotes where (ask - bid) / mid exceeds this

# Snapshot naming
CHAIN_FILENAME_FMT = "SPY_chain_{date}.csv"   # date formatted YYYY-MM-DD

def chain_path(date_str: str) -> Path:
    """Path to the option-chain snapshot for a given YYYY-MM-DD date.

    Raises ValueError if date_str is not a valid date (e.g. "2026-11-7" or "2026-02-30").
    """
    try:
        d = date.fromisoformat(date_str)
    except ValueError as e:
        raise ValueError(f"chain_path expects a YYYY-MM-DD date, got {date_str!r}") from e
    # Build the name from the parsed date so the format is always YYYY-MM-DD
    return CHAINS_DIR / CHAIN_FILENAME_FMT.format(date=d.isoformat())
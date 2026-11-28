'''
Central config for FE 620 project

All paths and shared default constants are defined here
'''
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
TRADING_DAYS_PER_YEAR  = 252
CALENDAR_DAYS_PER_YEAR = 365.0

# Create directories on import (folder sanity check)
for _d in (DATA_DIR, CHAINS_DIR, UNDERLYING_DIR, RATES_DIR,
           RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Tree defaults
# DEFAULT_STEPS is set by notebook 02. Everyone use this number
DEFAULT_STEPS = 500
CONVERGENCE_STEPS = [10, 25, 50, 100, 200, 400, 800, 1600, 3200]

# Dummy parameters for tests and validation
TEST_PARAMS = {
    "S": 100.0,
    "K": 100.0,
    "T": 0.5,
    "r": 0.04,
    "q": 0.012,
    "sigma": 0.20,
}

# Option universe filters
# Shared so the pricing, calibration and hedging work all use the same set of contracts.
MIN_MATURITY_DAYS = 30
MAX_MATURITY_DAYS = 180
MIN_OPEN_INTEREST = 50
MONEYNESS_RANGE   = (0.85, 1.15)

# Snapshot naming
CHAIN_FILENAME_FMT = "SPY_chain_{date}.csv"   # date formatted YYYY-MM-DD

def chain_path(date_str: str) -> Path:
    """Path to the option-chain snapshot for a given YYYY-MM-DD date."""
    return CHAINS_DIR / CHAIN_FILENAME_FMT.format(date=date_str)
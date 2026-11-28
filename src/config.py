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



"""
Convert the Bloomberg HP-export workbook into project CSVs (owner: Cal).

The workbook (pulled at the Hanlon Lab, Nov 30 2026) has one tab per option
contract, each laid out by Bloomberg's HP export:

    B1  = security, e.g. "SPY US 12/18/26 P700 Equity"
    row 8 onward: Date | PX_ASK | PX_BID

plus a 'SPY prices' tab (Date | PX_LAST, no header).

Usage (from the project root):
    python -m src.bloomberg_import path/to/SPY_options.xlsx

Writes:
    data/bloomberg/option_history.csv   one row per contract per day
    data/bloomberg/spy_px_last.csv      Bloomberg SPY closes
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

BBG_DIR = config.DATA_DIR / "bloomberg"
OPTION_HISTORY_CSV = BBG_DIR / "option_history.csv"
SPY_PX_CSV = BBG_DIR / "spy_px_last.csv"

_TICKER = re.compile(r"SPY US (\d{1,2})/(\d{1,2})/(\d{2}) ([CP])(\d+(?:\.\d+)?) Equity")


def parse_ticker(ticker: str) -> dict:
    """'SPY US 12/18/26 P700 Equity' -> expiry, option_type, strike."""
    m = _TICKER.search(str(ticker))
    if not m:
        raise ValueError(f"Not an SPY option ticker: {ticker!r}")
    mo, dy, yy, cp, k = m.groups()
    return {"ticker": ticker.strip(),
            "expiry": pd.Timestamp(2000 + int(yy), int(mo), int(dy)).date().isoformat(),
            "option_type": "call" if cp == "C" else "put",
            "strike": float(k)}


def read_option_sheet(xls: pd.ExcelFile, sheet: str) -> pd.DataFrame:
    raw = pd.read_excel(xls, sheet, header=None)
    info = parse_ticker(raw.iloc[0, 1])
    hdr = [str(h).strip().upper() for h in raw.iloc[6]]
    body = raw.iloc[7:].copy()
    body.columns = hdr[:body.shape[1]]
    body = body.rename(columns={"DATE": "date", "PX_ASK": "ask", "PX_BID": "bid",
                                "PX_LAST": "last", "IVOL_MID": "bbg_ivol_mid"})
    body = body.dropna(subset=["date"])
    body["date"] = pd.to_datetime(body["date"]).dt.date.astype(str)
    for c in ("ask", "bid", "last", "bbg_ivol_mid"):
        if c in body:
            body[c] = pd.to_numeric(body[c], errors="coerce")
    for k, v in info.items():
        body[k] = v
    return body


def convert(xlsx_path: str | Path, save: bool = True):
    xls = pd.ExcelFile(xlsx_path)
    frames, spy = [], None
    for s in xls.sheet_names:
        if s.strip().lower().startswith("spy price"):
            spy = pd.read_excel(xls, s, header=None).iloc[:, :2]
            spy.columns = ["Date", "PX_LAST"]
            spy["Date"] = pd.to_datetime(spy["Date"]).dt.date.astype(str)
            continue
        frames.append(read_option_sheet(xls, s))

    opt = pd.concat(frames, ignore_index=True)
    opt = opt.dropna(subset=["bid", "ask"], how="all")
    opt["mid"] = 0.5 * (opt["bid"] + opt["ask"])
    opt["rel_spread"] = (opt["ask"] - opt["bid"]) / opt["mid"]
    cols = ["date", "ticker", "expiry", "option_type", "strike", "bid", "ask",
            "mid", "rel_spread"] + [c for c in ("last", "bbg_ivol_mid") if c in opt]
    opt = opt[cols].sort_values(["expiry", "option_type", "strike", "date"]
                                ).reset_index(drop=True)
    if save:
        BBG_DIR.mkdir(parents=True, exist_ok=True)
        opt.to_csv(OPTION_HISTORY_CSV, index=False)
        if spy is not None:
            spy.to_csv(SPY_PX_CSV, index=False)
    return opt, spy


def load_option_history() -> pd.DataFrame:
    return pd.read_csv(OPTION_HISTORY_CSV, parse_dates=["date"])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    o, s = convert(sys.argv[1])
    print(f"{o['ticker'].nunique()} contracts, {len(o)} rows, "
          f"{o['date'].min()} to {o['date'].max()} -> {OPTION_HISTORY_CSV}")
    if s is not None:
        print(f"SPY closes: {len(s)} rows -> {SPY_PX_CSV}")

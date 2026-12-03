"""Price a saved SPY chain with the shared CRR tree and compare it with quotes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibration, config
from .binomial import crr_option_pricer


HISTORICAL_VOL_LOOKBACK = 63
ATM_BAND = 0.02


def _market_inputs(as_of: pd.Timestamp, spot: float) -> tuple[dict, pd.DataFrame]:
    prices = calibration.load_spy_daily().loc[:as_of].dropna(subset=["Adj Close"])
    curve = calibration.curve_on(calibration.load_treasury(), as_of)
    published_path = config.RESULTS_DIR / f"market_inputs_{as_of.date()}.csv"
    if published_path.is_file():
        published = pd.read_csv(published_path)
        if (
            len(published) != 1
            or pd.Timestamp(published["as_of"].iat[0]) != as_of
            or not np.isclose(published["spot"].iat[0], spot, rtol=0, atol=1e-8)
        ):
            raise ValueError(f"{published_path.name} does not match the selected option snapshot.")
        volatility = float(published["sigma_hist_63d"].iat[0])
        dividend_yield = float(published["q"].iat[0])
        source = published_path.name
    else:
        if len(prices) < HISTORICAL_VOL_LOOKBACK + 1:
            raise ValueError("The historical volatility estimate requires at least 64 adjusted closes.")
        volatility = calibration.historical_vol(prices["Adj Close"], HISTORICAL_VOL_LOOKBACK)
        dividend_yield = calibration.dividend_yield(
            calibration.load_dividends(), float(prices["Close"].iloc[-1]), as_of
        )
        source = "Calibration from the saved SPY and Treasury series"

    if prices.empty or not np.isfinite(volatility) or volatility <= 0 or not np.isfinite(dividend_yield):
        raise ValueError(f"Invalid market inputs for {as_of.date()}.")
    return {
        "as_of": as_of.date().isoformat(),
        "spot": spot,
        "volatility": volatility,
        "volatility_lookback": HISTORICAL_VOL_LOOKBACK,
        "last_adjusted_close": prices.index[-1].date().isoformat(),
        "dividend_yield": dividend_yield,
        "treasury_curve_date": curve.attrs["curve_date"].date().isoformat(),
        "calibration_source": source,
        "steps": config.DEFAULT_STEPS,
    }, curve


def _price_chain(quotes: pd.DataFrame, inputs: dict, curve: pd.DataFrame) -> pd.DataFrame:
    priced = quotes.copy()
    priced["r"] = calibration.rate_for_maturity(priced["T"].to_numpy(), curve)
    priced["q"] = inputs["dividend_yield"]
    priced["sigma"] = inputs["volatility"]
    priced["tree_steps"] = inputs["steps"]

    low_strike = priced["moneyness"].lt(1 - ATM_BAND)
    high_strike = priced["moneyness"].gt(1 + ATM_BAND)
    call = priced["option_type"].eq("call")
    in_money = (call & low_strike) | (~call & high_strike)
    priced["moneyness_bucket"] = np.select(
        [in_money, low_strike | high_strike], ["ITM", "OTM"], default="ATM"
    )

    # One historical vol for every contract, rates from the Treasury curve
    rate_fn = lambda T: calibration.rate_for_maturity(T, curve)
    sigma_fn = lambda row: inputs["volatility"]
    for model, american in (("american", True), ("european", False)):
        model_priced = price_chain(
            quotes, inputs["spot"], inputs["dividend_yield"], rate_fn, sigma_fn,
            steps=inputs["steps"], american=american,
        )
        priced[f"{model}_price"] = model_priced["model_price"]
        priced[f"{model}_signed_error"] = model_priced["signed_error"]
        priced[f"{model}_absolute_error"] = model_priced["abs_error"]
        priced[f"{model}_inside_bid_ask"] = model_priced["in_spread"]
    priced["early_exercise_premium"] = priced["american_price"] - priced["european_price"]
    return priced


def price_chain(chain: pd.DataFrame, S: float, q: float, rate_fn, sigma_fn,
                steps: int = config.DEFAULT_STEPS, american: bool = True) -> pd.DataFrame:
    """Price every row of a chain with the CRR tree and compare it with the quotes.

    chain:    needs strike, T, option_type, mid, bid, ask
    rate_fn:  function T -> continuous risk-free rate
    sigma_fn: function row -> volatility for that option, e.g.
              lambda row: sigma_hist          (one vol for every contract)
              lambda row: row.iv              (each option's own implied vol)
    Adds columns r, q, sigma, model_price, signed_error, abs_error, in_spread.
    """
    priced = chain.copy()
    priced["r"] = rate_fn(priced["T"].to_numpy())
    priced["q"] = q
    priced["sigma"] = [sigma_fn(row) for row in priced.itertuples(index=False)]

    contracts = list(priced[["strike", "T", "r", "sigma", "option_type"]].itertuples(index=False, name=None))
    priced["model_price"] = [
        crr_option_pricer(S, strike, maturity, rate, q, sigma, option_type, steps=steps, american=american)
        for strike, maturity, rate, sigma, option_type in contracts
    ]
    priced["signed_error"] = priced["model_price"] - priced["mid"]
    priced["abs_error"] = priced["signed_error"].abs()
    priced["in_spread"] = priced["model_price"].between(priced["bid"], priced["ask"])
    return priced


def _summarize(priced: pd.DataFrame, as_of: str) -> pd.DataFrame:
    groups = [("overall", "all", priced)]
    for column in ("option_type", "expiry", "moneyness_bucket"):
        groups.extend((column, label, subset) for label, subset in priced.groupby(column, sort=True))

    rows = []
    for group, label, subset in groups:
        for model in ("american", "european"):
            errors = subset[f"{model}_signed_error"]
            rows.append({
                "as_of": as_of,
                "group": group,
                "group_value": label,
                "model": model,
                "contracts": len(subset),
                "min_days": int(subset["days"].min()),
                "max_days": int(subset["days"].max()),
                "mean_signed_error": errors.mean(),
                "mean_absolute_error": subset[f"{model}_absolute_error"].mean(),
                "rmse": np.sqrt(errors.pow(2).mean()),
                "share_in_spread": subset[f"{model}_inside_bid_ask"].mean(),
            })
    return pd.DataFrame(rows)


def run_comparison(snapshot: str | None = None, *, output_dir: Path = config.RESULTS_DIR):
    """Price the selected snapshot and save the contract and group-level CSVs."""
    chain = calibration.load_chain(snapshot)
    as_of = pd.Timestamp(chain.attrs["snapshot_date"])
    spots = chain["underlying_price"].unique()
    if len(spots) != 1 or not np.isfinite(spots[0]) or spots[0] <= 0:
        raise ValueError("The option snapshot must contain a single valid SPY spot.")
    spot = float(spots[0])
    clean = calibration.clean_chain(
        chain, as_of=as_of, spot=spot, min_days=config.MIN_MATURITY_DAYS,
        max_days=config.MAX_MATURITY_DAYS, moneyness=config.MONEYNESS_RANGE,
        max_rel_spread=config.MAX_RELATIVE_SPREAD, min_open_interest=config.MIN_OPEN_INTEREST,
    )
    if clean.empty:
        raise ValueError(f"No contracts pass the shared quote filters on {as_of.date()}.")

    inputs, curve = _market_inputs(as_of, spot)
    inputs["raw_contracts"] = len(chain)
    priced = _price_chain(clean, inputs, curve)
    summary = _summarize(priced, inputs["as_of"])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    priced.to_csv(output_dir / f"priced_chain_{inputs['as_of']}.csv", index=False)
    summary.to_csv(output_dir / f"model_vs_market_summary_{inputs['as_of']}.csv", index=False)
    return inputs, priced, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", help="Saved chain date (YYYY-MM-DD). Defaults to the newest snapshot.")
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    inputs, priced, _ = run_comparison(args.snapshot, output_dir=args.output_dir)
    print(f"Priced {len(priced):,} contracts on {inputs['as_of']} with {inputs['steps']} CRR steps.")


if __name__ == "__main__":
    main()

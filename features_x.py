"""STEP D - experiment 1: features from other markets.

For every market pulled by pull_markets.py this adds its log return over
1, 4 and 24 of ITS OWN bars. If silver exists, it also adds the 4-bar and
24-bar change of the gold/silver ratio.

No look-ahead
- All files come from the same server, so the candle times mean the same thing.
- A candle stamped 10:00 closes at 11:00, for gold and for the other market.
  So at the close of gold's 10:00 candle, the other market's 10:00 candle is
  also finished and may be used. Anything stamped later may not.
- pandas.merge_asof(direction="backward") picks, for each gold candle, the
  latest other-market candle with time <= the gold candle time.
- tolerance = 2 hours: if the other market's latest candle is older than that
  (its market is closed), the feature is left as NaN.

Missing values stay NaN here. Gradient boosting handles NaN itself; the
logistic regression pipeline replaces NaN with 0.

Output: data/dataset_x.csv = data/dataset.csv (same rows) + the new columns.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
CLEAN_FILE = DATA_DIR / "xauusd_h1_clean.csv"
DATASET_FILE = DATA_DIR / "dataset.csv"
DATASET_X_FILE = DATA_DIR / "dataset_x.csv"
INFO_FILE = DATA_DIR / "broker_info.json"

RETURN_BARS = [1, 4, 24]
TOLERANCE = pd.Timedelta(hours=2)


def align_to_gold(gold_times, other):
    """For each gold candle, take the latest row of `other` with time <= gold time."""
    left = pd.DataFrame({"time": gold_times})
    return pd.merge_asof(
        left, other.sort_values("time"), on="time", direction="backward", tolerance=TOLERANCE
    )


def build_cross_features(gold, symbols):
    """Return a DataFrame with gold's time column + the other-market features.

    gold    - the gold candles (needs columns time and close)
    symbols - list of symbol names, e.g. ["EURUSD", "XAGUSD"]
    """
    out = pd.DataFrame({"time": gold["time"]})

    for symbol in symbols:
        other = pd.read_csv(DATA_DIR / f"{symbol.lower()}_h1.csv", parse_dates=["time"])
        name = symbol.lower()

        # Returns are computed on the other market's own bars (backward only).
        log_close = np.log(other["close"])
        returns = pd.DataFrame({"time": other["time"]})
        for n in RETURN_BARS:
            returns[f"{name}_ret_{n}"] = log_close - log_close.shift(n)

        aligned = align_to_gold(gold["time"], returns)
        for column in aligned.columns:
            if column != "time":
                out[column] = aligned[column].to_numpy()

        # Gold/silver ratio: silver's close is aligned to the gold candles first,
        # then the change is measured over 4 and 24 GOLD candles.
        if symbol.upper().startswith("XAGUSD"):
            silver = align_to_gold(gold["time"], other[["time", "close"]])
            log_ratio = np.log(gold["close"].to_numpy() / silver["close"].to_numpy())
            log_ratio = pd.Series(log_ratio)
            out["gold_silver_ratio_chg_4"] = (log_ratio - log_ratio.shift(4)).to_numpy()
            out["gold_silver_ratio_chg_24"] = (log_ratio - log_ratio.shift(24)).to_numpy()

    return out


def main():
    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    symbols = list(info["found_symbols"].values())
    print("Server:", info["server"])
    print("Other markets used:", ", ".join(symbols))

    gold = pd.read_csv(CLEAN_FILE, parse_dates=["time"])
    cross = build_cross_features(gold, symbols)
    new_names = [c for c in cross.columns if c != "time"]

    # Keep exactly the rows of dataset.csv, so folds and targets are identical.
    dataset = pd.read_csv(DATASET_FILE, parse_dates=["time"])
    old_names = [c for c in dataset.columns if c not in ("time", "future_ret", "y")]
    dataset_x = dataset.merge(cross, on="time", how="left")
    assert len(dataset_x) == len(dataset), "row count changed"

    # Put the columns in a tidy order: time, old features, new features, target.
    dataset_x = dataset_x[["time"] + old_names + new_names + ["future_ret", "y"]]
    dataset_x.to_csv(DATASET_X_FILE, index=False)

    total = len(old_names) + len(new_names)
    print(f"\nOld features: {len(old_names)}")
    print(f"New features: {len(new_names)}")
    print(f"Total features: {total}")
    print("New feature names:", ", ".join(new_names))
    print(f"\nRows: {len(dataset_x)} (same as dataset.csv)")
    print("\nShare of missing values per new feature:")
    print(dataset_x[new_names].isna().mean().round(4).to_string())
    print("\nSaved:", DATASET_X_FILE)


if __name__ == "__main__":
    main()

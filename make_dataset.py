"""STEP B - build the dataset: features + target.

Target: is the close 4 candles ahead higher than the current close?
    future_ret = log(close[t+4] / close[t])
    y = 1 if future_ret > 0 else 0
"""
from pathlib import Path

import numpy as np
import pandas as pd

from features import build_features, feature_names

DATA_DIR = Path(__file__).resolve().parent / "data"
CLEAN_FILE = DATA_DIR / "xauusd_h1_clean.csv"
DATASET_FILE = DATA_DIR / "dataset.csv"

HORIZON = 4          # candles ahead
MAX_HOURS = 6        # drop the row if 4 candles ahead is more than 6 hours away


def main():
    candles = pd.read_csv(CLEAN_FILE, parse_dates=["time"])
    data = build_features(candles)
    names = feature_names(data)
    print("Feature count:", len(names))
    print("Candles read:", len(data))

    # shift(-4) brings the value from 4 candles LATER onto the current row.
    # This is the only place where the future is used, and only for the target.
    close = candles["close"]
    data["future_ret"] = np.log(close.shift(-HORIZON) / close)
    hours_ahead = (candles["time"].shift(-HORIZON) - candles["time"]).dt.total_seconds() / 3600

    # 1. Rows without 4 future candles (the last 4 rows).
    no_future = data["future_ret"].isna()
    # 2. Rows where the 4-candle horizon crosses a weekend, holiday or long gap.
    crosses_gap = hours_ahead > MAX_HOURS
    # 3. Warm-up rows where some feature is still NaN.
    warm_up = data[names].isna().any(axis=1)

    print("\nRows dropped:")
    print("  no 4 future candles:        ", int(no_future.sum()))
    print("  horizon longer than 6 hours:", int(crosses_gap.sum()))
    print("  warm-up (NaN features):     ", int(warm_up.sum()))

    keep = ~no_future & ~crosses_gap & ~warm_up
    data = data[keep].copy()
    data["y"] = (data["future_ret"] > 0).astype(int)

    data.to_csv(DATASET_FILE, index=False)

    print("\nSaved:", DATASET_FILE)
    print("Rows:", len(data))
    print("Date range:", data["time"].iloc[0], "to", data["time"].iloc[-1])
    print(f"Share of y == 1 overall: {data['y'].mean():.4f}")
    print("\nShare of y == 1 per year:")
    per_year = data.groupby(data["time"].dt.year)["y"].agg(rows="size", share_up="mean")
    per_year.index.name = "year"
    print(per_year.round(4).to_string())


if __name__ == "__main__":
    main()

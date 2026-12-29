"""STEP A - build the features.

Rule: a feature at row t may only use candles up to and including t,
because the decision is made at the close of candle t.
Every calculation below looks backwards only (shift with a positive number,
rolling windows, and exponential averages that run from the past forward).

The spread column is NOT used: it is unreliable on this demo feed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

CLEAN_FILE = Path(__file__).resolve().parent / "data" / "xauusd_h1_clean.csv"


def build_features(df):
    """Return a DataFrame with one row per candle: time + all features."""
    df = df.reset_index(drop=True)
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    f = pd.DataFrame({"time": df["time"]})

    # --- Log returns over 1, 2, 4, 8, 24, 72 bars ---------------------------
    # shift(n) gives the value n candles EARLIER, so this looks into the past.
    log_close = np.log(close)
    for n in [1, 2, 4, 8, 24, 72]:
        f[f"ret_{n}"] = log_close - log_close.shift(n)

    # --- Close relative to simple moving averages ---------------------------
    for n in [20, 50, 200]:
        sma = close.rolling(n).mean()
        f[f"close_vs_sma_{n}"] = close / sma - 1

    # Slope of SMA 20 over the last 5 bars, as a percent of close.
    sma_20 = close.rolling(20).mean()
    f["sma_20_slope"] = (sma_20 - sma_20.shift(5)) / close * 100

    # --- RSI 14 (Wilder's smoothing) ----------------------------------------
    change = close.diff()
    gain = change.clip(lower=0)       # positive moves, else 0
    loss = -change.clip(upper=0)      # negative moves as positive numbers, else 0
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss
    f["rsi_14"] = 100 - 100 / (1 + rs)

    # --- MACD histogram (12, 26, 9) divided by close ------------------------
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    signal = macd.ewm(span=9, adjust=False).mean()
    f["macd_hist"] = (macd - signal) / close

    # --- ATR 14 (average true range) ----------------------------------------
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr_14 = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    f["atr_14"] = atr_14 / close

    # --- Volatility: std of 1-bar log returns over 24 and 72 bars -----------
    f["vol_24"] = f["ret_1"].rolling(24).std()
    f["vol_72"] = f["ret_1"].rolling(72).std()

    # --- Candle shape -------------------------------------------------------
    candle_range = high - low
    f["range"] = candle_range / close

    # A candle with zero range (high == low) would divide by zero.
    # For those candles body and wicks are set to 0.
    safe_range = candle_range.replace(0, np.nan)
    body_top = np.maximum(open_, close)
    body_bottom = np.minimum(open_, close)
    f["body"] = ((close - open_) / safe_range).fillna(0)
    f["upper_wick"] = ((high - body_top) / safe_range).fillna(0)
    f["lower_wick"] = ((body_bottom - low) / safe_range).fillna(0)

    # --- Distance from the PREVIOUS server-day high and low, in ATRs --------
    # "Previous day" = the last earlier calendar day that has candles,
    # so Monday uses Friday. Today's own high/low is never used.
    day = df["time"].dt.normalize()
    daily = pd.DataFrame({"high": high, "low": low}).groupby(day).agg(
        {"high": "max", "low": "min"}
    )
    prev_day = daily.shift(1)  # move each day's values to the following day
    f["dist_prev_day_high"] = (close - day.map(prev_day["high"])) / atr_14
    f["dist_prev_day_low"] = (close - day.map(prev_day["low"])) / atr_14

    # --- Distance from the rolling 120-bar high and low, in ATRs ------------
    f["dist_high_120"] = (close - high.rolling(120).max()) / atr_14
    f["dist_low_120"] = (close - low.rolling(120).min()) / atr_14

    # --- Volume relative to its 24-bar mean ---------------------------------
    f["volume_ratio"] = df["tick_volume"] / df["tick_volume"].rolling(24).mean()

    # --- Time features (server time) and the gap flag -----------------------
    f["hour"] = df["time"].dt.hour
    f["day_of_week"] = df["time"].dt.day_of_week  # Monday = 0
    f["after_gap"] = df["after_gap"].astype(int)

    return f


def feature_names(features):
    """All columns except time."""
    return [c for c in features.columns if c != "time"]


if __name__ == "__main__":
    candles = pd.read_csv(CLEAN_FILE, parse_dates=["time"])
    features = build_features(candles)
    names = feature_names(features)
    print("Rows:", len(features))
    print("Feature count:", len(names))
    print("Features:", ", ".join(names))
    print("\nNaN per feature (warm-up rows at the start of the data):")
    print(features[names].isna().sum().to_string())

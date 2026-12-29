"""Experiment: Fair Value Gap (FVG) entries on XAUUSD - the publicly known "smart money" idea
that signal apps such as SignalPro mention in their material.

THIS IS NOT THE LOGIC OF ANY APP. No app publishes its rules and none was taken apart. It is
the textbook FVG rule, written down before the first run and not tuned afterwards.

OFFLINE ONLY: reads a candle file, writes data/fvg_results*.json. Uses the simulator, the
costs and the pass rule of experiment_patterns.py unchanged (see that file).

Definitions (fixed in advance)
- Bullish FVG at candle t: low[t] > high[t-2] (the three candles leave a gap), and the middle
  candle is a displacement: its body is larger than 1 x ATR(14). The gap is the zone from
  high[t-2] (bottom) to low[t] (top). Bearish FVG: the mirror image.
- fvg_retest_with_trend: the newest gap in the direction of the trend (close above the
  50-candle average for a bullish gap) is remembered for 24 candles. The FIRST later candle
  whose low enters the gap and whose close stays above the gap's bottom is the signal: buy.
  Stop loss 0.25 x ATR below the gap's bottom, target 2 x the stop distance, time limit 24.
- fvg_retest_any_trend: the same without the trend condition.
- fvg_momentum: enter at once when a gap forms, in its direction; stop 1.5 x ATR, target 3 x ATR.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_patterns import (PATTERN_STOP_ATR, PATTERN_TARGET_ATR, PATTERN_TIME_LIMIT, RANDOM_SEEDS, empty, indicators,
                                 simulate, summary)

HERE = Path(__file__).resolve().parent
GAP_LIFE = 24
STOP_BUFFER_ATR = 0.25
REWARD_TO_RISK = 2.0
DISPLACEMENT_ATR = 1.0


def gaps(c):
    """+1 / -1 where a bullish / bearish FVG is completed by candle t, and the gap's two edges."""
    high, low, body, atr = (c[k].to_numpy() for k in ("high", "low", "body", "atr"))
    n = len(c)
    kind, bottom, top = np.zeros(n, dtype=int), np.full(n, np.nan), np.full(n, np.nan)
    for t in range(2, n):
        if not np.isfinite(atr[t - 1]):
            continue
        if low[t] > high[t - 2] and body[t - 1] > DISPLACEMENT_ATR * atr[t - 1]:
            kind[t], bottom[t], top[t] = 1, high[t - 2], low[t]
        elif high[t] < low[t - 2] and -body[t - 1] > DISPLACEMENT_ATR * atr[t - 1]:
            kind[t], bottom[t], top[t] = -1, high[t], low[t - 2]
    return kind, bottom, top


def retest(c, with_trend):
    n = len(c)
    side, stop, target = empty(n)
    kind, bottom, top = gaps(c)
    high, low, close, atr, sma50 = (c[k].to_numpy() for k in ("high", "low", "close", "atr", "sma50"))
    active = None                                           # (kind, bottom, top, born)
    for t in range(n):
        if active is not None and t > active[3]:
            k, b, tp, born = active
            if t - born > GAP_LIFE:
                active = None
            elif k == 1 and low[t] <= tp:                   # price came back into the bullish gap
                if close[t] > b and np.isfinite(atr[t]):
                    distance = close[t] - (b - STOP_BUFFER_ATR * atr[t])
                    side[t], stop[t], target[t] = 1, distance, REWARD_TO_RISK * distance
                active = None                               # first retest only (a close below the gap ends it too)
            elif k == -1 and high[t] >= b:
                if close[t] < tp and np.isfinite(atr[t]):
                    distance = (tp + STOP_BUFFER_ATR * atr[t]) - close[t]
                    side[t], stop[t], target[t] = -1, distance, REWARD_TO_RISK * distance
                active = None
        if kind[t] != 0:
            trend_ok = (not with_trend) or (np.isfinite(sma50[t]) and (close[t] > sma50[t]) == (kind[t] == 1))
            if trend_ok:
                active = (kind[t], bottom[t], top[t], t)    # the newest gap replaces an older one
    return side, stop, target, PATTERN_TIME_LIMIT


def momentum(c):
    kind, _, _ = gaps(c)
    atr = c["atr"].to_numpy()
    return kind, PATTERN_STOP_ATR * atr, PATTERN_TARGET_ATR * atr, PATTERN_TIME_LIMIT


STRATEGIES = {
    "fvg_retest_with_trend": lambda c: retest(c, True),
    "fvg_retest_any_trend": lambda c: retest(c, False),
    "fvg_momentum": momentum,
}


def main():
    source = HERE / (sys.argv[1] if len(sys.argv) > 1 else "data/xauusd_h1.csv")
    tag = f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""
    candles = indicators(pd.read_csv(source, parse_dates=["time"]))
    years = candles["time"].dt.year.nunique()
    need = int(np.ceil(years * 2 / 3))
    print(f"Candles: {len(candles)}, {candles['time'].iloc[0]} to {candles['time'].iloc[-1]} ({source.name})")
    print(f"Pass rule: net > 0, profit in at least {need} of {years} calendar years (two thirds), t above 3, above the coin-flip p95.\n")
    results = {}
    for name, make in STRATEGIES.items():
        side, stop, target, limit = make(candles)
        result = summary(simulate(candles, side, stop, target, limit))
        nets = [simulate(candles, side, stop, target, limit,
                         flip=np.random.default_rng(seed).choice([-1, 1], size=len(candles)))["net_usd"].sum() for seed in range(RANDOM_SEEDS)]
        result["random_side_median_usd"], result["random_side_p95_usd"] = float(np.median(nets)), float(np.percentile(nets, 95))
        result["passes"] = bool(result.get("net_usd", 0) > 0 and result.get("years_positive", 0) >= need
                                and result.get("t_stat", 0) > 3 and result.get("net_usd", -1e18) > result["random_side_p95_usd"])
        results[name] = result
        print(f"{name:24s} trades {result['trades']:5d}  win {result.get('win_rate', 0):6.1%}  net {result.get('net_usd', 0):9.2f} USD  "
              f"per trade {result.get('net_per_trade', 0):7.3f}  t {result.get('t_stat', 0):6.2f}  years + {result.get('years_positive', 0)}/{result.get('years', 0)}  "
              f"coin-flip median {result['random_side_median_usd']:9.2f} p95 {result['random_side_p95_usd']:9.2f}  "
              f"max drawdown {result.get('max_drawdown_usd', 0):8.2f}  {'PASS' if result['passes'] else 'no edge shown'}")
        print("    by year: " + "  ".join(f"{y}: {v:+.0f}" for y, v in result.get("by_year", {}).items()))
    (HERE / "data" / f"fvg_results{tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved: data/fvg_results{tag}.json")


if __name__ == "__main__":
    main()

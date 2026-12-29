"""Experiment: the trade a person sees - a rejection at a known level, in the direction of the trend.

OFFLINE ONLY. Reads data/xauusd_h1.csv, writes data/levels_results.json. Sends nothing.

WHY
On 2026-12-29 gold rose to 3,619.42, just under the H1 resistance the dashboard showed at 3,621.82,
while H1, H4 and D1 pointed down. It then fell about 29 USD. A person calls that a sell. The bot's
rule (SMA 20/50 cross) had no signal there. This script tests whether that kind of trade, written
down as a fixed rule, made money in the past.

THE RULE (fixed before the first run)
- Levels: a swing high is a candle whose high is the highest of the 5 candles before and the 5
  after it; it is known 5 candles later, and only then used. A swing low is the mirror image.
  A level lives for 240 candles, or until a candle closes more than 0.25 x ATR beyond it.
- SELL signal on a closed candle: its high came within 0.25 x ATR of a living swing high (or above
  it), it closed below that level, and it closed below its open. BUY is the mirror image at a swing low.
- Trend filter (two versions): none; or sell only when the close is under the 200-candle average and
  the 50-candle average is under the 200-candle average (buy only in the opposite case).
- Entry at the next open. Stop 0.5 x ATR beyond the level or the candle's extreme, whichever is
  further. Target 1.5 or 2 times the stop distance. Time limit 24 candles. Costs as everywhere.
- So 4 formulas: 2 filters x 2 targets. All 4 are shown for both periods.
- PASS RULE, as in experiment_improve.py, on the hold-out 2023-2026: net result above zero, AND
  t-statistic above 2.5, AND profit in at least 3 of the 4 years, AND net result above the 95th
  percentile of the same entries with a coin-flip side. Development 2018-2022 is shown beside it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_improve import SPLIT
from experiment_patterns import indicators, simulate, summary

HERE = Path(__file__).resolve().parent
WIDTH, LIFE, NEAR, BROKEN, PAD, LIMIT, SEEDS = 5, 240, 0.25, 0.25, 0.5, 24, 200
TARGETS = (1.5, 2.0)


def level_signals(c):
    """(side, stop distance) per candle. Only what was known at the close of that candle is used."""
    open_, high, low, close, atr = (c[k].to_numpy() for k in ("open", "high", "low", "close", "atr"))
    n = len(c)
    side, stop = np.zeros(n, dtype=int), np.zeros(n)
    tops, bottoms = [], []                                   # living levels: (price, candle it was made on)
    for t in range(n):
        pivot = t - WIDTH                                    # the candle whose swing is known now
        if pivot >= WIDTH:
            window_high, window_low = high[pivot - WIDTH:t + 1], low[pivot - WIDTH:t + 1]
            if high[pivot] >= window_high.max():
                tops.append((high[pivot], pivot))
            if low[pivot] <= window_low.min():
                bottoms.append((low[pivot], pivot))
        a = atr[t]
        if not a > 0:
            continue
        tops = [(p, i) for p, i in tops if t - i <= LIFE and close[t] <= p + BROKEN * a]
        bottoms = [(p, i) for p, i in bottoms if t - i <= LIFE and close[t] >= p - BROKEN * a]
        # A level made on this very candle's window cannot be "touched" by the candles that made it.
        touched_top = [p for p, i in tops if i < t - WIDTH and high[t] >= p - NEAR * a and close[t] < p]
        touched_bottom = [p for p, i in bottoms if i < t - WIDTH and low[t] <= p + NEAR * a and close[t] > p]
        sell = bool(touched_top) and close[t] < open_[t]
        buy = bool(touched_bottom) and close[t] > open_[t]
        if sell and not buy:
            side[t], stop[t] = -1, max(max(touched_top), high[t]) + PAD * a - close[t]
        elif buy and not sell:
            side[t], stop[t] = 1, close[t] - (min(min(touched_bottom), low[t]) - PAD * a)
    return side, stop


def main():
    candles = indicators(pd.read_csv(HERE / "data" / "xauusd_h1.csv", parse_dates=["time"]))
    side, stop = level_signals(candles)
    down = ((candles["close"] < candles["sma200"]) & (candles["sma50"] < candles["sma200"])).to_numpy()
    up = ((candles["close"] > candles["sma200"]) & (candles["sma50"] > candles["sma200"])).to_numpy()
    filters = {"no filter": side, "with the trend": np.where(((side == -1) & down) | ((side == 1) & up), side, 0)}
    dev = (candles["time"] < SPLIT).to_numpy()
    print(f"Signals in the whole history: {int((side == -1).sum())} sell, {int((side == 1).sum())} buy; "
          f"with the trend: {int((filters['with the trend'] != 0).sum())}.\n")
    out = {}
    for name, chosen in filters.items():
        for target in TARGETS:
            key = f"{name}, target {target:g} x stop"
            out[key] = {}
            for period, mask in (("development 2018-2022", dev), ("hold-out 2023-2026", ~dev)):
                part = candles[mask].reset_index(drop=True)
                s, d = chosen[mask], stop[mask]
                r = summary(simulate(part, s, d, target * d, LIMIT))
                nets = [simulate(part, s, d, target * d, LIMIT, flip=np.random.default_rng(seed).choice([-1, 1], size=len(part)))["net_usd"].sum()
                        for seed in range(SEEDS)]
                p95 = float(np.percentile(nets, 95))
                passes = bool(r.get("net_usd", 0) > 0 and r.get("t_stat", 0) > 2.5
                              and r.get("years_positive", 0) >= max(3, r.get("years", 0) - 1) and r.get("net_usd", -1e18) > p95)
                out[key][period] = {**r, "coin_flip_p95": p95, "passes": passes}
                print(f"{key:38s} {period:22s} trades {r['trades']:5d}  win {r.get('win_rate', 0):6.1%}  net {r.get('net_usd', 0):9.2f}  "
                      f"t {r.get('t_stat', 0):5.2f}  years + {r.get('years_positive', 0)}/{r.get('years', 0)}  "
                      f"coin-flip p95 {p95:8.2f}  {'PASS' if passes else 'did not pass'}")
            print("      hold-out by year: " + "  ".join(f"{y}: {v:+.0f}" for y, v in out[key]["hold-out 2023-2026"].get("by_year", {}).items()))
    passed = [key for key, periods in out.items() if periods["hold-out 2023-2026"]["passes"]]
    print("\nVERDICT (rule fixed in advance): " + (
        f"passed the hold-out: {', '.join(passed)}. ALARM: check for a bug before believing it; one pass is not proof."
        if passed else "none of the 4 passed the hold-out."))

    # The case of 2026-12-29 itself: what did this rule say on those candles?
    recent = candles[candles["time"] >= pd.Timestamp("2026-12-22")]
    hits = [(str(candles["time"].iloc[i]), "SELL" if side[i] == -1 else "BUY", round(float(candles["close"].iloc[i]), 2),
             round(float(stop[i]), 2), bool(filters["with the trend"][i] != 0)) for i in recent.index if side[i] != 0]
    print(f"\nSignals of this rule in the file since 2026-12-22 (the file ends {candles['time'].iloc[-1]}): {hits or 'none'}")
    (HERE / "data" / "levels_results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("Saved: data/levels_results.json")


if __name__ == "__main__":
    main()

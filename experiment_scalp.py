"""Experiment: short-term trades with a fixed 50-pip target on XAUUSD, from the 1-minute chart up.

"50 pips" is taken as 5.00 USD of price (1 pip of gold = 0.10 = 10 points; at 0.01 lot a
50-pip move is 5.00 USD). OFFLINE ONLY: reads data/xauusd_m1.csv, _m5.csv, _m15.csv, writes
data/scalp_results.json. Nothing is sent anywhere.

EVERYTHING BELOW WAS FIXED BEFORE THE FIRST RUN and is not changed after seeing the results.

What is tested (3 x 12 x 2 x 2 = 144 combinations)
- Time frames: M1, M5, M15.
- Entry signal: each of the 12 rules of patterns.py (Fibonacci, engulfing, pin bar, Donchian
  break-out, average cross, RSI reversal, trend pull-back, three Fair Value Gap rules), with
  the same parameters as on H1, counted in candles of the time frame.
- Target: 5.00 USD (50 pips). Stop loss: 5.00 USD (1 : 1) or 2.50 USD (2 : 1).
- Filter: none, or "with the H1 trend" (buy only if the last CLOSED H1 candle closed above its
  50-hour average, sell only if below).
- Time limit 240 minutes. Entry at the open of the next candle. One position at a time.
- Costs as in experiment_patterns.py: spread 15 points (x3 in hours 23, 0, 1), slippage 3
  points per side = 0.21 USD per trade, 4% of the target. If stop and target are inside one
  candle the STOP is assumed first.

PASS RULE (144 combinations are tried, so the bar is high)
  1. net result above zero, AND  2. at least 100 trades, AND
  3. profit in at least two thirds of the calendar months, AND
  4. t-statistic of the mean net result per trade above 3, AND
  5. net result above the 95th percentile of the same entries with a coin-flip side
     (computed only for combinations that already meet 1, 2 and 4 with t above 2).
ALARM: a combination that passes is checked for a bug first; it is not a reason to trade.

Known bias (kept, because the rule was fixed in advance): "stop first" makes M5 and M15
results too pessimistic when a 5-USD stop and target both lie inside one candle. The M1 run
has almost none of that and is the fairest of the three.

Limits: the M1 file covers about 3.5 months and the M5 file about 17 months only (that is
all the terminal gives), so M1 results say little about other market conditions.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import patterns
from experiment_patterns import indicators, simulate, summary

HERE = Path(__file__).resolve().parent
TARGET_USD = 5.0
STOPS_USD = (5.0, 2.5)
TIME_LIMIT_MINUTES = 240
FRAMES = {"M1": ("data/xauusd_m1.csv", 1), "M5": ("data/xauusd_m5.csv", 5), "M15": ("data/xauusd_m15.csv", 15)}
RANDOM_SEEDS = 100


def h1_trend(candles):
    """+1 / -1 / 0 per candle: the last CLOSED hour's close against its 50-hour average."""
    hourly = candles.set_index("time")["close"].resample("1h").last().dropna()
    state = np.sign(hourly - hourly.rolling(50).mean()).shift(1)          # hour h is known when hour h+1 starts
    return candles["time"].dt.floor("h").map(state).fillna(0).to_numpy().astype(int)


def key(frame, strategy, stop, filtered):
    return f"{frame}|{strategy}|sl{stop:g}|{'h1trend' if filtered else 'nofilter'}"


def main():
    results = {}
    for frame, (file, minutes) in FRAMES.items():
        candles = indicators(pd.read_csv(HERE / file, parse_dates=["time"]))
        trend = h1_trend(candles)
        limit = TIME_LIMIT_MINUTES // minutes
        n = len(candles)
        print(f"\n{frame}: {n} candles, {candles['time'].iloc[0]} to {candles['time'].iloc[-1]}", flush=True)
        for strategy in patterns.NAMES:
            raw = np.asarray(patterns.STRATEGIES[strategy](candles)[0], dtype=int)
            for filtered in (False, True):
                side = np.where(raw == trend, raw, 0) if filtered else raw
                for stop in STOPS_USD:
                    stops, targets = np.full(n, stop), np.full(n, TARGET_USD)
                    trades = simulate(candles, side, stops, targets, limit)
                    r = summary(trades)
                    if r["trades"]:
                        by_month = trades["net_usd"].groupby(pd.to_datetime(trades["entry_time"]).dt.to_period("M")).sum()
                        r["months"], r["months_positive"] = int(len(by_month)), int((by_month > 0).sum())
                    else:
                        r.update(months=0, months_positive=0, net_usd=0.0, t_stat=0.0, win_rate=None)
                    candidate = r["trades"] >= 100 and r["net_usd"] > 0 and (r.get("t_stat") or 0) > 2
                    if candidate:
                        nets = [simulate(candles, side, stops, targets, limit,
                                         flip=np.random.default_rng(seed).choice([-1, 1], size=n))["net_usd"].sum() for seed in range(RANDOM_SEEDS)]
                        r["random_side_p95_usd"] = float(np.percentile(nets, 95))
                    r["passes"] = bool(candidate and r["t_stat"] > 3 and r["months_positive"] >= np.ceil(r["months"] * 2 / 3)
                                       and r["net_usd"] > r["random_side_p95_usd"])
                    r.update(frame=frame, strategy=strategy, stop_usd=stop, target_usd=TARGET_USD, h1_trend_filter=filtered)
                    results[key(frame, strategy, stop, filtered)] = r
                    print(f"{key(frame, strategy, stop, filtered):52s} trades {r['trades']:5d}  win {(r.get('win_rate') or 0):6.1%}  "
                          f"net {r['net_usd']:9.2f}  t {(r.get('t_stat') or 0):6.2f}  months + {r['months_positive']}/{r['months']}  "
                          f"{'PASS' if r['passes'] else 'candidate, failed' if candidate else 'no edge shown'}", flush=True)
    passed = [k for k, r in results.items() if r["passes"]]
    positive = sum(1 for r in results.values() if r["net_usd"] > 0)
    print(f"\n{positive} of {len(results)} combinations have a net result above zero (by luck alone about half would before costs).")
    print("VERDICT (rule fixed in advance): " + (f"{len(passed)} passed: {passed}. ALARM: check for a bug before believing it."
                                                  if passed else "no combination passed. A 50-pip target has shown no edge after costs."))
    (HERE / "data" / "scalp_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("Saved: data/scalp_results.json")


if __name__ == "__main__":
    main()

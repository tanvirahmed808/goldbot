"""Experiment: a wider search for a better formula, done the honest way.

OFFLINE ONLY. Reads data/xauusd_h1.csv, writes data/improve_results.json.

THE METHOD (fixed before the first run)
1. DEVELOPMENT period: 2018-2022. 192 formulas are tried here and ranked. Searching is allowed
   here, and the best of 192 WILL look good by luck alone.
2. HOLD-OUT period: 2023-2026. Only the 3 formulas with the highest t-statistic in the
   development period (at least 200 trades) are run on it, ONCE. Nothing is changed afterwards.
3. PASS RULE on the hold-out: net result above zero, AND t-statistic above 2.5, AND profit in
   at least 3 of the 4 calendar years, AND net result above the 95th percentile of the same
   entries with a coin-flip side.
Caveat: 2023-2026 was already used by earlier experiments of this project (other formulas),
so it is not perfectly unseen. For THESE formulas it is.

THE 192 FORMULAS = 16 entry rules x 4 trend filters x 3 exit brackets
Entry rules: the 12 of patterns.py, plus
- asia_range_breakout: the first H1 close in server hours 9-12 above the high (buy) or below
  the low (sell) of server hours 1-8 of the same day (the London open breaking the Asian range);
- daily_momentum_9h: at server hour 9, in the direction of the last 20 days (480 candles);
- rsi2_pullback: RSI(2) drops below 10 while the price is above its 200-candle average (buy),
  rises above 90 below the average (sell);
- squeeze_breakout: Bollinger band width in the lowest fifth of the last 120 candles on the
  candle before, then a close outside the 2-deviation band.
Trend filters: none; with the 200-candle average; with the 5-day move; with the 20-day move.
Exit brackets (stop, target in ATR(14), time limit in candles): 1.5 / 3.0 / 24, 2.0 / 2.0 / 24,
1.0 / 3.0 / 48. The bracket replaces the rule's own stop and target.
Costs, entry at the next open, one position at a time: as in experiment_patterns.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import patterns
from experiment_patterns import indicators, simulate, summary

HERE = Path(__file__).resolve().parent
SPLIT = pd.Timestamp("2023-01-01")
BRACKETS = {"sl1.5_tp3_24": (1.5, 3.0, 24), "sl2_tp2_24": (2.0, 2.0, 24), "sl1_tp3_48": (1.0, 3.0, 48)}
TOP = 3
MIN_TRADES = 200
SEEDS = 200


def rsi(close, period):
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def asia_range_breakout(c):
    hour, day = c["time"].dt.hour, c["time"].dt.date
    asia = hour.between(1, 8)
    top = c["high"].where(asia).groupby(day).transform("max")
    bottom = c["low"].where(asia).groupby(day).transform("min")
    window = hour.between(9, 12)
    up, down = window & (c["close"] > top), window & (c["close"] < bottom)
    broke = up | down
    first = broke & (broke.groupby(day).cumsum() == 1)
    return np.where(first & up, 1, np.where(first & down, -1, 0))


def daily_momentum_9h(c):
    move = c["close"] - c["close"].shift(480)
    return np.where((c["time"].dt.hour == 9) & (move > 0), 1, np.where((c["time"].dt.hour == 9) & (move < 0), -1, 0))


def rsi2_pullback(c):
    fast = rsi(c["close"], 2)
    buy = (fast < 10) & (fast.shift(1) >= 10) & (c["close"] > c["sma200"])
    sell = (fast > 90) & (fast.shift(1) <= 90) & (c["close"] < c["sma200"])
    return np.where(buy, 1, np.where(sell, -1, 0))


def squeeze_breakout(c):
    deviation = c["close"].rolling(20).std()
    width = 4 * deviation / c["sma20"]
    tight = (width <= width.rolling(120).quantile(0.2)).shift(1, fill_value=False)
    return np.where(tight & (c["close"] > c["sma20"] + 2 * deviation), 1,
                    np.where(tight & (c["close"] < c["sma20"] - 2 * deviation), -1, 0))


NEW_RULES = {"asia_range_breakout": asia_range_breakout, "daily_momentum_9h": daily_momentum_9h,
             "rsi2_pullback": rsi2_pullback, "squeeze_breakout": squeeze_breakout}


def entries(c):
    out = {name: np.asarray(patterns.STRATEGIES[name](c)[0], dtype=int) for name in patterns.NAMES}
    out.update({name: np.asarray(rule(c), dtype=int) for name, rule in NEW_RULES.items()})
    return out


def filters(c):
    return {"nofilter": None,
            "with_sma200": np.sign((c["close"] - c["sma200"]).fillna(0)).to_numpy().astype(int),
            "with_5day_move": np.sign((c["close"] - c["close"].shift(120)).fillna(0)).to_numpy().astype(int),
            "with_20day_move": np.sign((c["close"] - c["close"].shift(480)).fillna(0)).to_numpy().astype(int)}


def run(c, side, bracket, flip=None):
    stop_atr, target_atr, limit = BRACKETS[bracket]
    atr = c["atr"].to_numpy()
    return simulate(c, side, stop_atr * atr, target_atr * atr, limit, flip=flip)


def main():
    candles = indicators(pd.read_csv(HERE / "data" / "xauusd_h1.csv", parse_dates=["time"]))
    rules, trends = entries(candles), filters(candles)
    dev_mask = (candles["time"] < SPLIT).to_numpy()
    parts = {"development": candles[dev_mask].reset_index(drop=True), "holdout": candles[~dev_mask].reset_index(drop=True)}
    print(f"Development: {parts['development']['time'].iloc[0]} to {parts['development']['time'].iloc[-1]} ({dev_mask.sum()} candles)")
    print(f"Hold-out:    {parts['holdout']['time'].iloc[0]} to {parts['holdout']['time'].iloc[-1]} ({(~dev_mask).sum()} candles)\n")

    def side_of(rule, trend, mask):
        raw = rules[rule]
        side = raw if trends[trend] is None else np.where(raw == trends[trend], raw, 0)
        return side[mask]

    development = []
    for rule in rules:
        for trend in trends:
            for bracket in BRACKETS:
                r = summary(run(parts["development"], side_of(rule, trend, dev_mask), bracket))
                development.append({"rule": rule, "filter": trend, "bracket": bracket, "trades": r["trades"],
                                    "win_rate": r.get("win_rate"), "net_usd": r.get("net_usd", 0.0), "t_stat": r.get("t_stat", 0.0),
                                    "years_positive": r.get("years_positive", 0), "years": r.get("years", 0)})
    ranked = sorted((d for d in development if d["trades"] >= MIN_TRADES and np.isfinite(d["t_stat"])), key=lambda d: -d["t_stat"])
    positive = sum(1 for d in development if d["net_usd"] > 0)
    print(f"DEVELOPMENT 2018-2022: {len(development)} formulas, {positive} with a net result above zero. The 10 best by t-statistic:")
    for d in ranked[:10]:
        print(f"  {d['rule']:24s} {d['filter']:16s} {d['bracket']:13s} trades {d['trades']:5d}  win {d['win_rate']:6.1%}  "
              f"net {d['net_usd']:9.2f}  t {d['t_stat']:5.2f}  years + {d['years_positive']}/{d['years']}")

    print(f"\nHOLD-OUT 2023-2026: the {TOP} best of the development period, run once.")
    holdout = []
    for d in ranked[:TOP]:
        side = side_of(d["rule"], d["filter"], ~dev_mask)
        r = summary(run(parts["holdout"], side, d["bracket"]))
        n = len(parts["holdout"])
        nets = [run(parts["holdout"], side, d["bracket"], flip=np.random.default_rng(seed).choice([-1, 1], size=n))["net_usd"].sum()
                for seed in range(SEEDS)]
        always_long = float(run(parts["holdout"], side, d["bracket"], flip=np.ones(n, dtype=int))["net_usd"].sum())
        p95 = float(np.percentile(nets, 95))
        passes = bool(r.get("net_usd", 0) > 0 and r.get("t_stat", 0) > 2.5 and r.get("years_positive", 0) >= 3 and r.get("net_usd", -1e18) > p95)
        holdout.append({**{k: d[k] for k in ("rule", "filter", "bracket")}, "development_t": d["t_stat"], "development_net": d["net_usd"],
                        "trades": r["trades"], "win_rate": r.get("win_rate"), "net_usd": r.get("net_usd", 0.0), "t_stat": r.get("t_stat", 0.0),
                        "years_positive": r.get("years_positive", 0), "years": r.get("years", 0), "by_year": r.get("by_year", {}),
                        "max_drawdown_usd": r.get("max_drawdown_usd"), "coin_flip_p95": p95, "same_entries_always_long": always_long,
                        "passes": passes})
        print(f"  {d['rule']:24s} {d['filter']:16s} {d['bracket']:13s} trades {r['trades']:5d}  win {r.get('win_rate', 0):6.1%}  "
              f"net {r.get('net_usd', 0):9.2f}  t {r.get('t_stat', 0):5.2f}  years + {r.get('years_positive', 0)}/{r.get('years', 0)}  "
              f"coin-flip p95 {p95:8.2f}  always-long {always_long:8.2f}  {'PASS' if passes else 'did not pass'}")
        print("      by year: " + "  ".join(f"{y}: {v:+.0f}" for y, v in r.get("by_year", {}).items()))
    passed = [h for h in holdout if h["passes"]]
    print("\nVERDICT (rule fixed in advance): " + (
        f"{len(passed)} formula(s) passed the hold-out. ALARM: check for a bug before believing it; one pass is not proof."
        if passed else "none of the 3 passed the hold-out. The good development results did not repeat."))
    (HERE / "data" / "improve_results.json").write_text(json.dumps({"development": development, "holdout": holdout}, indent=1), encoding="utf-8")
    print("Saved: data/improve_results.json")


if __name__ == "__main__":
    main()

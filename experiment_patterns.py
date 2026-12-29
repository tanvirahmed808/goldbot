"""Experiment: do classic chart patterns (Fibonacci retracement and others) make money on XAUUSD H1?

OFFLINE ONLY. Reads data/xauusd_h1.csv, writes data/patterns_results.json and
data/patterns_trades.csv. It does not import bot.py, does not touch MetaTrader 5 and changes
no existing file.

EVERYTHING BELOW WAS FIXED BEFORE THE FIRST RUN. The parameters are the usual textbook
values; none was tuned on the results, and none may be changed after seeing them.

Costs (the same assumptions as backtest.py): spread 15 points per round trip (x3 if the entry
or the exit is in server hours 23, 0, 1), slippage 3 points per side. 0.01 lot: a move of
1.00 in the price is 1.00 USD. Swap (overnight interest) is NOT charged here, so trades held
over a night look slightly better than they would be.

Rules of the simulation
- A signal is known at the CLOSE of candle t (only candles up to t are used). The entry is at
  the OPEN of candle t+1.
- Every trade has a stop loss and a target, given as distances from the signal candle's close,
  and a time limit. If stop and target are both inside one candle, the STOP is assumed first.
- One position at a time. No entry in server hours 23, 0, 1. No entry on Friday from hour 19.

PASS RULE (fixed in advance; ten strategies are tried, so the bar is high):
  1. net result above zero over the whole period, AND
  2. net result above zero in at least 6 of the 9 calendar years 2018-2026, AND
  3. t-statistic of the mean net result per trade above 3, AND
  4. net result above the 95th percentile of the same entries taken with a coin-flip side.
A strategy that fails any of the four has shown no edge.
ALARM: a strategy that passes is checked for a bug first; it is not a reason to trade.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
POINT = 0.01
SPREAD_POINTS = 15
SLIPPAGE_POINTS_PER_SIDE = 3
WIDE_SPREAD_HOURS = (23, 0, 1)
WIDE_SPREAD_MULTIPLIER = 3
RANDOM_SEEDS = 200

ATR_PERIOD = 14
FIB_WINDOW = 48           # candles in which the swing (leg) is looked for
FIB_MIN_LEG_ATR = 4.0     # the leg must be at least this many ATRs long
FIB_TIME_LIMIT = 48
PATTERN_STOP_ATR = 1.5
PATTERN_TARGET_ATR = 3.0  # reward : risk = 2 : 1
PATTERN_TIME_LIMIT = 24


def indicators(c):
    high, low, close, open_ = c["high"], c["low"], c["close"], c["open"]
    previous = close.shift(1)
    true_range = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)
    c["atr"] = true_range.rolling(ATR_PERIOD).mean()
    c["sma20"] = close.rolling(20).mean()
    c["sma50"] = close.rolling(50).mean()
    c["sma200"] = close.rolling(200).mean()
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    c["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    c["body"] = close - open_
    return c


def empty(n):
    return np.zeros(n, dtype=int), np.full(n, np.nan), np.full(n, np.nan)


def fibonacci(c, level):
    """Retracement entry. In the last FIB_WINDOW candles: the lowest low L and the highest high H.
    Up-leg (L came before H, leg >= FIB_MIN_LEG_ATR x ATR): when a candle's low reaches the
    `level` retracement (H - level x leg) and its close is still above the 78.6% retracement,
    buy. Stop at L (the 100% level), target at H (the 0% level). Mirror image for a down-leg."""
    n = len(c)
    side, stop, target = empty(n)
    high, low, close, atr = (c[k].to_numpy() for k in ("high", "low", "close", "atr"))
    for t in range(FIB_WINDOW + ATR_PERIOD, n):
        a = t - FIB_WINDOW
        window_high, window_low = high[a:t], low[a:t]            # candles before t: the leg is already known
        i_high, i_low = int(window_high.argmax()), int(window_low.argmin())
        top, bottom = window_high[i_high], window_low[i_low]
        leg = top - bottom
        if not np.isfinite(atr[t]) or leg < FIB_MIN_LEG_ATR * atr[t] or i_high == i_low:
            continue
        if i_low < i_high:                                       # up-leg: buy the pull-back
            entry_level, deep = top - level * leg, top - 0.786 * leg
            if low[t] <= entry_level and close[t] > deep and high[t] < top:
                side[t], stop[t], target[t] = 1, close[t] - bottom, top - close[t]
        else:                                                    # down-leg: sell the pull-back
            entry_level, deep = bottom + level * leg, bottom + 0.786 * leg
            if high[t] >= entry_level and close[t] < deep and low[t] > bottom:
                side[t], stop[t], target[t] = -1, top - close[t], close[t] - bottom
    return side, stop, target, FIB_TIME_LIMIT


def atr_bracket(c, direction):
    side = np.asarray(direction, dtype=int)
    atr = c["atr"].to_numpy()
    return side, PATTERN_STOP_ATR * atr, PATTERN_TARGET_ATR * atr, PATTERN_TIME_LIMIT


def engulfing(c):
    """Bullish engulfing above the 50-candle average (buy), bearish below it (sell)."""
    body, previous = c["body"], c["body"].shift(1)
    bull = (previous < 0) & (body > 0) & (c["close"] >= c["open"].shift(1)) & (c["open"] <= c["close"].shift(1))
    bear = (previous > 0) & (body < 0) & (c["close"] <= c["open"].shift(1)) & (c["open"] >= c["close"].shift(1))
    big = body.abs() > previous.abs()
    return atr_bracket(c, np.where(bull & big & (c["close"] > c["sma50"]), 1,
                                   np.where(bear & big & (c["close"] < c["sma50"]), -1, 0)))


def pin_bar(c):
    """Hammer in an up-trend (buy), shooting star in a down-trend (sell): the wick is at least
    twice the body and at least 60% of the candle's range."""
    span = (c["high"] - c["low"]).replace(0, np.nan)
    lower = c[["open", "close"]].min(axis=1) - c["low"]
    upper = c["high"] - c[["open", "close"]].max(axis=1)
    hammer = (lower >= 2 * c["body"].abs()) & (lower >= 0.6 * span) & (c["close"] > c["sma50"])
    star = (upper >= 2 * c["body"].abs()) & (upper >= 0.6 * span) & (c["close"] < c["sma50"])
    return atr_bracket(c, np.where(hammer, 1, np.where(star, -1, 0)))


def donchian_breakout(c):
    """Close above the highest high of the 20 candles before (buy), below the lowest low (sell)."""
    top, bottom = c["high"].shift(1).rolling(20).max(), c["low"].shift(1).rolling(20).min()
    return atr_bracket(c, np.where(c["close"] > top, 1, np.where(c["close"] < bottom, -1, 0)))


def sma_cross(c):
    """The 20-candle average crosses the 50-candle average."""
    above = c["sma20"] > c["sma50"]
    crossed = above != above.shift(1)
    valid = c["sma50"].notna() & c["sma50"].shift(1).notna()
    return atr_bracket(c, np.where(crossed & valid & above, 1, np.where(crossed & valid & ~above, -1, 0)))


def rsi_reversal(c):
    """RSI(14) comes back up through 30 (buy) or back down through 70 (sell)."""
    rsi, before = c["rsi"], c["rsi"].shift(1)
    return atr_bracket(c, np.where((before < 30) & (rsi >= 30), 1, np.where((before > 70) & (rsi <= 70), -1, 0)))


def trend_pullback(c):
    """Price above the 200-candle average, dips below the 20-candle average and closes back above it (buy); mirror (sell)."""
    close, before = c["close"], c["close"].shift(1)
    buy = (close > c["sma200"]) & (before < c["sma20"].shift(1)) & (close > c["sma20"])
    sell = (close < c["sma200"]) & (before > c["sma20"].shift(1)) & (close < c["sma20"])
    return atr_bracket(c, np.where(buy, 1, np.where(sell, -1, 0)))


STRATEGIES = {
    "fibonacci_38.2": lambda c: fibonacci(c, 0.382),
    "fibonacci_50.0": lambda c: fibonacci(c, 0.500),
    "fibonacci_61.8": lambda c: fibonacci(c, 0.618),
    "engulfing_with_trend": engulfing,
    "pin_bar_with_trend": pin_bar,
    "donchian_20_breakout": donchian_breakout,
    "sma_20_50_cross": sma_cross,
    "rsi_30_70_reversal": rsi_reversal,
    "trend_pullback_sma": trend_pullback,
}


def simulate(c, side, stop, target, time_limit, flip=None):
    """Returns one row per trade. `flip`: an array of +1/-1 that replaces the side (coin-flip benchmark)."""
    time = c["time"].to_numpy()
    hours, weekday = c["time"].dt.hour.to_numpy(), c["time"].dt.day_of_week.to_numpy()
    open_, high, low, close = (c[k].to_numpy() for k in ("open", "high", "low", "close"))
    n, trades, free_from = len(c), [], 0
    for t in np.flatnonzero(side != 0):
        entry_bar = t + 1
        if entry_bar < free_from or entry_bar >= n:
            continue
        if not (stop[t] > 0 and target[t] > 0):
            continue
        if hours[entry_bar] in WIDE_SPREAD_HOURS or (weekday[entry_bar] == 4 and hours[entry_bar] >= 19):
            continue
        s = int(side[t]) if flip is None else int(flip[t])
        entry = open_[entry_bar]
        stop_price, target_price = entry - s * stop[t], entry + s * target[t]
        last = min(entry_bar + time_limit - 1, n - 1)
        exit_bar, exit_price, how = last, close[last], "time"
        for b in range(entry_bar, last + 1):
            hit_stop = low[b] <= stop_price if s == 1 else high[b] >= stop_price
            hit_target = high[b] >= target_price if s == 1 else low[b] <= target_price
            if hit_stop:                                         # the stop is assumed first
                exit_bar, exit_price, how = b, stop_price, "stop"
                break
            if hit_target:
                exit_bar, exit_price, how = b, target_price, "target"
                break
        wide = hours[entry_bar] in WIDE_SPREAD_HOURS or hours[exit_bar] in WIDE_SPREAD_HOURS
        cost = (SPREAD_POINTS * (WIDE_SPREAD_MULTIPLIER if wide else 1) + 2 * SLIPPAGE_POINTS_PER_SIDE) * POINT
        gross = s * (exit_price - entry)
        trades.append((time[entry_bar], time[exit_bar], s, entry, exit_price, how, gross, gross - cost))
        free_from = exit_bar + 1
    return pd.DataFrame(trades, columns=["entry_time", "exit_time", "side", "entry", "exit", "how", "gross_usd", "net_usd"])


def summary(trades):
    if trades.empty:
        return {"trades": 0}
    net = trades["net_usd"]
    by_year = net.groupby(pd.to_datetime(trades["entry_time"]).dt.year).sum()
    deviation = net.std(ddof=1) if len(net) > 1 else float("nan")
    equity = net.cumsum()
    return {
        "trades": int(len(net)),
        "win_rate": float((net > 0).mean()),
        "gross_usd": float(trades["gross_usd"].sum()),
        "net_usd": float(net.sum()),
        "net_per_trade": float(net.mean()),
        "t_stat": float(net.mean() / (deviation / np.sqrt(len(net)))) if deviation and deviation > 0 else float("nan"),
        "max_drawdown_usd": float((equity.cummax() - equity).max()),
        "years_positive": int((by_year > 0).sum()),
        "years": int(len(by_year)),
        "by_year": {int(y): round(float(v), 2) for y, v in by_year.items()},
        "exits": trades["how"].value_counts().to_dict(),
    }


def main():
    # Optional: python experiment_patterns.py data/xauusd_m15.csv m15   (another time frame, same rules and
    # parameters, counted in candles of that time frame; results go to data/patterns_results_m15.json).
    import sys
    source = HERE / (sys.argv[1] if len(sys.argv) > 1 else "data/xauusd_h1.csv")
    tag = f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""
    candles = pd.read_csv(source, parse_dates=["time"])
    candles = indicators(candles)
    print(f"Candles: {len(candles)}, {candles['time'].iloc[0]} to {candles['time'].iloc[-1]}")
    print(f"Costs per round trip at 0.01 lot: spread {SPREAD_POINTS * POINT:.2f} USD (x{WIDE_SPREAD_MULTIPLIER} in hours "
          f"{WIDE_SPREAD_HOURS}), slippage {2 * SLIPPAGE_POINTS_PER_SIDE * POINT:.2f} USD. No swap.\n")
    results, all_trades = {}, []
    for name, make in STRATEGIES.items():
        side, stop, target, limit = make(candles)
        trades = simulate(candles, side, stop, target, limit)
        result = summary(trades)
        random_nets = []
        for seed in range(RANDOM_SEEDS):
            coin = np.random.default_rng(seed).choice([-1, 1], size=len(candles))
            random_nets.append(simulate(candles, side, stop, target, limit, flip=coin)["net_usd"].sum())
        result["random_side_median_usd"] = float(np.median(random_nets))
        result["random_side_p95_usd"] = float(np.percentile(random_nets, 95))
        checks = {
            "net_above_zero": result.get("net_usd", 0) > 0,
            "years_positive_at_least_6": result.get("years_positive", 0) >= 6,
            "t_stat_above_3": result.get("t_stat", 0) > 3,
            "above_random_side_p95": result.get("net_usd", -1e18) > result["random_side_p95_usd"],
        }
        result["checks"] = {k: bool(v) for k, v in checks.items()}
        result["passes"] = bool(all(checks.values()))
        results[name] = result
        trades.insert(0, "strategy", name)
        all_trades.append(trades)
        print(f"{name:24s} trades {result['trades']:5d}  win {result.get('win_rate', 0):6.1%}  gross {result.get('gross_usd', 0):9.2f}  "
              f"net {result.get('net_usd', 0):9.2f} USD  per trade {result.get('net_per_trade', 0):7.3f}  t {result.get('t_stat', 0):6.2f}  "
              f"years + {result.get('years_positive', 0)}/{result.get('years', 0)}  coin-flip median {result['random_side_median_usd']:9.2f} "
              f"p95 {result['random_side_p95_usd']:9.2f}  max drawdown {result.get('max_drawdown_usd', 0):8.2f}  "
              f"{'PASS' if result['passes'] else 'no edge shown'}")
    print("\nNet USD by calendar year (0.01 lot):")
    table = pd.DataFrame({name: r.get("by_year", {}) for name, r in results.items()}).T.fillna(0.0)
    print(table.to_string(float_format=lambda v: f"{v:8.1f}"))
    passed = [name for name, r in results.items() if r["passes"]]
    print("\nVERDICT (rule fixed in advance): " + (
        f"{len(passed)} strategy(ies) passed all four checks: {passed}. ALARM: check for a bug before believing it."
        if passed else "no strategy passed all four checks. None of these patterns has shown an edge after costs."))
    (HERE / "data" / f"patterns_results{tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.concat(all_trades).to_csv(HERE / "data" / f"patterns_trades{tag}.csv", index=False)
    print(f"Saved: data/patterns_results{tag}.json, data/patterns_trades{tag}.csv")


if __name__ == "__main__":
    main()

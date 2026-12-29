"""Experiment: does moving the stop (break-even, trailing) improve the results?

OFFLINE ONLY. Reads data/xauusd_h1.csv, writes data/manage_results.json. Sends nothing.

THE QUESTION
The bot can now move its stop loss to the entry price once a trade is ahead (--breakeven-r).
That was built without a back-test. This script tests it, and a trailing stop, on past data.

THE METHOD (fixed before the first run)
- Entries: the 16 entry rules of experiment_improve.py, each with the bracket of the running
  bot: stop 2 x ATR(14), target 2 x ATR, time limit 24 candles. Costs and entry as in
  experiment_patterns.py. The rule the bot runs (sma_20_50_cross) is also shown alone.
- Three targets: 2 x ATR (= 1 x the risk, what the bot runs), 3 x ATR (1.5 x the risk) and
  4 x ATR (2 x the risk). For each target, ways to manage the open trade:
    none      the stop stays where it is (the baseline OF THAT TARGET)
    be_0.5    stop to the entry price once the trade was ahead by 0.5 x its risk
    be_1.0    the same at 1.0 x the risk (only for the two wider targets: with a target at
              1 x the risk the target is reached first, so be_1.0 can never act there)
    lock_1.0  at 1.0 x the risk the stop goes to entry + 0.3 x the risk (wider targets only)
    trail_2   the stop follows 2 x ATR behind the best close so far (never moves back)
  A first version of this script compared everything with the 2 x ATR baseline and listed
  be_1.0 for the 2 x ATR target. That run showed be_1.0 equal to the baseline (for the reason
  above), so the list was changed to this one BEFORE any result was used. Said here so that
  the change is not hidden.
- Inside one candle the order of the prices is not known. Assumptions, all against the trade:
  the stop in force at the start of a candle is checked first, then the target; a stop moved
  during a candle counts in the same candle only if that candle closes on the wrong side of it
  (then the trade is taken out at the moved stop), otherwise from the next candle on.
- DEVELOPMENT 2018-2022, HOLD-OUT 2023-2026. A way of managing is called better than the
  baseline only if, in BOTH periods, the pooled result of the 16 rules is higher AND at least
  11 of the 16 rules are higher. Nothing is tuned after looking at the hold-out.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_improve import SPLIT, entries
from experiment_patterns import (POINT, SLIPPAGE_POINTS_PER_SIDE, SPREAD_POINTS, WIDE_SPREAD_HOURS,
                                 WIDE_SPREAD_MULTIPLIER, indicators, simulate, summary)

HERE = Path(__file__).resolve().parent
STOP_ATR, TARGET_ATR, LIMIT = 2.0, 2.0, 24
RUNNING_RULE = "sma_20_50_cross"
TARGETS = {"tp2": 2.0, "tp3": 3.0, "tp4": 4.0}
#        name:      (break-even trigger in R, stop goes to entry + this x R, trail in ATR)
WAYS = {"none":     (None, 0.0, None),
        "be_0.5":   (0.5, 0.0, None),
        "be_1.0":   (1.0, 0.0, None),
        "lock_1.0": (1.0, 0.3, None),
        "trail_2":  (None, 0.0, 2.0)}
MODES = {f"{target}_{way}": (*WAYS[way], TARGETS[target], f"{target}_none")
         for target in TARGETS for way in WAYS if not (target == "tp2" and way in ("be_1.0", "lock_1.0"))}
NEEDED_RULES = 11


def simulate_managed(c, side, mode):
    """One row per trade, like experiment_patterns.simulate, with a stop that can move."""
    trigger, lock, trail, target_atr, _ = MODES[mode]
    time = c["time"].to_numpy()
    hours, weekday = c["time"].dt.hour.to_numpy(), c["time"].dt.day_of_week.to_numpy()
    open_, high, low, close, atr = (c[k].to_numpy() for k in ("open", "high", "low", "close", "atr"))
    n, trades, free_from = len(c), [], 0
    for t in np.flatnonzero(side != 0):
        entry_bar = t + 1
        if entry_bar < free_from or entry_bar >= n:
            continue
        risk = STOP_ATR * atr[t]
        if not risk > 0:
            continue
        if hours[entry_bar] in WIDE_SPREAD_HOURS or (weekday[entry_bar] == 4 and hours[entry_bar] >= 19):
            continue
        s = int(side[t])
        entry = open_[entry_bar]
        stop_price, target_price = entry - s * risk, entry + s * target_atr * atr[t]
        last = min(entry_bar + LIMIT - 1, n - 1)
        exit_bar, exit_price, how = last, close[last], "time"
        moved, best = False, 0.0
        for b in range(entry_bar, last + 1):
            hit_stop = low[b] <= stop_price if s == 1 else high[b] >= stop_price
            hit_target = high[b] >= target_price if s == 1 else low[b] <= target_price
            if hit_stop:                                         # the stop in force is assumed first
                exit_bar, exit_price, how = b, stop_price, "moved stop" if moved else "stop"
                break
            if hit_target:
                exit_bar, exit_price, how = b, target_price, "target"
                break
            best = max(best, (high[b] - entry) * s if s == 1 else (entry - low[b]))
            new_stop = stop_price
            if trigger is not None and not moved and best >= trigger * risk:
                new_stop = entry + s * lock * risk
            if trail is not None:
                behind = close[b] - s * trail * atr[t]
                if (behind - new_stop) * s > 0:
                    new_stop = behind
            if (new_stop - stop_price) * s > 0:                  # a stop only ever moves in favour of the trade
                moved = True
                if (close[b] - new_stop) * s <= 0:               # this candle already came back through it
                    exit_bar, exit_price, how = b, new_stop, "moved stop"
                    break
                stop_price = new_stop
        wide = hours[entry_bar] in WIDE_SPREAD_HOURS or hours[exit_bar] in WIDE_SPREAD_HOURS
        cost = (SPREAD_POINTS * (WIDE_SPREAD_MULTIPLIER if wide else 1) + 2 * SLIPPAGE_POINTS_PER_SIDE) * POINT
        gross = s * (exit_price - entry)
        trades.append((time[entry_bar], time[exit_bar], s, entry, exit_price, how, gross, gross - cost))
        free_from = exit_bar + 1
    return pd.DataFrame(trades, columns=["entry_time", "exit_time", "side", "entry", "exit", "how", "gross_usd", "net_usd"])


def main():
    candles = indicators(pd.read_csv(HERE / "data" / "xauusd_h1.csv", parse_dates=["time"]))
    rules = entries(candles)
    dev_mask = (candles["time"] < SPLIT).to_numpy()
    parts = {"development": (candles[dev_mask].reset_index(drop=True), dev_mask),
             "holdout": (candles[~dev_mask].reset_index(drop=True), ~dev_mask)}

    # The simulator with a fixed stop must give exactly what the project's own simulator gives.
    part, mask = parts["development"]
    side = rules[RUNNING_RULE][mask]
    atr = part["atr"].to_numpy()
    mine, theirs = simulate_managed(part, side, "tp2_none"), simulate(part, side, STOP_ATR * atr, TARGET_ATR * atr, LIMIT)
    assert len(mine) == len(theirs) and np.allclose(mine["net_usd"], theirs["net_usd"]), "the two simulators disagree"
    print(f"Check: with a fixed stop this simulator equals experiment_patterns.simulate ({len(mine)} trades, same results).\n")

    results, pooled = {}, {}
    for period, (part, mask) in parts.items():
        table = {mode: {rule: summary(simulate_managed(part, rules[rule][mask], mode)) for rule in rules} for mode in MODES}
        results[period], pooled[period] = table, {}
        print(f"{period.upper()} ({part['time'].iloc[0].date()} to {part['time'].iloc[-1].date()}), 16 entry rules, stop 2 ATR, at most 24 candles")
        print(f"  {'target_managing':15s} {'pooled net':>11s} {'vs its none':>12s} {'rules better':>13s} {'trades':>7s} {'win':>6s}   "
              f"{RUNNING_RULE} alone: net / t / win / max drawdown")
        for mode in MODES:
            row, base = table[mode], table[MODES[mode][4]]
            net = sum(r.get("net_usd", 0.0) for r in row.values())
            net_base = sum(r.get("net_usd", 0.0) for r in base.values())
            better = sum(1 for rule in rules if row[rule].get("net_usd", 0.0) > base[rule].get("net_usd", 0.0))
            trades = sum(r["trades"] for r in row.values())
            wins = sum(r["trades"] * r.get("win_rate", 0.0) for r in row.values()) / max(trades, 1)
            own = row[RUNNING_RULE]
            pooled[period][mode] = {"net_usd": net, "vs_none": net - net_base, "rules_better": better, "trades": trades, "win_rate": wins}
            print(f"  {mode:15s} {net:11.2f} {net - net_base:+12.2f} {better:>10d}/16 {trades:7d} {wins:6.1%}   "
                  f"{own.get('net_usd', 0):9.2f} / {own.get('t_stat', 0):5.2f} / {own.get('win_rate', 0):5.1%} / {own.get('max_drawdown_usd', 0):7.2f}")
        print("  exits of the running rule: " + "; ".join(f"{mode}: {table[mode][RUNNING_RULE].get('exits', {})}"
                                                           for mode in ("tp2_none", "tp2_be_0.5", "tp2_trail_2")))
        print()

    verdict = {}
    for mode in MODES:
        if mode.endswith("_none"):
            continue
        verdict[mode] = bool(all(pooled[p][mode]["vs_none"] > 0 and pooled[p][mode]["rules_better"] >= NEEDED_RULES
                                 for p in ("development", "holdout")))
    better = [mode for mode, ok in verdict.items() if ok]
    print("VERDICT (rule fixed in advance: higher pooled result AND at least 11 of 16 rules higher, in BOTH periods,")
    print(f"each compared with the fixed stop of the same target): better in {len(better)} of {len(verdict)} cases"
          + (": " + ", ".join(better) if better else ""))
    (HERE / "data" / "manage_results.json").write_text(
        json.dumps({"results": results, "pooled": pooled, "verdict": verdict}, indent=1, default=str), encoding="utf-8")
    print("Saved: data/manage_results.json")


if __name__ == "__main__":
    main()

"""PART 9, STEP D (Phase 14) - review of the demo run.

RUN IT YOURSELF, BY HAND:      python review_demo.py

READ-ONLY. It reads data/bot.db (the bot's own record) and asks the terminal
for the deal history of the account and for candles. It sends no order and
changes nothing in the terminal. It writes one file: data/review_demo_trades.csv.

WHAT IT REPORTS
    1. Decisions: how often the bot traded, held, or skipped, per reason.
    2. Trades (from the ACCOUNT HISTORY, which is the truth): number, win rate, P&L.
    3. Costs actually paid (slippage, spread) next to what the backtests assumed.
    4. Trade by trade: what the backtest engine would have done on the same candle.

THE BACKTEST ENGINE (the same rules as simulate_risk.py, Part 7)
    Decide at the close of candle t, enter at the OPEN of candle t+1, stop at the
    bot's stop distance, walk candles t+1..t+4 with simulate_risk.find_exit, else
    exit at the close of candle t+4. Costs: spread 15 points (x3 if the entry or
    exit candle is in server hours 23, 0, 1), slippage 3 points per side, swap per night.

HOW MUCH THIS CAN TELL YOU
    The direction model has NO PROVEN EDGE. Under about 100 trades the win rate
    and the P&L say very little: they are mostly luck. The useful part of a short
    demo run is the comparison of COSTS and FILLS with the backtest assumptions.
"""
import json
import re
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import backtest
import bot as botmod
from simulate_risk import find_exit

PROJECT_DIR = Path(__file__).resolve().parent
DB_FILE = PROJECT_DIR / "data" / "bot.db"
INFO_FILE = PROJECT_DIR / "data" / "broker_info.json"
OUT_FILE = PROJECT_DIR / "data" / "review_demo_trades.csv"
HOLD = botmod.RISK.hold_candles
HOUR = pd.Timedelta(hours=1)
ENOUGH_TRADES = 100

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 500)


# ---------------------------------------------------------------------------
# The bot's own record
# ---------------------------------------------------------------------------
def read_db(db_file):
    """The three tables of data/bot.db as DataFrames. The file is opened read-only."""
    db_file = Path(db_file)
    if not db_file.exists():
        raise SystemExit(f"STOP: {db_file} does not exist. The bot has not run yet.")
    db = sqlite3.connect(f"file:{db_file.as_posix()}?mode=ro", uri=True)
    try:
        return {name: pd.read_sql_query(f"SELECT * FROM {name} ORDER BY id", db) for name in ["decisions", "orders", "fills"]}
    finally:
        db.close()


def short_reason(reason):
    """Group reasons that differ only in their numbers, dates and file paths."""
    text = str(reason or "(no reason stored)")
    text = re.sub(r"\([^)]*[\\/][^)]*\)", "(file)", text)         # a file path in brackets
    text = re.sub(r"\d[\d\-:., ]*", "# ", text)                    # numbers, dates, times
    return text.strip()[:95]


def decision_table(decisions):
    """Count the decisions per action and reason."""
    table = decisions.assign(reason=decisions["reason"].map(short_reason))
    table = table.groupby(["action", "reason"], dropna=False).size().reset_index(name="count")
    return table.sort_values(["action", "count"], ascending=[True, False]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# The account history (the truth about what was traded)
# ---------------------------------------------------------------------------
def account_trades(mt5, symbol, magic):
    """One row per position that was OPENED with our magic number, from the deal history."""
    deals = mt5.history_deals_get(datetime(2026, 1, 1), datetime.now() + timedelta(days=3))
    if deals is None:
        raise SystemExit(f"STOP: the deal history could not be read: {mt5.last_error()}")
    deals = [d for d in deals if d.symbol == symbol]
    reasons = {mt5.DEAL_REASON_SL: "stop loss", mt5.DEAL_REASON_EXPERT: "bot (time exit)",
               mt5.DEAL_REASON_CLIENT: "by hand", mt5.DEAL_REASON_SO: "stop out"}
    trades = []
    for entry in [d for d in deals if d.entry == mt5.DEAL_ENTRY_IN and d.magic == magic]:
        mine = [d for d in deals if d.position_id == entry.position_id]
        outs = [d for d in mine if d.entry == mt5.DEAL_ENTRY_OUT]
        out_volume = sum(float(d.volume) for d in outs)
        money = lambda name: sum(float(getattr(d, name, 0.0)) for d in mine)
        trades.append({
            "position": int(entry.position_id),
            "direction": 1 if entry.type == mt5.DEAL_TYPE_BUY else -1,
            "lots": float(entry.volume),
            "entry_time": pd.Timestamp(int(entry.time), unit="s"),          # server time
            "entry_price": float(entry.price),
            "closed": bool(outs) and out_volume >= float(entry.volume) - 1e-9,
            "exit_time": pd.Timestamp(int(outs[-1].time), unit="s") if outs else pd.NaT,
            "exit_price": sum(float(d.price) * float(d.volume) for d in outs) / out_volume if outs else np.nan,
            "exit_by": reasons.get(outs[-1].reason, f"reason code {outs[-1].reason}") if outs else "",
            "profit": money("profit"), "commission": money("commission"), "swap": money("swap"), "fee": money("fee"),
        })
    trades = pd.DataFrame(trades)
    if len(trades):
        trades["net"] = trades[["profit", "commission", "swap", "fee"]].sum(axis=1)
        trades = trades.sort_values("entry_time").reset_index(drop=True)
    return trades


# ---------------------------------------------------------------------------
# What the backtest engine would have done on the same candle
# ---------------------------------------------------------------------------
def backtest_trade(candles, market, candle_time, direction, stop_distance, lots, gold, spread_points):
    """The Part 7 simulation of ONE trade decided at the close of candle `candle_time`.

    Returns a dict, or None if the 4 candles after the decision are not all there yet.
    """
    index = candles.index[candles["time"] == pd.Timestamp(candle_time)]
    if len(index) == 0 or index[0] + HOLD >= len(candles):
        return None
    t = int(index[0])
    time = candles["time"]
    point, ounces = gold["point"], gold["trade_contract_size"] * lots
    entry_time, entry_price = time.iloc[t + 1], market["open"][t + 1]
    stop_price = entry_price - direction * stop_distance
    exit_index, exit_price, exit_type = find_exit(market, t, direction, stop_price)
    exit_time = time.iloc[exit_index] + HOUR if exit_type == "time" else time.iloc[exit_index]

    gross = direction * (exit_price - entry_price) * ounces
    wide = entry_time.hour in backtest.WIDE_SPREAD_HOURS or time.iloc[exit_index].hour in backtest.WIDE_SPREAD_HOURS
    spread_cost = spread_points * point * ounces * (backtest.WIDE_SPREAD_MULTIPLIER if wide else 1)
    slippage_cost = 2 * backtest.SLIPPAGE_POINTS_PER_SIDE * point * ounces
    nights = backtest.swap_nights(entry_time, exit_time, gold["swap_rollover3days"]) if exit_time.date() != entry_time.date() else 0
    swap_cost = -(gold["swap_long"] if direction == 1 else gold["swap_short"]) * point * ounces * nights
    # backtest.py skipped a trade if a gap of more than 6 hours lay inside candles t+2..t+4.
    long_gap = bool(candles["gap_hours"].iloc[t + 2 : t + HOLD + 1].max() > backtest.MAX_GAP_HOURS)
    return {"bt_entry_time": entry_time, "bt_entry_price": entry_price, "bt_exit": exit_type, "bt_exit_time": exit_time,
            "bt_exit_price": exit_price, "bt_gross": gross, "bt_costs": spread_cost + slippage_cost + swap_cost,
            "bt_net": gross - spread_cost - slippage_cost - swap_cost, "bt_would_skip_gap": long_gap}


def read_candles(mt5, symbol, since, clock=botmod.utc_now):
    """Closed H1 candles from the terminal, from `since` until now. Read-only."""
    utc = pd.Timestamp(clock())
    server_now = utc + pd.Timedelta(hours=botmod.server_utc_offset_hours(utc))
    count = int((server_now - pd.Timestamp(since)) / HOUR) + 200
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, count)
    if rates is None or len(rates) == 0:
        raise SystemExit(f"STOP: no candles from the terminal: {mt5.last_error()}")
    candles = botmod.clean_candles(rates)
    return candles[candles["time"] + HOUR <= server_now].reset_index(drop=True)


def describe(values, unit="points"):
    values = pd.Series(values, dtype=float).dropna()
    if len(values) == 0:
        return "no data"
    return (f"n {len(values)}, mean {values.mean():+.1f}, median {values.median():+.1f}, "
            f"lowest {values.min():+.1f}, highest {values.max():+.1f} {unit}")


# ---------------------------------------------------------------------------
def run(mt5, db_file=DB_FILE, out_file=OUT_FILE, say=print, clock=botmod.utc_now):
    """The whole review. `mt5` is the MetaTrader5 module, already initialised (or the fake of test_bot.py)."""
    models = json.loads((PROJECT_DIR / "models" / "models.json").read_text(encoding="utf-8"))
    gold = json.loads(INFO_FILE.read_text(encoding="utf-8"))["gold"]
    symbol, spread_assumed = models["symbol"], float(models["typical_spread_points"])
    slippage_assumed = backtest.SLIPPAGE_POINTS_PER_SIDE

    account = mt5.account_info()
    if account is None:
        raise SystemExit("STOP: not logged in to a trading account.")
    if account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        raise SystemExit("STOP: this is NOT a demo account. This review is for the demo run only.")

    tables = read_db(db_file)
    decisions, fills = tables["decisions"], tables["fills"]
    for column in botmod.NEW_COLUMNS["fills"]:          # a database that only ever saw Part 8 has no such columns
        if column not in fills.columns:
            fills[column] = np.nan

    def section(title):
        say(f"\n{'=' * 100}\n{title}\n{'=' * 100}")

    # ------------------------------------------------------------------ 1. decisions
    section("1. DECISIONS (from data/bot.db)")
    say(f"Server: {account.server}   Symbol: {symbol}   Magic number: {botmod.MAGIC}")
    if len(decisions) == 0:
        say("No decisions are recorded yet.")
    else:
        say(f"Rows: {len(decisions)}, from {decisions['created_utc'].iloc[0][:19]} to {decisions['created_utc'].iloc[-1][:19]} UTC")
        say(f"Candles decided (one decision per candle): {int(decisions['candle_time'].notna().sum())}")
        say("By mode: " + str(decisions["mode"].value_counts(dropna=False).to_dict()))
        say("\nPer action and reason (numbers and dates in the reasons are replaced by #):")
        say(decision_table(decisions).to_string(index=False))
        say("\nSKIP = the attempt used up no candle (it may be tried again in the same hour); "
            "NO_TRADE = a rule said no for that candle.")

    # ------------------------------------------------------------------ 2. trades
    trades = account_trades(mt5, symbol, botmod.MAGIC)
    closed = trades[trades["closed"]] if len(trades) else trades
    n = len(closed)
    section("2. TRADES (from the account history; positions opened with the bot's magic number)")
    say(f"Positions opened: {len(trades)}   closed: {n}   still open: {len(trades) - n}")
    if n:
        wins = int((closed["net"] > 0).sum())
        say(f"Winning trades: {wins} of {n} = {wins / n:.1%} win rate")
        say(f"P&L of the closed trades: {closed['net'].sum():+.2f} USD  "
            f"(profit {closed['profit'].sum():+.2f}, commission {closed['commission'].sum():+.2f}, "
            f"swap {closed['swap'].sum():+.2f}, fee {closed['fee'].sum():+.2f})")
        say(f"Average per trade: {closed['net'].mean():+.2f} USD; best {closed['net'].max():+.2f}; worst {closed['net'].min():+.2f}")
        say("Closed by: " + str(closed["exit_by"].value_counts().to_dict()))
        say("Long / short: " + str(closed["direction"].map({1: "long", -1: "short"}).value_counts().to_dict()))
    say("")
    say(f"NUMBER OF CLOSED TRADES: {n}.")
    if n < ENOUGH_TRADES:
        say(f"THIS IS UNDER ABOUT {ENOUGH_TRADES} TRADES: THE WIN RATE AND THE P&L ABOVE SAY VERY LITTLE.")
    else:
        say(f"This is above about {ENOUGH_TRADES} trades, which is still a small sample for a result near a coin flip.")
    if n:
        margin = 2 * np.sqrt(0.25 / n) * 100
        say(f"With {n} trades a pure coin flip lands anywhere between about {50 - margin:.0f}% and {50 + margin:.0f}% "
            f"win rate (2 standard errors), so a win rate inside that range is no evidence of anything.")
    say("The direction model has NO PROVEN EDGE (Parts 1 to 4). Nothing here is a promise of profit.")

    # ------------------------------------------------------------------ 3. costs
    section("3. COSTS ACTUALLY PAID versus the backtest assumptions")
    real = fills[fills["confirmed"] == 1]
    opens, closes = real[real["purpose"] == "OPEN"], real[real["purpose"] == "CLOSE"]
    say(f"Fills recorded by the bot: {len(opens)} entries, {len(closes)} time exits "
        "(a stop-loss exit happens on the server and has no fill row).")
    say(f"Slippage, positive = worse than intended. The backtests assumed {slippage_assumed} points per side.")
    say(f"  entries:     {describe(opens['slippage_points'])}")
    say(f"  time exits:  {describe(closes['slippage_points'])}")
    say(f"Spread at the moment of the send. The backtests assumed {spread_assumed:.0f} points "
        f"({backtest.WIDE_SPREAD_MULTIPLIER} x that in server hours {backtest.WIDE_SPREAD_HOURS}).")
    say(f"  entries:     {describe(opens['spread_points'])}")
    say(f"  time exits:  {describe(closes['spread_points'])}")
    partial = int(real["partial"].sum()) if len(real) else 0
    say(f"Partial fills: {partial}")

    # ------------------------------------------------------------------ 4. trade by trade
    section("4. TRADE BY TRADE: the real trade next to the backtest engine on the same candle")
    if len(trades) == 0 or len(opens) == 0:
        say("No trades yet, nothing to compare.")
        return {"trades": 0, "closed": 0}
    decided = decisions.set_index("id")
    candles = read_candles(mt5, symbol, trades["entry_time"].min() - pd.Timedelta(days=5), clock)
    market = {name: candles[name].tolist() for name in ["open", "high", "low", "close"]}
    rows = []
    for _, trade in trades.iterrows():
        fill = opens[opens["position_ticket"] == trade["position"]]
        row = {"position": trade["position"], "dir": "long" if trade["direction"] == 1 else "short", "lots": trade["lots"],
               "entry_time": trade["entry_time"], "entry_price": trade["entry_price"],
               "exit_by": trade["exit_by"] if trade["closed"] else "(still open)",
               "exit_time": trade["exit_time"], "exit_price": trade["exit_price"],
               "net": trade["net"] if trade["closed"] else np.nan}
        if len(fill) == 0 or fill["decision_id"].iloc[0] not in decided.index:
            row["note"] = "not found in data/bot.db"
            rows.append(row)
            continue
        fill = fill.iloc[0]
        decision = decided.loc[fill["decision_id"]]
        row.update(candle=decision["candle_time"], entry_slip=fill["slippage_points"], entry_spread=fill["spread_points"])
        exit_fill = closes[closes["position_ticket"] == trade["position"]]
        if len(exit_fill):
            row["exit_slip"] = exit_fill["slippage_points"].iloc[-1]
        elif trade["closed"] and trade["exit_by"] == "stop loss" and pd.notna(fill["position_sl"]):
            # A stop-loss exit: how far from the stop price was it filled? Positive = worse.
            row["exit_slip"] = (fill["position_sl"] - trade["exit_price"]) * trade["direction"] / gold["point"]
        simulated = backtest_trade(candles, market, decision["candle_time"], int(decision["direction"]),
                                   float(decision["stop_distance_usd"]), trade["lots"], gold, spread_assumed)
        if simulated is None:
            row["note"] = "the 4 candles after the decision are not all closed yet"
        else:
            row.update(simulated)
            if trade["closed"]:
                row["net_minus_bt"] = trade["net"] - simulated["bt_net"]
        rows.append(row)
    table = pd.DataFrame(rows)
    order = ["candle", "dir", "lots", "entry_time", "entry_price", "bt_entry_price", "entry_slip", "entry_spread",
             "exit_by", "bt_exit", "exit_time", "exit_price", "bt_exit_price", "exit_slip", "net", "bt_net",
             "net_minus_bt", "bt_would_skip_gap", "note", "position"]
    table = table[[c for c in order if c in table.columns]]
    say(table.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    say("\nbt_ = the backtest engine. entry_slip / exit_slip / entry_spread are in points. net and bt_net are in USD.")
    say("The real entry is a few seconds after the candle closed; the backtest enters at the open of the next candle.")
    if "net_minus_bt" in table.columns and table["net_minus_bt"].notna().any():
        both = table[table["net_minus_bt"].notna()]
        same_exit = (both["exit_by"].map({"stop loss": "stop", "bot (time exit)": "time"}) ==
                     both["bt_exit"].replace({"gap": "stop"})).sum()
        say(f"\nTrades with both results: {len(both)}. Real P&L {both['net'].sum():+.2f} USD, backtest engine "
            f"{both['bt_net'].sum():+.2f} USD, difference {both['net_minus_bt'].sum():+.2f} USD "
            f"({both['net_minus_bt'].mean():+.2f} per trade).")
        say(f"Same kind of exit (time / stop) in {int(same_exit)} of {len(both)} trades.")
    say(f"\nNUMBER OF CLOSED TRADES: {n}. " + ("Under about 100 trades this says very little."
                                               if n < ENOUGH_TRADES else "Still a small sample."))
    table.to_csv(out_file, index=False)
    say(f"Saved: {out_file}")
    return {"trades": len(trades), "closed": n, "table": table}


def main():
    sys.stdout.reconfigure(errors="replace")
    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise SystemExit(f"STOP: cannot reach the MT5 terminal (is it open and logged in?): {mt5.last_error()}")
    try:
        run(mt5)
    finally:
        mt5.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())

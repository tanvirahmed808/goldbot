"""PART 7, STEP C - simulate the risk rules on history (Phase 12).

No MT5 connection and no orders: this is a simulation on saved data.

FOUR CASES (starting equity 10,000 USD, out-of-sample period 2021 to 2026)
    1. logistic direction, fixed 0.01 lot, no stop        (the Part 2 setup)
    2. logistic direction with the risk rules of risk.py
    3. random direction (seed 42) with the risk rules
    4. 1,000 random-direction runs (seeds 0-999) with the risk rules

ENTRY (same as backtest.py)
    Decide at the close of candle t, enter at the OPEN of candle t+1.
    A trade is skipped if a gap of more than 6 hours lies inside candles t+2..t+4.

EXIT WITH THE RISK RULES
    Stop price = entry price -/+ stop distance. Candles t+1..t+4 are walked in order:
    - a later candle OPENS beyond the stop  -> exit at that open        ("gap")
    - the candle's low (long) or high (short) crosses the stop
                                             -> exit at the stop price  ("stop")
    - otherwise                              -> exit at the close of t+4 ("time")

COSTS (same assumptions as backtest.py, from data/broker_info.json, scaled by the lot size)
    spread once per trade (tripled if the entry or exit candle is in server
    hours 23, 0, 1), slippage 3 points per side on EVERY exit including stops,
    swap per night held, commission 0.

CHOICES THE BRIEF LEFT OPEN (all fixed before the first run)
    * Every candle with a prediction is a signal. While a trade is open the
      "max open trades" rule blocks the signal. After a stop-out the next
      signal may be taken at the close of the candle in which the stop was hit.
    * can_open_trade is asked with the ENTRY time (the open of candle t+1).
    * The lot size uses the equity and the close price at the decision.
    * The lot size does NOT include costs: risk = stop distance x lots x 100.
    * A trade's result is booked on the server day on which it closes.
    * Order of checks: risk rules, then the 6-hour gap rule, then the lot size.
    * Random direction: one coin per candle from numpy's default_rng(seed).
"""
import json
import time as clock
from collections import Counter
from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import backtest
import risk
from risk import RiskConfig, RiskState, SymbolInfo, can_open_trade, explain_position_size, stop_distance

DATA_DIR = Path(__file__).resolve().parent / "data"
STARTING_EQUITY = 10_000.0
N_RANDOM_RUNS = 1000
CFG = RiskConfig()
HOLD = CFG.hold_candles
GAP_RULE = "gap over 6 hours in holding period"     # backtest.py's rule, not a risk rule
ONE_HOUR = timedelta(hours=1)
BIG_LOSS_PCT = 0.55       # reporting only: single-trade losses above this are listed with their cause
EXTRA_RUNS = 200          # reporting only: random runs per start year in the extra check


def THREE_DECIMALS(value):
    return f"{value:.3f}"

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_market():
    """Candles + direction prediction + volatility prediction, as plain Python lists.

    Lists of Python numbers are much faster than pandas inside a loop.
    """
    candles = pd.read_csv(DATA_DIR / "xauusd_h1_clean.csv", parse_dates=["time"])
    direction = pd.read_csv(DATA_DIR / "oos_predictions.csv", parse_dates=["time"])[["time", "p_logistic"]]
    volatility = pd.read_csv(DATA_DIR / "oos_vol_predictions.csv", parse_dates=["time"])[["time", "gradient_boosting"]]
    volatility = volatility.rename(columns={"gradient_boosting": "predicted_log_range"})
    merged = candles.merge(direction, on="time", how="left").merge(volatility, on="time", how="left")
    assert len(merged) == len(candles)

    # Predicted range of the next 4 candles in USD = exp(prediction) x close[t].
    merged["predicted_range_usd"] = np.exp(merged["predicted_log_range"]) * merged["close"]

    gold = json.loads((DATA_DIR / "broker_info.json").read_text(encoding="utf-8"))["gold"]
    costs = backtest.load_costs(candles)            # the Part 2 cost assumptions
    point = gold["point"]
    contract = gold["trade_contract_size"]

    n = len(merged)
    gap_hours = merged["gap_hours"].to_numpy()
    # backtest.py's rule: no gap of more than 6 hours inside candles t+2..t+4.
    hold_has_long_gap = [
        bool(np.nanmax(gap_hours[t + 2 : t + HOLD + 1]) > backtest.MAX_GAP_HOURS) if t + HOLD < n else True
        for t in range(n)
    ]
    has_signal = (merged["p_logistic"].notna() & merged["predicted_range_usd"].notna()).to_numpy()

    market = {
        "frame": merged,
        "n": n,
        "time": [ts.to_pydatetime() for ts in merged["time"]],
        "open": merged["open"].tolist(),
        "high": merged["high"].tolist(),
        "low": merged["low"].tolist(),
        "close": merged["close"].tolist(),
        "predicted_range_usd": merged["predicted_range_usd"].tolist(),
        "has_signal": has_signal.tolist(),
        "hold_has_long_gap": hold_has_long_gap,
        "first": int(np.argmax(has_signal)),        # first candle with a prediction
        "last": n - HOLD,                           # as in backtest.py: t < n - HOLD
        # --- symbol facts and costs, in USD per ounce (price units) ---
        "contract": contract,
        "volume_min": gold["volume_min"],
        "volume_step": gold["volume_step"],
        "spread_price": costs["spread_points"] * point,                   # 15 points = 0.15 USD
        "slippage_price": 2 * backtest.SLIPPAGE_POINTS_PER_SIDE * point,  # entry + exit = 0.06 USD
        "swap_long_price": gold["swap_long"] * point,                     # per night, negative = we pay
        "swap_short_price": gold["swap_short"] * point,
        "triple_swap_day": gold["swap_rollover3days"],
        "costs_part2": costs,
    }
    return market


# ---------------------------------------------------------------------------
# One trade: where does it exit?
# ---------------------------------------------------------------------------
def find_exit(market, t, direction, stop_price):
    """Walk through candles t+1..t+4. Return (exit candle index, exit price, exit type)."""
    open_, high, low = market["open"], market["high"], market["low"]
    for k in range(t + 1, t + HOLD + 1):
        if direction == 1:        # long: the stop is BELOW the entry
            if k > t + 1 and open_[k] <= stop_price:
                return k, open_[k], "gap"          # opened beyond the stop: filled at the open
            if low[k] <= stop_price:
                return k, stop_price, "stop"
        else:                     # short: the stop is ABOVE the entry
            if k > t + 1 and open_[k] >= stop_price:
                return k, open_[k], "gap"
            if high[k] >= stop_price:
                return k, stop_price, "stop"
    return t + HOLD, market["close"][t + HOLD], "time"   # time exit at the close of candle t+4


# ---------------------------------------------------------------------------
# Simulation with the risk rules (cases 2, 3 and 4)
# ---------------------------------------------------------------------------
def simulate_with_rules(market, directions, cfg=CFG, start_index=None):
    """Run the risk rules over history. directions[t] is +1 or -1 for every candle.

    start_index: first candle to look at (default: the first candle with a prediction).
    Returns (trades DataFrame, Counter of skipped signals per rule, final RiskState, signals seen).
    """
    time, open_, close = market["time"], market["open"], market["close"]
    contract = market["contract"]
    state = RiskState.new(STARTING_EQUITY)
    skipped = Counter()
    trades = []
    open_trade = None       # the one trade that may be open
    signals = 0

    def book(trade):
        """The open trade has closed: update the state and store the trade."""
        equity_before = state.equity
        state.trade_closed(trade["net"], trade["exit_time"], cfg)
        trade["equity_before"] = equity_before
        trade["equity_after"] = state.equity
        trade["day_start_equity"] = state.day_start_equity
        trades.append(trade)

    first = market["first"] if start_index is None else start_index
    for t in range(first, market["last"]):
        # --- 1. Has the open trade closed by the close of candle t? ----------
        if open_trade is not None and open_trade["exit_index"] <= t:
            book(open_trade)
            open_trade = None

        if not market["has_signal"][t]:
            continue
        signals += 1

        # --- 2. The risk rules: may a trade be opened at the open of t+1? ----
        now = time[t + 1]
        state.start_day_if_new(now)
        allowed, reason = can_open_trade(state, now, cfg)
        if not allowed:
            skipped[reason] += 1
            continue

        # --- 3. backtest.py's rule: no long gap inside the holding period ----
        if market["hold_has_long_gap"][t]:
            skipped[GAP_RULE] += 1
            continue

        # --- 4. Stop distance and lot size ------------------------------------
        stop = stop_distance(market["predicted_range_usd"][t], market["spread_price"], cfg)
        symbol = SymbolInfo(contract, market["volume_min"], market["volume_step"], price=close[t])
        lots, sizing = explain_position_size(state.equity, stop, cfg, symbol)
        if lots == 0.0:
            skipped[sizing] += 1
            continue

        # --- 5. Open the trade and find its exit -------------------------------
        direction = directions[t]
        entry_price = open_[t + 1]
        stop_price = entry_price - direction * stop
        exit_index, exit_price, exit_type = find_exit(market, t, direction, stop_price)
        # Exit moment: the close of candle t+4 for a time exit; for a stop the exact
        # minute inside the candle is unknown, so the start of that candle is used.
        exit_time = time[exit_index] + ONE_HOUR if exit_type == "time" else time[exit_index]

        ounces = contract * lots
        gross = direction * (exit_price - entry_price) * ounces
        wide = (now.hour in backtest.WIDE_SPREAD_HOURS) or (time[exit_index].hour in backtest.WIDE_SPREAD_HOURS)
        spread_cost = market["spread_price"] * ounces * (backtest.WIDE_SPREAD_MULTIPLIER if wide else 1)
        slippage_cost = market["slippage_price"] * ounces          # also paid on stop exits
        # A swap is only charged if the trade is held through a server midnight.
        nights = 0
        if exit_time.date() != now.date():
            nights = backtest.swap_nights(pd.Timestamp(now), pd.Timestamp(exit_time), market["triple_swap_day"])
        swap_price = market["swap_long_price"] if direction == 1 else market["swap_short_price"]
        swap_cost = -swap_price * ounces * nights                  # positive number = cost

        state.trade_opened()
        open_trade = {
            "decision_time": time[t],
            "entry_time": now,
            "exit_time": exit_time,
            "exit_index": exit_index,
            "direction": direction,
            "lots": lots,
            "sizing": sizing,
            "entry_price": entry_price,
            "stop_distance": stop,
            "stop_price": stop_price,
            "exit_price": exit_price,
            "exit_type": exit_type,
            "planned_loss": stop * ounces,                         # loss if the stop fills exactly, before costs
            "gap_excess": abs(exit_price - stop_price) * ounces if exit_type == "gap" else 0.0,
            "gross": gross,
            "spread_cost": spread_cost,
            "slippage_cost": slippage_cost,
            "swap_cost": swap_cost,
            "net": gross - spread_cost - slippage_cost - swap_cost,
            "notional": close[t] * ounces,
            "equity_at_decision": state.equity,
            "day_start_equity_at_entry": state.day_start_equity,
        }

    if open_trade is not None:      # a trade still open at the end of the data
        book(open_trade)
    return pd.DataFrame(trades), skipped, state, signals


# ---------------------------------------------------------------------------
# Case 1: the Part 2 setup, straight from backtest.py
# ---------------------------------------------------------------------------
def simulate_part2(market):
    frame = market["frame"]
    trades = backtest.simulate(frame, frame["p_logistic"].to_numpy(), lambda p: 1 if p > 0.5 else -1, market["costs_part2"])
    trades["lots"] = backtest.LOTS
    trades["exit_type"] = "time"
    trades["equity_after"] = STARTING_EQUITY + trades["net"].cumsum()
    trades["equity_before"] = trades["equity_after"] - trades["net"]
    # Equity at the start of the server day on which each trade closed.
    exit_day = trades["exit_time"].dt.date
    trades["day_start_equity"] = trades.groupby(exit_day)["equity_before"].transform("first")
    return trades


# ---------------------------------------------------------------------------
# Report numbers for one run
# ---------------------------------------------------------------------------
def daily_table(trades):
    """One row per server day with at least one closed trade."""
    day = pd.to_datetime(trades["exit_time"]).dt.date
    daily = trades.groupby(day).agg(start_equity=("day_start_equity", "first"), net=("net", "sum"), trades=("net", "size"))
    daily["pct"] = daily["net"] / daily["start_equity"] * 100
    return daily


def metrics(trades):
    """All report numbers for one run, as a dictionary."""
    if len(trades) == 0:
        return {"trades": 0, "final_equity": STARTING_EQUITY}
    losers = trades[trades["net"] < 0]
    loss_pct = -losers["net"] / losers["equity_before"] * 100
    daily = daily_table(trades)
    equity = np.concatenate([[STARTING_EQUITY], trades["equity_after"].to_numpy()])
    drawdown = (1 - equity / np.maximum.accumulate(equity)) * 100
    return {
        "trades": len(trades),
        "stopped_share_pct": trades["exit_type"].isin(["stop", "gap"]).mean() * 100,
        "gap_exits": int((trades["exit_type"] == "gap").sum()),
        "lot_min": trades["lots"].min(),
        "lot_median": trades["lots"].median(),
        "lot_max": trades["lots"].max(),
        "losing_trades": len(losers),
        "loss_pct_median": loss_pct.median(),
        "loss_pct_p95": loss_pct.quantile(0.95),
        "loss_pct_worst": loss_pct.max(),
        "trades_over_half_pct": int((loss_pct > 0.5).sum()),
        "trades_over_1pct": int((loss_pct > 1.0).sum()),
        "worst_day_pct": daily["pct"].min(),
        "days_limit_hit": int((daily["pct"] <= -CFG.max_daily_loss * 100).sum()),
        "max_drawdown_pct": drawdown.max(),
        "lowest_equity": equity.min(),
        "highest_equity": equity.max(),
        "final_equity": equity[-1],
        "gross_usd": trades["gross"].sum(),
        "spread_usd": trades["spread_cost"].sum(),
        "slippage_usd": trades["slippage_cost"].sum(),
        "swap_usd": trades["swap_cost"].sum(),
        "net_usd": trades["net"].sum(),
    }


def per_year(trades):
    year = pd.to_datetime(trades["exit_time"]).dt.year
    table = trades.groupby(year).agg(
        trades=("net", "size"),
        stopped=("exit_type", lambda s: int(s.isin(["stop", "gap"]).sum())),
        net_usd=("net", "sum"),
        equity_start=("equity_before", "first"),
        equity_end=("equity_after", "last"),
    )
    table["return_pct"] = table["net_usd"] / table["equity_start"] * 100
    table.index.name = "year"
    return table


def worst_trades(trades, count=10):
    """The largest losses as % of equity, split into their parts."""
    worst = trades.copy()
    worst["loss_pct"] = -worst["net"] / worst["equity_before"] * 100
    worst = worst.sort_values("loss_pct", ascending=False).head(count)
    equity = worst["equity_before"]
    costs = worst["spread_cost"] + worst["slippage_cost"] + worst["swap_cost"]
    return pd.DataFrame(
        {
            "entry_time": worst["entry_time"],
            "dir": worst["direction"],
            "lots": worst["lots"],
            "sizing": worst["sizing"].str.replace("ok: ", ""),
            "stop_dist": worst["stop_distance"],
            "exit": worst["exit_type"],
            "loss_pct": worst["loss_pct"],
            "price_move_pct": -worst["gross"] / equity * 100,       # loss from the price move alone
            "planned_pct": worst["planned_loss"] / equity * 100,     # stop distance x lots
            "gap_excess_pct": worst["gap_excess"] / equity * 100,    # filled beyond the stop
            "costs_pct": costs / equity * 100,                       # spread + slippage + swap
        }
    )


def check_rules_were_obeyed(trades, state, min_stop):
    """Direct checks on the simulated trades: did the simulator really follow the rules?"""
    entry = pd.to_datetime(trades["entry_time"])
    exit_ = pd.to_datetime(trades["exit_time"])
    checks = {
        "no entry in server hours 23, 0, 1": bool(~entry.dt.hour.isin(CFG.blocked_hours).any()),
        "never two trades open at once": bool((entry.iloc[1:].to_numpy() >= exit_.iloc[:-1].to_numpy()).all()),
        "lot is a multiple of 0.01 and at least 0.01": bool(
            (np.abs(trades["lots"] / 0.01 - (trades["lots"] / 0.01).round()) < 1e-6).all() and (trades["lots"] >= 0.01).all()
        ),
        "planned loss <= 0.5% of equity at the decision": bool(
            (trades["planned_loss"] <= trades["equity_at_decision"] * CFG.risk_per_trade + 1e-6).all()
        ),
        "notional <= 2 x equity at the decision": bool(
            (trades["notional"] <= trades["equity_at_decision"] * CFG.max_notional_multiple + 1e-6).all()
        ),
        "stop distance >= 3 x spread": bool((trades["stop_distance"] >= min_stop - 1e-9).all()),
        "sum of trade results = change in equity": bool(abs(trades["net"].sum() - (state.equity - STARTING_EQUITY)) < 1e-6),
    }
    if state.kill_switch:
        checks["no entry after the kill switch fired"] = bool((entry <= pd.Timestamp(state.kill_switch_time)).all())
    else:
        checks["equity never at or below the kill level"] = bool((trades["equity_after"] > 9000).all())
    # No entry on a day whose realised loss had already reached 2% of its starting equity.
    loss_at_entry = trades["day_start_equity_at_entry"] - trades["equity_at_decision"]
    limit = trades["day_start_equity_at_entry"] * CFG.max_daily_loss
    checks["no entry after the daily limit was reached that day"] = bool((loss_at_entry < limit).all())
    return checks


def report_big_losses(big_losses):
    """Print the single-trade losses above BIG_LOSS_PCT, collected over many runs."""
    if not big_losses:
        print(f"\nNo trade lost more than {BIG_LOSS_PCT}% of equity in any run.")
        return
    big_losses = pd.concat(big_losses, ignore_index=True).sort_values("loss_pct", ascending=False)
    print(f"\nTrades that lost more than {BIG_LOSS_PCT}% of equity, all runs: {len(big_losses)}; by exit type: "
          f"{big_losses['exit'].value_counts().to_dict()}; more than 1%: {(big_losses['loss_pct'] > 1).sum()}")
    # The same candle can appear in many runs; show each market event once.
    unique = big_losses.drop_duplicates(subset=["entry_time", "dir"])
    print(f"Different market events behind them (entry time and direction): {len(unique)}. The largest:")
    print(unique.head(12).to_string(index=False, float_format=THREE_DECIMALS))


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
def save_chart(curves, kill_times, end_time):
    """Equity curves of cases 1 to 3. Each curve is extended flat to the end of the period."""
    styles = {
        "case 1": {"color": "#8a8a8a", "linestyle": "--", "linewidth": 1.8},     # the Part 2 reference
        "case 2": {"color": "#2a6fb0", "linestyle": "-", "linewidth": 2.2},      # logistic, as in earlier charts
        "case 3": {"color": "#d9730d", "linestyle": "-", "linewidth": 2.2},
    }
    labels = {
        "case 1": "1. logistic, fixed 0.01 lot, no stop (Part 2 setup)",
        "case 2": "2. logistic with the risk rules",
        "case 3": "3. random direction (seed 42) with the risk rules",
    }
    fig, ax = plt.subplots(figsize=(12, 6), dpi=120)
    start_time = min(trades["entry_time"].iloc[0] for trades in curves.values())
    for name, trades in curves.items():
        x = pd.to_datetime([start_time] + list(trades["exit_time"]) + [end_time])
        y = [STARTING_EQUITY] + list(trades["equity_after"]) + [trades["equity_after"].iloc[-1]]
        label = f"{labels[name]}: ends at {y[-1]:,.0f} USD"
        if kill_times.get(name) is not None:
            # A dot marks the moment the kill switch fired; the date goes into the legend.
            label += f" (kill switch fired {kill_times[name]:%Y-%m-%d}, flat afterwards)"
            ax.scatter([kill_times[name]], [trades["equity_after"].iloc[-1]], s=70, color=styles[name]["color"], zorder=5)
        ax.plot(x, y, drawstyle="steps-post", label=label, **styles[name])
    ax.axhline(STARTING_EQUITY, color="#b0b0b0", linewidth=1)
    kill_level = STARTING_EQUITY * (1 - CFG.kill_switch_drawdown)
    ax.axhline(kill_level, color="#b0b0b0", linewidth=1, linestyle=":")
    ax.annotate(f"kill-switch level {kill_level:,.0f} USD (10% below the start)", (pd.Timestamp("2022-03-01"), kill_level),
                textcoords="offset points", xytext=(0, 6), ha="left", fontsize=9, color="#555555")
    ax.set_title("Equity with and without the risk rules, XAUUSD H1, start 10,000 USD, after costs\n"
                 "(the axis is zoomed in and does not start at 0)", loc="left")
    ax.set_ylabel("Equity, USD")
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    fig.tight_layout()
    fig.savefig(DATA_DIR / "risk_equity.png")
    plt.close(fig)
    print("Saved:", DATA_DIR / "risk_equity.png")


# ---------------------------------------------------------------------------
def print_case(title, trades, skipped=None, state=None, signals=None):
    """Print the full report block for one single run."""
    section(title)
    m = metrics(trades)
    if signals is not None:
        print(f"Signals (candles with a prediction): {signals}")
        print(f"Trades taken: {m['trades']}   Signals skipped: {sum(skipped.values())}   "
              f"(taken + skipped = {m['trades'] + sum(skipped.values())})")
        print("Skipped per rule:")
        rules = [risk.KILL_SWITCH, risk.DAILY_LOSS_LIMIT, risk.MAX_OPEN_TRADES, risk.BLOCKED_HOUR, GAP_RULE,
                 risk.MIN_LOT_TOO_RISKY, risk.NOTIONAL_CAP_BELOW_MIN_LOT, risk.INVALID_INPUT]
        for rule in rules:
            print(f"  {rule:<40} {skipped.get(rule, 0):>7}")
        print("Lot size decided by:", trades["sizing"].str.replace("ok: ", "").value_counts().to_dict())
    else:
        print(f"Trades taken: {m['trades']}   (no risk rules in this case, nothing is skipped by a rule)")
    exits = trades["exit_type"].value_counts()
    print(f"Exits: time {exits.get('time', 0)}, stop {exits.get('stop', 0)}, gap beyond the stop {exits.get('gap', 0)}"
          f"   -> stopped out: {m['stopped_share_pct']:.1f}% of trades")
    print(f"Lot size: min {m['lot_min']:.2f}, median {m['lot_median']:.2f}, max {m['lot_max']:.2f}")
    print(f"Losing trades: {m['losing_trades']}. Loss per losing trade as % of equity: "
          f"median {m['loss_pct_median']:.3f}%, 95th percentile {m['loss_pct_p95']:.3f}%, worst {m['loss_pct_worst']:.3f}%")
    print(f"Trades that lost more than 0.5% of equity: {m['trades_over_half_pct']};  more than 1%: {m['trades_over_1pct']}")
    print(f"Worst day: {m['worst_day_pct']:.3f}% of the start-of-day equity")
    print(f"Days with a loss of 2% or more (daily limit hit): {m['days_limit_hit']}")
    if state is not None:
        print("Kill switch:", f"FIRED at {state.kill_switch_time}" if state.kill_switch else "did not fire")
    else:
        below = trades[trades["equity_after"] <= STARTING_EQUITY * (1 - CFG.kill_switch_drawdown)]
        reached = f"first reached at {below['exit_time'].iloc[0]}" if len(below) else "never reached"
        print(f"Kill switch: not used in this case (lowest equity {m['lowest_equity']:,.2f} USD; the 9,000 USD level was {reached})")
    print(f"P&L split: gross {m['gross_usd']:+,.2f} USD, spread -{m['spread_usd']:,.2f}, slippage -{m['slippage_usd']:,.2f}, "
          f"swap -{m['swap_usd']:,.2f}  ->  net {m['net_usd']:+,.2f} USD")
    print(f"Max drawdown: {m['max_drawdown_pct']:.2f}%   Lowest equity: {m['lowest_equity']:,.2f} USD   "
          f"Final equity: {m['final_equity']:,.2f} USD ({(m['final_equity'] / STARTING_EQUITY - 1) * 100:+.2f}%)")
    print(f"First entry {trades['entry_time'].iloc[0]}, last exit {trades['exit_time'].iloc[-1]}")
    print("\nResults per year (by exit date):")
    print(per_year(trades).round(2).to_string())
    return m


def main():
    market = load_market()
    frame = market["frame"]
    n = market["n"]
    end_time = frame["time"].iloc[-1]

    section("SETUP")
    print("Server:", backtest.SOURCE_FILE.read_text(encoding="utf-8").strip())
    print(f"Starting equity: {STARTING_EQUITY:,.0f} USD")
    print("Risk settings:", CFG)
    signal_times = frame.loc[market["has_signal"], "time"]
    print(f"Signals: {int(sum(market['has_signal']))} candles with both predictions, "
          f"{signal_times.iloc[0]} to {signal_times.iloc[-1]}")
    print(f"Costs per ounce: spread {market['spread_price']:.2f} USD (x3 in server hours 23, 0, 1), "
          f"slippage {market['slippage_price']:.2f} USD (both sides), "
          f"swap per night long {market['swap_long_price']:.3f} / short {market['swap_short_price']:.3f} USD")
    print(f"Minimum stop distance: 3 x spread = {CFG.min_stop_spreads * market['spread_price']:.2f} USD")
    predicted = frame.loc[market["has_signal"], "predicted_range_usd"]
    print("Predicted 4-candle range in USD (= stop distance before the minimum):")
    print(predicted.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(2).to_string())
    by_year = predicted.groupby(signal_times.dt.year).median().round(2)
    print("Median predicted range per year:", by_year.to_dict())

    # ------------------------------------------------------------------ case 1
    case1 = simulate_part2(market)
    m1 = print_case("CASE 1: logistic direction, fixed 0.01 lot, no stop (the Part 2 setup)", case1)
    print(f"\nCheck against Part 2: {len(case1)} trades, net {case1['net'].sum():.2f} USD "
          f"(Part 2 reported 8542 trades and -835.13 USD)")

    # ------------------------------------------------------------------ case 2
    logistic = np.where(frame["p_logistic"].to_numpy() > 0.5, 1, -1).tolist()
    case2, skipped2, state2, signals2 = simulate_with_rules(market, logistic)
    m2 = print_case("CASE 2: logistic direction with the risk rules", case2, skipped2, state2, signals2)

    # ------------------------------------------------------------------ case 3
    def random_directions(seed):
        return np.where(np.random.default_rng(seed).random(n) < 0.5, 1, -1).tolist()

    case3, skipped3, state3, signals3 = simulate_with_rules(market, random_directions(42))
    m3 = print_case("CASE 3: random direction (seed 42) with the risk rules", case3, skipped3, state3, signals3)

    # ------------------------------------------- did the simulator obey the rules
    section("CHECK: did the simulated trades obey the rules? (cases 2 and 3)")
    for name, trades, state in [("case 2", case2, state2), ("case 3", case3, state3)]:
        min_stop = CFG.min_stop_spreads * market["spread_price"]
        for check, passed in check_rules_were_obeyed(trades, state, min_stop).items():
            print(f"  {name}: {'PASS' if passed else 'FAIL'}  {check}")

    # ----------------------------------------------- losses above the risk budget
    section("LARGEST SINGLE-TRADE LOSSES (cases 2 and 3), as % of equity")
    print("planned_pct = stop distance x lots; gap_excess_pct = filled beyond the stop; costs_pct = spread + slippage + swap")
    for name, trades in [("case 2", case2), ("case 3", case3)]:
        print(f"\n{name}:")
        print(worst_trades(trades).to_string(index=False, float_format=THREE_DECIMALS))
        loss_pct = -trades["net"] / trades["equity_before"] * 100
        over = trades[loss_pct > 0.5]
        print(f"Trades that lost more than 0.5% of equity: {len(over)} of {len(trades)}; by exit type: "
              f"{over['exit_type'].value_counts().to_dict()}")
        stopped = trades[trades["exit_type"] == "stop"]
        if len(stopped):
            stop_loss = -stopped["net"] / stopped["equity_before"] * 100
            costs_share = (stopped["spread_cost"] + stopped["slippage_cost"] + stopped["swap_cost"]) / stopped["planned_loss"] * 100
            print(f"Ordinary stop exits ({len(stopped)}): loss median {stop_loss.median():.3f}%, max {stop_loss.max():.3f}% of equity; "
                  f"costs add a median of {costs_share.median():.1f}% (max {costs_share.max():.1f}%) on top of the planned loss")

    # ------------------------------------------------------------------ case 4
    section(f"CASE 4: {N_RANDOM_RUNS} random-direction runs (seeds 0-{N_RANDOM_RUNS - 1}) with the risk rules")
    started = clock.time()
    rows, yearly, big_losses = [], [], []
    for seed in range(N_RANDOM_RUNS):
        trades, skipped, state, signals = simulate_with_rules(market, random_directions(seed))
        row = {"seed": seed, **metrics(trades)}
        row["kill_switch"] = state.kill_switch
        row["kill_switch_time"] = state.kill_switch_time
        row["signals"] = signals
        for rule, count in skipped.items():
            row[f"skipped: {rule}"] = count
        row["cap_sized_share_pct"] = (trades["sizing"] == risk.SIZED_BY_NOTIONAL_CAP).mean() * 100
        rows.append(row)
        table = per_year(trades)[["trades", "net_usd", "return_pct"]].reset_index()
        table["seed"] = seed
        yearly.append(table)
        big = worst_trades(trades, count=len(trades))
        big = big[big["loss_pct"] > BIG_LOSS_PCT]
        if len(big):
            big.insert(0, "seed", seed)
            big_losses.append(big)
    runs = pd.DataFrame(rows).fillna({c: 0 for c in pd.DataFrame(rows).columns if c.startswith("skipped: ")})
    print(f"Time: {clock.time() - started:.0f} seconds")
    same = runs.loc[runs["seed"] == 42, "final_equity"].iloc[0]
    print(f"Check: seed 42 of these runs ends at {same:,.2f} USD; case 3 ended at {m3['final_equity']:,.2f} USD")

    quantiles = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
    columns = ["trades", "stopped_share_pct", "lot_min", "lot_median", "lot_max", "loss_pct_median", "loss_pct_p95",
               "loss_pct_worst", "worst_day_pct", "days_limit_hit", "max_drawdown_pct", "lowest_equity", "final_equity",
               "cap_sized_share_pct"]
    distribution = runs[columns].quantile(quantiles).T
    distribution.columns = ["min", "5%", "25%", "median", "75%", "95%", "max"]
    distribution.insert(0, "mean", runs[columns].mean())
    print("\nDistribution over the runs:")
    print(distribution.round(3).to_string())

    fired = runs[runs["kill_switch"]]
    print(f"\nKill switch fired in {len(fired)} of {len(runs)} runs ({len(fired) / len(runs):.1%})")
    if len(fired):
        when = pd.to_datetime(fired["kill_switch_time"])
        days = (when - signal_times.iloc[0]).dt.days
        print(f"  earliest {when.min()}, median {when.median()}, latest {when.max()}")
        print(f"  days from the first signal to the kill switch: min {days.min()}, median {days.median():.0f}, max {days.max()}")
        print("  kill switch fired in year:", when.dt.year.value_counts().sort_index().to_dict())
        print(f"  final equity of the runs where it fired: lowest {fired['final_equity'].min():,.2f}, "
              f"median {fired['final_equity'].median():,.2f}, highest {fired['final_equity'].max():,.2f} USD")
    alive = runs[~runs["kill_switch"]]
    if len(alive):
        print(f"Runs where it did not fire ({len(alive)}): final equity lowest {alive['final_equity'].min():,.2f}, "
              f"median {alive['final_equity'].median():,.2f}, highest {alive['final_equity'].max():,.2f} USD")
    print(f"Runs that ended above the starting equity: {(runs['final_equity'] > STARTING_EQUITY).sum()} of {len(runs)}")
    print(f"Runs with at least one day at or below -2%: {(runs['days_limit_hit'] > 0).sum()} of {len(runs)}")
    print(f"Lowest final equity of all runs: {runs['final_equity'].min():,.2f} USD "
          f"({(runs['final_equity'].min() / STARTING_EQUITY - 1) * 100:.2f}%)")
    print(f"Largest max drawdown of all runs: {runs['max_drawdown_pct'].max():.2f}%")
    print(f"Worst single trade of all runs: {runs['loss_pct_worst'].max():.3f}% of equity")
    print(f"Worst single day of all runs: {runs['worst_day_pct'].min():.3f}% of the start-of-day equity")
    print(f"Runs with a trade that lost more than 1% of equity: {(runs['trades_over_1pct'] > 0).sum()} of {len(runs)} "
          f"({int(runs['trades_over_1pct'].sum())} such trades among {int(runs['trades'].sum())} trades in all runs)")
    print(f"Trades that lost more than 0.5% of equity, all runs: {int(runs['trades_over_half_pct'].sum())} "
          f"of {int(runs['trades'].sum())}")
    print(f"Exits at a gap beyond the stop, all runs: {int(runs['gap_exits'].sum())}")
    print(f"P&L split, mean per run: gross {runs['gross_usd'].mean():+,.2f} USD, spread -{runs['spread_usd'].mean():,.2f}, "
          f"slippage -{runs['slippage_usd'].mean():,.2f}, swap -{runs['swap_usd'].mean():,.2f}  ->  net {runs['net_usd'].mean():+,.2f} USD")
    print(f"Highest equity reached in any run: {runs['highest_equity'].max():,.2f} USD "
          f"(the kill switch is measured from the STARTING equity, not from the highest equity)")

    print("\nSignals skipped per rule, mean per run:")
    for column in sorted(c for c in runs.columns if c.startswith("skipped: ")):
        print(f"  {column[9:]:<40} mean {runs[column].mean():>9.1f}   max {runs[column].max():>7.0f}")
    print(f"  signals per run: {runs['signals'].iloc[0]}")

    yearly = pd.concat(yearly, ignore_index=True)
    by_year = yearly.groupby("year").agg(
        runs_trading=("seed", "nunique"), trades_mean=("trades", "mean"), net_usd_mean=("net_usd", "mean"),
        net_usd_median=("net_usd", "median"), return_pct_mean=("return_pct", "mean"),
        return_pct_worst=("return_pct", "min"), return_pct_best=("return_pct", "max"),
    )
    print("\nResults per year over the runs (only runs that still traded in that year):")
    print(by_year.round(2).to_string())

    report_big_losses(big_losses)

    # ----------------------------------------------------------------- extra
    section("EXTRA CHECK (not in the brief): the same rules and settings, restarted at the start of each year")
    print("Why: in the four cases above the kill switch stops almost every run in 2021, so the stop and gap")
    print("handling is hardly tested on the far more volatile data of 2025 and 2026. Here every run starts")
    print(f"again with 10,000 USD on the first signal of the year: the logistic run and {EXTRA_RUNS} random runs")
    print(f"(seeds 0-{EXTRA_RUNS - 1}). No risk setting is changed. These numbers are not part of the four cases.\n")
    random_cache = {seed: random_directions(seed) for seed in range(EXTRA_RUNS)}
    extra_rows, extra_big = [], []
    for year in range(2021, 2027):
        start_index = int(np.argmax((frame["time"] >= pd.Timestamp(year, 1, 1)).to_numpy() & np.array(market["has_signal"])))
        start_time = frame["time"].iloc[start_index]
        for label, direction_sets in [("logistic", {None: logistic}), ("random", random_cache)]:
            results = []
            for seed, directions in direction_sets.items():
                trades, skipped, state, signals = simulate_with_rules(market, directions, start_index=start_index)
                m = metrics(trades)
                m["kill"] = state.kill_switch
                m["days_to_kill"] = (pd.Timestamp(state.kill_switch_time) - start_time).days if state.kill_switch else np.nan
                m["min_lot_skips"] = skipped.get(risk.MIN_LOT_TOO_RISKY, 0)
                m["signals_before_kill"] = signals - skipped.get(risk.KILL_SWITCH, 0)
                results.append(m)
                big = worst_trades(trades, count=len(trades))
                big = big[big["loss_pct"] > BIG_LOSS_PCT]
                if len(big):
                    big.insert(0, "seed", -1 if seed is None else seed)
                    extra_big.append(big)
            r = pd.DataFrame(results)
            extra_rows.append(
                {
                    "start": start_time.date(),
                    "direction": label,
                    "runs": len(r),
                    "kill_fired_pct": r["kill"].mean() * 100,
                    "days_to_kill_median": r["days_to_kill"].median(),
                    "trades_mean": r["trades"].mean(),
                    "lot_median": r["lot_median"].median(),
                    "min_lot_skips_pct": (r["min_lot_skips"].sum() / r["signals_before_kill"].sum()) * 100,
                    "stopped_pct": r["stopped_share_pct"].mean(),
                    "gap_exits": int(r["gap_exits"].sum()),
                    "worst_trade_pct": r["loss_pct_worst"].max(),
                    "trades_over_1pct": int(r["trades_over_1pct"].sum()),
                    "worst_day_pct": r["worst_day_pct"].min(),
                    "max_drawdown_pct": r["max_drawdown_pct"].max(),
                    "final_equity_min": r["final_equity"].min(),
                    "final_equity_median": r["final_equity"].median(),
                    "final_equity_max": r["final_equity"].max(),
                    "runs_above_start": int((r["final_equity"] > STARTING_EQUITY).sum()),
                }
            )
    extra = pd.DataFrame(extra_rows)
    print(extra.round(3).to_string(index=False))
    print("\nmin_lot_skips_pct = share of the signals before the kill switch that were skipped because the")
    print("minimum 0.01 lot would have risked more than 0.5% of equity.")
    report_big_losses(extra_big)
    extra.to_csv(DATA_DIR / "risk_restart_check.csv", index=False)

    # ------------------------------------------------------------ files + chart
    section("FILES")
    keep = [c for c in case2.columns if c != "exit_index"]
    case2[keep].to_csv(DATA_DIR / "risk_trades_logistic.csv", index=False)
    case3[keep].to_csv(DATA_DIR / "risk_trades_random42.csv", index=False)
    runs.to_csv(DATA_DIR / "risk_random_runs.csv", index=False)
    print("Saved:", DATA_DIR / "risk_trades_logistic.csv", f"({len(case2)} trades)")
    print("Saved:", DATA_DIR / "risk_trades_random42.csv", f"({len(case3)} trades)")
    print("Saved:", DATA_DIR / "risk_random_runs.csv", f"({len(runs)} runs)")
    save_chart(
        {"case 1": case1, "case 2": case2, "case 3": case3},
        {"case 2": state2.kill_switch_time, "case 3": state3.kill_switch_time},
        end_time.to_pydatetime(),
    )

    section("SUMMARY OF CASES 1 TO 3")
    summary = pd.DataFrame({"case 1": m1, "case 2": m2, "case 3": m3}).T
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()

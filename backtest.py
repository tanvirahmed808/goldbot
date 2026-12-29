"""STEP C - backtest with costs (Phase 9).

No MT5 connection and no real trades: this is a simulation on saved data.

Usage:
    python backtest.py                                   (Part 1 predictions)
    python backtest.py data/oos_predictions_x.csv data/backtest_equity_x.png

Rules of the simulated strategy
- Decide at the close of candle t, enter at the OPEN of candle t+1,
  exit at the CLOSE of candle t+4.
- One position at a time: the next decision is made only after the previous
  trade has closed (at the earliest at the close of candle t+4).
- Fixed size 0.01 lot.
- A trade is skipped if its holding period crosses a gap of more than 6 hours.

Costs (identical for every strategy, all from data/broker_info.json)
- Spread: the larger of the broker's current spread and the median non-zero
  historical spread. Paid once per trade. Tripled if the entry or the exit
  falls in server hours 23, 0 or 1.
- Slippage: 3 points per side (6 points per trade).
- Swap: charged for every server-day rollover (midnight) the trade is held
  through, tripled on the broker's triple-swap weekday.
- Commission: 0. symbol_info gives no commission field for this symbol.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDLES_FILE = DATA_DIR / "xauusd_h1_clean.csv"
INFO_FILE = DATA_DIR / "broker_info.json"
SOURCE_FILE = DATA_DIR / "source.txt"

LOTS = 0.01
HOLD = 4                      # exit at the close of candle t+4
MAX_GAP_HOURS = 6
SLIPPAGE_POINTS_PER_SIDE = 3
WIDE_SPREAD_HOURS = [23, 0, 1]
WIDE_SPREAD_MULTIPLIER = 3
LONG_THRESHOLD = 0.55         # fixed, not tuned
SHORT_THRESHOLD = 0.45        # fixed, not tuned

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 50)


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------
def load_costs(candles):
    """Read broker_info.json and turn it into USD amounts for a 0.01 lot."""
    gold = json.loads(INFO_FILE.read_text(encoding="utf-8"))["gold"]

    # Value in USD of a 1-point price move for our position size.
    # XAUUSD: point 0.01 x contract 100 oz x 0.01 lot = 0.01 USD per point.
    usd_per_point = gold["point"] * gold["trade_contract_size"] * LOTS

    historical = candles.loc[candles["spread"] > 0, "spread"].median()
    spread_points = max(gold["spread"], historical)

    # Swap. Mode 1 = "points": swap_long / swap_short are points per night.
    # Mode 0 = swaps disabled.
    swap_note = ""
    if gold["swap_mode"] == 0:
        swap_long = swap_short = 0.0
        swap_note = "swap mode 0: swaps are disabled"
    else:
        swap_long = gold["swap_long"] * usd_per_point
        swap_short = gold["swap_short"] * usd_per_point
        if gold["swap_mode"] == 1:
            swap_note = "swap mode 1 (points per night): converted exactly"
        else:
            swap_note = (f"swap mode {gold['swap_mode']} cannot be converted exactly here; "
                         "APPROXIMATION: values treated as points per night")

    return {
        "usd_per_point": usd_per_point,
        "contract_size": gold["trade_contract_size"],
        "current_spread_points": gold["spread"],
        "historical_spread_points": historical,
        "spread_points": spread_points,
        "spread_usd": spread_points * usd_per_point,
        "slippage_usd": 2 * SLIPPAGE_POINTS_PER_SIDE * usd_per_point,
        "swap_long_usd": swap_long,      # negative = we pay
        "swap_short_usd": swap_short,
        "triple_swap_day": gold["swap_rollover3days"],   # MT5: 0 = Sunday ... 3 = Wednesday
        "swap_note": swap_note,
    }


def swap_nights(entry_time, exit_time, triple_swap_day):
    """Number of swap charges between entry and exit (a triple night counts as 3).

    A swap is charged at every server midnight the position is held through.
    The night that ends the broker's triple-swap weekday counts three times.
    """
    nights = 0
    midnight = entry_time.normalize() + pd.Timedelta(days=1)
    while midnight < exit_time:
        day_that_ended = midnight - pd.Timedelta(days=1)
        # pandas: Monday = 0. MT5: Sunday = 0. Convert pandas -> MT5.
        mt5_weekday = (day_that_ended.day_of_week + 1) % 7
        nights += 3 if mt5_weekday == triple_swap_day else 1
        midnight += pd.Timedelta(days=1)
    return nights


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate(candles, probability, decide, costs):
    """Simulate one strategy and return a DataFrame with one row per trade.

    probability - array aligned with candles (NaN where there is no prediction)
    decide      - function(p) returning +1 (long), -1 (short) or 0 (no trade)
    """
    time = candles["time"].to_list()
    open_ = candles["open"].to_numpy()
    close = candles["close"].to_numpy()
    gap_hours = candles["gap_hours"].to_numpy()

    trades = []
    t = 0
    last = len(candles) - HOLD
    while t < last:
        p = probability[t]
        if np.isnan(p):          # no out-of-sample prediction for this candle
            t += 1
            continue
        direction = decide(p)
        if direction == 0:       # no signal
            t += 1
            continue
        # Holding period = candles t+1 ... t+4. Skip if a long gap lies inside it.
        if np.nanmax(gap_hours[t + 2 : t + HOLD + 1]) > MAX_GAP_HOURS:
            t += 1
            continue

        entry_time = time[t + 1]                               # open of candle t+1
        exit_time = time[t + HOLD] + pd.Timedelta(hours=1)     # close of candle t+4
        entry_price = open_[t + 1]
        exit_price = close[t + HOLD]

        gross = direction * (exit_price - entry_price) * costs["contract_size"] * LOTS

        wide = (time[t + 1].hour in WIDE_SPREAD_HOURS) or (time[t + HOLD].hour in WIDE_SPREAD_HOURS)
        spread_cost = costs["spread_usd"] * (WIDE_SPREAD_MULTIPLIER if wide else 1)
        slippage_cost = costs["slippage_usd"]

        nights = swap_nights(entry_time, exit_time, costs["triple_swap_day"])
        swap_per_night = costs["swap_long_usd"] if direction == 1 else costs["swap_short_usd"]
        swap_cost = -swap_per_night * nights     # positive number = cost

        net = gross - spread_cost - slippage_cost - swap_cost
        notional = entry_price * costs["contract_size"] * LOTS
        trades.append(
            {
                "decision_time": time[t],
                "entry_time": entry_time,
                "exit_time": exit_time,
                "direction": direction,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "gross": gross,
                "spread_cost": spread_cost,
                "slippage_cost": slippage_cost,
                "swap_cost": swap_cost,
                "net": net,
                "net_bps": net / notional * 10000,
            }
        )
        t += HOLD    # the next decision is at the close of candle t+4
    return pd.DataFrame(trades)


def summarize(name, trades):
    """One summary row for a strategy."""
    if len(trades) == 0:
        return {"strategy": name, "trades": 0}
    equity = trades["net"].cumsum()
    drawdown = (equity.cummax().clip(lower=0) - equity).max()
    return {
        "strategy": name,
        "trades": len(trades),
        "win_rate_gross": (trades["gross"] > 0).mean(),
        "win_rate_net": (trades["net"] > 0).mean(),
        "gross_usd": trades["gross"].sum(),
        "spread_cost": trades["spread_cost"].sum(),
        "slippage_cost": trades["slippage_cost"].sum(),
        "swap_cost": trades["swap_cost"].sum(),
        "net_usd": trades["net"].sum(),
        "net_bps_per_trade": trades["net_bps"].mean(),
        "max_drawdown_usd": drawdown,
    }


def run_backtest(predictions_file, chart_file):
    candles = pd.read_csv(CANDLES_FILE, parse_dates=["time"])
    predictions = pd.read_csv(predictions_file, parse_dates=["time"])
    costs = load_costs(candles)

    server = SOURCE_FILE.read_text(encoding="utf-8").strip() if SOURCE_FILE.exists() else "unknown"
    print("Data and costs from server:", server)
    print("Predictions file:", predictions_file)
    print(f"Out-of-sample period: {predictions['time'].iloc[0]} to {predictions['time'].iloc[-1]}")

    print("\nCost assumptions for a 0.01 lot:")
    print(f"  current spread {costs['current_spread_points']} points, "
          f"median non-zero historical spread {costs['historical_spread_points']:.0f} points "
          f"-> using {costs['spread_points']:.0f} points")
    print(f"  spread per trade:   {costs['spread_usd']:.4f} USD "
          f"(x{WIDE_SPREAD_MULTIPLIER} if entry or exit is in server hours {WIDE_SPREAD_HOURS})")
    print(f"  slippage per trade: {costs['slippage_usd']:.4f} USD ({SLIPPAGE_POINTS_PER_SIDE} points per side)")
    print(f"  swap per night:     long {costs['swap_long_usd']:.4f} USD, short {costs['swap_short_usd']:.4f} USD "
          f"(triple on MT5 weekday {costs['triple_swap_day']}; 3 = Wednesday)")
    print(f"  {costs['swap_note']}")
    print("  commission: 0 (no commission field in the symbol data)")

    # Put the probabilities on the candle rows (NaN where there is no prediction).
    merged = candles.merge(predictions, on="time", how="left")
    p_logistic = merged["p_logistic"].to_numpy()
    p_boosting = merged["p_gradient_boosting"].to_numpy()

    def all_trades(p):           # long if p > 0.5, else short
        return 1 if p > 0.5 else -1

    def confident_only(p):       # trade only outside the 0.45 - 0.55 band
        if p > LONG_THRESHOLD:
            return 1
        if p < SHORT_THRESHOLD:
            return -1
        return 0

    def always_long(p):
        return 1

    random = np.random.default_rng(42)

    def random_direction(p):
        return 1 if random.random() < 0.5 else -1

    # (name, probabilities used to decide WHEN a trade is possible, decision rule)
    strategies = [
        ("logistic", p_logistic, all_trades),
        ("gradient_boosting", p_boosting, all_trades),
        ("logistic_55_45", p_logistic, confident_only),
        ("gradient_boosting_55_45", p_boosting, confident_only),
        ("always_long", p_logistic, always_long),
        ("random_direction", p_logistic, random_direction),
    ]

    all_results = {}
    summary = []
    for name, probability, decide in strategies:
        trades = simulate(merged, probability, decide, costs)
        all_results[name] = trades
        summary.append(summarize(name, trades))

    table = pd.DataFrame(summary).set_index("strategy")
    print("\nSummary (USD for a 0.01 lot; costs are shown as positive numbers):")
    print(table.round(4).to_string())

    print("\nResults per year (by exit date): trades, gross USD, net USD")
    for name, trades in all_results.items():
        if len(trades) == 0:
            continue
        per_year = trades.groupby(trades["exit_time"].dt.year).agg(
            trades=("net", "size"), gross_usd=("gross", "sum"), net_usd=("net", "sum")
        )
        per_year.index.name = "year"
        print(f"\n{name}:")
        print(per_year.round(2).to_string())

    # ------------------------------------------------------------ noise check
    # How big is pure luck? The "trade every time" strategies all trade at the
    # same moments, so a random strategy is the always-long trades with each
    # direction flipped by a coin. Do that 1000 times (seeds 0-999) and look
    # at the spread of results. A model's gross P&L inside this range is not
    # distinguishable from luck.
    base = all_results["always_long"]
    long_gross = base["gross"].to_numpy()
    fixed_costs = (base["spread_cost"] + base["slippage_cost"]).to_numpy()
    nights = (base["swap_cost"] / -costs["swap_long_usd"]).to_numpy() if costs["swap_long_usd"] else 0
    gross_runs = []
    net_runs = []
    for seed in range(1000):
        direction = np.where(np.random.default_rng(seed).random(len(base)) < 0.5, 1, -1)
        swap = np.where(direction == 1, -costs["swap_long_usd"], -costs["swap_short_usd"]) * nights
        gross = direction * long_gross
        gross_runs.append(gross.sum())
        net_runs.append((gross - fixed_costs - swap).sum())
    noise = pd.DataFrame({"gross_usd": gross_runs, "net_usd": net_runs})
    print("\nNoise check: 1000 random-direction runs on the same trade schedule (USD)")
    print(noise.describe(percentiles=[0.05, 0.5, 0.95]).round(2).to_string())
    for name in ["logistic", "gradient_boosting"]:
        model_gross = table.loc[name, "gross_usd"]
        share = (noise["gross_usd"] >= model_gross).mean()
        print(f"  {name}: gross {model_gross:.2f} USD; "
              f"{share:.1%} of random runs did at least as well")
    print(f"  share of random runs with net P&L above 0: {(noise['net_usd'] > 0).mean():.1%}")

    # ------------------------------------------------------------------ chart
    # One small panel per strategy: gross (grey dashed) and net (blue).
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=120, sharex=True, sharey=True)
    for ax, (name, trades) in zip(axes.flat, all_results.items()):
        if len(trades) > 0:
            ax.plot(trades["exit_time"], trades["gross"].cumsum(), color="#8a8a8a",
                    linestyle="--", linewidth=1.5, label="gross (no costs)")
            ax.plot(trades["exit_time"], trades["net"].cumsum(), color="#2a6fb0",
                    linewidth=2, label="net (after costs)")
        ax.axhline(0, color="#b0b0b0", linewidth=1)
        ax.set_title(f"{name}  ({len(trades)} trades)", loc="left", fontsize=10)
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", rotation=45)
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative P&L, USD (0.01 lot)")
    axes.flat[0].legend(frameon=False, loc="upper left")
    fig.suptitle(f"Backtest equity curves, XAUUSD H1, 4-bar hold, costs from {server}", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(chart_file)
    plt.close(fig)
    print("\nSaved:", chart_file)
    return table


if __name__ == "__main__":
    predictions_file = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR / "oos_predictions.csv"
    chart_file = Path(sys.argv[2]) if len(sys.argv) > 2 else DATA_DIR / "backtest_equity.png"
    run_backtest(predictions_file, chart_file)

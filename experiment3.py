"""EXPERIMENT 3 of 3 - scheduled US economic news.

Same 12 walk-forward folds, same 4-row purge, same model settings and the
original Part 1 target. Nothing is tuned. No MT5 connection.

High-impact event = USD event with HIGH importance in data/calendar_usd.csv.
Event times are corrected to the candle clock (see calendar_check.py).

STEP B (3a) - NO-TRADE FILTER, models are NOT retrained
  Rule (fixed): skip a trade if any high-impact event time falls between
  1 hour before the entry time and the exit time.
  It is applied to the Part 1 out-of-sample predictions: the Part 2 trade
  list is split into "removed" and "kept" trades.

STEP C (3b) - CALENDAR FEATURES, same walk-forward with 27 + 4 features
  All four are known at the close of candle t, because the schedule is
  published in advance. "Now" below means the close of candle t.
    cal_hours_to_next    hours until the next high-impact event (max 72)
    cal_hours_since_last hours since the last high-impact event (max 72)
    cal_event_next_4h    1 if a high-impact event is inside the next 4 hours
    cal_events_next_24h  number of high-impact events in the next 24 hours
  Actual, forecast and surprise values are NOT used.

PASS RULE (fixed before running)
Improvement only if ALL are true: beats the majority baseline in at least
9 of 12 folds, in at least 4 of the 6 folds from 2024-01, and the gross
backtest result is better than 95% of the random runs.

HOW "BEATS THE MAJORITY BASELINE" IS MEASURED (also fixed before running)
- 3b: accuracy on all test rows of the fold vs the majority baseline (as in Part 1).
- 3a: the filter only removes rows, so the comparison is made on the rows it
  keeps: the Part 1 model's accuracy on the kept test rows vs the majority
  baseline's accuracy on the same kept rows.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from backtest import CANDLES_FILE, load_costs, simulate, summarize
from baseline import load_dataset
from calendar_check import load_high_impact_times
from experiment2 import noise_check
from walk_forward import MODELS, folds_won, print_report, run_walk_forward, save_predictions
from walk_forward_x import comparison_table

DATA_DIR = Path(__file__).resolve().parent / "data"
RECENT_FOLD = 7       # fold 7 is the first test block from 2024-01
CAP_HOURS = 72
HOUR = np.timedelta64(1, "h")

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)


def section(title):
    print(f"\n{'=' * 96}\n{title}\n{'=' * 96}")


def events_between(events, start, end):
    """Number of events with start <= event time <= end, for arrays of start/end times.

    `events` must be a sorted numpy array of times.
    """
    first = np.searchsorted(events, start, side="left")
    after_last = np.searchsorted(events, end, side="right")
    return after_last - first


def calendar_features(candle_times, events):
    """The four calendar features for candles that open at `candle_times`."""
    now = candle_times.to_numpy() + HOUR      # the close of candle t = decision time

    # Next event at or after now, and last event before now.
    next_index = np.searchsorted(events, now, side="left")
    has_next = next_index < len(events)
    has_last = next_index > 0
    next_time = events[np.minimum(next_index, len(events) - 1)]
    last_time = events[np.maximum(next_index - 1, 0)]

    hours_to_next = np.where(has_next, (next_time - now) / HOUR, CAP_HOURS)
    hours_since_last = np.where(has_last, (now - last_time) / HOUR, CAP_HOURS)

    out = pd.DataFrame({"time": candle_times.to_numpy()})
    out["cal_hours_to_next"] = np.minimum(hours_to_next, CAP_HOURS)
    out["cal_hours_since_last"] = np.minimum(hours_since_last, CAP_HOURS)
    # The window ends just before the 4-hour / 24-hour mark.
    one_second = np.timedelta64(1, "s")
    out["cal_event_next_4h"] = (events_between(events, now, now + 4 * HOUR - one_second) > 0).astype(int)
    out["cal_events_next_24h"] = events_between(events, now, now + 24 * HOUR - one_second)
    return out


def equity_panel(ax, trades, title):
    if len(trades) > 0:
        ax.plot(trades["exit_time"], trades["gross"].cumsum(), color="#8a8a8a",
                linestyle="--", linewidth=1.5, label="gross (no costs)")
        ax.plot(trades["exit_time"], trades["net"].cumsum(), color="#2a6fb0",
                linewidth=2, label="net (after costs)")
    ax.axhline(0, color="#b0b0b0", linewidth=1)
    ax.set_title(f"{title}  ({len(trades)} trades)", loc="left", fontsize=10)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", rotation=45)


def main():
    events = load_high_impact_times().to_numpy()
    print("High-impact USD events:", len(events),
          f"from {pd.Timestamp(events[0])} to {pd.Timestamp(events[-1])} (corrected server time)")

    data, features = load_dataset()
    candles = pd.read_csv(CANDLES_FILE, parse_dates=["time"])
    costs = load_costs(candles)
    print(f"Costs (0.01 lot): spread {costs['spread_usd']:.2f} USD per trade (x3 in server hours 23, 0, 1), "
          f"slippage {costs['slippage_usd']:.2f} USD, swap long {costs['swap_long_usd']:.3f} / "
          f"short {costs['swap_short_usd']:.3f} USD per night, commission 0.")

    # ======================================================================
    # STEP B (3a) - no-trade filter on the Part 1 predictions
    # ======================================================================
    section("STEP B (3a) - NO-TRADE FILTER AROUND HIGH-IMPACT USD NEWS (models not retrained)")
    old_predictions = pd.read_csv(DATA_DIR / "oos_predictions.csv", parse_dates=["time"])
    merged = candles.merge(old_predictions, on="time", how="left")
    p_logistic = merged["p_logistic"].to_numpy()
    p_boosting = merged["p_gradient_boosting"].to_numpy()

    random = np.random.default_rng(42)      # same seed and rule as in Part 2
    strategies = [
        ("logistic", p_logistic, lambda p: 1 if p > 0.5 else -1),
        ("gradient_boosting", p_boosting, lambda p: 1 if p > 0.5 else -1),
        ("always_long", p_logistic, lambda p: 1),
        ("random_direction", p_logistic, lambda p: 1 if random.random() < 0.5 else -1),
    ]

    filter_rows = []
    kept_trades = {}
    per_year_net = {}
    per_year_count = {}
    for name, probability, decide in strategies:
        trades = simulate(merged, probability, decide, costs)
        # Rule: an event between (entry time - 1 hour) and the exit time removes the trade.
        start = (trades["entry_time"] - pd.Timedelta(hours=1)).to_numpy()
        end = trades["exit_time"].to_numpy()
        trades["news"] = events_between(events, start, end) > 0
        removed = trades[trades["news"]]
        kept = trades[~trades["news"]].reset_index(drop=True)
        kept_trades[name] = kept

        for label, part in [("all (Part 2)", trades), ("removed", removed), ("kept", kept)]:
            row = summarize(name, part)
            row["trades_set"] = label
            if label == "kept":
                row.update(noise_check(part, costs))
            filter_rows.append(row)

        year = trades["exit_time"].dt.year
        per_year_net[f"{name}_all"] = trades.groupby(year)["net"].sum()
        per_year_net[f"{name}_removed"] = removed.groupby(removed["exit_time"].dt.year)["net"].sum()
        per_year_net[f"{name}_kept"] = kept.groupby(kept["exit_time"].dt.year)["net"].sum()
        per_year_count[f"{name}_all"] = trades.groupby(year)["net"].size()
        per_year_count[f"{name}_kept"] = kept.groupby(kept["exit_time"].dt.year)["net"].size()

    table = pd.DataFrame(filter_rows).set_index(["strategy", "trades_set"])
    print("Removed vs kept trades (USD for a 0.01 lot; costs are positive numbers):")
    print(table[["trades", "win_rate_gross", "win_rate_net", "gross_usd", "spread_cost", "slippage_cost",
                 "swap_cost", "net_usd", "net_bps_per_trade", "max_drawdown_usd"]].round(4).to_string())

    share_removed = table.xs("removed", level="trades_set")["trades"] / table.xs("all (Part 2)", level="trades_set")["trades"]
    print("\nShare of trades removed by the filter:")
    print(share_removed.round(4).to_string())

    kept_table = table.xs("kept", level="trades_set")
    print("\nNoise check on the KEPT trades: 1000 random-direction runs on the same trade schedule:")
    print(kept_table[["trades", "gross_usd", "random_gross_mean", "random_gross_std", "random_gross_95th",
                      "share_random_at_least_as_good", "share_random_net_above_0"]].round(4).to_string())

    print("\nNet USD per year (by exit date): all trades, removed trades, kept trades")
    per_year = pd.DataFrame(per_year_net).fillna(0)
    per_year.index.name = "year"
    print(per_year.round(2).to_string())
    print("\nTrades per year: all and kept")
    per_year = pd.DataFrame(per_year_count).fillna(0).astype(int)
    per_year.index.name = "year"
    print(per_year.to_string())

    # --- Fold comparison for the pass rule: accuracy on the kept test rows ----
    print("\nRunning the unchanged Part 1 walk-forward (for the fold-by-fold columns) ...")
    old_results, old_test, _ = run_walk_forward(data, features, sanity_checks=False)
    now = old_test["time"].to_numpy() + HOUR                  # entry time = close of candle t
    old_test["news"] = events_between(events, now - HOUR, now + 4 * HOUR) > 0
    print(f"Test rows with a high-impact event in the window: {int(old_test['news'].sum())} of {len(old_test)} "
          f"({old_test['news'].mean():.4f})")

    rows = []
    for fold, group in old_test.groupby("fold"):
        kept = group[~group["news"]]
        removed = group[group["news"]]
        row = {"fold": fold, "test_rows": len(group), "kept_rows": len(kept)}
        for name in MODELS + ["majority"]:
            row[f"{name}_kept"] = accuracy_score(kept["y"], kept[f"pred_{name}"])
        for name in MODELS:
            row[f"{name}_removed"] = accuracy_score(removed["y"], removed[f"pred_{name}"])
            row[f"{name}_all"] = accuracy_score(group["y"], group[f"pred_{name}"])
        rows.append(row)
    fold_table = pd.DataFrame(rows).set_index("fold")
    print("\nAccuracy per fold of the Part 1 models on kept rows, removed rows and all rows:")
    print(fold_table.round(4).to_string())

    wins = {}
    for name in MODELS:
        won = fold_table[f"{name}_kept"] > fold_table["majority_kept"]
        wins[("3a filter", name)] = (int(won.sum()), int(won[fold_table.index >= RECENT_FOLD].sum()))
    kept_rows = old_test[~old_test["news"]]
    removed_rows = old_test[old_test["news"]]
    print("\nPooled accuracy:")
    for name in MODELS + ["majority"]:
        print(f"  {name}: kept rows {accuracy_score(kept_rows['y'], kept_rows[f'pred_{name}']):.4f}, "
              f"removed rows {accuracy_score(removed_rows['y'], removed_rows[f'pred_{name}']):.4f}, "
              f"all rows {accuracy_score(old_test['y'], old_test[f'pred_{name}']):.4f}")
    print("\nFolds won vs the majority baseline on the kept rows:")
    for name in MODELS:
        print(f"  {name}: {wins[('3a filter', name)][0]} of 12; from 2024-01: {wins[('3a filter', name)][1]} of 6")

    # ======================================================================
    # STEP C (3b) - calendar features
    # ======================================================================
    section("STEP C (3b) - CALENDAR FEATURES (27 + 4), same walk-forward")
    cal = calendar_features(data["time"], events)
    new_names = [c for c in cal.columns if c != "time"]
    new_data = data.merge(cal, on="time", how="left")
    assert new_data["time"].equals(data["time"]), "rows changed"
    new_features = features + new_names
    new_data[["time"] + new_features + ["future_ret", "y"]].to_csv(DATA_DIR / "dataset_cal.csv", index=False)
    print("Old features:", len(features), " New features:", len(new_names), " Total:", len(new_features))
    print("Saved:", DATA_DIR / "dataset_cal.csv")
    print("\nNew features, summary:")
    print(new_data[new_names].describe().round(3).to_string())

    new_results, new_test, new_extras = run_walk_forward(new_data, new_features, sanity_checks=True)
    print()
    print_report(new_results, new_test, new_extras)

    runs = {"old": (old_results, old_test), "new": (new_results, new_test)}
    print("\nOLD (27) vs NEW (27 + 4 calendar), all 12 folds pooled (bps per trade is before costs):")
    print(comparison_table(runs, only_recent=False).round(4).to_string())
    print("\nOLD vs NEW, the 6 folds from 2024-01 onwards:")
    print(comparison_table(runs, only_recent=True).round(4).to_string())

    for name in MODELS:
        recent = new_results[new_results["fold"] >= RECENT_FOLD]
        wins[("3b features", name)] = (folds_won(new_results, name), folds_won(recent, name))

    save_predictions(new_test, DATA_DIR / "oos_predictions_cal.csv")

    # --- Backtest on the new predictions --------------------------------------
    print("\nBacktest on the new predictions (same rules and costs):")
    new_merged = candles.merge(
        pd.DataFrame({"time": new_test["time"], "p_logistic": new_test["score_logistic"],
                      "p_gradient_boosting": new_test["score_gradient_boosting"]}),
        on="time", how="left",
    )
    feature_trades = {}
    rows = []
    for name in MODELS:
        trades = simulate(new_merged, new_merged[f"p_{name}"].to_numpy(), lambda p: 1 if p > 0.5 else -1, costs)
        feature_trades[name] = trades
        row = summarize(f"{name} (27 + 4 features)", trades)
        row.update(noise_check(trades, costs))
        rows.append(row)
        old_row = table.loc[(name, "all (Part 2)")].to_dict()
        old_row["strategy"] = f"{name} (27 features, Part 2)"
        rows.append(old_row)
    feature_table = pd.DataFrame(rows).set_index("strategy")
    print(feature_table[["trades", "win_rate_gross", "win_rate_net", "gross_usd", "spread_cost", "slippage_cost",
                         "swap_cost", "net_usd", "net_bps_per_trade", "max_drawdown_usd"]].round(4).to_string())
    print("\nNoise check: 1000 random-direction runs on the same trade schedule:")
    print(feature_table.loc[[f"{name} (27 + 4 features)" for name in MODELS],
                            ["trades", "gross_usd", "random_gross_mean", "random_gross_std", "random_gross_95th",
                             "share_random_at_least_as_good", "share_random_net_above_0"]].round(4).to_string())
    print("\nNet USD per year, new predictions:")
    per_year = pd.DataFrame(
        {name: trades.groupby(trades["exit_time"].dt.year)["net"].sum() for name, trades in feature_trades.items()}
    )
    per_year.index.name = "year"
    print(per_year.round(2).to_string())

    # ======================================================================
    # PASS RULE
    # ======================================================================
    section("PASS RULE")
    print("All three must be true: >= 9 of 12 folds won vs majority, >= 4 of 6 folds from 2024-01,")
    print("and gross backtest better than 95% of random runs (share at least as good < 5%).\n")
    verdicts = []
    for step in ["3a filter", "3b features"]:
        for name in MODELS:
            all_folds, recent_folds = wins[(step, name)]
            if step == "3a filter":
                share = kept_table.loc[name, "share_random_at_least_as_good"]
                gross = kept_table.loc[name, "gross_usd"]
                net = kept_table.loc[name, "net_usd"]
            else:
                share = feature_table.loc[f"{name} (27 + 4 features)", "share_random_at_least_as_good"]
                gross = feature_table.loc[f"{name} (27 + 4 features)", "gross_usd"]
                net = feature_table.loc[f"{name} (27 + 4 features)", "net_usd"]
            rule1, rule2, rule3 = all_folds >= 9, recent_folds >= 4, bool(share < 0.05)
            verdicts.append(
                {
                    "step": step,
                    "model": name,
                    "folds_won_of_12": all_folds,
                    "rule1_ge_9": rule1,
                    "folds_won_2024_of_6": recent_folds,
                    "rule2_ge_4": rule2,
                    "gross_usd": round(float(gross), 2),
                    "net_usd": round(float(net), 2),
                    "share_random_as_good": round(float(share), 4),
                    "rule3_lt_5pct": rule3,
                    "result": "IMPROVEMENT" if (rule1 and rule2 and rule3) else "no improvement",
                }
            )
    print(pd.DataFrame(verdicts).to_string(index=False))

    # ------------------------------------------------------------------ chart
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=120, sharex=True, sharey=True)
    panels = [
        (kept_trades["logistic"], "3a filter: logistic, kept trades"),
        (kept_trades["gradient_boosting"], "3a filter: gradient boosting, kept"),
        (kept_trades["always_long"], "3a filter: always long, kept"),
        (kept_trades["random_direction"], "3a filter: random (seed 42), kept"),
        (feature_trades["logistic"], "3b features: logistic"),
        (feature_trades["gradient_boosting"], "3b features: gradient boosting"),
    ]
    for ax, (trades, title) in zip(axes.flat, panels):
        equity_panel(ax, trades, title)
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative P&L, USD (0.01 lot)")
    axes.flat[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Experiment 3: backtest equity curves (news filter and calendar features)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(DATA_DIR / "backtest_equity_exp3.png")
    plt.close(fig)
    print("\nSaved:", DATA_DIR / "backtest_equity_exp3.png")


if __name__ == "__main__":
    main()

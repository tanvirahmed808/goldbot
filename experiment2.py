"""EXPERIMENT 2 of 3 - change the target to BIG moves only.

Old 27 features, same 12 walk-forward folds, same 4-row purge, same model
settings as Part 1. Nothing is tuned. No MT5 connection.

DEFINITIONS (fixed before running)
- vol_24  = std of 1-bar log returns over the past 24 bars, known at candle t.
- A move is "big" if abs(future_ret over 4 bars) > vol_24 at candle t,
  otherwise "small".

VARIANT A - train on big moves only
  Training rows: only big moves, y = 1 if future_ret > 0 else 0.
  Test: every test row is predicted (at decision time nobody knows which
  moves will turn out big).

VARIANT B - three classes: small (0), big up (1), big down (2)
  Train on all rows. Trade only when the predicted class is big up (long)
  or big down (short).

PASS RULE (fixed before running)
A variant counts as an improvement only if ALL of these are true:
  1. it beats the majority baseline in at least 9 of 12 folds,
  2. and in at least 4 of the 6 folds from 2024-01 onwards,
  3. and its gross backtest result is better than 95% of the random runs.

HOW "BEATS THE MAJORITY BASELINE" IS MEASURED (also fixed before running)
- Variant A: accuracy on all test rows of the fold vs the majority baseline's
  accuracy on the same rows (exactly as in Part 1).
- Variant B only trades some rows, so the fair comparison is on those rows:
  directional accuracy on the traded rows vs the majority baseline's accuracy
  on the SAME traded rows. A fold with no trades counts as not won.
  The comparison against the Part 1 majority number (all rows of the fold)
  is also printed, so the reader can see both.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from backtest import CANDLES_FILE, load_costs, simulate, summarize
from baseline import PURGE, evaluate, load_dataset, make_models
from walk_forward import BLOCK_MONTHS, FIRST_TEST_START, MODELS, bps_per_trade, run_walk_forward

DATA_DIR = Path(__file__).resolve().parent / "data"
RECENT_FOLD = 7          # fold 7 is the first test block from 2024-01
RANDOM_RUNS = 1000
SMALL, BIG_UP, BIG_DOWN = 0, 1, 2

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)


def section(title):
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")


def direction_of_class(classes):
    """Turn predicted classes into trade directions: +1 long, -1 short, 0 no trade."""
    classes = np.asarray(classes)
    return np.where(classes == BIG_UP, 1, np.where(classes == BIG_DOWN, -1, 0))


# ---------------------------------------------------------------------------
# Walk-forward for both variants
# ---------------------------------------------------------------------------
def run_experiment(data, features):
    """Return one row per test candle with the predictions of both variants."""
    starts = pd.date_range(FIRST_TEST_START, data["time"].iloc[-1], freq=f"{BLOCK_MONTHS}MS")
    shuffle_rng = np.random.default_rng(42)
    frames = []

    for fold, start in enumerate(starts, start=1):
        end = start + pd.DateOffset(months=BLOCK_MONTHS)
        train = data[data["time"] < start].iloc[:-PURGE]     # same purge as Part 1
        test = data[(data["time"] >= start) & (data["time"] < end)]

        frame = pd.DataFrame(
            {
                "time": test["time"].to_numpy(),
                "fold": fold,
                "y": test["y"].to_numpy(),
                "future_ret": test["future_ret"].to_numpy(),
                "big": test["big"].to_numpy(),
                "class3": test["class3"].to_numpy(),
            }
        )

        # --- Variant A: train only on the big moves of the training set -----
        train_big = train[train["big"]]
        for name, model in make_models().items():
            model.fit(train_big[features], train_big["y"])
            frame[f"A_p_{name}"] = model.predict_proba(test[features])[:, 1]

        # --- Variant B: three classes, trained on all training rows ---------
        for name, model in make_models().items():
            model.fit(train[features], train["class3"])
            frame[f"B_class_{name}"] = model.predict(test[features])

        # --- Shuffled-label sanity checks (gradient boosting only) ----------
        # Training labels are shuffled, test labels stay real.
        model = make_models()["gradient_boosting"]
        model.fit(train_big[features], shuffle_rng.permutation(train_big["y"].to_numpy()))
        frame["A_shuffled_pred"] = model.predict(test[features])

        model = make_models()["gradient_boosting"]
        model.fit(train[features], shuffle_rng.permutation(train["class3"].to_numpy()))
        frame["B_shuffled_class"] = model.predict(test[features])

        frames.append(frame)
        print(f"  fold {fold:2d} done: train {len(train)} rows ({len(train_big)} big), test {len(test)} rows")

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def variant_a_row(rows, name):
    """Variant A metrics for one model on a set of test rows."""
    probability = rows[f"A_p_{name}"]
    prediction = (probability > 0.5).astype(int)
    out = evaluate(rows["y"], prediction, probability)
    out["bps_per_trade"] = bps_per_trade(prediction, rows["future_ret"])
    big = rows[rows["big"]]
    out["accuracy_on_big_rows"] = accuracy_score(big["y"], (big[f"A_p_{name}"] > 0.5).astype(int))
    out["part1_accuracy"] = accuracy_score(rows["y"], rows[f"pred_{name}"])
    out["majority_accuracy"] = accuracy_score(rows["y"], rows["pred_majority"])
    return out


def variant_b_row(rows, name):
    """Variant B metrics for one model on a set of test rows."""
    direction = direction_of_class(rows[f"B_class_{name}"])
    traded = rows[direction != 0]
    traded_direction = direction[direction != 0]
    out = {
        "test_rows": len(rows),
        "traded_rows": len(traded),
        "share_traded": len(traded) / len(rows),
        "class3_accuracy": accuracy_score(rows["class3"], rows[f"B_class_{name}"]),
    }
    if len(traded) == 0:
        out.update({"directional_accuracy": np.nan, "bps_per_trade": np.nan,
                    "majority_same_rows": np.nan, "part1_same_rows": np.nan})
    else:
        predicted_up = (traded_direction == 1).astype(int)
        out["directional_accuracy"] = accuracy_score(traded["y"], predicted_up)
        out["bps_per_trade"] = bps_per_trade(predicted_up, traded["future_ret"])
        out["majority_same_rows"] = accuracy_score(traded["y"], traded["pred_majority"])
        out["part1_same_rows"] = accuracy_score(traded["y"], traded[f"pred_{name}"])
    out["majority_all_rows"] = accuracy_score(rows["y"], rows["pred_majority"])
    return out


def per_fold_table(predictions, row_function, name):
    rows = []
    for fold, group in predictions.groupby("fold"):
        row = {"fold": fold}
        row.update(row_function(group, name))
        rows.append(row)
    return pd.DataFrame(rows).set_index("fold")


def count_wins(table, column, baseline):
    """(wins in all folds, wins in folds from 2024-01). NaN never wins."""
    won = table[column] > table[baseline]
    return int(won.sum()), int(won[table.index >= RECENT_FOLD].sum())


# ---------------------------------------------------------------------------
# Backtest helpers
# ---------------------------------------------------------------------------
def noise_check(trades, costs):
    """1,000 random-direction runs on the SAME trades (same times, same costs).

    Returns the share of random runs whose gross result is at least as good
    as the strategy's, plus a few numbers describing the random results.
    """
    direction = trades["direction"].to_numpy()
    long_gross = trades["gross"].to_numpy() * direction      # P&L if the trade were long
    fixed = (trades["spread_cost"] + trades["slippage_cost"]).to_numpy()
    own_swap = np.where(direction == 1, -costs["swap_long_usd"], -costs["swap_short_usd"])
    nights = trades["swap_cost"].to_numpy() / own_swap
    gross_runs, net_runs = [], []
    for seed in range(RANDOM_RUNS):
        random = np.where(np.random.default_rng(seed).random(len(trades)) < 0.5, 1, -1)
        swap = np.where(random == 1, -costs["swap_long_usd"], -costs["swap_short_usd"]) * nights
        gross = random * long_gross
        gross_runs.append(gross.sum())
        net_runs.append((gross - fixed - swap).sum())
    gross_runs = np.array(gross_runs)
    net_runs = np.array(net_runs)
    return {
        "random_gross_mean": gross_runs.mean(),
        "random_gross_std": gross_runs.std(),
        "random_gross_95th": np.percentile(gross_runs, 95),
        "share_random_at_least_as_good": (gross_runs >= trades["gross"].sum()).mean(),
        "share_random_net_above_0": (net_runs > 0).mean(),
    }


def main():
    data, features = load_dataset()
    print("Features:", len(features), "(the old Part 1 features only)")

    # ------------------------------------------------------------ definitions
    data["big"] = data["future_ret"].abs() > data["vol_24"]
    data["class3"] = np.where(~data["big"], SMALL, np.where(data["future_ret"] > 0, BIG_UP, BIG_DOWN))

    section("SHARE OF BIG MOVES   (big = abs(4-bar future return) > vol_24 at candle t)")
    print(f"Overall: {data['big'].mean():.4f}  ({int(data['big'].sum())} of {len(data)} rows)")
    shares = data.groupby(data["time"].dt.year).agg(
        rows=("big", "size"),
        share_big=("big", "mean"),
        share_big_up=("class3", lambda c: (c == BIG_UP).mean()),
        share_big_down=("class3", lambda c: (c == BIG_DOWN).mean()),
        share_small=("class3", lambda c: (c == SMALL).mean()),
    )
    shares.index.name = "year"
    print(shares.round(4).to_string())
    print(f"\nOverall class shares: big up {(data['class3'] == BIG_UP).mean():.4f}, "
          f"big down {(data['class3'] == BIG_DOWN).mean():.4f}, small {(data['class3'] == SMALL).mean():.4f}")
    big_rows = data[data["big"]]
    print(f"Share of 'up' among big moves: {big_rows['y'].mean():.4f}")

    # --------------------------------------------- Part 1 results for reference
    section("RUNNING THE WALK-FORWARDS")
    print("Part 1 (original target) is rerun unchanged, for the side-by-side columns.")
    _, part1, _ = run_walk_forward(data, features, sanity_checks=False)
    print("Experiment 2:")
    predictions = run_experiment(data, features)
    assert predictions["time"].equals(part1["time"]), "test rows differ from Part 1"
    for name in MODELS + ["majority"]:
        predictions[f"pred_{name}"] = part1[f"pred_{name}"].to_numpy()
    for name in MODELS:
        predictions[f"part1_p_{name}"] = part1[f"score_{name}"].to_numpy()

    wins = {}       # (variant, model) -> (all folds, recent folds)

    # ------------------------------------------------------------- Variant A
    section("VARIANT A - trained on big moves only, tested on ALL test rows")
    for name in MODELS:
        table = per_fold_table(predictions, variant_a_row, name)
        print(f"\nVariant A, {name}, per fold:")
        print(table.round(4).to_string())
        wins[("A", name)] = count_wins(table, "accuracy", "majority_accuracy")
    pooled = pd.DataFrame({name: variant_a_row(predictions, name) for name in MODELS}).T
    pooled.index.name = "model"
    print("\nVariant A, pooled over all 12 folds:")
    print(pooled.round(4).to_string())
    recent = predictions[predictions["fold"] >= RECENT_FOLD]
    pooled_recent = pd.DataFrame({name: variant_a_row(recent, name) for name in MODELS}).T
    pooled_recent.index.name = "model"
    print("\nVariant A, pooled over the 6 folds from 2024-01:")
    print(pooled_recent.round(4).to_string())
    print("\nVariant A, folds won vs the majority baseline (accuracy on all test rows):")
    for name in MODELS:
        print(f"  {name}: {wins[('A', name)][0]} of 12; from 2024-01: {wins[('A', name)][1]} of 6")

    # ------------------------------------------------------------- Variant B
    section("VARIANT B - three classes, only predicted big moves are traded")
    wins_alt = {}
    for name in MODELS:
        table = per_fold_table(predictions, variant_b_row, name)
        print(f"\nVariant B, {name}, per fold:")
        print(table.round(4).to_string())
        wins[("B", name)] = count_wins(table, "directional_accuracy", "majority_same_rows")
        wins_alt[name] = count_wins(table, "directional_accuracy", "majority_all_rows")
    pooled = pd.DataFrame({name: variant_b_row(predictions, name) for name in MODELS}).T
    pooled.index.name = "model"
    print("\nVariant B, pooled over all 12 folds:")
    print(pooled.round(4).to_string())
    pooled_recent = pd.DataFrame({name: variant_b_row(recent, name) for name in MODELS}).T
    pooled_recent.index.name = "model"
    print("\nVariant B, pooled over the 6 folds from 2024-01:")
    print(pooled_recent.round(4).to_string())
    print("\nVariant B, folds won vs the majority baseline:")
    for name in MODELS:
        print(f"  {name}: on the same traded rows (used for the pass rule): "
              f"{wins[('B', name)][0]} of 12; from 2024-01: {wins[('B', name)][1]} of 6")
        print(f"  {name}: vs the Part 1 majority number (all rows of the fold): "
              f"{wins_alt[name][0]} of 12; from 2024-01: {wins_alt[name][1]} of 6")
    print("\nVariant B, predicted classes (share of test rows):")
    for name in MODELS:
        counts = predictions[f"B_class_{name}"].value_counts(normalize=True)
        print(f"  {name}: small {counts.get(SMALL, 0):.4f}, big up {counts.get(BIG_UP, 0):.4f}, "
              f"big down {counts.get(BIG_DOWN, 0):.4f}")

    # ------------------------------------------------------- shuffled labels
    section("SHUFFLED-LABEL SANITY CHECK (gradient boosting, seed 42)")
    shuffled_a = accuracy_score(predictions["y"], predictions["A_shuffled_pred"])
    print("Variant A with shuffled training labels:")
    print(f"  accuracy on all test rows: {shuffled_a:.4f}   "
          f"(share predicted up: {predictions['A_shuffled_pred'].mean():.4f}; "
          f"share of y == 1: {predictions['y'].mean():.4f})")
    direction = direction_of_class(predictions["B_shuffled_class"])
    traded = predictions[direction != 0]
    print("Variant B with shuffled training labels:")
    print(f"  traded rows: {len(traded)} of {len(predictions)} ({len(traded) / len(predictions):.4f})")
    if len(traded) > 0:
        predicted_up = (direction[direction != 0] == 1).astype(int)
        print(f"  directional accuracy on traded rows: {accuracy_score(traded['y'], predicted_up):.4f}")
        print(f"  bps per trade on traded rows: {bps_per_trade(predicted_up, traded['future_ret']):.4f}")
    print(f"  3-class accuracy: {accuracy_score(predictions['class3'], predictions['B_shuffled_class']):.4f}   "
          f"(share of 'small' in test: {(predictions['class3'] == SMALL).mean():.4f})")

    # --------------------------------------------------------------- backtest
    section("BACKTEST WITH COSTS (same rules and costs as Part 2, 0.01 lot)")
    candles = pd.read_csv(CANDLES_FILE, parse_dates=["time"])
    costs = load_costs(candles)
    print(f"Spread {costs['spread_usd']:.2f} USD per trade (x3 in server hours 23, 0, 1), "
          f"slippage {costs['slippage_usd']:.2f} USD, swap long {costs['swap_long_usd']:.3f} / "
          f"short {costs['swap_short_usd']:.3f} USD per night, commission 0.")

    # One signal column per strategy: +1 long, -1 short, 0 no trade.
    signals = pd.DataFrame({"time": predictions["time"]})
    for name in MODELS:
        signals[f"part1_{name}"] = np.where(predictions[f"part1_p_{name}"] > 0.5, 1, -1)
        signals[f"A_{name}"] = np.where(predictions[f"A_p_{name}"] > 0.5, 1, -1)
        signals[f"B_{name}"] = direction_of_class(predictions[f"B_class_{name}"])
    signals["always_long"] = 1
    merged = candles.merge(signals, on="time", how="left")   # NaN = no prediction

    order = ["part1_logistic", "part1_gradient_boosting", "A_logistic", "A_gradient_boosting",
             "B_logistic", "B_gradient_boosting", "always_long"]
    all_trades = {}
    summary = []
    for name in order:
        trades = simulate(merged, merged[name].to_numpy(), lambda s: int(s), costs)
        all_trades[name] = trades
        row = summarize(name, trades)
        if len(trades) > 0:
            row.update(noise_check(trades, costs))
        summary.append(row)
    table = pd.DataFrame(summary).set_index("strategy")
    first = ["trades", "win_rate_gross", "win_rate_net", "gross_usd", "spread_cost", "slippage_cost",
             "swap_cost", "net_usd", "net_bps_per_trade", "max_drawdown_usd"]
    print("\nSummary (USD for a 0.01 lot; costs are positive numbers):")
    print(table[first].round(4).to_string())
    print(f"\nNoise check: {RANDOM_RUNS} random-direction runs on each strategy's own trade schedule:")
    print(table[["trades", "gross_usd", "random_gross_mean", "random_gross_std", "random_gross_95th",
                 "share_random_at_least_as_good", "share_random_net_above_0"]].round(4).to_string())

    print("\nNet USD per year (by exit date):")
    per_year = pd.DataFrame(
        {name: trades.groupby(trades["exit_time"].dt.year)["net"].sum() for name, trades in all_trades.items()}
    )
    per_year.index.name = "year"
    print(per_year.round(2).to_string())
    print("\nTrades per year:")
    per_year = pd.DataFrame(
        {name: trades.groupby(trades["exit_time"].dt.year)["net"].size() for name, trades in all_trades.items()}
    )
    per_year.index.name = "year"
    print(per_year.to_string())

    # -------------------------------------------------------------- pass rule
    section("PASS RULE")
    print("All three must be true: >= 9 of 12 folds won vs majority, >= 4 of 6 folds from 2024-01,")
    print("and gross backtest better than 95% of random runs (share at least as good < 5%).\n")
    verdicts = []
    for variant in ["A", "B"]:
        for name in MODELS:
            all_folds, recent_folds = wins[(variant, name)]
            share = table.loc[f"{variant}_{name}", "share_random_at_least_as_good"]
            rule1 = all_folds >= 9
            rule2 = recent_folds >= 4
            rule3 = bool(share < 0.05)
            verdicts.append(
                {
                    "variant": variant,
                    "model": name,
                    "folds_won_of_12": all_folds,
                    "rule1_ge_9": rule1,
                    "folds_won_2024_of_6": recent_folds,
                    "rule2_ge_4": rule2,
                    "share_random_as_good": round(float(share), 4),
                    "rule3_lt_5pct": rule3,
                    "result": "IMPROVEMENT" if (rule1 and rule2 and rule3) else "no improvement",
                }
            )
    print(pd.DataFrame(verdicts).to_string(index=False))

    # ------------------------------------------------------------ save + chart
    keep = ["time", "fold", "y", "future_ret", "big", "class3"] + [
        c for c in predictions.columns if c.startswith(("A_p_", "B_class_"))
    ]
    predictions[keep].to_csv(DATA_DIR / "exp2_predictions.csv", index=False)
    print("\nSaved:", DATA_DIR / "exp2_predictions.csv")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=120, sharex=True, sharey=True)
    for ax, name in zip(axes.flat, order[:6]):
        trades = all_trades[name]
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
    fig.suptitle("Experiment 2: backtest equity curves (Part 1 target vs big-move variants A and B)",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(DATA_DIR / "backtest_equity_exp2.png")
    plt.close(fig)
    print("Saved:", DATA_DIR / "backtest_equity_exp2.png")


if __name__ == "__main__":
    main()

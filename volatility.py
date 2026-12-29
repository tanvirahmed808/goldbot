"""PART 5 - predict VOLATILITY instead of direction (a regression problem).

Same 12 walk-forward folds (6-month test blocks from 2021-01-01, expanding
window) and the same 4-row purge as before. Nothing is tuned. No MT5.

TARGET (fixed)
    future_range = (highest high of candles t+1..t+4
                    - lowest low of candles t+1..t+4) / close[t]
    y = log(future_range)

FEATURES (31): the 27 price/time features (features.py) + the 4 calendar
features from Part 4 (with the summer-time clock correction). Every feature
uses only information known at the close of candle t.

NAIVE BASELINES (each one is a prediction of y)
    persistence   log of the range of the last 4 candles (t-3..t) / close[t]
    rolling_mean  mean of the persistence value over the last 24 rows
    hour_mean     mean of y per server hour, from the fold's training rows only
    train_mean    one constant: the mean of y in the fold's training rows

MODELS (fixed settings)
    ridge              Pipeline(StandardScaler, Ridge(alpha=1.0))
    gradient_boosting  HistGradientBoostingRegressor(max_depth=3, max_iter=200,
                                                     learning_rate=0.05, random_state=42)

PASS RULE (fixed before running)
A model is useful only if it beats the BEST naive baseline of the fold on MAE
in at least 9 of 12 folds AND in at least 4 of the 6 folds from 2024-01.

IMPORTANT: predicting volatility says nothing about direction. It is not a
trading signal by itself.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from calendar_check import load_high_impact_times
from experiment3 import calendar_features
from features import build_features, feature_names

DATA_DIR = Path(__file__).resolve().parent / "data"
CLEAN_FILE = DATA_DIR / "xauusd_h1_clean.csv"

HORIZON = 4
MAX_HOURS = 6
PURGE = 4
FIRST_TEST_START = pd.Timestamp("2021-01-01")
BLOCK_MONTHS = 6
RECENT_FOLD = 7        # fold 7 is the first test block from 2024-01
N_GROUPS = 5

MODELS = ["ridge", "gradient_boosting"]
BASELINES = ["persistence", "rolling_mean", "hour_mean", "train_mean"]
ORDER = MODELS + BASELINES

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)


def section(title):
    print(f"\n{'=' * 96}\n{title}\n{'=' * 96}")


def make_models():
    """Fresh, unfitted models with the fixed settings."""
    return {
        "ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "gradient_boosting": HistGradientBoostingRegressor(
            max_depth=3, max_iter=200, learning_rate=0.05, random_state=42
        ),
    }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def future_high_low(candles):
    """Highest high and lowest low of candles t+1..t+4 (NaN if one is missing)."""
    # shift(-k) brings the value from k candles LATER onto the current row.
    highs = pd.concat([candles["high"].shift(-k) for k in range(1, HORIZON + 1)], axis=1)
    lows = pd.concat([candles["low"].shift(-k) for k in range(1, HORIZON + 1)], axis=1)
    return highs.max(axis=1, skipna=False), lows.min(axis=1, skipna=False)


def build_dataset(candles, events):
    """Return (data, feature names). One row per usable candle."""
    data = build_features(candles)                     # time + 27 features
    price_features = feature_names(data)
    cal = calendar_features(candles["time"], events)   # time + 4 calendar features
    cal_features = [c for c in cal.columns if c != "time"]
    for name in cal_features:
        data[name] = cal[name].to_numpy()
    features = price_features + cal_features

    close = candles["close"]

    # --- Target: range of the NEXT 4 candles (t+1..t+4) -----------------------
    future_high, future_low = future_high_low(candles)
    data["future_range_usd"] = future_high - future_low
    future_range = data["future_range_usd"] / close
    data["y"] = np.log(future_range.where(future_range > 0))   # NaN if the range is 0

    # --- Baseline 1: range of the LAST 4 candles (t-3..t), known at candle t --
    past_range = (candles["high"].rolling(HORIZON).max() - candles["low"].rolling(HORIZON).min()) / close
    data["persistence"] = np.log(past_range.where(past_range > 0))
    # --- Baseline 2: mean of the persistence value over the last 24 rows ------
    data["rolling_mean"] = data["persistence"].rolling(24).mean()

    hours_ahead = (candles["time"].shift(-HORIZON) - candles["time"]).dt.total_seconds() / 3600

    no_future = future_high.isna()
    crosses_gap = hours_ahead > MAX_HOURS
    warm_up = data[features + ["persistence", "rolling_mean"]].isna().any(axis=1)
    zero_range = ~no_future & (future_range <= 0)

    print("Candles read:", len(data))
    print("Rows dropped:")
    print("  no 4 future candles:               ", int(no_future.sum()))
    print("  horizon longer than 6 hours:       ", int(crosses_gap.sum()))
    print("  warm-up (NaN features or baselines):", int(warm_up.sum()))
    print("  future range is exactly zero:      ", int(zero_range.sum()))

    keep = ~no_future & ~crosses_gap & ~warm_up & ~zero_range
    data = data[keep].reset_index(drop=True)
    return data, features


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def spearman(a, b):
    """Spearman rank correlation = ordinary correlation of the ranks."""
    a = pd.Series(np.asarray(a))
    b = pd.Series(np.asarray(b))
    if a.nunique() < 2 or b.nunique() < 2:
        return np.nan          # a constant prediction has no ranking
    return a.rank().corr(b.rank())


def score(y, prediction, train_mean_prediction):
    """MAE, RMSE, out-of-sample R2 (vs the training mean) and Spearman."""
    y = np.asarray(y)
    prediction = np.asarray(prediction)
    error = y - prediction
    reference = y - np.asarray(train_mean_prediction)
    return {
        "mae": np.abs(error).mean(),
        "rmse": np.sqrt((error ** 2).mean()),
        "r2": 1 - (error ** 2).sum() / (reference ** 2).sum(),
        "spearman": spearman(y, prediction),
    }


def bucket_table(predictions, names, value_column):
    """Mean realised value per predicted-volatility group (1 = lowest, 5 = highest).

    The 5 equal groups are formed inside each fold, then pooled.
    """
    rows = {}
    for name in names:
        # rank(method="first") breaks ties, so the 5 groups are always equal in size.
        group = predictions.groupby("fold")[name].transform(
            lambda p: pd.qcut(p.rank(method="first"), N_GROUPS, labels=False) + 1
        )
        means = predictions.groupby(group)[value_column].mean()
        row = {f"group_{g}": means.loc[g] for g in range(1, N_GROUPS + 1)}
        row["group5_div_group1"] = means.loc[N_GROUPS] / means.loc[1]
        row["rises_every_step"] = bool(means.is_monotonic_increasing)
        rows[name] = row
    table = pd.DataFrame(rows).T
    table.index.name = "predictor"
    return table


# ---------------------------------------------------------------------------
# Self-checks against look-ahead
# ---------------------------------------------------------------------------
def self_checks(candles, events, data, features):
    """Two direct tests that no future information is used where it must not be."""
    rng = np.random.default_rng(0)
    position = pd.Series(range(len(candles)), index=candles["time"])

    # 1. Target: recompute y for 1000 random rows straight from candles t+1..t+4.
    sample = data.sample(1000, random_state=0)
    worst = 0.0
    for _, row in sample.iterrows():
        t = position[row["time"]]
        window = candles.iloc[t + 1 : t + HORIZON + 1]
        expected = np.log((window["high"].max() - window["low"].min()) / candles["close"].iloc[t])
        worst = max(worst, abs(expected - row["y"]))
    print(f"Target check: y recomputed from candles t+1..t+4 for 1000 random rows, "
          f"largest difference {worst:.2e}")

    # 2. Features: cut the candle file off right after candle t and rebuild the
    #    features. If any feature used a later candle, its value would change.
    price_features = [f for f in features if not f.startswith("cal_")]
    check_columns = price_features + ["persistence", "rolling_mean"]
    worst = 0.0
    rows = data.iloc[rng.choice(len(data), size=25, replace=False)]
    for _, row in rows.iterrows():
        t = position[row["time"]]
        truncated = candles.iloc[: t + 1]
        rebuilt = build_features(truncated).iloc[-1]
        past_range = (truncated["high"].rolling(HORIZON).max() - truncated["low"].rolling(HORIZON).min()) / truncated["close"]
        log_past = np.log(past_range)
        rebuilt_values = [rebuilt[f] for f in price_features] + [log_past.iloc[-1], log_past.rolling(24).mean().iloc[-1]]
        difference = np.abs(np.array(rebuilt_values, dtype=float) - row[check_columns].to_numpy(dtype=float)).max()
        worst = max(worst, difference)
    print(f"Feature check: 27 price features + 2 baselines rebuilt from candles up to t only, "
          f"for 25 random rows, largest difference {worst:.2e}")
    print("Calendar features use the published SCHEDULE of future events on purpose "
          "(event times only, no actual or forecast values).")


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def run_walk_forward(data, features):
    starts = pd.date_range(FIRST_TEST_START, data["time"].iloc[-1], freq=f"{BLOCK_MONTHS}MS")
    shuffle_rng = np.random.default_rng(42)
    rows = []
    frames = []
    last_fold = None

    for fold, start in enumerate(starts, start=1):
        end = start + pd.DateOffset(months=BLOCK_MONTHS)
        train = data[data["time"] < start].iloc[:-PURGE]      # purge the last 4 rows
        test = data[(data["time"] >= start) & (data["time"] < end)]

        train_mean = train["y"].mean()
        hour_means = train.groupby(train["time"].dt.hour)["y"].mean()

        def baseline_predictions(rows_):
            return {
                "persistence": rows_["persistence"].to_numpy(),
                "rolling_mean": rows_["rolling_mean"].to_numpy(),
                # An hour that never occurs in training falls back to the training mean.
                "hour_mean": rows_["time"].dt.hour.map(hour_means).fillna(train_mean).to_numpy(),
                "train_mean": np.full(len(rows_), train_mean),
            }

        train_pred = baseline_predictions(train)
        test_pred = baseline_predictions(test)

        fitted = {}
        for name, model in make_models().items():
            model.fit(train[features], train["y"])
            fitted[name] = model
            train_pred[name] = model.predict(train[features])
            test_pred[name] = model.predict(test[features])
        last_fold = (fitted, test, start)

        # Shuffled-target sanity check: gradient boosting trained on shuffled y.
        shuffled = make_models()["gradient_boosting"]
        shuffled.fit(train[features], shuffle_rng.permutation(train["y"].to_numpy()))
        test_pred["shuffled_gradient_boosting"] = shuffled.predict(test[features])

        frame = pd.DataFrame(
            {
                "time": test["time"].to_numpy(),
                "fold": fold,
                "y": test["y"].to_numpy(),
                "future_range_usd": test["future_range_usd"].to_numpy(),
                "future_range_bps": np.exp(test["y"].to_numpy()) * 10000,
            }
        )
        for name in ORDER + ["shuffled_gradient_boosting"]:
            frame[name] = test_pred[name]
        frames.append(frame)

        for name in ORDER:
            row = {"fold": fold, "test_start": start.date(), "n_train": len(train), "n_test": len(test), "model": name}
            row["train_mae"] = np.abs(train["y"].to_numpy() - train_pred[name]).mean()
            row.update(score(test["y"], test_pred[name], test_pred["train_mean"]))
            rows.append(row)

    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True), last_fold


def main():
    candles = pd.read_csv(CLEAN_FILE, parse_dates=["time"])
    events = load_high_impact_times().to_numpy()

    section("DATASET")
    data, features = build_dataset(candles, events)
    print("\nFeatures:", len(features), "(27 price/time + 4 calendar)")
    print("Rows:", len(data))
    print("Date range:", data["time"].iloc[0], "to", data["time"].iloc[-1])
    part1_times = pd.read_csv(DATA_DIR / "dataset.csv", usecols=["time"], parse_dates=["time"])["time"]
    print("Same rows as the Part 1 dataset:", bool(data["time"].equals(part1_times)))

    section("TARGET  y = log(future_range),  future_range = range of candles t+1..t+4 / close[t]")
    print(f"y: mean {data['y'].mean():.4f}, std {data['y'].std():.4f}")
    bps = np.exp(data["y"]) * 10000
    print(f"future_range in basis points of the close: mean {bps.mean():.1f}, median {bps.median():.1f}")
    print(f"future range in USD: mean {data['future_range_usd'].mean():.2f}, median {data['future_range_usd'].median():.2f}")
    print("\nTarget per year:")
    per_year = data.groupby(data["time"].dt.year).agg(
        rows=("y", "size"),
        y_mean=("y", "mean"),
        y_std=("y", "std"),
        y_p10=("y", lambda s: s.quantile(0.10)),
        y_median=("y", "median"),
        y_p90=("y", lambda s: s.quantile(0.90)),
        range_usd_median=("future_range_usd", "median"),
        range_usd_mean=("future_range_usd", "mean"),
    )
    per_year["range_bps_median"] = bps.groupby(data["time"].dt.year).median()
    per_year.index.name = "year"
    print(per_year.round(4).to_string())

    section("SELF-CHECKS AGAINST LOOK-AHEAD")
    self_checks(candles, events, data, features)

    section("WALK-FORWARD")
    results, predictions, last_fold = run_walk_forward(data, features)
    folds = results[results["model"] == "train_mean"][["fold", "test_start", "n_train", "n_test"]]
    print(folds.to_string(index=False))

    for metric, decimals in [("mae", 4), ("rmse", 4), ("r2", 4), ("spearman", 4), ("train_mae", 4)]:
        print(f"\nPer fold: {metric}")
        print(results.pivot(index="fold", columns="model", values=metric)[ORDER].round(decimals).to_string())

    # ------------------------------------------------------------------ pooled
    def pooled_table(rows_, result_rows):
        table = []
        for name in ORDER:
            row = {"model": name, "n_test": len(rows_)}
            row.update(score(rows_["y"], rows_[name], rows_["train_mean"]))
            row["mean_fold_spearman"] = result_rows.loc[result_rows["model"] == name, "spearman"].mean()
            row["mean_train_mae"] = result_rows.loc[result_rows["model"] == name, "train_mae"].mean()
            row["mean_test_mae"] = result_rows.loc[result_rows["model"] == name, "mae"].mean()
            table.append(row)
        return pd.DataFrame(table).set_index("model")

    section("POOLED RESULTS (all test predictions together)")
    pooled = pooled_table(predictions, results)
    print("All 12 folds:")
    print(pooled.round(4).to_string())
    recent_predictions = predictions[predictions["fold"] >= RECENT_FOLD]
    recent_results = results[results["fold"] >= RECENT_FOLD]
    print("\nThe 6 folds from 2024-01:")
    print(pooled_table(recent_predictions, recent_results).round(4).to_string())
    print("\nMAE is in log units: an MAE of m means the prediction is typically off by a factor of exp(m).")
    print(pooled["mae"].apply(np.exp).round(3).rename("typical_error_factor").to_string())

    # ------------------------------------------------------- folds won on MAE
    section("FOLDS WHERE A MODEL BEATS THE BEST BASELINE OF THAT FOLD (MAE)")
    mae = results.pivot(index="fold", columns="model", values="mae")
    best = pd.DataFrame(
        {"best_baseline": mae[BASELINES].idxmin(axis=1), "best_baseline_mae": mae[BASELINES].min(axis=1)}
    )
    for name in MODELS:
        best[f"{name}_mae"] = mae[name]
        best[f"{name}_wins"] = mae[name] < best["best_baseline_mae"]
        best[f"{name}_mae_gain_pct"] = (1 - mae[name] / best["best_baseline_mae"]) * 100
    print(best.round(4).to_string())
    wins = {}
    for name in MODELS:
        won = best[f"{name}_wins"]
        wins[name] = (int(won.sum()), int(won[best.index >= RECENT_FOLD].sum()))
        print(f"  {name}: {wins[name][0]} of 12; from 2024-01: {wins[name][1]} of 6")
    best_pooled_baseline = pooled.loc[BASELINES, "mae"].idxmin()
    print(f"\nBest baseline on pooled MAE: {best_pooled_baseline}")
    print("Folds won by each model against each single baseline (MAE):")
    for name in MODELS:
        print(f"  {name}: " + ", ".join(f"{b} {int((mae[name] < mae[b]).sum())}/12" for b in BASELINES))

    # ---------------------------------------------------------------- buckets
    section("BUCKET TABLE: realised future range by predicted-volatility group")
    print("Each fold's test predictions are split into 5 equal groups (1 = lowest predicted")
    print("volatility, 5 = highest), then pooled. A useful predictor rises clearly from 1 to 5.")
    print(f"The best baseline is {best_pooled_baseline}. train_mean is left out: a constant cannot rank.\n")
    bucket_names = MODELS + [b for b in BASELINES if b != "train_mean"]
    print("Mean realised future range in USD:")
    print(bucket_table(predictions, bucket_names, "future_range_usd").round(3).to_string())
    print("\nMean realised future range in basis points of the close (removes the price-level effect):")
    print(bucket_table(predictions, bucket_names, "future_range_bps").round(2).to_string())
    print(f"\nRows per group: about {len(predictions) // N_GROUPS}")

    # ------------------------------------------------- permutation importance
    section("PERMUTATION IMPORTANCE on the last fold's test block (rise in MAE when a feature is scrambled)")
    fitted, test, start = last_fold
    for name in MODELS:
        importance = permutation_importance(
            fitted[name], test[features], test["y"],
            scoring="neg_mean_absolute_error", n_repeats=10, random_state=42,
        )
        table = pd.DataFrame(
            {"mae_increase": importance.importances_mean, "std": importance.importances_std}, index=features
        ).sort_values("mae_increase", ascending=False)
        print(f"\n{name}, test from {start.date()}, top 10:")
        print(table.head(10).round(4).to_string())

    # ------------------------------------------------------- shuffled targets
    section("SHUFFLED-TARGET SANITY CHECK (gradient boosting, seed 42)")
    rows = []
    for fold, group in predictions.groupby("fold"):
        row = {"fold": fold}
        row.update(score(group["y"], group["shuffled_gradient_boosting"], group["train_mean"]))
        rows.append(row)
    print(pd.DataFrame(rows).set_index("fold").round(4).to_string())
    shuffled = score(predictions["y"], predictions["shuffled_gradient_boosting"], predictions["train_mean"])
    print(f"Pooled: MAE {shuffled['mae']:.4f}, R2 {shuffled['r2']:.4f}, Spearman {shuffled['spearman']:.4f}")
    print("Expected: R2 about 0 or negative.")

    # -------------------------------------------------------------- pass rule
    section("PASS RULE")
    print("Useful only if the model beats the best naive baseline of the fold on MAE in")
    print(">= 9 of 12 folds AND in >= 4 of the 6 folds from 2024-01.\n")
    verdicts = []
    for name in MODELS:
        rule1, rule2 = wins[name][0] >= 9, wins[name][1] >= 4
        verdicts.append(
            {
                "model": name,
                "folds_won_of_12": wins[name][0],
                "rule1_ge_9": rule1,
                "folds_won_2024_of_6": wins[name][1],
                "rule2_ge_4": rule2,
                "pooled_mae": round(pooled.loc[name, "mae"], 4),
                "best_baseline_pooled_mae": round(pooled.loc[best_pooled_baseline, "mae"], 4),
                "pooled_r2": round(pooled.loc[name, "r2"], 4),
                "result": "USEFUL" if (rule1 and rule2) else "no improvement over naive",
            }
        )
    print(pd.DataFrame(verdicts).to_string(index=False))
    highest_r2 = pooled["r2"].max()
    print(f"\nHighest pooled R2: {highest_r2:.4f} "
          f"({'ABOVE 0.7: treat as leakage until proven otherwise' if highest_r2 > 0.7 else 'below the 0.7 leakage alarm'})")

    # ------------------------------------------------------------ save + chart
    out = predictions[["time", "fold", "y", "future_range_usd"] + ORDER]
    out.to_csv(DATA_DIR / "oos_vol_predictions.csv", index=False)
    print("\nSaved:", DATA_DIR / "oos_vol_predictions.csv", f"({len(out)} rows)")

    # Models in colour, baselines in grey with different dashes.
    styles = {
        "ridge": {"color": "#2a6fb0", "linestyle": "-", "marker": "o"},
        "gradient_boosting": {"color": "#d9730d", "linestyle": "-", "marker": "s"},
        "persistence": {"color": "#555555", "linestyle": "--", "marker": None},
        "rolling_mean": {"color": "#555555", "linestyle": ":", "marker": None},
        "hour_mean": {"color": "#9a9a9a", "linestyle": "-.", "marker": None},
        "train_mean": {"color": "#9a9a9a", "linestyle": (0, (6, 2)), "marker": None},
    }
    labels = [str(d) for d in folds["test_start"]]
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=120)
    for name in ORDER:
        ax.plot(labels, mae[name].to_numpy(), label=name, linewidth=2, markersize=6, **styles[name])
    ax.set_ylim(bottom=0)
    ax.set_title("Walk-forward MAE per 6-month test block: log of the next-4-candle range (lower is better)", loc="left")
    ax.set_xlabel("Test block start")
    ax.set_ylabel("MAE (log units)")
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    fig.savefig(DATA_DIR / "vol_walk_forward.png")
    plt.close(fig)
    print("Saved:", DATA_DIR / "vol_walk_forward.png")


if __name__ == "__main__":
    main()

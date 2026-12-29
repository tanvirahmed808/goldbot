"""EXPERIMENT - do calendar "news sentiment" features help the DIRECTION model?

Offline research only. No MT5 connection, no orders, the bot is not touched,
no existing file is changed. New files only:
  data/dataset_news.csv             dataset.csv + the seven news features
  data/oos_predictions_news.csv     out-of-sample predictions, 27 + 7 features
  data/oos_predictions_news_cal.csv out-of-sample predictions, 27 + 4 + 7 features
  data/news_experiment_output.txt   everything this script prints
  data/news_experiment_results.json the main numbers, for the report

Usage:
    python experiment_news.py                      the real experiment (run ONCE)
    python experiment_news.py --dry-run --out-dir <folder>
        pipeline test: the seven news columns are replaced by random numbers
        and all outputs go to <folder>. Used to debug this script without
        looking at the real news result.

EVERYTHING BELOW WAS FIXED BEFORE THE REAL RUN

Features: the seven news features of features_news.py (see its docstring).

Protocol: exactly Experiment 3 (REPORT_PART4.md) - the existing functions are
imported, not copied: same dataset rows (data/dataset.csv), same label
(close 4 candles ahead higher than now), same 12 expanding walk-forward folds
with a 4-row purge, same two models with the same settings, same backtest and
cost model, same 1,000 random-direction runs.

Runs:
  base27     the 27 price/time features (this is the bot's direction model)
  news34     27 + 7 news features                      <- PRIMARY COMPARISON
  cal31      27 + 4 calendar features of Experiment 3 (data/dataset_cal.csv)
  calnews38  27 + 4 + 7                                 <- secondary comparison
  placebo    27 + 7 columns of pure random numbers, 5 different seeds.
             A yardstick only: how much do the numbers move when seven
             meaningless columns are added?
base27 and cal31 are first checked against the saved Experiment 3 predictions
and the numbers printed in REPORT_PART4.md.

DECISION RULE
The news features count as "helping" only if ALL three are true:
  1. out-of-sample accuracy (all 12 folds pooled) is higher than the baseline
     by more than 2 standard errors of the difference;
  2. accuracy is higher than the baseline in a majority of folds (7 of 12);
  3. the net backtest result is not worse than the baseline's.
Otherwise: "no evidence that these news features help direction".
The rule is applied to the PRIMARY comparison (base27 vs news34) with the
logistic regression, because that is the model the bot uses. The same three
checks are also printed for gradient boosting and for cal31 vs calnews38.

Standard error used in rule 1: a paired block bootstrap. For every test row
d = (new model right) - (baseline right). Neighbouring rows are not
independent (their 4-candle targets overlap), so whole calendar WEEKS are
resampled with replacement, 2,000 times, seed 42. The naive row-level
standard error and the standard error over the 12 folds are printed too.

Alarm: a pooled accuracy above 56% or a profitable net backtest is treated as
a probable bug or leak, not as a success.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from backtest import CANDLES_FILE, load_costs, simulate, summarize
from baseline import PURGE, load_dataset, make_models
from experiment2 import noise_check
from features_news import NEWS_FEATURES, RELEASE_IMPORTANCE, build_releases, load_inputs, news_features
from walk_forward import (
    BLOCK_MONTHS,
    FIRST_TEST_START,
    MODELS,
    folds_won,
    print_report,
    run_walk_forward,
    save_predictions,
)
from walk_forward_x import comparison_table

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RECENT_FOLD = 7              # fold 7 is the first test block from 2024-01
BOOTSTRAP_RUNS = 2000
BOOTSTRAP_RUNS_AUC = 500
BOOTSTRAP_SEED = 42
PLACEBO_SEEDS = [0, 1, 2, 3, 4]
DRY_RUN_SEED = 12345
FIRST_MONDAY = pd.Timestamp("2018-01-01")       # a Monday; weeks are counted from here
LOOK_AHEAD_CUTS = ["2019-06-05 16:00", "2021-03-10 17:00", "2022-11-10 16:00",
                   "2024-08-02 16:00", "2026-07-15 10:00"]

# Numbers printed in REPORT_PART4.md (raw output of experiment3.py).
REPORTED = {
    "base27": {
        "logistic": {"accuracy": 0.5131, "balanced_accuracy": 0.5087, "auc": 0.5067, "bps_per_trade": 0.3158,
                     "folds_won": 7, "recent_accuracy": 0.5107, "recent_folds_won": 1,
                     "trades": 8542, "gross_usd": 1404.54, "net_usd": -835.128},
        "gradient_boosting": {"accuracy": 0.5053, "balanced_accuracy": 0.5019, "auc": 0.5062, "bps_per_trade": -0.3211,
                              "folds_won": 5, "recent_accuracy": 0.5145, "recent_folds_won": 1,
                              "trades": 8542, "gross_usd": -71.42, "net_usd": -2305.408},
    },
    "cal31": {
        "logistic": {"accuracy": 0.5137, "balanced_accuracy": 0.5096, "auc": 0.5079, "bps_per_trade": 0.5014,
                     "folds_won": 7, "recent_accuracy": 0.5145, "recent_folds_won": 1,
                     "trades": 8542, "gross_usd": 1640.04, "net_usd": -600.668},
        "gradient_boosting": {"accuracy": 0.5083, "balanced_accuracy": 0.5048, "auc": 0.5088, "bps_per_trade": -0.0550,
                              "folds_won": 5, "recent_accuracy": 0.5188, "recent_folds_won": 1,
                              "trades": 8542, "gross_usd": -401.52, "net_usd": -2637.668},
    },
}
REPORTED_MAJORITY = {"accuracy": 0.5111, "recent_accuracy": 0.5272}
SAVED_PREDICTIONS = {"base27": "oos_predictions.csv", "cal31": "oos_predictions_cal.csv"}

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)


class Tee:
    """Print to the screen and to a file at the same time."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        if "\n" in text:
            self.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def file_hashes():
    """SHA-256 of the existing project files this experiment must not change."""
    files = [f for f in sorted(DATA_DIR.iterdir())
             if f.is_file() and "news" not in f.name and f.suffix != ".db"]
    files += sorted((PROJECT_DIR / "models").glob("*"))
    files += sorted(PROJECT_DIR.glob("REPORT_PART*.md"))
    files += [PROJECT_DIR / name for name in ("backtest.py", "baseline.py", "calendar_check.py", "experiment2.py",
                                              "walk_forward.py", "walk_forward_x.py")]
    return {str(f.relative_to(PROJECT_DIR)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files if f.is_file()}


# ---------------------------------------------------------------------------
# Checks and coverage
# ---------------------------------------------------------------------------
def look_ahead_check(calendar, candles, full):
    """Recompute the features with everything after a cut-off removed.

    Rows whose candle had closed by the cut-off must come out exactly the same.
    """
    hour = pd.Timedelta(hours=1)
    rows = []
    for cut in LOOK_AHEAD_CUTS:
        cut = pd.Timestamp(cut)
        past_calendar = calendar[calendar["server_time"] < cut]
        past_candles = candles[candles["time"] + hour <= cut].reset_index(drop=True)
        again = news_features(past_candles["time"], past_calendar, past_candles)
        before = full.iloc[: len(again)].reset_index(drop=True)
        assert before["time"].equals(again["time"]), "candle rows differ"
        worst = max(float(np.abs(before[name].to_numpy() - again[name].to_numpy()).max()) for name in NEWS_FEATURES)
        rows.append({"cut_off": cut, "closed_candles_compared": len(again), "largest_difference": worst})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    assert (table["largest_difference"] == 0).all(), "LOOK-AHEAD: a closed row changed when the future was removed"
    print("OK: no closed row changes when later calendar rows and later candles are removed.")
    return table


def coverage_report(calendar, candles, data, first_test_time, results):
    releases = build_releases(calendar, candles)
    last_candle_close = candles["time"].iloc[-1] + pd.Timedelta(hours=1)
    ranked = calendar[calendar["importance"].isin(RELEASE_IMPORTANCE)]
    past = ranked[ranked["server_time"] < last_candle_close]
    past_releases = releases[releases["server_time"] < last_candle_close]

    print(f"Calendar rows: {len(calendar)}; HIGH or MODERATE: {len(ranked)}; of those before the last candle close: {len(past)}")
    print(f"Releases (HIGH or MODERATE, actual AND forecast present): {len(releases)} "
          f"({len(releases) / len(ranked):.1%} of the HIGH/MODERATE rows), {releases['event_id'].nunique()} different events")
    by_importance = pd.DataFrame({
        "rows": ranked["importance"].value_counts(),
        "with_actual": ranked[ranked["actual"].notna()]["importance"].value_counts(),
        "with_actual_and_forecast": releases["importance"].value_counts(),
    })
    by_importance["share_usable"] = by_importance["with_actual_and_forecast"] / by_importance["rows"]
    print(by_importance.round(4).to_string())
    counts = {
        "releases": len(releases),
        "releases_after_last_candle": int(len(releases) - len(past_releases)),
        "with_z": int(releases["z"].notna().sum()),
        "z_clipped_at_5": int((releases["z"].abs() >= 5).sum()),
        "with_reaction_candle": int(releases["reaction"].notna().sum()),
        "with_z_and_reaction": int((releases["z"].notna() & releases["reaction"].notna()).sum()),
        "with_learned_sign": int((releases["g"] != 0).sum()),
        "used_by_signed_features": int(((releases["g"] != 0) & releases["z"].notna() & (releases["z"] != 0)).sum()),
    }
    print("\nReleases:")
    for key, value in counts.items():
        print(f"  {key}: {value}")
    print(f"  no z because fewer than 8 earlier releases: {int((releases['n_earlier'] < 8).sum())}; "
          f"no z because the earlier surprises have no spread: "
          f"{int(((releases['n_earlier'] >= 8) & releases['z'].isna()).sum())}")

    high = calendar[(calendar["importance"] == "HIGH") & (calendar["server_time"] < last_candle_close)]
    high_hours = high["server_time"].dt.floor("h").unique()
    news_candles = int(candles["time"].isin(high_hours).sum())
    print(f"\nHIGH-importance rows before the last candle close: {len(high)} in {len(high_hours)} different hours; "
          f"{news_candles} of those hours have a candle ({news_candles / len(candles):.2%} of all {len(candles)} candles)")

    per_year = pd.DataFrame({
        "high_moderate_rows": past.groupby(past["server_time"].dt.year).size(),
        "releases": releases.groupby(releases["server_time"].dt.year).size(),
        "with_z": releases[releases["z"].notna()].groupby(releases["server_time"].dt.year).size(),
        "with_sign": releases[releases["g"] != 0].groupby(releases["server_time"].dt.year).size(),
    }).fillna(0).astype(int)
    per_year["share_with_forecast"] = (per_year["releases"] / per_year["high_moderate_rows"]).round(3)
    per_year.index.name = "year"
    print("\nPer year (HIGH/MODERATE rows before the last candle, releases, releases with z, with a learned sign):")
    print(per_year.to_string())

    test_rows = data[data["time"] >= first_test_time]
    rows = []
    for name in NEWS_FEATURES:
        rows.append({
            "feature": name,
            "nonzero_all_rows": int((data[name].abs() > 1e-12).sum()),
            "share_all_rows": float((data[name].abs() > 1e-12).mean()),
            "nonzero_test_rows": int((test_rows[name].abs() > 1e-12).sum()),
            "share_test_rows": float((test_rows[name].abs() > 1e-12).mean()),
        })
    any_all = (data[NEWS_FEATURES].abs() > 1e-12).any(axis=1)
    any_test = (test_rows[NEWS_FEATURES].abs() > 1e-12).any(axis=1)
    rows.append({"feature": "any of the seven", "nonzero_all_rows": int(any_all.sum()), "share_all_rows": float(any_all.mean()),
                 "nonzero_test_rows": int(any_test.sum()), "share_test_rows": float(any_test.mean())})
    table = pd.DataFrame(rows).set_index("feature")
    print(f"\nDataset rows with a non-zero news feature (all {len(data)} rows; {len(test_rows)} out-of-sample rows):")
    print(table.round(4).to_string())
    print("\nNews features in the dataset, summary:")
    print(data[NEWS_FEATURES].describe().round(5).to_string())

    results["coverage"] = {
        "calendar_rows": int(len(calendar)), "high_moderate_rows": int(len(ranked)),
        "high_moderate_rows_before_last_candle": int(len(past)),
        "different_events": int(releases["event_id"].nunique()),
        **counts,
        "high_rows_past": int(len(high)), "high_hours": int(len(high_hours)), "news_candles": news_candles,
        "by_importance": by_importance.reset_index().to_dict(orient="records"),
        "per_year": per_year.reset_index().to_dict(orient="records"),
        "nonzero": table.reset_index().to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------
def week_number(times):
    return ((pd.to_datetime(times) - FIRST_MONDAY).dt.days // 7).to_numpy()


def bootstrap_indices(n_weeks, runs):
    return np.random.default_rng(BOOTSTRAP_SEED).integers(0, n_weeks, size=(runs, n_weeks))


def accuracy_difference(base, new, name):
    """Paired accuracy difference new - base for one model, with three standard errors."""
    assert base["time"].equals(new["time"]) and base["y"].equals(new["y"]), "test rows differ"
    y = base["y"].to_numpy()
    right_base = (base[f"pred_{name}"].to_numpy() == y).astype(float)
    right_new = (new[f"pred_{name}"].to_numpy() == y).astype(float)
    d = right_new - right_base
    n = len(d)

    weeks = pd.Series(d).groupby(week_number(base["time"]))
    sums, counts = weeks.sum().to_numpy(), weeks.size().to_numpy()
    index = bootstrap_indices(len(sums), BOOTSTRAP_RUNS)
    resampled = sums[index].sum(axis=1) / counts[index].sum(axis=1)

    per_fold = pd.Series(d).groupby(base["fold"].to_numpy()).mean()
    return {
        "accuracy_base": float(right_base.mean()),
        "accuracy_new": float(right_new.mean()),
        "difference": float(d.mean()),
        "se_week_bootstrap": float(resampled.std(ddof=1)),
        "ci95_low": float(np.percentile(resampled, 2.5)),
        "ci95_high": float(np.percentile(resampled, 97.5)),
        "se_rows_naive": float(d.std(ddof=1) / np.sqrt(n)),
        "se_folds": float(per_fold.std(ddof=1) / np.sqrt(len(per_fold))),
        "weeks": int(len(sums)),
        "rows_where_prediction_changed": int((base[f"pred_{name}"].to_numpy() != new[f"pred_{name}"].to_numpy()).sum()),
        "rows_gained": int((d > 0).sum()),
        "rows_lost": int((d < 0).sum()),
        "folds_improved": int((per_fold > 0).sum()),
        "recent_folds_improved": int((per_fold[per_fold.index >= RECENT_FOLD] > 0).sum()),
        "per_fold_difference": {int(k): float(v) for k, v in per_fold.items()},
    }


def auc_difference(base, new, name):
    """AUC difference new - base with a week block bootstrap standard error."""
    y = base["y"].to_numpy()
    score_base = base[f"score_{name}"].to_numpy()
    score_new = new[f"score_{name}"].to_numpy()
    week = week_number(base["time"])
    order = np.argsort(week, kind="stable")
    _, starts, sizes = np.unique(week[order], return_index=True, return_counts=True)
    blocks = [order[s:s + c] for s, c in zip(starts, sizes)]
    index = bootstrap_indices(len(blocks), BOOTSTRAP_RUNS_AUC)
    differences = []
    for chosen in index:
        rows = np.concatenate([blocks[i] for i in chosen])
        differences.append(roc_auc_score(y[rows], score_new[rows]) - roc_auc_score(y[rows], score_base[rows]))
    return {
        "auc_base": float(roc_auc_score(y, score_base)),
        "auc_new": float(roc_auc_score(y, score_new)),
        "difference": float(roc_auc_score(y, score_new) - roc_auc_score(y, score_base)),
        "se_week_bootstrap": float(np.std(differences, ddof=1)),
    }


def backtest(candles, costs, predictions):
    """Experiment 3 backtest for both models. Returns {model: (trades, summary row)}."""
    merged = candles.merge(
        pd.DataFrame({"time": predictions["time"], "p_logistic": predictions["score_logistic"],
                      "p_gradient_boosting": predictions["score_gradient_boosting"]}),
        on="time", how="left",
    )
    out = {}
    for name in MODELS:
        trades = simulate(merged, merged[f"p_{name}"].to_numpy(), lambda p: 1 if p > 0.5 else -1, costs)
        row = summarize(name, trades)
        row.update(noise_check(trades, costs))
        out[name] = (trades, row)
    return out


def net_difference(trades_base, trades_new):
    """Net P&L difference new - base on the same trade schedule, with a week bootstrap standard error."""
    assert trades_base["decision_time"].equals(trades_new["decision_time"]), "trade schedules differ"
    d = (trades_new["net"] - trades_base["net"]).to_numpy()
    sums = pd.Series(d).groupby(week_number(trades_base["decision_time"])).sum().to_numpy()
    index = bootstrap_indices(len(sums), BOOTSTRAP_RUNS)
    resampled = sums[index].sum(axis=1)
    return {
        "net_base": float(trades_base["net"].sum()),
        "net_new": float(trades_new["net"].sum()),
        "difference": float(d.sum()),
        "se_week_bootstrap": float(resampled.std(ddof=1)),
        "trades": int(len(d)),
        "trades_with_other_direction": int((trades_base["direction"].to_numpy() != trades_new["direction"].to_numpy()).sum()),
    }


def fold_splits(data):
    """The same train/test blocks as walk_forward.run_walk_forward."""
    starts = pd.date_range(FIRST_TEST_START, data["time"].iloc[-1], freq=f"{BLOCK_MONTHS}MS")
    for fold, start in enumerate(starts, start=1):
        end = start + pd.DateOffset(months=BLOCK_MONTHS)
        train = data[data["time"] < start].iloc[:-PURGE]
        test = data[(data["time"] >= start) & (data["time"] < end)]
        yield fold, start, train, test


def usefulness(data, features, predictions):
    """Logistic coefficients and permutation importance on every out-of-sample fold.

    The models are refitted exactly as in the walk-forward; the refit is checked
    against the walk-forward predictions before anything is measured.
    """
    coefficients, importance_rows = [], []
    for fold, start, train, test in fold_splits(data):
        official = predictions[predictions["fold"] == fold]
        for name, model in make_models(False).items():
            model.fit(train[features], train["y"])
            probability = model.predict_proba(test[features])[:, 1]
            assert np.allclose(probability, official[f"score_{name}"].to_numpy(), rtol=0, atol=1e-12), \
                f"refit differs from the walk-forward (fold {fold}, {name})"
            if name == "logistic":
                # Coefficients of the standardised features (comparable with each other).
                row = dict(zip(features, model.named_steps["model"].coef_[0]))
                row["fold"] = fold
                coefficients.append(row)
            scores = permutation_importance(model, test[features], test["y"], scoring=["accuracy", "roc_auc"],
                                            n_repeats=10, random_state=42)
            for position, feature in enumerate(features):
                importance_rows.append({
                    "fold": fold, "model": name, "feature": feature,
                    "accuracy_drop": scores["accuracy"].importances_mean[position],
                    "auc_drop": scores["roc_auc"].importances_mean[position],
                })
    return pd.DataFrame(coefficients).set_index("fold"), pd.DataFrame(importance_rows)


def reproduction_check(label, run, trades, results):
    """Compare a baseline run with the saved Experiment 3 predictions and REPORT_PART4.md."""
    predictions, fold_results = run["predictions"], run["results"]
    saved = pd.read_csv(DATA_DIR / SAVED_PREDICTIONS[label], parse_dates=["time"])
    same_rows = len(saved) == len(predictions) and bool((saved["time"].to_numpy() == predictions["time"].to_numpy()).all())
    print(f"\n{label}: compared with data/{SAVED_PREDICTIONS[label]} "
          f"({len(saved)} saved rows, {len(predictions)} new rows, same times: {same_rows})")
    assert same_rows, "the out-of-sample rows are not the rows of the saved predictions"
    out = {"same_rows": same_rows, "models": {}}
    recent = predictions[predictions["fold"] >= RECENT_FOLD]
    recent_results = fold_results[fold_results["fold"] >= RECENT_FOLD]
    rows = []
    for name in MODELS:
        new_p = predictions[f"score_{name}"].to_numpy()
        old_p = saved[f"p_{name}"].to_numpy()
        largest = float(np.abs(new_p - old_p).max())
        other_side = int(((new_p > 0.5) != (old_p > 0.5)).sum())
        print(f"  {name}: largest difference in the probability of 'up' = {largest:.3g}; "
              f"rows with a different up/down prediction = {other_side}")
        y = predictions["y"].to_numpy()
        sign = np.where(predictions[f"pred_{name}"].to_numpy() == 1, 1, -1)
        measured = {
            "accuracy": accuracy_score(y, predictions[f"pred_{name}"]),
            "balanced_accuracy": balanced_accuracy_score(y, predictions[f"pred_{name}"]),
            "auc": roc_auc_score(y, new_p),
            "bps_per_trade": float(np.mean(sign * predictions["future_ret"].to_numpy()) * 10000),
            "folds_won": folds_won(fold_results, name),
            "recent_accuracy": accuracy_score(recent["y"], recent[f"pred_{name}"]),
            "recent_folds_won": folds_won(recent_results, name),
            "trades": len(trades[name][0]),
            "gross_usd": trades[name][1]["gross_usd"],
            "net_usd": trades[name][1]["net_usd"],
        }
        all_match = True
        for key, reported in REPORTED[label][name].items():
            value = float(measured[key])
            if key in ("gross_usd", "net_usd"):
                match = abs(value - reported) < 0.0051
            elif key in ("folds_won", "recent_folds_won", "trades"):
                match = int(value) == reported
            else:
                match = abs(value - reported) < 0.000051
            all_match = all_match and match
            rows.append({"model": name, "number": key, "REPORT_PART4": reported, "this_run": round(value, 4),
                         "difference": round(value - reported, 5), "match": match})
        out["models"][name] = {"largest_probability_difference": largest, "rows_other_side": other_side,
                               "all_reported_numbers_match": bool(all_match)}
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    majority = accuracy_score(predictions["y"], predictions["pred_majority"])
    majority_recent = accuracy_score(recent["y"], recent["pred_majority"])
    print(f"  majority baseline: {majority:.4f} (reported {REPORTED_MAJORITY['accuracy']}), "
          f"from 2024-01: {majority_recent:.4f} (reported {REPORTED_MAJORITY['recent_accuracy']})")
    out["all_match"] = bool(table["match"].all())
    print(f"  ALL REPORTED NUMBERS REPRODUCED: {out['all_match']}")
    results["reproduction"][label] = out


def compare(label, base_label, new_label, runs, trades, results):
    """Baseline vs baseline + news: per fold, pooled, uncertainty, backtest, decision rule."""
    base, new = runs[base_label], runs[new_label]
    section(f"{label}: {base_label} vs {new_label}")
    pair = {"old": (base["results"], base["predictions"]), "new": (new["results"], new["predictions"])}
    print(f"old = {base_label} ({len(base['features'])} features), new = {new_label} ({len(new['features'])} features)")
    print("\nAll 12 folds pooled (bps per trade is before costs):")
    print(comparison_table(pair, only_recent=False).round(4).to_string())
    print("\nThe 6 folds from 2024-01 onwards:")
    print(comparison_table(pair, only_recent=True).round(4).to_string())

    per_fold = pd.DataFrame(index=sorted(base["results"]["fold"].unique()))
    per_fold.index.name = "fold"
    base_accuracy = base["results"].pivot(index="fold", columns="model", values="accuracy")
    new_accuracy = new["results"].pivot(index="fold", columns="model", values="accuracy")
    per_fold["test_start"] = base["results"].drop_duplicates("fold").set_index("fold")["test_start"]
    per_fold["n_test"] = base["results"].drop_duplicates("fold").set_index("fold")["n_test"]
    for name in MODELS:
        per_fold[f"{name}_old"] = base_accuracy[name]
        per_fold[f"{name}_new"] = new_accuracy[name]
        per_fold[f"{name}_diff"] = new_accuracy[name] - base_accuracy[name]
    per_fold["majority"] = base_accuracy["majority"]
    print("\nAccuracy per fold, old vs new:")
    print(per_fold.round(4).to_string())

    out = {"per_fold": per_fold.reset_index().astype({"test_start": str}).to_dict(orient="records"), "models": {}}
    for name in MODELS:
        accuracy = accuracy_difference(base["predictions"], new["predictions"], name)
        auc = auc_difference(base["predictions"], new["predictions"], name)
        net = net_difference(trades[base_label][name][0], trades[new_label][name][0])
        se = accuracy["se_week_bootstrap"]
        rule1 = accuracy["difference"] > 2 * se
        rule2 = accuracy["folds_improved"] >= 7
        rule3 = net["net_new"] >= net["net_base"]
        verdict = "HELPING" if (rule1 and rule2 and rule3) else "no evidence that these news features help direction"
        print(f"\n--- {name} ---")
        print(f"Accuracy: old {accuracy['accuracy_base']:.4%}, new {accuracy['accuracy_new']:.4%}, "
              f"difference {accuracy['difference'] * 100:+.3f} percentage points")
        print(f"  standard error of the difference: week block bootstrap {se * 100:.3f} points "
              f"({accuracy['weeks']} weeks; 95% interval {accuracy['ci95_low'] * 100:+.3f} to {accuracy['ci95_high'] * 100:+.3f}); "
              f"naive per row {accuracy['se_rows_naive'] * 100:.3f}; over the 12 folds {accuracy['se_folds'] * 100:.3f}")
        print(f"  difference / standard error = {accuracy['difference'] / se:+.2f}  (rule 1 needs more than +2)")
        print(f"  the up/down prediction changed on {accuracy['rows_where_prediction_changed']} of {len(base['predictions'])} rows: "
              f"{accuracy['rows_gained']} became right, {accuracy['rows_lost']} became wrong")
        print(f"  folds where new is more accurate than old: {accuracy['folds_improved']} of 12 "
              f"(from 2024-01: {accuracy['recent_folds_improved']} of 6)")
        print(f"  folds won against the majority baseline: old {folds_won(base['results'], name)}, "
              f"new {folds_won(new['results'], name)} of 12")
        print(f"AUC: old {auc['auc_base']:.4f}, new {auc['auc_new']:.4f}, difference {auc['difference']:+.4f} "
              f"(week block bootstrap standard error {auc['se_week_bootstrap']:.4f})")
        print(f"Net backtest: old {net['net_base']:+.2f} USD, new {net['net_new']:+.2f} USD, difference {net['difference']:+.2f} USD "
              f"(week block bootstrap standard error {net['se_week_bootstrap']:.2f}; "
              f"{net['trades_with_other_direction']} of {net['trades']} trades take the other direction)")
        print(f"Decision rule: 1. accuracy up by more than 2 standard errors: {rule1};  "
              f"2. better in at least 7 of 12 folds: {rule2};  3. net backtest not worse: {rule3}")
        print(f"  -> {verdict}")
        out["models"][name] = {
            "accuracy": accuracy, "auc": auc, "net": net,
            "folds_won_vs_majority_old": folds_won(base["results"], name),
            "folds_won_vs_majority_new": folds_won(new["results"], name),
            "rule1": bool(rule1), "rule2": bool(rule2), "rule3": bool(rule3), "verdict": verdict,
        }
    results["comparisons"][label] = out
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="replace the news columns by random numbers (pipeline test only)")
    parser.add_argument("--out-dir", default=None, help="folder for the outputs (required with --dry-run)")
    args = parser.parse_args()
    if args.dry_run and not args.out_dir:
        parser.error("--dry-run needs --out-dir, so that nothing is written to data/")
    out_dir = Path(args.out_dir) if args.out_dir else DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    log = open(out_dir / "news_experiment_output.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    results = {"dry_run": bool(args.dry_run), "reproduction": {}, "comparisons": {}}
    if args.dry_run:
        print("*** DRY RUN: the seven news columns are RANDOM NUMBERS. Nothing below is a result. ***")

    hashes_before = file_hashes()

    # ------------------------------------------------------------------ data
    section("DATA")
    data, features = load_dataset()
    calendar, candles = load_inputs()
    costs = load_costs(candles)
    print(f"Dataset: {len(data)} rows, {data['time'].iloc[0]} to {data['time'].iloc[-1]}, {len(features)} features")
    print(f"Calendar: data/calendar_usd_v2.csv, {len(calendar)} rows, corrected to the candle clock "
          f"(+1 hour on {int((calendar['server_time'] != calendar['time']).sum())} rows in European summer time)")
    print(f"Costs (0.01 lot): spread {costs['spread_usd']:.2f} USD per trade (x3 in server hours 23, 0, 1), "
          f"slippage {costs['slippage_usd']:.2f} USD, swap long {costs['swap_long_usd']:.3f} / "
          f"short {costs['swap_short_usd']:.3f} USD per night, commission 0.")

    all_candles = news_features(candles["time"], calendar, candles)
    news = news_features(data["time"], calendar, candles)
    # The dataset rows are candles of the clean file, so both calls must agree.
    check = all_candles.merge(news, on="time", suffixes=("", "_row"))
    assert len(check) == len(news)
    for name in NEWS_FEATURES:
        assert np.array_equal(check[name].to_numpy(), check[f"{name}_row"].to_numpy())
    assert not news[NEWS_FEATURES].isna().any().any(), "news features must have no missing values"

    section("LOOK-AHEAD CHECK ON THE REAL DATA")
    look_ahead = look_ahead_check(calendar, candles, all_candles)
    results["look_ahead_check"] = look_ahead.astype({"cut_off": str}).to_dict(orient="records")

    if args.dry_run:
        noise = np.random.default_rng(DRY_RUN_SEED).normal(size=(len(news), len(NEWS_FEATURES)))
        real_news = news.copy()
        news[NEWS_FEATURES] = noise
    else:
        real_news = news

    news_data = data.merge(news, on="time", how="left")
    assert news_data["time"].equals(data["time"]), "rows changed"
    assert news_data[features + ["future_ret", "y"]].equals(data[features + ["future_ret", "y"]]), "old columns changed"
    news_features_list = features + NEWS_FEATURES
    news_data = news_data[["time"] + news_features_list + ["future_ret", "y"]]
    news_data.to_csv(out_dir / "dataset_news.csv", index=False)
    print("\nSaved:", out_dir / "dataset_news.csv", f"({len(news_data)} rows, {len(news_features_list)} features)")

    section("COVERAGE")
    first_test_time = FIRST_TEST_START
    coverage_report(calendar, candles, data.merge(real_news, on="time", how="left"), first_test_time, results)

    cal_data = pd.read_csv(DATA_DIR / "dataset_cal.csv", parse_dates=["time"])
    cal_features = [c for c in cal_data.columns if c not in ("time", "future_ret", "y")]
    assert cal_data["time"].equals(data["time"]) and cal_data["y"].equals(data["y"]), "dataset_cal.csv has other rows"
    assert cal_features[: len(features)] == features, "dataset_cal.csv has other price features"
    calnews_data = cal_data.merge(news, on="time", how="left")
    assert calnews_data["time"].equals(data["time"]), "rows changed"

    # ---------------------------------------------------------- walk-forwards
    runs = {}

    def run(label, frame, names, sanity_checks):
        print(f"\nRunning the walk-forward for {label} ({len(names)} features) ...")
        fold_results, predictions, extras = run_walk_forward(frame, names, sanity_checks=sanity_checks)
        runs[label] = {"data": frame, "features": names, "results": fold_results,
                       "predictions": predictions, "extras": extras}

    section("WALK-FORWARD RUNS (same folds, purge and model settings as Experiment 3)")
    run("base27", data, features, sanity_checks=False)
    run("news34", news_data, news_features_list, sanity_checks=True)
    run("cal31", cal_data, cal_features, sanity_checks=False)
    run("calnews38", calnews_data, cal_features + NEWS_FEATURES, sanity_checks=False)

    print("\nBacktests (same rules and costs as Experiment 3) ...")
    trades = {label: backtest(candles, costs, runs[label]["predictions"]) for label in runs}

    section("REPRODUCTION OF EXPERIMENT 3 (REPORT_PART4.md)")
    reproduction_check("base27", runs["base27"], trades["base27"], results)
    reproduction_check("cal31", runs["cal31"], trades["cal31"], results)

    section("FULL WALK-FORWARD REPORT: base27 (27 features)")
    print_report(runs["base27"]["results"], runs["base27"]["predictions"], runs["base27"]["extras"])
    section("FULL WALK-FORWARD REPORT: news34 (27 + 7 news features)")
    print_report(runs["news34"]["results"], runs["news34"]["predictions"], runs["news34"]["extras"])

    # ------------------------------------------------------------ comparisons
    primary = compare("PRIMARY COMPARISON", "base27", "news34", runs, trades, results)
    compare("SECONDARY COMPARISON", "cal31", "calnews38", runs, trades, results)

    section("BACKTEST TABLE (USD for a 0.01 lot; costs are positive numbers)")
    rows = []
    for label in runs:
        for name in MODELS:
            row = dict(trades[label][name][1])
            row["strategy"] = f"{name} ({label})"
            rows.append(row)
    backtest_table = pd.DataFrame(rows).set_index("strategy")
    print(backtest_table[["trades", "win_rate_gross", "win_rate_net", "gross_usd", "spread_cost", "slippage_cost",
                          "swap_cost", "net_usd", "net_bps_per_trade", "max_drawdown_usd"]].round(4).to_string())
    print("\nNoise check: 1000 random-direction runs on the same trade schedule:")
    print(backtest_table[["trades", "gross_usd", "random_gross_mean", "random_gross_std", "random_gross_95th",
                          "share_random_at_least_as_good", "share_random_net_above_0"]].round(4).to_string())
    print("\nNet USD per year (by exit date):")
    per_year = pd.DataFrame({f"{name} ({label})": t[name][0].groupby(t[name][0]["exit_time"].dt.year)["net"].sum()
                             for label, t in trades.items() for name in MODELS})
    per_year.index.name = "year"
    print(per_year.round(2).to_string())
    results["backtest"] = backtest_table.reset_index().to_dict(orient="records")
    results["net_per_year"] = per_year.reset_index().to_dict(orient="records")

    # ----------------------------------------------------- fresh-news subset
    section("DESCRIPTIVE ONLY: rows right after news (not part of the decision rule)")
    base_test, new_test = runs["base27"]["predictions"], runs["news34"]["predictions"]
    real_on_test = base_test[["time"]].merge(real_news, on="time", how="left")
    fresh = ((real_on_test[["news_abs_z_4h", "news_signed_4h", "news_reaction_4h"]].abs() > 1e-12).any(axis=1)).to_numpy()
    rows = []
    for subset, mask in [("a 4-hour news feature is non-zero", fresh), ("all other rows", ~fresh)]:
        row = {"rows": subset, "n": int(mask.sum()), "share_up": float(base_test["y"][mask].mean()),
               "majority": float(accuracy_score(base_test["y"][mask], base_test["pred_majority"][mask]))}
        for name in MODELS:
            row[f"{name}_old"] = float(accuracy_score(base_test["y"][mask], base_test[f"pred_{name}"][mask]))
            row[f"{name}_new"] = float(accuracy_score(new_test["y"][mask], new_test[f"pred_{name}"][mask]))
        rows.append(row)
    subset_table = pd.DataFrame(rows).set_index("rows")
    print("Accuracy of base27 (old) and news34 (new) on the out-of-sample rows:")
    print(subset_table.round(4).to_string())
    results["fresh_news_subset"] = subset_table.reset_index().to_dict(orient="records")

    # ----------------------------------------------------- feature usefulness
    section("FEATURE USEFULNESS (news34, all 12 out-of-sample folds)")
    coefficients, importance = usefulness(news_data, news_features_list, runs["news34"]["predictions"])
    print("Refit check passed: the refitted models give the walk-forward predictions.")
    news_coefficients = coefficients[NEWS_FEATURES]
    print("\nLogistic regression: coefficient of each news feature per fold (features are standardised,")
    print("so coefficients are comparable; positive = pushes towards 'up'):")
    print(news_coefficients.round(4).to_string())
    rank = coefficients.abs().rank(axis=1, ascending=False)[NEWS_FEATURES]
    summary = pd.DataFrame({
        "mean_coefficient": news_coefficients.mean(),
        "min": news_coefficients.min(),
        "max": news_coefficients.max(),
        "folds_positive": (news_coefficients > 0).sum(),
        "folds_negative": (news_coefficients < 0).sum(),
        "mean_rank_of_34": rank.mean(),
    })
    print("\nSummary over the 12 folds (rank 1 = largest coefficient in absolute size among all features):")
    print(summary.round(4).to_string())
    largest = coefficients.abs().mean().sort_values(ascending=False)
    print("\nFor scale, the 8 features with the largest mean absolute coefficient:")
    print(largest.head(8).round(4).to_string())

    importance_summary = importance.groupby(["model", "feature"]).agg(
        mean_accuracy_drop=("accuracy_drop", "mean"),
        folds_accuracy_drop_above_0=("accuracy_drop", lambda v: int((v > 0).sum())),
        mean_auc_drop=("auc_drop", "mean"),
        folds_auc_drop_above_0=("auc_drop", lambda v: int((v > 0).sum())),
    )
    print("\nPermutation importance on the out-of-sample blocks (mean over 12 folds, 10 shuffles each).")
    print("A drop above 0 means the model got worse when the feature was scrambled, so it was using it.")
    usefulness_out = {"coefficients": summary.reset_index().rename(columns={"index": "feature"}).to_dict(orient="records"),
                      "coefficients_per_fold": news_coefficients.reset_index().to_dict(orient="records"),
                      "largest_coefficients": {k: float(v) for k, v in largest.head(8).items()},
                      "importance": {}}
    for name in MODELS:
        table = importance_summary.loc[name]
        ordered = table.sort_values("mean_auc_drop", ascending=False)
        position = {feature: i + 1 for i, feature in enumerate(ordered.index)}
        news_table = table.loc[NEWS_FEATURES].copy()
        news_table["rank_by_auc_drop_of_34"] = [position[f] for f in NEWS_FEATURES]
        print(f"\n{name}: the seven news features")
        print(news_table.round(5).to_string())
        print(f"{name}: top 8 of all 34 features by mean AUC drop")
        print(ordered.head(8).round(5).to_string())
        print(f"{name}: sum over the seven news features: accuracy drop {news_table['mean_accuracy_drop'].sum():+.5f}, "
              f"AUC drop {news_table['mean_auc_drop'].sum():+.5f}")
        usefulness_out["importance"][name] = {
            "news": news_table.reset_index().to_dict(orient="records"),
            "top8": ordered.head(8).reset_index().to_dict(orient="records"),
        }
    results["usefulness"] = usefulness_out

    # ----------------------------------------------------------------- placebo
    section("PLACEBO: 27 features + 7 columns of pure random numbers (yardstick only)")
    rows = []
    for seed in PLACEBO_SEEDS:
        noise = np.random.default_rng(seed).normal(size=(len(data), len(NEWS_FEATURES)))
        placebo_names = [f"noise_{i + 1}" for i in range(len(NEWS_FEATURES))]
        placebo_data = pd.concat([data, pd.DataFrame(noise, columns=placebo_names, index=data.index)], axis=1)
        fold_results, predictions, _ = run_walk_forward(placebo_data, features + placebo_names, sanity_checks=False)
        placebo_trades = backtest(candles, costs, predictions)
        for name in MODELS:
            difference = accuracy_difference(runs["base27"]["predictions"], predictions, name)
            rows.append({
                "seed": seed, "model": name,
                "accuracy": difference["accuracy_new"],
                "difference_points": difference["difference"] * 100,
                "folds_improved": difference["folds_improved"],
                "auc": float(roc_auc_score(predictions["y"], predictions[f"score_{name}"])),
                "net_usd": placebo_trades[name][1]["net_usd"],
                "net_difference": placebo_trades[name][1]["net_usd"] - trades["base27"][name][1]["net_usd"],
            })
    placebo = pd.DataFrame(rows)
    print("Difference = accuracy with 7 random columns minus base27 accuracy, in percentage points:")
    print(placebo.round(4).to_string(index=False))
    results["placebo"] = placebo.to_dict(orient="records")

    # ------------------------------------------------------------------ alarms
    section("ALARMS (accuracy above 56% or a profitable net backtest = suspect a bug first)")
    alarms = []
    for label in runs:
        for name in MODELS:
            predictions = runs[label]["predictions"]
            accuracy = accuracy_score(predictions["y"], predictions[f"pred_{name}"])
            net = trades[label][name][1]["net_usd"]
            if accuracy > 0.56:
                alarms.append(f"{label} {name}: pooled accuracy {accuracy:.4f} is above 56%")
            if net > 0:
                alarms.append(f"{label} {name}: net backtest {net:+.2f} USD is positive")
    shuffled = runs["news34"]["extras"]["shuffled_all"]
    shuffled_accuracy = accuracy_score(shuffled["y"], shuffled["pred"])
    print(f"Shuffled-label check with the news features: accuracy {shuffled_accuracy:.4f}, "
          f"share of 'up' in the test blocks {shuffled['y'].mean():.4f}")
    print("\n".join(alarms) if alarms else "None: no pooled accuracy above 56% and no positive net backtest.")
    results["alarms"] = alarms
    results["shuffled_label_accuracy"] = float(shuffled_accuracy)
    results["share_up_test"] = float(shuffled["y"].mean())

    # ------------------------------------------------------------------ saving
    save_predictions(runs["news34"]["predictions"], out_dir / "oos_predictions_news.csv")
    save_predictions(runs["calnews38"]["predictions"], out_dir / "oos_predictions_news_cal.csv")

    section("VERDICT (decision rule fixed in advance; primary comparison, logistic regression)")
    chosen = primary["models"]["logistic"]
    print(f"1. accuracy higher by more than 2 standard errors: {chosen['rule1']} "
          f"(difference {chosen['accuracy']['difference'] * 100:+.3f} points, "
          f"standard error {chosen['accuracy']['se_week_bootstrap'] * 100:.3f} points)")
    print(f"2. more accurate in at least 7 of 12 folds:        {chosen['rule2']} "
          f"({chosen['accuracy']['folds_improved']} of 12)")
    print(f"3. net backtest not worse:                         {chosen['rule3']} "
          f"({chosen['net']['net_base']:+.2f} -> {chosen['net']['net_new']:+.2f} USD)")
    print(f"VERDICT: {chosen['verdict']}")
    print(f"(gradient boosting, same rule: {primary['models']['gradient_boosting']['verdict']})")
    results["verdict"] = chosen["verdict"]

    hashes_after = file_hashes()
    changed = [name for name in hashes_before if hashes_after.get(name) != hashes_before[name]]
    print(f"\nExisting files checked before and after ({len(hashes_before)} files in data/, models/, "
          f"REPORT_PART*.md and the imported scripts): "
          f"{'all identical' if not changed else 'CHANGED: ' + ', '.join(changed)}")
    results["existing_files_checked"] = len(hashes_before)
    results["existing_files_changed"] = changed

    with open(out_dir / "news_experiment_results.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=1, default=str)
    print("Saved:", out_dir / "news_experiment_results.json")
    print("Saved:", out_dir / "news_experiment_output.txt")
    sys.stdout = sys.__stdout__
    log.close()


if __name__ == "__main__":
    main()

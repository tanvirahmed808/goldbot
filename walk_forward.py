"""STEP D (Part 1) - walk-forward test with an expanding window.

The first test block starts 2021-01-01 and every block is 6 months long.
For each block: train on ALL data before the block (minus a 4-row purge),
then predict the block. The scaler and the model are refitted in every fold.
Nothing is tuned and nothing from a test block is ever used for training.

Part 2 addition: the out-of-sample predictions are saved to
data/oos_predictions.csv, and the walk-forward itself is now a function
(run_walk_forward) so that walk_forward_x.py can rerun the EXACT same test
with extra features. Folds, purge and model settings are unchanged.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score

from baseline import PURGE, evaluate, load_dataset, make_models, naive_predictions

DATA_DIR = Path(__file__).resolve().parent / "data"
FIRST_TEST_START = pd.Timestamp("2021-01-01")
BLOCK_MONTHS = 6
MODELS = ["logistic", "gradient_boosting"]
BASELINES = ["majority", "momentum", "mean_reversion"]
ORDER = MODELS + BASELINES

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


def bps_per_trade(prediction, future_ret):
    """Mean of sign(prediction) * future_ret, in basis points. No costs.

    Prediction 1 means "go long" (+1), prediction 0 means "go short" (-1).
    1 basis point = 0.01%.
    """
    sign = np.where(np.asarray(prediction) == 1, 1, -1)
    return float(np.mean(sign * np.asarray(future_ret)) * 10000)


def top_confident(probability, share=0.2):
    """Positions of the `share` most confident predictions (furthest from 0.5)."""
    confidence = np.abs(probability - 0.5)
    count = int(round(len(probability) * share))
    return np.argsort(-confidence)[:count]


def pooled_metrics(predictions, name):
    """Metrics for one model over all the rows in `predictions` (pooled)."""
    row = evaluate(predictions["y"], predictions[f"pred_{name}"], predictions[f"score_{name}"])
    row["bps_per_trade"] = bps_per_trade(predictions[f"pred_{name}"], predictions["future_ret"])
    return row


def run_walk_forward(data, features, fill_missing=False, sanity_checks=True):
    """Run the walk-forward test.

    Returns:
      results     - one row per fold and model, with all metrics
      predictions - one row per test candle: time, fold, y, future_ret and,
                    for every model and baseline, pred_<name> and score_<name>
                    (for the two models the score is the probability of "up")
      extras      - shuffled-label check and permutation importance
                    (empty if sanity_checks is False)
    """
    # Start dates of the test blocks: 2021-01-01, 2021-07-01, 2022-01-01, ...
    starts = pd.date_range(FIRST_TEST_START, data["time"].iloc[-1], freq=f"{BLOCK_MONTHS}MS")

    rows = []
    fold_frames = []
    shuffle_rng = np.random.default_rng(42)   # for the shuffled-label sanity check
    shuffled_rows = []
    shuffled_frames = []
    last_fold = None

    for fold, start in enumerate(starts, start=1):
        end = start + pd.DateOffset(months=BLOCK_MONTHS)
        train = data[data["time"] < start].iloc[:-PURGE]   # purge the last 4 rows
        test = data[(data["time"] >= start) & (data["time"] < end)]
        y_test = test["y"].to_numpy()
        future_ret = test["future_ret"].to_numpy()

        frame = pd.DataFrame(
            {"time": test["time"].to_numpy(), "fold": fold, "y": y_test, "future_ret": future_ret}
        )

        # --- Naive baselines ------------------------------------------------
        train_naive = naive_predictions(train, train)
        test_naive = naive_predictions(train, test)
        for name in BASELINES:
            prediction, score = test_naive[name]
            row = {"fold": fold, "test_start": start.date(), "n_test": len(test), "model": name}
            row["train_accuracy"] = accuracy_score(train["y"], train_naive[name][0])
            row.update(evaluate(y_test, prediction, score))
            row["bps_per_trade"] = bps_per_trade(prediction, future_ret)
            row["top20_accuracy"] = np.nan   # baselines have no confidence
            rows.append(row)
            frame[f"pred_{name}"] = prediction
            frame[f"score_{name}"] = score

        # --- Models (refitted from scratch in every fold) -------------------
        for name, model in make_models(fill_missing).items():
            model.fit(train[features], train["y"])
            prediction = model.predict(test[features])
            probability = model.predict_proba(test[features])[:, 1]
            top = top_confident(probability)
            row = {"fold": fold, "test_start": start.date(), "n_test": len(test), "model": name}
            row["train_accuracy"] = accuracy_score(train["y"], model.predict(train[features]))
            row.update(evaluate(y_test, prediction, probability))
            row["bps_per_trade"] = bps_per_trade(prediction, future_ret)
            row["top20_accuracy"] = accuracy_score(y_test[top], prediction[top])
            rows.append(row)
            frame[f"pred_{name}"] = prediction
            frame[f"score_{name}"] = probability
            frame[f"top20_{name}"] = False
            frame.loc[top, f"top20_{name}"] = True
            if name == "gradient_boosting":
                last_fold = (model, test, start)

        fold_frames.append(frame)

        if sanity_checks:
            # --- Gradient boosting trained on SHUFFLED labels ----------------
            # Only the training labels are shuffled. The test labels stay real.
            # A model that learned from noise should score about 50%.
            shuffled_y = shuffle_rng.permutation(train["y"].to_numpy())
            shuffled_model = make_models(fill_missing)["gradient_boosting"]
            shuffled_model.fit(train[features], shuffled_y)
            shuffled_prediction = shuffled_model.predict(test[features])
            shuffled_rows.append(
                {
                    "fold": fold,
                    "test_start": start.date(),
                    "accuracy": accuracy_score(y_test, shuffled_prediction),
                    "share_predicted_up": shuffled_prediction.mean(),
                }
            )
            shuffled_frames.append(pd.DataFrame({"y": y_test, "pred": shuffled_prediction}))

    results = pd.DataFrame(rows)
    predictions = pd.concat(fold_frames, ignore_index=True)

    extras = {}
    if sanity_checks:
        extras["shuffled_per_fold"] = pd.DataFrame(shuffled_rows)
        extras["shuffled_all"] = pd.concat(shuffled_frames, ignore_index=True)
        # Permutation importance: how much does test accuracy drop when one
        # feature is scrambled? Done on the last fold's test block only.
        model, test, start = last_fold
        importance = permutation_importance(
            model, test[features], test["y"], scoring="accuracy", n_repeats=10, random_state=42
        )
        extras["importance"] = pd.DataFrame(
            {"mean_accuracy_drop": importance.importances_mean, "std": importance.importances_std},
            index=features,
        ).sort_values("mean_accuracy_drop", ascending=False)
        extras["importance_start"] = start.date()
    return results, predictions, extras


def overall_table(results, predictions):
    """Overall = every test prediction from every fold pooled into one set."""
    table = []
    for name in ORDER:
        row = {"model": name, "n_test": len(predictions)}
        row.update(pooled_metrics(predictions, name))
        row["mean_train_accuracy"] = results.loc[results["model"] == name, "train_accuracy"].mean()
        if name in MODELS:
            top = predictions[predictions[f"top20_{name}"]]
            row["top20_accuracy"] = accuracy_score(top["y"], top[f"pred_{name}"])
        else:
            row["top20_accuracy"] = np.nan
        table.append(row)
    columns = ["n_test", "accuracy", "balanced_accuracy", "auc",
               "mean_train_accuracy", "bps_per_trade", "top20_accuracy"]
    return pd.DataFrame(table).set_index("model")[columns]


def folds_won(results, name, baseline="majority"):
    """Number of folds where `name` has higher accuracy than `baseline`."""
    accuracy = results.pivot(index="fold", columns="model", values="accuracy")
    return int((accuracy[name] > accuracy[baseline]).sum())


def print_report(results, predictions, extras):
    n_folds = results["fold"].nunique()

    print("Folds:")
    folds = results[results["model"] == "majority"][["fold", "test_start", "n_test"]]
    print(folds.to_string(index=False))

    for metric in ["accuracy", "balanced_accuracy", "auc", "train_accuracy", "bps_per_trade"]:
        print(f"\nPer fold: {metric}")
        table = results.pivot(index="fold", columns="model", values=metric)[ORDER]
        decimals = 2 if metric == "bps_per_trade" else 4
        print(table.round(decimals).to_string())

    print("\nPer fold: accuracy on the 20% most confident predictions")
    print(results.pivot(index="fold", columns="model", values="top20_accuracy")[MODELS].round(4).to_string())

    print("\nOverall (all test blocks pooled):")
    print(overall_table(results, predictions).round(4).to_string())

    print("\nFolds where the model beats a baseline (accuracy), out of", n_folds)
    for name in MODELS:
        for baseline in BASELINES:
            print(f"  {name} beats {baseline}: {folds_won(results, name, baseline)}")

    if extras:
        print("\nSanity check: gradient boosting trained on shuffled labels (seed 42)")
        print(extras["shuffled_per_fold"].round(4).to_string(index=False))
        everything = extras["shuffled_all"]
        print(f"Overall shuffled-label accuracy: {accuracy_score(everything['y'], everything['pred']):.4f}")
        print(f"Overall share of y == 1 in the test blocks: {everything['y'].mean():.4f}")

        print(f"\nPermutation importance, gradient boosting, last fold "
              f"(test from {extras['importance_start']}), top 10:")
        print(extras["importance"].head(10).round(4).to_string())


def save_predictions(predictions, file):
    """Save time + probability of "up" for both models."""
    out = pd.DataFrame(
        {
            "time": predictions["time"],
            "p_logistic": predictions["score_logistic"],
            "p_gradient_boosting": predictions["score_gradient_boosting"],
        }
    )
    out.to_csv(file, index=False)
    print("\nSaved:", file, f"({len(out)} rows)")


def save_chart(results, file, title):
    """Accuracy per fold. Models in colour, baselines in grey with dashes."""
    styles = {
        "logistic": {"color": "#2a6fb0", "linestyle": "-", "marker": "o"},
        "gradient_boosting": {"color": "#d9730d", "linestyle": "-", "marker": "s"},
        "majority": {"color": "#555555", "linestyle": "--", "marker": None},
        "momentum": {"color": "#8a8a8a", "linestyle": ":", "marker": None},
        "mean_reversion": {"color": "#8a8a8a", "linestyle": "-.", "marker": None},
    }
    accuracy = results.pivot(index="fold", columns="model", values="accuracy")
    folds = results[results["model"] == "majority"]
    labels = [str(d) for d in folds["test_start"]]
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=120)
    for name in ORDER:
        ax.plot(labels, accuracy[name].to_numpy() * 100, label=name, linewidth=2, markersize=6, **styles[name])
    ax.axhline(50, color="#b0b0b0", linewidth=1)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Test block start")
    ax.set_ylabel("Accuracy, %")
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.tight_layout()
    fig.savefig(file)
    plt.close(fig)
    print("Saved:", file)


def main():
    data, features = load_dataset()
    results, predictions, extras = run_walk_forward(data, features)
    print_report(results, predictions, extras)
    save_predictions(predictions, DATA_DIR / "oos_predictions.csv")
    save_chart(
        results,
        DATA_DIR / "walk_forward.png",
        "Walk-forward accuracy per 6-month test block (4 bars ahead, XAUUSD H1)",
    )


if __name__ == "__main__":
    main()

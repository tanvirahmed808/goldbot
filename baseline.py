"""STEP C - one time-ordered split: naive baselines vs two models.

Train: up to 2023-12-31.  Test: 2024-01-01 onwards.
No shuffling and no random split anywhere. Model settings are fixed (no tuning).

The helper functions at the top are also used by walk_forward.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATASET_FILE = Path(__file__).resolve().parent / "data" / "dataset.csv"
TEST_START = pd.Timestamp("2024-01-01")
PURGE = 4  # rows removed from the end of train, because targets overlap 4 candles

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


# ---------------------------------------------------------------------------
# Helpers shared with walk_forward.py
# ---------------------------------------------------------------------------
def load_dataset():
    """Read dataset.csv and return (data, list of feature column names)."""
    data = pd.read_csv(DATASET_FILE, parse_dates=["time"])
    features = [c for c in data.columns if c not in ("time", "future_ret", "y")]
    return data, features


def make_models(fill_missing=False):
    """Fresh, unfitted models with fixed settings. Called again for every fit.

    fill_missing=True adds one step in front of the logistic regression that
    replaces missing values with 0 (logistic regression cannot handle NaN).
    It is only needed for the other-market features, which can be missing.
    The model settings themselves are the same in both cases.
    Gradient boosting handles NaN by itself, so it never needs this.
    """
    steps = [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000))]
    if fill_missing:
        steps.insert(0, ("fill", SimpleImputer(strategy="constant", fill_value=0)))
    return {
        "logistic": Pipeline(steps),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_depth=3, max_iter=200, learning_rate=0.05, random_state=42
        ),
    }


def naive_predictions(train, rows):
    """Three naive baselines for `rows`. Returns {name: (prediction, score)}.

    `score` is a number that is higher when the baseline leans towards "up".
    It is only needed to compute ROC AUC.
    """
    # 1. Always predict the class that was most common in TRAIN.
    majority_class = int(train["y"].mean() >= 0.5)
    majority = np.full(len(rows), majority_class)

    # 2. Momentum: the last 4 bars went up -> predict up.
    #    (If the last 4-bar return is exactly 0, momentum says "down".)
    momentum = (rows["ret_4"] > 0).astype(int).to_numpy()

    # 3. Mean reversion: the exact opposite of momentum.
    mean_reversion = 1 - momentum

    return {
        "majority": (majority, np.full(len(rows), 0.5)),
        "momentum": (momentum, rows["ret_4"].to_numpy()),
        "mean_reversion": (mean_reversion, -rows["ret_4"].to_numpy()),
    }


def evaluate(y_true, prediction, score):
    """Accuracy, balanced accuracy and ROC AUC for one set of predictions."""
    return {
        "accuracy": accuracy_score(y_true, prediction),
        "balanced_accuracy": balanced_accuracy_score(y_true, prediction),
        "auc": roc_auc_score(y_true, score),
    }


# ---------------------------------------------------------------------------
# The single split
# ---------------------------------------------------------------------------
def main():
    data, features = load_dataset()

    train = data[data["time"] < TEST_START]
    test = data[data["time"] >= TEST_START]
    # Purge: the last 4 train rows have targets that end inside the test period.
    train = train.iloc[:-PURGE]

    print("Features:", len(features))
    print(f"Train: {len(train)} rows, {train['time'].iloc[0]} to {train['time'].iloc[-1]}")
    print(f"Test:  {len(test)} rows, {test['time'].iloc[0]} to {test['time'].iloc[-1]}")
    print(f"Share of y == 1: train {train['y'].mean():.4f}, test {test['y'].mean():.4f}")

    results = []
    matrices = {}

    # --- Naive baselines ----------------------------------------------------
    train_naive = naive_predictions(train, train)
    test_naive = naive_predictions(train, test)
    for name in test_naive:
        prediction, score = test_naive[name]
        row = {"model": name}
        row["train_accuracy"] = accuracy_score(train["y"], train_naive[name][0])
        row.update(evaluate(test["y"], prediction, score))
        results.append(row)
        matrices[name] = confusion_matrix(test["y"], prediction, labels=[0, 1])

    # --- Models -------------------------------------------------------------
    for name, model in make_models().items():
        model.fit(train[features], train["y"])
        prediction = model.predict(test[features])
        probability = model.predict_proba(test[features])[:, 1]
        row = {"model": name}
        row["train_accuracy"] = accuracy_score(train["y"], model.predict(train[features]))
        row.update(evaluate(test["y"], prediction, probability))
        results.append(row)
        matrices[name] = confusion_matrix(test["y"], prediction, labels=[0, 1])

    table = pd.DataFrame(results).set_index("model")
    table = table.rename(columns={"accuracy": "test_accuracy"})
    print("\nResults (test = 2024-01-01 onwards):")
    print(table.round(4).to_string())

    print("\nConfusion matrices on the test set")
    print("(rows = actual, columns = predicted; order is [down, up])")
    for name, matrix in matrices.items():
        print(f"\n{name}:")
        print(
            pd.DataFrame(
                matrix,
                index=["actual_down", "actual_up"],
                columns=["pred_down", "pred_up"],
            ).to_string()
        )


if __name__ == "__main__":
    main()

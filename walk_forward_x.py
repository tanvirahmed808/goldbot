"""STEP D - experiment 1: rerun the SAME walk-forward with old + new features.

Same folds, same 4-row purge, same model settings as walk_forward.py.
The only differences:
- the feature list also contains the other-market features (features_x.py);
- the logistic regression pipeline fills missing values with 0 first.

Prints old vs new side by side and saves data/oos_predictions_x.csv.
"""
from pathlib import Path

import pandas as pd

from baseline import load_dataset
from walk_forward import (
    MODELS,
    folds_won,
    pooled_metrics,
    print_report,
    run_walk_forward,
    save_chart,
    save_predictions,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET_X_FILE = DATA_DIR / "dataset_x.csv"
RECENT_START = pd.Timestamp("2024-01-01")
OVERLAP = 4   # each target looks 4 candles ahead, so neighbouring rows overlap


def comparison_table(runs, only_recent):
    """Old vs new for both models and the majority baseline."""
    rows = []
    for label, (results, predictions) in runs.items():
        if only_recent:
            predictions = predictions[predictions["time"] >= RECENT_START]
            recent_folds = predictions["fold"].unique()
            results = results[results["fold"].isin(recent_folds)]
        n_folds = results["fold"].nunique()
        for name in MODELS + ["majority"]:
            row = {"features": label, "model": name}
            row.update(pooled_metrics(predictions, name))
            if name in MODELS:
                row["folds_won_vs_majority"] = f"{folds_won(results, name)} of {n_folds}"
            else:
                row["folds_won_vs_majority"] = "-"
            rows.append(row)
    table = pd.DataFrame(rows).sort_values(["model", "features"], ascending=[True, False])
    return table.set_index(["model", "features"])


def main():
    # --- Old features (exactly as in Part 1) --------------------------------
    old_data, old_features = load_dataset()
    old_results, old_predictions, _ = run_walk_forward(old_data, old_features, sanity_checks=False)

    # --- Old + new features -------------------------------------------------
    new_data = pd.read_csv(DATASET_X_FILE, parse_dates=["time"])
    new_features = [c for c in new_data.columns if c not in ("time", "future_ret", "y")]
    assert new_data["time"].equals(old_data["time"]), "rows differ from dataset.csv"

    first_train_rows = int((new_data["time"] < pd.Timestamp("2021-01-01")).sum())
    independent_rows = first_train_rows / OVERLAP
    per_feature = independent_rows / len(new_features)
    print(f"Old feature count: {len(old_features)}")
    print(f"New feature count: {len(new_features)}")
    print(f"Rows: {len(new_data)}; rows in the first training set: {first_train_rows}")
    print(f"Roughly independent rows in the first training set "
          f"(targets overlap {OVERLAP} candles): {independent_rows:.0f}")
    print(f"That is about {per_feature:.0f} independent rows per feature.")
    if per_feature < 100:
        print("WARNING: the feature count is high for this data size. With a signal this "
              "weak, extra features mostly give the models more noise to fit.")

    new_results, new_predictions, new_extras = run_walk_forward(
        new_data, new_features, fill_missing=True, sanity_checks=True
    )

    print("\n" + "=" * 78)
    print("FULL REPORT WITH OLD + NEW FEATURES")
    print("=" * 78)
    print_report(new_results, new_predictions, new_extras)

    runs = {
        "old": (old_results, old_predictions),
        "new": (new_results, new_predictions),
    }
    print("\n" + "=" * 78)
    print("OLD vs NEW, all 12 folds pooled (bps per trade is before costs)")
    print("=" * 78)
    print(comparison_table(runs, only_recent=False).round(4).to_string())

    print("\n" + "=" * 78)
    print("OLD vs NEW, folds from 2024-01 onwards only")
    print("=" * 78)
    print(comparison_table(runs, only_recent=True).round(4).to_string())

    print("\nAccuracy per fold, old vs new:")
    per_fold = pd.DataFrame(index=sorted(old_results["fold"].unique()))
    per_fold.index.name = "fold"
    for label, (results, _) in runs.items():
        accuracy = results.pivot(index="fold", columns="model", values="accuracy")
        for name in MODELS:
            per_fold[f"{name}_{label}"] = accuracy[name]
    per_fold["majority"] = old_results.pivot(index="fold", columns="model", values="accuracy")["majority"]
    print(per_fold.round(4).to_string())
    for name in MODELS:
        better = int((per_fold[f"{name}_new"] > per_fold[f"{name}_old"]).sum())
        print(f"  {name}: new features more accurate than old in {better} of {len(per_fold)} folds")

    save_predictions(new_predictions, DATA_DIR / "oos_predictions_x.csv")
    save_chart(
        new_results,
        DATA_DIR / "walk_forward_x.png",
        "Walk-forward accuracy with other-market features (4 bars ahead, XAUUSD H1)",
    )


if __name__ == "__main__":
    main()

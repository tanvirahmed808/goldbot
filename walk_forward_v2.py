"""PART 9, STEP A - rerun the Part 5 walk-forward on the v2 dataset and compare.

OLD  data/oos_vol_predictions.csv      the Part 5 walk-forward predictions (old calendar)
NEW  the same walk-forward, same code (volatility.run_walk_forward), same fixed
     settings, on data/dataset_vol_v2.csv (v2 calendar). Nothing is tuned.

Only 16 rows of the dataset changed, all of them in the test block of the
last fold, so the result should be almost the same.

PASS RULE (the Part 5 rule, unchanged): gradient boosting beats the best naive
baseline of the fold on MAE in at least 9 of 12 folds AND in at least 4 of the
6 folds from 2024-01. If it fails, the exit code is 1.

No MT5 connection. Writes data/oos_vol_predictions_v2.csv.
"""
import sys

import numpy as np
import pandas as pd

import volatility
from volatility import BASELINES, DATA_DIR, RECENT_FOLD, score

DATASET_V2 = DATA_DIR / "dataset_vol_v2.csv"
OLD_PREDICTIONS = DATA_DIR / "oos_vol_predictions.csv"
NEW_PREDICTIONS = DATA_DIR / "oos_vol_predictions_v2.csv"
MODEL = "gradient_boosting"

pd.set_option("display.width", 200)


def summary(predictions):
    """Pooled scores and the per-fold MAE table of one set of walk-forward predictions."""
    def pooled(rows):
        return score(rows["y"], rows[MODEL], rows["train_mean"])

    def fold_mae(name):
        return predictions.groupby("fold").apply(lambda rows: np.abs(rows["y"] - rows[name]).mean(), include_groups=False)

    mae = pd.DataFrame({name: fold_mae(name) for name in [MODEL] + BASELINES})
    best_baseline = mae[BASELINES].min(axis=1)
    wins = mae[MODEL] < best_baseline
    return {
        "all": pooled(predictions),
        "recent": pooled(predictions[predictions["fold"] >= RECENT_FOLD]),
        "fold_mae": mae[MODEL],
        "best_baseline_mae": best_baseline,
        "best_baseline": mae[BASELINES].idxmin(axis=1),
        "wins": wins,
        "won_all": int(wins.sum()),
        "won_recent": int(wins[wins.index >= RECENT_FOLD].sum()),
        "folds": len(mae),
    }


def main():
    # ------------------------------------------------------------------- OLD
    old_predictions = pd.read_csv(OLD_PREDICTIONS, parse_dates=["time"])
    old = summary(old_predictions)

    # ------------------------------------------------------------------- NEW
    data = pd.read_csv(DATASET_V2, parse_dates=["time"])
    features = [c for c in data.columns if c not in ("time", "future_range_usd", "y", "persistence", "rolling_mean")]
    print(f"v2 dataset: {len(data)} rows, {len(features)} features, {data['time'].iloc[0]} to {data['time'].iloc[-1]}")
    _, new_predictions, _ = volatility.run_walk_forward(data, features)
    new_predictions.to_csv(NEW_PREDICTIONS, index=False)
    new = summary(new_predictions)

    # ------------------------------------------------------------ comparison
    same_rows = old_predictions["time"].equals(new_predictions["time"]) and (old_predictions["fold"] == new_predictions["fold"]).all()
    print(f"Test predictions: old {len(old_predictions)}, new {len(new_predictions)}; same candles and folds: {bool(same_rows)}")
    print("Same target in every row:", bool(np.allclose(old_predictions["y"], new_predictions["y"], rtol=0, atol=1e-12)))
    change = np.abs(new_predictions[MODEL] - old_predictions[MODEL])
    changed = change > 1e-12
    print(f"Gradient boosting predictions that changed: {int(changed.sum())} of {len(change)}; largest change {change.max():.4f} (log units)")
    if changed.any():
        rows = new_predictions[changed]
        print(f"  they lie in fold(s) {sorted(rows['fold'].unique().tolist())}, from {rows['time'].min()} to {rows['time'].max()}")
    for name in BASELINES:
        gap = float(np.abs(new_predictions[name] - old_predictions[name]).max())
        print(f"  baseline {name}: largest change {gap:.1e}")

    print("\nGRADIENT BOOSTING, OLD (Part 5 calendar) versus NEW (v2 calendar)")
    table = pd.DataFrame({
        "old": {"pooled MAE, 12 folds": old["all"]["mae"], "pooled R2, 12 folds": old["all"]["r2"],
                "pooled MAE, 6 folds from 2024-01": old["recent"]["mae"], "pooled R2, 6 folds from 2024-01": old["recent"]["r2"]},
        "new": {"pooled MAE, 12 folds": new["all"]["mae"], "pooled R2, 12 folds": new["all"]["r2"],
                "pooled MAE, 6 folds from 2024-01": new["recent"]["mae"], "pooled R2, 6 folds from 2024-01": new["recent"]["r2"]},
    })
    table["new minus old"] = table["new"] - table["old"]
    print(table.to_string(float_format=lambda v: f"{v:.6f}"))
    print(f"\nFolds won against the best naive baseline of the fold (MAE):")
    print(f"  old: {old['won_all']} of {old['folds']}; from 2024-01: {old['won_recent']} of 6")
    print(f"  new: {new['won_all']} of {new['folds']}; from 2024-01: {new['won_recent']} of 6")

    per_fold = pd.DataFrame({
        "old_mae": old["fold_mae"], "new_mae": new["fold_mae"], "new_minus_old": new["fold_mae"] - old["fold_mae"],
        "best_baseline": new["best_baseline"], "best_baseline_mae": new["best_baseline_mae"], "new_wins": new["wins"],
        "new_gain_pct": (1 - new["fold_mae"] / new["best_baseline_mae"]) * 100,
    })
    print("\nPer fold:")
    print(per_fold.to_string(float_format=lambda v: f"{v:.6f}"))

    passed = new["won_all"] >= 9 and new["won_recent"] >= 4
    print(f"\nPASS RULE (at least 9 of 12 and at least 4 of 6): {'PASS' if passed else 'FAIL'}")
    print("Predicting volatility says nothing about direction. It is not a trading signal by itself.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

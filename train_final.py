"""PART 8, STEP 1 - train the two final models on ALL available data and save them.

PART 9 CHANGE: the calendar is now data/calendar_usd_v2.csv (built by
make_calendar_v2.py from the file ExportCalendarEA writes). The Part 4 file
had no future events at its end, which made 2 calendar features wrong on the
last 16 training rows. The Part 8 models are kept in models/part8/.

No MT5 connection. Reads the saved candles and calendar, writes only to models/.

    models/vol_gradient_boosting.joblib   predicts y = log(range of candles t+1..t+4 / close[t])
                                          Part 5 settings, 31 features
    models/direction_logistic.joblib      predicts P(close[t+4] > close[t])
                                          Part 1 settings, 27 features
    models/models.json                    what was trained, on what, with which library versions

IMPORTANT
The direction model has NO PROVEN EDGE. In Parts 1 to 4 it was no better than
a coin flip after costs. It is saved only so that the bot has a signal with
which to exercise its machinery. This is written into models.json and into the
bot's startup log.
"""
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

import baseline                      # Part 1: logistic regression settings
import volatility                    # Part 5: dataset builder and gradient boosting settings
from calendar_check import load_high_impact_times

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
CALENDAR_FILE = DATA_DIR / "calendar_usd_v2.csv"     # Part 9: the calendar WITH future events
DATASET_V2 = DATA_DIR / "dataset_vol_v2.csv"         # the dataset make_calendar_v2.py saved from it
SYMBOL = "XAUUSD"
HORIZON = 4

NO_EDGE_NOTE = (
    "The direction model has NO PROVEN EDGE (Parts 1-4: no better than a coin flip after costs). "
    "It is used only so that the bot has a signal to exercise the machinery. It is not a reason to trade."
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    server = (DATA_DIR / "source.txt").read_text(encoding="utf-8").strip()
    gold = json.loads((DATA_DIR / "broker_info.json").read_text(encoding="utf-8"))["gold"]

    # ------------------------------------------------------------------ data
    candles = pd.read_csv(volatility.CLEAN_FILE, parse_dates=["time"])
    events = load_high_impact_times(CALENDAR_FILE).to_numpy()
    print("Building the dataset with the Part 5 code ...")
    data, vol_features = volatility.build_dataset(candles, events)     # 27 price/time + 4 calendar, target y
    direction_features = [f for f in vol_features if not f.startswith("cal_")]   # the 27 Part 1 features

    # Direction target, exactly as in make_dataset.py: is the close 4 candles ahead higher?
    close = candles.set_index("time")["close"]
    future_close = close.shift(-HORIZON).reindex(data["time"]).to_numpy()
    current_close = close.reindex(data["time"]).to_numpy()
    data["y_direction"] = (np.log(future_close / current_close) > 0).astype(int)

    # Check against the Part 1 dataset file: same rows, same features, same target.
    part1, part1_features = baseline.load_dataset()
    same_rows = bool(data["time"].equals(part1["time"]))
    same_names = part1_features == direction_features
    largest = float(np.abs(data[direction_features].to_numpy() - part1[part1_features].to_numpy()).max()) if same_rows else None
    same_target = bool((data["y_direction"].to_numpy() == part1["y"].to_numpy()).all()) if same_rows else False
    print(f"\nCheck against data/dataset.csv (Part 1): same rows {same_rows}, same feature names and order {same_names}, "
          f"largest feature difference {largest:.2e}, same target {same_target}")
    if not (same_rows and same_names and same_target and largest < 1e-9):
        raise SystemExit("STOP: the rebuilt dataset does not match the Part 1 dataset.")

    # Check against the v2 dataset file: the rows trained on are the rows the walk-forward was rerun on.
    saved = pd.read_csv(DATASET_V2, parse_dates=["time"])
    same_v2 = bool(saved["time"].equals(data["time"]))
    largest_v2 = float(np.abs(saved[vol_features].to_numpy(dtype=float) - data[vol_features].to_numpy(dtype=float)).max()) if same_v2 else None
    print(f"Check against data/dataset_vol_v2.csv: same rows {same_v2}, largest feature difference {largest_v2:.2e}")
    if not (same_v2 and largest_v2 < 1e-12):
        raise SystemExit("STOP: the rebuilt dataset does not match data/dataset_vol_v2.csv. Run make_calendar_v2.py first.")

    print(f"\nTraining rows: {len(data)}, from {data['time'].iloc[0]} to {data['time'].iloc[-1]}")
    print("Volatility features:", len(vol_features), "| direction features:", len(direction_features))

    # ---------------------------------------------------------------- models
    # Fixed settings, taken from the functions the walk-forward tests used.
    vol_model = volatility.make_models()["gradient_boosting"]
    vol_model.fit(data[vol_features], data["y"])
    direction_model = baseline.make_models()["logistic"]
    direction_model.fit(data[direction_features], data["y_direction"])

    vol_fit = vol_model.predict(data[vol_features])
    p_up = direction_model.predict_proba(data[direction_features])[:, 1]
    print(f"\nIn-sample only (says nothing about the future): volatility MAE {np.abs(data['y'] - vol_fit).mean():.4f}; "
          f"direction accuracy {((p_up > 0.5).astype(int) == data['y_direction']).mean():.4f}")
    print(f"Direction probabilities: min {p_up.min():.3f}, median {np.median(p_up):.3f}, max {p_up.max():.3f}; "
          f"share predicted up {(p_up > 0.5).mean():.3f}")

    # ------------------------------------------------------------------ save
    vol_file = MODEL_DIR / "vol_gradient_boosting.joblib"
    direction_file = MODEL_DIR / "direction_logistic.joblib"
    joblib.dump(vol_model, vol_file)
    joblib.dump(direction_model, direction_file)

    historical_spread = candles.loc[candles["spread"] > 0, "spread"].median()
    info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "server": server,
        "symbol": SYMBOL,
        "timeframe": "H1",
        "horizon_candles": HORIZON,
        "training_start_time": str(data["time"].iloc[0]),
        "training_end_time": str(data["time"].iloc[-1]),
        "last_candle_in_training_file": str(candles["time"].iloc[-1]),
        "training_rows": int(len(data)),
        "WARNING": NO_EDGE_NOTE,
        "volatility_model": {
            "file": vol_file.name,
            "type": "HistGradientBoostingRegressor",
            "settings": {"max_depth": 3, "max_iter": 200, "learning_rate": 0.05, "random_state": 42},
            "target": "log((highest high - lowest low of candles t+1..t+4) / close[t])",
            "features": vol_features,
            "evidence": ("Part 5 walk-forward, rerun in Part 9 on the v2 calendar (walk_forward_v2.py): beat the best "
                         "naive baseline in 12 of 12 folds. Predicts range, not direction."),
        },
        "direction_model": {
            "file": direction_file.name,
            "type": "Pipeline(StandardScaler, LogisticRegression(max_iter=1000))",
            "target": "1 if close[t+4] > close[t] else 0",
            "features": direction_features,
            "evidence": "NO PROVEN EDGE. " + NO_EDGE_NOTE,
        },
        # The larger of the broker's spread and the median non-zero historical spread (as in backtest.py).
        "typical_spread_points": float(max(gold["spread"], historical_spread)),
        "point": gold["point"],
        "calendar": "HIGH-importance USD events; times corrected by +1 hour inside European summer time (calendar_check.to_server_time)",
        "calendar_file": "data/calendar_usd_v2.csv (copy of the ExportCalendarEA file, includes future events)",
        "previous_models": "models/part8/ (trained with data/calendar_usd.csv, which had no future events at its end)",
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "training_files_sha256": {
            "data/xauusd_h1_clean.csv": sha256(volatility.CLEAN_FILE),
            "data/calendar_usd_v2.csv": sha256(CALENDAR_FILE),
        },
    }
    json_file = MODEL_DIR / "models.json"
    json_file.write_text(json.dumps(info, indent=2), encoding="utf-8")

    # ----------------------------------------------- reload and compare once
    vol_again = joblib.load(vol_file)
    direction_again = joblib.load(direction_file)
    last = data.tail(200)
    vol_same = float(np.abs(vol_again.predict(last[vol_features]) - vol_fit[-200:]).max())
    direction_same = float(np.abs(direction_again.predict_proba(last[direction_features])[:, 1] - p_up[-200:]).max())
    print(f"\nReloaded from disk, last 200 rows: largest difference volatility {vol_same:.2e}, direction {direction_same:.2e}")

    print("\nSaved:")
    for path in [vol_file, direction_file, json_file]:
        print(f"  {path}  ({path.stat().st_size:,} bytes)")
    print("\n" + NO_EDGE_NOTE)
    print("\nmodels.json:")
    print(json_file.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

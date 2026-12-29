"""PART 9, STEP A - a new offline calendar and a new volatility dataset.

WHY
The Part 4 calendar file (data/calendar_usd.csv) was exported only up to the
moment of the export, so it knows no FUTURE events at its end. Live, the bot
reads the file that ExportCalendarEA writes, which reaches 14 days ahead. In
Part 8 this made 2 calendar features differ on the last 16 training rows.

WHAT THIS SCRIPT DOES (no MT5 connection, no orders)
    1. data/calendar_usd_v2.csv   an exact copy of the EA's live file as it is now.
                                  data/calendar_usd.csv is NOT touched.
    2. data/dataset_vol_v2.csv    the volatility dataset (31 features + target +
                                  baselines), rebuilt with the v2 calendar by the
                                  same code as before (volatility.build_dataset).
It prints what changed compared with the old calendar and the old dataset.
"""
import hashlib
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import volatility
from bot import LIVE_CALENDAR_FILE
from calendar_check import CALENDAR_FILE, load_calendar, load_high_impact_times

DATA_DIR = Path(__file__).resolve().parent / "data"
CALENDAR_V2 = DATA_DIR / "calendar_usd_v2.csv"
DATASET_V2 = DATA_DIR / "dataset_vol_v2.csv"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    # ------------------------------------------------------------- 1. calendar
    if not LIVE_CALENDAR_FILE.exists():
        print("STOP: the EA's file was not found:", LIVE_CALENDAR_FILE)
        return 1
    age_hours = (time.time() - LIVE_CALENDAR_FILE.stat().st_mtime) / 3600
    print(f"EA's live file: {LIVE_CALENDAR_FILE}")
    print(f"  written {age_hours:.2f} hours ago")
    if age_hours > 3:
        print("STOP: the EA's file is more than 3 hours old. Is ExportCalendarEA still attached?")
        return 1

    old_hash_before = sha256(CALENDAR_FILE)
    shutil.copyfile(LIVE_CALENDAR_FILE, CALENDAR_V2)          # byte-for-byte copy
    print(f"Copied to {CALENDAR_V2} (SHA-256 {sha256(CALENDAR_V2)[:16]}..., same as the source: "
          f"{sha256(CALENDAR_V2) == sha256(LIVE_CALENDAR_FILE)})")
    print(f"data/calendar_usd.csv untouched: {sha256(CALENDAR_FILE) == old_hash_before}")

    old = load_calendar(CALENDAR_FILE)
    new = load_calendar(CALENDAR_V2)
    print(f"\nOld calendar: {len(old)} rows, {old['time'].min()} to {old['time'].max()}, "
          f"HIGH events {int((old['importance'] == 'HIGH').sum())}")
    print(f"New calendar: {len(new)} rows, {new['time'].min()} to {new['time'].max()}, "
          f"HIGH events {int((new['importance'] == 'HIGH').sum())}")
    print("Same columns:", list(old.columns) == list(new.columns))

    # The part of the new file that the old file also covers must be the same history.
    # Both are put in the same order first (time, then event id): several events can
    # share one time, and their order inside the file is not guaranteed.
    key = ["time", "event_id", "importance"]
    old = old.sort_values(["time", "event_id"], kind="stable").reset_index(drop=True)
    overlap = new[new["time"] <= old["time"].max()].sort_values(["time", "event_id"], kind="stable").reset_index(drop=True)
    same_history = len(overlap) == len(old) and overlap[key].equals(old[key])
    print(f"Rows up to the end of the old file: {len(overlap)} (old file: {len(old)}); "
          f"same time, event and importance in every row: {same_history}")
    if not same_history:
        print("STOP: the history in the new calendar differs from the old calendar.")
        return 1
    other = [c for c in old.columns if c not in key]
    # "Different" = not equal, and not both empty (an empty cell never equals another empty cell).
    different = (overlap[other] != old[other]) & ~(overlap[other].isna() & old[other].isna())
    changed_values = int(different.any(axis=1).sum())
    print(f"Rows where another column (name, actual, forecast, previous) differs: {changed_values} "
          "(these columns are not used by any feature)")
    added = new[new["time"] > old["time"].max()]
    print(f"Rows added after the end of the old file: {len(added)}, of them HIGH: {int((added['importance'] == 'HIGH').sum())}")
    print(added.loc[added["importance"] == "HIGH", ["time", "event_name"]].to_string(index=False))

    # -------------------------------------------------------------- 2. dataset
    candles = pd.read_csv(volatility.CLEAN_FILE, parse_dates=["time"])
    print("\nOld dataset (old calendar):")
    old_data, features = volatility.build_dataset(candles, load_high_impact_times(CALENDAR_FILE).to_numpy())
    print("\nNew dataset (v2 calendar):")
    new_data, new_features = volatility.build_dataset(candles, load_high_impact_times(CALENDAR_V2).to_numpy())
    assert new_features == features and new_data["time"].equals(old_data["time"])

    new_data.to_csv(DATASET_V2, index=False)
    print(f"\nSaved {DATASET_V2}: {len(new_data)} rows, {new_data['time'].iloc[0]} to {new_data['time'].iloc[-1]}, "
          f"{len(features)} features")

    different = old_data[features].to_numpy() != new_data[features].to_numpy()
    rows = different.any(axis=1)
    per_feature = {name: int(count) for name, count in zip(features, different.sum(axis=0)) if count}
    print(f"Rows whose features changed: {int(rows.sum())} of {len(new_data)}")
    print("Changed values per feature:", per_feature)
    if rows.any():
        print("First and last changed row:", new_data.loc[rows, "time"].min(), "to", new_data.loc[rows, "time"].max())
    same_rest = all(old_data[c].equals(new_data[c]) for c in ["y", "future_range_usd", "persistence", "rolling_mean"])
    print("Target and baselines unchanged in every row:", same_rest)

    # The file must give back the same numbers when it is read again.
    again = pd.read_csv(DATASET_V2, parse_dates=["time"])
    worst = float(np.abs(again[features].to_numpy(dtype=float) - new_data[features].to_numpy(dtype=float)).max())
    print(f"Read back from the file: largest difference {worst:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

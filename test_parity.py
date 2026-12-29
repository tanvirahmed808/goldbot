"""PART 8, STEP 4 - feature parity: the bot's live path versus the offline dataset.

PART 9 CHANGE: the offline side now uses data/calendar_usd_v2.csv (the calendar
the retrained models use; it includes future events). The pass rule is unchanged.

Run with:  python test_parity.py

For the last 200 rows of the offline dataset (the data the models were trained
on), the features are built again by the bot's LIVE path and compared.

OFFLINE  volatility.build_dataset on data/xauusd_h1_clean.csv + data/calendar_usd_v2.csv
         (the full 50,000-candle history, exactly as in train_final.py).

LIVE A   The bot's own code, fed by the fake MT5 from test_bot.py with the raw
         candles of data/xauusd_h1.csv: Bot.read_closed_candles (1,500 candles,
         cleaned by bot.clean_candles), Bot.load_calendar_events,
         bot.build_live_features. This tests the CODE PATH.

LIVE B   The same functions fed by the REAL terminal as it is now (read-only:
         copy_rates_from_pos) and by the file ExportCalendarEA writes. This also
         tests the DATA SOURCES. Skipped with a message if MT5 is not reachable.

PASS RULE (fixed before the first run): largest absolute difference below 1e-9.
"""
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import bot as botmod
import test_bot
import volatility
from calendar_check import load_high_impact_times

PROJECT_DIR = Path(__file__).resolve().parent
CALENDAR_FILE = PROJECT_DIR / "data" / "calendar_usd_v2.csv"     # Part 9: the calendar the models were trained with
DATASET_V2 = PROJECT_DIR / "data" / "dataset_vol_v2.csv"
N_ROWS = 200
TOLERANCE = 1e-9             # fixed before the first run in Part 8. Not changed.
HOUR = pd.Timedelta(hours=1)

pd.set_option("display.width", 200)


def compare(name, live, offline, features):
    """Print the differences between two tables with the same rows. Returns the largest one."""
    difference = (live[features].to_numpy(dtype=float) - offline[features].to_numpy(dtype=float))
    absolute = np.abs(difference)
    largest = float(np.nanmax(absolute))
    nan_mismatch = int((np.isnan(live[features].to_numpy(dtype=float)) != np.isnan(offline[features].to_numpy(dtype=float))).sum())
    per_feature = pd.Series(absolute.max(axis=0), index=features).sort_values(ascending=False)
    row, column = np.unravel_index(np.nanargmax(absolute), absolute.shape)
    print(f"\n{name}")
    print(f"  rows compared: {len(live)}, features compared: {len(features)}, values compared: {absolute.size}")
    print(f"  values that are exactly equal: {int((difference == 0).sum())} of {absolute.size}")
    print(f"  missing in one table but not in the other: {nan_mismatch}")
    print(f"  LARGEST ABSOLUTE DIFFERENCE: {largest:.3e}  (feature {features[column]}, candle {offline['time'].iloc[row]}, "
          f"offline value {offline[features[column]].iloc[row]:.6g})")
    print("  largest difference per feature (top 5):")
    for feature, value in per_feature.head(5).items():
        print(f"    {feature:<22} {value:.3e}")
    passed = largest < TOLERANCE and nan_mismatch == 0
    print(f"  {'PASS' if passed else 'FAIL'}  (rule: below {TOLERANCE:.0e})")
    return passed, largest


def main():
    sys.stdout.reconfigure(errors="replace")
    info = botmod.json.loads((PROJECT_DIR / "models" / "models.json").read_text(encoding="utf-8"))
    features = info["volatility_model"]["features"]
    direction_features = info["direction_model"]["features"]
    vol_model = joblib.load(PROJECT_DIR / "models" / info["volatility_model"]["file"])
    direction_model = joblib.load(PROJECT_DIR / "models" / info["direction_model"]["file"])

    # ------------------------------------------------------------------ OFFLINE
    print("OFFLINE dataset (volatility.build_dataset, as used for training):")
    clean = pd.read_csv(volatility.CLEAN_FILE, parse_dates=["time"])
    offline_events = load_high_impact_times(CALENDAR_FILE).to_numpy()
    data, offline_features = volatility.build_dataset(clean, offline_events)
    assert offline_features == features, "feature list differs from models.json"
    offline = data.tail(N_ROWS).reset_index(drop=True)
    times = list(offline["time"])
    print(f"Last {N_ROWS} rows: {times[0]} to {times[-1]}")

    # The same rows in the dataset FILE of Part 1 (27 price/time features).
    part1 = pd.read_csv(PROJECT_DIR / "data" / "dataset.csv", parse_dates=["time"])
    part1 = part1[part1["time"].isin(times)].reset_index(drop=True)
    same_times = list(part1["time"]) == times
    file_difference = float(np.abs(part1[direction_features].to_numpy() - offline[direction_features].to_numpy()).max())
    print(f"data/dataset.csv has the same {N_ROWS} candle times: {same_times}; largest difference to it: {file_difference:.3e}")

    # The same rows in the dataset FILE of Part 9 (all 31 features), the file the walk-forward was rerun on.
    saved = pd.read_csv(DATASET_V2, parse_dates=["time"])
    saved = saved[saved["time"].isin(times)].reset_index(drop=True)
    saved_difference = float(np.abs(saved[features].to_numpy(dtype=float) - offline[features].to_numpy(dtype=float)).max())
    print(f"data/dataset_vol_v2.csv has the same {N_ROWS} candle times: {list(saved['time']) == times}; "
          f"largest difference to it: {saved_difference:.3e}")
    print(f"models.json says the models were trained with: {info.get('calendar_file')}")

    # The bot reads a calendar with its own two functions: same event times as the offline loader?
    bot_events = botmod.high_impact_times(botmod.read_calendar(CALENDAR_FILE))
    print(f"Calendar loader of the bot gives the same HIGH-impact times as the offline loader: "
          f"{len(bot_events) == len(offline_events) and bool((bot_events == offline_events).all())} ({len(bot_events)} events)")

    results = []

    # ------------------------------------------------------------------ LIVE A
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        world = test_bot.World(folder)
        fake = test_bot.FakeMT5(world)
        bot = test_bot.make_bot(world, fake)
        rows = []
        for candle_time in times:
            world.set_time(candle_time + HOUR + pd.Timedelta(seconds=10))     # 10 s after the candle closed
            candles = bot.read_closed_candles(world.server_now)
            assert candles["time"].iloc[-1] == candle_time and len(candles) == bot.cfg.lookback_candles
            events, _ = bot.load_calendar_events(world.server_now, world.utc)
            rows.append(botmod.build_live_features(candles, events).iloc[-1])
        live_a = pd.DataFrame(rows).reset_index(drop=True)
        bot.store.close()
        for handler in list(bot.log.handlers):
            handler.close()
    results.append(compare("LIVE A - the bot's code path (fake MT5 with the raw candle file, 1,500-candle window)",
                           live_a, offline, features))

    for label, model_features, predict in [
        ("predicted log range (volatility model)", features, lambda x: vol_model.predict(x)),
        ("P(up) (direction model)", direction_features, lambda x: direction_model.predict_proba(x)[:, 1]),
    ]:
        gap = float(np.abs(predict(live_a[model_features].astype(float)) - predict(offline[model_features])).max())
        print(f"  largest difference in {label}: {gap:.3e}")

    # ------------------------------------------------------------------ LIVE B
    print("\nLIVE B - the real terminal as it is now (read-only) and the live calendar file")
    try:
        import MetaTrader5 as mt5
        if not mt5.initialize():
            raise RuntimeError(f"mt5.initialize() failed: {mt5.last_error()}")
        try:
            account = mt5.account_info()
            if account is None or account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
                raise RuntimeError("not logged in to a demo account")
            print(f"  server: {account.server}")
            # Enough candles for a 1,500-candle window before the oldest of the 200 rows,
            # however long ago the training file ended.
            server_now = pd.Timestamp(botmod.utc_now())
            server_now += pd.Timedelta(hours=botmod.server_utc_offset_hours(server_now))
            hours_since = int((server_now - times[-1]) / HOUR) + 1
            rates = mt5.copy_rates_from_pos(info["symbol"], mt5.TIMEFRAME_H1, 0, 1500 + N_ROWS + hours_since + 50)
            if rates is None:
                raise RuntimeError(f"copy_rates_from_pos returned nothing: {mt5.last_error()}")
        finally:
            mt5.shutdown()
        candles_now = botmod.clean_candles(rates)
        print(f"  candles read from MT5: {len(candles_now)}, {candles_now['time'].iloc[0]} to {candles_now['time'].iloc[-1]}")

        # Are the candles the terminal gives today the same as the ones in the training file?
        raw_file = pd.read_csv(PROJECT_DIR / "data" / "xauusd_h1.csv", parse_dates=["time"])
        both = candles_now.merge(raw_file, on="time", suffixes=("_now", "_file"))
        changed = {c: int((both[f"{c}_now"] != both[f"{c}_file"]).sum()) for c in ["open", "high", "low", "close", "tick_volume"]}
        print(f"  candles also in data/xauusd_h1.csv: {len(both)}; values that differ today: {changed}")

        live_file = Path(botmod.LIVE_CALENDAR_FILE)
        live_events = botmod.high_impact_times(botmod.read_calendar(live_file))
        written = pd.Timestamp(live_file.stat().st_mtime, unit="s")
        print(f"  live calendar file: written {written:%Y-%m-%d %H:%M:%S} UTC, {len(live_events)} HIGH-impact events "
              f"(offline v2 file: {len(offline_events)})")
        rows = []
        for candle_time in times:
            window = candles_now[candles_now["time"] <= candle_time].tail(1500).reset_index(drop=True)
            assert len(window) == 1500 and window["time"].iloc[-1] == candle_time, (len(window), candle_time)
            rows.append(botmod.build_live_features(window, live_events).iloc[-1])
        live_b = pd.DataFrame(rows).reset_index(drop=True)
        results.append(compare("LIVE B - candles from the real terminal + live calendar file, 1,500-candle window",
                               live_b, offline, features))
    except Exception as error:
        print(f"  NOT RUN: {type(error).__name__}: {error}")

    largest = max(value for _, value in results)
    all_passed = all(passed for passed, _ in results)
    print(f"\nFEATURE PARITY: {'PASS' if all_passed else 'FAIL'}. Largest difference over {len(results)} comparison(s): {largest:.3e} "
          f"(rule: below {TOLERANCE:.0e}).")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())

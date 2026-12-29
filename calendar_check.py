"""EXPERIMENT 3, STEP A - check the exported economic calendar.

Reads data/calendar_usd.csv (exported from MT5 by mql5/ExportCalendar.mq5)
and prints basic statistics. No MT5 connection.

CLOCK CHECK AND CORRECTION
The calendar and the candles are both supposed to be in trade server time.
This script tests that: US CPI and Non-Farm Payrolls are known to move gold,
so the candle that contains the release should have an unusually large range.

Result of the test on this server (MetaQuotes-Demo):
- In winter the big candle is the release candle: the clocks agree.
- In summer the big candle comes ONE HOUR LATER: the calendar is 1 hour behind.
- In the weeks when the US has already changed its clocks but Europe has not,
  the clocks agree again.
So the exported calendar uses one fixed offset all year (UTC+2), while the
candles follow European summer time (UTC+3 from the last Sunday of March to
the last Sunday of October).

Correction (function to_server_time): add 1 hour to calendar times that fall
inside European summer time. data/calendar_usd.csv itself is left as exported.
This correction was chosen from candle ranges around news releases only,
never from model or backtest results.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
CALENDAR_FILE = DATA_DIR / "calendar_usd.csv"
CANDLES_FILE = DATA_DIR / "xauusd_h1_clean.csv"

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)


# ---------------------------------------------------------------------------
# Loading and clock correction (also used by experiment3.py)
# ---------------------------------------------------------------------------
def last_sunday(year, month):
    """Date of the last Sunday of a month."""
    last_day = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
    return last_day - pd.Timedelta(days=(last_day.day_of_week + 1) % 7)


def nth_sunday(year, month, n):
    """Date of the n-th Sunday of a month."""
    first_day = pd.Timestamp(year, month, 1)
    return first_day + pd.Timedelta(days=(6 - first_day.day_of_week) % 7 + 7 * (n - 1))


def in_european_summer_time(times):
    """True for times between the last Sunday of March and the last Sunday of October."""
    days = times.dt.normalize()
    # Same rule as before, worked out once per DAY instead of once per row
    # (the calendar has about 33,000 rows but only about 3,000 different days).
    unique_days = pd.Series(days.unique())
    is_summer = unique_days.map(lambda d: last_sunday(d.year, 3) <= d < last_sunday(d.year, 10))
    return days.map(dict(zip(unique_days, is_summer)))


def in_us_summer_time(times):
    """True for times between the 2nd Sunday of March and the 1st Sunday of November."""
    days = times.dt.normalize()
    return days.map(lambda d: nth_sunday(d.year, 3, 2) <= d < nth_sunday(d.year, 11, 1))


def load_calendar(path=CALENDAR_FILE):
    """Read a calendar CSV exactly as exported (column 'time' = raw exported time).

    path: the Part 4 export by default. Part 9 passes data/calendar_usd_v2.csv, and
    the bot passes the file that ExportCalendarEA rewrites every hour.
    """
    calendar = pd.read_csv(path)
    calendar["time"] = pd.to_datetime(calendar["time"], format="%Y.%m.%d %H:%M:%S")
    return calendar.sort_values("time").reset_index(drop=True)


def to_server_time(calendar):
    """Add column 'server_time': the event time on the same clock as the candles."""
    calendar = calendar.copy()
    summer = in_european_summer_time(calendar["time"])
    calendar["server_time"] = calendar["time"] + pd.to_timedelta(summer.astype(int), unit="h")
    return calendar


def load_high_impact_times(path=CALENDAR_FILE):
    """Sorted, corrected server times of all HIGH-importance USD events."""
    calendar = to_server_time(load_calendar(path))
    high = calendar[calendar["importance"] == "HIGH"]
    return high["server_time"].sort_values().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Clock check helpers
# ---------------------------------------------------------------------------
def range_profile(candles, event_times):
    """Median 'relative range' of the candles around the events.

    relative range = candle range / median range of the previous 24 candles.
    Offset 0 is the candle that contains the event; -1 is the candle before.
    Returns (profile, number of release candles found).
    """
    relative = candles["rel_range"]
    position = pd.Series(range(len(candles)), index=candles["time"])
    event_candles = position.reindex(event_times.dt.floor("h").unique()).dropna().astype(int)
    rows = {}
    for offset in range(-3, 4):
        index = event_candles + offset
        index = index[(index >= 0) & (index < len(candles))]
        rows[offset] = relative.iloc[index.to_numpy()].median()
    return pd.Series(rows), len(event_candles)


def profile_table(candles, events, time_column):
    """Range profile for winter, summer and the weeks when only the US has changed clocks."""
    us = in_us_summer_time(events["time"])
    europe = in_european_summer_time(events["time"])
    groups = {
        "all": pd.Series(True, index=events.index),
        "winter (US and Europe on winter time)": ~us & ~europe,
        "summer (US and Europe on summer time)": us & europe,
        "US on summer time, Europe not yet": us & ~europe,
    }
    table = {}
    for label, mask in groups.items():
        part = events[mask]
        if len(part) == 0:
            continue
        profile, matched = range_profile(candles, part[time_column])
        table[f"{label} [{matched}]"] = profile
    table = pd.DataFrame(table)
    table.index.name = "offset_hours"
    return table


def main():
    calendar = to_server_time(load_calendar())

    print("Rows:", len(calendar))
    print("Date range (as exported):", calendar["time"].iloc[0], "to", calendar["time"].iloc[-1])
    print("Different events:", calendar["event_id"].nunique())

    print("\nRows per importance level:")
    print(calendar["importance"].value_counts().to_string())

    print("\nRows per year, by importance:")
    per_year = calendar.groupby([calendar["time"].dt.year, "importance"]).size().unstack(fill_value=0)
    per_year.index.name = "year"
    print(per_year.to_string())

    high = calendar[calendar["importance"] == "HIGH"]
    print("\n15 most frequent HIGH-importance event names:")
    print(high["event_name"].value_counts().head(15).to_string())

    print("\nMissing values (share of rows):")
    print(calendar[["actual", "forecast", "previous", "revised_previous"]].isna().mean().round(4).to_string())

    # ------------------------------------------------------------ clock check
    candles = pd.read_csv(CANDLES_FILE, parse_dates=["time"])
    candle_range = candles["high"] - candles["low"]
    # shift(1): the "normal" range uses only the 24 candles BEFORE this one.
    candles["rel_range"] = candle_range / candle_range.rolling(24).median().shift(1)

    print("\n" + "=" * 100)
    print("CLOCK CHECK: candle range around US CPI and Non-Farm Payrolls releases")
    print("=" * 100)
    print("Median relative range (1.0 = a normal candle). Offset 0 = the candle that contains the")
    print("release, +1 = the candle after it. If the clocks agree, the jump happens AT offset 0.")
    print("The number in [ ] is the number of release candles.\n")

    for label, name in [("Non-Farm Payrolls", "Nonfarm Payrolls"), ("CPI m/m", "CPI m/m")]:
        events = calendar[calendar["event_name"].str.fullmatch(name, case=False)]
        events = events[events["time"] >= candles["time"].iloc[0]]
        print(f"{label}: exported release times:",
              events["time"].dt.strftime("%H:%M").value_counts().to_dict())
        print(f"{label}: corrected release times:",
              events["server_time"].dt.strftime("%H:%M").value_counts().to_dict())

    names = ["Nonfarm Payrolls", "CPI m/m"]
    events = calendar[calendar["event_name"].isin(names)]
    events = events[events["time"] >= candles["time"].iloc[0]]
    print("\nNFP + CPI, times AS EXPORTED:")
    print(profile_table(candles, events, "time").round(2).to_string())
    print("\nNFP + CPI, times AFTER the correction (+1 hour in European summer time):")
    print(profile_table(candles, events, "server_time").round(2).to_string())

    # More releases at the same clock time (08:30 New York) give a bigger sample
    # for the few weeks when only the US has changed its clocks.
    names = ["Nonfarm Payrolls", "CPI m/m", "Initial Jobless Claims", "Retail Sales m/m"]
    events = calendar[calendar["event_name"].isin(names)]
    events = events[events["time"] >= candles["time"].iloc[0]]
    print("\nNFP + CPI + Initial Jobless Claims + Retail Sales, times AS EXPORTED:")
    print(profile_table(candles, events, "time").round(2).to_string())
    print("\nSame events, times AFTER the correction:")
    print(profile_table(candles, events, "server_time").round(2).to_string())

    print("\nAll candles, for comparison: median relative range =",
          round(candles["rel_range"].median(), 2))

    print("\nHIGH-importance events per server hour of day (corrected times):")
    print(high["server_time"].dt.hour.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()

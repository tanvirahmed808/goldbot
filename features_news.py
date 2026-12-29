"""NEWS FEATURES - calendar surprises and the market's reaction to them.

Offline research code. No MT5 connection, no orders, nothing here is used by
the bot. Run "python features_news.py" for the self-test (hand-made data only).

WHAT "NEWS SENTIMENT" MEANS HERE
There are no headlines and no text in this project. The only news data is the
economic calendar (data/calendar_usd_v2.csv). Two things are taken from it:
  (a) the SURPRISE of a release: actual value minus forecast value;
  (b) the market's own REACTION: the return of the gold candle that contains
      the release.

DEFINITIONS (fixed before any model result was seen)
- Release: a calendar row with importance HIGH or MODERATE whose actual AND
  forecast are both present. Rows without an actual (not released yet,
  speeches, press conferences) are never releases.
  Every such row is one release. A few times the same event has two rows at
  the same time with different values (two delayed months published
  together); both are kept, and neither counts as "earlier" than the other.
- Release time T: the calendar time converted to the candle clock with
  calendar_check.to_server_time (+1 hour during European summer time), the
  same correction as Experiment 3 (REPORT_PART4.md).
- A row belongs to candle c, which opens at t_c and closes at t_c + 1 hour.
  The decision is made at the close. A release is KNOWN to that row only if
  T < t_c + 1 hour. A release at exactly the close is not known yet.
- surprise = actual - forecast.
- z = surprise / s, where s is the standard deviation (sample formula, n - 1)
  of the surprises of the strictly earlier releases (T_j < T) of the same
  event_id. At least 8 earlier releases are needed. z is clipped to [-5, 5].
  If there are fewer than 8, or s is 0, the release has no z and is left out
  of the z features (it still counts in news_count_24h).
- reaction r = log(close / open) of the H1 gold candle that contains T
  (t <= T < t + 1 hour). No such candle (market closed) = no reaction.
- learned sign g of release k = sign of the sum of z_j * r_j over the
  strictly earlier releases j of the same event_id that have a z and a
  reaction and whose reaction candle had closed by T_k (close <= T_k).
  At least 12 such releases are needed, otherwise g = 0.
  So "is a positive surprise of this event good or bad for gold" is learned
  from the past only.

THE SEVEN FEATURES of the row for candle c (close = t_c + 1 hour)
  news_abs_z_4h      sum of |z| over releases with close - 4h <= T < close
  news_abs_z_24h     the same over the last 24 hours
  news_signed_4h     sum of g * z over the releases of the last 4 hours
  news_signed_24h    the same over the last 24 hours
  news_reaction_4h   sum of r over those of the last 4 closed candles (c and
                     the 3 candles before it in the candle file) that contain
                     at least one HIGH-importance calendar row. Each candle is
                     counted once. Any HIGH row with a time counts here;
                     actual and forecast are not needed.
  news_reaction_24h  the same over the last 24 closed candles
  news_count_24h     number of releases in the last 24 hours
All are 0 when there is nothing to sum.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from calendar_check import load_calendar, to_server_time

DATA_DIR = Path(__file__).resolve().parent / "data"
CALENDAR_FILE = DATA_DIR / "calendar_usd_v2.csv"
CANDLES_FILE = DATA_DIR / "xauusd_h1_clean.csv"

NEWS_FEATURES = [
    "news_abs_z_4h",
    "news_abs_z_24h",
    "news_signed_4h",
    "news_signed_24h",
    "news_reaction_4h",
    "news_reaction_24h",
    "news_count_24h",
]
RELEASE_IMPORTANCE = ("HIGH", "MODERATE")
MIN_EARLIER_FOR_Z = 8
MIN_EARLIER_FOR_SIGN = 12
Z_CLIP = 5.0
HOUR = np.timedelta64(1, "h")


def load_inputs(calendar_file=CALENDAR_FILE, candles_file=CANDLES_FILE):
    """Read the calendar (with the corrected 'server_time' column) and the clean candles."""
    calendar = to_server_time(load_calendar(calendar_file))
    candles = pd.read_csv(candles_file, parse_dates=["time"])
    return calendar, candles


def _times(values):
    """Times as a numpy array with one fixed unit, so comparisons are exact."""
    return pd.to_datetime(pd.Series(values)).to_numpy(dtype="datetime64[ns]")


def _candle_arrays(candles):
    """Candle open times (sorted, whole hours) and candle returns log(close / open)."""
    time = _times(candles["time"])
    if len(time) > 1 and not (np.diff(time) > np.timedelta64(0, "ns")).all():
        raise ValueError("candles must be sorted by time without duplicates")
    if not (time == time.astype("datetime64[h]")).all():
        raise ValueError("candle times must be whole hours (H1 candles)")
    ret = np.log(candles["close"].to_numpy(dtype=float) / candles["open"].to_numpy(dtype=float))
    return time, ret


def build_releases(calendar, candles):
    """One row per release with its surprise, z, reaction and learned sign.

    calendar: needs columns server_time, event_id, importance, actual, forecast.
    candles:  needs columns time (candle open), open, close.
    Returned columns: server_time, event_id, importance, surprise,
    n_earlier (strictly earlier releases of the same event), s, z,
    reaction, reaction_close (close time of the reaction candle),
    n_sign (earlier releases used for the sign), g.
    """
    is_release = (
        calendar["importance"].isin(RELEASE_IMPORTANCE)
        & calendar["actual"].notna()
        & calendar["forecast"].notna()
        & calendar["server_time"].notna()
    )
    releases = calendar.loc[is_release, ["server_time", "event_id", "importance", "actual", "forecast"]]
    releases = releases.sort_values("server_time", kind="stable").reset_index(drop=True)
    count = len(releases)

    release_time = _times(releases["server_time"])
    surprise = (releases["actual"] - releases["forecast"]).to_numpy(dtype=float)

    # Reaction: the candle that contains the release (t <= T < t + 1 hour).
    candle_time, candle_ret = _candle_arrays(candles)
    hour_start = release_time.astype("datetime64[h]").astype("datetime64[ns]")
    reaction = np.full(count, np.nan)
    if len(candle_time) > 0 and count > 0:
        position = np.searchsorted(candle_time, hour_start, side="left")
        safe = np.minimum(position, len(candle_time) - 1)
        found = (position < len(candle_time)) & (candle_time[safe] == hour_start)
        reaction[found] = candle_ret[safe[found]]
    reaction_close = hour_start + HOUR

    n_earlier = np.zeros(count, dtype=int)
    s = np.full(count, np.nan)
    z = np.full(count, np.nan)
    n_sign = np.zeros(count, dtype=int)
    g = np.zeros(count)

    # The releases of one event, in time order (positions are ascending = time order).
    groups = releases.groupby("event_id", sort=False).indices if count > 0 else {}
    for rows in groups.values():
        rows = np.sort(np.asarray(rows))
        times = release_time[rows]
        values = surprise[rows]
        # Number of releases of this event with a strictly earlier time.
        earlier = np.searchsorted(times, times, side="left")
        n_earlier[rows] = earlier

        # --- z: scale by the spread of the EARLIER surprises only -------------
        for k in range(len(rows)):
            m = earlier[k]
            if m < MIN_EARLIER_FOR_Z:
                continue
            past = values[:m]
            if past.max() == past.min():      # no spread at all -> s is 0 -> left out
                continue
            spread = past.std(ddof=1)
            if not spread > 0:
                continue
            s[rows[k]] = spread
            z[rows[k]] = np.clip(values[k] / spread, -Z_CLIP, Z_CLIP)

        # --- g: sign learned from earlier releases whose candle had closed -----
        product = z[rows] * reaction[rows]        # NaN if z or the reaction is missing
        usable = ~np.isnan(product)
        closes = reaction_close[rows]
        for k in range(len(rows)):
            m = earlier[k]
            if m < MIN_EARLIER_FOR_SIGN:
                continue
            known = usable[:m] & (closes[:m] <= times[k])
            used = int(known.sum())
            n_sign[rows[k]] = used
            if used >= MIN_EARLIER_FOR_SIGN:
                g[rows[k]] = np.sign(product[:m][known].sum())

    out = releases[["server_time", "event_id", "importance"]].copy()
    out["surprise"] = surprise
    out["n_earlier"] = n_earlier
    out["s"] = s
    out["z"] = z
    out["reaction"] = reaction
    out["reaction_close"] = reaction_close
    out["n_sign"] = n_sign
    out["g"] = g
    return out


def news_features(candle_times, calendar, candles):
    """The seven news features for candles that open at `candle_times`.

    Pure function: it reads nothing from disk and changes none of its inputs.
    candle_times: pandas Series (or array) of candle OPEN times.
    calendar:     calendar rows with the corrected 'server_time' column.
    candles:      the clean H1 candles (time, open, close), sorted by time.
    Returns a DataFrame with column 'time' and the seven NEWS_FEATURES columns,
    one row per entry of candle_times, in the same order.
    """
    open_time = _times(candle_times)
    close_time = open_time + HOUR                 # decision time of the row

    releases = build_releases(calendar, candles)
    release_time = _times(releases["server_time"])
    z = releases["z"].to_numpy(dtype=float)
    g = releases["g"].to_numpy(dtype=float)
    abs_z = np.nan_to_num(np.abs(z), nan=0.0)     # releases without z add nothing
    signed = np.nan_to_num(g * z, nan=0.0)
    one = np.ones(len(releases))

    # Releases with T < close are known. searchsorted(side="left") gives the
    # number of releases with T strictly below the given time.
    known = np.searchsorted(release_time, close_time, side="left")

    def window_sum(values, hours):
        """Sum of `values` over releases with close - hours <= T < close."""
        total = np.concatenate([[0.0], np.cumsum(values)])
        before_window = np.searchsorted(release_time, close_time - hours * HOUR, side="left")
        return total[known] - total[before_window]

    out = pd.DataFrame({"time": pd.to_datetime(pd.Series(candle_times)).to_numpy()})
    out["news_abs_z_4h"] = window_sum(abs_z, 4)
    out["news_abs_z_24h"] = window_sum(abs_z, 24)
    out["news_signed_4h"] = window_sum(signed, 4)
    out["news_signed_24h"] = window_sum(signed, 24)

    # Reaction features: candles that contain at least one HIGH-importance row.
    candle_time, candle_ret = _candle_arrays(candles)
    high = calendar.loc[(calendar["importance"] == "HIGH") & calendar["server_time"].notna(), "server_time"]
    high_hours = np.unique(_times(high).astype("datetime64[h]").astype("datetime64[ns]"))
    is_news_candle = np.isin(candle_time, high_hours)
    news_return = np.where(is_news_candle, candle_ret, 0.0)
    total = np.concatenate([[0.0], np.cumsum(news_return)])
    # Last candle that opened at or before the row's candle (-1 if there is none).
    last = np.searchsorted(candle_time, open_time, side="right") - 1

    def candle_sum(n_candles):
        """Sum of the news-candle returns over the last n closed candles."""
        after = last + 1
        first = np.maximum(after - n_candles, 0)
        return total[after] - total[first]

    out["news_reaction_4h"] = candle_sum(4)
    out["news_reaction_24h"] = candle_sum(24)
    out["news_count_24h"] = window_sum(one, 24)
    return out[["time"] + NEWS_FEATURES]


# ---------------------------------------------------------------------------
# Self-test on hand-made data (python features_news.py)
# ---------------------------------------------------------------------------
def _slow_reference(candle_times, calendar, candles):
    """The same seven features, written as plain loops straight from the definitions.

    Slow on purpose. Only used by the self-test to check the fast function.
    """
    hour = pd.Timedelta(hours=1)
    candle_list = [(pd.Timestamp(t), float(o), float(c))
                   for t, o, c in zip(candles["time"], candles["open"], candles["close"])]
    candle_ret = {t: np.log(c / o) for t, o, c in candle_list}

    releases = []
    for row in calendar.itertuples(index=False):
        if row.importance in RELEASE_IMPORTANCE and pd.notna(row.actual) and pd.notna(row.forecast):
            releases.append({"T": pd.Timestamp(row.server_time), "event": row.event_id,
                             "surprise": float(row.actual) - float(row.forecast)})
    for k in releases:
        past = [j["surprise"] for j in releases if j["event"] == k["event"] and j["T"] < k["T"]]
        k["z"] = None
        if len(past) >= MIN_EARLIER_FOR_Z and max(past) != min(past):
            spread = float(np.std(past, ddof=1))
            if spread > 0:
                k["z"] = float(min(max(k["surprise"] / spread, -Z_CLIP), Z_CLIP))
        k["r"] = candle_ret.get(k["T"].floor("h"))
        k["r_close"] = k["T"].floor("h") + hour
    for k in releases:
        products = [j["z"] * j["r"] for j in releases
                    if j["event"] == k["event"] and j["T"] < k["T"]
                    and j["z"] is not None and j["r"] is not None and j["r_close"] <= k["T"]]
        k["g"] = float(np.sign(sum(products))) if len(products) >= MIN_EARLIER_FOR_SIGN else 0.0

    high_hours = {pd.Timestamp(row.server_time).floor("h")
                  for row in calendar.itertuples(index=False) if row.importance == "HIGH"}

    rows = []
    for t in candle_times:
        t = pd.Timestamp(t)
        close = t + hour
        row = {"time": t}
        for hours in (4, 24):
            window = [k for k in releases if close - hours * hour <= k["T"] < close]
            row[f"news_abs_z_{hours}h"] = sum(abs(k["z"]) for k in window if k["z"] is not None)
            row[f"news_signed_{hours}h"] = sum(k["g"] * k["z"] for k in window if k["z"] is not None)
            closed = [c for c in candle_list if c[0] <= t][-hours:]
            row[f"news_reaction_{hours}h"] = sum(candle_ret[c[0]] for c in closed if c[0] in high_hours)
        row["news_count_24h"] = len([k for k in releases if close - 24 * hour <= k["T"] < close])
        rows.append(row)
    return pd.DataFrame(rows)[["time"] + NEWS_FEATURES]


def _hourly_candles(start, hours, seed=0, skip=()):
    """Hand-made candles: one per hour from `start`, with made-up prices."""
    rng = np.random.default_rng(seed)
    times = [pd.Timestamp(start) + pd.Timedelta(hours=i) for i in range(hours)]
    times = [t for t in times if t not in set(skip)]
    open_ = 2000 + rng.normal(0, 5, len(times)).cumsum()
    close = open_ + rng.normal(0, 3, len(times))
    return pd.DataFrame({"time": times, "open": open_, "close": close})


def _calendar(rows):
    """Hand-made calendar. rows = (server_time, event_id, importance, actual, forecast)."""
    table = pd.DataFrame(rows, columns=["server_time", "event_id", "importance", "actual", "forecast"])
    table["server_time"] = pd.to_datetime(table["server_time"])
    return table


def _row(features, time):
    return features.loc[features["time"] == pd.Timestamp(time)].iloc[0]


def self_test():
    checks = 0

    def check(condition, message):
        nonlocal checks
        if not condition:
            raise AssertionError(message)
        checks += 1

    # ------------------------------------------------------------------ test 1
    # A release is used only if T < candle close. Window edges at 4 and 24 hours.
    candles = _hourly_candles("2030-01-07 00:00", 24 * 40)
    rows = []
    for day in range(9):          # 9 daily warm-up releases at 12:30 -> the 9th is the first with a z
        rows.append((pd.Timestamp("2030-01-08 12:30") + pd.Timedelta(days=day), 1, "MODERATE", 1.0 + day % 3, 1.0))
    calendar = _calendar(rows)
    releases = build_releases(calendar, candles)
    check(releases["z"].isna().sum() == 8 and releases["z"].notna().sum() == 1, "the first 8 releases must have no z")
    last_time = releases["server_time"].iloc[-1]          # 2030-01-16 12:30
    z_last = releases["z"].iloc[-1]
    expected = (rows[-1][3] - 1.0) / np.std([r[3] - 1.0 for r in rows[:8]], ddof=1)
    check(abs(z_last - np.clip(expected, -5, 5)) < 1e-12, "z must be surprise / std of the 8 earlier surprises")
    features = news_features(candles["time"], calendar, candles)
    check(abs(_row(features, "2030-01-16 11:00")["news_abs_z_4h"]) == 0, "a release after the close was used")
    check(abs(_row(features, "2030-01-16 12:00")["news_abs_z_4h"] - abs(z_last)) < 1e-12,
          "a release inside the candle (12:30, close 13:00) must be used")
    # window [close - 4h, close): 12:30 is inside for closes 13:00 ... 16:00 (candles 12:00 ... 15:00)
    check(abs(_row(features, "2030-01-16 15:00")["news_abs_z_4h"] - abs(z_last)) < 1e-12, "4h window, last candle inside")
    check(_row(features, "2030-01-16 16:00")["news_abs_z_4h"] == 0, "4h window must end after 4 hours")
    check(abs(_row(features, "2030-01-17 11:00")["news_abs_z_24h"] - abs(z_last)) < 1e-12, "24h window, last candle inside")
    check(_row(features, "2030-01-17 12:00")["news_abs_z_24h"] == 0, "24h window must end after 24 hours")
    check(_row(features, "2030-01-16 12:00")["news_count_24h"] == 1,
          "count at close 13:00: today 12:30 only (yesterday 12:30 is 24.5 hours back)")
    check(_row(features, "2030-01-16 11:00")["news_count_24h"] == 1,
          "count at close 12:00: yesterday 12:30 only (today 12:30 is not known yet)")
    check(_row(features, "2030-01-08 11:00")["news_count_24h"] == 0, "count before the first release must be 0")

    # Releases exactly on the hour: T equal to a candle close is NOT known to that candle.
    rows_on_hour = [(pd.Timestamp("2030-01-08 14:00") + pd.Timedelta(days=d), 2, "HIGH", float(d % 4), 1.0) for d in range(9)]
    calendar_on_hour = _calendar(rows_on_hour)
    features = news_features(candles["time"], calendar_on_hour, candles)
    z_hour = build_releases(calendar_on_hour, candles)["z"].iloc[-1]
    check(z_hour != 0 and not np.isnan(z_hour), "test data problem")
    check(_row(features, "2030-01-16 13:00")["news_abs_z_4h"] == 0, "T == close (14:00) must not be used by the 13:00 candle")
    check(abs(_row(features, "2030-01-16 14:00")["news_abs_z_4h"] - abs(z_hour)) < 1e-12, "T == open of the candle must be used")
    check(abs(_row(features, "2030-01-16 17:00")["news_abs_z_4h"] - abs(z_hour)) < 1e-12,
          "edge: T == close - 4h (close 18:00) is inside the window")
    check(_row(features, "2030-01-16 18:00")["news_abs_z_4h"] == 0, "edge: T == close - 5h is outside the window")
    check(abs(_row(features, "2030-01-17 13:00")["news_abs_z_24h"] - abs(z_hour)) < 1e-12,
          "edge: T == close - 24h is inside the window")
    check(_row(features, "2030-01-17 14:00")["news_abs_z_24h"] == 0, "edge: T == close - 25h is outside the window")
    check(_row(features, "2030-01-16 13:00")["news_reaction_4h"] ==
          _row(news_features(candles["time"], calendar_on_hour.iloc[:-1], candles), "2030-01-16 13:00")["news_reaction_4h"],
          "the reaction of a candle that has not closed was used")

    # ------------------------------------------------------------------ test 2
    # z and g never change when LATER releases (or the release's own candle) change.
    rows = [(pd.Timestamp("2030-01-08 15:30") + pd.Timedelta(days=d), 3, "HIGH", float((d * 7) % 5) - 2.0, 0.25)
            for d in range(30)]
    calendar = _calendar(rows)
    base = build_releases(calendar, candles)
    changed_rows = list(rows)
    changed_rows[20] = (rows[20][0], 3, "HIGH", 999.0, 0.25)       # a huge surprise at release 20
    changed = build_releases(_calendar(changed_rows), candles)
    check(base["z"].iloc[:20].equals(changed["z"].iloc[:20]), "an earlier z changed when a later surprise changed")
    check(base["s"].iloc[20] == changed["s"].iloc[20], "a release's own surprise entered its own s")
    check(base["g"].iloc[:21].equals(changed["g"].iloc[:21]), "an earlier g changed when a later surprise changed")
    check(not base["s"].iloc[21:].equals(changed["s"].iloc[21:]), "later s must react to the changed surprise")

    # Change the candle of release 22: g of releases 0..22 must stay, later ones may change.
    candles_changed = candles.copy()
    hit = candles_changed["time"] == rows[22][0].floor("h")
    candles_changed.loc[hit, "close"] = candles_changed.loc[hit, "open"] * 1.5
    changed = build_releases(calendar, candles_changed)
    check(base["g"].iloc[:23].equals(changed["g"].iloc[:23]), "g used the release's own or a later reaction candle")
    check(base["z"].equals(changed["z"]), "z must not depend on candles")

    # ------------------------------------------------------------------ test 3
    # g needs 12 earlier releases with z and reaction, and their candle must have closed.
    # Event 4: 8 warm-up releases (no z), then 12 with z and reaction +, so the sum is positive.
    candles = _hourly_candles("2030-01-07 00:00", 24 * 40)
    candles["close"] = candles["open"] * 1.001                     # every candle goes up
    rows = []
    for d in range(8):                                             # warm-up, alternating surprises
        rows.append((pd.Timestamp("2030-01-08 15:30") + pd.Timedelta(days=d), 4, "HIGH", 1.0 if d % 2 else -1.0, 0.0))
    for d in range(8, 20):                                         # 12 positive surprises on up candles
        rows.append((pd.Timestamp("2030-01-08 15:30") + pd.Timedelta(days=d), 4, "HIGH", 1.0, 0.0))
    day = pd.Timestamp("2030-01-08") + pd.Timedelta(days=20)
    rows.append((day + pd.Timedelta(hours=15, minutes=10), 4, "HIGH", 1.0, 0.0))    # release A
    rows.append((day + pd.Timedelta(hours=15, minutes=40), 4, "HIGH", 1.0, 0.0))    # release B, same candle as A
    rows.append((day + pd.Timedelta(hours=16, minutes=0), 4, "HIGH", 1.0, 0.0))     # release C, at A's candle close
    rows.append((day + pd.Timedelta(days=1, hours=15, minutes=30), 4, "HIGH", 1.0, 0.0))   # release D
    # Make A's candle fall very hard: once it counts, the learned sign flips to -1.
    hit = candles["time"] == day + pd.Timedelta(hours=15)
    candles.loc[hit, "close"] = candles.loc[hit, "open"] * 0.5
    calendar = _calendar(rows)
    releases = build_releases(calendar, candles)
    g = releases["g"].to_numpy()
    check((g[:20] == 0).all(), "g must be 0 with fewer than 12 earlier usable releases")
    check(releases["n_sign"].iloc[19] == 11, "release 20 has only 11 earlier releases with a z")
    check(g[20] == 1, "release A: 12 earlier usable releases, all positive -> g = +1")
    check(g[21] == 1, "release B must not use A: A's reaction candle had not closed at 15:40")
    check(releases["n_sign"].iloc[21] == 12, "release B must count 12 usable earlier releases, not 13")
    check(g[22] == -1, "release C (16:00) may use A and B: their candle closed at 16:00")
    check(g[23] == -1, "release D must use A's reaction (candle closed long ago)")
    features = news_features(candles["time"], calendar, candles)
    z = releases["z"].to_numpy()
    row = _row(features, day + pd.Timedelta(hours=15))
    check(abs(row["news_signed_4h"] - (g[20] * z[20] + g[21] * z[21])) < 1e-12, "news_signed_4h is the sum of g * z")
    check(abs(row["news_abs_z_4h"] - (abs(z[20]) + abs(z[21]))) < 1e-12, "news_abs_z_4h is the sum of |z|")

    # ------------------------------------------------------------------ test 4
    # Reaction features: HIGH rows only, each candle once, counted in candles (not hours).
    weekend = [pd.Timestamp("2030-01-12 00:00") + pd.Timedelta(hours=i) for i in range(48)]
    candles = _hourly_candles("2030-01-07 00:00", 24 * 14, seed=3, skip=weekend)
    ret = dict(zip(candles["time"], np.log(candles["close"] / candles["open"])))
    calendar = _calendar([
        ("2030-01-09 10:15", 5, "HIGH", np.nan, np.nan),      # speech: no actual, still a news candle
        ("2030-01-09 10:45", 6, "HIGH", 1.0, 2.0),            # same candle: must be counted once
        ("2030-01-09 12:30", 7, "MODERATE", 1.0, 2.0),        # not HIGH: no news candle
        ("2030-01-11 22:30", 8, "HIGH", 1.0, 2.0),            # Friday evening, before the weekend gap
        ("2030-01-12 10:00", 9, "HIGH", 1.0, 2.0),            # Saturday: no candle, no reaction
    ])
    features = news_features(candles["time"], calendar, candles)
    r10 = ret[pd.Timestamp("2030-01-09 10:00")]
    check(_row(features, "2030-01-09 09:00")["news_reaction_4h"] == 0, "reaction used before the candle closed")
    check(abs(_row(features, "2030-01-09 10:00")["news_reaction_4h"] - r10) < 1e-12, "news candle counted once")
    check(abs(_row(features, "2030-01-09 13:00")["news_reaction_4h"] - r10) < 1e-12, "4 candles: 10, 11, 12, 13")
    check(_row(features, "2030-01-09 14:00")["news_reaction_4h"] == 0, "4-candle window must end")
    check(abs(_row(features, "2030-01-10 09:00")["news_reaction_24h"] - r10) < 1e-12, "24 candles: last one inside")
    check(abs(_row(features, "2030-01-10 10:00")["news_reaction_24h"]) < 1e-12, "24-candle window must end")
    r22 = ret[pd.Timestamp("2030-01-11 22:00")]
    # Friday 22:00 and 23:00, then Monday 00:00 and 01:00 are 4 candles in a row in the file.
    check(abs(_row(features, "2030-01-14 01:00")["news_reaction_4h"] - r22) < 1e-12, "window counts candles across the weekend")
    check(abs(_row(features, "2030-01-14 02:00")["news_reaction_4h"]) < 1e-12, "5th candle after the news candle")
    releases = build_releases(calendar, candles)
    saturday = releases[releases["server_time"] == pd.Timestamp("2030-01-12 10:00")]
    check(len(saturday) == 1 and saturday["reaction"].isna().all(), "a release with no candle must have no reaction")
    check(_row(features, "2030-01-14 00:00")["news_count_24h"] == 0, "Saturday 10:00 is more than 24 hours before Monday 01:00")
    check(_row(features, "2030-01-11 23:00")["news_count_24h"] == 1, "Friday 22:30 release counted")

    # ------------------------------------------------------------------ test 5
    # Fast function against the slow loop version on random hand-made data.
    rng = np.random.default_rng(7)
    start = pd.Timestamp("2030-03-04 00:00")
    weekend = [start + pd.Timedelta(days=5 + 7 * w, hours=h) for w in range(12) for h in range(48)]
    candles = _hourly_candles(start, 24 * 80, seed=11, skip=weekend)
    rows = []
    for _ in range(900):
        minute = int(rng.choice([0, 0, 15, 30, 30, 45]))
        when = start + pd.Timedelta(days=int(rng.integers(0, 80)), hours=int(rng.integers(0, 24)), minutes=minute)
        event = int(rng.integers(1, 9))
        importance = str(rng.choice(["HIGH", "MODERATE", "MODERATE", "LOW", "NONE"]))
        actual = np.nan if rng.random() < 0.15 else float(np.round(rng.normal(0, 1), 1))
        forecast = np.nan if rng.random() < 0.20 else float(np.round(rng.normal(0, 0.5), 1))
        if event == 8:                         # an event whose surprise never varies (s = 0)
            actual, forecast = 2.0, 1.5
        rows.append((when, event, importance, actual, forecast))
    calendar = _calendar(rows).sort_values("server_time", kind="stable").reset_index(drop=True)
    fast = news_features(candles["time"], calendar, candles)
    slow = _slow_reference(candles["time"], calendar, candles)
    for name in NEWS_FEATURES:
        difference = float(np.abs(fast[name].to_numpy() - slow[name].to_numpy()).max())
        check(difference < 1e-9, f"{name}: fast and slow versions differ by {difference}")
        check(float(np.abs(slow[name]).sum()) > 0, f"{name}: the random test never exercised this feature")
    releases = build_releases(calendar, candles)
    check(releases.loc[releases["event_id"] == 8, "z"].isna().all(), "an event with s = 0 must have no z")
    check(releases["z"].abs().max() <= Z_CLIP, "z must be clipped to [-5, 5]")
    check((releases["g"] != 0).any() and (releases["g"] == 0).any(), "random test needs both g = 0 and g != 0")

    # Cutting the future off must not change any row that was already closed.
    cut = start + pd.Timedelta(days=50, hours=9)
    past_calendar = calendar[calendar["server_time"] < cut]
    past_candles = candles[candles["time"] + pd.Timedelta(hours=1) <= cut].reset_index(drop=True)
    again = news_features(past_candles["time"], past_calendar, past_candles)
    before = fast.iloc[: len(again)].reset_index(drop=True)
    check(before["time"].equals(again["time"]), "test data problem")
    for name in NEWS_FEATURES:
        check(np.array_equal(before[name].to_numpy(), again[name].to_numpy()),
              f"{name}: a closed row changed when the future was cut off (look-ahead)")

    # The function must not change its inputs.
    calendar_copy, candles_copy = calendar.copy(), candles.copy()
    news_features(candles["time"], calendar, candles)
    check(calendar.equals(calendar_copy) and candles.equals(candles_copy), "inputs were modified")

    print(f"features_news self-test: all {checks} checks passed.")


if __name__ == "__main__":
    self_test()

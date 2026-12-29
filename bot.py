"""PART 9 - the trading bot with a DEMO order sender (Phase 13b).

WHEN CAN AN ORDER GO OUT?
    Only from three functions: Bot.place_order() (entries), Bot.close_position()
    (exits) and Bot.move_stop_to_breakeven() (moves the stop loss of our own position
    to its entry price; it opens and closes nothing). They are the only places in
    this project that call the MT5 send function. Before EVERY send, all re-check four gates:
        1. the account is a DEMO account
        2. DRY_RUN (below) is False
        3. the --live-demo command-line flag was given
        4. the server is the server named in models/models.json
    and an ENTRY has a fifth gate:
        5. no file named STOP exists in the project folder
    Any gate closed: the reason is logged and nothing is sent.
    Then the hard limits (constants below, asserted again on the lines before
    the send): volume at most 0.01 lot; for an ENTRY at most 1 open position
    with our magic number and at most 12 orders sent per server day; for an
    EXIT at most 30 close attempts per server day.
    mt5.order_check (which places nothing) runs before every send.

THE STOP FILE AND THE 12-PER-DAY LIMIT BLOCK NEW ENTRIES ONLY.
    An exit (closing a position that carries our magic number) is never blocked
    by them, because closing reduces risk. An exit still needs gates 1 to 4,
    and at most 30 close orders are sent per server day (runaway protection).

DRY_RUN = True in this file is the master switch: while it is True nothing can
be sent, whatever flag is given and whatever script calls the bot.

THE DIRECTION MODEL HAS NO PROVEN EDGE. It is used only so that the bot has a
signal with which to exercise the machinery. It is not a reason to trade.

ONE CYCLE (runs after every closed H1 candle)
    0. STOP file   if a file named STOP exists: no new entry. A position of ours
                   is still closed at its time exit (step 4).
    1. Health      MT5 reachable, logged in, DEMO account, same server as the
                   models, symbol tradable, algo trading allowed. Any failure:
                   no trading, the reason is logged, retry with backoff.
    2. Fresh data  the newest closed candle is the expected one and under 90
                   minutes old, no unexpected gap in the recent history, the
                   calendar file is under 3 hours old and has future events.
                   Otherwise: skip with the reason "stale data".
    3. Reconcile   positions in MT5 with our magic number are the source of
                   truth. A position that MT5 has and the database does not is
                   adopted ("adopted after restart"). A trade that the database
                   has and MT5 no longer has (stopped out while the bot was
                   down) gets its exit recorded from the deal history; no close
                   is sent for it. If the history does not show that exit, or
                   the reconciliation itself fails: no new entry (the database
                   and MT5 disagree), exits go on. One position at most. One
                   decision per candle time (unique key in SQLite), so a
                   restart cannot repeat a candle.
    4. Position open:  close it at the close of its 4th candle (also if the bot
                       was down when that time passed), and in any case in the
                       last hour before the Friday close. The stop loss is on
                       the server from the moment of entry.
                       AN EXIT IS NOT HELD BACK by the STOP file, the 12-per-day
                       limit, the one-decision-per-candle key (a run that died
                       before it sent the close, a close that failed, or a dry
                       run by hand may hold it), candles that cannot be read
                       or a candle history that is behind the ticks (the hold
                       time is then counted by the clock), a failed
                       reconciliation, or a PC clock that is behind the server.
                       What does hold it back: the four gates and the 30 close
                       attempts per day, a failed health check (step 1), and a
                       database that cannot be written (every send is recorded
                       before it goes out).
    5. No position:    build the features with the SAME functions as the offline
                       pipeline, predict, apply the risk rules, call place_order().
                       No entry whose time exit would come later than 1 hour
                       before the Friday close ("would be held over the weekend").

Run:
    python bot.py --once        process the newest closed candle and exit (dry run)
    python bot.py               loop: one cycle per closed H1 candle (dry run)
    python bot.py --live-demo   the same loop; orders go to the DEMO account,
                                but only if DRY_RUN below is False
"""
import argparse
import json
import logging
import math
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

import patterns                                          # chart patterns as a direction signal (--strategy)
import risk
from calendar_check import last_sunday, to_server_time   # same clock correction as the offline pipeline
from experiment3 import calendar_features                # the 4 calendar features, offline function
from features import build_features                      # the 27 price/time features, offline function

PROJECT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Settings. Fixed.
# ---------------------------------------------------------------------------
DRY_RUN = False         # MASTER SWITCH. While this is True nothing can be sent, by any code path.
MAX_LOT = 0.01          # fixed lot cap: lot = min(position_size, MAX_LOT)
MAGIC = 86130081        # unique magic number: marks the positions that belong to this bot

# Hard limits of the order sender. Each is checked before every send it applies to (see
# each line) and asserted again just before that send. They are not settings.
MAX_VOLUME = 0.01             # a request with a larger volume is never sent
MAX_OPEN_POSITIONS = 1        # open positions with our magic number
MAX_ORDERS_PER_DAY = 12       # orders sent per server day (entries, exits, retries): protection against a
                              # runaway loop. Once it is reached no NEW ENTRY is sent; exits are still allowed
MAX_CLOSE_ATTEMPTS_PER_DAY = 30   # close orders sent per server day: the runaway protection for exits
MAX_STOP_MOVES_PER_DAY = 5    # stop-loss changes (the break-even move) sent per server day
DEVIATION_POINTS = 30         # slippage allowed in a request, in points
STOP_FILE = PROJECT_DIR / "STOP"     # create this file (any content): no new entry is opened (exits still happen)

assert MAX_VOLUME <= 0.01, "the volume limit must never be raised above 0.01 lot"
assert MAX_LOT <= MAX_VOLUME, "the lot cap cannot be above the volume limit"
assert MAX_OPEN_POSITIONS == 1, "the bot is built for one open position"
assert MAX_ORDERS_PER_DAY <= 12, "the daily order limit must never be raised above 12"
assert MAX_CLOSE_ATTEMPTS_PER_DAY <= 30, "the daily limit of close attempts must never be raised above 30"
assert MAX_STOP_MOVES_PER_DAY <= 5, "the daily limit of stop changes must never be raised above 5"

# The weekend rule: no trade may be held over the weekend.
#
# FRIDAY_CLOSE_HOUR is the server hour at which the gold market closes on a Friday.
# Evidence: the candle history of this server, data/xauusd_h1.csv (50,000 H1 candles,
# 2018-06-26 to 2026-12-24, 432 Fridays, no candle on any Saturday or Sunday).
#   - Since 2026-04-06 no candle opens at server hour 23 on any day (0 of 4,145 candles).
#     On the 37 Fridays from 2026-04-10 to 2026-12-18 the last candle opens at 22:00 on
#     34 (so the market closes at 23:00) and earlier on 3 (20:00, 20:00, 21:00: holidays).
#   - Before that (395 Fridays, 2018-06-29 to 2026-03-27) the last candle opened at 23:00
#     on 356 (close at 24:00), at 22:00 on 28 (the weeks in which the US and Europe have
#     changed their clocks on different dates) and earlier on 11 (holidays).
# 23 is the usual close now, and the earlier of the two schedules, so it is the safe one.
# A Friday that closes early (a holiday, 14 of the 432) cannot be known from this constant.
FRIDAY_CLOSE_HOUR = 23        # Friday: the market closes for the weekend at 23:00 server time
WEEKEND_MARGIN_HOURS = 1      # a trade must be out at least this long before the Friday close

# The nightly break: the server hours in which no H1 candle of gold opens, Monday to Friday.
# Evidence, same file: of the 4,145 candles since 2026-04-06 (189 trading days) none opens at
# hour 23 and 5 open at hour 0; every other hour from 1 to 22 has a candle on 182 to 189 days.
# So the market is closed from 23:00 to 01:00. (Before April 2026 the break was hour 0 only.)
# Used only to count the hold time by the clock when the candles cannot be read: on one of
# the rare days with a candle in hour 0 that count is 1 too low, and the exit 1 hour late.
NIGHT_BREAK_HOURS = (23, 0)

# The terminal folder where ExportCalendarEA writes its file.
LIVE_CALENDAR_FILE = (Path.home() / "AppData" / "Roaming" / "MetaQuotes" / "Terminal"
                      / "D0E8209F77C8CF37AD8BF550E51FF075" / "MQL5" / "Files" / "calendar_usd_live.csv")

RISK = risk.RiskConfig()   # the Part 7 settings, unchanged
HOUR = pd.Timedelta(hours=1)


@dataclass(frozen=True)
class BotConfig:
    dry_run: bool = DRY_RUN
    live_demo: bool = False                 # the --live-demo command-line flag
    strategy: str = "model"                 # --strategy: "model" (the direction model) or a pattern name of patterns.py
    take_profit_r: float = 0.0              # --tp-r: take profit at this many stop distances from the entry. 0 = no take profit
    stop_usd: float = 0.0                   # --sl-usd: a fixed stop distance in USD of price. 0 = from the volatility model
    stop_atr: float = 0.0                   # --sl-atr: the stop distance as a multiple of ATR(14) of the H1 candles. 0 = not used
    hold_candles: int = RISK.hold_candles   # --hold-candles: time exit after this many closed candles. 0 = no time exit:
                                            # the trade ends at its take profit, its stop loss or the weekend exit
    breakeven_r: float = 0.0                # --breakeven-r: when the trade is ahead by this many times its risk, the stop
                                            # loss is moved to the entry price. 0 = never (the default)
    lock_r: float = 0.0                     # --lock-r: with breakeven_r, the stop goes to entry + this many times the risk
                                            # (a part of the profit is locked). 0 = exactly the entry price
    watch_seconds: float = 30               # with breakeven_r: how often the open position is looked at between two candles
    max_lot: float = MAX_LOT
    magic: int = MAGIC
    lookback_candles: int = 1500            # candles used to build the features (see build_live_features)
    gap_check_candles: int = 250            # recent history that must have no unexpected gap
    max_candle_age_minutes: float = 90      # newest closed candle: under 90 minutes since it opened
    max_calendar_age_hours: float = 3       # calendar file: under 3 hours old
    max_spread_multiple: float = 3          # current spread at most 3 x typical spread
    max_tick_age_seconds: float = 300       # no tick for 5 minutes = market closed
    max_clock_skew_seconds: float = 60      # PC clock versus server tick time
    max_requote_retries: int = 2            # at most 2 retries with a fresh price
    deviation_points: int = DEVIATION_POINTS   # slippage allowed in the request, in points
    confirm_retries: int = 3                # after a send: look for the position up to 1 + 3 times
    confirm_retry_seconds: float = 0.5
    history_retries: int = 3                # MT5 sometimes returns old candles on the first call
    history_retry_seconds: float = 2.0
    model_dir: Path = PROJECT_DIR / "models"
    db_file: Path = PROJECT_DIR / "data" / "bot.db"
    log_file: Path = PROJECT_DIR / "logs" / "bot.log"
    calendar_file: Path = LIVE_CALENDAR_FILE
    stop_file: Path = STOP_FILE


class MT5Error(Exception):
    """An MT5 call returned nothing: connection lost, terminal closed, ..."""


class StaleData(Exception):
    """The data is not fresh enough to decide on."""


@dataclass
class Decision:
    action: str                 # SKIP, NO_TRADE, HOLD, OPEN_LONG, OPEN_SHORT, CLOSE
    reason: str
    candle_time: object = None  # the candle this decision used up (None: no candle was used up)
    final: bool = False         # True: nothing more to do until the next candle
    details: dict = field(default_factory=dict)


@dataclass
class OrderOutcome:
    status: str                 # DRY_RUN, REFUSED_..., CHECK_FAILED, FILLED, PARTIAL, UNCONFIRMED, REJECTED, NO_ANSWER, ALREADY_CLOSED
                                # and for the break-even move: NOT_DUE, MOVED
    attempts: int = 0           # how many times a request was really sent
    check_retcode: object = None
    check_comment: str = ""
    volume_filled: float = 0.0
    fill_price: float = math.nan
    slippage_points: float = math.nan
    retcode: object = None
    comment: str = ""
    spread_points: object = None    # the spread at the moment of the (last) send
    position_ticket: object = None
    confirmed: bool = False         # True: positions_get showed the result


# ---------------------------------------------------------------------------
# Pure helpers (no MT5, no files): easy to test
# ---------------------------------------------------------------------------
def utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def server_utc_offset_hours(utc):
    """Hours to add to UTC to get this server's time.

    MetaQuotes-Demo candles are UTC+2 in winter and UTC+3 in European summer
    time (found in Part 4, calendar_check.py). Europe changes its clocks at
    01:00 UTC on the last Sunday of March and of October.
    The bot cross-checks this against the time of the last tick in every cycle.
    """
    utc = pd.Timestamp(utc)
    start = last_sunday(utc.year, 3) + HOUR
    end = last_sunday(utc.year, 10) + HOUR
    return 3 if start <= utc < end else 2


def clean_candles(raw):
    """The same cleaning as prepare.py, for candles that come straight from MT5.

    prepare.py: drop real_volume, gap_hours = hours since the previous candle,
    after_gap = gap_hours > 1. (prepare.py is a script, so its three lines are
    repeated here; the feature-parity test checks that the result is the same.)
    """
    df = pd.DataFrame(raw).copy()
    if not pd.api.types.is_datetime64_any_dtype(df["time"]):
        df["time"] = pd.to_datetime(df["time"], unit="s")       # server time, no timezone conversion
    df["time"] = df["time"].astype("datetime64[us]")
    df = df.drop(columns=["real_volume"], errors="ignore")
    for column in ["tick_volume", "spread"]:
        df[column] = df[column].astype("int64")
    df = df.sort_values("time").reset_index(drop=True)
    df["gap_hours"] = df["time"].diff().dt.total_seconds() / 3600
    df["after_gap"] = df["gap_hours"] > 1
    return df


def build_live_features(candles, events):
    """Features for every row of `candles` (cleaned, closed candles, oldest first).

    Uses the SAME functions as the offline pipeline: features.build_features and
    experiment3.calendar_features. The last row is the candle the bot decides on.

    Why a long window: RSI, ATR and MACD are exponential averages that remember
    the whole history. Offline they start at the first candle of the file; here
    they start at the first candle of the window. After 1,500 candles the
    difference is far below 1e-9 (measured by the feature-parity test).
    """
    data = build_features(candles)
    cal = calendar_features(candles["time"], events)
    for name in [c for c in cal.columns if c != "time"]:
        data[name] = cal[name].to_numpy()
    return data


def read_calendar(path):
    """Read a calendar CSV exactly like calendar_check.load_calendar, plus the clock correction."""
    calendar = pd.read_csv(path)
    calendar["time"] = pd.to_datetime(calendar["time"], format="%Y.%m.%d %H:%M:%S")
    calendar = calendar.sort_values("time").reset_index(drop=True)
    return to_server_time(calendar)


def high_impact_times(calendar):
    """Sorted server times of the HIGH-importance events (as calendar_check.load_high_impact_times)."""
    high = calendar[calendar["importance"] == "HIGH"]
    return high["server_time"].sort_values().reset_index(drop=True).to_numpy()


def check_candles(candles, server_now, cfg):
    """Return (True, "") if the candle history is fresh and complete, else (False, reason)."""
    if len(candles) < cfg.lookback_candles:
        return False, f"only {len(candles)} closed candles available, {cfg.lookback_candles} needed"
    newest = candles["time"].iloc[-1]
    expected = server_now.floor("h") - HOUR
    if newest != expected:
        return False, (f"newest closed candle is {newest}, expected {expected} "
                       "(market closed, weekend, or history not updated)")
    age_minutes = (server_now - newest).total_seconds() / 60
    if age_minutes >= cfg.max_candle_age_minutes:
        return False, f"newest closed candle {newest} is {age_minutes:.0f} minutes old (limit {cfg.max_candle_age_minutes:.0f})"
    # Unexpected gap = candles missing INSIDE a server day. On this server every
    # normal closure (daily break, weekend, holiday) runs across a server midnight:
    # 2,194 of the 2,201 gaps in the 8.5 years of history do. The other 7 are holes.
    recent = candles.tail(cfg.gap_check_candles)
    time_ = recent["time"]
    hole = (time_.diff() > HOUR) & (time_.dt.normalize() == time_.shift(1).dt.normalize())
    if hole.any():
        after = time_[hole].iloc[-1]
        return False, f"unexpected gap in the candle history: candles are missing just before {after}"
    return True, ""


def held_over_weekend(entry_time, hold_candles=RISK.hold_candles):
    """True if a trade opened now could still be open less than 1 hour before the Friday close.

    A trade opened in server hour h has its time exit when its 4th candle closes,
    at hour h + 4. That exit must come at least WEEKEND_MARGIN_HOURS before
    FRIDAY_CLOSE_HOUR: on a Friday the last entry hour is 18 (exit at 22:00,
    close at 23:00). An entry from Monday to Thursday always has its time exit
    before the Friday close.

    With another hold time (--hold-candles) the same rule is used with that number. With no
    time exit at all (0) there is no entry on a Friday. A trade from Monday to Thursday that
    is still open in the last hour before the Friday close is closed by the weekend exit.
    """
    if entry_time.day_of_week != 4:
        return False
    if hold_candles <= 0:
        return True
    return entry_time.hour + hold_candles > FRIDAY_CLOSE_HOUR - WEEKEND_MARGIN_HOURS


def open_market_hours(start, end):
    """How many whole server hours from `start` to `end` (both on the hour) the gold market is
    usually open: every hour except the nightly break and the weekend. This is the number of
    H1 candles that close in that time. Used only when the candles themselves cannot be read.
    """
    hours = 0
    hour = start
    while hour < end:
        if hour.hour not in NIGHT_BREAK_HOURS and hour.day_of_week < 5:
            hours += 1
        hour += HOUR
    return hours


def weekend_exit_due(server_now):
    """True from the last hour before the Friday close on: a position still open now is closed, whatever its age."""
    return server_now.day_of_week == 4 and server_now.hour >= FRIDAY_CLOSE_HOUR - WEEKEND_MARGIN_HOURS


def update_peak_and_kill(peak_equity, kill_switch, equity):
    """FIX 1 from Report 7: the kill switch is measured from the PEAK equity.

    Returns (new peak, kill switch). The switch trips when equity is 10% below
    the highest equity seen, and it never switches back on by itself.
    """
    peak_equity = max(peak_equity, equity)
    if equity <= peak_equity * (1 - RISK.kill_switch_drawdown):
        kill_switch = True
    return peak_equity, kill_switch


def daily_limit_allows(day_start_equity, equity, new_trade_risk_usd):
    """FIX 2 from Report 7: today's loss so far PLUS the new trade's risk must stay within 2%."""
    loss_today = day_start_equity - equity          # negative if the day is in profit (as in risk.py)
    return loss_today + new_trade_risk_usd <= RISK.max_daily_loss * day_start_equity + 1e-9


def decide_direction(p_up):
    """+1 = long, -1 = short. The same rule as the Part 7 simulation. NO PROVEN EDGE."""
    return 1 if p_up > 0.5 else -1


def to_json(value):
    return json.dumps(value, default=lambda x: x.item() if hasattr(x, "item") else str(x))


# ---------------------------------------------------------------------------
# SQLite: decisions, orders, fills, state
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc TEXT NOT NULL,
    server_time TEXT,
    candle_time TEXT UNIQUE,            -- one decision per candle. NULL: the attempt used up no candle
    expected_candle_time TEXT,
    action TEXT NOT NULL,               -- PENDING, SKIP, NO_TRADE, HOLD, OPEN_LONG, OPEN_SHORT, CLOSE
    reason TEXT,
    mode TEXT,                          -- DRY_RUN or LIVE_DEMO
    p_up REAL,
    predicted_range_usd REAL,
    direction INTEGER,
    lots REAL,
    stop_distance_usd REAL,
    equity REAL,
    spread_points REAL,
    order_status TEXT,
    details TEXT
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc TEXT NOT NULL,
    decision_id INTEGER,
    purpose TEXT,                       -- OPEN or CLOSE
    attempt INTEGER,
    request TEXT,                       -- the full request as JSON
    check_retcode INTEGER,              -- result of mt5.order_check (0 = would be accepted)
    check_comment TEXT,
    check_margin REAL,
    sent INTEGER NOT NULL DEFAULT 0,    -- 1 only if the request was really sent
    send_retcode INTEGER,
    send_comment TEXT,
    status TEXT
);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc TEXT NOT NULL,
    order_id INTEGER,
    decision_id INTEGER,
    purpose TEXT,
    ticket INTEGER,
    volume_requested REAL,
    volume_filled REAL,                 -- the REAL volume (partial fills)
    partial INTEGER,
    intended_price REAL,                -- the price the decision was made on
    request_price REAL,                 -- the price in the request that was filled
    fill_price REAL,
    slippage_points REAL                -- positive = worse than intended
);
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
"""

# Columns added in Part 9. A database made by Part 8 gets them added when it is opened.
NEW_COLUMNS = {
    "orders": {
        "server_day": "TEXT",           # the server day of the send: the two daily limits count these
        "spread_points": "REAL",        # the spread when the request was checked, just before the send
        "note": "TEXT",                 # why a request was refused; or: an exit that went on past the STOP file / the 12 limit
    },
    "fills": {
        "spread_points": "REAL",        # the spread at the moment of the send
        "confirmed": "INTEGER",         # 1: positions_get showed the result of the send
        "position_ticket": "INTEGER",
        "deal_ticket": "INTEGER",
        "position_sl": "REAL",          # the stop loss the terminal shows on the new position
        "server_time": "TEXT",
        "note": "TEXT",                 # "adopted after restart" (an entry found in MT5, not in this file), or
                                        # "exit recorded from history: ..." (a position closed without the bot)
    },
}
ADOPTED = "adopted after restart"
EXIT_FROM_HISTORY = "exit recorded from history"


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=30)     # wait up to 30 s if another program holds a lock
        self.db.executescript(SCHEMA)
        for table, columns in NEW_COLUMNS.items():
            existing = {row[1] for row in self.db.execute(f"PRAGMA table_info({table})")}
            for name, kind in columns.items():
                if name not in existing:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
        self.db.commit()

    def close(self):
        self.db.close()

    def get(self, key, default=None):
        row = self.db.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return default if row is None else json.loads(row[0])

    def set(self, key, value):
        self.db.execute("INSERT INTO state(key, value) VALUES(?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, json.dumps(value)))
        self.db.commit()

    def already_decided(self, candle_time):
        row = self.db.execute("SELECT action FROM decisions WHERE candle_time = ?", (str(candle_time),)).fetchone()
        return None if row is None else row[0]

    def decision_on_candle(self, candle_time):
        """The decision that holds this candle's key: id, action, mode, order_status. None: the key is free."""
        row = self.db.execute("SELECT id, action, mode, order_status FROM decisions WHERE candle_time = ?",
                              (str(candle_time),)).fetchone()
        return None if row is None else {"id": row[0], "action": row[1], "mode": row[2], "order_status": row[3]}

    def exit_handled_in_hour_of(self, candle_time, mode):
        """True if an exit (a CLOSE decision of this mode) was already handled in the hour that
        decides on this candle - with the candle key or without it (a row without the key still
        names the candle it expected)."""
        row = self.db.execute("SELECT 1 FROM decisions WHERE action = 'CLOSE' AND mode = ? AND expected_candle_time = ? "
                              "LIMIT 1", (mode, str(candle_time))).fetchone()
        return row is not None

    def claim_candle(self, candle_time, server_time, mode):
        """Reserve the candle BEFORE acting on it. Returns the row id, or None if it is taken.

        The UNIQUE key on candle_time is what stops a restart (or a second copy of
        the bot) from deciding twice on the same candle.
        """
        try:
            cursor = self.db.execute(
                "INSERT INTO decisions(created_utc, server_time, candle_time, expected_candle_time, action, mode) "
                "VALUES(?, ?, ?, ?, 'PENDING', ?)",
                (str(utc_now()), str(server_time), str(candle_time), str(candle_time), mode))
            self.db.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            return None

    def finish_decision(self, decision_id, action, reason, **fields):
        columns = {"action": action, "reason": reason, **fields}
        if "details" in columns:
            columns["details"] = to_json(columns["details"])
        assignments = ", ".join(f"{name} = ?" for name in columns)
        self.db.execute(f"UPDATE decisions SET {assignments} WHERE id = ?", (*columns.values(), decision_id))
        self.db.commit()

    def add_decision_without_candle(self, server_time, expected, action, reason, mode, details=None):
        cursor = self.db.execute(
            "INSERT INTO decisions(created_utc, server_time, candle_time, expected_candle_time, action, reason, mode, details) "
            "VALUES(?, ?, NULL, ?, ?, ?, ?, ?)",
            (str(utc_now()), None if server_time is None else str(server_time),
             None if expected is None else str(expected), action, reason, mode, to_json(details or {})))
        self.db.commit()
        return cursor.lastrowid

    def add_order(self, **fields):
        names = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        cursor = self.db.execute(f"INSERT INTO orders(created_utc, {names}) VALUES(?, {marks})",
                                 (str(utc_now()), *fields.values()))
        self.db.commit()
        return cursor.lastrowid

    def update_order(self, order_id, **fields):
        assignments = ", ".join(f"{name} = ?" for name in fields)
        self.db.execute(f"UPDATE orders SET {assignments} WHERE id = ?", (*fields.values(), order_id))
        self.db.commit()

    def orders_sent_on(self, server_day):
        """How many orders were really sent on this server day (kept in the file, so a restart cannot reset it)."""
        row = self.db.execute("SELECT COUNT(*) FROM orders WHERE sent = 1 AND server_day = ?", (str(server_day),)).fetchone()
        return int(row[0])

    def closes_sent_on(self, server_day):
        """How many of them were CLOSE orders: the close attempts of this server day (every send counts, also a retry)."""
        row = self.db.execute("SELECT COUNT(*) FROM orders WHERE sent = 1 AND purpose = 'CLOSE' AND server_day = ?",
                              (str(server_day),)).fetchone()
        return int(row[0])

    def stop_moves_sent_on(self, server_day):
        """How many stop-loss changes (the break-even move) were sent on this server day."""
        row = self.db.execute("SELECT COUNT(*) FROM orders WHERE sent = 1 AND purpose = 'BREAKEVEN' AND server_day = ?",
                              (str(server_day),)).fetchone()
        return int(row[0])

    def add_fill(self, **fields):
        names = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        self.db.execute(f"INSERT INTO fills(created_utc, {names}) VALUES(?, {marks})",
                        (str(utc_now()), *fields.values()))
        self.db.commit()

    # ---- reconciliation with MT5 (positions in MT5 are the source of truth) ----
    def _dicts(self, sql, arguments=()):
        cursor = self.db.execute(sql, arguments)
        names = [column[0] for column in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]

    def entry_is_recorded(self, position_ticket):
        """True if the database has the entry of this position: a fill that was seen in MT5."""
        return bool(self._dicts("SELECT id FROM fills WHERE purpose = 'OPEN' AND confirmed = 1 AND position_ticket = ? "
                                "LIMIT 1", (int(position_ticket),)))

    def open_trades(self):
        """Entries in the database that have no final exit: the trades this file believes are open.

        Final exit = a close of ours that was confirmed and not partial, or an exit
        that was recorded from the deal history.
        """
        return self._dicts(
            "SELECT o.position_ticket, o.volume_filled, o.fill_price, o.position_sl, o.server_time FROM fills o "
            "WHERE o.purpose = 'OPEN' AND o.confirmed = 1 AND o.position_ticket IS NOT NULL AND NOT EXISTS ("
            "    SELECT 1 FROM fills c WHERE c.purpose = 'CLOSE' AND c.position_ticket = o.position_ticket "
            "    AND ((c.confirmed = 1 AND c.partial = 0) OR c.note LIKE ?)) "
            "GROUP BY o.position_ticket ORDER BY o.id", (EXIT_FROM_HISTORY + "%",))

    def entry_orders_without_fill(self):
        """Entry orders that were really sent and have no confirmed fill: what a crash after the send leaves. Newest first."""
        return self._dicts(
            "SELECT o.id, o.decision_id, o.request, o.spread_points, o.status FROM orders o "
            "WHERE o.purpose = 'OPEN' AND o.sent = 1 AND o.status IN ('SENDING', 'UNCONFIRMED', 'NO_ANSWER') AND NOT EXISTS ("
            "    SELECT 1 FROM fills f WHERE f.order_id = o.id AND f.confirmed = 1) ORDER BY o.id DESC")

    def unfinished_entry_decisions(self):
        """Decisions still marked PENDING although their entry fill is in the database: the bot
        stopped between writing the fill and finishing the decision row."""
        return self._dicts(
            "SELECT d.id, f.volume_filled, o.request, o.status FROM decisions d "
            "JOIN fills f ON f.decision_id = d.id AND f.purpose = 'OPEN' AND f.confirmed = 1 "
            "JOIN orders o ON o.id = f.order_id "
            "WHERE d.action = 'PENDING' AND o.request IS NOT NULL GROUP BY d.id ORDER BY d.id")

    def first_entry_price(self, decision_id):
        """The price of the first entry request of a decision: the price the decision was made on."""
        found = self._dicts("SELECT request FROM orders WHERE decision_id = ? AND purpose = 'OPEN' AND request IS NOT NULL "
                            "ORDER BY id LIMIT 1", (decision_id,))
        return float(json.loads(found[0]["request"])["price"]) if found else None

    def decision_action(self, decision_id):
        found = self._dicts("SELECT action FROM decisions WHERE id = ?", (decision_id,))
        return found[0]["action"] if found else None


def make_logger(log_file):
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"goldbot.{log_file}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(console)
    return logger


# ---------------------------------------------------------------------------
# The bot
# ---------------------------------------------------------------------------
class Bot:
    def __init__(self, mt5, cfg=None, clock=utc_now, sleep=time.sleep, logger=None):
        """mt5    the MetaTrader5 module (or a fake with the same functions, in the tests)
        clock  function returning the current UTC time
        """
        self.mt5 = mt5
        self.cfg = cfg or BotConfig()
        if self.cfg.strategy != "model" and self.cfg.strategy not in patterns.NAMES:
            raise ValueError(f"unknown strategy {self.cfg.strategy!r}; known: model, {', '.join(patterns.NAMES)}")
        if not 0 <= self.cfg.take_profit_r <= 20 or not 0 <= self.cfg.stop_usd <= 500:
            raise ValueError("take_profit_r must be from 0 to 20 and stop_usd from 0 to 500")
        if not 0 <= self.cfg.stop_atr <= 10 or (self.cfg.stop_atr > 0 and self.cfg.stop_usd > 0):
            raise ValueError("stop_atr must be from 0 to 10, and only one of stop_atr and stop_usd can be given")
        if isinstance(self.cfg.hold_candles, bool) or not isinstance(self.cfg.hold_candles, int) or not 0 <= self.cfg.hold_candles <= 120:
            raise ValueError("hold_candles must be a whole number from 0 to 120")
        if self.cfg.hold_candles == 0 and not self.cfg.take_profit_r > 0:
            raise ValueError("hold_candles 0 (no time exit) needs a take profit: a winning trade would never be closed")
        if not 0 <= self.cfg.breakeven_r <= 20 or not self.cfg.watch_seconds >= 5:
            raise ValueError("breakeven_r must be from 0 to 20 and watch_seconds at least 5")
        if not 0 <= self.cfg.lock_r or (self.cfg.lock_r > 0 and not self.cfg.lock_r < self.cfg.breakeven_r):
            raise ValueError("lock_r must be 0, or above 0 and below breakeven_r (the stop must stay behind the price)")
        self.breakeven_done = set()       # tickets whose break-even move is finished for this run
        self.breakeven_failures = {}      # ticket -> attempts that did not finish
        self.clock = clock
        self.sleep = sleep
        self.log = logger or make_logger(self.cfg.log_file)
        self.store = Store(self.cfg.db_file)
        self.failures = 0                 # consecutive failed attempts, for the backoff
        self.reconciled_once = False      # the first reconciliation with MT5 after the start is said in the log
        self.newest_candle_in_history = None   # set by read_closed_candles(): the newest candle MT5 has, forming one included
        self.mode = "DRY_RUN" if (DRY_RUN or self.cfg.dry_run or not self.cfg.live_demo) else "LIVE_DEMO"
        self._load_models()
        self._log_startup()

    # ------------------------------------------------------------- start-up
    def _load_models(self):
        info = json.loads((self.cfg.model_dir / "models.json").read_text(encoding="utf-8"))
        self.models = info
        self.symbol = info["symbol"]
        self.vol_features = info["volatility_model"]["features"]
        self.direction_features = info["direction_model"]["features"]
        self.typical_spread_points = float(info["typical_spread_points"])
        # A model saved with one scikit-learn version may behave differently in another.
        if info["library_versions"]["scikit-learn"] != sklearn.__version__:
            raise SystemExit(f"STOP: the models were saved with scikit-learn "
                             f"{info['library_versions']['scikit-learn']}, this is {sklearn.__version__}. Retrain first.")
        self.vol_model = joblib.load(self.cfg.model_dir / info["volatility_model"]["file"])
        self.direction_model = joblib.load(self.cfg.model_dir / info["direction_model"]["file"])

    def _log_startup(self):
        cfg = self.cfg
        self.log.info("=" * 78)
        self.log.info("Gold bot starting. Mode: %s (DRY_RUN=%s, --live-demo=%s)",
                      self.mode, DRY_RUN or cfg.dry_run, cfg.live_demo)
        if self.mode == "DRY_RUN":
            self.log.info("DRY RUN: no order will be sent. Only mt5.order_check is called (it places nothing).")
        else:
            self.log.warning("LIVE DEMO: orders WILL be sent, to a DEMO account only. Hard limits: %.2f lot, "
                             "%d open position, %d orders per server day (then no new entry; exits go on, at most %d "
                             "close attempts per server day). To stop NEW ENTRIES: create a file named STOP in %s "
                             "(a position of ours is still closed at its time exit)",
                             MAX_VOLUME, MAX_OPEN_POSITIONS, MAX_ORDERS_PER_DAY, MAX_CLOSE_ATTEMPTS_PER_DAY,
                             Path(cfg.stop_file).parent)
        self.log.info("WARNING: %s", self.models["WARNING"])
        self.log.info("Models: server %s, symbol %s, trained to %s (%s rows). Volatility: %s features. Direction: %s features.",
                      self.models["server"], self.symbol, self.models["training_end_time"], self.models["training_rows"],
                      len(self.vol_features), len(self.direction_features))
        self.log.info("Settings: lot cap %.2f, magic %s, risk/trade %.1f%%, daily limit %.0f%% (incl. the new trade's risk), "
                      "kill switch %.0f%% below PEAK equity, max %s open trade, blocked hours %s, hold %s candles.",
                      cfg.max_lot, cfg.magic, RISK.risk_per_trade * 100, RISK.max_daily_loss * 100,
                      RISK.kill_switch_drawdown * 100, RISK.max_open_trades, list(RISK.blocked_hours),
                      cfg.hold_candles if cfg.hold_candles else "no time exit: 0")
        if cfg.breakeven_r > 0:
            self.log.info("Break-even: when a trade is ahead by %g x its risk, its stop loss is moved to the entry price "
                          "plus %g x the risk (looked at every %g s, at most %d stop changes per server day).",
                          cfg.breakeven_r, cfg.lock_r, cfg.watch_seconds, MAX_STOP_MOVES_PER_DAY)

    # ---------------------------------------------------------- MT5 helpers
    def _need(self, value, what):
        """MT5 functions return None when something is wrong (for example: connection lost)."""
        if value is None:
            raise MT5Error(f"{what} returned nothing, last error {self.mt5.last_error()}")
        return value

    def _disconnect(self):
        try:
            self.mt5.shutdown()        # the next cycle connects again from scratch
        except Exception:
            pass

    def health_check(self):
        """Step 1. Return (True, "ok") or (False, reason). Runs at start-up and in every cycle."""
        m = self.mt5
        if not m.initialize():
            return False, f"cannot reach the MT5 terminal (closed or not installed), last error {m.last_error()}"
        terminal = m.terminal_info()
        if terminal is None:
            return False, "the terminal gives no information (terminal_info returned nothing)"
        account = m.account_info()
        if account is None:
            return False, "not logged in to a trading account (account_info returned nothing)"
        if not terminal.connected:
            return False, "the terminal is not connected to the trade server"
        if account.trade_mode != m.ACCOUNT_TRADE_MODE_DEMO:
            return False, "REFUSED: this is NOT a demo account. The bot never trades on a real or contest account."
        if account.server != self.models["server"]:
            return False, f"wrong server: connected to {account.server}, the models are for {self.models['server']}"
        symbol = m.symbol_info(self.symbol)
        if symbol is None:
            return False, f"symbol {self.symbol} does not exist on this server"
        if symbol.trade_mode != m.SYMBOL_TRADE_MODE_FULL:
            return False, f"symbol {self.symbol} is not fully tradable (trade_mode {symbol.trade_mode})"
        if not terminal.trade_allowed:
            return False, "algo trading is switched off in the terminal (the Algo Trading button)"
        if getattr(terminal, "tradeapi_disabled", False):
            return False, "trading through the Python API is disabled in the terminal options"
        if not account.trade_allowed or not account.trade_expert:
            return False, "the account does not allow trading by programs"
        return True, "ok"

    # ------------------------------------------------------------ data
    def read_closed_candles(self, server_now):
        """Closed H1 candles, oldest first, cleaned like the offline data."""
        m = self.mt5
        count = self.cfg.lookback_candles + 2
        rates = self._need(m.copy_rates_from_pos(self.symbol, m.TIMEFRAME_H1, 0, count), "copy_rates_from_pos")
        if len(rates) == 0:
            raise MT5Error("copy_rates_from_pos returned no candles")
        candles = clean_candles(rates)
        # The newest candle the terminal has, the forming one included: _cycle uses it to tell a
        # history that is behind the ticks from a market that is closed.
        self.newest_candle_in_history = candles["time"].max() if len(candles) else None
        candles = candles[candles["time"] + HOUR <= server_now]      # drop the candle that is still forming
        candles = candles.tail(self.cfg.lookback_candles).reset_index(drop=True)
        # after_gap of the first row of the window cannot be known; it is far from the last row.
        return candles

    def load_calendar_events(self, server_now, utc):
        """HIGH-impact event times from the file ExportCalendarEA rewrites every hour."""
        path = Path(self.cfg.calendar_file)
        if not path.exists():
            raise StaleData(f"calendar file not found: {path} (is ExportCalendarEA attached to a chart?)")
        written = pd.Timestamp(datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).replace(tzinfo=None))
        age_hours = (pd.Timestamp(utc) - written).total_seconds() / 3600
        if age_hours >= self.cfg.max_calendar_age_hours:
            raise StaleData(f"calendar file is {age_hours:.1f} hours old (limit {self.cfg.max_calendar_age_hours:.0f}); "
                            "is ExportCalendarEA still running?")
        try:
            calendar = read_calendar(path)
        except Exception as error:           # the file can be unreadable for a moment while it is replaced
            raise StaleData(f"calendar file could not be read: {error}")
        future = int((calendar["server_time"] > server_now).sum())
        if future == 0:
            raise StaleData("calendar file contains no future events")
        return high_impact_times(calendar), {"calendar_age_hours": round(age_hours, 2), "calendar_rows": len(calendar),
                                             "calendar_future_events": future}

    # ------------------------------------------------------------ risk state
    def update_risk_state(self, equity, server_now):
        """Peak equity, kill switch and start-of-day equity. Kept in SQLite so they survive a restart."""
        store = self.store
        peak = store.get("peak_equity", equity)
        kill = store.get("kill_switch", False)
        new_peak, new_kill = update_peak_and_kill(peak, kill, equity)
        if new_kill and not kill:
            store.set("kill_switch_time", str(server_now))
            self.log.error("KILL SWITCH: equity %.2f is %.1f%% below the peak %.2f. No new trades until a person resets it.",
                           equity, (1 - equity / new_peak) * 100, new_peak)
        store.set("peak_equity", new_peak)
        store.set("kill_switch", new_kill)
        today = str(server_now.date())
        if store.get("day") != today:
            # "day" is written LAST: if the bot dies between these writes, the next cycle
            # still sees the old day and writes all three again.
            store.set("day_start_equity", equity)     # the first equity the bot sees on this server day
            store.set("day_start_time", str(server_now))    # ... and when it saw it (used by _record_exit_from_history)
            store.set("day", today)
        return {"peak_equity": new_peak, "kill_switch": new_kill, "day_start_equity": store.get("day_start_equity")}

    # ------------------------------------------------------------ reconcile
    # Nothing in these three functions sends, modifies or closes anything. They read
    # MT5 (positions_get, history_deals_get) and write to the bot's own database.
    def _reconcile(self, positions, server_now):
        """Step 3, in every cycle, so also in the first one after a start: make the database agree with MT5.

        `positions` are the open positions with our magic number, as MT5 gave them a
        moment ago. They are the source of truth.
        Returns (changed, unresolved):
            changed     True if an exit was recorded (the caller then reads the equity state again)
            unresolved  the tickets of trades that are open in the database, that MT5 does not
                        show and whose exit the account history does not show either. While
                        there is one, the caller opens no new entry: the database and MT5
                        disagree, and that is the only sign that MT5 is showing wrong or
                        incomplete data (another account, a terminal that has just started).
        """
        if not self.reconciled_once:
            self.reconciled_once = True
            self.log.info("First reconciliation after the start: %d position(s) with our magic number in MT5, "
                          "%d open trade(s) in the database.", len(positions), len(self.store.open_trades()))
        for p in positions:
            if not self.store.entry_is_recorded(int(p.ticket)):
                self._adopt(p)
        in_mt5 = {int(p.ticket) for p in positions}
        changed, unresolved = False, []
        for trade in self.store.open_trades():
            ticket = int(trade["position_ticket"])
            if ticket not in in_mt5:
                if self._record_exit_from_history(trade, server_now):
                    changed = True
                else:
                    unresolved.append(ticket)
        self._finish_cut_off_decisions()
        return changed, unresolved

    def _finish_cut_off_decisions(self):
        """A decision that is still PENDING although its entry fill is in the database: the bot
        stopped between writing the fill and finishing the row. Complete the row from the order
        that was sent, so that the record of the trade is whole (review_demo.py reads it)."""
        m = self.mt5
        for row in self.store.unfinished_entry_decisions():
            request = json.loads(row["request"])
            buying = request.get("type") == m.ORDER_TYPE_BUY
            self.store.finish_decision(
                row["id"], "OPEN_LONG" if buying else "OPEN_SHORT",
                "completed after a restart: the entry was filled, but the bot stopped before it finished this row",
                order_status=row["status"], direction=1 if buying else -1, lots=row["volume_filled"],
                stop_distance_usd=abs(float(request["price"]) - float(request["sl"])))
            self.log.warning("Decision row %s was still PENDING although its entry fill is recorded (the bot stopped in "
                             "between). The row is completed now.", row["id"])

    def _adopt(self, p):
        """A position with our magic number is open in MT5 and its entry is not in the database:
        the bot stopped (or lost the terminal) after the order was accepted and before the fill
        was written. Record it now, marked "adopted after restart". Its exit is managed as
        usual: _manage_positions() works from the MT5 positions, not from the database.
        """
        m, store, log = self.mt5, self.store, self.log
        ticket = int(p.ticket)
        buying = p.type == m.POSITION_TYPE_BUY
        opened = pd.Timestamp(int(p.time), unit="s")
        volume, price, stop = float(p.volume), float(p.price_open), float(getattr(p, "sl", 0.0) or 0.0)
        # The entry deal from the account history (the position itself already gives time, price, volume, stop).
        deals = m.history_deals_get(position=ticket)
        entry_deal = next((d for d in deals or () if d.entry == m.DEAL_ENTRY_IN), None)
        if entry_deal is not None:
            opened, price = pd.Timestamp(int(entry_deal.time), unit="s"), float(entry_deal.price)

        # The order this position belongs to: the newest entry order that was sent and has
        # no fill, with the same side and the same stop loss price. None: nothing to link.
        order = None
        for candidate in store.entry_orders_without_fill():
            request = json.loads(candidate["request"])
            same_side = (request.get("type") == m.ORDER_TYPE_BUY) == buying
            if same_side and stop > 0 and abs(float(request.get("sl", 0.0)) - stop) < 1e-6:
                order = {**candidate, "request": request}
                break
        order_id = decision_id = intended = request_price = slippage = spread = None
        requested = volume
        if order is not None:
            order_id, decision_id, spread = order["id"], order["decision_id"], order["spread_points"]
            request_price, requested = float(order["request"]["price"]), float(order["request"]["volume"])
            intended = request_price if decision_id is None else store.first_entry_price(decision_id)
            symbol = m.symbol_info(self.symbol)
            if symbol is not None:
                slippage = (price - intended) * (1 if buying else -1) / float(symbol.point)
            if decision_id is not None and store.decision_action(decision_id) == "PENDING":
                # The decision was cut off before it was finished: complete its row. This is
                # written BEFORE the fill, so that a stop between the two writes cannot leave
                # a recorded fill with an unfinished decision.
                store.finish_decision(decision_id, "OPEN_LONG" if buying else "OPEN_SHORT",
                                      f"{ADOPTED}: the order was accepted, its fill was not recorded at the time",
                                      order_status="ADOPTED", direction=1 if buying else -1, lots=volume,
                                      stop_distance_usd=abs(request_price - float(order["request"]["sl"])))

        store.add_fill(order_id=order_id, decision_id=decision_id, purpose="OPEN", ticket=ticket,
                       volume_requested=requested, volume_filled=volume, partial=int(volume < requested - 1e-9),
                       intended_price=intended, request_price=request_price, fill_price=price,
                       slippage_points=slippage, spread_points=spread, confirmed=1, position_ticket=ticket,
                       deal_ticket=None if entry_deal is None else int(entry_deal.ticket), position_sl=stop,
                       server_time=str(opened), note=ADOPTED)
        log.warning("ADOPTED AFTER RESTART: position %s (%s %g lot, opened %s server time at %.2f, stop loss %.2f) is open "
                    "in MT5 with our magic number, but its entry was not in the database. It is recorded now (%s, %s) "
                    "and its exit is managed as usual.", ticket, "long" if buying else "short", volume, opened, price, stop,
                    "entry deal found in the history" if entry_deal is not None else "no entry deal in the history",
                    f"belongs to order row {order_id}" if order is not None else "no matching order row")
        if not stop > 0:
            log.error("THE ADOPTED POSITION %s SHOWS NO STOP LOSS ON THE SERVER. Look at the terminal now.", ticket)
        if order is not None and order["status"] in ("SENDING", "NO_ANSWER"):
            store.update_order(order_id, status="ADOPTED")

    def _record_exit_from_history(self, trade, server_now):
        """The database has an open trade that MT5 no longer has: it was closed without the bot
        (stop loss while the bot was down, by hand, ...), or by a close of ours whose result was
        not written. Read the closing deal from the account history and record the exit and its
        reason. No order is sent: there is nothing left to close.
        Returns True if the exit was recorded.
        """
        m, store, log = self.mt5, self.store, self.log
        ticket = int(trade["position_ticket"])
        deals = m.history_deals_get(position=ticket)
        outs = sorted((d for d in deals or () if d.entry != m.DEAL_ENTRY_IN), key=lambda d: int(d.time))
        if not outs:
            log.error("Position %s is open in the database but not in MT5, and the account history shows no closing "
                      "deal for it%s. Nothing is recorded and nothing is sent; it is looked up again in the next cycle. "
                      "Look at the terminal.", ticket, " (the history could not be read)" if deals is None else "")
            return False
        last = outs[-1]
        volume = sum(float(d.volume) for d in outs)
        # The volume-weighted price of the closing deals (a deal list with no volume: the last deal's price).
        price = sum(float(d.price) * float(d.volume) for d in outs) / volume if volume > 0 else float(last.price)
        net = sum(float(getattr(d, name, 0.0) or 0.0) for d in deals for name in ("profit", "commission", "swap", "fee"))
        closed = pd.Timestamp(int(last.time), unit="s")
        by_hand = (m.DEAL_REASON_CLIENT, getattr(m, "DEAL_REASON_MOBILE", 1), getattr(m, "DEAL_REASON_WEB", 2))
        reason = {m.DEAL_REASON_SL: "stop loss", m.DEAL_REASON_TP: "take profit", m.DEAL_REASON_SO: "stop out (margin)",
                  m.DEAL_REASON_EXPERT: "closed by a program (a close of this bot whose result was not recorded)",
                  **{code: "closed by hand" for code in by_hand}}.get(last.reason, f"deal reason code {last.reason}")
        store.add_fill(order_id=None, decision_id=None, purpose="CLOSE", ticket=int(last.order),
                       volume_requested=None, volume_filled=volume, partial=0, intended_price=None, request_price=None,
                       fill_price=price, slippage_points=None, spread_points=None,
                       confirmed=0,                 # not the confirmed result of a send of ours
                       position_ticket=ticket, deal_ticket=int(last.ticket), position_sl=trade["position_sl"],
                       server_time=str(closed), note=f"{EXIT_FROM_HISTORY}: {reason}; net {net:+.2f} USD")
        log.warning("EXIT RECORDED FROM HISTORY: position %s is open in the database but no longer in MT5. Closing deal "
                    "%s at %s server time: %g lot at %.2f, reason: %s, net result of the trade %+.2f USD. "
                    "No close order is sent.", ticket, int(last.ticket), closed, volume, price, reason, net)

        # Equity state. Peak equity and the kill switch were updated from the account's equity
        # at the start of this cycle. The start-of-day equity needs a correction in one case:
        # the exit happened today BEFORE the bot first looked at the account today. Then the
        # stored start-of-day equity was measured after this result, and the daily loss limit
        # would not count it. The whole result of the trade is put back (the cautious choice:
        # a part of it may belong to an earlier day).
        first_look = store.get("day_start_time")
        if first_look is not None and closed.date() == server_now.date() and closed < pd.Timestamp(first_look):
            before = float(store.get("day_start_equity"))
            store.set("day_start_equity", before - net)
            log.warning("Equity state: this exit happened today before the bot's first look at the account (%s). "
                        "Start-of-day equity corrected from %.2f to %.2f, so that the daily loss limit counts it.",
                        first_look, before, before - net)
        return True

    # ------------------------------------------------------------ one cycle
    def cycle(self):
        """Process the newest closed candle once. Never raises (also when the database cannot be
        written); never trades after an error."""
        try:
            decision = self._cycle()
        except MT5Error as error:
            self._disconnect()
            decision = self._skip_whatever_happens(f"MT5 problem, no trading: {error}")
        except Exception as error:
            self.log.exception("Unexpected error in the cycle")
            self._disconnect()
            decision = self._skip_whatever_happens(f"unexpected error, no trading: {type(error).__name__}: {error}")
        self.failures = 0 if decision.final else self.failures + 1
        return decision

    def _skip_whatever_happens(self, reason):
        """_skip() for the two error handlers of cycle(). If the skip itself cannot be written
        (the database is locked by another program, the disk is full) the bot must not die
        of it: the reason is in the log, and the next attempt comes with the usual backoff."""
        try:
            return self._skip(reason)
        except Exception:
            self.log.exception("The skip could not be written to the database (is it locked by another program, or is "
                               "the disk full?). Nothing is sent. The bot tries again.")
            return Decision("SKIP", reason, final=False)

    def next_retry_seconds(self):
        """Backoff after failed attempts: 5, 10, 20, 40, ... up to 300 seconds."""
        return min(300, 5 * 2 ** max(self.failures - 1, 0))

    def _skip(self, reason, server_now=None, expected=None, details=None):
        """A skip that uses up no candle: the bot may try again later in the same hour."""
        self.log.warning("SKIP: %s", reason)
        self.store.add_decision_without_candle(server_now, expected, "SKIP", reason, self.mode, details)
        return Decision("SKIP", reason, final=False, details=details or {})

    def _cycle(self):
        m, cfg = self.mt5, self.cfg
        utc = pd.Timestamp(self.clock())

        # ---- 0. STOP file: no NEW ENTRY in this cycle ----------------------------------
        # The cycle goes on, because a position of ours must still be closed at its
        # time exit: closing reduces risk. The entry is skipped further down.
        stop_present = Path(cfg.stop_file).exists()

        # ---- 1. Health ---------------------------------------------------------
        ok, reason = self.health_check()
        if not ok:
            self._disconnect()
            return self._skip(reason)
        account = self._need(m.account_info(), "account_info")
        symbol = self._need(m.symbol_info(self.symbol), "symbol_info")
        tick = self._need(m.symbol_info_tick(self.symbol), "symbol_info_tick")

        # Server time from the PC clock, cross-checked with the last tick.
        server_now = utc + pd.Timedelta(hours=server_utc_offset_hours(utc))
        tick_time = pd.Timestamp(int(tick.time), unit="s")
        ahead = (tick_time - server_now).total_seconds()
        clock_problem = None
        if ahead > cfg.max_clock_skew_seconds:
            # No new entry. But a position of ours must still get its exit: see below, after
            # the positions are read. From here on the time is the server's own (the last tick).
            clock_problem = (f"clock mismatch: the last tick ({tick_time}) is {ahead:.0f} s ahead of the computed "
                             f"server time ({server_now}). Check the PC clock.")
        if ahead > 0:
            server_now = tick_time                   # the PC clock is a few seconds behind the server
        tick_age = (server_now - tick_time).total_seconds()
        expected = server_now.floor("h") - HOUR
        equity = float(account.equity)
        self.log.info("Cycle: server time %s, expected candle %s, equity %.2f, last tick %.0f s ago",
                      server_now.strftime("%Y-%m-%d %H:%M:%S"), expected, equity, tick_age)

        state = self.update_risk_state(equity, server_now)

        # ---- 3. Reconcile: MT5 positions with our magic number are the truth ----
        all_positions = self._need(m.positions_get(symbol=self.symbol), "positions_get")
        positions = [p for p in all_positions if p.magic == cfg.magic]
        self.log.info("Positions on %s: %d in total, %d with our magic number %d",
                      self.symbol, len(all_positions), len(positions), cfg.magic)
        if clock_problem is not None:
            if not positions:
                return self._skip(clock_problem, server_now)
            self.log.error("%s A position of ours is open: its exit is still managed, by the server's own clock (the "
                           "time of the last tick, %s). No new entry.", clock_problem, tick_time)
        # Adopt a position the database does not know; record an exit that happened without the bot.
        # Nothing that goes wrong here may hold an EXIT back: a failure, or a trade the
        # database and MT5 disagree about, blocks NEW ENTRIES only (entry_block).
        entry_block = None
        try:
            changed, unresolved = self._reconcile(positions, server_now)
        except Exception as error:
            self.log.exception("The reconciliation of the database with MT5 failed. No new entry in this cycle; "
                               "the exits are still managed.")
            changed, unresolved = False, []
            entry_block = (f"the reconciliation of the database with MT5 failed ({type(error).__name__}: {error}); "
                           "see the log")
        if unresolved:
            entry_block = (f"the database has an open trade (position {', '.join(str(t) for t in unresolved)}) that MT5 "
                           "does not show and whose exit the account history does not show either. Is the terminal "
                           "logged in to the same account as before? Look at the terminal")
        if changed:
            state = self.update_risk_state(equity, server_now)

        # ---- 2. Fresh candles ---------------------------------------------------
        fresh, stale_reason, candles, read_error = False, "", None, None
        for attempt in range(1 + cfg.history_retries):
            last_attempt = attempt == cfg.history_retries
            try:
                candles, read_error = self.read_closed_candles(server_now), None
            except MT5Error as error:
                if not positions:
                    raise                            # nothing is open: an MT5 problem, no trading (see cycle())
                # A position of ours is open: its exit does not wait for the candles. Ask again first.
                candles, read_error, fresh = None, error, False
                if last_attempt:
                    break
                self.log.info("The candles could not be read (%s). Retry %d of %d.", error, attempt + 1, cfg.history_retries)
                self.sleep(cfg.history_retry_seconds)
                continue
            fresh, stale_reason = check_candles(candles, server_now, cfg)
            wrong_candle = (not fresh) and len(candles) > 0 and candles["time"].iloc[-1] != expected
            if fresh or not wrong_candle or tick_age > cfg.max_tick_age_seconds or last_attempt:
                break
            # Ticks are arriving but the newest candle is old: MT5 has not updated its history yet.
            self.log.info("Candle history not updated yet (%s). Retry %d of %d.", stale_reason, attempt + 1,
                          cfg.history_retries)
            self.sleep(cfg.history_retry_seconds)
        this_hour = server_now.floor("h")
        if read_error is not None:
            stale_reason = f"the candles could not be read: {read_error}"
            self.log.error("The candles could not be read (%s), but %d position(s) of ours are open. The exits are still "
                           "managed: the hold time is counted by the clock.", read_error, len(positions))
        elif (positions and not fresh and tick_time >= this_hour and self.newest_candle_in_history is not None
              and self.newest_candle_in_history < this_hour):
            # A tick of THIS hour has arrived, so the market is open, but the candle history has
            # no candle for this hour yet: the history is behind the ticks (it was, for a moment,
            # on the real terminal in Part 8). Counting its candles would make a due exit wait
            # for as long as the history stays behind. Count by the clock instead.
            stale_reason = (f"the candle history is behind the ticks: its newest candle is "
                            f"{self.newest_candle_in_history}, the last tick is from {tick_time}")
            self.log.error("The candle history is behind the ticks (newest candle %s, last tick %s), and %d position(s) of "
                           "ours are open. The exits are still managed: the hold time is counted by the clock.",
                           self.newest_candle_in_history, tick_time, len(positions))
            candles = None
        if fresh and tick_age > cfg.max_tick_age_seconds:
            fresh, stale_reason = False, f"the last tick is {tick_age:.0f} s old (market closed?)"
        candle_time = candles["time"].iloc[-1] if fresh else None

        # ---- 4. A position is open: time exit ------------------------------------
        # (The one-decision-per-candle rule is applied inside: it never holds an exit back.)
        if positions:
            return self._manage_positions(positions, candles, candle_time, server_now, expected, stale_reason,
                                          stop_present)

        # ---- One decision per candle --------------------------------------------
        if candle_time is not None:
            earlier = self.store.already_decided(candle_time)
            if earlier is None and self.store.exit_handled_in_hour_of(candle_time, self.mode):
                # An exit without the candle key (stale or unreadable candles at the time).
                earlier = "CLOSE, an exit in this hour"
            if earlier is not None:
                reason = f"duplicate candle: {candle_time} was already decided ({earlier}). Nothing is done twice."
                self.log.info(reason)
                self.store.add_decision_without_candle(server_now, expected, "SKIP", reason, self.mode)
                return Decision("SKIP", reason, candle_time=candle_time, final=True)

        # ---- No position, but the database and MT5 disagree: no new entry ----------
        if entry_block is not None:
            return self._skip(f"no new entry: {entry_block}. Nothing is sent.", server_now, expected)

        # ---- No position, and a STOP file: no new entry ----------------------------
        # (place_order() checks the file again by itself before every send.)
        if stop_present or Path(cfg.stop_file).exists():
            return self._skip(f"STOP file found ({cfg.stop_file}): no new entry is opened while the file exists. "
                              "No position of ours is open now; an open one would still be closed at its time exit. "
                              "Delete the file to go on.", server_now, expected)

        # ---- No position: decide on the new candle --------------------------------
        if not fresh:
            return self._skip(f"stale data: {stale_reason}", server_now, expected)
        try:
            events, calendar_info = self.load_calendar_events(server_now, utc)
        except StaleData as error:
            return self._skip(f"stale data: {error}", server_now, expected)

        features = build_live_features(candles, events)
        row = features.iloc[[-1]]
        missing = [name for name in self.vol_features if pd.isna(row[name].iloc[0])]
        if missing:
            return self._skip(f"stale data: features not available ({', '.join(missing)})", server_now, expected)

        log_range = float(self.vol_model.predict(row[self.vol_features])[0])
        close = float(candles["close"].iloc[-1])
        predicted_range_usd = math.exp(log_range) * close
        p_up = float(self.direction_model.predict_proba(row[self.direction_features])[0, 1])
        direction = decide_direction(p_up)
        self.log.info("Candle %s close %.2f | P(up) %.4f -> %s (NO PROVEN EDGE) | predicted 4-candle range %.2f USD",
                      candle_time, close, p_up, "LONG" if direction == 1 else "SHORT", predicted_range_usd)
        if cfg.strategy != "model":
            # A chart pattern gives the direction instead of the model: +1, -1, or 0 = no signal
            # on this candle. Only the direction changes: the stop loss, the lot, the time exit,
            # the risk rules and every gate and limit stay exactly as they are.
            direction = patterns.signal(candles, cfg.strategy)
            self.log.info("Strategy %s on candle %s -> %s (NO PROVEN EDGE: no pattern passed the back-test). The model's "
                          "direction is not used.", cfg.strategy, candle_time,
                          {1: "LONG", -1: "SHORT"}.get(direction, "no signal"))

        decision_id = self.store.claim_candle(candle_time, server_now, self.mode)
        if decision_id is None:      # another copy of the bot took the candle a moment ago
            reason = f"duplicate candle: {candle_time} was taken by another process"
            self.log.info(reason)
            return Decision("SKIP", reason, candle_time=candle_time, final=True)

        point = float(symbol.point)
        spread_usd = float(tick.ask) - float(tick.bid)
        spread_points = spread_usd / point
        price = float(tick.ask) if direction == 1 else float(tick.bid)
        details = {**calendar_info, "close": close, "log_range": log_range, "price": price,
                   "typical_spread_points": self.typical_spread_points, **state}
        common = dict(p_up=p_up, predicted_range_usd=predicted_range_usd, direction=direction,
                      equity=equity, spread_points=spread_points)

        def no_trade(reason, **more):
            self.log.info("NO TRADE: %s", reason)
            self.store.finish_decision(decision_id, "NO_TRADE", reason, details={**details, **more}, **common)
            return Decision("NO_TRADE", reason, candle_time=candle_time, final=True, details={**details, **more})

        if direction not in (1, -1):
            return no_trade(f"no {cfg.strategy} signal on this candle")

        # ---- 5. Risk rules (risk.py, with the two fixes from Report 7) -------------
        # Fix 1: the kill switch is measured from the peak equity, so the peak is
        # passed where risk.py expects the starting equity.
        risk_state = risk.RiskState(starting_equity=state["peak_equity"], equity=equity,
                                    day=server_now.date(), day_start_equity=state["day_start_equity"],
                                    open_trades=len(positions), kill_switch=state["kill_switch"])
        allowed, why = risk.can_open_trade(risk_state, server_now, RISK)
        if not allowed:
            return no_trade(why)
        if held_over_weekend(server_now, cfg.hold_candles):
            exit_hour = (f"{server_now.hour + cfg.hold_candles}:00" if cfg.hold_candles
                         else "no fixed hour (no time exit is set)")
            return no_trade(f"would be held over the weekend: an entry now (Friday, server hour {server_now.hour}) has "
                            f"its time exit at {exit_hour}, and that is later than "
                            f"{FRIDAY_CLOSE_HOUR - WEEKEND_MARGIN_HOURS}:00, {WEEKEND_MARGIN_HOURS} hour before the "
                            f"Friday close at {FRIDAY_CLOSE_HOUR}:00 server time")

        typical_spread_usd = self.typical_spread_points * point
        # Compared in points rounded to 3 decimals: 0.45 USD must not become 45.0000000001 points.
        if round(spread_points, 3) > cfg.max_spread_multiple * self.typical_spread_points:
            return no_trade(f"spread too wide: {spread_points:.0f} points, limit "
                            f"{cfg.max_spread_multiple * self.typical_spread_points:.0f} "
                            f"({cfg.max_spread_multiple:.0f} x typical {self.typical_spread_points:.0f})")

        stop_usd = risk.stop_distance(predicted_range_usd, max(spread_usd, typical_spread_usd), RISK)
        if cfg.stop_usd > 0:
            # --sl-usd: the owner's fixed stop distance replaces the one from the volatility model.
            # The broker's minimum distance and every limit below are still checked.
            stop_usd = float(cfg.stop_usd)
        if cfg.stop_atr > 0:
            # --sl-atr: the stop distance is a multiple of the usual size of an H1 candle (ATR 14,
            # from closed candles only), as in the back-test of the patterns.
            atr = float(patterns.indicators(candles[["time", "open", "high", "low", "close"]].reset_index(drop=True).copy())["atr"].iloc[-1])
            if not (math.isfinite(atr) and atr > 0):
                return no_trade("the ATR of the H1 candles is not available: no stop distance, no trade")
            stop_usd = cfg.stop_atr * atr
            details.update(atr_usd=atr)
        take_profit_usd = cfg.take_profit_r * stop_usd       # 0 = no take profit: the time exit alone ends a winning trade
        common["stop_distance_usd"] = stop_usd
        # The stop is measured from the entry price; the broker measures its minimum
        # distance from the other side of the spread.
        minimum_stop_usd = float(symbol.trade_stops_level) * point
        if not stop_usd - spread_usd >= minimum_stop_usd:
            return no_trade(f"stop distance {stop_usd:.2f} USD is closer than the broker's stops level "
                            f"({symbol.trade_stops_level} points = {minimum_stop_usd:.2f} USD, plus the spread)")

        info = risk.SymbolInfo(contract_size=float(symbol.trade_contract_size), volume_min=float(symbol.volume_min),
                               volume_step=float(symbol.volume_step), price=price, volume_max=float(symbol.volume_max))
        sized_lots, sizing = risk.explain_position_size(equity, stop_usd, RISK, info)
        if sized_lots <= 0:
            return no_trade(sizing, sized_lots=sized_lots)
        lots = min(sized_lots, cfg.max_lot)              # the fixed lot cap
        if lots < info.volume_min:
            return no_trade(f"lot cap {cfg.max_lot} is below the broker minimum {info.volume_min}")
        risk_usd = stop_usd * info.contract_size * lots
        common["lots"] = lots
        details.update(sized_lots=sized_lots, sizing=sizing, risk_usd=risk_usd, take_profit_usd=take_profit_usd,
                       strategy=cfg.strategy)

        # Fix 2: today's loss so far plus this trade's risk must stay within the daily limit.
        if not daily_limit_allows(state["day_start_equity"], equity, risk_usd):
            loss_today = state["day_start_equity"] - equity
            return no_trade(f"{risk.DAILY_LOSS_LIMIT}: loss today {loss_today:.2f} + this trade's risk {risk_usd:.2f} "
                            f"would exceed {RISK.max_daily_loss:.0%} of the start-of-day equity {state['day_start_equity']:.2f}")

        # ---- 6. The order -----------------------------------------------------------
        request = self._entry_request(direction, lots, price, stop_usd, symbol, candle_time, take_profit_usd)
        if "tp" in request:
            self.log.info("Take profit %.2f (%.2f USD from the entry = %.1f x the stop distance). The trade ends at the "
                          "take profit, at the stop loss or at the time exit, whichever comes first.",
                          request["tp"], take_profit_usd, cfg.take_profit_r)
        self.log.info("Decision: %s %.2f lot at %.2f, stop %.2f (distance %.2f USD = risk %.2f USD, %.2f%% of equity); "
                      "lot by the risk rule %.2f (%s), capped at %.2f",
                      "LONG" if direction == 1 else "SHORT", lots, price, request["sl"], stop_usd, risk_usd,
                      risk_usd / equity * 100, sized_lots, sizing, cfg.max_lot)
        outcome = self.place_order(request, decision_id)
        action = "OPEN_LONG" if direction == 1 else "OPEN_SHORT"
        reason = {"DRY_RUN": "dry run: order checked, NOT sent"}.get(outcome.status, outcome.status)
        details.update(request=request, order=outcome.__dict__)
        self.store.finish_decision(decision_id, action, reason, order_status=outcome.status, details=details, **common)
        return Decision(action, reason, candle_time=candle_time, final=True, details=details)

    def _manage_positions(self, positions, candles, candle_time, server_now, expected, stale_reason,
                          stop_present=False):
        """Step 4: the time exit and the weekend exit. MT5 is the source of truth: nothing here
        relies on the bot's memory.

        A STOP file does not stop this step: it blocks new entries only.
        """
        m = self.mt5
        if len(positions) > 1:
            self.log.error("%d positions carry our magic number; the rule is one at most. No new trade; exits still apply.",
                           len(positions))
        holding, due = [], []   # notes for positions that stay open; (note, position, order comment) for those to close
        weekend = weekend_exit_due(server_now)
        for p in positions:
            opened = pd.Timestamp(int(p.time), unit="s")
            entry_candle = opened.floor("h")                     # the candle in which the position was opened
            if candles is not None:
                held = int((candles["time"] >= entry_candle).sum())  # closed candles since then
            else:
                # The candles could not be read (or their history is behind the ticks): count
                # by the clock, the hours since the entry candle opened in which the market
                # is usually open. In ordinary hours this is the same number as the candles give.
                held = open_market_hours(entry_candle, server_now.floor("h"))
            side = "long" if p.type == m.POSITION_TYPE_BUY else "short"
            limit = self.cfg.hold_candles               # 0 = no time exit
            target = f"{limit} candles" if limit else "candles (no time exit: take profit, stop loss or weekend exit)"
            if limit and held >= limit:
                due.append((f"{side} {p.volume} lot open since {opened}: {held} candles closed, time exit is due",
                            p, "goldbot time exit"))
            elif weekend:
                # Whatever the reason it is still open: it is not held over the weekend.
                due.append((f"{side} {p.volume} lot open since {opened}: {held} of {target} closed, "
                            f"but it is the last hour before the Friday close ({FRIDAY_CLOSE_HOUR}:00 server time): "
                            "weekend exit, it would be held over the weekend", p, "goldbot weekend exit"))
            else:
                holding.append(f"{side} {p.volume} lot open since {opened}: {held} of {target} closed, holding")
        reason = "; ".join(holding + [note for note, _, _ in due])
        if stop_present:
            reason += " | STOP file present: no new entry, but an exit is still allowed"

        # Take the candle key when the candle is known (fresh data). Exits do not
        # need fresh data: if it is stale the attempt is recorded without a key.
        if candle_time is not None:
            decision_id = self.store.claim_candle(candle_time, server_now, self.mode)
            if decision_id is None:
                # The candle was already decided. That ends the cycle - unless an exit is due.
                # AN EXIT IS NEVER HELD BACK BY THE ONE-DECISION-PER-CANDLE RULE. The key may
                # belong to a run that stopped before it sent the close (PENDING), to a close
                # of ours that did not go through (the row keeps its key, see below), or to a
                # dry run started by hand, which sends nothing. In live mode a position that
                # is due and still open is never "already done". Only a dry run does not
                # rehearse the same exit twice. A close that is sent twice does no harm:
                # close_position() looks the position up again, and the limit of 30 close
                # attempts per server day stands.
                earlier = self.store.decision_on_candle(candle_time) or {"action": "?", "mode": None, "order_status": None}
                statuses_before = [status for status in (earlier["order_status"] or "").split(", ") if status]
                exit_already_done = (self.mode == "DRY_RUN" and earlier["action"] == "CLOSE" and earlier["mode"] == "DRY_RUN"
                                     and bool(statuses_before) and all(status == "DRY_RUN" for status in statuses_before))
                if not due or exit_already_done:
                    reason = (f"duplicate candle: {candle_time} was already decided ({earlier['action']}). "
                              "Nothing is done twice.")
                    self.log.info(reason)
                    self.store.add_decision_without_candle(server_now, expected, "SKIP", reason, self.mode)
                    return Decision("SKIP", reason, candle_time=candle_time, final=True)
                self.log.warning("Candle %s was already decided (%s, mode %s), but a position of ours is still open and "
                                 "its exit is due. An exit is never held back by the one-decision-per-candle rule: it "
                                 "goes on now.", candle_time, earlier["action"], earlier["mode"])
                reason += (f" | candle {candle_time} was already decided ({earlier['action']}): the exit goes on "
                           "without the candle key")
                decision_id = self.store.add_decision_without_candle(server_now, expected, "PENDING", reason, self.mode)
        else:
            reason += f" (candle data not fresh: {stale_reason})"
            decision_id = self.store.add_decision_without_candle(server_now, expected, "PENDING", reason, self.mode)

        statuses = []
        for note, p, comment in due:
            self.log.info("CLOSE: %s", note)
            try:
                statuses.append(self.close_position(p, decision_id, comment).status)
            except MT5Error as error:
                self.log.error("The close could not be completed, MT5 problem: %s", error)
                statuses.append("MT5_ERROR")
        if not due:
            self.log.info("HOLD: %s", reason)
        action = "CLOSE" if due else "HOLD"
        done = all(status in ("DRY_RUN", "FILLED", "ALREADY_CLOSED") for status in statuses)
        self.store.finish_decision(decision_id, action, reason, order_status=", ".join(statuses) or None,
                                   details={"positions": len(positions), "statuses": statuses})
        # A close that failed (rejected, partial, no answer, refused by a gate) is tried again
        # on the next attempt: the decision is not final. Its row KEEPS the candle key - the next
        # attempt goes on without the key (see above). So no new entry can be decided on a
        # candle on which an exit was attempted, whatever became of that exit.
        return Decision(action, reason, candle_time=candle_time, final=candle_time is not None and done,
                        details={"statuses": statuses})

    # ------------------------------------------------------------ requests
    def _filling(self, symbol):
        """Pick a filling type the symbol allows (bit 1 = fill-or-kill, bit 2 = immediate-or-cancel)."""
        m = self.mt5
        flags = int(getattr(symbol, "filling_mode", 0))
        if flags & 1:
            return m.ORDER_FILLING_FOK
        if flags & 2:
            return m.ORDER_FILLING_IOC
        return m.ORDER_FILLING_RETURN

    def _entry_request(self, direction, lots, price, stop_usd, symbol, candle_time, take_profit_usd=0.0):
        m = self.mt5
        digits = int(symbol.digits)
        request = {
            "action": m.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": float(lots),
            "type": m.ORDER_TYPE_BUY if direction == 1 else m.ORDER_TYPE_SELL,
            "price": round(price, digits),
            "sl": round(price - direction * stop_usd, digits),     # the stop loss lives on the server
            "deviation": self.cfg.deviation_points,
            "magic": self.cfg.magic,
            "comment": f"goldbot {pd.Timestamp(candle_time):%m%d%H}",
            "type_time": m.ORDER_TIME_GTC,
            "type_filling": self._filling(symbol),
        }
        if take_profit_usd > 0:
            request["tp"] = round(price + direction * take_profit_usd, digits)   # the take profit lives on the server too
        return request

    def _with_fresh_price(self, request):
        """A copy of the request at the current price. The stop keeps its distance from the price."""
        m = self.mt5
        tick = self._need(m.symbol_info_tick(self.symbol), "symbol_info_tick")
        buying = request["type"] == m.ORDER_TYPE_BUY
        new = dict(request)
        new["price"] = float(tick.ask) if buying else float(tick.bid)
        if "sl" in request:
            digits = int(self._need(m.symbol_info(self.symbol), "symbol_info").digits)
            new["sl"] = round(new["price"] - (request["price"] - request["sl"]), digits)
        if "tp" in request:                                  # the take profit keeps its distance as well
            digits = int(self._need(m.symbol_info(self.symbol), "symbol_info").digits)
            new["tp"] = round(new["price"] + (request["tp"] - request["price"]), digits)
        return new

    # ------------------------------------------------------------ the order sender: helpers
    # None of these helpers sends anything. The send call itself appears only in
    # place_order(), close_position() and move_stop_to_breakeven() below.
    def _server_now(self):
        utc = pd.Timestamp(self.clock())
        return utc + pd.Timedelta(hours=server_utc_offset_hours(utc))

    def _describe(self, request, purpose):
        buying = request.get("type") == self.mt5.ORDER_TYPE_BUY
        return (f"{purpose} {'BUY' if buying else 'SELL'} {float(request.get('volume', 0)):.2f} {request.get('symbol')} "
                f"at {float(request.get('price', 0)):.2f}"
                + (f", stop loss {request['sl']:.2f}" if "sl" in request else "")
                + (f", take profit {request['tp']:.2f}" if "tp" in request else "")
                + (f", closing position {request['position']}" if "position" in request else ""))

    def _before_send(self, request, purpose, decision_id, attempt):
        """Everything that must be true before ONE send: gates, hard limits, order_check.

        Called by place_order() and close_position() before every send, also before
        every retry. Nothing is sent here.
        Returns (order_id, facts, None) if the request may be sent now,
             or (None, None, OrderOutcome) if it may not: the reason is logged and stored.

        purpose "CLOSE" is an EXIT: a request that closes (part of) an open position
        with our magic number, and nothing else. The STOP file and the 12-per-day
        limit do not block it (closing reduces risk); it has its own limit of 30
        close attempts per server day. Every other gate and limit applies to it.
        """
        m, cfg, log = self.mt5, self.cfg, self.log
        text = self._describe(request, purpose)
        server_now = self._server_now()
        server_day = str(server_now.date())

        def not_sent(status, why):
            log.error("%s - NOT SENT: %s | %s", status, why, text)
            self.store.add_order(decision_id=decision_id, purpose=purpose, attempt=attempt - 1,
                                 request=to_json(request), status=status, note=why)
            return None, None, OrderOutcome(status, attempts=attempt - 1, comment=why)

        is_exit = purpose == "CLOSE"

        # ---- Gate 1: demo account. Gate 4: the server of the models. -------------------
        account = m.account_info()
        if account is None or account.trade_mode != m.ACCOUNT_TRADE_MODE_DEMO:
            return not_sent("REFUSED_NOT_DEMO", "the account is not a demo account (or is not readable)")
        if account.server != self.models["server"]:
            return not_sent("REFUSED_WRONG_SERVER", f"connected to {account.server}, the models are for {self.models['server']}")
        # ---- Gate 5: no STOP file. It blocks NEW ENTRIES only. --------------------------
        stop_present = Path(cfg.stop_file).exists()
        if stop_present and not is_exit:
            return not_sent("REFUSED_STOP_FILE", f"a file named STOP exists ({cfg.stop_file}): no new entry")

        # ---- Hard limit: volume ------------------------------------------------------
        volume = float(request.get("volume", 0))
        if not 0 < volume <= MAX_VOLUME + 1e-9:
            return not_sent("REFUSED_VOLUME", f"volume {volume} lot is not allowed (hard limit {MAX_VOLUME} lot)")
        if (request.get("symbol") != self.symbol or request.get("magic") != cfg.magic
                or request.get("action") != m.TRADE_ACTION_DEAL):
            return not_sent("REFUSED_BAD_REQUEST", "not a market order on our symbol with our magic number")

        # ---- Hard limits: orders sent per server day (counted in SQLite) ------------
        # Every send counts towards the 12 (entries, exits, retries), but reaching the
        # 12 blocks NEW ENTRIES only. An exit has its own limit: 30 close orders a day.
        sent_today = self.store.orders_sent_on(server_day)
        closes_today = self.store.closes_sent_on(server_day)
        if is_exit:
            if closes_today >= MAX_CLOSE_ATTEMPTS_PER_DAY:
                return not_sent("REFUSED_DAILY_CLOSE_LIMIT",
                                f"{closes_today} close orders were already sent on server day {server_day} (hard limit "
                                f"{MAX_CLOSE_ATTEMPTS_PER_DAY} close attempts). The position keeps its stop loss on the "
                                "server: look at the terminal and close it by hand if needed")
        elif sent_today >= MAX_ORDERS_PER_DAY:
            return not_sent("REFUSED_DAILY_ORDER_LIMIT", f"{sent_today} orders were already sent on server day "
                                                          f"{server_day} (hard limit {MAX_ORDERS_PER_DAY}): no new entry")

        # ---- Hard limit: positions. MT5 is asked again, now. --------------------------
        positions = m.positions_get(symbol=self.symbol)
        if positions is None:
            return not_sent("REFUSED_NO_POSITION_DATA", "the open positions could not be read")
        ours = [p for p in positions if p.magic == cfg.magic]
        buying = request.get("type") == m.ORDER_TYPE_BUY
        if purpose == "OPEN":
            if "position" in request:
                return not_sent("REFUSED_BAD_REQUEST", "an entry must not name a position")
            if len(ours) >= MAX_OPEN_POSITIONS:
                return not_sent("REFUSED_POSITION_OPEN", f"{len(ours)} position(s) with our magic number are already "
                                                         f"open (hard limit {MAX_OPEN_POSITIONS})")
            # Every entry carries its stop loss in the same request, on the losing side of the price.
            stop_distance = (float(request["price"]) - float(request.get("sl") or 0)) * (1 if buying else -1)
            if "sl" not in request or not float(request["sl"]) > 0 or not stop_distance > 0:
                return not_sent("REFUSED_NO_STOP_LOSS", "an entry must carry a stop loss on the losing side of its price")
            # A take profit is optional, but if there is one it is on the winning side of the price.
            if "tp" in request and not (float(request["tp"]) - float(request["price"])) * (1 if buying else -1) > 0:
                return not_sent("REFUSED_BAD_TAKE_PROFIT", "the take profit is not on the winning side of the entry price")
        else:
            # A close may only ever touch a position that carries our magic number.
            target = next((p for p in ours if int(p.ticket) == int(request.get("position", -1))), None)
            if target is None:
                return not_sent("REFUSED_NOT_OURS", f"position {request.get('position')} is not an open position "
                                                    "with our magic number")
            closes_it = buying == (target.type == m.POSITION_TYPE_SELL)      # a long is closed by selling
            if not closes_it or volume > float(target.volume) + 1e-9 or "sl" in request or "tp" in request:
                return not_sent("REFUSED_BAD_REQUEST", "the request would not simply close (part of) that position")

        # ---- An EXIT that goes on although the STOP file is present or the 12-per-day
        # limit is reached: said clearly in the log, and noted in the order's row.
        note = None
        if is_exit:
            remarks = []
            if stop_present:
                remarks.append("the STOP file is present")
                log.warning("STOP FILE PRESENT (%s): it blocks new entries only. This EXIT is allowed, because closing "
                            "reduces risk: %s", cfg.stop_file, text)
            if sent_today >= MAX_ORDERS_PER_DAY:
                remarks.append(f"the daily order limit is reached ({sent_today} sent, limit {MAX_ORDERS_PER_DAY})")
                log.warning("DAILY ORDER LIMIT REACHED (%d orders sent on server day %s, limit %d): it blocks new entries "
                            "only. This EXIT is allowed, as close attempt %d of at most %d today: %s", sent_today,
                            server_day, MAX_ORDERS_PER_DAY, closes_today + 1, MAX_CLOSE_ATTEMPTS_PER_DAY, text)
            if remarks:
                note = "exit allowed although " + " and ".join(remarks)

        # ---- order_check: asks the terminal whether the request WOULD be accepted. Places nothing.
        check = m.order_check(request)
        check_retcode = None if check is None else int(check.retcode)
        check_comment = "order_check returned nothing" if check is None else str(check.comment)
        check_margin = None if check is None else float(getattr(check, "margin", math.nan))
        tick, symbol = m.symbol_info_tick(self.symbol), m.symbol_info(self.symbol)
        spread_points = None
        if tick is not None and symbol is not None:
            spread_points = round((float(tick.ask) - float(tick.bid)) / float(symbol.point), 1)
        order_id = self.store.add_order(decision_id=decision_id, purpose=purpose, attempt=attempt - 1,
                                        request=to_json(request), check_retcode=check_retcode,
                                        check_comment=check_comment, check_margin=check_margin,
                                        spread_points=spread_points, status="CHECKED", note=note)
        log.info("order_check: retcode %s (%s), margin needed %s, spread now %s points",
                 check_retcode, check_comment, check_margin, spread_points)
        log.info("Request: %s", to_json(request))

        # ---- Gate 2: DRY_RUN is False. Gate 3: the --live-demo flag was given. ------
        if DRY_RUN or cfg.dry_run or not cfg.live_demo:
            log.info("DRY RUN - NOT SENT. Would have sent: %s", text)
            self.store.update_order(order_id, status="DRY_RUN")
            return None, None, OrderOutcome("DRY_RUN", attempts=attempt - 1, check_retcode=check_retcode,
                                            check_comment=check_comment, spread_points=spread_points)

        if check is None or check_retcode != 0:
            log.error("NOT SENT: order_check did not accept the request (%s %s): %s", check_retcode, check_comment, text)
            self.store.update_order(order_id, status="CHECK_FAILED")
            return None, None, OrderOutcome("CHECK_FAILED", attempts=attempt - 1, check_retcode=check_retcode,
                                            check_comment=check_comment, spread_points=spread_points)

        facts = {"server_day": server_day, "server_time": str(server_now), "sent_today": sent_today,
                 "closes_today": closes_today, "stop_present": stop_present,
                 "our_positions": len(ours), "spread_points": spread_points, "check_retcode": check_retcode}
        return order_id, facts, None

    def _confirm(self, request, purpose, result):
        """After a send that reported success: ask MT5 for the positions and see what really happened.

        Returns a dict: confirmed, volume (really filled), price (fill), position_ticket, position_sl.
        """
        m, cfg = self.mt5, self.cfg
        requested = float(request["volume"])
        seen = {"confirmed": False, "volume": float(getattr(result, "volume", 0) or 0),
                "price": float(getattr(result, "price", 0) or 0), "position_sl": None,
                "position_ticket": int(request["position"]) if purpose == "CLOSE" else None}
        for attempt in range(1 + cfg.confirm_retries):
            if attempt:
                self.sleep(cfg.confirm_retry_seconds)        # the terminal can need a moment
            positions = m.positions_get(symbol=self.symbol)
            if positions is None:
                continue
            ours = [p for p in positions if p.magic == cfg.magic]
            if purpose == "OPEN":
                # The ticket of a position is the ticket of the order that opened it.
                position = next((p for p in ours if int(p.ticket) == int(getattr(result, "order", 0) or 0)), None)
                if position is None and len(ours) == 1:
                    position = ours[0]                       # there was none before the send
                if position is not None:
                    seen.update(confirmed=True, volume=float(position.volume), price=float(position.price_open),
                                position_ticket=int(position.ticket), position_sl=float(position.sl))
                    return seen
            else:
                position = next((p for p in ours if int(p.ticket) == int(request["position"])), None)
                left = 0.0 if position is None else float(position.volume)
                if left < requested - 1e-9 or position is None:
                    seen.update(confirmed=True, volume=seen["volume"] or requested - left)
                    break
        if purpose == "CLOSE" and not seen["price"] > 0:
            # Some servers report the price only in the deal history.
            deals = m.history_deals_get(ticket=int(getattr(result, "deal", 0) or 0))
            if deals:
                seen["price"] = float(deals[0].price)
        return seen

    def _after_send(self, result, request, purpose, decision_id, order_id, attempt, intended_price, facts):
        """Handle the answer to one send. Returns (OrderOutcome, None) when finished,
        or (None, a fresh request) when one more try is allowed. Nothing is sent here.

            done            -> confirm with positions_get, store intended price, fill price, slippage, spread
            partial fill    -> the same, with the REAL filled volume; no second order for the rest
            requote /       -> at most max_requote_retries (2) retries, each with a fresh tick;
            price changed      the stop keeps its distance from the price
            rejected, no money, market closed, trade disabled, anything else -> log, NO retry
        """
        m, cfg, log = self.mt5, self.cfg, self.log
        text = self._describe(request, purpose)
        retcode = None if result is None else int(result.retcode)
        comment = "the terminal gave no answer" if result is None else str(result.comment)
        self.store.update_order(order_id, send_retcode=retcode, send_comment=comment)
        buying = request["type"] == m.ORDER_TYPE_BUY
        spread_points = facts["spread_points"]

        if retcode in (m.TRADE_RETCODE_DONE, m.TRADE_RETCODE_DONE_PARTIAL, m.TRADE_RETCODE_PLACED):
            seen = self._confirm(request, purpose, result)
            filled, fill_price = seen["volume"], seen["price"]
            partial = retcode == m.TRADE_RETCODE_DONE_PARTIAL or filled < float(request["volume"]) - 1e-9
            # Positive slippage = a worse price than intended (paid more, or sold for less).
            point = float(self._need(m.symbol_info(self.symbol), "symbol_info").point)
            slippage_points = (fill_price - intended_price) * (1 if buying else -1) / point
            status = "UNCONFIRMED" if not seen["confirmed"] else ("PARTIAL" if partial else "FILLED")
            self.store.update_order(order_id, status=status)
            self.store.add_fill(order_id=order_id, decision_id=decision_id, purpose=purpose,
                                ticket=int(getattr(result, "order", 0) or 0), volume_requested=float(request["volume"]),
                                volume_filled=filled, partial=int(partial), intended_price=intended_price,
                                request_price=float(request["price"]), fill_price=fill_price,
                                slippage_points=slippage_points, spread_points=spread_points,
                                confirmed=int(seen["confirmed"]), position_ticket=seen["position_ticket"],
                                deal_ticket=int(getattr(result, "deal", 0) or 0), position_sl=seen["position_sl"],
                                server_time=facts["server_time"])
            log.info("%s: %s | filled %g of %g lot at %.2f, intended %.2f, slippage %.1f points, spread %s points, "
                     "send number %d, position %s", status, text, filled, request["volume"], fill_price, intended_price,
                     slippage_points, spread_points, attempt, seen["position_ticket"])
            if not seen["confirmed"]:
                log.error("NOT CONFIRMED: the terminal reported success (retcode %s) but positions_get does not show it. "
                          "Look at the terminal. The next cycle reads the positions again.", retcode)
            if partial:
                log.warning("PARTIAL FILL: the real volume %g lot is recorded. No second order for the rest.", filled)
            if purpose == "OPEN" and seen["confirmed"] and not (seen["position_sl"] or 0) > 0:
                log.error("THE NEW POSITION SHOWS NO STOP LOSS ON THE SERVER. Look at the terminal now.")
            if purpose == "CLOSE" and facts.get("stop_present"):
                log.warning("THIS EXIT WAS SENT WHILE THE STOP FILE IS PRESENT (%s): position %s, result %s. "
                            "The STOP file blocks new entries only; no new entry is opened while it exists.",
                            cfg.stop_file, seen["position_ticket"], status)
            return OrderOutcome(status, attempts=attempt, check_retcode=facts["check_retcode"], volume_filled=filled,
                                fill_price=fill_price, slippage_points=slippage_points, retcode=retcode, comment=comment,
                                spread_points=spread_points, position_ticket=seen["position_ticket"],
                                confirmed=seen["confirmed"]), None

        requoted = retcode in (m.TRADE_RETCODE_REQUOTE, m.TRADE_RETCODE_PRICE_CHANGED)
        if requoted and attempt <= cfg.max_requote_retries:
            self.store.update_order(order_id, status="REQUOTE")
            fresh = self._with_fresh_price(request)
            log.warning("Requote / price changed (retcode %s). Retry %d of %d at the fresh price %.2f.",
                        retcode, attempt, cfg.max_requote_retries, fresh["price"])
            return None, fresh

        if result is None:
            # No answer at all: the order may or may not have been executed. It is NOT called
            # rejected. No retry. The next cycle reads the positions: a position that was
            # opened by this order is adopted and tied to this order row (status NO_ANSWER).
            self.store.update_order(order_id, status="NO_ANSWER")
            log.error("NO ANSWER - the terminal gave no answer to the send, THE RESULT IS UNKNOWN: %s. Not retried. "
                      "Look at the terminal. The next cycle reads the positions again.", text)
            return OrderOutcome("NO_ANSWER", attempts=attempt, check_retcode=facts["check_retcode"], retcode=None,
                                comment="no answer: look at the terminal, the result is unknown",
                                spread_points=spread_points), None

        # Not accepted: log it, no (more) retries.
        meaning = {m.TRADE_RETCODE_REJECT: "rejected", m.TRADE_RETCODE_NO_MONEY: "no money",
                   m.TRADE_RETCODE_MARKET_CLOSED: "market closed",
                   m.TRADE_RETCODE_TRADE_DISABLED: "trade disabled"}.get(retcode, "not accepted")
        if requoted:
            meaning = f"still requoted after {cfg.max_requote_retries} retries"
        self.store.update_order(order_id, status="REJECTED")
        log.error("REJECTED (retcode %s, %s) - %s: %s. Not retried.", retcode, comment, meaning, text)
        return OrderOutcome("REJECTED", attempts=attempt, check_retcode=facts["check_retcode"], retcode=retcode,
                            comment=f"{meaning}: {comment}", spread_points=spread_points), None

    # ------------------------------------------------------------ THE TWO SENDING FUNCTIONS
    def place_order(self, request, decision_id=None):
        """Send an ENTRY. One of the only two functions in this project that send an order.

        Before every send (also before a retry) _before_send() re-checks the five
        gates and the hard limits and runs mt5.order_check. The request must carry
        its stop loss. See the top of this file. A STOP file or 12 orders already
        sent on this server day: no entry.
        """
        cfg = self.cfg
        intended_price = float(request["price"])         # the price the decision was made on
        current, attempt = dict(request), 0
        while True:
            attempt += 1
            order_id, facts, not_sent = self._before_send(current, "OPEN", decision_id, attempt)
            if not_sent is not None:
                return not_sent
            # The gates and hard limits once more, as asserts, on what was measured a moment ago.
            assert not DRY_RUN and not cfg.dry_run and cfg.live_demo, "a gate is closed"
            assert 0 < float(current["volume"]) <= MAX_VOLUME + 1e-9, "volume above the hard limit"
            assert facts["our_positions"] < MAX_OPEN_POSITIONS, "a position of ours is already open"
            assert facts["sent_today"] < MAX_ORDERS_PER_DAY, "the daily order limit is reached"
            assert float(current["sl"]) > 0 and "position" not in current, "an entry must carry its stop loss"
            self.store.update_order(order_id, sent=1, server_day=facts["server_day"], status="SENDING")
            result = self.mt5.order_send(current)
            outcome, current = self._after_send(result, current, "OPEN", decision_id, order_id, attempt,
                                                intended_price, facts)
            if outcome is not None:
                return outcome

    def close_position(self, position, decision_id=None, comment="goldbot time exit"):
        """Close ONE position of ours at the market. The second function that sends an order.

        It only ever closes a position that carries our magic number: the position
        is looked up again in the terminal by its ticket, and _before_send() checks
        the magic number again before every send.

        An exit is NOT blocked by the STOP file or by the 12-per-day order limit:
        both block new entries only, because closing reduces risk. Everything else
        applies: demo account, DRY_RUN False, --live-demo, the server of the models,
        0.01 lot at most, order_check - and at most 30 close attempts per server day.
        """
        m, cfg, log = self.mt5, self.cfg, self.log
        ticket = int(position.ticket)
        positions = self._need(m.positions_get(symbol=self.symbol), "positions_get")
        live = next((p for p in positions if int(p.ticket) == ticket), None)
        if live is None:
            log.warning("Position %s is not open any more (closed by its stop loss or by hand). Nothing to close.", ticket)
            return OrderOutcome("ALREADY_CLOSED", position_ticket=ticket)
        if live.magic != cfg.magic or position.magic != cfg.magic:
            log.error("REFUSED_NOT_OURS - NOT SENT: position %s carries magic number %s, not ours (%s). "
                      "The bot never closes a position it did not open.", ticket, live.magic, cfg.magic)
            self.store.add_order(decision_id=decision_id, purpose="CLOSE", attempt=0, status="REFUSED_NOT_OURS",
                                 note=f"position {ticket} has magic number {live.magic}")
            return OrderOutcome("REFUSED_NOT_OURS", position_ticket=ticket)

        symbol = self._need(m.symbol_info(self.symbol), "symbol_info")
        tick = self._need(m.symbol_info_tick(self.symbol), "symbol_info_tick")
        closing_buy = live.type != m.POSITION_TYPE_BUY               # a short is closed by buying
        request = {
            "action": m.TRADE_ACTION_DEAL, "symbol": self.symbol, "volume": float(live.volume),
            "type": m.ORDER_TYPE_BUY if closing_buy else m.ORDER_TYPE_SELL,
            "position": ticket,                                       # close THIS position (hedging account)
            "price": float(tick.ask) if closing_buy else float(tick.bid),
            "deviation": cfg.deviation_points, "magic": cfg.magic, "comment": comment,
            "type_time": m.ORDER_TIME_GTC, "type_filling": self._filling(symbol),
        }
        intended_price = float(request["price"])
        current, attempt = request, 0
        while True:
            attempt += 1
            order_id, facts, not_sent = self._before_send(current, "CLOSE", decision_id, attempt)
            if not_sent is not None:
                return not_sent
            # The gates and hard limits once more, as asserts, on what was measured a moment ago.
            assert not DRY_RUN and not cfg.dry_run and cfg.live_demo, "a gate is closed"
            assert 0 < float(current["volume"]) <= MAX_VOLUME + 1e-9, "volume above the hard limit"
            assert current["position"] == ticket and current["magic"] == cfg.magic, "not a close of our position"
            assert facts["closes_today"] < MAX_CLOSE_ATTEMPTS_PER_DAY, "the daily limit of close attempts is reached"
            self.store.update_order(order_id, sent=1, server_day=facts["server_day"], status="SENDING")
            result = self.mt5.order_send(current)
            outcome, current = self._after_send(result, current, "CLOSE", decision_id, order_id, attempt,
                                                intended_price, facts)
            if outcome is not None:
                return outcome

    def move_stop_to_breakeven(self, position):
        """Move the stop loss of ONE position of ours to its entry price. The third (and last)
        function that sends a request to the trade server.

        It opens nothing and closes nothing: the request changes the stop loss of a position that
        carries our magic number, and nothing else (the take profit is sent unchanged). It can only
        REDUCE the risk: the new stop is the entry price, it must be better than the stop the
        position has now, and the price must be beyond it by more than the server's minimum distance.

        Due when --breakeven-r is above 0 and the position is ahead by at least that many times
        its present risk (entry to stop loss). Not due: returns NOT_DUE and does nothing at all.

        Like an exit it is not blocked by the STOP file or the 12-per-day limit. Everything else
        applies: demo account, DRY_RUN False, --live-demo, the server of the models, order_check -
        and at most 5 stop changes are sent per server day.
        """
        m, cfg, log = self.mt5, self.cfg, self.log
        ticket = int(position.ticket)
        positions = self._need(m.positions_get(symbol=self.symbol), "positions_get")
        live = next((p for p in positions if int(p.ticket) == ticket), None)
        if live is None:
            return OrderOutcome("ALREADY_CLOSED", position_ticket=ticket)
        if position.magic != cfg.magic or live.magic != cfg.magic:
            log.error("REFUSED_NOT_OURS - NOT SENT: position %s carries magic number %s, not ours (%s). "
                      "The bot never changes a position it did not open.", ticket, live.magic, cfg.magic)
            self.store.add_order(purpose="BREAKEVEN", attempt=0, status="REFUSED_NOT_OURS",
                                 note=f"position {ticket} has magic number {live.magic}")
            return OrderOutcome("REFUSED_NOT_OURS", position_ticket=ticket)

        symbol = self._need(m.symbol_info(self.symbol), "symbol_info")
        tick = self._need(m.symbol_info_tick(self.symbol), "symbol_info_tick")
        direction = 1 if live.type == m.POSITION_TYPE_BUY else -1
        entry, stop = float(live.price_open), float(live.sl)
        price = float(tick.bid) if direction == 1 else float(tick.ask)      # where the position would be closed now
        risk_usd = (entry - stop) * direction                               # above 0: the stop is on the losing side
        gain_usd = (price - entry) * direction
        new_stop = round(entry + direction * cfg.lock_r * max(risk_usd, 0.0), int(symbol.digits))   # lock_r 0: the entry
        minimum = float(getattr(symbol, "trade_stops_level", 0) or 0) * float(symbol.point)
        if not cfg.breakeven_r > 0 or not stop > 0 or not risk_usd > 0 or gain_usd < cfg.breakeven_r * risk_usd:
            return OrderOutcome("NOT_DUE", position_ticket=ticket)
        if not (price - new_stop) * direction > minimum:
            return OrderOutcome("NOT_DUE", position_ticket=ticket)          # too close to the price for the server

        request = {"action": m.TRADE_ACTION_SLTP, "symbol": self.symbol, "position": ticket, "sl": new_stop,
                   "tp": float(getattr(live, "tp", 0.0) or 0.0), "magic": cfg.magic}
        text = (f"BREAKEVEN: stop loss of position {ticket} from {stop:.2f} to {new_stop:.2f} (entry {entry:.2f}) "
                f"(ahead by {gain_usd:.2f} USD of price, risk was {risk_usd:.2f}, trigger {cfg.breakeven_r:g} x the risk)")
        server_now = self._server_now()
        server_day = str(server_now.date())

        def not_sent(status, why):
            log.error("%s - NOT SENT: %s | %s", status, why, text)
            self.store.add_order(purpose="BREAKEVEN", attempt=0, request=to_json(request), status=status, note=why)
            return OrderOutcome(status, comment=why, position_ticket=ticket)

        # ---- Gate 1: demo account. Gate 4: the server of the models. -------------------
        account = m.account_info()
        if account is None or not account.trade_mode == m.ACCOUNT_TRADE_MODE_DEMO:
            return not_sent("REFUSED_NOT_DEMO", "the account is not a demo account (or is not readable)")
        if not account.server == self.models["server"]:
            return not_sent("REFUSED_WRONG_SERVER", f"connected to {account.server}, the models are for {self.models['server']}")
        # ---- Hard limit: stop changes sent per server day (counted in SQLite) -----------
        moves_today = self.store.stop_moves_sent_on(server_day)
        if moves_today >= MAX_STOP_MOVES_PER_DAY:
            return not_sent("REFUSED_DAILY_STOP_MOVE_LIMIT",
                            f"{moves_today} stop changes were already sent on server day {server_day} "
                            f"(hard limit {MAX_STOP_MOVES_PER_DAY})")

        # ---- order_check: asks the terminal whether the request WOULD be accepted. Changes nothing.
        check = m.order_check(request)          # a question only
        check_retcode = None if check is None else int(check.retcode)
        check_comment = "order_check returned nothing" if check is None else str(check.comment)
        order_id = self.store.add_order(purpose="BREAKEVEN", attempt=0, request=to_json(request),
                                        check_retcode=check_retcode, check_comment=check_comment, status="CHECKED")
        log.info("%s", text)
        log.info("order_check: retcode %s (%s). Request: %s", check_retcode, check_comment, to_json(request))

        # ---- Gate 2: DRY_RUN is False. Gate 3: the --live-demo flag was given. ------
        if not cfg.live_demo or cfg.dry_run or DRY_RUN:
            log.info("DRY RUN - NOT SENT. Would have moved the stop loss: %s", text)
            self.store.update_order(order_id, status="DRY_RUN")
            return OrderOutcome("DRY_RUN", check_retcode=check_retcode, check_comment=check_comment, position_ticket=ticket)
        if check_retcode != 0 or check is None:
            log.error("NOT SENT: order_check did not accept the request (%s %s): %s", check_retcode, check_comment, text)
            self.store.update_order(order_id, status="CHECK_FAILED")
            return OrderOutcome("CHECK_FAILED", check_retcode=check_retcode, check_comment=check_comment,
                                position_ticket=ticket)

        # The gates and hard limits once more, as asserts, on what was measured a moment ago.
        assert not DRY_RUN and not cfg.dry_run and cfg.live_demo, "a gate is closed"
        assert request["action"] == m.TRADE_ACTION_SLTP and "volume" not in request and "type" not in request, \
            "not a change of a stop loss"
        assert request["position"] == ticket and request["magic"] == cfg.magic and live.magic == cfg.magic, \
            "not a position of ours"
        assert (request["sl"] - stop) * direction > 0 and (price - request["sl"]) * direction > 0, \
            "the new stop loss does not reduce the risk"
        assert moves_today < MAX_STOP_MOVES_PER_DAY, "the daily limit of stop changes is reached"
        self.store.update_order(order_id, sent=1, server_day=server_day, status="SENDING")
        result = self.mt5.order_send(request)
        retcode = None if result is None else int(result.retcode)
        status = "NO_ANSWER" if result is None else "REJECTED"
        if retcode == m.TRADE_RETCODE_DONE:
            # Ask MT5 what the position's stop loss is now: the answer alone is not believed.
            after = m.positions_get(symbol=self.symbol)
            seen = None if after is None else next((p for p in after if int(p.ticket) == ticket), None)
            moved = seen is not None and abs(float(seen.sl) - new_stop) < float(symbol.point) / 2
            status = "MOVED" if moved else "UNCONFIRMED"
        self.store.update_order(order_id, status=status, send_retcode=retcode,
                                send_comment=None if result is None else str(getattr(result, "comment", "")))
        if status == "MOVED":
            log.info("MOVED: the stop loss of position %s is now at %.2f (entry %.2f). The trade can no longer "
                     "lose more than the spread, slippage and swap.", ticket, new_stop, entry)
        else:
            log.error("%s: the stop loss was NOT confirmed at %.2f (answer %s). The position keeps the stop loss "
                      "the server shows.", status, new_stop, retcode)
        return OrderOutcome(status, attempts=1, check_retcode=check_retcode, check_comment=check_comment,
                            retcode=retcode, position_ticket=ticket, confirmed=status == "MOVED")

    # ------------------------------------------------------------ between two candles
    def watch(self):
        """Between two candles: look at our open position and move its stop loss to break-even when
        that is due. Does nothing unless --breakeven-r is above 0. Never opens or closes anything.
        Returns the outcomes (empty: nothing was due). No failure in here stops the bot."""
        try:
            return self._watch()
        except Exception as error:                          # MT5 gone, database busy, ...: the next look tries again
            self.log.error("The look at the open position between two candles failed (%s: %s). Nothing was changed.",
                           type(error).__name__, error)
            return []

    def _watch(self):
        cfg = self.cfg
        if not cfg.breakeven_r > 0 or not self.mt5.initialize():
            return []
        positions = self._need(self.mt5.positions_get(symbol=self.symbol), "positions_get")
        outcomes = []
        for p in positions:
            ticket = int(p.ticket)
            if p.magic != cfg.magic or ticket in self.breakeven_done:
                continue
            outcome = self.move_stop_to_breakeven(p)
            if outcome.status == "NOT_DUE":
                continue
            outcomes.append(outcome)
            failures = self.breakeven_failures.get(ticket, 0) + 1
            self.breakeven_failures[ticket] = failures
            # Finished for this run: moved, rehearsed (dry run), refused by a gate or a limit, or failed 3 times.
            if outcome.status in ("MOVED", "DRY_RUN") or outcome.status.startswith("REFUSED") or failures >= 3:
                self.breakeven_done.add(ticket)
                if outcome.status not in ("MOVED", "DRY_RUN"):
                    self.log.error("Break-even for position %s is given up until the bot is restarted (%s). "
                                   "The position keeps its stop loss on the server.", ticket, outcome.status)
        return outcomes

    def sleep_and_watch(self, wait):
        """Wait for the next cycle. With --breakeven-r: in steps, with a look at the open position after each."""
        if not self.cfg.breakeven_r > 0:
            self.sleep(wait)
            return
        left = float(wait)
        while left > 0:
            step = min(float(self.cfg.watch_seconds), left)
            self.sleep(step)
            left -= step
            if left > 0:
                self.watch()

    # ------------------------------------------------------------ loop
    def run_forever(self):
        """One cycle per closed H1 candle. After a failed attempt: retry with backoff."""
        while True:
            decision = self.cycle()
            utc = pd.Timestamp(self.clock())
            until_next_hour = (utc.ceil("h") - utc).total_seconds() + 5      # 5 seconds after the candle closes
            wait = until_next_hour if decision.final else min(self.next_retry_seconds(), until_next_hour)
            self.log.info("%s (%s). Next attempt in %.0f s.", decision.action, decision.reason, wait)
            self.sleep_and_watch(wait)


def keep_pc_awake():
    """Ask Windows not to go to sleep by itself for as long as this program runs. A sleeping PC stops
    the bot: an open trade then has only its stop loss and take profit on the server, and nobody
    moves a stop or makes the time exit. Returns True if Windows accepted the request.
    It does not help against a closed laptop lid, the sleep button or a shutdown. Sends nothing."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    except Exception:
        return False


def claim_single_live_copy(lock_file):
    """Only ONE live copy of the bot may run on a database. Returns an open file that holds an
    operating-system lock on `lock_file`, or None if another running copy holds it.

    The lock belongs to the process: it is gone the moment the process ends, however it ends
    (also a crash or a closed window), so it can never be left behind and block a restart.
    Keep the returned file open for as long as the bot runs. Sends nothing, touches no order.
    """
    import msvcrt                                    # Windows only, as MetaTrader 5 is
    Path(lock_file).parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock_file, "a+b")
    try:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)      # does not wait: fails at once if it is taken
    except OSError:
        handle.close()
        return None
    return handle


def main():
    parser = argparse.ArgumentParser(description="Gold bot. Dry run unless DRY_RUN is False in bot.py AND --live-demo is given.")
    parser.add_argument("--once", action="store_true", help="process the newest closed candle and exit")
    parser.add_argument("--live-demo", action="store_true",
                        help="send orders to the DEMO account. Works only if DRY_RUN = False in bot.py.")
    parser.add_argument("--strategy", default="model", choices=("model",) + patterns.NAMES,
                        help="where the direction of a new trade comes from: the direction model (default) or one "
                             "chart pattern. No pattern passed the back-test; none has a proven edge.")
    parser.add_argument("--tp-r", type=float, default=2.0,
                        help="take profit at this many stop distances from the entry (default 2 = reward 2 : risk 1; 0 = none)")
    parser.add_argument("--sl-usd", type=float, default=0.0,
                        help="fixed stop distance in USD of price, for example 8 (default 0 = from the volatility model)")
    parser.add_argument("--sl-atr", type=float, default=0.0,
                        help="stop distance as a multiple of ATR(14) of the H1 candles, for example 2 (default 0 = not used)")
    parser.add_argument("--hold-candles", type=int, default=RISK.hold_candles,
                        help="time exit after this many closed H1 candles (default 4). 0 = no time exit: the trade "
                             "ends at its take profit, its stop loss or the weekend exit; needs --tp-r above 0")
    parser.add_argument("--lock-r", type=float, default=0.0,
                        help="with --breakeven-r: move the stop to the entry price plus this many times the risk, "
                             "for example 0.3, so that a part of the profit is kept (default 0 = the entry price)")
    parser.add_argument("--breakeven-r", type=float, default=0.0,
                        help="move the stop loss to the entry price once the trade is ahead by this many times its "
                             "risk, for example 1 (default 0 = never). It only ever reduces the risk")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("STOP: do not run this file with python -O. It would switch off the safety asserts.")

    cfg = BotConfig(dry_run=DRY_RUN, live_demo=args.live_demo, strategy=args.strategy, take_profit_r=args.tp_r,
                    stop_usd=args.sl_usd, stop_atr=args.sl_atr, hold_candles=args.hold_candles,
                    breakeven_r=args.breakeven_r, lock_r=args.lock_r)
    live_lock = None
    if cfg.live_demo and not cfg.dry_run:
        # A second live copy would decide and record the same things twice. A dry run takes no
        # lock: it sends nothing. (It does write its own decisions to the same database, and a
        # dry run by hand may adopt a position there before the live copy does. Harmless, but
        # keep dry runs for when no live copy is running.)
        live_lock = claim_single_live_copy(Path(cfg.db_file).with_suffix(".lock"))
        if live_lock is None:
            raise SystemExit("STOP: the lock for the live bot could not be taken. Another live copy of the bot is "
                             f"already running on this database ({cfg.db_file}), or the lock file next to it cannot "
                             "be used. Only one copy may run. This copy does nothing and ends.")

    import MetaTrader5 as mt5

    bot = Bot(mt5, cfg)
    if args.live_demo and DRY_RUN:
        bot.log.warning("--live-demo was given, but DRY_RUN is True in bot.py: this is still a dry run, nothing is sent.")
    try:
        if not args.once:
            if keep_pc_awake():
                bot.log.info("Windows was asked not to go to sleep by itself while the bot runs. A closed lid, the "
                             "sleep button or a shutdown still stop the bot.")
            else:
                bot.log.warning("Windows could not be asked to stay awake. If the PC goes to sleep the bot stops with it.")
        if args.once:
            decision = bot.cycle()
            bot.log.info("RESULT of this cycle: %s - %s", decision.action, decision.reason)
            return 0
        bot.run_forever()
    except KeyboardInterrupt:
        bot.log.info("Stopped by the user.")
    finally:
        bot._disconnect()
        bot.store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""PART 8 + PART 9 - scenario tests for bot.py with a FAKE MT5 object.

Run with:  python test_bot.py
Every test prints its name with PASS or FAIL. The exit code is 1 if any test fails.

NO REAL TERMINAL, NO REAL ORDER
    - The bot talks to the FakeMT5 class below. The real MetaTrader5 package is
      never imported by this file or by anything it imports (a test checks it).
    - The fake's candles are the real XAUUSD H1 candles from data/xauusd_h1.csv
      and the real saved models are used, so a whole cycle runs as it would live.

HOW THE SENDER IS TESTED
    - The fake's send function is a TRAP by default: any call is counted and
      raises an error. The runner checks the counter after EVERY test.
    - Only a test that opens every gate on purpose (the helper live_demo) lets
      the fake answer. It then plays back prepared answers and changes the
      fake's positions the way a real fill would.
    - The fake also counts every send that was not preceded by an order_check of
      the very same request. The runner checks that counter after every test too.
    - bot.DRY_RUN is set back to True before every test, whatever bot.py says.

FIX AFTER PART 9 (GROUP 4)
    The STOP file and the 12-orders-per-server-day limit block NEW ENTRIES only.
    An exit (close_position on a position with our magic number) is always
    allowed through them; it keeps the four other gates and has its own hard
    limit of 30 close attempts per server day. Two older tests asserted the old
    behaviour ("STOP and the 12 limit also block exits") and were changed to the
    new one: "gate closed for entries: STOP file" and "12-per-day limit" in
    GROUP 2, and the assert test in GROUP 3 got the new limit. Nothing else changed.

SECOND FIX AFTER PART 9 (GROUP 5)
    1. No trade is held over the weekend: an entry is allowed only if its time
       exit comes at least 1 hour before the Friday close (23:00 server time),
       and a position still open in the last hour before that close is closed.
    2. Positions in MT5 with our magic number are the source of truth: one the
       database does not know is adopted ("adopted after restart"); a trade the
       database has and MT5 no longer has gets its exit recorded from the deal
       history, and no close is sent for it.
    Two older tests in GROUP 3 asserted what is now different and were changed:
    the Friday-evening rule (was: no entry from hour 20; now: from hour 19) and
    "a failed close is tried again" (its hand-made position is now adopted, so
    the database has an OPEN fill before the CLOSE fill).

THIRD FIX AFTER PART 9 (GROUP 6) - from the independent review, results/14
    An EXIT is not held back by:
    1. the one-decision-per-candle key (a run that died before it sent the
       close, a close that failed, or a dry run by hand may hold it). The row
       of an exit keeps its key, so no entry follows in the hour of an exit;
    2. candles that cannot be read, or a candle history that is behind the
       ticks (the hold time is counted by the clock, without the night break);
    3. a failed reconciliation;
    4. a PC clock that is behind the server (the tick time is used).
    A database that cannot be written does hold it back (every send is recorded
    first), but the bot survives it and tries again.
    And NEW ENTRIES are blocked while the database has an open trade that MT5
    does not show and the history does not explain.
    Smaller: a send without an answer is NO_ANSWER (not REJECTED) and its
    position is tied to its order when adopted; a decision cut off after its
    fill is completed; the day state is written in a safe order; only one live
    copy may run on a database (an operating-system lock).
    One older test asserted what is now different and was changed: "no answer
    from the terminal" in GROUP 2 expected the status REJECTED, now NO_ANSWER.
"""
import ast
import itertools
import logging
import os
import shutil
import sqlite3
import sys
import tempfile
import traceback
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import bot as botmod
import risk
from bot import MAGIC, RISK, Bot, BotConfig

PROJECT_DIR = Path(__file__).resolve().parent
EPOCH = pd.Timestamp("1970-01-01")
HOUR = pd.Timedelta(hours=1)
SEND = "order_send"                    # the name of the MT5 function that sends an order
DRY_RUN_ON_DISK = botmod.DRY_RUN       # what bot.py says right now (reported at the end, restored at the end)


def epoch(time):
    """Seconds since 1970 for a time without timezone (this is how MT5 gives server times)."""
    return int((pd.Timestamp(time) - EPOCH) / pd.Timedelta(seconds=1))


# Real candles, in the same layout as mt5.copy_rates_from_pos returns them.
RAW = pd.read_csv(PROJECT_DIR / "data" / "xauusd_h1.csv", parse_dates=["time"])
RATE_DTYPE = np.dtype([("time", "<i8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"), ("close", "<f8"),
                       ("tick_volume", "<u8"), ("spread", "<i4"), ("real_volume", "<u8")])
ALL_RATES = np.zeros(len(RAW), dtype=RATE_DTYPE)
ALL_RATES["time"] = [epoch(t) for t in RAW["time"]]
for _name in ["open", "high", "low", "close", "tick_volume", "spread", "real_volume"]:
    ALL_RATES[_name] = RAW[_name].to_numpy()

WEDNESDAY_13 = "2026-12-23 13:00:10"       # an ordinary trading hour; the newest closed candle is 12:00
FAKES, BOTS = [], []
TICKETS = itertools.count(555001)


# ---------------------------------------------------------------------------
# The fake world: a clock, a calendar file, a STOP file place and a fake MT5 module
# ---------------------------------------------------------------------------
class World:
    """The clock and the files of one test."""

    def __init__(self, folder, server_time=WEDNESDAY_13):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.sleeps = []
        self.stop_file = self.folder / "STOP"           # each test has its own "project folder"
        self.calendar = self.folder / "calendar_usd_live.csv"
        # Part 9: the calendar the models were trained with (a copy of the EA's file,
        # with real future events up to 2027-01-07).
        text = (PROJECT_DIR / "data" / "calendar_usd_v2.csv").read_text(encoding="utf-8")
        self.calendar.write_text(text, encoding="utf-8")
        self.set_time(server_time)

    def set_time(self, server_time, calendar_age_hours=0.2):
        self.server_now = pd.Timestamp(server_time)
        self.utc = self.server_now - 2 * HOUR          # all test dates are in winter: server = UTC+2
        written = epoch(self.utc) - calendar_age_hours * 3600
        os.utime(self.calendar, (written, written))

    def clock(self):
        return self.utc.to_pydatetime()

    def sleep(self, seconds):
        self.sleeps.append(seconds)


class FakeMT5:
    """Stands in for the MetaTrader5 module. Same function names, same constants."""

    TIMEFRAME_H1 = 16385
    ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_TRADE_MODE_CONTEST, ACCOUNT_TRADE_MODE_REAL = 0, 1, 2
    SYMBOL_TRADE_MODE_DISABLED, SYMBOL_TRADE_MODE_FULL = 0, 4
    ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1
    POSITION_TYPE_BUY, POSITION_TYPE_SELL = 0, 1
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_SLTP = 6
    ORDER_TIME_GTC = 0
    ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 1, 2
    TRADE_RETCODE_REQUOTE, TRADE_RETCODE_REJECT, TRADE_RETCODE_PLACED = 10004, 10006, 10008
    TRADE_RETCODE_DONE, TRADE_RETCODE_DONE_PARTIAL = 10009, 10010
    TRADE_RETCODE_TRADE_DISABLED, TRADE_RETCODE_MARKET_CLOSED, TRADE_RETCODE_NO_MONEY = 10017, 10018, 10019
    TRADE_RETCODE_PRICE_CHANGED, TRADE_RETCODE_INVALID_FILL = 10020, 10030
    DEAL_ENTRY_IN, DEAL_ENTRY_OUT = 0, 1
    DEAL_TYPE_BUY, DEAL_TYPE_SELL = 0, 1
    DEAL_REASON_CLIENT, DEAL_REASON_EXPERT, DEAL_REASON_SL, DEAL_REASON_TP, DEAL_REASON_SO = 0, 3, 4, 5, 6

    def __init__(self, world):
        self.world = world
        self.terminal_running = True
        self.logged_in = True
        self.connected = True
        self.demo = True
        self.account_mode = None          # set to force a trade mode (for example CONTEST)
        self.server = "MetaQuotes-Demo"
        self.algo_allowed = True
        self.symbol_exists = True
        self.symbol_trade_mode = self.SYMBOL_TRADE_MODE_FULL
        self.stops_level = 0
        self.volume_min = 0.01
        self.volume_step = 0.01
        self.filling_mode = 1             # bit 1 = fill-or-kill allowed
        self.equity = 100_000.0
        self.spread = 0.15                # USD = 15 points
        self.price_offset = 0.0           # moves bid and ask (used to give a "fresh price")
        self.tick_time = None             # None = 2 seconds ago
        self.positions = []
        self.deals = []                   # the account history
        self.rates = ALL_RATES
        self.stale_history_calls = 0      # the first N history calls return candles that are 3 hours old
        self.fail_after = {}              # function name -> calls that still work before it returns None
        self.calls = Counter()
        self.check_requests = []
        self.check_retcode = 0            # what order_check answers (0 = would be accepted)
        self.sending_allowed = False      # False: the send function is a TRAP
        self.send_queue = []              # prepared answers of the send function (empty: "done")
        self.sent_requests = []
        self.forbidden_calls = 0          # sends while sending was not allowed
        self.unchecked_sends = 0          # sends without an order_check of the same request just before
        FAKES.append(self)

    def _works(self, name):
        self.calls[name] += 1
        allowed = self.fail_after.get(name)
        return allowed is None or self.calls[name] <= allowed

    # ---- connection -------------------------------------------------------
    def initialize(self, *args, **kwargs):
        self.calls["initialize"] += 1
        return self.terminal_running

    def shutdown(self):
        self.calls["shutdown"] += 1

    def last_error(self):
        return (-1, "fake error")

    def terminal_info(self):
        if not self.terminal_running:
            return None
        return SimpleNamespace(connected=self.connected, trade_allowed=self.algo_allowed, tradeapi_disabled=False)

    def account_info(self):
        if not self._works("account_info") or not self.terminal_running or not self.logged_in:
            return None
        mode = self.ACCOUNT_TRADE_MODE_DEMO if self.demo else self.ACCOUNT_TRADE_MODE_REAL
        if self.account_mode is not None:
            mode = self.account_mode
        return SimpleNamespace(trade_mode=mode, server=self.server, equity=self.equity, balance=self.equity,
                               trade_allowed=True, trade_expert=True)

    # ---- market data ------------------------------------------------------
    def symbol_info(self, name):
        if not self._works("symbol_info") or not self.symbol_exists or name != "XAUUSD":
            return None
        return SimpleNamespace(point=0.01, digits=2, trade_contract_size=100.0, volume_min=self.volume_min,
                               volume_step=self.volume_step, volume_max=100.0, trade_stops_level=self.stops_level,
                               trade_mode=self.symbol_trade_mode, filling_mode=self.filling_mode, visible=True)

    def _visible_rates(self):
        return self.rates[self.rates["time"] <= epoch(self.world.server_now)]

    def symbol_info_tick(self, name):
        if not self._works("symbol_info_tick"):
            return None
        closed = self._visible_rates()
        closed = closed[closed["time"] + 3600 <= epoch(self.world.server_now)]
        bid = round(float(closed["close"][-1]) + self.price_offset, 2)
        tick_time = self.tick_time or (self.world.server_now - pd.Timedelta(seconds=2))
        return SimpleNamespace(bid=bid, ask=round(bid + self.spread, 2), time=epoch(tick_time))

    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        if not self._works("copy_rates_from_pos"):
            return None
        rates = self._visible_rates()
        if self.stale_history_calls > 0:          # what the real terminal did in Part 8, Step 0: old history first
            self.stale_history_calls -= 1
            rates = rates[:-3]
        if start:
            rates = rates[:-start]
        return rates[-count:].copy()

    def positions_get(self, symbol=None, ticket=None):
        if not self._works("positions_get"):
            return None
        return tuple(p for p in self.positions if ticket is None or p.ticket == ticket)

    def history_deals_get(self, *args, position=None, ticket=None, **kwargs):
        if not self._works("history_deals_get"):
            return None
        if position is not None:
            return tuple(d for d in self.deals if d.position_id == position)
        if ticket is not None:
            return tuple(d for d in self.deals if d.ticket == ticket)
        return tuple(self.deals)

    # ---- orders -----------------------------------------------------------
    def order_check(self, request):
        """Checks a request, places nothing."""
        self.calls["order_check"] += 1
        self.check_requests.append(dict(request))
        return SimpleNamespace(retcode=self.check_retcode, comment="Done" if self.check_retcode == 0 else "Not accepted",
                               margin=36.5)

    def order_send(self, request):
        """Stands where the real MT5 send function is.

        By default it is a TRAP: calling it is a test failure. Only when a test
        has set sending_allowed does it answer, with the next prepared answer.
        """
        if not self.sending_allowed:
            self.forbidden_calls += 1
            raise AssertionError("the MT5 send function was called while sending was not allowed")
        if not self.check_requests or self.check_requests[-1] != request:
            self.unchecked_sends += 1
        self.sent_requests.append(dict(request))
        if request.get("action") == self.TRADE_ACTION_SLTP:       # a change of stop loss / take profit: no deal, no fill
            prepared = self.send_queue.pop(0) if self.send_queue else SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, comment="")
            if prepared is not None and prepared.retcode == self.TRADE_RETCODE_DONE and not getattr(prepared, "ghost", False):
                target = next(p for p in self.positions if p.ticket == request["position"])
                target.sl, target.tp = request["sl"], request["tp"]
            return prepared
        prepared = self.send_queue.pop(0) if self.send_queue else answer(self.TRADE_RETCODE_DONE)
        result = prepared(request) if callable(prepared) else prepared
        self.price_offset += 0.50                 # the market has moved: the next price is a fresh one
        filled = result is not None and result.retcode in (self.TRADE_RETCODE_DONE, self.TRADE_RETCODE_DONE_PARTIAL)
        if filled and not result.ghost:
            self._fill(request, result)
        return result

    def _fill(self, request, result):
        """Change the positions and the history the way a real fill does."""
        now = epoch(self.world.server_now)
        deal = dict(ticket=result.deal, order=result.order, time=now, type=request["type"], magic=request["magic"],
                    volume=result.volume, price=result.price, commission=0.0, swap=0.0, fee=0.0,
                    symbol=request["symbol"], comment=request.get("comment", ""), reason=self.DEAL_REASON_EXPERT)
        if "position" in request:                 # a close
            target = next(p for p in self.positions if p.ticket == request["position"])
            direction = 1 if target.type == self.POSITION_TYPE_BUY else -1
            profit = round((result.price - target.price_open) * direction * 100.0 * result.volume, 2)
            target.volume = round(target.volume - result.volume, 8)
            if target.volume <= 1e-9:
                self.positions.remove(target)
            self.deals.append(SimpleNamespace(entry=self.DEAL_ENTRY_OUT, position_id=target.ticket, profit=profit, **deal))
        else:                                     # an entry: the position's ticket is the order's ticket
            self.positions.append(SimpleNamespace(
                ticket=result.order, time=now, volume=result.volume, magic=request["magic"], symbol=request["symbol"],
                type=self.POSITION_TYPE_BUY if request["type"] == self.ORDER_TYPE_BUY else self.POSITION_TYPE_SELL,
                price_open=result.price, sl=float(request.get("sl", 0.0)) if result.keep_sl else 0.0))
            self.deals.append(SimpleNamespace(entry=self.DEAL_ENTRY_IN, position_id=result.order, profit=0.0, **deal))

    def hit_stop(self, position):
        """The server closes a position at its stop loss (no request from the bot)."""
        direction = 1 if position.type == self.POSITION_TYPE_BUY else -1
        self.positions.remove(position)
        self.deals.append(SimpleNamespace(
            ticket=next(TICKETS), order=next(TICKETS), time=epoch(self.world.server_now), magic=position.magic,
            type=self.DEAL_TYPE_SELL if direction == 1 else self.DEAL_TYPE_BUY, entry=self.DEAL_ENTRY_OUT,
            position_id=position.ticket, volume=position.volume, price=position.sl, commission=0.0, swap=0.0, fee=0.0,
            profit=round((position.sl - position.price_open) * direction * 100.0 * position.volume, 2),
            symbol="XAUUSD", comment="sl", reason=self.DEAL_REASON_SL))


def answer(retcode, volume=None, slip=0.0, comment="", ghost=False, keep_sl=True):
    """A prepared answer of the fake's send function.

    slip    the fill price is this many USD above the request price
    ghost   "done" is reported but nothing happens to the positions (to test the confirmation)
    keep_sl False: the new position shows no stop loss
    """
    def build(request):
        filled = request["volume"] if volume is None else volume
        return SimpleNamespace(retcode=retcode, volume=filled, price=round(request["price"] + slip, 2),
                               order=next(TICKETS), deal=next(TICKETS), comment=comment, ghost=ghost, keep_sl=keep_sl)
    return build


def position(world, opened, kind=FakeMT5.POSITION_TYPE_BUY, volume=0.01, magic=MAGIC, ticket=900001):
    return SimpleNamespace(ticket=ticket, time=epoch(opened), type=kind, volume=volume, magic=magic,
                           symbol="XAUUSD", price_open=3650.0, sl=3620.0)


def make_bot(world, fake, **settings):
    """A bot that talks to the fake. Its database, log, calendar and STOP file live in the test's own folder."""
    settings.setdefault("dry_run", True)
    cfg = BotConfig(db_file=world.folder / "bot.db", log_file=world.folder / "bot.log",
                    calendar_file=world.calendar, stop_file=world.stop_file, **settings)
    logger = logging.getLogger(f"test.{world.folder.name}.{len(BOTS)}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(world.folder / "bot.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(handler)
    bot = Bot(fake, cfg, clock=world.clock, sleep=world.sleep, logger=logger)
    BOTS.append(bot)
    return bot


def start(folder, server_time=WEDNESDAY_13, **settings):
    """A dry-run bot, as `python bot.py` gives. The fake's send function stays a trap."""
    world = World(folder, server_time)
    fake = FakeMT5(world)
    return world, fake, make_bot(world, fake, **settings)


def live_bot(world, fake, **settings):
    return make_bot(world, fake, dry_run=False, live_demo=True, **settings)


def live_demo(folder, server_time=WEDNESDAY_13, **settings):
    """EVERY GATE OPEN, on the fake: DRY_RUN False, --live-demo given, demo account, right server, no STOP file."""
    world = World(folder, server_time)
    fake = FakeMT5(world)
    botmod.DRY_RUN = False                # in memory only; the runner sets it back to True before every test
    fake.sending_allowed = True
    return world, fake, live_bot(world, fake, **settings)


def entry(bot, fake, direction=1, lots=0.01, stop_usd=30.0):
    """A proper entry request, built by the bot's own function at the fake's current price."""
    symbol, tick = fake.symbol_info("XAUUSD"), fake.symbol_info_tick("XAUUSD")
    price = tick.ask if direction == 1 else tick.bid
    return bot._entry_request(direction, lots, price, stop_usd, symbol, fake.world.server_now)


def rows(bot, table, where="1=1"):
    cursor = bot.store.db.execute(f"SELECT * FROM {table} WHERE {where} ORDER BY id")
    names = [c[0] for c in cursor.description]
    return [dict(zip(names, r)) for r in cursor.fetchall()]


def log_text(world):
    return (world.folder / "bot.log").read_text(encoding="utf-8")


def both_functions_refuse(world, fake, bot, expected):
    """With a gate closed: an entry AND a close are refused, and nothing reaches the send function."""
    fake.positions = []
    opened = bot.place_order(entry(bot, fake))
    assert opened.status == expected, opened
    ours = position(world, "2026-12-23 03:00:05")
    fake.positions = [ours]
    closed = bot.close_position(ours)
    assert closed.status == expected, closed
    assert fake.sent_requests == [] and fake.positions == [ours] and ours.volume == 0.01
    assert all(order["sent"] == 0 for order in rows(bot, "orders"))
    assert rows(bot, "fills") == []


# ---------------------------------------------------------------------------
# GROUP 1 - the scenarios of Part 8 (still valid)
# ---------------------------------------------------------------------------
def test_01_terminal_closed(folder):
    world, fake, bot = start(folder)
    fake.terminal_running = False
    first = bot.cycle()
    assert first.action == "SKIP" and "cannot reach the MT5 terminal" in first.reason, first.reason
    assert not first.final
    wait_1 = bot.next_retry_seconds()
    bot.cycle()
    bot.cycle()
    wait_3 = bot.next_retry_seconds()
    assert (wait_1, wait_3) == (5, 20), (wait_1, wait_3)          # backoff: 5 s, 10 s, 20 s
    assert fake.calls["order_check"] == 0
    assert all(r["candle_time"] is None for r in rows(bot, "decisions"))   # no candle was used up
    # The terminal comes back: the same candle is still available and is decided now.
    fake.terminal_running = True
    after = bot.cycle()
    assert after.final and after.action.startswith("OPEN"), after
    assert bot.next_retry_seconds() == 5                             # backoff is reset


def test_02_not_logged_in(folder):
    world, fake, bot = start(folder)
    fake.logged_in = False
    d = bot.cycle()
    assert d.action == "SKIP" and "not logged in" in d.reason, d.reason
    assert fake.calls["order_check"] == 0 and not d.final


def test_03_connection_drops_mid_cycle(folder):
    world, fake, bot = start(folder)
    fake.fail_after = {"copy_rates_from_pos": 0}      # health check passes, then the history call returns nothing
    d = bot.cycle()
    assert d.action == "SKIP" and "MT5 problem, no trading" in d.reason, d.reason
    assert "copy_rates_from_pos returned nothing" in d.reason
    assert fake.calls["order_check"] == 0 and fake.calls["shutdown"] >= 1
    assert rows(bot, "decisions")[-1]["candle_time"] is None
    # Dropping one step later (while reading the positions) is handled the same way.
    fake.fail_after = {"positions_get": 0}
    d = bot.cycle()
    assert d.action == "SKIP" and "positions_get returned nothing" in d.reason, d.reason
    assert fake.calls["order_check"] == 0


def test_04_account_not_demo_bot_refuses(folder):
    world, fake, bot = start(folder)
    fake.demo = False
    d = bot.cycle()
    assert d.action == "SKIP" and "NOT a demo account" in d.reason, d.reason
    assert fake.calls["order_check"] == 0
    # place_order() re-checks it by itself, even if a caller forgot to: every other gate open, real account.
    world2, fake2, bot2 = live_demo(Path(folder) / "direct")
    fake2.demo = False
    outcome = bot2.place_order(entry(bot2, fake2))
    assert outcome.status == "REFUSED_NOT_DEMO", outcome
    assert fake2.calls["order_check"] == 0 and fake2.sent_requests == []


def test_05_wrong_symbol(folder):
    world, fake, bot = start(folder)
    fake.symbol_exists = False
    d = bot.cycle()
    assert d.action == "SKIP" and "does not exist on this server" in d.reason, d.reason
    fake.symbol_exists, fake.symbol_trade_mode = True, FakeMT5.SYMBOL_TRADE_MODE_DISABLED
    d = bot.cycle()
    assert d.action == "SKIP" and "not fully tradable" in d.reason, d.reason
    assert fake.calls["order_check"] == 0


def test_06_market_closed_or_weekend(folder):
    world, fake, bot = start(folder, "2026-12-19 12:00:10")           # a Saturday
    fake.tick_time = pd.Timestamp("2026-12-18 22:59:58")                # the last tick of Friday
    d = bot.cycle()
    assert d.action == "SKIP" and d.reason.startswith("stale data"), d.reason
    assert "newest closed candle is 2026-12-18 22:00:00, expected 2026-12-19 11:00:00" in d.reason, d.reason
    assert fake.calls["order_check"] == 0 and world.sleeps == []        # no pointless retries when no ticks arrive


def test_07_missing_candles(folder):
    world, fake, bot = start(folder)
    hole = [epoch("2026-12-22 10:00"), epoch("2026-12-22 11:00"), epoch("2026-12-22 12:00")]
    fake.rates = ALL_RATES[~np.isin(ALL_RATES["time"], hole)]
    d = bot.cycle()
    assert d.action == "SKIP" and "stale data: unexpected gap" in d.reason, d.reason
    assert "2026-12-22 13:00:00" in d.reason
    assert fake.calls["order_check"] == 0


def test_08_stale_calendar(folder):
    world, fake, bot = start(folder)
    world.set_time(WEDNESDAY_13, calendar_age_hours=4)
    d = bot.cycle()
    assert d.action == "SKIP" and "stale data: calendar file is 4.0 hours old" in d.reason, d.reason
    # A fresh file without any future event is stale too.
    lines = world.calendar.read_text(encoding="utf-8").splitlines(keepends=True)
    past = [lines[0]] + [line for line in lines[1:] if line[:10] < "2026.12.23"]      # header + past events only
    assert len(past) < len(lines)
    world.calendar.write_text("".join(past), encoding="utf-8")
    world.set_time(WEDNESDAY_13)
    d = bot.cycle()
    assert d.action == "SKIP" and "contains no future events" in d.reason, d.reason
    # No file at all.
    world.calendar.unlink()
    d = bot.cycle()
    assert d.action == "SKIP" and "calendar file not found" in d.reason, d.reason
    assert fake.calls["order_check"] == 0


def test_09_duplicate_candle(folder):
    world, fake, bot = start(folder)
    first = bot.cycle()
    assert first.final and first.action.startswith("OPEN"), first
    second = bot.cycle()
    assert second.action == "SKIP" and "duplicate candle" in second.reason, second.reason
    # A restart is a new Bot object on the same database: still no second decision.
    third = make_bot(world, fake).cycle()
    assert third.action == "SKIP" and "duplicate candle" in third.reason, third.reason
    assert fake.calls["order_check"] == 1, fake.calls["order_check"]
    assert len(rows(bot, "decisions", "candle_time IS NOT NULL")) == 1
    assert len(rows(bot, "orders")) == 1


def test_10_restart_with_a_position_open(folder):
    world, fake, bot = start(folder)
    fake.positions = [position(world, "2026-12-23 11:00:07")]           # candles 11:00 and 12:00 have closed
    d = bot.cycle()                                                      # the bot has no memory of this position
    assert d.action == "HOLD" and "2 of 4 candles closed" in d.reason, d.reason
    assert d.final and fake.calls["order_check"] == 0
    assert rows(bot, "decisions")[-1]["action"] == "HOLD"


def test_11_restart_after_the_exit_time_has_passed(folder):
    world, fake, bot = start(folder)
    fake.positions = [position(world, "2026-12-23 03:00:05", kind=FakeMT5.POSITION_TYPE_SELL, volume=0.01)]
    d = bot.cycle()                                                      # 10 candles have closed since the entry
    assert d.action == "CLOSE" and "10 candles closed, time exit is due" in d.reason, d.reason
    assert fake.calls["order_check"] == 1
    request = fake.check_requests[0]
    assert request["position"] == 900001 and request["volume"] == 0.01
    assert request["type"] == FakeMT5.ORDER_TYPE_BUY                     # a short is closed by buying
    assert "sl" not in request
    order = rows(bot, "orders")[0]
    assert order["purpose"] == "CLOSE" and order["status"] == "DRY_RUN" and order["sent"] == 0
    # Exactly at the close of the 4th candle (entry 09:00, candles 09, 10, 11, 12): due now, not earlier.
    world2, fake2, bot2 = start(Path(folder) / "exact")
    fake2.positions = [position(world2, "2026-12-23 09:00:06")]
    assert bot2.cycle().action == "CLOSE"
    world3, fake3, bot3 = start(Path(folder) / "early")
    fake3.positions = [position(world3, "2026-12-23 10:00:06")]
    assert bot3.cycle().action == "HOLD"


def test_12_order_rejected(folder):
    world, fake, bot = live_demo(folder)
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_REJECT, comment="Request rejected")]
    d = bot.cycle()
    assert d.reason == "REJECTED", d.reason
    assert len(fake.sent_requests) == 1                                  # logged, NOT retried
    order = rows(bot, "orders")[0]
    assert order["status"] == "REJECTED" and order["send_retcode"] == 10006 and order["sent"] == 1
    assert rows(bot, "fills") == [] and fake.positions == []
    assert "REJECTED (retcode 10006, Request rejected)" in log_text(world) and "Not retried" in log_text(world)
    # The candle is used up: the next attempt in the same hour does not try again.
    assert "duplicate candle" in bot.cycle().reason and len(fake.sent_requests) == 1


def test_13_requote(folder):
    world, fake, bot = live_demo(folder)
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_REQUOTE), answer(FakeMT5.TRADE_RETCODE_PRICE_CHANGED),
                       answer(FakeMT5.TRADE_RETCODE_DONE)]
    d = bot.cycle()
    assert d.reason == "FILLED", d.reason
    sent = fake.sent_requests
    assert len(sent) == 3                                                # 1 try + 2 retries
    assert abs(sent[1]["price"] - sent[0]["price"]) > 0.4 and abs(sent[2]["price"] - sent[1]["price"]) > 0.4
    for request in sent:                                                 # the stop keeps its distance
        assert abs(abs(request["price"] - request["sl"]) - abs(sent[0]["price"] - sent[0]["sl"])) < 0.011
    assert [o["status"] for o in rows(bot, "orders")] == ["REQUOTE", "REQUOTE", "FILLED"]
    # Still requoted after 2 retries: give up, never a 4th send.
    world2, fake2, bot2 = live_demo(Path(folder) / "give_up")
    fake2.send_queue = [answer(FakeMT5.TRADE_RETCODE_REQUOTE)] * 5
    d = bot2.cycle()
    assert d.reason == "REJECTED" and len(fake2.sent_requests) == 3, (d.reason, len(fake2.sent_requests))


def test_14_partial_fill(folder):
    # Part 9: the volume is hard-limited to 0.01 lot, so the fake symbol gets a finer
    # lot step to make a partial fill of 0.01 lot possible at all.
    world, fake, bot = live_demo(folder)
    fake.volume_min = fake.volume_step = 0.001
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_DONE_PARTIAL, volume=0.004)]
    d = bot.cycle()
    assert d.reason == "PARTIAL", d.reason
    fill = rows(bot, "fills")[0]
    assert fill["volume_requested"] == 0.01 and fill["volume_filled"] == 0.004 and fill["partial"] == 1, fill
    assert len(fake.sent_requests) == 1                                  # no second order for the rest
    assert "PARTIAL FILL: the real volume 0.004 lot is recorded" in log_text(world)


def test_15_slippage_is_stored(folder):
    world, fake, bot = live_demo(folder)
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_DONE, slip=0.07)]    # filled 7 points away from the request
    d = bot.cycle()
    assert d.reason == "FILLED", d.reason
    fill = rows(bot, "fills")[0]
    buying = d.action == "OPEN_LONG"
    assert abs(fill["fill_price"] - fill["intended_price"] - 0.07) < 1e-9, fill
    assert abs(fill["slippage_points"] - (7.0 if buying else -7.0)) < 1e-6, fill   # positive = worse than intended
    assert fill["partial"] == 0 and fill["volume_filled"] == 0.01
    assert fill["spread_points"] == 15.0 and fill["confirmed"] == 1, fill           # Part 9: spread and confirmation


def test_16_spread_too_wide(folder):
    world, fake, bot = start(folder)
    fake.spread = 0.46                                                   # 46 points; the limit is 3 x 15 = 45
    d = bot.cycle()
    assert d.action == "NO_TRADE" and d.reason.startswith("spread too wide: 46 points, limit 45"), d.reason
    assert fake.calls["order_check"] == 0
    world2, fake2, bot2 = start(Path(folder) / "at_limit")
    fake2.spread = 0.45                                                  # exactly at the limit is allowed
    assert bot2.cycle().action.startswith("OPEN")


def test_17_daily_limit_reached(folder):
    # (a) The day has already lost 2%: blocked by the rule of risk.py.
    world, fake, bot = start(folder)
    first = bot.cycle()                                                  # 13:00, equity 100,000 = start of the day
    risk_usd = first.details["risk_usd"]
    fake.equity = 97_990.0                                               # -2.01% today
    world.set_time("2026-12-23 14:00:10")
    d = bot.cycle()
    assert d.action == "NO_TRADE" and d.reason == risk.DAILY_LOSS_LIMIT, d.reason
    # (b) FIX 2: the loss so far is below 2%, but with this trade's risk it would go above.
    assert risk_usd > 10, risk_usd
    fake.equity = 98_005.0                                               # -1.995% today, 5 USD of room left
    world.set_time("2026-12-23 15:00:10")
    d = bot.cycle()
    assert d.action == "NO_TRADE" and d.reason.startswith(risk.DAILY_LOSS_LIMIT + ": loss today 1995.00"), d.reason
    # A new server day starts from the new equity: trading is allowed again.
    world.set_time("2026-12-24 10:00:10")
    d = bot.cycle()
    assert d.action.startswith("OPEN"), (d.action, d.reason)
    assert fake.calls["order_check"] == 2


def test_18_kill_switch(folder):
    world, fake, bot = start(folder)
    assert bot.cycle().action.startswith("OPEN")                         # 13:00 equity 100,000
    fake.equity = 112_000.0
    world.set_time("2026-12-23 14:00:10")
    assert bot.cycle().action.startswith("OPEN")                         # new peak 112,000
    # FIX 1: 10% below the PEAK is 100,800. Equity 100,500 is still ABOVE the starting 100,000.
    fake.equity = 100_500.0
    world.set_time("2026-12-24 05:00:10")
    d = bot.cycle()
    assert d.action == "NO_TRADE" and d.reason == risk.KILL_SWITCH, d.reason
    assert "KILL SWITCH" in log_text(world)
    # It never switches back on by itself: not when equity recovers, not after a restart.
    fake.equity = 120_000.0
    world.set_time("2026-12-24 06:00:10")
    assert bot.cycle().reason == risk.KILL_SWITCH
    world.set_time("2026-12-24 07:00:10")
    assert make_bot(world, fake).cycle().reason == risk.KILL_SWITCH
    assert fake.calls["order_check"] == 2


# ---------------------------------------------------------------------------
# GROUP 2 - Part 9: the order sender (the list in the brief)
# ---------------------------------------------------------------------------
def test_p01_gate_dry_run(folder):
    # Everything else is open: the config says "not a dry run" and --live-demo was given ...
    world, fake, bot = live_demo(folder)
    botmod.DRY_RUN = True                      # ... but the master switch in bot.py says DRY RUN
    fake.sending_allowed = False               # the trap is armed: any send fails the test
    both_functions_refuse(world, fake, bot, "DRY_RUN")
    assert fake.calls["order_check"] == 2      # checked, logged, not sent
    assert "DRY RUN - NOT SENT" in log_text(world)
    fake.positions = []
    assert bot.cycle().reason == "dry run: order checked, NOT sent"
    # The other way round: bot.py says False, the configuration says dry run.
    world2 = World(Path(folder) / "config")
    fake2 = FakeMT5(world2)
    botmod.DRY_RUN = False
    bot2 = make_bot(world2, fake2, dry_run=True, live_demo=True)
    both_functions_refuse(world2, fake2, bot2, "DRY_RUN")
    # Control: with the switch off the very same call IS sent, so the refusals above were the gate's doing.
    fake2.sending_allowed = True
    fake2.positions = []
    assert live_bot(world2, fake2).place_order(entry(bot2, fake2)).status == "FILLED" and len(fake2.sent_requests) == 1


def test_p02_gate_live_demo_flag(folder):
    world = World(folder)
    fake = FakeMT5(world)
    botmod.DRY_RUN = False                                               # DRY_RUN is False in bot.py ...
    bot = make_bot(world, fake, dry_run=False, live_demo=False)          # ... but --live-demo was NOT given
    both_functions_refuse(world, fake, bot, "DRY_RUN")
    fake.positions = []
    assert bot.cycle().reason == "dry run: order checked, NOT sent" and fake.sent_requests == []
    assert bot.mode == "DRY_RUN"


def test_p03_gate_wrong_server(folder):
    world, fake, bot = live_demo(folder)
    fake.server = "SomeBroker-Demo"                                      # a demo account, but not the models' server
    both_functions_refuse(world, fake, bot, "REFUSED_WRONG_SERVER")
    assert fake.calls["order_check"] == 0
    assert "the models are for MetaQuotes-Demo" in log_text(world)
    fake.server, fake.positions = "MetaQuotes-Demo", []                  # control: the right server -> sent
    assert bot.place_order(entry(bot, fake)).status == "FILLED" and len(fake.sent_requests) == 1


def test_p04_gate_not_demo(folder):
    world, fake, bot = live_demo(folder)
    fake.demo = False                                                    # a REAL account
    both_functions_refuse(world, fake, bot, "REFUSED_NOT_DEMO")
    fake.demo, fake.account_mode = True, FakeMT5.ACCOUNT_TRADE_MODE_CONTEST    # a contest account is not a demo either
    both_functions_refuse(world, fake, bot, "REFUSED_NOT_DEMO")
    fake.account_mode, fake.logged_in = None, False                      # the account cannot be read at all
    fake.positions = []
    assert bot.place_order(entry(bot, fake)).status == "REFUSED_NOT_DEMO"
    assert fake.calls["order_check"] == 0 and fake.sent_requests == []
    fake.logged_in = True                                                # control: a demo account -> sent
    assert bot.place_order(entry(bot, fake)).status == "FILLED" and len(fake.sent_requests) == 1


def test_p05_stop_file(folder):
    # Changed by the fix after Part 9: the STOP file is a gate for NEW ENTRIES only. This test
    # used to assert that the cycle does nothing at all and that close_position() refuses too.
    # What an exit does while the file exists is tested in GROUP 4.
    world, fake, bot = live_demo(folder)
    world.stop_file.write_text("stop", encoding="utf-8")
    # No position of ours is open: the cycle opens nothing, checks nothing and uses up no candle.
    # (It does look at the terminal now: it must, to see whether a position needs its exit.)
    d = bot.cycle()
    assert d.action == "SKIP" and "STOP file found" in d.reason and "no new entry" in d.reason and not d.final, d.reason
    assert fake.calls["positions_get"] >= 1 and fake.calls["order_check"] == 0 and fake.sent_requests == []
    assert fake.positions == [] and all(r["candle_time"] is None for r in rows(bot, "decisions"))
    # place_order() refuses by itself, long or short, before order_check. A restart does not help.
    for direction in (1, -1):
        outcome = bot.place_order(entry(bot, fake, direction=direction))
        assert outcome.status == "REFUSED_STOP_FILE", outcome
    assert live_bot(world, fake).place_order(entry(bot, fake)).status == "REFUSED_STOP_FILE"
    assert fake.calls["order_check"] == 0 and fake.sent_requests == [] and fake.positions == []
    assert all(order["sent"] == 0 for order in rows(bot, "orders")) and rows(bot, "fills") == []
    assert "REFUSED_STOP_FILE - NOT SENT" in log_text(world)
    # The next candles: still no entry, hour after hour, as long as the file exists.
    for hour in (14, 15, 16):
        world.set_time(f"2026-12-23 {hour}:00:10")
        d = bot.cycle()
        assert d.action == "SKIP" and "STOP file found" in d.reason and not d.final, d.reason
    assert fake.calls["order_check"] == 0 and fake.sent_requests == [] and fake.positions == []
    # Control: the file is deleted -> the very same cycle opens a position.
    world.stop_file.unlink()
    d = bot.cycle()
    assert d.reason == "FILLED" and len(fake.sent_requests) == 1 and len(fake.positions) == 1, d
    # The file appears between a requote and its retry: the retry is not sent.
    world2, fake2, bot2 = live_demo(Path(folder) / "between")

    def requote_and_stop(request):
        world2.stop_file.write_text("stop", encoding="utf-8")
        return answer(FakeMT5.TRADE_RETCODE_REQUOTE)(request)

    fake2.send_queue = [requote_and_stop]
    outcome = bot2.place_order(entry(bot2, fake2))
    assert outcome.status == "REFUSED_STOP_FILE" and len(fake2.sent_requests) == 1 and fake2.positions == []
    # The file appears in the middle of a cycle, after the cycle's first look at it: still no
    # entry, nothing is checked, and the candle is not used up.
    world3, fake3, bot3 = live_demo(Path(folder) / "mid_cycle")
    read_positions = fake3.positions_get

    def positions_and_stop(*args, **kwargs):
        world3.stop_file.write_text("stop", encoding="utf-8")
        return read_positions(*args, **kwargs)

    fake3.positions_get = positions_and_stop
    d = bot3.cycle()
    assert d.action == "SKIP" and "STOP file found" in d.reason and not d.final, d
    assert fake3.calls["positions_get"] >= 1 and fake3.calls["order_check"] == 0 and fake3.sent_requests == []
    assert all(r["candle_time"] is None for r in rows(bot3, "decisions"))


def test_p06_volume_above_limit(folder):
    world, fake, bot = live_demo(folder)
    for lots in (0.02, 0.011, 1.0, 0.0, -0.01):
        outcome = bot.place_order(entry(bot, fake, lots=lots))
        assert outcome.status == "REFUSED_VOLUME", (lots, outcome)
    assert fake.sent_requests == [] and fake.calls["order_check"] == 0
    # A position of ours that is bigger than 0.01 lot cannot come from this bot: its close is refused too.
    big = position(world, "2026-12-23 03:00:05", volume=0.02)
    fake.positions = [big]
    assert bot.close_position(big).status == "REFUSED_VOLUME" and fake.sent_requests == []
    # Through a whole cycle with a wrong lot cap in the configuration: still refused.
    world2, fake2, bot2 = live_demo(Path(folder) / "cycle", max_lot=0.05)
    d = bot2.cycle()
    assert d.reason == "REFUSED_VOLUME" and fake2.sent_requests == [] and fake2.positions == [], d.reason
    assert rows(bot2, "orders")[0]["status"] == "REFUSED_VOLUME"
    # Control: exactly 0.01 lot is sent.
    fake.positions = []
    assert bot.place_order(entry(bot, fake, lots=0.01)).status == "FILLED"
    assert [r["volume"] for r in fake.sent_requests] == [0.01]


def test_p07_second_position_refused(folder):
    world, fake, bot = live_demo(folder)
    assert bot.place_order(entry(bot, fake)).status == "FILLED"
    assert len(fake.positions) == 1
    for direction in (1, -1):                                            # a second one, long or short
        outcome = bot.place_order(entry(bot, fake, direction=direction))
        assert outcome.status == "REFUSED_POSITION_OPEN", outcome
    assert len(fake.sent_requests) == 1 and len(fake.positions) == 1
    # A restart does not help: the positions are read from the terminal, not from memory.
    assert live_bot(world, fake).place_order(entry(bot, fake)).status == "REFUSED_POSITION_OPEN"
    # The positions cannot be read: refuse, do not guess.
    fake.fail_after = {"positions_get": fake.calls["positions_get"]}
    assert bot.place_order(entry(bot, fake)).status == "REFUSED_NO_POSITION_DATA"
    assert len(fake.sent_requests) == 1
    # Control: somebody else's position (another magic number) does not block ours.
    world2, fake2, bot2 = live_demo(Path(folder) / "foreign")
    fake2.positions = [position(world2, "2026-12-23 03:00:05", magic=12345)]
    assert bot2.place_order(entry(bot2, fake2)).status == "FILLED" and len(fake2.positions) == 2


def round_trips(bot, fake, count):
    for _ in range(count):
        assert bot.place_order(entry(bot, fake)).status == "FILLED"
        assert bot.close_position(fake.positions[0]).status == "FILLED"


def test_p08_twelve_orders_per_day(folder):
    world, fake, bot = live_demo(folder)
    round_trips(bot, fake, 6)                                            # 6 entries + 6 exits = 12 orders sent
    assert len(fake.sent_requests) == 12 and bot.store.orders_sent_on("2026-12-23") == 12
    outcome = bot.place_order(entry(bot, fake))                          # the 13th
    assert outcome.status == "REFUSED_DAILY_ORDER_LIMIT" and len(fake.sent_requests) == 12, outcome
    # A restart does not reset the count: it is kept in SQLite.
    restarted = live_bot(world, fake)
    assert restarted.place_order(entry(restarted, fake)).status == "REFUSED_DAILY_ORDER_LIMIT"
    # Through a cycle: the decision is recorded, nothing is sent.
    d = restarted.cycle()
    assert d.reason == "REFUSED_DAILY_ORDER_LIMIT" and len(fake.sent_requests) == 12, d.reason
    # A new server day: allowed again.
    world.set_time("2026-12-24 10:00:10")
    assert restarted.place_order(entry(restarted, fake)).status == "FILLED" and len(fake.sent_requests) == 13
    # Retries count as orders: 10 sent, then an entry that is requoted twice stops at 12.
    world2, fake2, bot2 = live_demo(Path(folder) / "retries")
    round_trips(bot2, fake2, 5)
    fake2.send_queue = [answer(FakeMT5.TRADE_RETCODE_REQUOTE), answer(FakeMT5.TRADE_RETCODE_REQUOTE),
                        answer(FakeMT5.TRADE_RETCODE_DONE)]
    outcome = bot2.place_order(entry(bot2, fake2))
    assert outcome.status == "REFUSED_DAILY_ORDER_LIMIT" and len(fake2.sent_requests) == 12 and fake2.positions == []
    # Changed by the fix after Part 9: the 12 do NOT hold an exit back. Order 12 is a requoted close;
    # its retry - order 13 of the day - is still sent. (Before the fix the retry was refused and the
    # position stayed open until the next server day.) More on this in GROUP 4.
    world3, fake3, bot3 = live_demo(Path(folder) / "close")
    round_trips(bot3, fake3, 5)
    assert bot3.place_order(entry(bot3, fake3)).status == "FILLED"       # order 11
    fake3.send_queue = [answer(FakeMT5.TRADE_RETCODE_REQUOTE)]
    assert bot3.close_position(fake3.positions[0]).status == "FILLED"    # order 12 is requoted, order 13 fills
    assert len(fake3.sent_requests) == 13 and fake3.positions == [] and bot3.store.orders_sent_on("2026-12-23") == 13
    # The exit counted as an order: still no new entry on this server day.
    assert bot3.place_order(entry(bot3, fake3)).status == "REFUSED_DAILY_ORDER_LIMIT" and len(fake3.sent_requests) == 13
    world3.set_time("2026-12-24 10:00:10")
    assert bot3.place_order(entry(bot3, fake3)).status == "FILLED" and len(fake3.sent_requests) == 14


def test_p09_requote_then_success(folder):
    world, fake, bot = live_demo(folder)
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_REQUOTE), answer(FakeMT5.TRADE_RETCODE_DONE)]
    request = entry(bot, fake)
    outcome = bot.place_order(request)
    assert outcome.status == "FILLED" and outcome.attempts == 2, outcome
    first, second = fake.sent_requests
    assert first == request and abs(second["price"] - first["price"] - 0.50) < 1e-9      # a fresh tick
    assert abs((second["price"] - second["sl"]) - (first["price"] - first["sl"])) < 0.011    # same stop distance
    assert fake.calls["order_check"] == 2 and fake.check_requests == [first, second]     # checked before EACH send
    fill = rows(bot, "fills")[0]
    assert fill["intended_price"] == first["price"] and fill["request_price"] == second["price"], fill
    assert abs(fill["slippage_points"] - 50.0) < 1e-6          # measured against the price the decision was made on
    assert [o["status"] for o in rows(bot, "orders")] == ["REQUOTE", "FILLED"]
    # The same for an exit, with the other retry code.
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_PRICE_CHANGED), answer(FakeMT5.TRADE_RETCODE_DONE)]
    outcome = bot.close_position(fake.positions[0])
    assert outcome.status == "FILLED" and outcome.attempts == 2 and fake.positions == [], outcome
    assert len(fake.sent_requests) == 4 and fake.calls["order_check"] == 4


def test_p10_requote_three_times(folder):
    world, fake, bot = live_demo(folder)
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_REQUOTE)] * 6
    outcome = bot.place_order(entry(bot, fake))
    assert outcome.status == "REJECTED" and outcome.attempts == 3, outcome
    assert "still requoted after 2 retries" in outcome.comment
    assert len(fake.sent_requests) == 3 and fake.calls["order_check"] == 3      # 1 try + 2 retries, never a 4th
    assert fake.positions == [] and rows(bot, "fills") == []
    assert [o["status"] for o in rows(bot, "orders")] == ["REQUOTE", "REQUOTE", "REJECTED"]
    # An exit that is requoted three times: the position stays open with its stop loss.
    ours = position(world, "2026-12-23 03:00:05")
    fake.positions = [ours]
    outcome = bot.close_position(ours)
    assert outcome.status == "REJECTED" and len(fake.sent_requests) == 6 and fake.positions == [ours]


def test_p11_partial_fill(folder):
    world, fake, bot = live_demo(folder)
    fake.volume_min = fake.volume_step = 0.001          # a finer lot step, so that 0.01 lot can fill in part
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_DONE_PARTIAL, volume=0.004)]
    outcome = bot.place_order(entry(bot, fake))
    assert outcome.status == "PARTIAL" and outcome.volume_filled == 0.004 and outcome.confirmed, outcome
    assert len(fake.sent_requests) == 1                 # no second order for the missing 0.006
    assert fake.positions[0].volume == 0.004
    fill = rows(bot, "fills")[0]
    assert (fill["volume_requested"], fill["volume_filled"], fill["partial"]) == (0.01, 0.004, 1), fill
    # The exit closes the REAL volume, not the intended one.
    assert bot.close_position(fake.positions[0]).status == "FILLED"
    assert fake.sent_requests[1]["volume"] == 0.004 and fake.positions == []
    # A partial fill of an exit: the rest stays open and is closed by the next call.
    ours = position(world, "2026-12-23 03:00:05")
    fake.positions = [ours]
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_DONE_PARTIAL, volume=0.006)]
    outcome = bot.close_position(ours)
    assert outcome.status == "PARTIAL" and outcome.volume_filled == 0.006 and ours.volume == 0.004, outcome
    assert bot.close_position(ours).status == "FILLED" and fake.positions == []


def test_p12_rejected_codes(folder):
    codes = [(FakeMT5.TRADE_RETCODE_REJECT, "rejected"), (FakeMT5.TRADE_RETCODE_NO_MONEY, "no money"),
             (FakeMT5.TRADE_RETCODE_MARKET_CLOSED, "market closed"), (FakeMT5.TRADE_RETCODE_TRADE_DISABLED, "trade disabled"),
             (FakeMT5.TRADE_RETCODE_INVALID_FILL, "not accepted")]      # the last one: a code with no special handling
    for code, meaning in codes:
        world, fake, bot = live_demo(Path(folder) / str(code))
        fake.send_queue = [answer(code, comment="server text")]
        outcome = bot.place_order(entry(bot, fake))
        assert outcome.status == "REJECTED" and outcome.retcode == code and outcome.attempts == 1, outcome
        assert len(fake.sent_requests) == 1 and fake.positions == [] and rows(bot, "fills") == []     # no retry
        assert f"REJECTED (retcode {code}, server text) - {meaning}" in log_text(world), log_text(world)[-400:]
        order = rows(bot, "orders")[0]
        assert order["status"] == "REJECTED" and order["send_retcode"] == code and order["sent"] == 1
        # The same answer to an exit: not retried, the position stays open.
        ours = position(world, "2026-12-23 03:00:05")
        fake.positions = [ours]
        fake.send_queue = [answer(code, comment="server text")]
        assert bot.close_position(ours).status == "REJECTED"
        assert len(fake.sent_requests) == 2 and fake.positions == [ours]
    # No answer at all from the terminal: not retried either.
    world, fake, bot = live_demo(Path(folder) / "no_answer")
    fake.send_queue = [None]
    outcome = bot.place_order(entry(bot, fake))
    # (Since the third fix this is called NO_ANSWER, not REJECTED: the result is unknown. See GROUP 6.)
    assert outcome.status == "NO_ANSWER" and outcome.retcode is None and len(fake.sent_requests) == 1, outcome
    assert "THE RESULT IS UNKNOWN" in log_text(world) and "Not retried" in log_text(world)
    assert "REJECTED" not in log_text(world) and rows(bot, "orders")[0]["status"] == "NO_ANSWER"


def test_p13_close_only_our_magic(folder):
    world, fake, bot = live_demo(folder)
    foreign = position(world, "2026-12-23 03:00:05", magic=12345, ticket=41)
    fake.positions = [foreign]
    assert bot.close_position(foreign).status == "REFUSED_NOT_OURS"
    # An object that CLAIMS our magic number while the terminal says otherwise: the terminal is believed.
    liar = position(world, "2026-12-23 03:00:05", magic=MAGIC, ticket=41)
    assert bot.close_position(liar).status == "REFUSED_NOT_OURS"
    # A position that is not open any more: nothing to close, nothing sent.
    gone = position(world, "2026-12-23 03:00:05", ticket=42)
    assert bot.close_position(gone).status == "ALREADY_CLOSED"
    assert fake.sent_requests == [] and fake.calls["order_check"] == 0 and fake.positions == [foreign]
    assert "never closes a position it did not open" in log_text(world)
    # In a whole cycle: both positions are long past the exit time; only ours is closed.
    ours = position(world, "2026-12-23 03:00:05", ticket=43)
    fake.positions = [foreign, ours]
    d = bot.cycle()
    assert d.action == "CLOSE" and fake.positions == [foreign], d
    assert [r["position"] for r in fake.sent_requests] == [43]
    # No request that names somebody else's position can get through place_order() either.
    sneaky = dict(entry(bot, fake), position=41)
    assert bot.place_order(sneaky).status == "REFUSED_BAD_REQUEST" and len(fake.sent_requests) == 1


def test_p14_restart_with_open_position(folder):
    world, fake, bot = live_demo(folder)
    first = bot.cycle()                                                  # 13:00: a real (fake) fill
    assert first.reason == "FILLED" and len(fake.positions) == 1
    ticket = fake.positions[0].ticket
    bot.store.close()                                                    # the bot process ends
    world.set_time("2026-12-23 15:00:10")                                # it was down for the 14:00 cycle
    restarted = live_bot(world, fake)                                    # a new process, the same database
    d = restarted.cycle()
    assert d.action == "HOLD" and "2 of 4 candles closed" in d.reason and d.final, d.reason
    assert len(fake.sent_requests) == 1 and [p.ticket for p in fake.positions] == [ticket]    # nothing new was sent
    assert restarted.store.get("day_start_equity") == 100_000.0 and restarted.store.get("peak_equity") == 100_000.0
    # The candle is used up: a second attempt in the same hour does nothing.
    assert "duplicate candle" in restarted.cycle().reason
    world.set_time("2026-12-23 16:00:10")
    assert restarted.cycle().action == "HOLD"                            # 3 of 4
    world.set_time("2026-12-23 17:00:10")
    d = restarted.cycle()                                                # 4 of 4: the time exit
    assert d.action == "CLOSE" and fake.positions == [] and len(fake.sent_requests) == 2, d


def test_p15_restart_after_exit_time(folder):
    world, fake, bot = live_demo(folder)
    assert bot.cycle().reason == "FILLED"                                # 13:00: the entry
    ticket = fake.positions[0].ticket
    bot.store.close()
    world.set_time("2026-12-24 05:00:10")                                # down for 16 hours: the exit was due at 17:00
    restarted = live_bot(world, fake)
    d = restarted.cycle()
    assert d.action == "CLOSE" and "time exit is due" in d.reason and d.final, d.reason
    assert fake.positions == [] and len(fake.sent_requests) == 2
    close = fake.sent_requests[1]
    assert close["position"] == ticket and close["volume"] == 0.01 and "sl" not in close and close["magic"] == MAGIC
    fills = rows(restarted, "fills")
    assert [f["purpose"] for f in fills] == ["OPEN", "CLOSE"] and fills[1]["position_ticket"] == ticket
    assert fills[1]["confirmed"] == 1 and fills[1]["spread_points"] == 15.0
    # One action per candle: nothing more in this hour; a new entry is possible one candle later.
    assert "duplicate candle" in restarted.cycle().reason and len(fake.sent_requests) == 2
    world.set_time("2026-12-24 06:00:10")
    assert restarted.cycle().reason == "FILLED" and len(fake.positions) == 1


def find_send_uses(source):
    """Every place where code touches the MT5 send function: [(line, how, enclosing function), ...].

    how:  call       x.NAME(...)                      attribute  x.NAME without calling it
          name       NAME used on its own             import     from MetaTrader5 import NAME [as y]
          text       a string that is exactly NAME    def        a function with that name is defined
    Comments and longer texts do not count.
    """
    found = []

    def visit(node, where):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == SEND:
                found.append((node.lineno, "def", where or "(module)"))
            where = f"{where}.{node.name}" if where else node.name
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == SEND:
            found.append((node.lineno, "call", where or "(module)"))
            for child in ast.iter_child_nodes(node):
                visit(child.value if child is node.func else child, where)
            return
        if isinstance(node, ast.Attribute) and node.attr == SEND:
            found.append((node.lineno, "attribute", where or "(module)"))
        elif isinstance(node, ast.Name) and node.id == SEND:
            found.append((node.lineno, "name", where or "(module)"))
        elif isinstance(node, ast.alias) and SEND in (node.name, node.asname):
            found.append((node.lineno, "import", where or "(module)"))
        elif isinstance(node, ast.Constant) and node.value == SEND:
            found.append((node.lineno, "text", where or "(module)"))
        for child in ast.iter_child_nodes(node):
            visit(child, where)

    visit(ast.parse(source), "")
    return sorted(found)


def project_sources():
    """The text of every code file of the project: {file name: text}."""
    files = sorted(PROJECT_DIR.glob("*.py")) + sorted(PROJECT_DIR.glob("*.bat")) + sorted((PROJECT_DIR / "mql5").glob("*.mq5"))
    return {path.relative_to(PROJECT_DIR).as_posix(): path.read_text(encoding="utf-8-sig") for path in files}   # explore.py has a BOM


def test_p16_code_scan_two_functions(folder):
    """Reads the source code of every code file of the project."""
    # First prove that the detector itself works.
    assert find_send_uses("class B:\n def go(self):\n  return self.mt5." + SEND + "(r)\n") == [(3, "call", "B.go")]
    assert find_send_uses("f = mt5." + SEND + "\n") == [(1, "attribute", "(module)")]
    assert find_send_uses("from MetaTrader5 import " + SEND + " as go\ngo(r)\n") == [(1, "import", "(module)")]
    assert find_send_uses("def f():\n send = getattr(mt5, '" + SEND + "')\n") == [(2, "text", "f")]
    assert find_send_uses("# mt5." + SEND + "(r)\nx = 'never call " + SEND + "'\n") == []
    sources = project_sources()
    python = {name: text for name, text in sources.items() if name.endswith(".py")}
    assert len(python) >= 24 and {"bot.py", "smoke_test_demo.py", "review_demo.py", "test_bot.py"} <= set(python)
    used = {name: find_send_uses(text) for name, text in python.items()}
    used = {name: found for name, found in used.items() if found}
    # bot.py: exactly three uses, each a direct call, one in each of the three sending functions
    # (the third, added with --breakeven-r, changes the stop loss of our own position and nothing else).
    assert [(how, where) for _, how, where in used.pop("bot.py")] == [("call", "Bot.place_order"),
                                                                      ("call", "Bot.close_position"),
                                                                      ("call", "Bot.move_stop_to_breakeven")], used
    # This test file: the constant SEND and the definition of the FAKE send function. Never a call.
    assert [(how, where) for _, how, where in used.pop("test_bot.py")] == [("text", "(module)"), ("def", "FakeMT5")]
    # No other Python file touches it at all: not the smoke test, not the review, not the older scripts.
    assert used == {}, used
    # The batch file and the MQL5 programs contain no send call in either spelling.
    others = [name for name in sources if not name.endswith(".py")]
    assert "run_bot.bat" in others and any(name.endswith(".mq5") for name in others), others
    for name in others:
        assert SEND not in sources[name] and "OrderSend" not in sources[name], name
    assert "python bot.py --live-demo" in sources["run_bot.bat"]
    # The trap really is a trap.
    trap = FakeMT5(World(folder))
    try:
        getattr(trap, SEND)({})
        raise RuntimeError("the trap did not raise")
    except AssertionError:
        trap.forbidden_calls = 0          # this one call was the test of the trap itself


# ---------------------------------------------------------------------------
# GROUP 3 - extra checks (not in the briefs' lists)
# ---------------------------------------------------------------------------
def test_x01_normal_dry_run_cycle(folder):
    world, fake, bot = start(folder)
    d = bot.cycle()
    assert d.final and d.action in ("OPEN_LONG", "OPEN_SHORT") and d.reason == "dry run: order checked, NOT sent"
    assert fake.calls["order_check"] == 1 and fake.sent_requests == []
    request = fake.check_requests[0]
    direction = 1 if d.action == "OPEN_LONG" else -1
    assert request["volume"] == 0.01                                     # the fixed lot cap
    assert d.details["sized_lots"] > 0.01                                # the risk rule alone would allow more
    assert request["magic"] == MAGIC and request["symbol"] == "XAUUSD"
    assert request["type"] == (FakeMT5.ORDER_TYPE_BUY if direction == 1 else FakeMT5.ORDER_TYPE_SELL)
    stop = (request["price"] - request["sl"]) * direction                # the stop is on the losing side
    expected_stop = risk.stop_distance(rows(bot, "decisions")[-1]["predicted_range_usd"], 0.15, RISK)
    assert stop > 0 and abs(stop - expected_stop) < 0.011, (stop, expected_stop)
    row = rows(bot, "decisions")[-1]
    assert row["candle_time"] == "2026-12-23 12:00:00" and row["mode"] == "DRY_RUN" and row["order_status"] == "DRY_RUN"
    assert 0 < row["p_up"] < 1 and row["predicted_range_usd"] > 0 and row["lots"] == 0.01
    order = rows(bot, "orders")[0]
    assert order["sent"] == 0 and order["status"] == "DRY_RUN" and order["check_retcode"] == 0
    text = log_text(world)
    assert "NO PROVEN EDGE" in text and "DRY RUN - NOT SENT" in text


def test_x02_live_demo_round_trip(folder):
    """Entry, three candles of holding, time exit, next entry: through whole cycles, every gate open (on the fake)."""
    world, fake, bot = live_demo(folder)
    first = bot.cycle()                                                  # 13:00:10
    assert first.action in ("OPEN_LONG", "OPEN_SHORT") and first.reason == "FILLED" and first.final, first
    request = fake.sent_requests[0]
    direction = 1 if first.action == "OPEN_LONG" else -1
    # The request: stop loss in the SAME request, deviation 30 points, magic number, comment, allowed filling mode.
    assert (request["price"] - request["sl"]) * direction > 0 and request["deviation"] == 30
    assert request["magic"] == MAGIC and request["comment"].startswith("goldbot") and request["volume"] == 0.01
    assert request["type_filling"] == FakeMT5.ORDER_FILLING_FOK and request["action"] == FakeMT5.TRADE_ACTION_DEAL
    held = fake.positions[0]
    assert held.magic == MAGIC and held.volume == 0.01 and held.sl == request["sl"]
    for hour, closed in ((14, 1), (15, 2), (16, 3)):
        world.set_time(f"2026-12-23 {hour}:00:10")
        d = bot.cycle()
        assert d.action == "HOLD" and f"{closed} of 4 candles closed" in d.reason, d.reason
    world.set_time("2026-12-23 17:00:10")
    d = bot.cycle()
    assert d.action == "CLOSE" and d.final and fake.positions == [], d
    exit_request = fake.sent_requests[1]
    assert exit_request["position"] == held.ticket and exit_request["deviation"] == 30 and "sl" not in exit_request
    assert exit_request["type"] == (FakeMT5.ORDER_TYPE_SELL if direction == 1 else FakeMT5.ORDER_TYPE_BUY)
    world.set_time("2026-12-23 18:00:10")
    assert bot.cycle().reason == "FILLED"                                # the next entry, one candle after the exit
    assert len(fake.sent_requests) == 3 and fake.calls["order_check"] == 3 and len(fake.positions) == 1
    # What is stored: intended price, fill price, slippage, spread, confirmation; and the day of every send.
    fills = rows(bot, "fills")
    assert [f["purpose"] for f in fills] == ["OPEN", "CLOSE", "OPEN"]
    for fill, sent in zip(fills, fake.sent_requests):
        assert fill["intended_price"] == sent["price"] and fill["fill_price"] == sent["price"], fill
        assert fill["slippage_points"] == 0 and fill["spread_points"] == 15.0 and fill["confirmed"] == 1, fill
        assert fill["volume_filled"] == 0.01 and fill["partial"] == 0
    assert fills[0]["position_ticket"] == held.ticket == fills[1]["position_ticket"] and fills[0]["position_sl"] == request["sl"]
    orders = rows(bot, "orders")
    assert [(o["sent"], o["server_day"], o["status"]) for o in orders] == [(1, "2026-12-23", "FILLED")] * 3
    assert [d["mode"] for d in rows(bot, "decisions", "candle_time IS NOT NULL")] == ["LIVE_DEMO"] * 6
    assert "LIVE DEMO: orders WILL be sent" in log_text(world)
    # A symbol that allows only immediate-or-cancel: the request uses that filling mode.
    world2, fake2, bot2 = live_demo(Path(folder) / "ioc")
    fake2.filling_mode = 2
    assert bot2.cycle().reason == "FILLED" and fake2.sent_requests[0]["type_filling"] == FakeMT5.ORDER_FILLING_IOC


def test_x03_order_check_refuses(folder):
    world, fake, bot = live_demo(folder)
    fake.check_retcode = FakeMT5.TRADE_RETCODE_NO_MONEY                  # order_check says: would not be accepted
    outcome = bot.place_order(entry(bot, fake))
    assert outcome.status == "CHECK_FAILED" and outcome.check_retcode == 10019, outcome
    ours = position(world, "2026-12-23 03:00:05")
    fake.positions = [ours]
    assert bot.close_position(ours).status == "CHECK_FAILED"
    assert fake.sent_requests == [] and fake.calls["order_check"] == 2
    assert "order_check did not accept the request" in log_text(world)


def test_x04_bad_entry_requests(folder):
    world, fake, bot = live_demo(folder)
    good = entry(bot, fake)
    no_stop = {key: value for key, value in good.items() if key != "sl"}
    wrong_side = dict(good, sl=good["price"] + 30.0)                     # a BUY with its stop ABOVE the price
    zero_stop = dict(good, sl=0.0)
    short_wrong = dict(entry(bot, fake, direction=-1))
    short_wrong["sl"] = short_wrong["price"] - 30.0                      # a SELL with its stop BELOW the price
    for request in (no_stop, wrong_side, zero_stop, short_wrong):
        assert bot.place_order(request).status == "REFUSED_NO_STOP_LOSS", request
    for request in (dict(good, magic=1), dict(good, symbol="EURUSD"), dict(good, action=5), dict(good, position=7)):
        assert bot.place_order(request).status == "REFUSED_BAD_REQUEST", request
    assert fake.sent_requests == [] and fake.calls["order_check"] == 0
    assert bot.place_order(good).status == "FILLED"                      # control


def test_x05_confirmation(folder):
    # "Done" is reported, but no position appears: stored as UNCONFIRMED, loudly logged, nothing more is sent.
    world, fake, bot = live_demo(folder)
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_DONE, ghost=True)]
    outcome = bot.place_order(entry(bot, fake))
    assert outcome.status == "UNCONFIRMED" and not outcome.confirmed and len(fake.sent_requests) == 1, outcome
    assert world.sleeps == [0.5, 0.5, 0.5]                               # it looked 1 + 3 times
    assert rows(bot, "fills")[0]["confirmed"] == 0 and "NOT CONFIRMED" in log_text(world)
    # The position appears, but without a stop loss: this is logged as an error.
    world2, fake2, bot2 = live_demo(Path(folder) / "no_sl")
    fake2.send_queue = [answer(FakeMT5.TRADE_RETCODE_DONE, keep_sl=False)]
    outcome = bot2.place_order(entry(bot2, fake2))
    assert outcome.status == "FILLED" and "NO STOP LOSS ON THE SERVER" in log_text(world2)
    assert rows(bot2, "fills")[0]["position_sl"] == 0.0
    # An exit that reports "done" while the position is still there: UNCONFIRMED, tried again by the next cycle.
    world3, fake3, bot3 = live_demo(Path(folder) / "close")
    ours = position(world3, "2026-12-23 03:00:05")
    fake3.positions = [ours]
    fake3.send_queue = [answer(FakeMT5.TRADE_RETCODE_DONE, ghost=True)]
    d = bot3.cycle()
    assert d.action == "CLOSE" and not d.final and d.details["statuses"] == ["UNCONFIRMED"], d
    d = bot3.cycle()
    assert d.action == "CLOSE" and d.final and fake3.positions == [] and len(fake3.sent_requests) == 2


def test_x06_equity_state_survives_restart(folder):
    world, fake, bot = start(folder)
    bot.cycle()                                                          # 13:00: the day starts at 100,000
    fake.equity = 101_000.0
    world.set_time("2026-12-23 14:00:10")
    bot.cycle()                                                          # a new peak: 101,000
    fake.equity = 100_200.0
    world.set_time("2026-12-23 15:00:10")
    bot.store.close()
    restarted = make_bot(world, fake)                                    # a new process on the same SQLite file
    assert restarted.store.get("day_start_equity") == 100_000.0 and restarted.store.get("peak_equity") == 101_000.0
    d = restarted.cycle()
    assert d.details["day_start_equity"] == 100_000.0 and d.details["peak_equity"] == 101_000.0, d.details
    assert restarted.store.get("day") == "2026-12-23" and restarted.store.get("kill_switch") is False
    # The next server day gets a new start-of-day equity; the peak stays.
    world.set_time("2026-12-24 05:00:10")
    d = restarted.cycle()
    assert d.details["day_start_equity"] == 100_200.0 and d.details["peak_equity"] == 101_000.0, d.details


def test_x07_hard_limits_and_asserts(folder):
    assert botmod.MAX_VOLUME == 0.01 and botmod.MAX_OPEN_POSITIONS == 1 and botmod.MAX_ORDERS_PER_DAY == 12
    assert botmod.MAX_CLOSE_ATTEMPTS_PER_DAY == 30                       # the fix after Part 9: the limit for exits
    assert botmod.DEVIATION_POINTS == 30 and BotConfig().deviation_points == 30 and botmod.MAX_LOT == 0.01
    assert BotConfig().stop_file == PROJECT_DIR / "STOP"                 # the real bot looks in the project folder
    # The second layer: if the checks in _before_send() were ever broken, the asserts on the
    # lines before the send still stop the order. Here the checks are replaced by a liar.
    world, fake, bot = live_demo(folder)

    def lie(**changes):
        def lying_check(request, purpose, decision_id, attempt):
            facts = {"server_day": "2026-12-23", "server_time": "2026-12-23 13:00:10", "sent_today": 0,
                     "closes_today": 0, "stop_present": False,
                     "our_positions": 0, "spread_points": 15.0, "check_retcode": 0}
            order_id = bot.store.add_order(decision_id=decision_id, purpose=purpose, attempt=0, status="CHECKED")
            return order_id, {**facts, **changes}, None
        bot._before_send = lying_check

    ours = position(world, "2026-12-23 03:00:05")
    big = position(world, "2026-12-23 03:00:05", volume=0.02, ticket=77)
    fake.positions = [ours, big]
    cases = [
        (lambda: bot.place_order(entry(bot, fake, lots=0.02)), {}, "volume above the hard limit"),
        (lambda: bot.place_order(entry(bot, fake)), {"our_positions": 1}, "already open"),
        (lambda: bot.place_order(entry(bot, fake)), {"sent_today": 12}, "daily order limit"),
        (lambda: bot.place_order(dict(entry(bot, fake), sl=0.0)), {}, "stop loss"),
        (lambda: bot.close_position(big), {}, "volume above the hard limit"),
        # Changed by the fix after Part 9: an exit is no longer stopped by the 12 orders of the
        # day; its own hard limit is 30 close attempts, and that one is asserted before the send.
        (lambda: bot.close_position(ours), {"closes_today": 30}, "daily limit of close attempts"),
        (lambda: bot.close_position(ours), {"closes_today": 31, "sent_today": 0}, "daily limit of close attempts"),
    ]
    for call, changes, expected in cases:
        lie(**changes)
        try:
            call()
            raise RuntimeError(f"no assert stopped the order ({expected})")
        except AssertionError as error:
            assert expected in str(error), (expected, str(error))
    botmod.DRY_RUN = True                                                # the master switch, with a lying check
    lie()
    for call in (lambda: bot.place_order(entry(bot, fake)), lambda: bot.close_position(ours)):
        try:
            call()
            raise RuntimeError("no assert stopped the order (dry run)")
        except AssertionError as error:
            assert "a gate is closed" in str(error)
    assert fake.sent_requests == [] and all(order["sent"] == 0 for order in rows(bot, "orders"))
    # An assert that fires inside a cycle stops the cycle; nothing is sent.
    botmod.DRY_RUN = False
    fake.positions = []
    lie(sent_today=12)
    d = bot.cycle()
    assert d.action == "SKIP" and "AssertionError" in d.reason and fake.sent_requests == [], d.reason


def test_x08_old_database_is_upgraded(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # A database as Part 8 made it: the old tables, one order row, one state value.
    path = folder / "part8.db"
    db = sqlite3.connect(str(path))
    db.executescript(botmod.SCHEMA)
    db.execute("INSERT INTO orders(created_utc, purpose, attempt, status) VALUES('2026-12-24', 'OPEN', 0, 'DRY_RUN')")
    db.execute("INSERT INTO state(key, value) VALUES('peak_equity', '100000.0')")
    db.commit()
    db.close()
    store = botmod.Store(path)
    for table, columns in botmod.NEW_COLUMNS.items():
        existing = {row[1] for row in store.db.execute(f"PRAGMA table_info({table})")}
        assert set(columns) <= existing, (table, existing)
    assert store.get("peak_equity") == 100000.0 and store.orders_sent_on("2026-12-24") == 0
    assert store.db.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 1
    store.close()
    botmod.Store(path).close()                                           # opening it again changes nothing
    # The same with a COPY of the real data/bot.db (the real file is not touched by this test).
    real = PROJECT_DIR / "data" / "bot.db"
    if real.exists():
        copy = folder / "copy_of_bot.db"
        shutil.copyfile(real, copy)
        before = sqlite3.connect(str(copy))
        counts = [before.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("decisions", "orders", "fills")]
        before.close()
        store = botmod.Store(copy)
        after = [store.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("decisions", "orders", "fills")]
        assert after == counts and store.orders_sent_on("2026-12-24") == 0, (counts, after)
        store.close()


def test_x09_algo_trading_off_or_wrong_server(folder):
    world, fake, bot = start(folder)
    fake.algo_allowed = False
    d = bot.cycle()
    assert d.action == "SKIP" and "algo trading is switched off" in d.reason, d.reason
    fake.algo_allowed, fake.server = True, "SomeBroker-Live"
    d = bot.cycle()
    assert d.action == "SKIP" and "wrong server" in d.reason, d.reason
    fake.server, fake.connected = "MetaQuotes-Demo", False
    d = bot.cycle()
    assert d.action == "SKIP" and "not connected to the trade server" in d.reason, d.reason
    assert fake.calls["order_check"] == 0


def test_x10_blocked_hour_and_weekend_rule(folder):
    world, fake, bot = start(folder, "2026-12-23 23:00:10")              # the trade would open in server hour 23
    fake.tick_time = pd.Timestamp("2026-12-23 22:59:59")
    d = bot.cycle()
    assert d.action == "NO_TRADE" and d.reason == risk.BLOCKED_HOUR, d.reason
    # Changed by the second fix after Part 9: the rule was "no entry on Friday from server hour 20".
    # It is now "the time exit must come at least 1 hour before the Friday close (23:00)", so the
    # last Friday entry hour is 18. The new rule is tested hour by hour in GROUP 5.
    world2, fake2, bot2 = start(Path(folder) / "friday_late", "2026-12-18 20:00:10")
    d = bot2.cycle()
    assert d.action == "NO_TRADE" and "would be held over the weekend" in d.reason, d.reason
    world3, fake3, bot3 = start(Path(folder) / "friday_ok", "2026-12-18 18:00:10")
    assert bot3.cycle().action.startswith("OPEN")                        # candles 18, 19, 20, 21: out at 22:00
    assert fake.calls["order_check"] == 0 and fake2.calls["order_check"] == 0


def test_x11_stops_level_and_minimum_lot(folder):
    world, fake, bot = start(folder)
    fake.stops_level = 100_000                                           # the broker wants the stop 1,000 USD away
    d = bot.cycle()
    assert d.action == "NO_TRADE" and "closer than the broker's stops level" in d.reason, d.reason
    world2, fake2, bot2 = start(Path(folder) / "small_account")
    fake2.equity = 500.0                                                 # 0.5% = 2.50 USD: even 0.01 lot risks more
    d = bot2.cycle()
    assert d.action == "NO_TRADE" and d.reason == risk.MIN_LOT_TOO_RISKY, d.reason
    assert fake.calls["order_check"] == 0 and fake2.calls["order_check"] == 0


def test_x12_history_not_updated_yet_then_retry(folder):
    world, fake, bot = start(folder)
    fake.stale_history_calls = 1                                         # as seen on the real terminal in Part 8
    d = bot.cycle()
    assert d.final and d.action.startswith("OPEN"), (d.action, d.reason)
    assert world.sleeps == [2.0] and fake.calls["copy_rates_from_pos"] == 2
    world2, fake2, bot2 = start(Path(folder) / "never")
    fake2.stale_history_calls = 99                                       # it never updates: give up after 3 retries
    d = bot2.cycle()
    assert d.action == "SKIP" and d.reason.startswith("stale data: newest closed candle is 2026-12-23 10:00:00"), d.reason
    assert len(world2.sleeps) == 3 and fake2.calls["order_check"] == 0


def test_x13_clock_mismatch_and_late_start(folder):
    world, fake, bot = start(folder)
    fake.tick_time = world.server_now + pd.Timedelta(minutes=10)         # the PC clock is 10 minutes behind
    d = bot.cycle()
    assert d.action == "SKIP" and "clock mismatch" in d.reason, d.reason
    # Started 35 minutes after the candle closed: the candle is 95 minutes old, too old to act on.
    world2, fake2, bot2 = start(Path(folder) / "late", "2026-12-23 13:35:00")
    d = bot2.cycle()
    assert d.action == "SKIP" and "is 95 minutes old" in d.reason, d.reason
    assert fake.calls["order_check"] == 0 and fake2.calls["order_check"] == 0


def test_x14_foreign_positions_and_two_of_ours(folder):
    world, fake, bot = start(folder)
    fake.positions = [position(world, "2026-12-23 03:00:05", magic=12345)]   # somebody else's position
    d = bot.cycle()
    assert d.action.startswith("OPEN"), d.action                         # not ours: ignored, never closed
    assert "position" not in fake.check_requests[0]
    world2, fake2, bot2 = start(Path(folder) / "two")
    fake2.positions = [position(world2, "2026-12-23 03:00:05", ticket=1), position(world2, "2026-12-23 11:00:05", ticket=2)]
    d = bot2.cycle()
    assert d.action == "CLOSE" and fake2.calls["order_check"] == 1       # the due one is closed, no new trade
    assert fake2.check_requests[0]["position"] == 1
    assert "2 positions carry our magic number" in log_text(world2)


def test_x15_failed_close_is_tried_again(folder):
    world, fake, bot = live_demo(folder)
    fake.positions = [position(world, "2026-12-23 03:00:05")]
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_REJECT, comment="Market closed"),
                       answer(FakeMT5.TRADE_RETCODE_DONE)]
    first = bot.cycle()
    assert first.action == "CLOSE" and not first.final and len(fake.sent_requests) == 1   # rejected: no retry now
    assert len(fake.positions) == 1
    second = bot.cycle()                                                 # the next attempt tries the exit again
    assert second.action == "CLOSE" and second.final and len(fake.sent_requests) == 2 and fake.positions == []
    assert [o["status"] for o in rows(bot, "orders")] == ["REJECTED", "FILLED"]
    # Changed by the second fix after Part 9: the position was put into the fake by hand, so the
    # database did not know it and the bot adopted it first. The close is still the only CLOSE fill.
    fills = rows(bot, "fills")
    assert [(f["purpose"], f["note"]) for f in fills] == [("OPEN", "adopted after restart"), ("CLOSE", None)], fills


def test_x16_smoke_test_script_on_the_fake(folder):
    """smoke_test_demo.run() against the FAKE MT5. The real script is for the user to run by hand."""
    import smoke_test_demo as smoke
    assert smoke.SMOKE_MAGIC != MAGIC and smoke.LOTS == 0.01 and smoke.HOLD_SECONDS == 10

    def setup(name, live=True):
        world = World(Path(folder) / name)
        fake = FakeMT5(world)
        botmod.DRY_RUN = not live                # what the line DRY_RUN = ... in bot.py would say
        fake.sending_allowed = live
        # As smoke_test_demo.py builds its bot: its own magic number, the live switch still off.
        bot = make_bot(world, fake, dry_run=not live, live_demo=False, magic=smoke.SMOKE_MAGIC)
        return world, fake, bot, []

    def must_not_ask(prompt):
        raise RuntimeError("the script asked for YES although it should have stopped before")

    # (a) YES: opens 0.01 lot with a stop loss, waits 10 seconds, closes it, 0 positions at the end.
    world, fake, bot, said = setup("yes")
    bots_own = position(world, "2026-12-23 11:00:05", ticket=31)         # a position of the BOT is open meanwhile
    fake.positions = [bots_own]
    code = smoke.run(fake, ask=lambda prompt: "YES", sleep=world.sleep, say=said.append, bot=bot)
    text = "\n".join(said)
    assert code == 0, text
    opened, closed = fake.sent_requests
    assert opened["volume"] == 0.01 and opened["magic"] == smoke.SMOKE_MAGIC
    assert abs(opened["price"] - opened["sl"] - 10.0) < 1e-9             # the stop loss is in the entry request
    assert opened["type"] == FakeMT5.ORDER_TYPE_BUY and closed["type"] == FakeMT5.ORDER_TYPE_SELL and "position" in closed
    assert 10 in world.sleeps and fake.positions == [bots_own]           # the bot's own position was not touched
    for expected in ("Account: DEMO", "stop loss on the server", "slippage", "spread paid", "RESULT OF THE ROUND TRIP",
                     "CONFIRMED: 0 open positions of this smoke test", "1 on the whole account"):
        assert expected in text, (expected, text)
    # (b) Anything but YES: nothing is sent.
    for index, reply in enumerate(("yes", "y", "", "YES please", "no")):
        world, fake, bot, said = setup(f"reply{index}")
        assert smoke.run(fake, ask=lambda prompt: reply, sleep=world.sleep, say=said.append, bot=bot) == 1
        assert fake.sent_requests == [] and "Nothing was sent" in "\n".join(said)
    # (c) DRY_RUN is True in bot.py: a rehearsal. order_check only, the question is not even asked.
    world, fake, bot, said = setup("rehearsal", live=False)
    assert smoke.run(fake, ask=must_not_ask, sleep=world.sleep, say=said.append, bot=bot) == 1
    assert fake.sent_requests == [] and fake.calls["order_check"] == 1 and "REHEARSAL" in "\n".join(said)
    # (d) Not a demo account, Algo Trading off, STOP file, market closed, spread too wide:
    #     it stops before asking anything.
    for change in ("real", "algo", "stop", "closed", "spread"):
        world, fake, bot, said = setup(change)
        if change == "real":
            fake.demo = False
        elif change == "algo":
            fake.algo_allowed = False
        elif change == "stop":
            world.stop_file.write_text("stop", encoding="utf-8")
        elif change == "closed":
            fake.tick_time = world.server_now - pd.Timedelta(hours=3)     # the last price is 3 hours old
        else:
            fake.spread = 16.44                                           # 1,644 points, as seen on 24 Dec after the close
        assert smoke.run(fake, ask=must_not_ask, sleep=world.sleep, say=said.append, bot=bot) == 1
        assert fake.sent_requests == [] and fake.calls["order_check"] == 0 and "Nothing was sent" in "\n".join(said)
    # (e) The close is rejected: the script says loudly that a position is still open, and returns 1.
    world, fake, bot, said = setup("stuck")
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_DONE), answer(FakeMT5.TRADE_RETCODE_MARKET_CLOSED, comment="Market closed")]
    assert smoke.run(fake, ask=lambda prompt: "YES", sleep=world.sleep, say=said.append, bot=bot) == 1
    text = "\n".join(said)
    assert len(fake.positions) == 1 and "A SMOKE-TEST POSITION IS STILL OPEN" in text and "RESULT OF THE ROUND TRIP" not in text
    # (f) The stop loss is hit during the 10 seconds: nothing to close, 0 positions, reported.
    world, fake, bot, said = setup("stopped")

    def sleep_and_stop_out(seconds):
        if seconds == 10 and fake.positions:
            fake.hit_stop(fake.positions[0])

    smoke.run(fake, ask=lambda prompt: "YES", sleep=sleep_and_stop_out, say=said.append, bot=bot)
    text = "\n".join(said)
    assert len(fake.sent_requests) == 1 and fake.positions == [] and "no longer open" in text and "CONFIRMED: 0 open" in text
    # (g) The script builds its own bot (as it does when run by hand): own magic number, own database and log,
    #     live switch off. Here its two files are pointed into the test folder and DRY_RUN is True: a rehearsal.
    world, fake, bot, said = setup("own_bot", live=False)
    saved = smoke.DB_FILE, smoke.LOG_FILE
    smoke.DB_FILE, smoke.LOG_FILE = world.folder / "smoke_test.db", world.folder / "smoke_test.log"
    try:
        assert smoke.run(fake, ask=must_not_ask, sleep=world.sleep, say=said.append, clock=world.clock) == 1
    finally:
        smoke.DB_FILE, smoke.LOG_FILE = saved
        for handler in list(logging.getLogger("goldbot.smoke_test").handlers):
            handler.close()
            logging.getLogger("goldbot.smoke_test").removeHandler(handler)
    assert fake.sent_requests == [] and fake.calls["order_check"] == 1 and "REHEARSAL" in "\n".join(said)
    assert fake.check_requests[0]["magic"] == smoke.SMOKE_MAGIC and (world.folder / "smoke_test.db").exists()


def test_x17_review_script_on_the_fake(folder):
    """review_demo.run() against the FAKE MT5 and a test database. The real script is for the user to run by hand."""
    import review_demo
    world, fake, bot = live_demo(folder)
    assert bot.cycle().reason == "FILLED"                                # trade 1: entry at 13:00 ...
    for hour in (14, 15, 16):
        world.set_time(f"2026-12-23 {hour}:00:10")
        assert bot.cycle().action == "HOLD"
    world.set_time("2026-12-23 17:00:10")
    assert bot.cycle().action == "CLOSE"                                 # ... time exit at 17:00
    world.set_time("2026-12-23 18:00:10")
    assert bot.cycle().reason == "FILLED"                                # trade 2: entry at 18:00 ...
    world.set_time("2026-12-23 19:30:00")
    fake.hit_stop(fake.positions[0])                                     # ... stopped out by the server at 19:30
    world.set_time("2026-12-23 20:00:10")
    assert bot.cycle().reason == "FILLED"                                # trade 3: still open at the review
    world.set_time("2026-12-23 22:30:00")
    said = []
    result = review_demo.run(fake, db_file=world.folder / "bot.db", out_file=world.folder / "review.csv",
                             say=said.append, clock=world.clock)
    text = "\n".join(str(line) for line in said)
    assert result["trades"] == 3 and result["closed"] == 2, text
    for expected in ("NUMBER OF CLOSED TRADES: 2.", "UNDER ABOUT 100 TRADES", "SAY VERY LITTLE", "NO PROVEN EDGE",
                     "Positions opened: 3   closed: 2   still open: 1", "The backtests assumed 3 points per side",
                     "The backtests assumed 15 points"):
        assert expected in text, (expected, text)
    table = result["table"]
    assert list(table["exit_by"]) == ["bot (time exit)", "stop loss", "(still open)"], table
    assert list(table["candle"]) == ["2026-12-23 12:00:00", "2026-12-23 17:00:00", "2026-12-23 19:00:00"]
    # The backtest engine enters at the open of the candle after the decision candle.
    opens = RAW.set_index("time")["open"]
    assert table["bt_entry_price"].iloc[0] == opens[pd.Timestamp("2026-12-23 13:00")]
    assert table["bt_entry_price"].iloc[1] == opens[pd.Timestamp("2026-12-23 18:00")]
    assert table["bt_exit"].iloc[0] in ("time", "stop", "gap") and pd.notna(table["bt_net"].iloc[1])
    assert "not all closed yet" in str(table["note"].iloc[2])            # candles 20:00-23:00 are not all closed
    assert abs(table["exit_slip"].iloc[1]) < 1e-9                        # the fake filled the stop exactly at its price
    assert (world.folder / "review.csv").exists()
    assert len(fake.sent_requests) == 4                                  # 3 entries + 1 time exit; the review sent nothing
    # A database with no trade at all (the bot has only skipped so far): 0 trades, and the same warning.
    world2, fake2, bot2 = start(Path(folder) / "empty")
    fake2.algo_allowed = False
    bot2.cycle()
    said = []
    result = review_demo.run(fake2, db_file=world2.folder / "bot.db", out_file=world2.folder / "review.csv",
                             say=said.append, clock=world2.clock)
    text = "\n".join(str(line) for line in said)
    assert result == {"trades": 0, "closed": 0} and "NUMBER OF CLOSED TRADES: 0." in text and "SAY VERY LITTLE" in text


def test_x18_real_mt5_package_never_loaded(folder):
    # bot.py, smoke_test_demo.py and review_demo.py import MetaTrader5 only inside main(),
    # which no test calls. So nothing in this test run could have reached the real terminal.
    assert "MetaTrader5" not in sys.modules
    for name in ("bot.py", "smoke_test_demo.py", "review_demo.py"):
        tree = ast.parse((PROJECT_DIR / name).read_text(encoding="utf-8"))
        top_level = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        names = [a.name for n in top_level for a in n.names] + [n.module for n in top_level if isinstance(n, ast.ImportFrom)]
        assert "MetaTrader5" not in names, name


# ---------------------------------------------------------------------------
# GROUP 4 - fix after Part 9: the STOP file and the 12-per-day limit block NEW
# ENTRIES only. An exit of our own position is always allowed through them.
# ---------------------------------------------------------------------------
STOP_BEFORE = "WARNING STOP FILE PRESENT ("                              # logged before an exit is checked and sent
STOP_AFTER = "WARNING THIS EXIT WAS SENT WHILE THE STOP FILE IS PRESENT ("     # logged after the exit was sent


def test_f01_stop_file_exit_at_exit_time(folder):
    """STOP present with an open position past its exit time -> the position is closed, no new entry."""
    world, fake, bot = live_demo(folder)
    assert bot.cycle().reason == "FILLED"                                # 13:00: the bot opens a position
    ticket = fake.positions[0].ticket
    world.stop_file.write_text("stop", encoding="utf-8")                 # now the user creates the STOP file
    for hour, closed in ((14, 1), (15, 2), (16, 3)):
        world.set_time(f"2026-12-23 {hour}:00:10")
        d = bot.cycle()
        assert d.action == "HOLD" and f"{closed} of 4 candles closed" in d.reason and d.final, d.reason
        assert "STOP file present" in d.reason, d.reason
    assert len(fake.sent_requests) == 1 and [p.ticket for p in fake.positions] == [ticket]    # held, nothing sent
    world.set_time("2026-12-23 17:00:10")                                # 4 candles have closed: the time exit is due
    d = bot.cycle()
    assert world.stop_file.exists()                                      # the file is still there ...
    assert d.action == "CLOSE" and d.final and fake.positions == [], d   # ... and the position IS closed
    assert "time exit is due" in d.reason and "STOP file present" in d.reason, d.reason
    assert len(fake.sent_requests) == 2
    close = fake.sent_requests[1]
    assert close["position"] == ticket and close["volume"] == 0.01 and close["magic"] == MAGIC and "sl" not in close
    orders = rows(bot, "orders")
    assert [(o["purpose"], o["sent"], o["status"]) for o in orders] == [("OPEN", 1, "FILLED"), ("CLOSE", 1, "FILLED")]
    fills = rows(bot, "fills")
    assert [f["purpose"] for f in fills] == ["OPEN", "CLOSE"] and fills[1]["confirmed"] == 1
    assert rows(bot, "decisions", "candle_time IS NOT NULL")[-1]["action"] == "CLOSE"
    # No new entry: not in this hour (the candle is used up), not in the next hours, while the file exists.
    assert "duplicate candle" in bot.cycle().reason
    for hour in (18, 19, 20):
        world.set_time(f"2026-12-23 {hour}:00:10")
        d = bot.cycle()
        assert d.action == "SKIP" and "STOP file found" in d.reason and "no new entry" in d.reason and not d.final, d.reason
    assert bot.place_order(entry(bot, fake)).status == "REFUSED_STOP_FILE"
    assert len(fake.sent_requests) == 2 and fake.positions == [] and fake.calls["order_check"] == 2
    # Control: the file is deleted -> the bot trades again.
    world.stop_file.unlink()
    d = bot.cycle()
    assert d.reason == "FILLED" and len(fake.positions) == 1 and len(fake.sent_requests) == 3, d


def test_f02_stop_file_restart_past_exit_time(folder):
    """The same after a restart: the bot was down, the exit time has passed, the STOP file exists."""
    world, fake, bot = live_demo(folder)
    assert bot.cycle().reason == "FILLED"                                # 13:00: the entry
    ticket = fake.positions[0].ticket
    bot.store.close()                                                    # the bot process ends
    world.stop_file.write_text("stop", encoding="utf-8")                 # the STOP file is created while it is down
    world.set_time("2026-12-24 05:00:10")                                # 16 hours later: the exit was due at 17:00
    restarted = live_bot(world, fake)                                    # a new process, the same database
    d = restarted.cycle()
    assert d.action == "CLOSE" and "time exit is due" in d.reason and d.final, d.reason
    assert fake.positions == [] and len(fake.sent_requests) == 2 and world.stop_file.exists()
    close = fake.sent_requests[1]
    assert close["position"] == ticket and close["volume"] == 0.01 and "sl" not in close and close["magic"] == MAGIC
    assert [f["purpose"] for f in rows(restarted, "fills")] == ["OPEN", "CLOSE"]
    # No new entry afterwards, by the cycle or by place_order() itself.
    assert "duplicate candle" in restarted.cycle().reason
    world.set_time("2026-12-24 06:00:10")
    d = restarted.cycle()
    assert d.action == "SKIP" and "STOP file found" in d.reason and not d.final, d.reason
    assert restarted.place_order(entry(restarted, fake)).status == "REFUSED_STOP_FILE"
    assert len(fake.sent_requests) == 2 and fake.positions == []
    # Past the exit time AND the candle data is not fresh (started late in the hour): the exit does
    # not need fresh data. The attempt uses up no candle; the next attempt finds nothing left to do.
    world2, fake2, bot2 = live_demo(Path(folder) / "stale", "2026-12-23 13:35:00")
    world2.stop_file.write_text("stop", encoding="utf-8")
    fake2.positions = [position(world2, "2026-12-23 03:00:05")]
    d = bot2.cycle()
    assert d.action == "CLOSE" and "candle data not fresh" in d.reason and fake2.positions == [], d.reason
    assert len(fake2.sent_requests) == 1 and "position" in fake2.sent_requests[0]
    d = bot2.cycle()
    assert d.action == "SKIP" and "STOP file found" in d.reason and len(fake2.sent_requests) == 1, d.reason


def test_f03_daily_limit_exit_still_happens(folder):
    """12-per-day limit reached with an open position -> the exit still happens, no new entry."""
    world, fake, bot = live_demo(folder)
    round_trips(bot, fake, 5)                                            # 10 orders sent on this server day
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_REQUOTE), answer(FakeMT5.TRADE_RETCODE_DONE)]
    assert bot.cycle().reason == "FILLED"                                # 13:00: an entry with one requote: orders 11 and 12
    ticket = fake.positions[0].ticket
    assert len(fake.sent_requests) == 12 and bot.store.orders_sent_on("2026-12-23") == 12     # the limit is reached
    assert bot.place_order(entry(bot, fake)).status in ("REFUSED_DAILY_ORDER_LIMIT",)         # no further entry
    for hour in (14, 15, 16):
        world.set_time(f"2026-12-23 {hour}:00:10")
        assert bot.cycle().action == "HOLD"
    world.set_time("2026-12-23 17:00:10")                                # the time exit is due
    d = bot.cycle()
    assert d.action == "CLOSE" and d.final and fake.positions == [], d   # order 13 of the day: the exit IS sent
    assert len(fake.sent_requests) == 13 and fake.sent_requests[12]["position"] == ticket
    last = rows(bot, "orders")[-1]
    assert (last["purpose"], last["sent"], last["status"], last["server_day"]) == ("CLOSE", 1, "FILLED", "2026-12-23"), last
    assert "the daily order limit is reached (12 sent, limit 12)" in last["note"], last["note"]
    assert "WARNING DAILY ORDER LIMIT REACHED (12 orders sent on server day 2026-12-23, limit 12)" in log_text(world)
    assert "This EXIT is allowed, as close attempt 6 of at most 30 today" in log_text(world)
    assert bot.store.orders_sent_on("2026-12-23") == 13 and bot.store.closes_sent_on("2026-12-23") == 6
    # No new entry on this server day: not by the cycle, not by place_order(), not after a restart.
    world.set_time("2026-12-23 18:00:10")
    d = bot.cycle()
    assert d.action.startswith("OPEN") and d.reason == "REFUSED_DAILY_ORDER_LIMIT", (d.action, d.reason)
    assert bot.place_order(entry(bot, fake)).status == "REFUSED_DAILY_ORDER_LIMIT"
    restarted = live_bot(world, fake)
    assert restarted.place_order(entry(restarted, fake)).status == "REFUSED_DAILY_ORDER_LIMIT"
    assert len(fake.sent_requests) == 13 and fake.positions == []
    # A new server day: entries are allowed again.
    world.set_time("2026-12-24 05:00:10")
    assert restarted.cycle().reason == "FILLED" and len(fake.sent_requests) == 14
    # Far above the 12: the limit was reached long ago and the server rejects the close three
    # times. Every attempt is still sent (orders 13 to 16), and the fourth one closes the position.
    world2, fake2, bot2 = live_demo(Path(folder) / "rejected")
    round_trips(bot2, fake2, 6)                                          # 12 orders sent
    ours = position(world2, "2026-12-23 03:00:05")
    fake2.positions = [ours]
    fake2.send_queue = [answer(FakeMT5.TRADE_RETCODE_REJECT)] * 3
    for number in (13, 14, 15):
        d = bot2.cycle()
        assert d.action == "CLOSE" and not d.final and len(fake2.sent_requests) == number, (number, d)
    d = bot2.cycle()
    assert d.action == "CLOSE" and d.final and fake2.positions == [] and len(fake2.sent_requests) == 16, d
    assert bot2.place_order(entry(bot2, fake2)).status == "REFUSED_DAILY_ORDER_LIMIT" and len(fake2.sent_requests) == 16


def test_f04_close_attempts_limit(folder):
    """The runaway protection of exits: at most 30 close orders are sent per server day."""
    assert botmod.MAX_CLOSE_ATTEMPTS_PER_DAY == 30
    # (a) The runaway case through whole cycles: the exit is due and the server rejects every close.
    world, fake, bot = live_demo(folder)
    ours = position(world, "2026-12-23 03:00:05")
    fake.positions = [ours]
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_REJECT, comment="rejected")] * 40
    for number in range(1, 31):                                          # attempts 1 to 30 are sent
        d = bot.cycle()
        assert d.action == "CLOSE" and not d.final and d.details["statuses"] == ["REJECTED"], (number, d)
        assert len(fake.sent_requests) == number
    assert bot.store.closes_sent_on("2026-12-23") == 30 and bot.store.orders_sent_on("2026-12-23") == 30
    checks = fake.calls["order_check"]
    for _ in range(5):                                                   # attempts 31 to 35: refused
        d = bot.cycle()
        assert d.action == "CLOSE" and not d.final and d.details["statuses"] == ["REFUSED_DAILY_CLOSE_LIMIT"], d
    assert len(fake.sent_requests) == 30 and fake.calls["order_check"] == checks     # not sent, not even checked
    assert fake.positions == [ours] and ours.volume == 0.01 and ours.sl > 0          # it keeps its stop loss
    text = log_text(world)
    assert "REFUSED_DAILY_CLOSE_LIMIT - NOT SENT: 30 close orders were already sent on server day 2026-12-23" in text
    assert "close it by hand" in text
    refused = rows(bot, "orders", "status = 'REFUSED_DAILY_CLOSE_LIMIT'")
    assert len(refused) == 5 and all(order["sent"] == 0 and order["purpose"] == "CLOSE" for order in refused)
    # close_position() refuses by itself too. A restart does not reset the count: it is kept in SQLite.
    assert bot.close_position(ours).status == "REFUSED_DAILY_CLOSE_LIMIT"
    restarted = live_bot(world, fake)
    assert restarted.close_position(ours).status == "REFUSED_DAILY_CLOSE_LIMIT" and len(fake.sent_requests) == 30
    # Close attempts are orders of the day as well: with 30 sent there is no new entry either.
    fake.positions = []
    assert restarted.place_order(entry(restarted, fake)).status == "REFUSED_DAILY_ORDER_LIMIT"
    assert len(fake.sent_requests) == 30
    # A new server day: the exit is sent again, and this time the server accepts it.
    fake.positions, fake.send_queue = [ours], []
    world.set_time("2026-12-24 05:00:10")
    d = restarted.cycle()
    assert d.action == "CLOSE" and d.final and fake.positions == [] and len(fake.sent_requests) == 31, d
    assert restarted.store.closes_sent_on("2026-12-24") == 1 and restarted.store.closes_sent_on("2026-12-23") == 30
    # (b) Every send counts, also a retry: 28 sent, then a close that is requoted twice stops at 30.
    world2, fake2, bot2 = live_demo(Path(folder) / "retries")
    ours2 = position(world2, "2026-12-23 03:00:05")
    fake2.positions = [ours2]
    fake2.send_queue = ([answer(FakeMT5.TRADE_RETCODE_REJECT)] * 28
                        + [answer(FakeMT5.TRADE_RETCODE_REQUOTE), answer(FakeMT5.TRADE_RETCODE_REQUOTE),
                           answer(FakeMT5.TRADE_RETCODE_DONE)])
    for _ in range(28):
        assert bot2.close_position(ours2).status == "REJECTED"
    outcome = bot2.close_position(ours2)                                 # sends 29 and 30 are requoted; no 31st
    assert outcome.status == "REFUSED_DAILY_CLOSE_LIMIT" and len(fake2.sent_requests) == 30, outcome
    assert fake2.positions == [ours2]
    # (c) Exactly at the limit: with 29 sent, the 30th close is still sent - and it can succeed.
    world3, fake3, bot3 = live_demo(Path(folder) / "thirtieth")
    ours3 = position(world3, "2026-12-23 03:00:05")
    fake3.positions = [ours3]
    fake3.send_queue = [answer(FakeMT5.TRADE_RETCODE_REJECT)] * 29
    for _ in range(29):
        assert bot3.close_position(ours3).status == "REJECTED"
    assert bot3.close_position(ours3).status == "FILLED" and len(fake3.sent_requests) == 30 and fake3.positions == []
    # (d) Only CLOSE orders are close attempts: 6 round trips are 12 orders, 6 of them closes.
    world4, fake4, bot4 = live_demo(Path(folder) / "counts")
    round_trips(bot4, fake4, 6)
    assert bot4.store.orders_sent_on("2026-12-23") == 12 and bot4.store.closes_sent_on("2026-12-23") == 6
    # A close that is only checked (dry run) or refused is not a close attempt: nothing was sent.
    world5, fake5, bot5 = start(Path(folder) / "dry")
    fake5.positions = [position(world5, "2026-12-23 03:00:05")]
    for _ in range(35):
        assert bot5.close_position(fake5.positions[0]).status == "DRY_RUN"
    assert bot5.store.closes_sent_on("2026-12-23") == 0 and fake5.sent_requests == []
    # The count itself: only a row that is marked as SENT on that server day is a close attempt.
    bot5.store.add_order(purpose="CLOSE", attempt=0, status="CHECK_FAILED", server_day="2026-12-23")     # not sent
    bot5.store.add_order(purpose="OPEN", attempt=0, status="FILLED", sent=1, server_day="2026-12-23")     # an entry
    bot5.store.add_order(purpose="CLOSE", attempt=0, status="FILLED", sent=1, server_day="2026-12-22")    # another day
    assert bot5.store.closes_sent_on("2026-12-23") == 0 and bot5.store.orders_sent_on("2026-12-23") == 1
    bot5.store.add_order(purpose="CLOSE", attempt=0, status="REJECTED", sent=1, server_day="2026-12-23")  # sent and rejected
    assert bot5.store.closes_sent_on("2026-12-23") == 1 and bot5.store.orders_sent_on("2026-12-23") == 2
    # (e) The 30 counts CLOSE orders only, also on a day that has entries: after 6 round trips
    # (12 orders, 6 of them closes) 24 more closes are sent - orders 13 to 36 - and then no more.
    world6, fake6, bot6 = live_demo(Path(folder) / "mixed")
    round_trips(bot6, fake6, 6)
    ours6 = position(world6, "2026-12-23 03:00:05")
    fake6.positions = [ours6]
    fake6.send_queue = [answer(FakeMT5.TRADE_RETCODE_REJECT)] * 40
    for number in range(13, 37):
        d = bot6.cycle()
        assert d.action == "CLOSE" and not d.final and d.details["statuses"] == ["REJECTED"], (number, d)
        assert len(fake6.sent_requests) == number
    assert bot6.store.closes_sent_on("2026-12-23") == 30 and bot6.store.orders_sent_on("2026-12-23") == 36
    checks6 = fake6.calls["order_check"]
    d = bot6.cycle()
    assert d.action == "CLOSE" and not d.final and d.details["statuses"] == ["REFUSED_DAILY_CLOSE_LIMIT"], d
    assert len(fake6.sent_requests) == 36 and fake6.calls["order_check"] == checks6 and fake6.positions == [ours6]
    # (f) A close attempt is counted BEFORE it is sent: a send that dies half way still counts,
    # so a terminal that fails during every send cannot get around the limit.
    world7, fake7, bot7 = live_demo(Path(folder) / "dies")
    ours7 = position(world7, "2026-12-23 03:00:05")
    fake7.positions = [ours7]

    def dies(request):
        raise ConnectionError("the terminal died during the send (made up by the test)")

    fake7.send_queue = [dies]
    try:
        bot7.close_position(ours7)
        raise AssertionError("the made-up failure of the send did not come through")
    except ConnectionError:
        pass
    assert len(fake7.sent_requests) == 1
    assert bot7.store.closes_sent_on("2026-12-23") == 1 and bot7.store.orders_sent_on("2026-12-23") == 1


def test_f05_other_gates_still_block_an_exit(folder):
    """Demo account, DRY_RUN, --live-demo and the server still decide about an exit - also when the
    STOP file exists and the 12 orders of the day are used up."""
    def setup(name):
        world, fake, bot = live_demo(Path(folder) / name)
        round_trips(bot, fake, 6)                                        # 12 orders sent: the daily order limit is reached
        world.stop_file.write_text("stop", encoding="utf-8")             # and the STOP file exists
        ours = position(world, "2026-12-23 03:00:05")
        fake.positions = [ours]
        return world, fake, bot, ours

    def refused(fake, bot, ours, expected):
        outcome = bot.close_position(ours)
        assert outcome.status == expected, (expected, outcome)
        assert len(fake.sent_requests) == 12 and fake.positions == [ours] and ours.volume == 0.01

    # Gate 1: not a demo account (real, contest, unreadable).
    world, fake, bot, ours = setup("not_demo")
    fake.demo = False
    refused(fake, bot, ours, "REFUSED_NOT_DEMO")
    fake.demo, fake.account_mode = True, FakeMT5.ACCOUNT_TRADE_MODE_CONTEST
    refused(fake, bot, ours, "REFUSED_NOT_DEMO")
    fake.account_mode, fake.logged_in = None, False
    refused(fake, bot, ours, "REFUSED_NOT_DEMO")
    assert fake.calls["order_check"] == 12                               # the refused exits were not even checked
    fake.logged_in = True                                                # control: demo again -> the exit is sent
    assert bot.close_position(ours).status == "FILLED" and fake.positions == [] and len(fake.sent_requests) == 13
    # Gate 4: the server is not the models' server.
    world, fake, bot, ours = setup("server")
    fake.server = "SomeBroker-Demo"
    refused(fake, bot, ours, "REFUSED_WRONG_SERVER")
    fake.server = "MetaQuotes-Demo"
    assert bot.close_position(ours).status == "FILLED" and fake.positions == []
    # Gate 2: the master switch DRY_RUN in bot.py is True. The trap is armed: any send fails the test.
    world, fake, bot, ours = setup("master_switch")
    botmod.DRY_RUN, fake.sending_allowed = True, False
    refused(fake, bot, ours, "DRY_RUN")
    assert "DRY RUN - NOT SENT" in log_text(world) and STOP_AFTER not in log_text(world)
    botmod.DRY_RUN, fake.sending_allowed = False, True
    assert bot.close_position(ours).status == "FILLED" and fake.positions == []
    # Gate 2 again: the configuration says dry run. Gate 3: --live-demo was not given.
    for name, settings in (("config", dict(dry_run=True, live_demo=True)), ("flag", dict(dry_run=False, live_demo=False))):
        world, fake, bot, ours = setup(name)
        fake.sending_allowed = False
        gated = make_bot(world, fake, **settings)                        # a restart with that setting, the same database
        refused(fake, gated, ours, "DRY_RUN")
        d = gated.cycle()                                                # through a whole cycle: checked, not sent
        assert d.action == "CLOSE" and d.details["statuses"] == ["DRY_RUN"] and fake.positions == [ours], d
        assert len(fake.sent_requests) == 12
        fake.sending_allowed = True                                      # control: every gate open -> sent
        assert bot.close_position(ours).status == "FILLED" and fake.positions == []
    # A plain dry-run bot (as `python bot.py` gives) with a STOP file and a position past its exit
    # time: the exit is decided and checked, and nothing is sent.
    world, fake, bot = start(Path(folder) / "dry_cycle")
    world.stop_file.write_text("stop", encoding="utf-8")
    ours = position(world, "2026-12-23 03:00:05")
    fake.positions = [ours]
    d = bot.cycle()
    assert d.action == "CLOSE" and d.final and d.details["statuses"] == ["DRY_RUN"], d
    assert fake.calls["order_check"] == 1 and fake.sent_requests == [] and fake.positions == [ours]
    assert rows(bot, "orders")[0]["sent"] == 0 and rows(bot, "orders")[0]["status"] == "DRY_RUN"


def test_f06_exemption_is_for_real_exits_only(folder):
    """Only a plain close of an open position with OUR magic number passes the STOP file and the 12."""
    world, fake, bot = live_demo(folder)
    round_trips(bot, fake, 6)                                            # the 12 orders of the day are used up
    world.stop_file.write_text("stop", encoding="utf-8")                 # and the STOP file exists
    ours = position(world, "2026-12-23 03:00:05", ticket=43)             # a long of ours, 0.01 lot
    foreign = position(world, "2026-12-23 03:00:05", magic=12345, ticket=41)
    fake.positions = [foreign, ours]
    # Somebody else's position is never closed.
    assert bot.close_position(foreign).status == "REFUSED_NOT_OURS"
    assert bot.close_position(position(world, "2026-12-23 03:00:05", magic=MAGIC, ticket=41)).status == "REFUSED_NOT_OURS"

    def close_request(**changes):
        tick, symbol = fake.symbol_info_tick("XAUUSD"), fake.symbol_info("XAUUSD")
        request = {"action": FakeMT5.TRADE_ACTION_DEAL, "symbol": "XAUUSD", "volume": 0.01,
                   "type": FakeMT5.ORDER_TYPE_SELL, "position": 43, "price": tick.bid, "deviation": 30, "magic": MAGIC,
                   "comment": "test", "type_time": FakeMT5.ORDER_TIME_GTC, "type_filling": bot._filling(symbol)}
        request.update(changes)
        return request

    def status(request, purpose):
        order_id, facts, not_sent = bot._before_send(request, purpose, None, 1)
        return "MAY BE SENT" if not_sent is None else not_sent.status

    # A request that is only LABELLED as an exit gets nowhere: it must really close our position.
    labelled = [
        (entry(bot, fake), "REFUSED_NOT_OURS"),                          # an entry: it names no position
        (dict(entry(bot, fake), position=43), "REFUSED_BAD_REQUEST"),    # same side as the long, with a stop loss
        (close_request(type=FakeMT5.ORDER_TYPE_BUY), "REFUSED_BAD_REQUEST"),     # would ADD to the long
        (close_request(sl=3600.0), "REFUSED_BAD_REQUEST"),
        (close_request(position=41), "REFUSED_NOT_OURS"),                # somebody else's position
        (close_request(position=4711), "REFUSED_NOT_OURS"),              # no such position
        (close_request(magic=12345), "REFUSED_BAD_REQUEST"),
        (close_request(symbol="EURUSD"), "REFUSED_BAD_REQUEST"),
        (close_request(volume=0.02), "REFUSED_VOLUME"),
    ]
    for request, expected in labelled:
        assert status(request, "CLOSE") == expected, (request, expected)
    ours.volume = 0.005                                                  # more than the position holds
    assert status(close_request(volume=0.01), "CLOSE") == "REFUSED_BAD_REQUEST"
    ours.volume = 0.01
    # Only the exact purpose "CLOSE" is an exit. Anything else meets the STOP file as an entry does.
    for purpose in ("OPEN", "close", "Close", "EXIT", "", None):
        assert status(entry(bot, fake), purpose) == "REFUSED_STOP_FILE", purpose
        assert status(close_request(), purpose) == "REFUSED_STOP_FILE", purpose
    assert fake.calls["order_check"] == 12 and len(fake.sent_requests) == 12     # none of these was even checked
    # The real thing passes: a plain close of our own position.
    assert status(close_request(), "CLOSE") == "MAY BE SENT" and fake.calls["order_check"] == 13
    # Through a cycle: only somebody else's position is open -> nothing is closed, nothing is opened.
    fake.positions = [foreign]
    d = bot.cycle()
    assert d.action == "SKIP" and "STOP file found" in d.reason and fake.positions == [foreign], d.reason
    # Both are open and long past the exit time: ours is closed, the other one is not touched.
    fake.positions = [foreign, ours]
    d = bot.cycle()
    assert d.action == "CLOSE" and fake.positions == [foreign] and len(fake.sent_requests) == 13, d
    assert fake.sent_requests[12]["position"] == 43
    # The STOP file appears between a requote of a CLOSE and its retry: the retry is still sent.
    # (For an entry the retry is refused: see the test of the STOP gate in GROUP 2.)
    world2, fake2, bot2 = live_demo(Path(folder) / "between")
    ours2 = position(world2, "2026-12-23 03:00:05")
    fake2.positions = [ours2]

    def requote_and_stop(request):
        world2.stop_file.write_text("stop", encoding="utf-8")
        return answer(FakeMT5.TRADE_RETCODE_REQUOTE)(request)

    fake2.send_queue = [requote_and_stop]
    outcome = bot2.close_position(ours2)
    assert outcome.status == "FILLED" and outcome.attempts == 2 and fake2.positions == [], outcome
    assert len(fake2.sent_requests) == 2 and world2.stop_file.exists()


def test_f07_exit_under_stop_is_logged_clearly(folder):
    """An exit while the STOP file is present: said in the log before and after the send, and noted in the database."""
    world, fake, bot = live_demo(folder)
    # Control first: without the file an exit writes none of the STOP lines and no note.
    fake.positions = [position(world, "2026-12-23 03:00:05", ticket=51)]
    assert bot.cycle().action == "CLOSE" and fake.positions == []
    assert "STOP FILE" not in log_text(world) and "STOP file" not in log_text(world)
    assert rows(bot, "orders")[-1]["note"] is None
    assert "STOP" not in rows(bot, "decisions")[-1]["reason"]
    # Now with the file.
    world.stop_file.write_text("stop", encoding="utf-8")
    world.set_time("2026-12-23 14:00:10")
    fake.positions = [position(world, "2026-12-23 03:00:05", ticket=52)]
    at_the_send = []

    def fill_and_read_the_log(request):                                  # what the log says at the moment of the send
        at_the_send.append(log_text(world).splitlines())
        return answer(FakeMT5.TRADE_RETCODE_DONE)(request)

    fake.send_queue = [fill_and_read_the_log]
    d = bot.cycle()
    assert d.action == "CLOSE" and d.final and fake.positions == [], d
    assert len(at_the_send) == 1
    assert len([line for line in at_the_send[0] if line.startswith(STOP_BEFORE)]) == 1     # said BEFORE the send
    assert not any(line.startswith(STOP_AFTER) for line in at_the_send[0])                 # not reported as sent yet
    lines = log_text(world).splitlines()
    before = [line for line in lines if line.startswith(STOP_BEFORE)]
    after = [line for line in lines if line.startswith(STOP_AFTER)]
    assert len(before) == 1 and len(after) == 1, (before, after)
    assert str(world.stop_file) in before[0] and "it blocks new entries only" in before[0], before[0]
    assert "This EXIT is allowed, because closing reduces risk" in before[0] and "closing position 52" in before[0]
    assert str(world.stop_file) in after[0] and "position 52, result FILLED" in after[0], after[0]
    assert lines.index(before[0]) < lines.index(after[0])                # announced before the send, confirmed after it
    order = rows(bot, "orders")[-1]
    assert order["purpose"] == "CLOSE" and order["sent"] == 1 and order["status"] == "FILLED"
    assert order["note"] == "exit allowed although the STOP file is present", order["note"]
    decision = rows(bot, "decisions", "candle_time IS NOT NULL")[-1]
    assert decision["action"] == "CLOSE" and "STOP file present: no new entry, but an exit is still allowed" in decision["reason"]
    # An exit that is not accepted by the server is announced, but not reported as done.
    world.set_time("2026-12-23 15:00:10")
    fake.positions = [position(world, "2026-12-23 03:00:05", ticket=53)]
    fake.send_queue = [answer(FakeMT5.TRADE_RETCODE_REJECT, comment="rejected")]
    d = bot.cycle()
    assert d.action == "CLOSE" and not d.final and len(fake.positions) == 1, d
    lines = log_text(world).splitlines()
    assert len([line for line in lines if line.startswith(STOP_BEFORE)]) == 2
    assert len([line for line in lines if line.startswith(STOP_AFTER)]) == 1
    # A refused entry under the file says so too.
    fake.positions = []
    assert bot.place_order(entry(bot, fake)).status == "REFUSED_STOP_FILE"
    assert "REFUSED_STOP_FILE - NOT SENT: a file named STOP exists" in log_text(world)
    assert "no new entry" in rows(bot, "orders")[-1]["note"]
    # The start-up line of a live bot says what the file does.
    assert "To stop NEW ENTRIES: create a file named STOP" in log_text(world)
    assert "at most 30 close attempts per server day" in log_text(world)


def test_f08_smoke_test_stop_file_during_the_wait(folder):
    """smoke_test_demo.run() on the FAKE MT5: a STOP file created during its 10-second wait no longer
    leaves the smoke-test position open. (The script itself was not changed.)"""
    import smoke_test_demo as smoke
    world = World(folder)
    fake = FakeMT5(world)
    botmod.DRY_RUN = False                       # what the line DRY_RUN = ... in bot.py would say
    fake.sending_allowed = True
    bot = make_bot(world, fake, dry_run=False, live_demo=False, magic=smoke.SMOKE_MAGIC)
    said = []

    def sleep_and_create_stop(seconds):
        if seconds == smoke.HOLD_SECONDS:
            world.stop_file.write_text("stop", encoding="utf-8")

    code = smoke.run(fake, ask=lambda prompt: "YES", sleep=sleep_and_create_stop, say=said.append, bot=bot)
    text = "\n".join(said)
    assert code == 0 and world.stop_file.exists(), text
    opened, closed = fake.sent_requests
    assert "sl" in opened and "position" not in opened and closed["position"] and closed["magic"] == smoke.SMOKE_MAGIC
    assert fake.positions == [] and "CONFIRMED: 0 open positions of this smoke test" in text, text
    assert "CLOSED: 0.01 lot" in text and "A SMOKE-TEST POSITION IS STILL OPEN" not in text
    # With the file already there, a new run of the script still opens nothing (unchanged).
    # A new run is a new process: a new bot object with the live switch off, on the same files.
    said2 = []

    def must_not_ask(prompt):
        raise RuntimeError("the script asked for YES although it should have stopped before")

    again = make_bot(world, fake, dry_run=False, live_demo=False, magic=smoke.SMOKE_MAGIC)
    assert smoke.run(fake, ask=must_not_ask, sleep=world.sleep, say=said2.append, bot=again) == 1
    assert len(fake.sent_requests) == 2 and fake.positions == [] and "Nothing was sent" in "\n".join(said2)
    assert "a file named STOP exists" in "\n".join(said2)


# ---------------------------------------------------------------------------
# GROUP 5 - second fix after Part 9: no trade is held over the weekend; the
# database follows MT5 (adopt a position it does not know, record an exit it missed)
# ---------------------------------------------------------------------------
FRIDAY = "2026-12-18"                    # a Friday (the 17th is a Thursday, the 23rd a Wednesday)
WEEKEND_REASON = "would be held over the weekend"
ADOPTED = "adopted after restart"
FROM_HISTORY = "exit recorded from history"


class Crash(BaseException):
    """The bot process dies. Not an Exception, so nothing in bot.py catches it - as with a real crash."""


def closes_asked_for(fake):
    """Every close request the bot sent or only checked."""
    return [r for r in fake.sent_requests + fake.check_requests if "position" in r]


def open_tickets(bot):
    """The position tickets the database believes are open."""
    return [trade["position_ticket"] for trade in bot.store.open_trades()]


def test_g01_friday_entry_rule(folder):
    """An entry is allowed only if its time exit comes at least 1 hour before the Friday close."""
    assert botmod.FRIDAY_CLOSE_HOUR == 23 and botmod.WEEKEND_MARGIN_HOURS == 1 and RISK.hold_candles == 4
    assert not hasattr(BotConfig(), "weekend_close_hour")                # the old setting is gone
    # The evidence for the constant, read again from the candle file: since 2026-04-06 no candle opens
    # at hour 23, and the usual last Friday candle opens at 22:00. So the market closes at 23:00.
    recent = RAW[RAW["time"] >= "2026-04-06"]
    assert len(recent) == 4145 and not (recent["time"].dt.hour == 23).any()
    fridays = recent[recent["time"].dt.day_of_week == 4]
    last_candle = fridays.groupby(fridays["time"].dt.normalize())["time"].max().dt.hour
    assert len(last_candle) == 37 and Counter(last_candle) == {22: 34, 20: 2, 21: 1}, Counter(last_candle)
    assert int(last_candle.mode()[0]) + 1 == botmod.FRIDAY_CLOSE_HOUR
    assert not (RAW["time"].dt.day_of_week >= 5).any()                   # no candle on a Saturday or Sunday, ever
    # The rule, hour by hour, for a whole week: only Friday from server hour 19 is refused
    # (hour 19 + 4 candles = exit at 23:00; hour 18 gives 22:00 = 1 hour before the close).
    refused = []
    for day in pd.date_range("2026-12-14", "2026-12-20"):                # Monday to Sunday
        for hour in range(24):
            if botmod.held_over_weekend(day + pd.Timedelta(hours=hour, seconds=10)):
                refused.append((day.day_name(), hour))
    assert refused == [("Friday", hour) for hour in (19, 20, 21, 22, 23)], refused

    # Whole cycles. Friday 19:00 to 22:00: skipped, with the reason, in the log and in the database.
    world, fake, bot = start(folder, f"{FRIDAY} 19:00:10")
    for hour in (19, 20, 21, 22):
        world.set_time(f"{FRIDAY} {hour}:00:10")
        d = bot.cycle()
        assert d.action == "NO_TRADE" and d.final and d.reason.startswith(WEEKEND_REASON), (hour, d.action, d.reason)
        assert f"server hour {hour}" in d.reason and f"time exit at {hour + 4}:00" in d.reason, d.reason
        assert "Friday close at 23:00" in d.reason
    assert fake.calls["order_check"] == 0 and fake.positions == []
    assert log_text(world).count("NO TRADE: " + WEEKEND_REASON) == 4
    decided = rows(bot, "decisions")
    assert len(decided) == 4 and all(r["action"] == "NO_TRADE" and r["reason"].startswith(WEEKEND_REASON) for r in decided)
    # The hour before - Friday 18:00 - is allowed: the old rule's 19:00 is not.
    world2, fake2, bot2 = start(Path(folder) / "friday_18", f"{FRIDAY} 18:00:10")
    d = bot2.cycle()
    assert d.action.startswith("OPEN") and fake2.calls["order_check"] == 1, (d.action, d.reason)
    # Thursday at the same late hours is not touched by the rule.
    world3, fake3, bot3 = start(Path(folder) / "thursday", "2026-12-17 20:00:10")
    for hour in (20, 21, 22):
        world3.set_time(f"2026-12-17 {hour}:00:10")
        d = bot3.cycle()
        assert d.action.startswith("OPEN") and "weekend" not in d.reason, (hour, d.action, d.reason)
    # The whole Friday trade, live on the fake: in at 18:00, held for candles 18 to 21, out at 22:00.
    world4, fake4, bot4 = live_demo(Path(folder) / "live", f"{FRIDAY} 18:00:10")
    assert bot4.cycle().reason == "FILLED"
    for hour in (19, 20, 21):
        world4.set_time(f"{FRIDAY} {hour}:00:10")
        assert bot4.cycle().action == "HOLD"
    world4.set_time(f"{FRIDAY} 22:00:10")
    d = bot4.cycle()
    assert d.action == "CLOSE" and d.final and fake4.positions == [] and "time exit is due" in d.reason, d
    assert len(fake4.sent_requests) == 2 and fake4.sent_requests[-1]["comment"] == "goldbot time exit"


def test_g02_weekend_exit_in_the_last_hour(folder):
    """A position of ours that is still open in the last hour before the Friday close is closed then."""
    for moment, due in (("2026-12-18 21:59:59", False), ("2026-12-18 22:00:00", True), ("2026-12-18 22:59:59", True),
                        ("2026-12-18 23:30:00", True), ("2026-12-19 00:00:00", False), ("2026-12-17 22:30:00", False),
                        ("2026-12-21 22:30:00", False)):
        assert botmod.weekend_exit_due(pd.Timestamp(moment)) == due, moment
    assert len("goldbot weekend exit") <= 31                             # MT5 cuts an order comment at 31 characters
    # A position opened on Friday in the 20:00 candle: its time exit would be at 24:00.
    world, fake, bot = live_demo(folder, f"{FRIDAY} 21:00:10")
    ours = position(world, f"{FRIDAY} 20:00:05")
    fake.positions = [ours]
    d = bot.cycle()                                                      # 21:00: not the last hour yet
    assert d.action == "HOLD" and d.final and fake.sent_requests == [] and "1 of 4 candles closed" in d.reason, d
    world.set_time(f"{FRIDAY} 22:00:10")                                 # the last hour before the close at 23:00
    d = bot.cycle()
    assert d.action == "CLOSE" and d.final and fake.positions == [] and d.details["statuses"] == ["FILLED"], d
    assert "2 of 4 candles closed" in d.reason and "weekend exit" in d.reason and WEEKEND_REASON in d.reason, d.reason
    assert "last hour before the Friday close (23:00 server time)" in d.reason
    assert len(fake.sent_requests) == 1
    assert fake.sent_requests[0]["position"] == ours.ticket and fake.sent_requests[0]["comment"] == "goldbot weekend exit"
    assert rows(bot, "decisions", "candle_time IS NOT NULL")[-1]["action"] == "CLOSE"
    assert [f["purpose"] for f in rows(bot, "fills")] == ["OPEN", "CLOSE"]
    # The same position on a Thursday: held, the rule is for Friday only.
    world2, fake2, bot2 = live_demo(Path(folder) / "thursday", "2026-12-17 22:00:10")
    fake2.positions = [position(world2, "2026-12-17 20:00:05")]
    d = bot2.cycle()
    assert d.action == "HOLD" and fake2.sent_requests == [] and len(fake2.positions) == 1, d
    # Friday, in the middle of the last hour, with candle data that is not fresh (the newest closed
    # candle is 100 minutes old): an exit does not need fresh data.
    world3, fake3, bot3 = live_demo(Path(folder) / "stale", f"{FRIDAY} 22:40:00")
    fake3.positions = [position(world3, f"{FRIDAY} 20:00:05")]
    d = bot3.cycle()
    assert d.action == "CLOSE" and fake3.positions == [] and "candle data not fresh" in d.reason, d
    assert fake3.sent_requests[0]["comment"] == "goldbot weekend exit"
    # The server rejects the weekend exit: it is tried again on the next attempt.
    world4, fake4, bot4 = live_demo(Path(folder) / "rejected", f"{FRIDAY} 22:00:10")
    fake4.positions = [position(world4, f"{FRIDAY} 21:00:05")]
    fake4.send_queue = [answer(FakeMT5.TRADE_RETCODE_REJECT)]
    d = bot4.cycle()
    assert d.action == "CLOSE" and not d.final and len(fake4.positions) == 1 and len(fake4.sent_requests) == 1, d
    d = bot4.cycle()
    assert d.action == "CLOSE" and d.final and fake4.positions == [] and len(fake4.sent_requests) == 2, d
    # A STOP file does not hold the weekend exit back (it blocks new entries only).
    world5, fake5, bot5 = live_demo(Path(folder) / "stop", f"{FRIDAY} 22:00:10")
    world5.stop_file.write_text("stop", encoding="utf-8")
    fake5.positions = [position(world5, f"{FRIDAY} 19:00:05")]
    d = bot5.cycle()
    assert d.action == "CLOSE" and fake5.positions == [] and "weekend exit" in d.reason, d
    # A dry run rehearses the weekend exit and sends nothing.
    world6, fake6, bot6 = start(Path(folder) / "dry", f"{FRIDAY} 22:00:10")
    fake6.positions = [position(world6, f"{FRIDAY} 20:00:05")]
    d = bot6.cycle()
    assert d.action == "CLOSE" and d.details["statuses"] == ["DRY_RUN"] and len(fake6.positions) == 1, d
    assert fake6.sent_requests == [] and fake6.check_requests[0]["comment"] == "goldbot weekend exit"


def test_g03_crash_after_accepted_order_is_adopted(folder):
    """The order was accepted, then the bot died before it wrote the fill. After the restart the
    position is adopted from MT5, and its time exit comes at the right time."""
    world, fake, bot = live_demo(folder)                                 # Wednesday 13:00:10, candle 12:00

    def accepted_then_the_bot_dies(request):
        result = answer(FakeMT5.TRADE_RETCODE_DONE, slip=0.07)(request)
        fake._fill(request, result)                                      # the server has accepted and filled the order ...
        raise Crash("... and the bot process dies before it reads the answer")

    fake.send_queue = [accepted_then_the_bot_dies]
    try:
        bot.cycle()
        raise AssertionError("the made-up crash did not come through")
    except Crash:
        pass
    # What the crash leaves: a position in MT5; in the database a sent order and an unfinished decision, no fill.
    assert len(fake.positions) == 1 and len(fake.sent_requests) == 1
    ours = fake.positions[0]
    assert rows(bot, "fills") == []
    assert [(o["purpose"], o["sent"], o["status"]) for o in rows(bot, "orders")] == [("OPEN", 1, "SENDING")]
    assert [r["action"] for r in rows(bot, "decisions")] == ["PENDING"]
    request = fake.sent_requests[0]

    # The restart: a new Bot object on the same database, still inside the same hour.
    world.set_time("2026-12-23 13:20:00")
    restarted = live_bot(world, fake)
    checks = fake.calls["order_check"]
    d = restarted.cycle()
    assert d.action == "SKIP" and d.final and "duplicate candle" in d.reason, d        # no second entry on this candle
    assert len(fake.sent_requests) == 1 and fake.calls["order_check"] == checks and fake.positions == [ours]
    fills = rows(restarted, "fills")
    assert len(fills) == 1, fills
    fill = fills[0]
    assert fill["purpose"] == "OPEN" and fill["note"] == ADOPTED and fill["confirmed"] == 1
    assert fill["position_ticket"] == ours.ticket and fill["ticket"] == ours.ticket
    assert fill["server_time"] == "2026-12-23 13:00:10"                  # the open time, from MT5
    assert fill["fill_price"] == ours.price_open == round(request["price"] + 0.07, 2)
    assert fill["volume_filled"] == 0.01 and fill["position_sl"] == ours.sl == request["sl"]
    entry_deal = next(deal for deal in fake.deals if deal.position_id == ours.ticket)
    assert fill["deal_ticket"] == entry_deal.ticket                      # read with history_deals_get
    assert fake.calls["history_deals_get"] >= 1
    # It is tied to the order and the decision the crash cut off; the slippage is known again.
    order = rows(restarted, "orders")[0]
    decision = rows(restarted, "decisions", "candle_time IS NOT NULL")[0]
    assert fill["order_id"] == order["id"] and order["status"] == "ADOPTED" and order["sent"] == 1
    assert fill["decision_id"] == decision["id"] and decision["candle_time"] == "2026-12-23 12:00:00"
    assert decision["action"] in ("OPEN_LONG", "OPEN_SHORT") and decision["order_status"] == "ADOPTED"
    assert decision["reason"].startswith(ADOPTED) and abs(decision["stop_distance_usd"] - abs(request["price"] - request["sl"])) < 1e-9
    assert fill["intended_price"] == request["price"] and abs(abs(fill["slippage_points"]) - 7.0) < 1e-6
    text = log_text(world)
    assert text.count("WARNING ADOPTED AFTER RESTART: position") == 1 and f"position {ours.ticket} " in text
    assert "First reconciliation after the start: 1 position(s) with our magic number in MT5, 0 open trade(s)" in text
    # Adopted once: later cycles add nothing.
    restarted.cycle()
    assert len(rows(restarted, "fills")) == 1 and log_text(world).count("ADOPTED AFTER RESTART") == 1
    # Its exit is managed as usual: held while candles 13 to 15 close, closed when candle 16 has closed.
    for hour in (14, 15, 16):
        world.set_time(f"2026-12-23 {hour}:00:10")
        d = restarted.cycle()
        assert d.action == "HOLD" and len(fake.sent_requests) == 1, (hour, d)
    world.set_time("2026-12-23 17:00:10")
    d = restarted.cycle()
    assert d.action == "CLOSE" and d.final and fake.positions == [] and len(fake.sent_requests) == 2, d
    assert fake.sent_requests[1]["position"] == ours.ticket
    assert [(f["purpose"], f["note"]) for f in rows(restarted, "fills")] == [("OPEN", ADOPTED), ("CLOSE", None)]
    assert restarted.store.open_trades() == []
    # The review script finds the adopted trade with its decision candle (it used to say "not found").
    import review_demo
    world.set_time("2026-12-23 17:30:00")
    said = []
    result = review_demo.run(fake, db_file=world.folder / "bot.db", out_file=world.folder / "review.csv",
                             say=said.append, clock=world.clock)
    assert result["trades"] == 1 and result["closed"] == 1 and list(result["table"]["candle"]) == ["2026-12-23 12:00:00"]
    assert "not found in data/bot.db" not in "\n".join(str(line) for line in said)


def test_g04_adoption_other_cases(folder):
    """Adoption in every cycle, not only after a crash; what is and what is not adopted."""
    # (a) No crash: the terminal stops answering right after it accepted the order. The cycle ends
    #     with an MT5 problem and no fill row. The next cycle adopts the position.
    world, fake, bot = live_demo(folder)

    def accepted_then_the_terminal_is_lost(request):
        fake.fail_after = {"symbol_info": fake.calls["symbol_info"]}     # from now on symbol_info answers nothing
        return answer(FakeMT5.TRADE_RETCODE_DONE)(request)

    fake.send_queue = [accepted_then_the_terminal_is_lost]
    d = bot.cycle()
    assert d.action == "SKIP" and "MT5 problem" in d.reason and len(fake.positions) == 1, d
    assert rows(bot, "fills") == [] and len(fake.sent_requests) == 1
    fake.fail_after = {}                                                 # the terminal is back
    d = bot.cycle()
    assert d.action == "SKIP" and "duplicate candle" in d.reason and len(fake.sent_requests) == 1, d
    fills = rows(bot, "fills")
    assert len(fills) == 1 and fills[0]["note"] == ADOPTED and fills[0]["position_ticket"] == fake.positions[0].ticket
    assert rows(bot, "orders")[0]["status"] == "ADOPTED"
    # (b) A position with our magic number that the database has never heard of (no order row, no
    #     deal in the history): adopted from positions_get alone, and closed at its time exit.
    world2, fake2, bot2 = live_demo(Path(folder) / "unknown")
    unknown = position(world2, "2026-12-23 11:00:05", ticket=777)
    fake2.positions = [unknown]
    d = bot2.cycle()                                                     # 13:00: candles 11 and 12 closed
    assert d.action == "HOLD" and fake2.sent_requests == [], d
    fill = rows(bot2, "fills")[0]
    assert fill["note"] == ADOPTED and fill["position_ticket"] == 777 and fill["order_id"] is None
    assert fill["decision_id"] is None and fill["deal_ticket"] is None and fill["slippage_points"] is None
    assert fill["fill_price"] == 3650.0 and fill["position_sl"] == 3620.0 and fill["server_time"] == "2026-12-23 11:00:05"
    assert "no entry deal in the history, no matching order row" in log_text(world2)
    world2.set_time("2026-12-23 14:00:10")
    assert bot2.cycle().action == "HOLD"
    world2.set_time("2026-12-23 15:00:10")                               # candles 11, 12, 13, 14 closed
    d = bot2.cycle()
    assert d.action == "CLOSE" and fake2.positions == [] and len(fake2.sent_requests) == 1, d
    assert len(rows(bot2, "fills", "purpose = 'OPEN'")) == 1             # adopted once, in the first cycle
    # (c) A position that is not ours (another magic number) is never adopted.
    world3, fake3, bot3 = live_demo(Path(folder) / "foreign")
    fake3.positions = [position(world3, "2026-12-23 03:00:05", magic=12345, ticket=888)]
    bot3.cycle()
    assert rows(bot3, "fills", "position_ticket = 888") == [] and "ADOPTED" not in log_text(world3)
    assert not closes_asked_for(fake3)
    # (d) An adopted position without a stop loss is said loudly.
    world4, fake4, bot4 = live_demo(Path(folder) / "no_stop")
    bare = position(world4, "2026-12-23 12:00:05", ticket=999)
    bare.sl = 0.0
    fake4.positions = [bare]
    bot4.cycle()
    assert "ERROR THE ADOPTED POSITION 999 SHOWS NO STOP LOSS ON THE SERVER" in log_text(world4)
    # (e) Adoption only writes to the database: in a dry run too, and nothing is sent or checked for it.
    world5, fake5, bot5 = start(Path(folder) / "dry")
    fake5.positions = [position(world5, "2026-12-23 12:00:05", ticket=555)]
    d = bot5.cycle()
    assert d.action == "HOLD" and rows(bot5, "fills")[0]["note"] == ADOPTED
    assert fake5.sent_requests == [] and fake5.calls["order_check"] == 0
    # (f) An old entry order that was sent but never reached the server (the bot died during the
    #     send) is not tied to a position that carries another stop loss.
    world6, fake6, bot6 = live_demo(Path(folder) / "old_order")

    def dies_during_the_send(request):
        raise Crash("the bot process dies during the send; the server never gets the order")

    fake6.send_queue = [dies_during_the_send]
    try:
        bot6.cycle()
        raise AssertionError("the made-up crash did not come through")
    except Crash:
        pass
    assert fake6.positions == [] and [o["status"] for o in rows(bot6, "orders")] == ["SENDING"]
    world6.set_time("2026-12-23 14:00:10")
    restarted6 = live_bot(world6, fake6)
    fake6.positions = [position(world6, "2026-12-23 13:30:00", ticket=444)]   # stop loss 3620.00: not that order's
    assert abs(fake6.sent_requests[0]["sl"] - 3620.0) > 1
    assert restarted6.cycle().action == "HOLD"
    fill = rows(restarted6, "fills")[0]
    assert fill["note"] == ADOPTED and fill["position_ticket"] == 444
    assert fill["order_id"] is None and fill["decision_id"] is None
    assert [o["status"] for o in rows(restarted6, "orders")] == ["SENDING"]   # the old order row is left alone


def test_g05_stopped_out_while_the_bot_was_down(folder):
    """The database has an open trade, MT5 no longer has the position: the exit is recorded from the
    deal history with its reason, the equity state is updated, and no close is sent."""
    world, fake, bot = live_demo(folder)
    assert bot.cycle().reason == "FILLED"                                # entry on Wednesday 13:00:10
    ours = fake.positions[0]
    ticket, stop = ours.ticket, ours.sl
    assert bot.store.get("day_start_equity") == 100_000.0
    # The bot is down. The server closes the position at its stop loss at 14:30.
    world.set_time("2026-12-23 14:30:00")
    fake.hit_stop(ours)
    stop_deal = fake.deals[-1]
    assert stop_deal.reason == FakeMT5.DEAL_REASON_SL and stop_deal.profit < 0
    fake.equity = 100_000.0 + stop_deal.profit
    # The restart, at 15:00:10.
    world.set_time("2026-12-23 15:00:10")
    restarted = live_bot(world, fake)
    d = restarted.cycle()
    exits = rows(restarted, "fills", "purpose = 'CLOSE'")
    assert len(exits) == 1, exits
    exit_ = exits[0]
    assert exit_["note"].startswith(FROM_HISTORY + ": stop loss") and f"net {stop_deal.profit:+.2f} USD" in exit_["note"]
    assert exit_["position_ticket"] == ticket and exit_["deal_ticket"] == stop_deal.ticket
    assert exit_["fill_price"] == stop and exit_["volume_filled"] == 0.01 and exit_["server_time"] == "2026-12-23 14:30:00"
    assert exit_["confirmed"] == 0 and exit_["order_id"] is None         # not the result of a send of ours
    # No second close: nothing was sent or even checked for that position.
    assert not closes_asked_for(fake), closes_asked_for(fake)
    assert rows(restarted, "orders", "purpose = 'CLOSE'") == []
    text = log_text(world)
    assert f"WARNING EXIT RECORDED FROM HISTORY: position {ticket} " in text and "reason: stop loss" in text
    assert "No close order is sent." in text
    assert "First reconciliation after the start: 0 position(s) with our magic number in MT5, 1 open trade(s)" in text
    # Equity state: the loss is in the account's equity; the start of the day was seen before the
    # stop-out, so it stays as it is and the daily loss limit counts the loss.
    assert restarted.store.get("day_start_equity") == 100_000.0 and restarted.store.get("peak_equity") == 100_000.0
    assert "Start-of-day equity corrected" not in text
    # The cycle then goes on as usual: the position is gone, so a new entry is decided on the new candle.
    assert d.action.startswith("OPEN") and d.reason == "FILLED" and d.details["day_start_equity"] == 100_000.0, d
    assert open_tickets(restarted) == [fake.positions[0].ticket] and ticket not in open_tickets(restarted)
    # Recorded once: the next cycles add nothing.
    restarted.cycle()
    world.set_time("2026-12-23 16:00:10")
    restarted.cycle()
    assert len(rows(restarted, "fills", "note LIKE 'exit recorded%'")) == 1
    assert log_text(world).count("EXIT RECORDED FROM HISTORY") == 1

    # The bot was down over the night and the stop was hit TODAY, before its first look at the
    # account: the start-of-day equity it measures is already after the loss, and is corrected.
    world2, fake2, bot2 = live_demo(Path(folder) / "overnight")
    assert bot2.cycle().reason == "FILLED"
    ours2 = fake2.positions[0]
    world2.set_time("2026-12-24 03:30:00")
    fake2.hit_stop(ours2)
    loss = fake2.deals[-1].profit
    fake2.equity = 100_000.0 + loss
    world2.set_time("2026-12-24 05:00:10")
    restarted2 = live_bot(world2, fake2)
    d = restarted2.cycle()
    assert len(rows(restarted2, "fills", "note LIKE 'exit recorded from history: stop loss%'")) == 1
    assert abs(restarted2.store.get("day_start_equity") - 100_000.0) < 1e-6          # equity now minus the loss
    assert "Start-of-day equity corrected from" in log_text(world2)
    assert d.final and abs(d.details["day_start_equity"] - 100_000.0) < 1e-6, d       # the decision used the corrected value
    assert not closes_asked_for(fake2)
    restarted2.cycle()                                                   # corrected once only
    assert abs(restarted2.store.get("day_start_equity") - 100_000.0) < 1e-6
    # ... but a stop that was hit YESTERDAY is yesterday's loss: no correction.
    world3, fake3, bot3 = live_demo(Path(folder) / "yesterday")
    assert bot3.cycle().reason == "FILLED"
    world3.set_time("2026-12-23 20:30:00")
    fake3.hit_stop(fake3.positions[0])
    loss3 = fake3.deals[-1].profit
    fake3.equity = 100_000.0 + loss3
    world3.set_time("2026-12-24 05:00:10")
    restarted3 = live_bot(world3, fake3)
    restarted3.cycle()
    assert len(rows(restarted3, "fills", "note LIKE 'exit recorded from history: stop loss%'")) == 1
    assert restarted3.store.get("day_start_equity") == 100_000.0 + loss3
    assert "Start-of-day equity corrected" not in log_text(world3)


def test_g06_other_exits_recorded_from_history(folder):
    """The same reconciliation for other ways a position can disappear."""
    # (a) Stopped out while the bot is RUNNING, between two cycles: recorded in the next cycle.
    world, fake, bot = live_demo(folder)
    assert bot.cycle().reason == "FILLED"
    world.set_time("2026-12-23 13:40:00")
    fake.hit_stop(fake.positions[0])
    world.set_time("2026-12-23 14:00:10")
    bot.cycle()
    assert len(rows(bot, "fills", "note LIKE 'exit recorded from history: stop loss%'")) == 1
    assert not closes_asked_for(fake)
    # (b) Closed by hand in the terminal.
    world2, fake2, bot2 = live_demo(Path(folder) / "by_hand")
    assert bot2.cycle().reason == "FILLED"
    world2.set_time("2026-12-23 13:40:00")
    fake2.hit_stop(fake2.positions[0])
    fake2.deals[-1].reason = FakeMT5.DEAL_REASON_CLIENT
    world2.set_time("2026-12-23 14:00:10")
    bot2.cycle()
    assert len(rows(bot2, "fills", "note LIKE 'exit recorded from history: closed by hand%'")) == 1
    # (c) The bot's own close was accepted and the bot died before it wrote the result. After the
    #     restart the exit is recorded from the history and no second close is sent.
    world3, fake3, bot3 = live_demo(Path(folder) / "close_then_crash")
    assert bot3.cycle().reason == "FILLED"

    def closed_then_the_bot_dies(request):
        fake3._fill(request, answer(FakeMT5.TRADE_RETCODE_DONE)(request))
        raise Crash("the bot process dies after the close was accepted")

    world3.set_time("2026-12-23 17:00:10")
    fake3.send_queue = [closed_then_the_bot_dies]
    try:
        bot3.cycle()
        raise AssertionError("the made-up crash did not come through")
    except Crash:
        pass
    assert fake3.positions == [] and len(fake3.sent_requests) == 2
    assert [f["purpose"] for f in rows(bot3, "fills")] == ["OPEN"]       # the close is not in the database
    world3.set_time("2026-12-23 17:10:00")
    restarted3 = live_bot(world3, fake3)
    restarted3.cycle()
    recorded = rows(restarted3, "fills", "purpose = 'CLOSE'")
    assert len(recorded) == 1 and recorded[0]["note"].startswith(FROM_HISTORY + ": closed by a program"), recorded
    assert len([r for r in fake3.sent_requests if "position" in r]) == 1     # the one close before the crash, no second
    # (d) The history has no closing deal (yet): nothing is recorded, nothing is sent, it is said
    #     loudly and looked up again. When the deal is there, it is recorded.
    world4, fake4, bot4 = live_demo(Path(folder) / "no_deal_yet")
    assert bot4.cycle().reason == "FILLED"
    gone = fake4.positions[0]
    world4.set_time("2026-12-23 13:40:00")
    fake4.hit_stop(gone)
    late_deal = fake4.deals.pop()                                        # the history does not show it yet
    world4.set_time("2026-12-23 14:00:10")
    bot4.cycle()
    assert rows(bot4, "fills", "purpose = 'CLOSE'") == [] and not closes_asked_for(fake4)
    assert f"ERROR Position {gone.ticket} is open in the database but not in MT5" in log_text(world4)
    assert gone.ticket in open_tickets(bot4)                             # still open as far as the database knows
    fake4.deals.append(late_deal)
    bot4.cycle()
    assert len(rows(bot4, "fills", "note LIKE 'exit recorded from history: stop loss%'")) == 1
    assert gone.ticket not in open_tickets(bot4)
    # (e) A position that is still open in MT5 is never recorded as closed.
    world5, fake5, bot5 = live_demo(Path(folder) / "still_open")
    assert bot5.cycle().reason == "FILLED"
    world5.set_time("2026-12-23 14:00:10")
    assert bot5.cycle().action == "HOLD"
    assert rows(bot5, "fills", "purpose = 'CLOSE'") == [] and len(bot5.store.open_trades()) == 1
    assert "EXIT RECORDED FROM HISTORY" not in log_text(world5)
    assert "is open in the database but not in MT5" not in log_text(world5)   # its history is not even looked at


def test_g07_run_bot_bat_starts_the_bot_with_a_stop_file(folder):
    """run_bot.bat is only read here, never run. With a STOP file it must still reach the line that
    starts the bot: otherwise the exit of an open position after a restart would never happen."""
    text = (PROJECT_DIR / "run_bot.bat").read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines()]
    code = [line for line in lines if line and not line.lower().startswith("rem")]
    loop, start_line = code.index(":loop"), code.index("python bot.py --live-demo")
    between = code[loop + 1:start_line]
    assert any(line.lower().startswith("if exist stop") for line in between), between   # the file is still mentioned ...
    assert not any(word in line.lower().split() for line in between for word in ("goto", "exit", "pause")), between
    assert "The bot is not started" not in text and "opens nothing new" in text
    assert code.count("python bot.py --live-demo") == 1 and code[-1] == "goto loop"       # it is still restarted
    # What the started bot then does with the file present is tested on the fake: test_f02 (the exit
    # after a restart) and the STOP tests of GROUP 2 (no entry).
    world, fake, bot = live_demo(folder)
    world.stop_file.write_text("stop", encoding="utf-8")
    fake.positions = [position(world, "2026-12-23 03:00:05")]
    assert bot.cycle().action == "CLOSE" and fake.positions == []
    assert bot.cycle().action == "SKIP" and len(fake.sent_requests) == 1 and all("position" in r for r in fake.sent_requests)


# ---------------------------------------------------------------------------
# GROUP 6 - third fix after Part 9 (from the independent review, results/14)
# ---------------------------------------------------------------------------
DUE = "2026-12-23 09:00:05"              # a position opened then has 4 closed candles (9, 10, 11, 12) at 13:00:10
KEYLESS = "the exit goes on without the candle key"
NO_ENTRY = "no new entry: "


def dies_here(*args, **kwargs):
    raise Crash("the bot process dies here")


def crashes(bot):
    """Run one cycle that must end in the made-up crash."""
    try:
        bot.cycle()
    except Crash:
        return
    raise AssertionError("the made-up crash did not come through")


def test_h01_candle_key_never_holds_an_exit_back(folder):
    """The one-decision-per-candle key must not keep a due exit from being sent."""
    # (a) The bot dies after it took the candle key and before it sent the close. After the restart,
    #     in the same hour, the close is sent. (Before this fix: "duplicate candle", nothing until the next hour.)
    world, fake, bot = live_demo(folder)
    ours = position(world, DUE)
    fake.positions = [ours]
    fake.order_check = dies_here                                         # the last step before the send
    crashes(bot)
    del fake.order_check
    assert fake.sent_requests == [] and fake.positions == [ours]
    assert [(r["action"], r["mode"]) for r in rows(bot, "decisions", "candle_time IS NOT NULL")] == [("PENDING", "LIVE_DEMO")]
    world.set_time("2026-12-23 13:00:40")
    restarted = live_bot(world, fake)
    d = restarted.cycle()
    assert d.action == "CLOSE" and d.final and fake.positions == [] and d.details["statuses"] == ["FILLED"], d
    assert len(fake.sent_requests) == 1 and fake.sent_requests[0]["position"] == ours.ticket
    assert KEYLESS in d.reason and "time exit is due" in d.reason, d.reason
    assert "WARNING Candle 2026-12-23 12:00:00 was already decided (PENDING, mode LIVE_DEMO), but a position" in log_text(world)
    keyed = rows(restarted, "decisions", "candle_time IS NOT NULL")
    assert [r["action"] for r in keyed] == ["PENDING"]                   # the dead run's row keeps the key
    assert rows(restarted, "decisions", "candle_time IS NULL AND action = 'CLOSE'")[-1]["order_status"] == "FILLED"
    d = restarted.cycle()                                                # the position is gone: nothing more on this candle
    assert d.action == "SKIP" and d.final and "duplicate candle" in d.reason and len(fake.sent_requests) == 1, d

    # (b) The same on Friday in the last hour before the close: the weekend exit is sent in that hour,
    #     the position is not held over the weekend.
    world2, fake2, bot2 = live_demo(Path(folder) / "friday", f"{FRIDAY} 22:00:10")
    fake2.positions = [position(world2, f"{FRIDAY} 20:00:05")]
    fake2.order_check = dies_here
    crashes(bot2)
    del fake2.order_check
    world2.set_time(f"{FRIDAY} 22:00:40")
    d = live_bot(world2, fake2).cycle()
    assert d.action == "CLOSE" and d.final and fake2.positions == [], d
    assert fake2.sent_requests[0]["comment"] == "goldbot weekend exit" and KEYLESS in d.reason

    # (c) A dry run started by hand takes the key first (it sends nothing). The live bot still closes.
    world3 = World(Path(folder) / "dry_first")
    fake3 = FakeMT5(world3)
    ours3 = position(world3, DUE)
    fake3.positions = [ours3]
    dry = make_bot(world3, fake3)
    d = dry.cycle()
    assert d.action == "CLOSE" and d.final and d.details["statuses"] == ["DRY_RUN"] and fake3.positions == [ours3], d
    assert rows(dry, "decisions", "candle_time IS NOT NULL")[0]["mode"] == "DRY_RUN"
    # ... the same dry run again: its own finished exit is not rehearsed twice.
    checks = fake3.calls["order_check"]
    d = dry.cycle()
    assert d.action == "SKIP" and d.final and "duplicate candle" in d.reason and "(CLOSE)" in d.reason, d
    assert fake3.calls["order_check"] == checks
    botmod.DRY_RUN = False
    fake3.sending_allowed = True
    live = live_bot(world3, fake3)
    d = live.cycle()
    assert d.action == "CLOSE" and d.final and fake3.positions == [] and d.details["statuses"] == ["FILLED"], d
    assert len(fake3.sent_requests) == 1 and KEYLESS in d.reason
    assert "was already decided (CLOSE, mode DRY_RUN)" in log_text(world3)

    # (d) No exit is due: the key works as before. HOLD once, then "duplicate candle"; also after a
    #     dead run's PENDING key. Nothing is sent.
    world4, fake4, bot4 = live_demo(Path(folder) / "not_due")
    fake4.positions = [position(world4, "2026-12-23 12:00:05")]
    assert bot4.cycle().action == "HOLD"
    d = bot4.cycle()
    assert d.action == "SKIP" and d.final and "duplicate candle" in d.reason and "(HOLD)" in d.reason, d
    world5, fake5, bot5 = live_demo(Path(folder) / "not_due_pending")
    fake5.positions = [position(world5, "2026-12-23 12:00:05")]
    assert bot5.store.claim_candle(pd.Timestamp("2026-12-23 12:00:00"), world5.server_now, "LIVE_DEMO") is not None
    d = bot5.cycle()
    assert d.action == "SKIP" and d.final and "(PENDING)" in d.reason and len(fake5.positions) == 1, d
    assert fake4.sent_requests == [] and fake5.sent_requests == [] and fake5.calls["order_check"] == 0

    # (e) Live mode: a position that is due and still open is never "already done" - also when a
    #     finished exit of this same run holds the key. It is closed in this hour, not one candle later.
    #     And no new entry follows in the hour of an exit.
    world6, fake6, bot6 = live_demo(Path(folder) / "done")
    fake6.positions = [position(world6, DUE)]
    d = bot6.cycle()
    assert d.action == "CLOSE" and d.final and len(fake6.sent_requests) == 1
    fake6.positions = [position(world6, DUE, ticket=900002)]
    d = bot6.cycle()
    assert d.action == "CLOSE" and d.final and fake6.positions == [] and len(fake6.sent_requests) == 2, d
    assert KEYLESS in d.reason and fake6.sent_requests[1]["position"] == 900002
    d = bot6.cycle()
    assert d.action == "SKIP" and d.final and "duplicate candle" in d.reason and len(fake6.sent_requests) == 2, d

    # (f) A close of ours that failed KEEPS the candle key (so no entry can follow on that candle);
    #     the next attempt goes on without the key. Every attempt counts towards the 30 of the day.
    world7, fake7, bot7 = live_demo(Path(folder) / "rejected")
    fake7.positions = [position(world7, DUE)]
    fake7.send_queue = [answer(FakeMT5.TRADE_RETCODE_REJECT)]
    d = bot7.cycle()
    assert d.action == "CLOSE" and not d.final and d.details["statuses"] == ["REJECTED"] and len(fake7.positions) == 1, d
    keyed = rows(bot7, "decisions", "candle_time IS NOT NULL")
    assert [(r["action"], r["order_status"], r["candle_time"]) for r in keyed] == [("CLOSE", "REJECTED", "2026-12-23 12:00:00")]
    d = bot7.cycle()
    assert d.action == "CLOSE" and d.final and fake7.positions == [] and len(fake7.sent_requests) == 2, d
    assert KEYLESS in d.reason and "was already decided (CLOSE, mode LIVE_DEMO)" in log_text(world7)
    assert [r["id"] for r in rows(bot7, "decisions", "candle_time IS NOT NULL")] == [keyed[0]["id"]]     # still that one row
    assert bot7.store.closes_sent_on("2026-12-23") == 2
    d = bot7.cycle()                                                     # flat now: no entry on the candle of an exit
    assert d.action == "SKIP" and d.final and "duplicate candle" in d.reason and len(fake7.sent_requests) == 2, d
    assert not hasattr(bot7.store, "release_candle")                     # a key is never given back any more

    # (g) The close fails, then the stop loss ends the position: still no entry on that candle.
    world8, fake8, bot8 = live_demo(Path(folder) / "rejected_then_stopped")
    ours8 = position(world8, DUE)
    fake8.positions = [ours8]
    fake8.send_queue = [answer(FakeMT5.TRADE_RETCODE_REJECT)]
    assert not bot8.cycle().final
    fake8.hit_stop(ours8)
    d = bot8.cycle()
    assert d.action == "SKIP" and d.final and "duplicate candle" in d.reason and len(fake8.sent_requests) == 1, d
    assert len(rows(bot8, "fills", "note LIKE 'exit recorded from history: stop loss%'")) == 1
    world8.set_time("2026-12-23 14:00:10")                               # the next candle: trading goes on
    assert bot8.cycle().action.startswith("OPEN")

    # (h) A dry run: only a rehearsal that went through counts as done. One that was refused is rehearsed again.
    world9, fake9, bot9 = start(Path(folder) / "dry_refused")
    fake9.positions = [position(world9, DUE)]
    key = bot9.store.claim_candle(pd.Timestamp("2026-12-23 12:00:00"), world9.server_now, "DRY_RUN")
    bot9.store.finish_decision(key, "CLOSE", "an earlier rehearsal that was refused", order_status="REFUSED_VOLUME")
    d = bot9.cycle()
    assert d.action == "CLOSE" and d.details["statuses"] == ["DRY_RUN"] and fake9.calls["order_check"] == 1, d
    bot9.store.finish_decision(key, "CLOSE", "a rehearsal that went through", order_status="DRY_RUN")
    d = bot9.cycle()
    assert d.action == "SKIP" and "duplicate candle" in d.reason and fake9.calls["order_check"] == 1, d


def test_h02_unexplained_open_trade_blocks_new_entries(folder):
    """The database has an open trade, MT5 does not show it, the history does not explain it
    (another account, a terminal that has just started): no new entry until that is resolved."""
    world, fake, bot = live_demo(folder)
    assert bot.cycle().reason == "FILLED"
    gone = fake.positions[0]
    world.set_time("2026-12-23 13:40:00")
    fake.hit_stop(gone)
    late_deal = fake.deals.pop()                                         # the history does not show the exit
    world.set_time("2026-12-23 14:00:10")
    checks = fake.calls["order_check"]
    for _ in range(3):                                                   # attempt after attempt: still no entry
        d = bot.cycle()
        assert d.action == "SKIP" and not d.final, d
        assert d.reason.startswith(f"{NO_ENTRY}the database has an open trade (position {gone.ticket}) that MT5 does not show"), d.reason
    assert len(fake.sent_requests) == 1 and fake.calls["order_check"] == checks and fake.positions == []
    assert rows(bot, "decisions", "candle_time = '2026-12-23 13:00:00'") == []      # the candle was not used up
    assert log_text(world).count(f"ERROR Position {gone.ticket} is open in the database but not in MT5") == 3
    # A STOP file changes nothing about it, and a restart does not forget it.
    world.stop_file.write_text("stop", encoding="utf-8")
    restarted = live_bot(world, fake)
    d = restarted.cycle()
    assert d.action == "SKIP" and d.reason.startswith(NO_ENTRY) and len(fake.sent_requests) == 1, d
    world.stop_file.unlink()
    # The same when the history cannot be read at all (the real function answers None on an error).
    fake.fail_after = {"history_deals_get": fake.calls["history_deals_get"]}
    d = restarted.cycle()
    assert d.action == "SKIP" and d.reason.startswith(NO_ENTRY) and len(fake.sent_requests) == 1, d
    assert "and the account history shows no closing deal for it (the history could not be read)" in log_text(world)
    fake.fail_after = {}
    # EXITS GO ON meanwhile: another position of ours that is past its exit time is closed.
    other = position(world, "2026-12-23 10:00:05", ticket=777)           # candles 10, 11, 12, 13 are closed
    fake.positions = [other]
    d = restarted.cycle()
    assert d.action == "CLOSE" and d.final and fake.positions == [] and len(fake.sent_requests) == 2, d
    assert fake.sent_requests[1]["position"] == 777
    # The history shows the exit at last: it is recorded, and new entries are allowed again.
    world.set_time("2026-12-23 15:00:10")
    d = restarted.cycle()
    assert d.action == "SKIP" and d.reason.startswith(NO_ENTRY), d
    fake.deals.append(late_deal)
    d = restarted.cycle()
    assert d.action.startswith("OPEN") and d.reason == "FILLED" and len(fake.sent_requests) == 3, d
    assert len(rows(restarted, "fills", "note LIKE 'exit recorded from history: stop loss%'")) == 1
    assert gone.ticket not in open_tickets(restarted)
    # A dry run is blocked in the same way (it would otherwise rehearse an entry).
    world2, fake2, bot2 = live_demo(Path(folder) / "dry")
    assert bot2.cycle().reason == "FILLED"
    fake2.positions = []                                                 # gone, and no deal in the history
    world2.set_time("2026-12-23 14:00:10")
    dry = make_bot(world2, fake2)
    checks = fake2.calls["order_check"]
    d = dry.cycle()
    assert d.action == "SKIP" and d.reason.startswith(NO_ENTRY) and fake2.calls["order_check"] == checks, d


def test_h03_candles_unreadable_exits_go_on_by_the_clock(folder):
    """MT5 gives no candles, but positions and sending work: the time exit and the weekend exit are still sent."""
    no_candles = {"copy_rates_from_pos": 0}                              # every candle request answers nothing
    # (a) Past the exit time: closed. The hold time is counted by the clock.
    world, fake, bot = live_demo(folder)
    fake.positions = [position(world, DUE)]
    fake.fail_after = dict(no_candles)
    d = bot.cycle()
    assert d.action == "CLOSE" and fake.positions == [] and d.details["statuses"] == ["FILLED"], d
    assert not d.final                                                   # no candle was used up
    assert "4 candles closed, time exit is due" in d.reason and "the candles could not be read" in d.reason, d.reason
    assert fake.sent_requests[0]["comment"] == "goldbot time exit"
    assert "ERROR The candles could not be read" in log_text(world) and "counted by the clock" in log_text(world)
    assert world.sleeps.count(bot.cfg.history_retry_seconds) == bot.cfg.history_retries      # it asked again first
    # The candles are back a few seconds later, the bot is flat: no new entry in the hour of that exit.
    fake.fail_after = {}
    d = bot.cycle()
    assert d.action == "SKIP" and d.final and "duplicate candle" in d.reason and "an exit in this hour" in d.reason, d
    assert len(fake.sent_requests) == 1
    world.set_time("2026-12-23 14:00:10")
    assert bot.cycle().action.startswith("OPEN")                         # one candle later: as usual
    # (b) The clock counts exactly like the candles do in ordinary hours: the last second that still
    #     gives 4, and the first that gives 3.
    for opened, expected, held in (("2026-12-23 09:59:59", "CLOSE", 4), ("2026-12-23 10:00:00", "HOLD", 3),
                                   ("2026-12-23 12:59:59", "HOLD", 1), ("2026-12-23 08:00:00", "CLOSE", 5)):
        for name, broken in (("clock", True), ("candles", False)):
            w, f, b = live_demo(Path(folder) / f"{name}_{opened[11:13]}{opened[14:16]}")
            f.positions = [position(w, opened)]
            f.fail_after = dict(no_candles) if broken else {}
            d = b.cycle()
            counted = f"{held} candles closed, time exit" if expected == "CLOSE" else f"{held} of {RISK.hold_candles} candles closed"
            assert d.action == expected and counted in d.reason, (opened, name, d.action, d.reason)
            assert len(f.sent_requests) == (1 if expected == "CLOSE" else 0)
    # (c) Friday, the last hour before the close: the weekend exit does not need the candles.
    world3, fake3, bot3 = live_demo(Path(folder) / "friday", f"{FRIDAY} 22:00:10")
    fake3.positions = [position(world3, f"{FRIDAY} 20:00:05")]
    fake3.fail_after = dict(no_candles)
    d = bot3.cycle()
    assert d.action == "CLOSE" and fake3.positions == [] and "weekend exit" in d.reason, d
    assert fake3.sent_requests[0]["comment"] == "goldbot weekend exit"
    # (d) No position: as before - an MT5 problem, no trading, nothing checked or sent.
    world4, fake4, bot4 = live_demo(Path(folder) / "flat")
    fake4.fail_after = dict(no_candles)
    d = bot4.cycle()
    assert d.action == "SKIP" and not d.final and "MT5 problem" in d.reason and "copy_rates_from_pos" in d.reason, d
    assert fake4.sent_requests == [] and fake4.calls["order_check"] == 0
    # (e) A dry run rehearses the same exit and sends nothing.
    world5, fake5, bot5 = start(Path(folder) / "dry")
    fake5.positions = [position(world5, DUE)]
    fake5.fail_after = dict(no_candles)
    d = bot5.cycle()
    assert d.action == "CLOSE" and d.details["statuses"] == ["DRY_RUN"] and len(fake5.positions) == 1, d

    # (f) The nightly break. No candle opens in server hours 23 and 0 (the evidence, from the candle file),
    #     so the clock must not count them: a trade opened at 21:10 has candles 21, 22, 01, 02.
    assert botmod.NIGHT_BREAK_HOURS == (23, 0)
    recent = RAW[RAW["time"] >= "2026-04-06"]
    per_hour = Counter(recent["time"].dt.hour)
    assert per_hour[23] == 0 and per_hour[0] == 5 and min(per_hour[hour] for hour in range(1, 23)) >= 182, per_hour
    count = lambda start, end: botmod.open_market_hours(pd.Timestamp(start), pd.Timestamp(end))
    assert count("2026-12-22 21:00", "2026-12-23 01:00") == 2 and count("2026-12-22 21:00", "2026-12-23 03:00") == 4
    assert count("2026-12-23 09:00", "2026-12-23 13:00") == 4 and count("2026-12-23 09:00", "2026-12-23 09:00") == 0
    assert count("2026-12-18 20:00", "2026-12-21 02:00") == 4            # Friday 20, 21, 22 and Monday 01: no weekend hours
    for moment, expected, text in (("2026-12-23 01:20:00", "HOLD", "2 of 4 candles closed"),
                                   ("2026-12-23 02:00:10", "HOLD", "3 of 4 candles closed"),
                                   ("2026-12-23 03:00:10", "CLOSE", "4 candles closed, time exit")):
        for name, broken in (("clock", True), ("candles", False)):       # both ways of counting must agree
            w, f, b = live_demo(Path(folder) / f"night_{name}_{moment[11:13]}{moment[14:16]}", moment)
            f.positions = [position(w, "2026-12-22 21:10:00")]
            f.fail_after = dict(no_candles) if broken else {}
            d = b.cycle()
            assert d.action == expected and text in d.reason, (moment, name, d.action, d.reason)
            assert len(f.sent_requests) == (1 if expected == "CLOSE" else 0)

    # (g) One failed read is asked again before the clock is used: the candles decide, as usual.
    world7, fake7, bot7 = live_demo(Path(folder) / "once")
    fake7.positions = [position(world7, "2026-12-23 10:00:00")]
    real_rates, asked = fake7.copy_rates_from_pos, []
    fake7.copy_rates_from_pos = lambda *args: (asked.append(1), None if len(asked) == 1 else real_rates(*args))[1]
    d = bot7.cycle()
    assert d.action == "HOLD" and d.final and "3 of 4 candles closed" in d.reason and "could not be read" not in d.reason, d
    assert len(asked) == 2 and world7.sleeps == [bot7.cfg.history_retry_seconds]
    assert "The candles could not be read" in log_text(world7) and "Retry 1 of 3" in log_text(world7)
    assert "ERROR The candles could not be read" not in log_text(world7)

    # (h) An EMPTY candle answer is the same as none.
    world8, fake8, bot8 = live_demo(Path(folder) / "empty")
    fake8.positions = [position(world8, DUE)]
    fake8.copy_rates_from_pos = lambda *args: ALL_RATES[:0]
    d = bot8.cycle()
    assert d.action == "CLOSE" and fake8.positions == [] and "returned no candles" in d.reason, d

    # (i) The history can be READ but is behind the ticks (the real terminal did this for a moment in
    #     Part 8): its candles would say "2 of 4" for as long as it stays behind. A tick of this hour
    #     proves the market is open, so the clock counts and the exit is sent.
    world9, fake9, bot9 = live_demo(Path(folder) / "behind")
    fake9.positions = [position(world9, DUE)]
    fake9.stale_history_calls = 99                                       # every answer ends 3 candles early
    d = bot9.cycle()
    assert d.action == "CLOSE" and fake9.positions == [] and not d.final, d
    assert "the candle history is behind the ticks" in d.reason and "4 candles closed, time exit is due" in d.reason, d.reason
    assert "ERROR The candle history is behind the ticks (newest candle 2026-12-23 10:00:00" in log_text(world9)
    # ... but when the last tick is from an earlier hour the market may simply be closed: the candles count.
    world10, fake10, bot10 = live_demo(Path(folder) / "closed")
    fake10.positions = [position(world10, DUE)]
    fake10.stale_history_calls = 99
    fake10.tick_time = pd.Timestamp("2026-12-23 12:50:00")
    d = bot10.cycle()
    assert d.action == "HOLD" and "2 of 4 candles closed" in d.reason and fake10.sent_requests == [], d
    # ... and with no position a history that is behind is "stale data", as before: nothing is checked or sent.
    world11, fake11, bot11 = live_demo(Path(folder) / "behind_flat")
    fake11.stale_history_calls = 99
    d = bot11.cycle()
    assert d.action == "SKIP" and "stale data" in d.reason and fake11.calls["order_check"] == 0, d


def test_h04_failed_reconciliation_blocks_entries_not_exits(folder):
    """An error inside the reconciliation: exits are still managed, new entries are not opened."""
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    # (a) A position past its exit time, and the reconciliation (the adoption) fails: closed all the same.
    world, fake, bot = live_demo(folder)
    fake.positions = [position(world, DUE)]
    fake.history_deals_get = boom
    d = bot.cycle()
    assert d.action == "CLOSE" and d.final and fake.positions == [] and d.details["statuses"] == ["FILLED"], d
    assert "ERROR The reconciliation of the database with MT5 failed" in log_text(world)
    assert "RuntimeError: boom" in log_text(world)                       # the traceback is in the log
    # (b) No position, and the reconciliation fails: no new entry, nothing checked or sent; said in the decision.
    world2, fake2, bot2 = live_demo(Path(folder) / "flat")
    assert bot2.cycle().reason == "FILLED"
    world2.set_time("2026-12-23 13:40:00")
    fake2.hit_stop(fake2.positions[0])
    world2.set_time("2026-12-23 14:00:10")
    fake2.history_deals_get = boom
    checks = fake2.calls["order_check"]
    d = bot2.cycle()
    assert d.action == "SKIP" and not d.final, d
    assert d.reason.startswith(f"{NO_ENTRY}the reconciliation of the database with MT5 failed (RuntimeError: boom)"), d.reason
    assert len(fake2.sent_requests) == 1 and fake2.calls["order_check"] == checks
    del fake2.history_deals_get                                          # it works again: recorded, and trading goes on
    d = bot2.cycle()
    assert d.action.startswith("OPEN") and len(rows(bot2, "fills", "note LIKE 'exit recorded from history%'")) == 1, d
    # (d) see below. (c) Closing deals that carry no volume do not break the recording (it was a division by zero).
    world3, fake3, bot3 = live_demo(Path(folder) / "zero_volume")
    assert bot3.cycle().reason == "FILLED"
    world3.set_time("2026-12-23 13:40:00")
    fake3.hit_stop(fake3.positions[0])
    fake3.deals[-1].volume = 0.0
    world3.set_time("2026-12-23 14:00:10")
    bot3.cycle()
    recorded = rows(bot3, "fills", "note LIKE 'exit recorded from history%'")
    assert len(recorded) == 1 and recorded[0]["fill_price"] == fake3.deals[1].price and recorded[0]["volume_filled"] == 0.0
    assert "The reconciliation of the database with MT5 failed" not in log_text(world3)
    # (d) The database cannot be written (locked by another program, disk full). No exit can be sent then:
    #     every send is recorded first. But the bot must survive it - cycle() never raises - and try again.
    world4, fake4, bot4 = live_demo(Path(folder) / "locked")
    fake4.positions = [position(world4, DUE)]

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    bot4.store.set = bot4.store.add_decision_without_candle = locked
    d = bot4.cycle()                                                     # it raised out of its own error handler before
    assert d.action == "SKIP" and not d.final and "unexpected error" in d.reason and "database is locked" in d.reason, d
    assert fake4.sent_requests == [] and fake4.calls["order_check"] == 0 and len(fake4.positions) == 1
    assert "ERROR The skip could not be written to the database" in log_text(world4)
    assert bot4.failures == 1 and bot4.next_retry_seconds() == 5
    del bot4.store.set, bot4.store.add_decision_without_candle           # the lock is gone
    d = bot4.cycle()
    assert d.action == "CLOSE" and d.final and fake4.positions == [], d
    # The bot waits 30 s for a lock before it gives up (the default is 5).
    assert "timeout=30" in Path(botmod.__file__).read_text(encoding="utf-8").split("class Store:")[1].split("def close")[0]
    # (e) The history cannot be read while a position is adopted: adopted from the position alone.
    world5, fake5, bot5 = live_demo(Path(folder) / "no_history")
    fake5.positions = [position(world5, "2026-12-23 12:00:05", ticket=321)]
    fake5.fail_after = {"history_deals_get": 0}
    assert bot5.cycle().action == "HOLD"
    fill = rows(bot5, "fills")[0]
    assert fill["note"] == ADOPTED and fill["position_ticket"] == 321 and fill["deal_ticket"] is None
    assert "The reconciliation of the database with MT5 failed" not in log_text(world5)


def test_h05_no_answer_is_not_called_rejected(folder):
    """A send the terminal did not answer: the result is unknown. NO_ANSWER, no retry, and a
    position it did open is adopted and tied to that order."""
    # (a) The entry was executed, but no answer came back.
    world, fake, bot = live_demo(folder)

    def executed_but_no_answer(request):
        fake._fill(request, answer(FakeMT5.TRADE_RETCODE_DONE, slip=0.04)(request))
        return None

    fake.send_queue = [executed_but_no_answer]
    d = bot.cycle()
    assert d.action.startswith("OPEN") and d.reason == "NO_ANSWER" and d.final, d
    assert len(fake.sent_requests) == 1 and len(fake.positions) == 1 and rows(bot, "fills") == []
    order = rows(bot, "orders")[0]
    assert order["status"] == "NO_ANSWER" and order["sent"] == 1 and order["send_retcode"] is None
    text = log_text(world)
    assert "ERROR NO ANSWER - the terminal gave no answer to the send, THE RESULT IS UNKNOWN" in text
    assert "REJECTED" not in text
    d = bot.cycle()                                                      # the next attempt: the position is adopted
    assert d.action == "SKIP" and "duplicate candle" in d.reason and len(fake.sent_requests) == 1, d
    fill = rows(bot, "fills")[0]
    decision = rows(bot, "decisions", "candle_time IS NOT NULL")[0]
    assert fill["note"] == ADOPTED and fill["order_id"] == order["id"] and fill["decision_id"] == decision["id"]
    assert abs(abs(fill["slippage_points"]) - 4.0) < 1e-6 and rows(bot, "orders")[0]["status"] == "ADOPTED"
    assert decision["action"] in ("OPEN_LONG", "OPEN_SHORT") and decision["stop_distance_usd"] > 0
    # (b) The entry never reached the server: no position, no second try on this candle, the row stays NO_ANSWER.
    world2, fake2, bot2 = live_demo(Path(folder) / "lost")
    fake2.send_queue = [None]
    d = bot2.cycle()
    assert d.reason == "NO_ANSWER" and fake2.positions == [] and len(fake2.sent_requests) == 1, d
    d = bot2.cycle()
    assert d.action == "SKIP" and "duplicate candle" in d.reason and len(fake2.sent_requests) == 1, d
    assert [o["status"] for o in rows(bot2, "orders")] == ["NO_ANSWER"] and rows(bot2, "fills") == []
    # (c) An exit without an answer that was NOT executed: tried again on the next attempt.
    world3, fake3, bot3 = live_demo(Path(folder) / "close_lost")
    fake3.positions = [position(world3, DUE)]
    fake3.send_queue = [None]
    d = bot3.cycle()
    assert d.action == "CLOSE" and not d.final and d.details["statuses"] == ["NO_ANSWER"] and len(fake3.positions) == 1, d
    d = bot3.cycle()
    assert d.action == "CLOSE" and d.final and fake3.positions == [] and len(fake3.sent_requests) == 2, d
    # (d) An exit without an answer that WAS executed: no second close; the exit is recorded from the history.
    world4, fake4, bot4 = live_demo(Path(folder) / "close_done")
    ours4 = position(world4, DUE)
    fake4.positions = [ours4]

    def closed_but_no_answer(request):
        fake4._fill(request, answer(FakeMT5.TRADE_RETCODE_DONE)(request))
        return None

    fake4.send_queue = [closed_but_no_answer]
    d = bot4.cycle()
    assert d.action == "CLOSE" and not d.final and d.details["statuses"] == ["NO_ANSWER"] and fake4.positions == [], d
    d = bot4.cycle()
    assert d.action == "SKIP" and d.final and "duplicate candle" in d.reason, d      # no entry on the candle of that exit
    assert len(fake4.sent_requests) == 1 and "position" in fake4.sent_requests[0]
    recorded = rows(bot4, "fills", "purpose = 'CLOSE'")
    assert len(recorded) == 1 and recorded[0]["note"].startswith(FROM_HISTORY + ": closed by a program"), recorded
    assert ours4.ticket not in open_tickets(bot4)


def test_h06_decision_cut_off_after_its_fill_is_completed(folder):
    """The bot stops between writing a fill and finishing the decision row: the row is completed
    at the next start, and review_demo.py can read the trade."""
    world, fake, bot = live_demo(folder)
    bot.store.finish_decision = dies_here                                # the last write of an entry cycle
    crashes(bot)
    assert [(f["purpose"], f["confirmed"]) for f in rows(bot, "fills")] == [("OPEN", 1)]
    assert [r["action"] for r in rows(bot, "decisions")] == ["PENDING"]
    request = fake.sent_requests[0]
    buying = request["type"] == FakeMT5.ORDER_TYPE_BUY
    world.set_time("2026-12-23 13:20:00")
    restarted = live_bot(world, fake)
    d = restarted.cycle()
    assert d.action == "SKIP" and "duplicate candle" in d.reason and len(fake.sent_requests) == 1, d
    decision = rows(restarted, "decisions", "candle_time IS NOT NULL")[0]
    assert decision["action"] == ("OPEN_LONG" if buying else "OPEN_SHORT") and decision["direction"] == (1 if buying else -1)
    assert decision["reason"].startswith("completed after a restart") and decision["order_status"] == "FILLED"
    assert decision["lots"] == 0.01 and abs(decision["stop_distance_usd"] - abs(request["price"] - request["sl"])) < 1e-9
    assert log_text(world).count("was still PENDING although its entry fill is recorded") == 1
    assert len(rows(restarted, "fills")) == 1                            # nothing was adopted: the fill was there
    restarted.cycle()
    assert log_text(world).count("was still PENDING although its entry fill is recorded") == 1    # completed once
    for hour in (14, 15, 16):
        world.set_time(f"2026-12-23 {hour}:00:10")
        assert restarted.cycle().action == "HOLD"
    world.set_time("2026-12-23 17:00:10")
    assert restarted.cycle().action == "CLOSE" and fake.positions == []
    import review_demo
    world.set_time("2026-12-23 17:30:00")
    result = review_demo.run(fake, db_file=world.folder / "bot.db", out_file=world.folder / "review.csv",
                             say=lambda line: None, clock=world.clock)      # it raised an error before this fix
    assert result["trades"] == 1 and list(result["table"]["candle"]) == ["2026-12-23 12:00:00"]

    # The adoption writes the decision BEFORE the fill: a stop between the two writes leaves no
    # "fill recorded, decision unfinished" state, and the next start still adopts the position once.
    world2, fake2, bot2 = live_demo(Path(folder) / "adoption")

    def accepted_then_the_bot_dies(request):
        fake2._fill(request, answer(FakeMT5.TRADE_RETCODE_DONE)(request))
        raise Crash("the bot dies before it reads the answer")

    fake2.send_queue = [accepted_then_the_bot_dies]
    crashes(bot2)
    world2.set_time("2026-12-23 13:20:00")
    second = live_bot(world2, fake2)
    second.store.add_fill = dies_here                                    # ... and dies again, in the middle of the adoption
    crashes(second)
    assert rows(second, "fills") == []
    assert rows(second, "decisions", "candle_time IS NOT NULL")[0]["action"] in ("OPEN_LONG", "OPEN_SHORT")
    third = live_bot(world2, fake2)
    third.cycle()
    fills = rows(third, "fills")
    order, decision = rows(third, "orders")[0], rows(third, "decisions", "candle_time IS NOT NULL")[0]
    assert len(fills) == 1 and fills[0]["note"] == ADOPTED
    assert fills[0]["order_id"] == order["id"] and fills[0]["decision_id"] == decision["id"] and order["status"] == "ADOPTED"
    assert decision["order_status"] == "ADOPTED" and decision["stop_distance_usd"] > 0 and decision["direction"] in (1, -1)
    assert third.store.unfinished_entry_decisions() == []


def test_h07_day_state_is_written_in_a_safe_order(folder):
    """The three values of the day state are separate writes. "day" is written last, so a stop
    in between cannot leave yesterday's start-of-day equity or first-look time in use."""
    def dies_at(bot, key):
        real = bot.store.set

        def set_or_die(name, value):
            if name == key:
                raise Crash(f"the bot dies before it writes {key}")
            real(name, value)
        bot.store.set = set_or_die

    world, fake, bot = live_demo(folder)
    fake.equity = 100_000.0
    assert bot.cycle().reason == "FILLED"                                # Wednesday the 23rd
    assert bot.store.get("day") == "2026-12-23" and bot.store.get("day_start_equity") == 100_000.0
    first_look = bot.store.get("day_start_time")
    for key in ("day_start_equity", "day_start_time", "day"):
        w, f, b = live_demo(Path(folder) / key)
        f.equity = 100_000.0
        b.cycle()
        w.set_time("2026-12-24 05:00:10")                                # the next server day, equity is different
        f.equity = 99_000.0
        again = live_bot(w, f)
        dies_at(again, key)
        crashes(again)
        assert again.store.get("day") == "2026-12-23", key               # the old day is still named ...
        w.set_time("2026-12-24 05:00:40")
        after = live_bot(w, f)
        after.cycle()                                                    # ... so the next start writes all three again
        assert after.store.get("day") == "2026-12-24" and after.store.get("day_start_equity") == 99_000.0, key
        assert after.store.get("day_start_time") == "2026-12-24 05:00:40", key
    assert first_look == "2026-12-23 13:00:10"
    # The order of the writes itself, in a normal run.
    world2, fake2, bot2 = start(Path(folder) / "order")
    written = []
    real = bot2.store.set
    bot2.store.set = lambda name, value: (written.append(name), real(name, value))[1]
    bot2.cycle()
    assert [name for name in written if name.startswith("day")] == ["day_start_equity", "day_start_time", "day"], written


def test_h08_only_one_live_copy(folder):
    """Two live copies on one database would decide and record things twice. An operating-system
    lock allows one; it is gone when the process ends, however it ends."""
    import inspect
    import subprocess
    lock = Path(folder) / "data" / "bot.lock"
    first = botmod.claim_single_live_copy(lock)
    assert first is not None and lock.exists()
    assert botmod.claim_single_live_copy(lock) is None                   # taken
    assert botmod.claim_single_live_copy(lock) is None                   # ... and asking does not break the holder's lock
    first.close()
    second = botmod.claim_single_live_copy(lock)                         # released: free again
    assert second is not None
    second.close()
    # Another PROCESS holds it; then that process is killed (as a crash or a closed window would):
    # the lock is gone with it. (The child imports bot.py as a module; it starts no bot and no MT5.)
    import signal
    import time
    code = ("import os, sys; sys.path.insert(0, sys.argv[1]); import bot; "
            "held = bot.claim_single_live_copy(sys.argv[2]); "
            "print('HELD' if held is not None else 'REFUSED', 'MetaTrader5' in sys.modules, os.getpid(), flush=True); "
            "sys.stdin.read()")
    child = subprocess.Popen([sys.executable, "-c", code, str(PROJECT_DIR), str(lock)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, cwd=str(folder))
    try:
        said = child.stdout.readline().split()
        assert said[:2] == ["HELD", "False"], said
        assert botmod.claim_single_live_copy(lock) is None
        # Kill the Python process itself. (In a venv, python.exe can be a small launcher that
        # starts the real interpreter: the process id the child printed is the real one.)
        os.kill(int(said[2]), signal.SIGTERM)                            # on Windows: the process is ended at once
    finally:
        child.kill()
        child.wait(timeout=30)
        child.stdout.close()
        child.stdin.close()
    third = None
    for _ in range(100):                                                 # Windows frees the lock as the process goes; allow it 10 s
        third = botmod.claim_single_live_copy(lock)
        if third is not None:
            break
        time.sleep(0.1)
    assert third is not None, "the lock of a killed process was left behind"
    third.close()
    # main() asks for the lock in live mode only, before the MT5 package is loaded and before the Bot is made.
    source = inspect.getsource(botmod.main)
    asked, loaded, made = (source.index(text) for text in ("claim_single_live_copy(", "import MetaTrader5", "Bot(mt5"))
    assert asked < loaded < made
    assert "if cfg.live_demo and not cfg.dry_run:" in source and "raise SystemExit(\"STOP: the lock for the live bot could not be taken" in source
    assert SEND not in inspect.getsource(botmod.claim_single_live_copy)


def test_h09_pc_clock_behind_the_exit_is_still_managed(folder):
    """The PC clock is more than 60 s behind the server: no new entry (as before), but a position
    of ours still gets its exit, by the server's own clock (the time of the last tick)."""
    # (a) A position past its exit time.
    world, fake, bot = live_demo(folder)                                 # the PC says 13:00:10 ...
    fake.positions = [position(world, DUE)]
    fake.tick_time = world.server_now + pd.Timedelta(minutes=5)          # ... the server is at 13:05:10
    d = bot.cycle()
    assert d.action == "CLOSE" and d.final and fake.positions == [] and d.details["statuses"] == ["FILLED"], d
    text = log_text(world)
    assert "ERROR clock mismatch: the last tick (2026-12-23 13:05:10) is 300 s ahead" in text
    assert "its exit is still managed, by the server's own clock" in text
    d = bot.cycle()                                                      # flat: the mismatch stops everything else, as before
    assert d.action == "SKIP" and not d.final and "clock mismatch" in d.reason and len(fake.sent_requests) == 1, d
    # (b) Friday: the PC says 21:58, the server is at 22:03 - the last hour before the close has begun.
    world2, fake2, bot2 = live_demo(Path(folder) / "friday", f"{FRIDAY} 21:58:00")
    fake2.positions = [position(world2, f"{FRIDAY} 20:00:05")]
    fake2.tick_time = pd.Timestamp(f"{FRIDAY} 22:03:00")
    d = bot2.cycle()
    assert d.action == "CLOSE" and fake2.positions == [] and "weekend exit" in d.reason, d
    assert fake2.sent_requests[0]["comment"] == "goldbot weekend exit"
    # (c) Not yet due: held, nothing sent; and no entry is opened under a clock mismatch.
    world3, fake3, bot3 = live_demo(Path(folder) / "hold")
    fake3.positions = [position(world3, "2026-12-23 12:00:05")]
    fake3.tick_time = world3.server_now + pd.Timedelta(minutes=5)
    d = bot3.cycle()
    assert d.action == "HOLD" and fake3.sent_requests == [] and fake3.calls["order_check"] == 0, d
    world4, fake4, bot4 = live_demo(Path(folder) / "flat")
    fake4.tick_time = world4.server_now + pd.Timedelta(minutes=5)
    d = bot4.cycle()
    assert d.action == "SKIP" and "clock mismatch" in d.reason and fake4.calls["order_check"] == 0, d


# =====================================================================================================
# GROUP 7 - the --strategy option: a chart pattern gives the direction, nothing else changes
# =====================================================================================================
def with_signal(value, seen=None):
    """Replace patterns.signal (in memory) by a function that answers `value` and notes what it was asked."""
    def fake_signal(candles, name):
        if seen is not None:
            seen.append((name, candles["time"].iloc[-1], len(candles)))
        if isinstance(value, Exception):
            raise value
        return value
    return fake_signal


def test_i01_a_pattern_gives_the_direction_only(folder):
    real_signal = botmod.patterns.signal
    try:
        # (a) The default is the model: the patterns are not even asked.
        botmod.patterns.signal = with_signal(AssertionError("the pattern was asked although the strategy is the model"))
        world, fake, bot = live_demo(Path(folder) / "model")
        assert bot.cfg.strategy == "model" and BotConfig().strategy == "model"
        assert bot.cycle().reason == "FILLED"

        # (b) A pattern says BUY, then SELL: that is the direction, whatever the model says.
        for value, action, kind in ((1, "OPEN_LONG", FakeMT5.ORDER_TYPE_BUY), (-1, "OPEN_SHORT", FakeMT5.ORDER_TYPE_SELL)):
            seen = []
            botmod.patterns.signal = with_signal(value, seen)
            world, fake, bot = live_demo(Path(folder) / action, strategy="sma_20_50_cross")
            d = bot.cycle()
            assert d.action == action and d.reason == "FILLED" and d.final, d
            request = fake.sent_requests[0]
            assert request["type"] == kind and request["volume"] == 0.01 and request["magic"] == MAGIC
            assert (request["price"] - request["sl"]) * value > 0                 # the stop loss is on the losing side
            row = rows(bot, "decisions")[-1]
            assert row["direction"] == value and row["candle_time"] == "2026-12-23 12:00:00"
            # It was asked once, by name, with CLOSED candles only: the newest is the decided candle.
            assert seen == [("sma_20_50_cross", pd.Timestamp("2026-12-23 12:00:00"), seen[0][2])] and seen[0][2] >= 200, seen
            assert "Strategy sma_20_50_cross" in log_text(world) and "NO PROVEN EDGE" in log_text(world)
            # The exit is the bot's own: after 4 candles.
            world.set_time("2026-12-23 17:00:10")
            assert bot.cycle().action == "CLOSE" and fake.positions == []

        # (c) No signal: NO_TRADE, nothing checked, nothing sent, and the candle is used up.
        botmod.patterns.signal = with_signal(0)
        world, fake, bot = live_demo(Path(folder) / "none", strategy="fibonacci_61.8")
        d = bot.cycle()
        assert d.action == "NO_TRADE" and d.final and d.reason == "no fibonacci_61.8 signal on this candle", d
        assert fake.sent_requests == [] and fake.calls["order_check"] == 0 and fake.positions == []
        again = bot.cycle()
        assert again.action == "SKIP" and "duplicate candle" in again.reason, again
        assert rows(bot, "orders") == []

        # (d) A dry run with a pattern sends nothing (the fake's send function is a trap here).
        botmod.patterns.signal = with_signal(1)
        world, fake, bot = start(Path(folder) / "dry", strategy="sma_20_50_cross")
        d = bot.cycle()
        assert d.action == "OPEN_LONG" and d.reason == "dry run: order checked, NOT sent" and fake.sent_requests == []

        # (e) The gates and rules are not touched by a pattern: STOP file, blocked hour.
        world, fake, bot = live_demo(Path(folder) / "stop", strategy="sma_20_50_cross")
        world.stop_file.write_text("")
        d = bot.cycle()
        assert d.action == "SKIP" and "STOP file found" in d.reason and fake.sent_requests == [], d
        world, fake, bot = live_demo(Path(folder) / "night", server_time="2026-12-23 23:00:10", strategy="sma_20_50_cross")
        d = bot.cycle()
        assert d.action in ("NO_TRADE", "SKIP") and fake.sent_requests == [], d

        # (f) A pattern that fails does not trade: the cycle is skipped, nothing is sent.
        botmod.patterns.signal = with_signal(RuntimeError("pattern failed"))
        world, fake, bot = live_demo(Path(folder) / "fails", strategy="sma_20_50_cross")
        d = bot.cycle()
        assert d.action == "SKIP" and not d.final and "pattern failed" in d.reason and fake.sent_requests == [], d
    finally:
        botmod.patterns.signal = real_signal

    # (g) An unknown name is refused when the bot is built.
    world = World(Path(folder) / "unknown", WEDNESDAY_13)
    try:
        make_bot(world, FakeMT5(world), strategy="head_and_shoulders")
    except ValueError as error:
        assert "unknown strategy" in str(error)
    else:
        raise AssertionError("an unknown strategy was accepted")
    # (h) main() offers the option and passes it on (read as text: main() is never run here).
    source = Path(botmod.__file__).read_text(encoding="utf-8").split("def main():")[1]
    assert '"--strategy", default="model", choices=("model",) + patterns.NAMES' in source
    assert "strategy=args.strategy" in source


def test_i02_pattern_signals_use_the_past_only(folder):
    """patterns.signal() is the back-tested code, and what it says for a candle never depends on later candles."""
    import experiment_patterns
    import patterns
    rng = np.random.default_rng(7)
    n = 4000
    close = 2000 + np.cumsum(rng.normal(0, 3, n))
    open_ = np.concatenate([[2000.0], close[:-1]])
    high = np.maximum(open_, close) + rng.uniform(0, 3, n)
    low = np.minimum(open_, close) - rng.uniform(0, 3, n)
    candles = pd.DataFrame({"time": pd.date_range("2026-01-05", periods=n, freq="h"), "open": open_, "high": high,
                            "low": low, "close": close, "tick_volume": 100})
    # The nine chart patterns and the three Fair Value Gap rules, each from the file that back-tested it.
    assert set(experiment_patterns.STRATEGIES) < set(patterns.NAMES) and len(patterns.NAMES) == 12
    assert {"fvg_retest_with_trend", "fvg_retest_any_trend", "fvg_momentum"} < set(patterns.NAMES)
    for name in patterns.NAMES:
        full = patterns.STRATEGIES[name](experiment_patterns.indicators(candles.copy()))[0]
        assert set(np.unique(full)) <= {-1, 0, 1}
        assert (full == 1).any() and (full == -1).any(), f"{name}: the test data shows no signal on one side"
        buys, sells = np.flatnonzero(full == 1), np.flatnonzero(full == -1)
        checked = sorted({int(buys[-1]), int(sells[-1]), int(buys[len(buys) // 2]), int(sells[len(sells) // 2]), 700, 900, n - 1})
        for last in checked:
            # Only the candles up to `last` are given: the answer is the one of the full series.
            assert patterns.signal(candles.iloc[:last + 1], name) == full[last], (name, last)
    try:
        patterns.signal(candles, "model")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown pattern name was accepted")
    before = candles.copy()
    patterns.signal(candles, "fibonacci_50.0")
    assert candles.equals(before)                                     # the bot's candles are not changed



def test_i03_take_profit_and_fixed_stop(folder):
    """--tp-r puts a take profit on the server with every entry; --sl-usd fixes the stop distance."""
    # (a) The default of BotConfig is the old behaviour: no take profit in the request.
    assert BotConfig().take_profit_r == 0.0 and BotConfig().stop_usd == 0.0
    world, fake, bot = live_demo(Path(folder) / "none")
    assert bot.cycle().reason == "FILLED" and "tp" not in fake.sent_requests[0]

    # (b) Take profit at 2 x the stop distance, on the winning side, in the SAME request as the stop loss.
    world, fake, bot = live_demo(Path(folder) / "two", take_profit_r=2.0)
    d = bot.cycle()
    assert d.reason == "FILLED", d
    request = fake.sent_requests[0]
    side = 1 if request["type"] == FakeMT5.ORDER_TYPE_BUY else -1
    stop_distance = (request["price"] - request["sl"]) * side
    profit_distance = (request["tp"] - request["price"]) * side
    assert stop_distance > 0 and abs(profit_distance - 2 * stop_distance) < 0.011, (stop_distance, profit_distance)
    assert abs(d.details["take_profit_usd"] - 2 * rows(bot, "decisions")[-1]["stop_distance_usd"]) < 1e-9
    assert "Take profit" in log_text(world) and "take profit" in log_text(world)
    # The time exit is still there: a position that reached neither level is closed after 4 candles.
    world.set_time("2026-12-23 17:00:10")
    assert bot.cycle().action == "CLOSE" and fake.positions == []
    assert "tp" not in fake.sent_requests[-1] and "sl" not in fake.sent_requests[-1]         # a close carries neither

    # (c) A fixed stop of 8 USD, take profit 1.5 x: 8.00 and 12.00 from the entry.
    world, fake, bot = live_demo(Path(folder) / "fixed", take_profit_r=1.5, stop_usd=8.0)
    assert bot.cycle().reason == "FILLED"
    request = fake.sent_requests[0]
    side = 1 if request["type"] == FakeMT5.ORDER_TYPE_BUY else -1
    assert abs((request["price"] - request["sl"]) * side - 8.0) < 0.011
    assert abs((request["tp"] - request["price"]) * side - 12.0) < 0.011
    assert rows(bot, "decisions")[-1]["stop_distance_usd"] == 8.0
    # ... and in a dry run nothing is sent (the trap), the request is only checked.
    world, fake, bot = start(Path(folder) / "dry", take_profit_r=2.0, stop_usd=8.0)
    assert bot.cycle().reason == "dry run: order checked, NOT sent" and "tp" in fake.check_requests[0] and fake.sent_requests == []

    # (d) A retry at a fresh price keeps both distances.
    world, fake, bot = live_demo(Path(folder) / "fresh")
    symbol, tick = fake.symbol_info("XAUUSD"), fake.symbol_info_tick("XAUUSD")
    for side, price in ((1, tick.ask), (-1, tick.bid)):
        old = bot._entry_request(side, 0.01, price - 1.37, 20.0, symbol, world.server_now, 35.0)   # an older price
        new = bot._with_fresh_price(old)
        assert new["price"] == price and abs((new["price"] - new["sl"]) * side - 20.0) < 0.011
        assert abs((new["tp"] - new["price"]) * side - 35.0) < 0.011, new

    # (e) A take profit on the wrong side of the price is refused; nothing is sent.
    for side in (1, -1):
        price = tick.ask if side == 1 else tick.bid
        bad = bot._entry_request(side, 0.01, price, 20.0, symbol, world.server_now, 35.0)
        bad["tp"] = round(price - side * 5.0, 2)
        decision_id = bot.store.add_decision_without_candle(world.server_now, None, "PENDING", "test", bot.mode)
        outcome = bot.place_order(bad, decision_id)
        assert outcome.status == "REFUSED_BAD_TAKE_PROFIT" and fake.sent_requests == [], outcome

    # (f) Settings that make no sense are refused when the bot is built.
    for wrong in (dict(take_profit_r=-1.0), dict(take_profit_r=50.0), dict(stop_usd=-5.0), dict(stop_usd=5000.0)):
        world = World(Path(folder) / f"wrong{len(BOTS)}", WEDNESDAY_13)
        try:
            make_bot(world, FakeMT5(world), **wrong)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted: {wrong}")
    # (g) main() offers both options, take profit 2 : 1 by default, and passes them on (read as text).
    source = Path(botmod.__file__).read_text(encoding="utf-8").split("def main():")[1]
    assert '"--tp-r", type=float, default=2.0' in source and '"--sl-usd", type=float, default=0.0' in source
    assert "take_profit_r=args.tp_r" in source and "stop_usd=args.sl_usd" in source


# ----------------------------------------------------------------------------------------------
# GROUP 8 - the --hold-candles and --sl-atr options: how long a trade is held, and an ATR stop
# ----------------------------------------------------------------------------------------------
def test_j01_hold_candles_and_atr_stop(folder):
    """--hold-candles sets the time exit (0 = none: take profit, stop loss or weekend exit only);
    --sl-atr sets the stop distance as a multiple of ATR(14). The defaults are the old behaviour."""
    import re
    # (a) Defaults: 4 candles, no ATR stop. A position 4 candles old is closed, exactly as before.
    assert BotConfig().hold_candles == 4 == RISK.hold_candles and BotConfig().stop_atr == 0.0
    world, fake, bot = live_demo(Path(folder) / "default", "2026-12-16 17:00:10")
    fake.positions = [position(world, "2026-12-16 13:00:05")]
    d = bot.cycle()
    assert d.action == "CLOSE" and fake.positions == [] and "4 candles closed, time exit is due" in d.reason, d

    # (b) 24 candles: the same position is held at 4 candles, and closed when exactly 24 have closed.
    world, fake, bot = live_demo(Path(folder) / "h24", "2026-12-16 17:00:10", hold_candles=24, take_profit_r=1.0)
    fake.positions = [position(world, "2026-12-16 13:00:05")]
    d = bot.cycle()
    assert d.action == "HOLD" and fake.sent_requests == [] and "4 of 24 candles closed, holding" in d.reason, d
    assert "hold 24 candles" in log_text(world)
    seen, closed_at = [4], None
    for moment in pd.date_range("2026-12-16 18:00:10", "2026-12-17 22:00:10", freq="h"):
        if moment.hour in (23, 0):
            continue                                                     # the nightly break: no cycle then
        world.set_time(str(moment))
        d = bot.cycle()
        if d.action == "CLOSE":
            closed_at = moment
            break
        assert d.action == "HOLD" and fake.sent_requests == [], (moment, d)
        seen.append(int(re.search(r"(\d+) of 24 candles closed", d.reason).group(1)))
    assert closed_at is not None and "24 candles closed, time exit is due" in d.reason, (closed_at, d.reason)
    assert max(seen) == 23 and seen == sorted(seen) and fake.positions == [], seen
    assert len(fake.sent_requests) == 1 and fake.sent_requests[0]["comment"] == "goldbot time exit"
    assert "sl" not in fake.sent_requests[0] and "tp" not in fake.sent_requests[0]

    # (c) 0 = no time exit: a position two days old is held; the weekend exit still closes it on Friday.
    world, fake, bot = live_demo(Path(folder) / "h0", "2026-12-16 17:00:10", hold_candles=0, take_profit_r=2.0)
    fake.positions = [position(world, "2026-12-14 13:00:05")]
    d = bot.cycle()
    assert d.action == "HOLD" and fake.sent_requests == [] and "no time exit" in d.reason and "holding" in d.reason, d
    assert "time exit is due" not in d.reason and "no time exit: 0" in log_text(world)
    world.set_time(f"{FRIDAY} 21:00:10")
    assert bot.cycle().action == "HOLD" and fake.sent_requests == []
    world.set_time(f"{FRIDAY} 22:00:10")
    d = bot.cycle()
    assert d.action == "CLOSE" and fake.positions == [] and "weekend exit" in d.reason, d
    assert len(fake.sent_requests) == 1 and fake.sent_requests[0]["comment"] == "goldbot weekend exit"

    # (d) The Friday entry rule follows the hold time. No time exit: no entry on a Friday at all.
    friday, thursday = pd.Timestamp(FRIDAY), pd.Timestamp("2026-12-17")
    hours = [pd.Timedelta(hours=h, seconds=10) for h in range(24)]
    assert all(botmod.held_over_weekend(friday + h, 0) for h in hours)
    assert not any(botmod.held_over_weekend(thursday + h, 0) for h in hours)
    assert all(botmod.held_over_weekend(friday + h, 24) for h in hours)
    assert not any(botmod.held_over_weekend(thursday + h, 24) for h in hours)
    assert [h for h in range(24) if botmod.held_over_weekend(friday + pd.Timedelta(hours=h), 8)] == list(range(15, 24))
    assert [h for h in range(24) if botmod.held_over_weekend(friday + pd.Timedelta(hours=h))] == [19, 20, 21, 22, 23]
    world, fake, bot = live_demo(Path(folder) / "friday0", f"{FRIDAY} 10:00:10", hold_candles=0, take_profit_r=2.0)
    d = bot.cycle()
    assert d.action == "NO_TRADE" and d.reason.startswith(WEEKEND_REASON) and "no fixed hour" in d.reason, d
    assert fake.sent_requests == [] and fake.calls["order_check"] == 0
    world, fake, bot = live_demo(Path(folder) / "friday8", f"{FRIDAY} 15:00:10", hold_candles=8, take_profit_r=2.0)
    d = bot.cycle()
    assert d.action == "NO_TRADE" and "time exit at 23:00" in d.reason and fake.sent_requests == [], d
    world, fake, bot = live_demo(Path(folder) / "friday8ok", f"{FRIDAY} 14:00:10", hold_candles=8, take_profit_r=2.0)
    assert bot.cycle().reason == "FILLED"

    # (e) --sl-atr 2 with --tp-r 1: stop and target are both 2 x ATR(14) of the closed H1 candles.
    world, fake, bot = live_demo(Path(folder) / "atr", stop_atr=2.0, take_profit_r=1.0)
    d = bot.cycle()
    assert d.reason == "FILLED", d
    known = RAW[RAW["time"] < pd.Timestamp(WEDNESDAY_13).floor("h")].tail(40)
    before = known["close"].shift(1)
    true_range = pd.concat([known["high"] - known["low"], (known["high"] - before).abs(), (known["low"] - before).abs()], axis=1).max(axis=1)
    atr = float(true_range.rolling(14).mean().iloc[-1])
    request = fake.sent_requests[0]
    side = 1 if request["type"] == FakeMT5.ORDER_TYPE_BUY else -1
    assert atr > 1 and abs((request["price"] - request["sl"]) * side - 2 * atr) < 0.011, (atr, request)
    assert abs((request["tp"] - request["price"]) * side - 2 * atr) < 0.011, (atr, request)
    assert abs(rows(bot, "decisions")[-1]["stop_distance_usd"] - 2 * atr) < 1e-6 and abs(d.details["atr_usd"] - atr) < 1e-6
    # In a dry run the same request is only checked.
    world, fake, bot = start(Path(folder) / "atr_dry", stop_atr=2.0, take_profit_r=1.0)
    assert bot.cycle().reason == "dry run: order checked, NOT sent" and fake.sent_requests == []
    assert abs((fake.check_requests[0]["price"] - fake.check_requests[0]["sl"]) * side - 2 * atr) < 0.011

    # (f) Settings that make no sense are refused when the bot is built.
    for wrong in (dict(hold_candles=0), dict(hold_candles=0, take_profit_r=0.0), dict(hold_candles=-1), dict(hold_candles=121),
                  dict(hold_candles=4.5), dict(hold_candles=True), dict(stop_atr=-1.0), dict(stop_atr=11.0),
                  dict(stop_atr=2.0, stop_usd=8.0)):
        world = World(Path(folder) / f"wrong{len(BOTS)}", WEDNESDAY_13)
        try:
            make_bot(world, FakeMT5(world), **wrong)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted: {wrong}")
    # (g) main() offers both options with the old behaviour as the default, and passes them on (read as text).
    source = Path(botmod.__file__).read_text(encoding="utf-8").split("def main():")[1]
    assert '"--sl-atr", type=float, default=0.0' in source and '"--hold-candles", type=int, default=RISK.hold_candles' in source
    assert "stop_atr=args.sl_atr" in source and "hold_candles=args.hold_candles" in source


# ----------------------------------------------------------------------------------------------
# GROUP 9 - the --breakeven-r option: the stop loss is moved to the entry price, and nothing else
# ----------------------------------------------------------------------------------------------
def set_bid(fake, bid):
    """Put the fake's bid at this price (the ask is 0.15 above it)."""
    fake.price_offset = 0.0
    fake.price_offset = round(bid - fake.symbol_info_tick("XAUUSD").bid, 2)
    assert abs(fake.symbol_info_tick("XAUUSD").bid - bid) < 0.006


def test_k01_breakeven(folder):
    """--breakeven-r X: once a trade is ahead by X times its risk, its stop loss goes to the entry price.
    Off by default. It changes the stop loss of our own position only, only to reduce the risk, through
    the same gates as every send, at most 5 times per server day."""
    SLTP, DONE, REJECT = FakeMT5.TRADE_ACTION_SLTP, FakeMT5.TRADE_RETCODE_DONE, FakeMT5.TRADE_RETCODE_REJECT
    opened = "2026-12-23 12:00:05"

    # (a) Off by default: nothing is looked at, nothing is checked, the wait is one single sleep as before.
    assert BotConfig().breakeven_r == 0.0 and botmod.MAX_STOP_MOVES_PER_DAY == 5
    world, fake, bot = live_demo(Path(folder) / "off")
    ours = position(world, opened)                                       # long, entry 3650, stop 3620: risk 30
    fake.positions = [ours]
    set_bid(fake, 3700.0)
    before = fake.calls["initialize"]
    assert bot.watch() == [] and bot.move_stop_to_breakeven(ours).status == "NOT_DUE"
    bot.sleep_and_watch(100)
    assert world.sleeps == [100] and fake.calls["initialize"] == before
    assert fake.calls["order_check"] == 0 and fake.sent_requests == [] and ours.sl == 3620.0

    # (b) On, long: not due just under 1 x the risk; due at it. One request: the stop to the entry, nothing else.
    world, fake, bot = live_demo(Path(folder) / "long", breakeven_r=1.0)
    ours = position(world, opened)
    ours.tp = 3710.0
    fake.positions = [ours]
    set_bid(fake, 3679.90)
    assert bot.watch() == [] and fake.calls["order_check"] == 0 and fake.sent_requests == [] and ours.sl == 3620.0
    set_bid(fake, 3680.05)
    outcomes = bot.watch()
    assert [o.status for o in outcomes] == ["MOVED"] and outcomes[0].confirmed, outcomes
    assert fake.sent_requests == [{"action": SLTP, "symbol": "XAUUSD", "position": ours.ticket, "sl": 3650.0,
                                   "tp": 3710.0, "magic": MAGIC}]
    assert ours.sl == 3650.0 and ours.tp == 3710.0 and ours.volume == 0.01 and fake.positions == [ours]
    order = rows(bot, "orders")[-1]
    assert (order["purpose"], order["status"], order["sent"], order["server_day"]) == ("BREAKEVEN", "MOVED", 1, "2026-12-23")
    assert "MOVED: the stop loss of position" in log_text(world) and "Break-even: when a trade is ahead by 1 x" in log_text(world)
    # Done once: the next looks change nothing, also when the price runs on or comes back.
    for bid in (3695.0, 3651.0, 3680.05):
        set_bid(fake, bid)
        assert bot.watch() == []
    assert len(fake.sent_requests) == 1 and fake.calls["order_check"] == 1
    # A restart does not move it again either: the stop is no longer on the losing side.
    assert live_bot(world, fake, breakeven_r=1.0).watch() == [] and len(fake.sent_requests) == 1
    # The time exit is untouched: the position is still closed by the cycle when its candles are over.
    world.set_time("2026-12-23 16:00:10")
    fake.price_offset = 0.0
    d = bot.cycle()
    assert d.action == "CLOSE" and fake.positions == [], d

    # (b2) --lock-r 0.3: the stop goes to the entry plus 0.3 x the risk, so a part of the profit is kept.
    world, fake, bot = live_demo(Path(folder) / "lock_long", breakeven_r=1.0, lock_r=0.3)
    ours = position(world, opened)                                       # long, entry 3650, stop 3620: risk 30
    fake.positions = [ours]
    set_bid(fake, 3679.90)
    assert bot.watch() == [] and fake.sent_requests == []
    set_bid(fake, 3680.05)
    assert [o.status for o in bot.watch()] == ["MOVED"] and ours.sl == 3659.0 and fake.sent_requests[0]["sl"] == 3659.0
    assert "plus 0.3 x the risk" in log_text(world) and bot.watch() == [] and len(fake.sent_requests) == 1
    world, fake, bot = live_demo(Path(folder) / "lock_short", breakeven_r=1.0, lock_r=0.5)
    ours = position(world, opened, kind=FakeMT5.POSITION_TYPE_SELL)
    ours.sl = 3670.0                                                      # short, entry 3650, stop 3670: risk 20
    fake.positions = [ours]
    set_bid(fake, 3629.80)                                               # ask 3629.95: ahead by 20.05
    assert [o.status for o in bot.watch()] == ["MOVED"] and ours.sl == 3640.0
    assert BotConfig().lock_r == 0.0

    # (c) On, short: the price that counts is the ask.
    world, fake, bot = live_demo(Path(folder) / "short", breakeven_r=1.5)
    ours = position(world, opened, kind=FakeMT5.POSITION_TYPE_SELL)
    ours.sl = 3670.0                                                      # short, entry 3650, stop 3670: risk 20
    fake.positions = [ours]
    set_bid(fake, 3620.00)                                               # ask 3620.15: ahead by 29.85, under 1.5 x 20
    assert bot.watch() == [] and fake.sent_requests == []
    set_bid(fake, 3619.80)                                               # ask 3619.95: ahead by 30.05
    assert [o.status for o in bot.watch()] == ["MOVED"] and ours.sl == 3650.0
    assert fake.sent_requests[0]["sl"] == 3650.0 and fake.sent_requests[0]["tp"] == 0.0

    # (d) It never widens a stop and never invents one: stop already at or beyond the entry, or no stop at all.
    world, fake, bot = live_demo(Path(folder) / "never_worse", breakeven_r=1.0)
    for stop in (3650.0, 3660.0, 0.0):
        ours = position(world, opened)
        ours.sl = stop
        fake.positions = [ours]
        set_bid(fake, 3740.0)
        assert bot.watch() == [] and bot.move_stop_to_breakeven(ours).status == "NOT_DUE" and ours.sl == stop
    # Too close for the server (minimum stop distance 50 USD, the price is 30 beyond the entry): not sent.
    ours = position(world, opened)
    fake.positions, fake.stops_level = [ours], 5000
    set_bid(fake, 3680.05)
    assert bot.watch() == [] and ours.sl == 3620.0
    assert fake.calls["order_check"] == 0 and fake.sent_requests == []

    # (e) The gates. Dry run: checked once, never sent, rehearsed only once.
    world, fake, bot = start(Path(folder) / "dry", breakeven_r=1.0)
    ours = position(world, opened)
    fake.positions = [ours]
    set_bid(fake, 3690.0)
    assert [o.status for o in bot.watch()] == ["DRY_RUN"] and bot.watch() == []
    assert fake.calls["order_check"] == 1 and fake.sent_requests == [] and ours.sl == 3620.0
    assert rows(bot, "orders")[-1]["status"] == "DRY_RUN" and rows(bot, "orders")[-1]["sent"] in (0, None)
    # DRY_RUN True in bot.py with --live-demo: still nothing is sent.
    world, fake, bot = live_demo(Path(folder) / "master_switch", breakeven_r=1.0)
    botmod.DRY_RUN = True
    ours = position(world, opened)
    fake.positions = [ours]
    set_bid(fake, 3690.0)
    assert bot.move_stop_to_breakeven(ours).status == "DRY_RUN" and fake.sent_requests == []
    botmod.DRY_RUN = False
    # Not a demo account, or another server: refused before order_check.
    for change, expected in (({"demo": False}, "REFUSED_NOT_DEMO"), ({"server": "Other-Server"}, "REFUSED_WRONG_SERVER"),
                             ({"account_mode": FakeMT5.ACCOUNT_TRADE_MODE_CONTEST}, "REFUSED_NOT_DEMO")):
        world, fake, bot = live_demo(Path(folder) / expected / next(iter(change)), breakeven_r=1.0)
        ours = position(world, opened)
        fake.positions = [ours]
        set_bid(fake, 3690.0)
        for name, value in change.items():
            setattr(fake, name, value)
        assert bot.move_stop_to_breakeven(ours).status == expected
        assert fake.calls["order_check"] == 0 and fake.sent_requests == [] and ours.sl == 3620.0
        assert rows(bot, "orders")[-1]["status"] == expected
    # Somebody else's position: the look between candles passes it by; a direct call is refused.
    world, fake, bot = live_demo(Path(folder) / "foreign", breakeven_r=1.0)
    foreign = position(world, opened, magic=123)
    fake.positions = [foreign]
    set_bid(fake, 3690.0)
    assert bot.watch() == [] and bot.move_stop_to_breakeven(foreign).status == "REFUSED_NOT_OURS"
    liar = position(world, opened, magic=MAGIC, ticket=foreign.ticket)   # says it is ours; MT5 says it is not
    assert bot.move_stop_to_breakeven(liar).status == "REFUSED_NOT_OURS"
    gone = position(world, opened, ticket=77)
    assert bot.move_stop_to_breakeven(gone).status == "ALREADY_CLOSED"
    assert fake.calls["order_check"] == 0 and fake.sent_requests == [] and foreign.sl == 3620.0
    # The STOP file blocks new entries only: the move reduces risk and goes on.
    world, fake, bot = live_demo(Path(folder) / "stop_file", breakeven_r=1.0)
    world.stop_file.write_text("", encoding="utf-8")
    ours = position(world, opened)
    fake.positions = [ours]
    set_bid(fake, 3690.0)
    assert [o.status for o in bot.watch()] == ["MOVED"] and ours.sl == 3650.0

    # (f) order_check says no: not sent. After 3 failures the bot gives up for this run (no endless repeats).
    world, fake, bot = live_demo(Path(folder) / "check_failed", breakeven_r=1.0)
    ours = position(world, opened)
    fake.positions, fake.check_retcode = [ours], 10016
    set_bid(fake, 3690.0)
    assert [bot.watch()[0].status for _ in range(3)] == ["CHECK_FAILED"] * 3 and bot.watch() == []
    assert fake.calls["order_check"] == 3 and fake.sent_requests == [] and ours.sl == 3620.0
    assert "given up until the bot is restarted" in log_text(world)

    # (g) The answer is not believed: "done" without a changed stop is UNCONFIRMED; a rejection is REJECTED.
    world, fake, bot = live_demo(Path(folder) / "answers", breakeven_r=1.0)
    ours = position(world, opened)
    fake.positions = [ours]
    set_bid(fake, 3690.0)
    fake.send_queue = [SimpleNamespace(retcode=DONE, comment="", ghost=True), SimpleNamespace(retcode=REJECT, comment="no"), None]
    assert [bot.move_stop_to_breakeven(ours).status for _ in range(3)] == ["UNCONFIRMED", "REJECTED", "NO_ANSWER"]
    assert ours.sl == 3620.0 and len(fake.sent_requests) == 3
    # (h) At most 5 stop changes are sent per server day; a restart does not reset the count; the next day does.
    fake.send_queue = [SimpleNamespace(retcode=REJECT, comment="no"), SimpleNamespace(retcode=REJECT, comment="no")]
    assert [bot.move_stop_to_breakeven(ours).status for _ in range(3)] == ["REJECTED", "REJECTED", "REFUSED_DAILY_STOP_MOVE_LIMIT"]
    assert len(fake.sent_requests) == 5 and fake.calls["order_check"] == 5
    restarted = live_bot(world, fake, breakeven_r=1.0)
    assert [o.status for o in restarted.watch()] == ["REFUSED_DAILY_STOP_MOVE_LIMIT"] and restarted.watch() == []
    assert len(fake.sent_requests) == 5 and ours.sl == 3620.0
    # The 5 stop changes count towards the 12 orders of the day, like every send.
    assert restarted.store.orders_sent_on("2026-12-23") == 5 and restarted.store.closes_sent_on("2026-12-23") == 0
    world.set_time("2026-12-24 10:00:10")
    set_bid(fake, 3690.0)
    assert [o.status for o in live_bot(world, fake, breakeven_r=1.0).watch()] == ["MOVED"] and ours.sl == 3650.0

    # (i) The wait between two cycles is cut into steps, with a look after each step except the last.
    world, fake, bot = live_demo(Path(folder) / "steps", breakeven_r=1.0)
    ours = position(world, opened)
    fake.positions = [ours]
    set_bid(fake, 3660.0)
    before = fake.calls["initialize"]
    bot.sleep_and_watch(100)
    assert world.sleeps == [30, 30, 30, 10] and fake.calls["initialize"] - before == 3 and fake.sent_requests == []
    set_bid(fake, 3690.0)
    bot.sleep_and_watch(45)
    assert world.sleeps[-2:] == [30, 15] and ours.sl == 3650.0 and len(fake.sent_requests) == 1
    # A failure while looking (MT5 gives nothing) changes nothing and does not stop the bot.
    world, fake, bot = live_demo(Path(folder) / "mt5_down", breakeven_r=1.0)
    fake.positions = [position(world, opened)]
    set_bid(fake, 3690.0)
    fake.fail_after["positions_get"] = fake.calls["positions_get"]
    assert bot.watch() == [] and fake.sent_requests == [] and "Nothing was changed" in log_text(world)

    # (j) Wrong settings are refused when the bot is made.
    for number, bad in enumerate(({"breakeven_r": -1.0}, {"breakeven_r": 21.0}, {"breakeven_r": 1.0, "watch_seconds": 1},
                                  {"lock_r": 0.3}, {"breakeven_r": 1.0, "lock_r": 1.0}, {"breakeven_r": 1.0, "lock_r": 1.5},
                                  {"breakeven_r": 1.0, "lock_r": -0.1})):
        try:
            start(Path(folder) / "bad" / str(number), **bad)
            raise RuntimeError(f"accepted {bad}")
        except ValueError:
            pass
    # (k) main() offers the option, off by default, and passes it on (read as text: main() is never run here).
    source = Path(botmod.__file__).read_text(encoding="utf-8").split("def main():")[1]
    assert '"--breakeven-r", type=float, default=0.0' in source and "breakeven_r=args.breakeven_r" in source
    assert "self.sleep_and_watch(wait)" in Path(botmod.__file__).read_text(encoding="utf-8")
    assert '"--lock-r", type=float, default=0.0' in source and "lock_r=args.lock_r" in source
    # (l) The bot asks Windows to stay awake while it runs in a loop (not for --once). The helper never raises.
    assert "if not args.once:\n            if keep_pc_awake():" in source
    assert botmod.keep_pc_awake() in (True, False)


PART8 = [
    ("terminal closed", test_01_terminal_closed),
    ("not logged in", test_02_not_logged_in),
    ("connection drops mid-cycle", test_03_connection_drops_mid_cycle),
    ("account not demo (bot must refuse)", test_04_account_not_demo_bot_refuses),
    ("wrong symbol", test_05_wrong_symbol),
    ("market closed or weekend", test_06_market_closed_or_weekend),
    ("missing candles", test_07_missing_candles),
    ("stale calendar", test_08_stale_calendar),
    ("duplicate candle", test_09_duplicate_candle),
    ("restart with a position open (dry run)", test_10_restart_with_a_position_open),
    ("restart after the exit time has passed (dry run)", test_11_restart_after_the_exit_time_has_passed),
    ("order rejected", test_12_order_rejected),
    ("requote", test_13_requote),
    ("partial fill", test_14_partial_fill),
    ("slippage: intended vs filled price stored", test_15_slippage_is_stored),
    ("spread too wide", test_16_spread_too_wide),
    ("daily limit reached", test_17_daily_limit_reached),
    ("kill switch", test_18_kill_switch),
]
PART9 = [
    ("gate closed: DRY_RUN is True", test_p01_gate_dry_run),
    ("gate closed: --live-demo flag not given", test_p02_gate_live_demo_flag),
    ("gate closed: server is not the models' server", test_p03_gate_wrong_server),
    ("gate closed: not demo (real, contest, unreadable)", test_p04_gate_not_demo),
    ("gate closed for entries: STOP file (cycle, place_order, between retries)", test_p05_stop_file),
    ("volume above 0.01 refused", test_p06_volume_above_limit),
    ("second position refused", test_p07_second_position_refused),
    ("12-per-day limit for entries (exits count, retries, restart, next day)", test_p08_twelve_orders_per_day),
    ("requote then success", test_p09_requote_then_success),
    ("requote three times", test_p10_requote_three_times),
    ("partial fill (entry and exit)", test_p11_partial_fill),
    ("reject, no money, market closed, trade disabled: no retry", test_p12_rejected_codes),
    ("close only our own magic number", test_p13_close_only_our_magic),
    ("restart with an open position (live demo on the fake)", test_p14_restart_with_open_position),
    ("restart after the exit time (live demo on the fake)", test_p15_restart_after_exit_time),
    ("code scan: the send call is in exactly three functions", test_p16_code_scan_two_functions),
]
EXTRA = [
    ("normal dry-run cycle: checked, not sent, lot cap 0.01", test_x01_normal_dry_run_cycle),
    ("live-demo round trip through cycles; what is stored", test_x02_live_demo_round_trip),
    ("order_check refuses: nothing is sent", test_x03_order_check_refuses),
    ("entry without a proper stop loss, or a malformed request: refused", test_x04_bad_entry_requests),
    ("confirmation with positions_get (unconfirmed, no stop loss)", test_x05_confirmation),
    ("start-of-day and peak equity survive a restart", test_x06_equity_state_survives_restart),
    ("hard-limit constants; the asserts stop an order if the checks fail", test_x07_hard_limits_and_asserts),
    ("a Part 8 database is upgraded, nothing lost", test_x08_old_database_is_upgraded),
    ("algo trading off, wrong server, terminal offline", test_x09_algo_trading_off_or_wrong_server),
    ("blocked hour and Friday-evening rule", test_x10_blocked_hour_and_weekend_rule),
    ("broker stops level and minimum lot", test_x11_stops_level_and_minimum_lot),
    ("candle history not updated yet: retry, then give up", test_x12_history_not_updated_yet_then_retry),
    ("clock mismatch and late start", test_x13_clock_mismatch_and_late_start),
    ("positions of others ignored; two of ours", test_x14_foreign_positions_and_two_of_ours),
    ("a failed close is tried again on the next attempt", test_x15_failed_close_is_tried_again),
    ("smoke_test_demo.py logic, on the fake MT5", test_x16_smoke_test_script_on_the_fake),
    ("review_demo.py logic, on the fake MT5", test_x17_review_script_on_the_fake),
    ("the real MetaTrader5 package was never loaded", test_x18_real_mt5_package_never_loaded),
]
FIX = [
    ("STOP present, open position past its exit time: closed, no new entry", test_f01_stop_file_exit_at_exit_time),
    ("STOP present, restart past the exit time: closed, no new entry", test_f02_stop_file_restart_past_exit_time),
    ("12-per-day limit reached with an open position: exit still happens, no new entry",
     test_f03_daily_limit_exit_still_happens),
    ("close attempts limit: at most 30 per server day (cycles, retries, restart, next day)",
     test_f04_close_attempts_limit),
    ("the other gates still block an exit (not demo, DRY_RUN, no --live-demo, wrong server)",
     test_f05_other_gates_still_block_an_exit),
    ("only a real close of our own position passes STOP and the 12", test_f06_exemption_is_for_real_exits_only),
    ("an exit while STOP is present is logged clearly and noted", test_f07_exit_under_stop_is_logged_clearly),
    ("smoke test: a STOP file during its wait no longer leaves the position open",
     test_f08_smoke_test_stop_file_during_the_wait),
]
FIX2 = [
    ("Friday entry whose exit would be too late: skipped with the reason; earlier Friday entry: allowed",
     test_g01_friday_entry_rule),
    ("open position in the last hour before the Friday close: closed", test_g02_weekend_exit_in_the_last_hour),
    ("crash after the order was accepted: position adopted on restart, exit at the right time",
     test_g03_crash_after_accepted_order_is_adopted),
    ("adoption: terminal lost after the send, unknown position, foreign position, no stop loss, dry run",
     test_g04_adoption_other_cases),
    ("stopped out while the bot was down: exit recorded from history, no second close sent, equity state",
     test_g05_stopped_out_while_the_bot_was_down),
    ("other exits recorded from history: while running, by hand, crash after the close, deal not there yet",
     test_g06_other_exits_recorded_from_history),
    ("run_bot.bat starts the bot also when a STOP file exists (the file is read, not run)",
     test_g07_run_bot_bat_starts_the_bot_with_a_stop_file),
]
FIX3 = [
    ("the candle key never holds a due exit back (dead run, failed close, dry run by hand, Friday); no entry after it",
     test_h01_candle_key_never_holds_an_exit_back),
    ("open trade in the database that MT5 and the history do not explain: no new entry, exits go on",
     test_h02_unexplained_open_trade_blocks_new_entries),
    ("candles unreadable or behind the ticks: exits still sent, counted by the clock (night break known)",
     test_h03_candles_unreadable_exits_go_on_by_the_clock),
    ("the reconciliation fails: exits still managed, no new entry; a locked database does not kill the bot", test_h04_failed_reconciliation_blocks_entries_not_exits),
    ("a send without an answer is NO_ANSWER, not REJECTED; its position is adopted with its order",
     test_h05_no_answer_is_not_called_rejected),
    ("a decision cut off after its fill is completed; the adoption writes the decision first",
     test_h06_decision_cut_off_after_its_fill_is_completed),
    ("the day state is written in a safe order", test_h07_day_state_is_written_in_a_safe_order),
    ("only one live copy on a database (operating-system lock, gone when the process ends)", test_h08_only_one_live_copy),
    ("PC clock behind the server: the exit is still managed, no new entry", test_h09_pc_clock_behind_the_exit_is_still_managed),
]


PATTERNS = [
    ("--strategy: a pattern gives the direction only; no signal = no trade; gates, stop, lot and exit unchanged",
     test_i01_a_pattern_gives_the_direction_only),
    ("pattern signals are the back-tested code and use the past only", test_i02_pattern_signals_use_the_past_only),
    ("--tp-r and --sl-usd: take profit on the server with every entry, fixed stop distance, wrong values refused",
     test_i03_take_profit_and_fixed_stop),
]
BREAKEVEN = [
    ("--breakeven-r: the stop loss goes to the entry price once the trade is far enough ahead; own position only, "
     "risk only reduced, all gates, at most 5 per day, off by default", test_k01_breakeven),
]
HOLD = [
    ("--hold-candles and --sl-atr: the time exit can be longer or off (weekend exit stays), ATR stop, wrong values refused",
     test_j01_hold_candles_and_atr_stop),
]


def run(group, tests, base):
    failed = 0
    print(f"\n{group}")
    for index, (label, test) in enumerate(tests, start=1):
        folder = base / test.__name__
        before = len(FAKES)
        botmod.DRY_RUN = True                  # every test starts in dry run, whatever bot.py says
        try:
            test(folder)
            trapped = sum(fake.forbidden_calls for fake in FAKES[before:])
            unchecked = sum(fake.unchecked_sends for fake in FAKES[before:])
            assert trapped == 0, f"the send function was called {trapped} time(s) while sending was not allowed"
            assert unchecked == 0, f"{unchecked} send(s) were not preceded by an order_check of the same request"
            print(f"  PASS  {index:2d}. {label}")
        except Exception:
            failed += 1
            print(f"  FAIL  {index:2d}. {label}")
            print("        " + traceback.format_exc().strip().replace("\n", "\n        "))
    return failed


def print_every_line_with_the_send_function():
    print(f'\nEVERY LINE OF THE PROJECT\'S CODE FILES THAT CONTAINS "{SEND}" (*.py, *.bat, mql5/*.mq5)')
    count = 0
    for name, text in project_sources().items():
        calls = {line for line, how, _ in find_send_uses(text) if how == "call"} if name.endswith(".py") else set()
        for number, line in enumerate(text.splitlines(), start=1):
            if SEND in line:
                count += 1
                kind = "CALL   " if number in calls else "no call"
                print(f"  {kind}  {name}:{number}: {line.strip()[:150]}")
    print(f"  {count} lines.")


def main():
    sys.stdout.reconfigure(errors="replace")       # a failure message must never crash the printing itself
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as base:
        base = Path(base)
        failed = run("GROUP 1 - SCENARIOS OF PART 8", PART8, base)
        failed += run("GROUP 2 - PART 9: THE ORDER SENDER (the list in the brief)", PART9, base)
        failed += run("GROUP 3 - EXTRA CHECKS", EXTRA, base)
        failed += run("GROUP 4 - FIX AFTER PART 9: STOP AND THE 12-PER-DAY LIMIT BLOCK NEW ENTRIES ONLY", FIX, base)
        failed += run("GROUP 5 - SECOND FIX AFTER PART 9: NO TRADE OVER THE WEEKEND; THE DATABASE FOLLOWS MT5", FIX2, base)
        failed += run("GROUP 6 - THIRD FIX AFTER PART 9: NOTHING BUT THE GATES HOLDS AN EXIT BACK", FIX3, base)
        failed += run("GROUP 7 - THE --strategy OPTION: A CHART PATTERN GIVES THE DIRECTION, NOTHING ELSE CHANGES", PATTERNS, base)
        failed += run("GROUP 8 - THE --hold-candles AND --sl-atr OPTIONS: HOLD TIME AND AN ATR STOP", HOLD, base)
        failed += run("GROUP 9 - THE --breakeven-r OPTION: THE STOP LOSS GOES TO THE ENTRY PRICE", BREAKEVEN, base)
        botmod.DRY_RUN = DRY_RUN_ON_DISK
        if "MetaTrader5" in sys.modules:       # the test in GROUP 3 checked this before GROUP 4 ran: check the whole run
            failed += 1
            print("\n  FAIL  the real MetaTrader5 package was loaded during this run")
        total = len(PART8) + len(PART9) + len(EXTRA) + len(FIX) + len(FIX2) + len(FIX3) + len(PATTERNS) + len(HOLD) + len(BREAKEVEN)
        print(f"\n{total - failed} of {total} tests passed, {failed} failed.")
        print(f"Fake MT5 objects created: {len(FAKES)}. order_check calls: {sum(f.calls['order_check'] for f in FAKES)}. "
              f"Requests answered by the FAKE send function (tests that opened every gate on purpose): "
              f"{sum(len(f.sent_requests) for f in FAKES)}.")
        print(f"Sends while sending was not allowed (the trap): {sum(f.forbidden_calls for f in FAKES)}. "
              f"Sends without an order_check just before: {sum(f.unchecked_sends for f in FAKES)}.")
        print(f"The real MetaTrader5 package was loaded during this run: {'MetaTrader5' in sys.modules}.")
        print(f"DRY_RUN in bot.py as it is on disk right now: {DRY_RUN_ON_DISK}.")
        print_every_line_with_the_send_function()
        for bot in BOTS:                       # release the files before the folder is removed
            bot.store.close()
            for handler in list(bot.log.handlers):
                handler.close()
                bot.log.removeHandler(handler)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

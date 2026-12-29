"""PART 9, STEP D - smoke test of the order sender on the DEMO account.

RUN IT YOURSELF, BY HAND:      python smoke_test_demo.py

THIS SCRIPT SENDS REAL ORDERS TO THE DEMO ACCOUNT:
    it buys 0.01 lot XAUUSD with a stop loss, waits 10 seconds, closes the
    position again and reports what the round trip cost.

HOW IT IS KEPT SAFE
    * It sends through the bot's own two functions, Bot.place_order() and
      Bot.close_position(). This file contains no send call of its own, so
      every gate and hard limit of bot.py applies here too:
      demo account, DRY_RUN = False in bot.py, the right server, no STOP file,
      0.01 lot at most, one position at most.
    * Typing YES (in capitals) is this script's version of the --live-demo flag.
      Anything else: nothing is sent.
    * While DRY_RUN = True in bot.py this script is a REHEARSAL: it only runs
      mt5.order_check (which places nothing) and tells you so.
    * It uses its own magic number, database and log file, so the bot never
      touches its position and its orders do not count as the bot's.

THE DIRECTION MODEL HAS NO PROVEN EDGE. This test says nothing about profit.
It only shows that an order can be opened and closed, and what it costs.
"""
import dataclasses
import logging
import sys
import time
from pathlib import Path

import pandas as pd

import bot as botmod

PROJECT_DIR = Path(__file__).resolve().parent
SMOKE_MAGIC = botmod.MAGIC + 1          # NOT the bot's magic number
LOTS = 0.01
STOP_DISTANCE_USD = 10.0                # stop loss 10 USD away: a loss of about 10 USD on 0.01 lot if it is hit
HOLD_SECONDS = 10
DB_FILE = PROJECT_DIR / "data" / "smoke_test.db"
LOG_FILE = PROJECT_DIR / "logs" / "smoke_test.log"

# What the backtests assumed (backtest.py): spread 15 points once, slippage 3 points per side.
ASSUMED_SPREAD_POINTS = 15
ASSUMED_SLIPPAGE_POINTS_PER_SIDE = 3


def our_positions(mt5, symbol, magic):
    positions = mt5.positions_get(symbol=symbol)
    if positions is None:
        return None
    return [p for p in positions if p.magic == magic]


def report_open_positions(mt5, bot, say):
    """The last step of every path: how many positions are open now? Returns True if none of ours is left."""
    everything = mt5.positions_get()
    ours = our_positions(mt5, bot.symbol, bot.cfg.magic)
    if everything is None or ours is None:
        say("COULD NOT READ THE POSITIONS. Look at the Trade tab of the terminal.")
        return False
    say(f"Open positions now: {len(ours)} of this smoke test, {len(everything)} on the whole account.")
    if ours:
        say("!" * 70)
        say("A SMOKE-TEST POSITION IS STILL OPEN. Close it by hand now: in the terminal,")
        say("Trade tab, right-click the XAUUSD position, 'Close Position'.")
        say("!" * 70)
        return False
    say("CONFIRMED: 0 open positions of this smoke test.")
    return True


def run(mt5, ask=input, sleep=time.sleep, say=print, bot=None, clock=botmod.utc_now):
    """The whole smoke test. Returns 0 if everything went as planned, else 1.

    mt5, ask, sleep, say, bot and clock can be replaced: test_bot.py runs this
    function against its fake MT5. By hand it is run through main() below.
    """
    say("=" * 70)
    say("SMOKE TEST of the order sender. Demo accounts only.")
    say("=" * 70)
    if bot is None:
        # The bot's own log lines go to logs/smoke_test.log only; this window shows the lines below.
        Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("goldbot.smoke_test")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
            logger.addHandler(handler)
        # live_demo starts as False: nothing can be sent before YES is typed.
        bot = botmod.Bot(mt5, botmod.BotConfig(dry_run=botmod.DRY_RUN, live_demo=False, magic=SMOKE_MAGIC,
                                               db_file=DB_FILE, log_file=LOG_FILE), clock=clock, logger=logger)
    assert bot.cfg.magic != botmod.MAGIC, "the smoke test must not use the bot's magic number"
    assert not bot.cfg.live_demo, "the smoke test must start with the live switch off"

    # ---- 1. Checks: terminal, login, DEMO account, server, symbol, Algo Trading button
    ok, reason = bot.health_check()
    if not ok:
        say(f"STOP: {reason}")
        say("Nothing was sent.")
        return 1
    account = mt5.account_info()
    if account is None or account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:      # checked once more, here
        say("STOP: this is NOT a demo account. Nothing was sent.")
        return 1
    if Path(bot.cfg.stop_file).exists():
        say(f"STOP: a file named STOP exists ({bot.cfg.stop_file}). Delete it first. Nothing was sent.")
        return 1
    say(f"Account: DEMO, server {account.server}, equity {account.equity:,.2f}")

    ours = our_positions(mt5, bot.symbol, bot.cfg.magic)
    if ours is None:
        say("STOP: the open positions could not be read. Nothing was sent.")
        return 1
    if ours:
        say("STOP: a position of an earlier smoke test is still open. Close it by hand first. Nothing was sent.")
        report_open_positions(mt5, bot, say)
        return 1
    bots = our_positions(mt5, bot.symbol, botmod.MAGIC) or []
    if bots:
        say(f"Note: {len(bots)} position(s) of the bot are open. The smoke test does not touch them.")

    # ---- 2. The plan ------------------------------------------------------------
    def entry_request():
        symbol = mt5.symbol_info(bot.symbol)
        tick = mt5.symbol_info_tick(bot.symbol)
        request = bot._entry_request(1, LOTS, float(tick.ask), STOP_DISTANCE_USD, symbol, bot._server_now())
        request["comment"] = "goldbot smoke test"
        spread = (float(tick.ask) - float(tick.bid)) / float(symbol.point)
        return request, spread, float(symbol.point), float(symbol.trade_contract_size)

    request, spread_now, point, contract = entry_request()
    # Is the market open, and is the spread normal? (The bot checks the same before every entry.)
    tick_age = (bot._server_now() - pd.Timestamp(int(mt5.symbol_info_tick(bot.symbol).time), unit="s")).total_seconds()
    if tick_age > bot.cfg.max_tick_age_seconds:
        say(f"STOP: the last price is {tick_age / 60:.0f} minutes old, so the market looks closed "
            "(night break, weekend or holiday). Try again when it is open. Nothing was sent.")
        return 1
    spread_limit = bot.cfg.max_spread_multiple * bot.typical_spread_points
    if round(spread_now, 3) > spread_limit:
        say(f"STOP: the spread is {spread_now:.0f} points now; the bot does not trade above {spread_limit:.0f} points. "
            "Try again later. Nothing was sent.")
        return 1
    say(f"Plan: BUY {LOTS} lot {bot.symbol} at about {request['price']:.2f} with a stop loss at {request['sl']:.2f} "
        f"({STOP_DISTANCE_USD:.0f} USD away), wait {HOLD_SECONDS} seconds, then close it.")
    say(f"Spread now: {spread_now:.0f} points. If the stop loss is hit the loss is about "
        f"{STOP_DISTANCE_USD * contract * LOTS:.0f} USD of demo money.")

    # ---- 3. Rehearsal while DRY_RUN is True ---------------------------------------
    if botmod.DRY_RUN or bot.cfg.dry_run:
        say("")
        say("DRY_RUN is True in bot.py, so this is only a REHEARSAL: nothing is sent.")
        outcome = bot.place_order(request)
        say(f"Result of the rehearsal: {outcome.status}; order_check answered {outcome.check_retcode} "
            f"({outcome.check_comment}). 0 means the terminal would accept the order.")
        say("To run the real smoke test: open bot.py, change the line 'DRY_RUN = True' to 'DRY_RUN = False',")
        say("save the file and run this script again.")
        report_open_positions(mt5, bot, say)
        return 1

    # ---- 4. YES --------------------------------------------------------------------
    say("")
    answer = ask("Type YES to send this order to the DEMO account (anything else cancels): ")
    if answer.strip() != "YES":
        say("Not confirmed. Nothing was sent.")
        return 1
    bot.cfg = dataclasses.replace(bot.cfg, live_demo=True)       # the YES opens the live gate, for this run only
    bot.mode = "LIVE_DEMO"
    try:
        return round_trip(mt5, bot, entry_request, sleep, say)
    except Exception as error:
        # Whatever went wrong: say it, and always finish by looking at the open positions.
        say(f"ERROR during the round trip: {type(error).__name__}: {error}")
        report_open_positions(mt5, bot, say)
        return 1


def round_trip(mt5, bot, entry_request, sleep, say):
    """Steps 5 to 9: open, wait, close, report the cost, confirm that nothing is left open."""
    # ---- 5. Open ----------------------------------------------------------------------
    request, spread_now, point, contract = entry_request()         # a fresh price: typing took a moment
    opened = bot.place_order(request)
    if opened.status not in ("FILLED", "PARTIAL"):
        say(f"THE ENTRY WAS NOT FILLED: {opened.status} {opened.comment or opened.check_comment}")
        say("Look at logs/smoke_test.log for the details.")
        report_open_positions(mt5, bot, say)
        return 1
    say("")
    say(f"OPENED: {opened.volume_filled} lot, position {opened.position_ticket}")
    say(f"  intended price {request['price']:.2f}   filled at {opened.fill_price:.2f}   "
        f"slippage {opened.slippage_points:+.1f} points   spread at the send {opened.spread_points} points")
    position = next((p for p in our_positions(mt5, bot.symbol, bot.cfg.magic) or []
                     if int(p.ticket) == int(opened.position_ticket)), None)
    if position is not None and float(position.sl) > 0:
        say(f"  stop loss on the server: {float(position.sl):.2f}   OK")
    else:
        say("  WARNING: the terminal shows NO STOP LOSS on this position. Tell this to whoever maintains the bot.")

    # ---- 6. Wait ----------------------------------------------------------------------
    say(f"Waiting {HOLD_SECONDS} seconds ...")
    sleep(HOLD_SECONDS)

    # ---- 7. Close ---------------------------------------------------------------------
    position = next((p for p in our_positions(mt5, bot.symbol, bot.cfg.magic) or []
                     if int(p.ticket) == int(opened.position_ticket)), None)
    closed = None
    if position is None:
        say("The position is no longer open: its stop loss was hit, or it was closed by hand.")
    else:
        close_bid = float(mt5.symbol_info_tick(bot.symbol).bid)
        closed = bot.close_position(position, comment="goldbot smoke test")
        if closed.status != "FILLED":
            say(f"THE CLOSE DID NOT GO THROUGH: {closed.status} {closed.comment or closed.check_comment}")
        else:
            say(f"CLOSED: {closed.volume_filled} lot")
            say(f"  intended price {close_bid:.2f}   filled at {closed.fill_price:.2f}   "
                f"slippage {closed.slippage_points:+.1f} points   spread at the send {closed.spread_points} points")

    # ---- 8. What did the round trip cost? -----------------------------------------------
    deals, has_exit = None, False
    for attempt in range(5):                   # the history can need a moment
        deals = mt5.history_deals_get(position=int(opened.position_ticket))
        has_exit = bool(deals) and any(deal.entry == mt5.DEAL_ENTRY_OUT for deal in deals)
        if has_exit or (closed is not None and closed.status != "FILLED"):
            break
        sleep(1)
    say("")
    for deal in deals or []:
        side = "in " if deal.entry == mt5.DEAL_ENTRY_IN else "out"
        say(f"  deal {side}: {deal.volume} lot at {float(deal.price):.2f}   profit {float(deal.profit):+.2f}   "
            f"commission {float(deal.commission):+.2f}   swap {float(deal.swap):+.2f}")
    if has_exit:
        net = sum(float(deal.profit) + float(deal.commission) + float(deal.swap) + float(getattr(deal, "fee", 0.0))
                  for deal in deals)
        say(f"RESULT OF THE ROUND TRIP (account history): {net:+.2f} USD, so it cost {-net:.2f} USD.")
    else:
        say("The account history shows no closing deal for this position, so there is no round-trip result.")
        say("Look at the Trade and History tabs of the terminal.")
    if closed is not None and closed.status == "FILLED":
        price_points = (closed.fill_price - opened.fill_price) / point           # a long: sold minus bought
        slippage = opened.slippage_points + closed.slippage_points
        moved = price_points + opened.spread_points + slippage
        assumed = ASSUMED_SPREAD_POINTS + 2 * ASSUMED_SLIPPAGE_POINTS_PER_SIDE
        usd_per_point = point * contract * LOTS
        say(f"In points: sold {price_points:+.1f} points away from the buy price. That is made of")
        say(f"  spread paid            {opened.spread_points:.1f} points")
        say(f"  slippage in + out      {slippage:+.1f} points")
        say(f"  price move in {HOLD_SECONDS} s     {moved:+.1f} points (the market, not a cost)")
        say(f"Trading cost of this round trip: {opened.spread_points + slippage:.1f} points = "
            f"{(opened.spread_points + slippage) * usd_per_point:.2f} USD on {LOTS} lot.")
        say(f"The backtests assumed {assumed} points ({ASSUMED_SPREAD_POINTS} spread + 2 x "
            f"{ASSUMED_SLIPPAGE_POINTS_PER_SIDE} slippage) = {assumed * usd_per_point:.2f} USD. One trade proves nothing.")

    # ---- 9. Nothing may be left open ---------------------------------------------------
    say("")
    clean = report_open_positions(mt5, bot, say)
    return 0 if clean and closed is not None and closed.status == "FILLED" else 1


def main():
    if not __debug__:
        raise SystemExit("STOP: do not run this file with python -O. It would switch off the safety asserts.")
    import MetaTrader5 as mt5

    try:
        return run(mt5)
    except KeyboardInterrupt:
        print("\nInterrupted. Look at the Trade tab of the terminal: if a XAUUSD position is open, close it by hand.")
        return 1
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    sys.exit(main())

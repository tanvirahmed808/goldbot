"""Open ONE trade by hand, in the direction the owner chose. Started by the BUY / SELL buttons of the dashboard.

The owner decides the direction. Everything else is done the bot's way:
- 0.01 lot, stop loss = --sl-atr x ATR(14) of the closed H1 candles, take profit = --tp-r x the stop;
- the order goes through Bot.place_order() of bot.py, so every gate and limit of the bot applies
  (demo account only, DRY_RUN False, no STOP file, at most one open position, at most 12 orders per
  server day, a stop loss in the same request, order_check first). This file contains no send call;
- the trade is recorded in the bot's database with the strategy name "manual", so the running bot
  manages it like its own: time exit, weekend exit, break-even / profit lock.

    python manual_trade.py --side buy  --sl-atr 2 --tp-r 1.5
    python manual_trade.py --side sell --dry        only check with the terminal; nothing is sent
"""
import argparse
import math
import sys

import pandas as pd

import bot
import patterns


def main():
    parser = argparse.ArgumentParser(description="Open one trade by hand through the bot's own order sender.")
    parser.add_argument("--side", required=True, choices=("buy", "sell"))
    parser.add_argument("--sl-atr", type=float, default=2.0, help="stop distance as a multiple of ATR(14) of the H1 candles")
    parser.add_argument("--tp-r", type=float, default=1.5, help="take profit at this many stop distances (0 = none)")
    parser.add_argument("--sl-usd", type=float, default=0.0, help="stop distance in USD of price instead of --sl-atr (a level setup of the dashboard)")
    parser.add_argument("--tp-usd", type=float, default=0.0, help="take-profit distance in USD of price instead of --tp-r (only with --sl-usd)")
    parser.add_argument("--dry", action="store_true", help="check only (order_check); nothing is sent")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("STOP: do not run this file with python -O. It would switch off the safety asserts.")
    if not 0.5 <= args.sl_atr <= 10 or not 0 <= args.tp_r <= 20:
        print("NOT OPENED: the stop must be from 0.5 to 10 x ATR and the take profit from 0 to 20 x the stop.")
        return 1
    if args.sl_usd and not 2 <= args.sl_usd <= 150 or not 0 <= args.tp_usd <= 450 or (args.tp_usd and not args.sl_usd):
        print("NOT OPENED: a stop given in USD must be from 2 to 150, and the take profit from 0 to 450 (only together with the stop).")
        return 1

    import MetaTrader5 as mt5
    worker = bot.Bot(mt5, bot.BotConfig(dry_run=bot.DRY_RUN or args.dry, live_demo=True, strategy="model",
                                        take_profit_r=args.tp_r, stop_atr=args.sl_atr))
    try:
        ok, reason = worker.health_check()
        if not ok:
            print(f"NOT OPENED: {reason}")
            return 1
        account = worker._need(mt5.account_info(), "account_info")
        symbol = worker._need(mt5.symbol_info(worker.symbol), "symbol_info")
        tick = worker._need(mt5.symbol_info_tick(worker.symbol), "symbol_info_tick")
        server_now = worker._server_now()
        if (server_now - pd.Timestamp(int(tick.time), unit="s")).total_seconds() > worker.cfg.max_tick_age_seconds:
            print("NOT OPENED: no fresh price (the market is closed).")
            return 1
        if bot.held_over_weekend(server_now, bot.RISK.hold_candles):
            print("NOT OPENED: too close to the Friday close. No trade is held over the weekend.")
            return 1
        candles = worker.read_closed_candles(server_now)
        atr = float(patterns.indicators(candles[["time", "open", "high", "low", "close"]].reset_index(drop=True).copy())["atr"].iloc[-1])
        if not (math.isfinite(atr) and atr > 0):
            print("NOT OPENED: the ATR of the H1 candles is not available, so there is no stop distance.")
            return 1
        direction = 1 if args.side == "buy" else -1
        price = float(tick.ask) if direction == 1 else float(tick.bid)
        stop_usd, spread_usd = args.sl_usd or args.sl_atr * atr, float(tick.ask) - float(tick.bid)
        target_usd = args.tp_usd if args.sl_usd else args.tp_r * stop_usd
        if not stop_usd - spread_usd >= float(symbol.trade_stops_level) * float(symbol.point):
            print("NOT OPENED: the stop would be closer to the price than the broker allows.")
            return 1
        lots = bot.MAX_LOT
        risk_usd = stop_usd * float(symbol.trade_contract_size) * lots
        state = worker.update_risk_state(float(account.equity), server_now)
        if state["kill_switch"]:
            print("NOT OPENED: the kill switch is on (the account fell too far below its peak). A person must reset it first.")
            return 1
        if not bot.daily_limit_allows(state["day_start_equity"], float(account.equity), risk_usd):
            print(f"NOT OPENED: today's loss plus this trade's risk ({risk_usd:.2f} USD) would pass the daily limit.")
            return 1

        why = (f"manual {args.side.upper()} from the dashboard: stop {stop_usd:.2f} USD ({stop_usd / atr:.1f} x ATR), "
               f"take profit {target_usd:.2f} USD ({target_usd / stop_usd:.1f} x the stop)")
        # A check only is not written into the decisions table (it is no decision of the bot).
        decision_id = None if worker.cfg.dry_run else worker.store.add_decision_without_candle(
            server_now, server_now.floor("h") - pd.Timedelta(hours=1), "PENDING", why, worker.mode)
        request = worker._entry_request(direction, lots, price, stop_usd, symbol, server_now, target_usd)
        worker.log.info("MANUAL TRADE: %s", why)
        outcome = worker.place_order(request, decision_id)
        action = "OPEN_LONG" if direction == 1 else "OPEN_SHORT"
        if decision_id is not None:
            worker.store.finish_decision(
                decision_id, action, why, order_status=outcome.status, direction=direction, lots=lots,
                stop_distance_usd=stop_usd,
                details={"strategy": "manual", "request": request, "atr_usd": atr, "risk_usd": risk_usd})
        levels = f"stop loss {request['sl']:.2f} (-{risk_usd:.2f} USD)" + (
            f", take profit {request['tp']:.2f} (+{target_usd * float(symbol.trade_contract_size) * lots:.2f} USD)" if "tp" in request else ", no take profit")
        if outcome.status == "DRY_RUN":
            print(f"CHECK ONLY, nothing was sent: the terminal accepted {args.side.upper()} 0.01 at {price:.2f}, {levels}.")
            return 0
        if outcome.status in ("FILLED", "PARTIAL"):
            print(f"OPENED: {args.side.upper()} {outcome.volume_filled:g} lot at {outcome.fill_price:.2f}, {levels}. The running bot manages the exit.")
            return 0
        print(f"NOT OPENED: {outcome.status}. {outcome.comment or ''} Look at the bot log.".strip())
        return 1
    except bot.MT5Error as error:
        print(f"NOT OPENED: MT5 problem: {error}")
        return 1
    finally:
        worker._disconnect()
        worker.store.close()


if __name__ == "__main__":
    sys.exit(main())

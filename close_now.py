"""Close the bot's open position NOW, at the market. Started by the dashboard's "Close position now" button.

It sends nothing itself: it calls Bot.close_position() of bot.py, so every gate and limit of the bot
applies (demo account only, DRY_RUN False, our magic number only, 0.01 lot at most, order_check first,
at most 30 close attempts per server day). A position the bot did not open is never touched.

    python close_now.py          close every position that carries the bot's magic number
    python close_now.py --dry    only check the close with the terminal (order_check); nothing is sent

The running bot is not stopped. At its next cycle it sees that the position is gone and goes on.
"""
import argparse
import sys

import pandas as pd

import bot


def main():
    parser = argparse.ArgumentParser(description="Close the bot's open position at the market.")
    parser.add_argument("--dry", action="store_true", help="check only (order_check); nothing is sent")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("STOP: do not run this file with python -O. It would switch off the safety asserts.")

    import MetaTrader5 as mt5
    worker = bot.Bot(mt5, bot.BotConfig(dry_run=bot.DRY_RUN or args.dry, live_demo=True))
    try:
        ok, reason = worker.health_check()
        if not ok:
            print(f"NOT CLOSED: {reason}")
            return 1
        positions = worker._need(mt5.positions_get(symbol=worker.symbol), "positions_get")
        ours = [p for p in positions if p.magic == worker.cfg.magic]
        if not ours:
            print("Nothing to close: the bot has no open position.")
            return 0
        server_now = worker._server_now()
        why = "manual exit: the Close position now button of the dashboard"
        decision_id = worker.store.add_decision_without_candle(server_now, server_now.floor("h") - pd.Timedelta(hours=1),
                                                               "PENDING", why, worker.mode)
        statuses = []
        for position in ours:
            worker.log.info("CLOSE: %s", why)
            try:
                statuses.append(worker.close_position(position, decision_id, "goldbot manual exit").status)
            except bot.MT5Error as error:
                worker.log.error("The close could not be completed, MT5 problem: %s", error)
                statuses.append("MT5_ERROR")
        worker.store.finish_decision(decision_id, "CLOSE", why, order_status=", ".join(statuses),
                                     details={"positions": len(ours), "statuses": statuses})
        done = all(status in ("FILLED", "ALREADY_CLOSED") for status in statuses)
        if statuses == ["DRY_RUN"] * len(statuses):
            print("CHECK ONLY, nothing was sent: the terminal accepted the close request.")
        elif done:
            print("CLOSED: the position was closed at the market.")
        else:
            print(f"NOT CLOSED: {', '.join(statuses)}. Look at the bot log and at the Trade tab of the terminal.")
        return 0 if done or args.dry else 1
    finally:
        worker._disconnect()
        worker.store.close()


if __name__ == "__main__":
    sys.exit(main())

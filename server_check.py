"""PART 8, STEP 0 - server check. READ-ONLY: no order is sent, nothing is changed.

Connects to the running MT5 terminal and checks that
- the account is a DEMO account (if not: stop),
- the server is the one the data and costs came from (data/source.txt).

Exit code 0 = same demo server, continue.
Exit code 1 = cannot connect, not logged in, or NOT a demo account: stop.
Exit code 2 = demo account but a DIFFERENT server: the data must be pulled again.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import MetaTrader5 as mt5

DATA_DIR = Path(__file__).resolve().parent / "data"
SYMBOL = "XAUUSD"


def main() -> int:
    if not mt5.initialize():
        print("STOP: mt5.initialize() failed:", mt5.last_error())
        return 1
    try:
        account = mt5.account_info()
        if account is None:
            print("STOP: not logged in (account_info() returned None):", mt5.last_error())
            return 1
        terminal = mt5.terminal_info()

        print("Server:                ", account.server)
        print("Account currency:      ", account.currency)
        print("Leverage:               1:%d" % account.leverage)
        is_demo = account.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
        print("trade_mode:            ", account.trade_mode, "(DEMO)" if is_demo else "(NOT DEMO)")
        print("Terminal connected:    ", terminal.connected)
        print("Terminal algo trading: ", terminal.trade_allowed)
        if not is_demo:
            print("STOP: this is not a demo account.")
            return 1

        symbol = mt5.symbol_info(SYMBOL)
        if symbol is None:
            print(f"STOP: symbol {SYMBOL} not found on this server.")
            return 1
        print(f"{SYMBOL}: visible {symbol.visible}, trade_mode {symbol.trade_mode} "
              f"(4 = full access), spread {symbol.spread} points, stops level {symbol.trade_stops_level}, "
              f"volume min {symbol.volume_min}, step {symbol.volume_step}")

        # The newest CLOSED H1 candle (position 0 is the candle still forming).
        rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 1, 1)
        if rates is not None and len(rates):
            # MT5 gives candle times as seconds; read them as-is to get server time.
            candle_time = datetime.fromtimestamp(int(rates[0]["time"]), tz=timezone.utc).replace(tzinfo=None)
            print("Newest closed H1 candle (server time):", candle_time)
        tick = mt5.symbol_info_tick(SYMBOL)
        if tick is not None:
            tick_time = datetime.fromtimestamp(int(tick.time), tz=timezone.utc).replace(tzinfo=None)
            print("Last tick (server time):              ", tick_time)

        expected = (DATA_DIR / "source.txt").read_text(encoding="utf-8").strip()
        print("\nServer in data/source.txt:", expected)
        if account.server != expected:
            print("DIFFERENT SERVER: the history, broker info and calendar must be pulled again from", account.server)
            return 2
        print("Same server as the data: no re-pull needed.")
        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    sys.exit(main())

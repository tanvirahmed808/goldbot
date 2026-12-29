"""Pull XAUUSD H1 history from MetaTrader 5 into data/xauusd_h1.csv.

Read-only: places, modifies and closes no trades.
"""
import sys
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd

SYMBOL = "XAUUSD"
BARS = 50000
OUT_FILE = Path(__file__).resolve().parent / "data" / "xauusd_h1.csv"


def main() -> int:
    if not mt5.initialize():
        print("mt5.initialize() failed:", mt5.last_error())
        return 1

    info = mt5.account_info()
    print("Server:", info.server if info is not None else None)

    mt5.symbol_select(SYMBOL, True)
    # Start position 1 skips the unfinished current candle.
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 1, BARS)
    error = mt5.last_error()
    mt5.shutdown()

    if rates is None or len(rates) == 0:
        print("No data returned:", error)
        return 1

    df = pd.DataFrame(rates)
    # Broker server time, no timezone conversion.
    df["time"] = pd.to_datetime(df["time"], unit="s")

    OUT_FILE.parent.mkdir(exist_ok=True)
    df.to_csv(OUT_FILE, index=False)

    print("Saved to:", OUT_FILE)
    print("Rows:", len(df))
    print("First timestamp:", df["time"].iloc[0])
    print("Last timestamp: ", df["time"].iloc[-1])
    print(df.tail(3))
    return 0


if __name__ == "__main__":
    sys.exit(main())

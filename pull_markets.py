"""STEP B - pull H1 history for the other markets, all from ONE server.

READ-ONLY: only price history is read. No trade is placed, modified or closed.

1. Writes the server name to data/source.txt.
2. If the server is not "MetaQuotes-Demo" (where the gold data came from),
   gold is pulled again and prepare.py + make_dataset.py are rerun,
   so that every file comes from the same server.
3. Pulls 50000 H1 bars for every symbol found by broker_info.py
   into data/<symbol>_h1.csv.
"""
import json
import subprocess
import sys
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
INFO_FILE = DATA_DIR / "broker_info.json"
SOURCE_FILE = DATA_DIR / "source.txt"
ORIGINAL_SERVER = "MetaQuotes-Demo"   # the server the first gold pull came from
BARS = 50000


def pull_h1(symbol):
    """Return the last 50000 CLOSED H1 bars of `symbol`, or None."""
    mt5.symbol_select(symbol, True)
    # Start position 1 skips the unfinished current candle.
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 1, BARS)
    if rates is None or len(rates) == 0:
        print(f"  {symbol}: no data, error {mt5.last_error()}")
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")   # broker server time
    return df


def main():
    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))

    if not mt5.initialize():
        print("mt5.initialize() failed:", mt5.last_error())
        return 1

    try:
        account = mt5.account_info()
        if account is None:
            print("Not logged in:", mt5.last_error())
            return 1
        server = account.server
        print("Server:", server)
        SOURCE_FILE.write_text(server + "\n", encoding="utf-8")
        print("Saved:", SOURCE_FILE)

        gold_repulled = False
        if server != ORIGINAL_SERVER:
            print(f"Server differs from {ORIGINAL_SERVER}: pulling gold again.")
            gold = pull_h1(info["gold"]["name"])
            if gold is None:
                return 1
            gold.to_csv(DATA_DIR / "xauusd_h1.csv", index=False)
            gold_repulled = True
        else:
            print("Same server as the existing gold data: gold is NOT pulled again.")

        print("\nOther markets:")
        for label, symbol in info["found_symbols"].items():
            df = pull_h1(symbol)
            if df is None:
                continue
            out_file = DATA_DIR / f"{symbol.lower()}_h1.csv"
            df.to_csv(out_file, index=False)
            print(f"  {symbol} ({label}): {len(df)} rows, "
                  f"{df['time'].iloc[0]} to {df['time'].iloc[-1]} -> {out_file.name}")
    finally:
        mt5.shutdown()

    if gold_repulled:
        # Rebuild the clean file and the dataset from the new gold data.
        for script in ["prepare.py", "make_dataset.py"]:
            print(f"\nRunning {script} ...")
            subprocess.run([sys.executable, script], cwd=PROJECT_DIR, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

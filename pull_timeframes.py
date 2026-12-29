"""Pull XAUUSD M15 and H4 candles from the MT5 terminal into data/xauusd_m15.csv and
data/xauusd_h4.csv. READ-ONLY: only copy_rates_from_pos is called. Demo account only.
Used by: python experiment_patterns.py data/xauusd_m15.csv m15   (and h4)."""
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd

HERE = Path(__file__).resolve().parent
assert mt5.initialize(), mt5.last_error()
try:
    assert mt5.account_info().trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO, "not a demo account"
    for name, frame, wanted in (("m15", mt5.TIMEFRAME_M15, 99000), ("h4", mt5.TIMEFRAME_H4, 99000)):
        rates = None
        while rates is None and wanted > 1000:
            rates = mt5.copy_rates_from_pos("XAUUSD", frame, 1, wanted)        # from position 1: closed candles only
            wanted = wanted // 2 if rates is None else wanted
        table = pd.DataFrame(rates)
        table["time"] = pd.to_datetime(table["time"], unit="s")
        table.to_csv(HERE / "data" / f"xauusd_{name}.csv", index=False)
        print(f"{name}: {len(table)} candles, {table['time'].iloc[0]} to {table['time'].iloc[-1]}")
finally:
    mt5.shutdown()

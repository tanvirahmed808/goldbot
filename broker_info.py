"""STEP A - read broker information from MetaTrader 5.

READ-ONLY: this script only reads account and symbol information.
It never places, modifies or closes a trade.

Output: data/broker_info.json
"""
import json
import sys
from pathlib import Path

import MetaTrader5 as mt5

DATA_DIR = Path(__file__).resolve().parent / "data"
INFO_FILE = DATA_DIR / "broker_info.json"

# Fields of the gold symbol that the backtest needs.
GOLD_FIELDS = [
    "name", "point", "digits", "trade_contract_size", "spread",
    "swap_mode", "swap_long", "swap_short", "swap_rollover3days",
    "volume_min", "volume_step", "trade_stops_level",
]

# Other markets to look for. Each one is matched by the START of the symbol name.
WANTED = {
    "EURUSD": ["EURUSD"],
    "USDJPY": ["USDJPY"],
    "USDCNH": ["USDCNH"],
    "Dollar index": ["DXY", "USDX", "DX"],
    "XAGUSD": ["XAGUSD"],
    "XPTUSD": ["XPTUSD"],
    "S&P 500": ["US500", "SP500", "SPX"],
    "Crude oil": ["USOIL", "XTIUSD", "WTI"],
    "BTCUSD": ["BTCUSD"],
    "VIX": ["VIX"],
    "US 10-year yield": ["US10Y", "TNX", "US10", "USTN", "UST10"],
}


def is_tradable(symbol):
    """True if trading is not disabled for this symbol."""
    return symbol.trade_mode != mt5.SYMBOL_TRADE_MODE_DISABLED


def is_stock_or_etf(symbol):
    """True for company shares and ETFs.

    This server lists thousands of US stocks, and some tickers merely LOOK like
    the markets we want: DX is Dynex Capital, WTI is W&T Offshore, USDX and
    VIXY are ETFs. Those are not the dollar index, crude oil or the VIX,
    so they must not be used.
    """
    path = symbol.path.lower()
    return "stock" in path or "etf" in path


def pick_best(matches, prefixes):
    """From several matching symbols choose one: exact name first, then tradable."""
    for symbol in matches:
        if symbol.name in prefixes:
            return symbol
    for symbol in matches:
        if is_tradable(symbol):
            return symbol
    return matches[0]


def main():
    if not mt5.initialize():
        print("mt5.initialize() failed:", mt5.last_error())
        return 1

    try:
        account = mt5.account_info()
        if account is None:
            print("Not logged in:", mt5.last_error())
            return 1

        print("Server:", account.server)
        print("Account currency:", account.currency)
        is_demo = account.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
        print("Demo account:", is_demo)
        if not is_demo:
            print("STOP: this is not a demo account.")
            return 1

        symbols = mt5.symbols_get()
        if symbols is None:
            print("symbols_get() failed:", mt5.last_error())
            return 1
        print("Symbols on this server:", len(symbols))

        # --- Gold -----------------------------------------------------------
        gold_matches = [
            s for s in symbols
            if s.name.startswith("XAUUSD") and (s.visible or is_tradable(s))
        ]
        if not gold_matches:
            print("STOP: no visible/tradable symbol starting with XAUUSD.")
            return 1
        print("\nGold candidates:", [s.name for s in gold_matches])
        gold = pick_best(gold_matches, ["XAUUSD"])
        mt5.symbol_select(gold.name, True)
        gold = mt5.symbol_info(gold.name)   # read again after selecting it

        gold_info = {field: getattr(gold, field) for field in GOLD_FIELDS}
        print("\nGold symbol info:")
        for field, value in gold_info.items():
            print(f"  {field}: {value}")

        # --- Other markets --------------------------------------------------
        found = {}
        not_found = []
        print("\nOther markets:")
        for label, prefixes in WANTED.items():
            by_prefix = [s for s in symbols if s.name.startswith(tuple(prefixes))]
            matches = [s for s in by_prefix if not is_stock_or_etf(s)]
            lookalikes = [s.name for s in by_prefix if is_stock_or_etf(s)]
            if not matches:
                not_found.append(label)
                note = f"  (ignored stock/ETF tickers: {lookalikes})" if lookalikes else ""
                print(f"  NOT FOUND {label}{note}")
                continue
            best = pick_best(matches, prefixes)
            found[label] = best.name
            print(f"  FOUND     {label}: {best.name} = {best.description}"
                  f"  [path {best.path}, tradable: {is_tradable(best)}]"
                  f"  (all matches: {[s.name for s in matches]})")

        # --- Save -----------------------------------------------------------
        DATA_DIR.mkdir(exist_ok=True)
        output = {
            "server": account.server,
            "account_currency": account.currency,
            "gold": gold_info,
            "found_symbols": found,
            "not_found": not_found,
        }
        INFO_FILE.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print("\nSaved:", INFO_FILE)
        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    sys.exit(main())

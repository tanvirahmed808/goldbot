"""Read-only MetaTrader 5 connection check. Places, modifies and closes no trades."""
import sys

import MetaTrader5 as mt5


def main() -> int:
    if not mt5.initialize():
        print("mt5.initialize() failed:", mt5.last_error())
        return 1

    try:
        info = mt5.account_info()
        if info is None:
            print("account_info() returned None (not logged in?):", mt5.last_error())
            return 1

        print("Server:  ", info.server)
        print("Balance: ", info.balance)
        print("Currency:", info.currency)
        print("Leverage:", info.leverage)

        is_demo = info.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
        print("Is demo account:", is_demo)

        symbols = mt5.symbols_get()
        if symbols is None:
            print("symbols_get() failed:", mt5.last_error())
            return 1

        xau = [s.name for s in symbols if "XAU" in s.name]
        print(f"Symbols containing 'XAU' ({len(xau)}):")
        for name in xau:
            print("  ", name)
        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    sys.exit(main())

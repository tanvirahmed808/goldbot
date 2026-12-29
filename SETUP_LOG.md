# Gold Bot – Setup Log

Date: 2026-12-24
Machine: Windows 11

## Current status

| Item | Status |
|---|---|
| Python 3.13.17 (64-bit) | Installed |
| MetaTrader 5 terminal | Installed, logged in to a demo account |
| Project files in `D:\Projects\gold-bot` | Moved |
| Virtual environment in `D:\Projects\gold-bot\.venv` | Created, 111 packages installed from `requirements.txt` |
| `check_mt5.py` run from `D:` | Works, same output as before (demo = True) |
| `pull_data.py` | Works, 50000 XAUUSD H1 bars saved to `data/xauusd_h1.csv` |
| Old folder `C:\goldbot` | Still exists (only the old `.venv` inside) – delete manually |

## What was done

### 1. Python

- `py -3.13 --version` found no Python 3.13 (only 3.12 and 3.11 were installed).
- Installed with `winget install Python.Python.3.13 --accept-package-agreements --accept-source-agreements`.
- Result: Python 3.13.17, 64-bit, at `%LOCALAPPDATA%\Programs\Python\Python313\python.exe`. `py -3.13` works.

### 2. Project folder and virtual environment

- Created `C:\goldbot` (it did not exist) and a venv at `C:\goldbot\.venv` with Python 3.13.17.
- Upgraded pip to 26.3.1 and installed:

| Package | Version |
|---|---|
| MetaTrader5 | 5.0.6231 |
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| scikit-learn | 1.10.0 |
| matplotlib | 3.11.2 |
| jupyter | 1.1.1 |

- Saved `pip freeze` to `requirements.txt` (111 packages).

### 3. check_mt5.py

A read-only script. It places, modifies and closes no trades. It:

1. Calls `mt5.initialize()`; on failure prints `mt5.last_error()` and exits.
2. Prints account server, balance, currency and leverage.
3. Prints whether `trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO`.
4. Prints every symbol name containing `XAU`.
5. Calls `mt5.shutdown()`.

### 4. MetaTrader 5

- First run failed: `(-10003, 'IPC initialize failed, MetaTrader 5 x64 not found')` – MT5 was not installed.
- winget has no MT5 package, so the official installer was downloaded from `download.mql5.com` (signature valid: MetaQuotes Ltd) and installed silently to `C:\Program Files\MetaTrader 5`.
- Next runs failed with `(-10005, 'IPC timeout')` because no trading account was logged in. An mql5.com website account is not a trading account.
- A demo account was then opened inside the terminal (File → Open an Account → MetaQuotes Ltd. → demo).

### 5. Successful check (run from `C:\goldbot`)

```
Server:   MetaQuotes-Demo
Balance:  100000.0
Currency: USD
Leverage: 100
Is demo account: True
Symbols containing 'XAU' (6):
   XAUUSD
   XAUEUR
   XAUAUD
   XAUG
   XAUCHF
   XAUGBP
exit code: 0
```

### 6. Move to D:\Projects\gold-bot

- `check_mt5.py` and `requirements.txt` were moved from `C:\goldbot` to `D:\Projects\gold-bot`.
- A venv cannot be moved (it stores its original path), so a new one was created at `D:\Projects\gold-bot\.venv` and the packages were reinstalled from `requirements.txt`.
- `C:\goldbot` could not be deleted by the assistant (top-level folders on `C:` are protected in its tool). It now holds only the old `.venv`.

### 7. pull_data.py

A read-only script that pulls 50000 closed XAUUSD H1 bars (start position 1, so the unfinished current candle is skipped) and saves them to `data/xauusd_h1.csv`. Times are broker server time, with no timezone conversion.

```
Server: MetaQuotes-Demo
Rows: 50000
First timestamp: 2018-06-26 02:00:00
Last timestamp:  2026-12-24 12:00:00
```

Columns: `time, open, high, low, close, tick_volume, spread, real_volume`.

## Left to do

1. Delete the old folder:

   ```
   Remove-Item -Recurse -Force C:\goldbot
   ```

2. Change the mql5.com password, since it was pasted into the chat.

## Notes

- The MT5 terminal must be open and logged in for any script to connect.
- The demo account login and passwords are not stored in this file; keep them somewhere safe.
- No trade was placed, modified or closed at any point.

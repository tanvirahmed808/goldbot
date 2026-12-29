# XAUUSD H1 – Prepare Step Report

Date: 2026-12-24
Script: `prepare.py` (code used exactly as supplied)
Input: `data/xauusd_h1.csv` (not modified; file hash identical before and after)
Output: `data/xauusd_h1_clean.csv` (new file, about 3.5 MB)

## Result

| Item | Value |
|---|---|
| Rows | 50,000 |
| Columns | 9 |
| Candles that come after a gap (`after_gap` = True) | 2,201 (4.4%) |
| Candles with no gap before them | 47,799 |

## What the script changed

- Dropped `real_volume` (it is 0 in every row).
- Added `gap_hours`: hours since the previous candle.
- Added `after_gap`: True when `gap_hours` > 1, meaning the market was closed before this candle.

Columns in the clean file: `time, open, high, low, close, tick_volume, spread, gap_hours, after_gap`.

## Last 3 rows (all columns)

| time | open | high | low | close | tick_volume | spread | gap_hours | after_gap |
|---|---|---|---|---|---|---|---|---|
| 2026-12-24 10:00 | 3656.90 | 3658.46 | 3650.99 | 3655.98 | 8936 | 15 | 1.0 | False |
| 2026-12-24 11:00 | 3655.98 | 3662.62 | 3651.50 | 3654.13 | 8796 | 15 | 1.0 | False |
| 2026-12-24 12:00 | 3654.13 | 3656.08 | 3642.94 | 3646.89 | 8583 | 15 | 1.0 | False |

## Notes

- The 2,201 count matches the exploration report: 428 normal weekend gaps plus 1,773 other gaps longer than 1 hour.
- The very first row (2018-06-26 02:00) has an empty `gap_hours` because there is no previous candle; its `after_gap` is False.
- The script uses relative paths, so it must be run from `D:\Projects\gold-bot`.
- No MT5 connection was made and no trade was placed.

## Full output of prepare.py

```
Rows: 50000
Gap ke baad wali candles: 2201
                     time     open     high  ...  spread  gap_hours  after_gap
49997 2026-12-24 10:00:00  3656.90  3658.46  ...      15        1.0      False
49998 2026-12-24 11:00:00  3655.98  3662.62  ...      15        1.0      False
49999 2026-12-24 12:00:00  3654.13  3656.08  ...      15        1.0      False

[3 rows x 9 columns]
exit code: 0
```

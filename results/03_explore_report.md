# XAUUSD H1 – Data Exploration Report

Date: 2026-12-24
Script: `explore.py` (read-only; the CSV was not modified, file hash identical before and after)
Data: `data/xauusd_h1.csv` – 50,000 closed H1 candles from the MetaQuotes-Demo server
Range: 2018-06-26 02:00 to 2026-12-24 12:00, broker server time (no timezone conversion)

## Verdict

The data is structurally clean. Nothing needs fixing before use, but the spread column, the 2026 session gaps and the 2026 volatility need care when modelling.

## What is clean

| Check | Result |
|---|---|
| NaN values | 0 in every column |
| Duplicate timestamps | 0 |
| Time strictly increasing | Yes |
| high < low | 0 |
| high < max(open, close) | 0 |
| low > min(open, close) | 0 |
| Any price <= 0 | 0 |
| Candles with tick_volume == 0 | 0 |

## What looks wrong or unusual

| Finding | Numbers |
|---|---|
| Spread level changes by year | Mean about 17 points in 2018–2019, about 4 in 2021–2022, 11.06 in 2024, about 7 in 2025–2026 |
| Zero-spread candles | 3,299 candles (6.6%) have spread = 0 |
| Spread spikes | Max 269 (2020-03-24 22:00), then 226 and 153 (2020-03-30). Only 33 candles above 50 |
| 3-hour gaps jump in 2026 | 147 of the 181 three-hour gaps are in 2026 (2 in total across 2021–2025). Cause not confirmed; likely a change in server trading hours |
| Hour 0 is almost empty | 106 candles at 00:00 versus about 2,190 for other hours, none before 2020. Daily break is 23:00 to 01:00, giving 1,515 two-hour gaps |
| 2026 is very volatile | 7 of the 10 largest hourly moves are in 2026. Largest: -5.71% on 2026-01-29 17:00 (5496.95 to 5182.81). Overall std is 0.2257% |
| Some "hourly" returns span gaps | 3 of the top 10 moves cross a gap (two 50-hour weekends, one 3-hour gap) |
| Price level shifts a lot | Low 1160.07 (2018), high 5598.03 (2026), last close 3646.89 |
| 2018 is a partial year | 3,050 rows; data starts 2018-06-26 |
| real_volume is unusable | 0 in every row |

## What is normal

- The 15 largest non-weekend gaps (74–77 hours) are all Christmas, New Year and Easter closures.
- 428 normal weekend gaps, mostly 50 hours.

## Implications for the next step

- Use returns, not raw prices, as model inputs.
- Treat returns that cross a gap separately from true one-hour returns.
- Do not assume one fixed spread for the whole history.
- This is MetaQuotes-Demo data. Spreads and session hours on a real broker may differ.

## Notes

- The per-year spread figures, the per-year 3-hour gap counts and the zero-spread count came from a one-off command, not from `explore.py`.
- Charts: `data/close.png` (close over time) and `data/returns_hist.png` (histogram of hourly returns, log count).

## Full output of explore.py

```

==============================================================================
1. Shape, dtypes, NaN counts
==============================================================================
Shape: (50000, 8)

Dtypes:
time           datetime64[us]
open                  float64
high                  float64
low                   float64
close                 float64
tick_volume             int64
spread                  int64
real_volume             int64

NaN per column:
time           0
open           0
high           0
low            0
close          0
tick_volume    0
spread         0
real_volume    0

==============================================================================
2. Duplicate timestamps / ordering
==============================================================================
Duplicate timestamps: 0
Strictly increasing: True

==============================================================================
3. Bad candles
==============================================================================
high < low:                0
high < max(open, close):   0
low > min(open, close):    0
any price <= 0:            0

==============================================================================
4. Time gaps between consecutive candles
==============================================================================
Gap length in hours, value counts (top 10):
hours
1.0     47798
2.0      1515
50.0      351
3.0       181
51.0       52
4.0        31
6.0        22
74.0       11
49.0       11
53.0        9

Normal weekend gaps (Fri -> Sun/Mon, <= 72h): 428
Gaps > 1h that are NOT normal weekend gaps: 1773

15 largest non-weekend gaps:
              start start_day                 end end_day  hours
2020-12-24 20:00:00       Thu 2020-12-28 01:00:00     Mon   77.0
2020-12-31 20:00:00       Thu 2021-01-04 01:00:00     Mon   77.0
2026-04-02 22:00:00       Thu 2026-04-06 01:00:00     Mon   75.0
2024-03-28 22:00:00       Thu 2024-04-01 01:00:00     Mon   75.0
2022-12-23 23:00:00       Fri 2022-12-27 01:00:00     Tue   74.0
2023-12-29 23:00:00       Fri 2024-01-02 01:00:00     Tue   74.0
2021-12-23 23:00:00       Thu 2021-12-27 01:00:00     Mon   74.0
2019-04-18 23:00:00       Thu 2019-04-22 01:00:00     Mon   74.0
2020-04-09 23:00:00       Thu 2020-04-13 01:00:00     Mon   74.0
2021-04-01 23:00:00       Thu 2021-04-05 01:00:00     Mon   74.0
2022-04-14 23:00:00       Thu 2022-04-18 01:00:00     Mon   74.0
2023-12-22 23:00:00       Fri 2023-12-26 01:00:00     Tue   74.0
2025-04-17 23:00:00       Thu 2025-04-21 01:00:00     Mon   74.0
2022-12-30 23:00:00       Fri 2023-01-03 01:00:00     Tue   74.0
2023-04-06 23:00:00       Thu 2023-04-10 01:00:00     Mon   74.0

==============================================================================
5. Candle count per weekday and per hour (server time)
==============================================================================
Per weekday:
Mon     9945
Tue    10105
Wed    10054
Thu    10052
Fri     9844

Per hour of day:
time
0      106
1     2189
2     2190
3     2191
4     2190
5     2188
6     2192
7     2193
8     2193
9     2193
10    2194
11    2194
12    2195
13    2194
14    2193
15    2194
16    2194
17    2193
18    2194
19    2193
20    2171
21    2154
22    2120
23    1792

==============================================================================
6. Per year
==============================================================================
      rows  first_close  last_close  min_low  max_high
year                                                  
2018  3050      1265.89     1280.23  1160.07   1284.02
2019  5871      1283.92     1520.21  1266.20   1556.98
2020  5904      1519.39     1893.68  1451.13   2074.87
2021  5900      1913.10     1828.27  1676.82   1959.29
2022  5917      1828.49     1823.55  1614.81   2070.30
2023  5894      1829.44     2063.03  1804.69   2144.77
2024  5938      2063.66     2624.43  1984.03   2790.09
2025  5899      2623.74     4318.82  2614.45   4549.92
2026  5627      4348.38     3646.89  3426.59   5598.03

==============================================================================
7. Hourly close-to-close return (%)
==============================================================================
mean: 0.002371
std:  0.225705
min:  -5.7148
max:  2.7214

10 largest absolute moves:
               time  prev_close   close  return_pct  gap_hours
2026-01-29 17:00:00     5496.95 5182.81     -5.7148        1.0
2021-08-09 01:00:00     1763.18 1692.30     -4.0200       50.0
2020-03-16 12:00:00     1527.26 1477.49     -3.2588        1.0
2026-02-02 01:00:00     4894.47 4741.70     -3.1213       50.0
2026-02-05 04:00:00     4958.89 4811.91     -2.9640        1.0
2026-02-02 07:00:00     4679.62 4549.57     -2.7791        1.0
2020-03-17 16:00:00     1493.33 1533.97      2.7214        1.0
2026-01-30 19:00:00     4985.47 4850.00     -2.7173        1.0
2026-03-23 13:00:00     4269.03 4378.97      2.5753        1.0
2026-04-08 01:00:00     4700.71 4818.17      2.4988        3.0

==============================================================================
8. Spread
==============================================================================
count    50000.000000
mean         8.635340
std          6.883873
min          0.000000
25%          5.000000
50%          5.000000
75%         14.000000
max        269.000000

Mean spread per hour of day:
time
0     6.46
1     9.12
2     9.77
3     9.06
4     9.08
5     9.08
6     9.01
7     8.76
8     8.76
9     8.59
10    8.49
11    8.63
12    8.49
13    8.57
14    8.46
15    8.28
16    8.18
17    8.18
18    8.15
19    8.38
20    8.25
21    8.28
22    8.41
23    8.75

==============================================================================
9. tick_volume
==============================================================================
count     50000.000000
mean       6554.244860
std        7251.793654
min           1.000000
25%        2523.750000
50%        4227.500000
75%        7135.000000
max      104200.000000

Candles with tick_volume == 0: 0

==============================================================================
10. Charts
==============================================================================
Saved: D:\Projects\gold-bot\data\close.png
Saved: D:\Projects\gold-bot\data\returns_hist.png
```

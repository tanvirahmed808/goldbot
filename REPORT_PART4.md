# Gold Bot – Report Part 4: Experiment 3, scheduled US economic news

Date: 2026-12-24
Data, calendar and costs: MetaQuotes-Demo server (demo account)
Scripts: `mql5/ExportCalendar.mq5`, `calendar_check.py`, `experiment3.py`
Setup: same 12 walk-forward folds, same 4-row purge, same model settings, original Part 1 target. Nothing was tuned.

## Verdict

**No improvement. Neither the news filter nor the calendar features pass the pass rule, with either model.**

| Step | Model | Folds won vs majority (need 9 of 12) | Folds won from 2024-01 (need 4 of 6) | Random runs at least as good (need under 5%) | Net USD after costs | Result |
|---|---|---|---|---|---|---|
| 3a – no-trade filter | Logistic | 7 – fail | 1 – fail | 33.5% – fail | -1,263.80 | **No improvement** |
| 3a – no-trade filter | Gradient boosting | 6 – fail | 1 – fail | 54.3% – fail | -1,970.00 | **No improvement** |
| 3b – calendar features | Logistic | 7 – fail | 1 – fail | 15.2% – fail | -600.67 | **No improvement** |
| 3b – calendar features | Gradient boosting | 5 – fail | 1 – fail | 61.4% – fail | -2,637.67 | **No improvement** |

- **The filter did not help, and for logistic it hurt.** It removed 20.6% of trades. For logistic, the removed news trades were the profitable ones (+$429 net), so the kept trades did worse (-$1,264) than trading everything (-$835).
- **The calendar features changed almost nothing.** Logistic accuracy went from 51.31% to 51.37%, gradient boosting from 50.53% to 50.83%. Folds won vs majority stayed at 7 and 5 of 12, and at 1 of 6 since 2024.
- **Every model strategy still loses money after costs.**

### How many model strategies have been backtested so far

| Part | What | Model strategies backtested |
|---|---|---|
| 1 | Walk-forward only, no backtest | 0 |
| 2 | 2 models x 2 trading rules x 2 feature sets | 8 |
| 3 | 2 big-move variants x 2 models | 4 |
| 4 | News filter x 2 models, calendar features x 2 models | 4 |
| **Total** | | **16** |

Out of 16, none passed the pass rule. One (Part 3, Variant A logistic) was inside the best 5% of random runs on gross P&L; with 16 tries, about one such result is expected from chance alone (16 x 5% = 0.8). The more variations are tested, the more likely one looks good by luck, so any future "winner" should be judged with that in mind.

## Important: the calendar clock had to be corrected

The brief assumed that calendar times and candle times are both trade server time. **The check showed that this is only true in winter.** In summer the exported calendar is one hour behind the candles.

Evidence, from the candle that contains US Non-Farm Payrolls and CPI releases (median range relative to a normal candle; 1.0 = normal):

| Period | Releases | Release candle, times as exported | Next candle, as exported | Release candle, after correction | Next candle, after correction |
|---|---|---|---|---|---|
| Winter (US and Europe on winter time) | 70 | 3.35 | 2.50 | 3.35 | 2.50 |
| Summer (US and Europe on summer time) | 115 | 0.97 | 3.93 | 3.93 | 2.75 |
| US on summer time, Europe not yet | 12 | 2.72 | 2.16 | 2.72 | 2.16 |
| All | 197 | 1.34 | 3.33 | 3.63 | 2.64 |

- As exported, the big candle in summer is the one **after** the release, which is impossible if the clocks agree.
- In the few weeks when the US has changed its clocks but Europe has not, the clocks agree again. So the shift follows **European** summer time, not US summer time.
- Explanation: the exported calendar uses one fixed offset all year (UTC+2), while the candles follow European summer time (UTC+3 from the last Sunday of March to the last Sunday of October).

**Correction applied:** one hour is added to calendar times that fall inside European summer time. After it, the release candle is the biggest candle in every period. `data/calendar_usd.csv` is kept exactly as exported; the correction is done in code (`calendar_check.py`, function `to_server_time`).

This correction was chosen only from candle ranges around news releases, before any filter or model result was computed. The transition-weeks row rests on 12 releases; a wider check with 47 release candles (adding Initial Jobless Claims and Retail Sales) points the same way.

## Step A – Calendar export

- `ExportCalendar.mq5` compiled with **0 errors, 0 warnings**. It only reads the calendar and writes one file; it contains no trading functions.
- It was run once inside the terminal on the EURUSD H1 chart and wrote `MQL5\Files\calendar_usd.csv`, which was copied to `data/calendar_usd.csv`. I started it myself by sending the Navigator's own "Refresh" and "Attach to Chart" commands to the open terminal, after you asked me to do it.
- No value was missing in a way that broke the file; empty fields mark missing actual, forecast, previous or revised values.

| Item | Value |
|---|---|
| Rows | 33,272 |
| Date range (as exported) | 2018-01-01 02:00 to 2026-12-23 20:00 |
| Different events | 240 |
| HIGH importance | 4,685 |
| MODERATE importance | 11,882 |
| LOW importance | 16,602 |
| NONE (holidays) | 103 |
| Missing actual / forecast / previous / revised previous | 6.9% / 40.2% / 6.9% / 77.3% |

### 15 most frequent HIGH-importance events

| Event | Count |
|---|---|
| EIA Crude Oil Stocks Change | 468 |
| Initial Jobless Claims | 459 |
| S&P Global Services PMI | 180 |
| S&P Global Manufacturing PMI | 179 |
| Fed Chair Powell Speech | 112 |
| 10-Year Note Auction | 109 |
| 30-Year Bond Auction | 109 |
| ISM Manufacturing PMI | 108 |
| ISM Manufacturing Prices Paid | 108 |
| ISM Non-Manufacturing PMI | 108 |
| ISM Non-Manufacturing Prices Paid | 108 |
| JOLTS Job Openings | 108 |
| Core Retail Sales m/m | 108 |
| Retail Sales m/m | 108 |
| Philadelphia Fed Manufacturing Index | 108 |

The terminal's "HIGH" label is broad: it includes weekly oil stocks, jobless claims and bond auctions, about 500 to 540 events a year. That is why the filter removes a fifth of all trades.

## Step B (3a) – No-trade filter

Rule (fixed): skip a trade if any high-impact event time falls between 1 hour before the entry time and the exit time. Applied to the Part 2 trade lists; models not retrained. The filter removed **1,760 of 8,542 trades (20.6%)** and kept 6,782.

| Strategy | Trades | Count | Win rate (net) | Gross USD | Net USD | Net bps per trade | Max drawdown USD |
|---|---|---|---|---|---|---|---|
| Logistic | All (Part 2) | 8,542 | 49.19% | +1,404.54 | -835.13 | -0.39 | 1,256.16 |
| Logistic | Removed | 1,760 | 48.41% | +854.24 | +428.67 | +0.17 | 600.55 |
| Logistic | **Kept** | 6,782 | 49.40% | +550.30 | **-1,263.80** | -0.53 | 1,762.35 |
| Gradient boosting | All (Part 2) | 8,542 | 48.62% | -71.42 | -2,305.41 | -1.02 | 2,342.08 |
| Gradient boosting | Removed | 1,760 | 48.07% | +89.76 | -335.41 | -1.32 | 786.27 |
| Gradient boosting | **Kept** | 6,782 | 48.76% | -161.18 | **-1,970.00** | -0.94 | 2,109.74 |
| Always long | All (Part 2) | 8,542 | 48.84% | +1,114.32 | -1,151.27 | -0.52 | 2,308.24 |
| Always long | Removed | 1,760 | 48.52% | -30.86 | -458.35 | -0.76 | 948.72 |
| Always long | **Kept** | 6,782 | 48.92% | +1,145.18 | **-692.92** | -0.46 | 1,514.06 |
| Random (seed 42) | All (Part 2) | 8,542 | 48.82% | +2,268.22 | +48.23 | -0.14 | 1,945.29 |
| Random (seed 42) | Removed | 1,760 | 49.49% | +537.44 | +113.23 | +0.30 | 587.50 |
| Random (seed 42) | **Kept** | 6,782 | 48.64% | +1,730.78 | **-65.00** | -0.25 | 1,660.14 |

Costs on the kept trades are the same for every strategy: spread $1,307.70, slippage $406.92, swap $81 to $123.

The filter's effect has no consistent sign: it made logistic and random worse, and gradient boosting and always-long less bad. That is what a filter with no real effect looks like.

### Noise check on the kept trades (1,000 random-direction runs, same schedule)

| Strategy | Trades | Gross USD | Random gross: mean | Random gross: std | Random gross: 95th percentile | Random runs at least as good | Random runs with net above 0 |
|---|---|---|---|---|---|---|---|
| Logistic | 6,782 | +550.30 | -48.10 | 1,275.61 | +1,978.81 | 33.5% | 6.1% |
| Gradient boosting | 6,782 | -161.18 | -48.10 | 1,275.61 | +1,978.81 | 54.3% | 6.1% |
| Always long | 6,782 | +1,145.18 | -48.10 | 1,275.61 | +1,978.81 | 17.2% | 6.1% |
| Random (seed 42) | 6,782 | +1,730.78 | -48.10 | 1,275.61 | +1,978.81 | 7.4% | 6.1% |

### Net USD per year, kept trades (all trades in brackets)

| Year | Logistic | Gradient boosting | Always long | Random (seed 42) |
|---|---|---|---|---|
| 2021 | +68.64 (-88.09) | -97.52 (-493.87) | -192.96 (-429.47) | -17.02 (+137.53) |
| 2022 | -258.89 (-306.32) | -762.49 (-791.58) | -423.73 (-481.74) | +42.85 (+85.16) |
| 2023 | -176.62 (-173.73) | +45.00 (+30.71) | -252.30 (-214.65) | -95.16 (-192.03) |
| 2024 | +353.34 (+183.78) | +202.32 (+54.70) | +193.36 (+127.40) | -608.70 (-474.66) |
| 2025 | -484.14 (-171.85) | +134.42 (+711.73) | +639.88 (+1,138.81) | -343.10 (-783.79) |
| 2026 | -766.13 (-278.93) | -1,491.73 (-1,817.11) | -657.17 (-1,291.63) | +956.13 (+1,276.01) |

Kept trades per year: 1,124, 1,147, 1,144, 1,152, 1,148, 1,067.

### Accuracy on kept rows vs the majority baseline

21.0% of test rows (7,100 of 33,751) have a high-impact event in the window.

| Model | Kept rows | Removed rows | All rows |
|---|---|---|---|
| Logistic | 51.53% | 50.48% | 51.31% |
| Gradient boosting | 50.77% | 49.63% | 50.53% |
| Majority baseline | 51.26% | 50.58% | 51.11% |

| Fold | Test start | Kept rows | Logistic, kept | Gradient boosting, kept | Majority, kept |
|---|---|---|---|---|---|
| 1 | 2021-01-01 | 2,166 | 51.89% | 50.46% | 49.91% |
| 2 | 2021-07-01 | 2,248 | 52.36% | 51.07% | 49.82% |
| 3 | 2022-01-01 | 2,199 | 50.07% | 48.11% | 47.89% |
| 4 | 2022-07-01 | 2,279 | 51.95% | 50.46% | 49.54% |
| 5 | 2023-01-01 | 2,201 | 51.34% | 48.30% | 48.98% |
| 6 | 2023-07-01 | 2,258 | 54.61% | 51.77% | 51.06% |
| 7 | 2024-01-01 | 2,227 | 52.40% | 52.40% | 53.84% |
| 8 | 2024-07-01 | 2,274 | 53.87% | 54.27% | 56.42% |
| 9 | 2025-01-01 | 2,187 | 49.52% | 51.17% | 54.78% |
| 10 | 2025-07-01 | 2,330 | 51.03% | 49.83% | 54.38% |
| 11 | 2026-01-01 | 2,154 | 49.30% | 50.46% | 51.76% |
| 12 | 2026-07-01 | 2,128 | 49.67% | 50.89% | 46.24% |

Folds won vs majority on kept rows: logistic 7 of 12 (1 of 6 from 2024-01), gradient boosting 6 of 12 (1 of 6 from 2024-01).

## Step C (3b) – Calendar features

Four features, all measured from the close of candle t, using only the published schedule (no actual, forecast or surprise values):

| Feature | Meaning | Mean | Median |
|---|---|---|---|
| `cal_hours_to_next` | Hours until the next high-impact event, capped at 72 | 21.6 | 14.0 |
| `cal_hours_since_last` | Hours since the last one, capped at 72 | 31.6 | 18.0 |
| `cal_event_next_4h` | 1 if a high-impact event is inside the next 4 hours | 0.174 | 0 |
| `cal_events_next_24h` | Number of high-impact events in the next 24 hours | 2.05 | 2 |

### Old (27) vs new (27 + 4), all 12 folds pooled

| Model | Features | Accuracy | Balanced accuracy | AUC | bps per trade (no costs) | Folds won vs majority |
|---|---|---|---|---|---|---|
| Logistic | Old (27) | 51.31% | 50.87% | 0.5067 | +0.32 | 7 of 12 |
| Logistic | New (31) | 51.37% | 50.96% | 0.5079 | +0.50 | 7 of 12 |
| Gradient boosting | Old (27) | 50.53% | 50.19% | 0.5062 | -0.32 | 5 of 12 |
| Gradient boosting | New (31) | 50.83% | 50.48% | 0.5088 | -0.06 | 5 of 12 |
| Majority baseline | – | 51.11% | 50.00% | 0.5000 | +0.58 | – |

### Old vs new, the 6 folds from 2024-01

| Model | Features | Accuracy | Balanced accuracy | AUC | bps per trade (no costs) | Folds won vs majority |
|---|---|---|---|---|---|---|
| Logistic | Old (27) | 51.07% | 50.15% | 0.5031 | +0.06 | 1 of 6 |
| Logistic | New (31) | 51.45% | 50.62% | 0.5060 | +0.47 | 1 of 6 |
| Gradient boosting | Old (27) | 51.45% | 50.70% | 0.5111 | -0.19 | 1 of 6 |
| Gradient boosting | New (31) | 51.88% | 51.13% | 0.5172 | +0.17 | 1 of 6 |
| Majority baseline | – | 52.72% | 50.00% | 0.5000 | +1.14 | – |

### Accuracy per fold with the calendar features

| Fold | Test start | Logistic | Gradient boosting | Majority |
|---|---|---|---|---|
| 1 | 2021-01-01 | 50.30% | 49.37% | 49.62% |
| 2 | 2021-07-01 | 52.56% | 51.24% | 50.78% |
| 3 | 2022-01-01 | 50.04% | 48.72% | 48.23% |
| 4 | 2022-07-01 | 51.14% | 50.33% | 48.69% |
| 5 | 2023-01-01 | 50.96% | 48.79% | 49.82% |
| 6 | 2023-07-01 | 52.74% | 50.21% | 50.04% |
| 7 | 2024-01-01 | 52.70% | 52.77% | 53.34% |
| 8 | 2024-07-01 | 52.95% | 54.00% | 55.73% |
| 9 | 2025-01-01 | 50.30% | 51.38% | 55.18% |
| 10 | 2025-07-01 | 52.03% | 52.13% | 54.61% |
| 11 | 2026-01-01 | 50.57% | 50.79% | 50.79% |
| 12 | 2026-07-01 | 49.96% | 50.04% | 46.18% |

Mean train accuracy 52.82% (logistic) and 59.97% (gradient boosting); accuracy on the 20% most confident predictions 51.81% and 52.31%. Balanced accuracy, AUC and bps per fold are in the raw output.

### Backtest on the new predictions

| Strategy | Trades | Win rate (gross) | Win rate (net) | Gross USD | Spread | Slippage | Swap | Net USD | Net bps per trade | Max drawdown USD |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic, 27 + 4 features | 8,542 | 51.45% | 49.40% | +1,640.04 | 1,618.50 | 512.52 | 109.69 | **-600.67** | -0.36 | 1,357.87 |
| Logistic, 27 features (Part 2) | 8,542 | 51.23% | 49.19% | +1,404.54 | 1,618.50 | 512.52 | 108.65 | -835.13 | -0.39 | 1,256.16 |
| Gradient boosting, 27 + 4 features | 8,542 | 50.62% | 48.75% | -401.52 | 1,618.50 | 512.52 | 105.13 | **-2,637.67** | -1.26 | 2,719.12 |
| Gradient boosting, 27 features (Part 2) | 8,542 | 50.57% | 48.62% | -71.42 | 1,618.50 | 512.52 | 102.97 | -2,305.41 | -1.02 | 2,342.08 |

Noise check (1,000 random runs, same schedule; random gross mean +70.55, std 1,503.13, 95th percentile +2,581.49): 15.2% of random runs did at least as well as logistic and 61.4% at least as well as gradient boosting.

| Year | Logistic net USD | Gradient boosting net USD |
|---|---|---|
| 2021 | -84.13 | -452.97 |
| 2022 | -418.96 | -765.96 |
| 2023 | -219.87 | -194.33 |
| 2024 | +55.80 | -43.14 |
| 2025 | +232.51 | -155.39 |
| 2026 | -166.03 | -1,025.89 |

Chart: `data/backtest_equity_exp3.png`. Predictions: `data/oos_predictions_cal.csv`. Dataset with the calendar features: `data/dataset_cal.csv`.

## Leakage and bug checks

No pooled accuracy is anywhere near 56% and no backtest is profitable, so nothing forced a leak hunt. Per-fold numbers on subsets did cross 56%, so they were checked:

- **Part 1 gradient boosting on removed (news) rows, fold 10: 60.86%** on 534 rows. This is the unchanged Part 1 model, which does not use the calendar at all, so a calendar leak is impossible here. In that subset 55.62% of rows were "up" and the model predicted "up" 77.9% of the time, during the 2025 second-half rally. The same model on removed rows in the other eleven folds scored 46.4% to 51.5%, and 49.63% pooled. With overlapping targets, 534 rows are roughly 130 independent ones. This is a small-sample fluctuation.
- **Top-20%-confidence subsets:** two folds reached 56.13% (logistic, fold 7) and 57.12% (gradient boosting, fold 8) on about 570 rows each; pooled they are 51.81% and 52.31%. Both folds are in the 2024 uptrend, where always predicting "up" scored 53.3% and 55.7%.
- **Shuffled labels with the calendar features:** 51.01% overall against 51.11% of test rows being "up"; the shuffled model predicts "up" 86% to 100% of the time. Its fold 8 value of 56.25% is close to the majority baseline for that fold (55.73%) for the same reason: it predicted "up" on 95% of rows. Expected no-bug result.
- **Calendar features use the future schedule on purpose.** They only use event times, which are published in advance. Caveat: unscheduled or late-announced events (for example an emergency speech) appear in the history as if they had been known in advance. This could only make the features look better than they would be live, and they showed no benefit anyway.
- **Part 2 numbers reproduced:** the "all trades" rows match Part 2 exactly, including random seed 42 at +$48.23.

## How the pass rule was measured (fixed before running)

- **3b:** accuracy on all test rows of each fold against the majority baseline, as in Part 1.
- **3a:** the filter only removes rows, so the comparison is on the rows it keeps: the Part 1 model's accuracy on the kept test rows against the majority baseline's accuracy on the same rows. This was written into the script before the run.
- **Random runs:** each strategy's gross P&L is compared with 1,000 random-direction runs on its own trade schedule.

## Caveats

- **Demo server.** Calendar, prices and costs all come from MetaQuotes-Demo. Importance labels are MetaQuotes' own and differ from other calendars.
- **Clock correction.** Without it, the news window would have been an hour early for seven months of every year. The correction is supported by the data shown above, but it is my finding, not something the terminal documents in the export.
- **Filter as a trade-list split.** The filter removes trades from the Part 2 trade list; it does not let a new trade start earlier in the freed-up time.
- **Overlapping targets** make fold accuracies noisier than their row counts suggest. No significance test was run beyond the random-run comparison.
- **No tuning.** The filter window, the four feature definitions, model settings, folds and purge were fixed in advance and not changed after seeing results.
- **Read-only.** MT5 was used only to read the calendar. No trade was placed, modified or closed. No existing data file or earlier report was modified (file hashes identical before and after).

## Raw output

### MetaEditor compile log (progress lines removed)

```
C:\Users\tanvi\AppData\Roaming\MetaQuotes\Terminal\D0E8209F77C8CF37AD8BF550E51FF075\MQL5\Scripts\ExportCalendar.mq5 : information: compiling C:\Users\tanvi\AppData\Roaming\MetaQuotes\Terminal\D0E8209F77C8CF37AD8BF550E51FF075\MQL5\Scripts\ExportCalendar.mq5
 : information: generating code
 : information: code generated
Result: 0 errors, 0 warnings, 1046 ms elapsed, cpu='X64 Regular'
```

### calendar_check.py

```
Rows: 33272
Date range (as exported): 2018-01-01 02:00:00 to 2026-12-23 20:00:00
Different events: 240

Rows per importance level:
importance
LOW         16602
MODERATE    11882
HIGH         4685
NONE          103

Rows per year, by importance:
importance  HIGH   LOW  MODERATE  NONE
year                                  
2018         521  1546      1333    10
2019         540  1809      1436    10
2020         539  1940      1328    10
2021         544  1912      1311    13
2022         530  1902      1286    13
2023         531  1891      1319    13
2024         504  1900      1314    11
2025         477  1840      1251    12
2026         499  1862      1304    11

15 most frequent HIGH-importance event names:
event_name
EIA Crude Oil Stocks Change             468
Initial Jobless Claims                  459
S&P Global Services PMI                 180
S&P Global Manufacturing PMI            179
Fed Chair Powell Speech                 112
10-Year Note Auction                    109
30-Year Bond Auction                    109
ISM Manufacturing PMI                   108
ISM Manufacturing Prices Paid           108
ISM Non-Manufacturing PMI               108
ISM Non-Manufacturing Prices Paid       108
JOLTS Job Openings                      108
Core Retail Sales m/m                   108
Retail Sales m/m                        108
Philadelphia Fed Manufacturing Index    108

Missing values (share of rows):
actual              0.0692
forecast            0.4024
previous            0.0691
revised_previous    0.7730

====================================================================================================
CLOCK CHECK: candle range around US CPI and Non-Farm Payrolls releases
====================================================================================================
Median relative range (1.0 = a normal candle). Offset 0 = the candle that contains the
release, +1 = the candle after it. If the clocks agree, the jump happens AT offset 0.
The number in [ ] is the number of release candles.

Non-Farm Payrolls: exported release times: {'14:30': 66, '15:30': 35}
Non-Farm Payrolls: corrected release times: {'15:30': 94, '14:30': 7}
CPI m/m: exported release times: {'14:30': 66, '15:30': 34}
CPI m/m: corrected release times: {'15:30': 94, '14:30': 6}

NFP + CPI, times AS EXPORTED:
              all [197]  winter (US and Europe on winter time) [70]  summer (US and Europe on summer time) [115]  US on summer time, Europe not yet [12]
offset_hours                                                                                                                                            
-3                 0.96                                        0.96                                         0.96                                    0.95
-2                 0.86                                        0.90                                         0.85                                    0.93
-1                 0.84                                        0.89                                         0.81                                    0.87
0                  1.34                                        3.35                                         0.97                                    2.72
1                  3.33                                        2.50                                         3.93                                    2.16
2                  2.43                                        2.21                                         2.75                                    2.00
3                  1.91                                        1.63                                         2.25                                    1.38

NFP + CPI, times AFTER the correction (+1 hour in European summer time):
              all [197]  winter (US and Europe on winter time) [70]  summer (US and Europe on summer time) [115]  US on summer time, Europe not yet [12]
offset_hours                                                                                                                                            
-3                 0.88                                        0.96                                         0.85                                    0.95
-2                 0.85                                        0.90                                         0.81                                    0.93
-1                 0.94                                        0.89                                         0.97                                    0.87
0                  3.63                                        3.35                                         3.93                                    2.72
1                  2.64                                        2.50                                         2.75                                    2.16
2                  2.21                                        2.21                                         2.25                                    2.00
3                  1.66                                        1.63                                         1.78                                    1.38

NFP + CPI + Initial Jobless Claims + Retail Sales, times AS EXPORTED:
              all [679]  winter (US and Europe on winter time) [234]  summer (US and Europe on summer time) [398]  US on summer time, Europe not yet [47]
offset_hours                                                                                                                                             
-3                 1.00                                         0.95                                         1.04                                    1.02
-2                 0.92                                         0.91                                         0.90                                    1.01
-1                 0.96                                         1.07                                         0.90                                    1.13
0                  1.42                                         2.28                                         1.09                                    1.96
1                  2.27                                         2.08                                         2.45                                    2.17
2                  2.09                                         1.97                                         2.21                                    1.89
3                  1.70                                         1.43                                         1.94                                    1.49

Same events, times AFTER the correction:
              all [680]  winter (US and Europe on winter time) [234]  summer (US and Europe on summer time) [399]  US on summer time, Europe not yet [47]
offset_hours                                                                                                                                             
-3                 0.92                                         0.95                                         0.90                                    1.02
-2                 0.92                                         0.91                                         0.90                                    1.01
-1                 1.08                                         1.07                                         1.09                                    1.13
0                  2.31                                         2.28                                         2.43                                    1.96
1                  2.16                                         2.08                                         2.21                                    2.17
2                  1.95                                         1.97                                         1.95                                    1.89
3                  1.49                                         1.43                                         1.51                                    1.49

All candles, for comparison: median relative range = 1.0

HIGH-importance events per server hour of day (corrected times):
server_time
0        2
1        4
2        3
3        3
5        8
9        1
10       1
14     189
15    2204
16     542
17    1240
18      68
19      45
20     248
21     120
22       3
23       4
```

### experiment3.py

```
High-impact USD events: 4685 from 2018-01-02 16:45:00 to 2026-12-23 17:30:00 (corrected server time)
Costs (0.01 lot): spread 0.15 USD per trade (x3 in server hours 23, 0, 1), slippage 0.06 USD, swap long -0.126 / short -0.046 USD per night, commission 0.

================================================================================================
STEP B (3a) - NO-TRADE FILTER AROUND HIGH-IMPACT USD NEWS (models not retrained)
================================================================================================
Removed vs kept trades (USD for a 0.01 lot; costs are positive numbers):
                                trades  win_rate_gross  win_rate_net  gross_usd  spread_cost  slippage_cost  swap_cost   net_usd  net_bps_per_trade  max_drawdown_usd
strategy          trades_set                                                                                                                                         
logistic          all (Part 2)    8542          0.5123        0.4919    1404.54       1618.5         512.52    108.648  -835.128            -0.3871          1256.162
                  removed         1760          0.4966        0.4841     854.24        310.8         105.60      9.168   428.672             0.1739           600.552
                  kept            6782          0.5164        0.4940     550.30       1307.7         406.92     99.480 -1263.800            -0.5326          1762.346
gradient_boosting all (Part 2)    8542          0.5057        0.4862     -71.42       1618.5         512.52    102.968 -2305.408            -1.0201          2342.082
                  removed         1760          0.4932        0.4807      89.76        310.8         105.60      8.768  -335.408            -1.3231           786.272
                  kept            6782          0.5090        0.4876    -161.18       1307.7         406.92     94.200 -1970.000            -0.9415          2109.740
always_long       all (Part 2)    8542          0.5094        0.4884    1114.32       1618.5         512.52    134.568 -1151.268            -0.5189          2308.238
                  removed         1760          0.4989        0.4852     -30.86        310.8         105.60     11.088  -458.348            -0.7583           948.718
                  kept            6782          0.5121        0.4892    1145.18       1307.7         406.92    123.480  -692.920            -0.4567          1514.060
random_direction  all (Part 2)    8542          0.5077        0.4882    2268.22       1618.5         512.52     88.968    48.232            -0.1403          1945.290
                  removed         1760          0.5062        0.4949     537.44        310.8         105.60      7.808   113.232             0.2997           587.500
                  kept            6782          0.5081        0.4864    1730.78       1307.7         406.92     81.160   -65.000            -0.2545          1660.138

Share of trades removed by the filter:
strategy
logistic             0.206
gradient_boosting    0.206
always_long          0.206
random_direction     0.206

Noise check on the KEPT trades: 1000 random-direction runs on the same trade schedule:
                   trades  gross_usd  random_gross_mean  random_gross_std  random_gross_95th  share_random_at_least_as_good  share_random_net_above_0
strategy                                                                                                                                             
logistic             6782     550.30           -48.0984         1275.6148           1978.805                          0.335                     0.061
gradient_boosting    6782    -161.18           -48.0984         1275.6148           1978.805                          0.543                     0.061
always_long          6782    1145.18           -48.0984         1275.6148           1978.805                          0.172                     0.061
random_direction     6782    1730.78           -48.0984         1275.6148           1978.805                          0.074                     0.061

Net USD per year (by exit date): all trades, removed trades, kept trades
      logistic_all  logistic_removed  logistic_kept  gradient_boosting_all  gradient_boosting_removed  gradient_boosting_kept  always_long_all  always_long_removed  always_long_kept  random_direction_all  random_direction_removed  random_direction_kept
year                                                                                                                                                                                                                                                        
2021        -88.09           -156.73          68.64                -493.87                    -396.35                  -97.52          -429.47              -236.51           -192.96                137.53                    154.55                 -17.02
2022       -306.32            -47.42        -258.89                -791.58                     -29.08                 -762.49          -481.74               -58.00           -423.73                 85.16                     42.32                  42.85
2023       -173.73              2.90        -176.62                  30.71                     -14.28                   45.00          -214.65                37.66           -252.30               -192.03                    -96.86                 -95.16
2024        183.78           -169.56         353.34                  54.70                    -147.62                  202.32           127.40               -65.96            193.36               -474.66                    134.04                -608.70
2025       -171.85            312.29        -484.14                 711.73                     577.31                  134.42          1138.81               498.93            639.88               -783.79                   -440.69                -343.10
2026       -278.93            487.20        -766.13               -1817.11                    -325.38                -1491.73         -1291.63              -634.46           -657.17               1276.01                    319.88                 956.13

Trades per year: all and kept
      logistic_all  logistic_kept  gradient_boosting_all  gradient_boosting_kept  always_long_all  always_long_kept  random_direction_all  random_direction_kept
year                                                                                                                                                            
2021          1430           1124                   1430                    1124             1430              1124                  1430                   1124
2022          1436           1147                   1436                    1147             1436              1147                  1436                   1147
2023          1430           1144                   1430                    1144             1430              1144                  1430                   1144
2024          1441           1152                   1441                    1152             1441              1152                  1441                   1152
2025          1431           1148                   1431                    1148             1431              1148                  1431                   1148
2026          1374           1067                   1374                    1067             1374              1067                  1374                   1067

Running the unchanged Part 1 walk-forward (for the fold-by-fold columns) ...
Test rows with a high-impact event in the window: 7100 of 33751 (0.2104)

Accuracy per fold of the Part 1 models on kept rows, removed rows and all rows:
      test_rows  kept_rows  logistic_kept  gradient_boosting_kept  majority_kept  logistic_removed  logistic_all  gradient_boosting_removed  gradient_boosting_all
fold                                                                                                                                                              
1          2795       2166         0.5189                  0.5046         0.4991            0.4626        0.5063                     0.4769                 0.4984
2          2873       2248         0.5236                  0.5107         0.4982            0.5440        0.5280                     0.5056                 0.5096
3          2820       2199         0.5007                  0.4811         0.4789            0.5008        0.5007                     0.4638                 0.4773
4          2861       2279         0.5195                  0.5046         0.4954            0.4983        0.5152                     0.4863                 0.5009
5          2816       2201         0.5134                  0.4830         0.4898            0.5041        0.5114                     0.4894                 0.4844
6          2842       2258         0.5461                  0.5177         0.5106            0.4692        0.5303                     0.4675                 0.5074
7          2816       2227         0.5240                  0.5240         0.5384            0.5195        0.5231                     0.5093                 0.5210
8          2878       2274         0.5387                  0.5427         0.5642            0.4901        0.5285                     0.5149                 0.5368
9          2791       2187         0.4952                  0.5117         0.5478            0.4917        0.4944                     0.4950                 0.5081
10         2864       2330         0.5103                  0.4983         0.5438            0.5581        0.5192                     0.6086                 0.5189
11         2723       2154         0.4930                  0.5046         0.5176            0.5431        0.5035                     0.4815                 0.4998
12         2672       2128         0.4967                  0.5089         0.4624            0.4816        0.4936                     0.4669                 0.5004

Pooled accuracy:
  logistic: kept rows 0.5153, removed rows 0.5048, all rows 0.5131
  gradient_boosting: kept rows 0.5077, removed rows 0.4963, all rows 0.5053
  majority: kept rows 0.5126, removed rows 0.5058, all rows 0.5111

Folds won vs the majority baseline on the kept rows:
  logistic: 7 of 12; from 2024-01: 1 of 6
  gradient_boosting: 6 of 12; from 2024-01: 1 of 6

================================================================================================
STEP C (3b) - CALENDAR FEATURES (27 + 4), same walk-forward
================================================================================================
Old features: 27  New features: 4  Total: 31
Saved: D:\Projects\gold-bot\data\dataset_cal.csv

New features, summary:
       cal_hours_to_next  cal_hours_since_last  cal_event_next_4h  cal_events_next_24h
count          47786.000             47786.000          47786.000            47786.000
mean              21.589                31.619              0.174                2.051
std               21.467                28.603              0.379                1.950
min                0.000                 0.083              0.000                0.000
25%                6.500                 7.500              0.000                0.000
50%               14.000                17.975              0.000                2.000
75%               28.000                72.000              0.000                3.000
max               72.000                72.000              1.000               10.000

Folds:
 fold test_start  n_test
    1 2021-01-01    2795
    2 2021-07-01    2873
    3 2022-01-01    2820
    4 2022-07-01    2861
    5 2023-01-01    2816
    6 2023-07-01    2842
    7 2024-01-01    2816
    8 2024-07-01    2878
    9 2025-01-01    2791
   10 2025-07-01    2864
   11 2026-01-01    2723
   12 2026-07-01    2672

Per fold: accuracy
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1        0.5030             0.4937    0.4962    0.4941          0.5059
2        0.5256             0.5124    0.5078    0.4936          0.5064
3        0.5004             0.4872    0.4823    0.4926          0.5074
4        0.5114             0.5033    0.4869    0.4900          0.5100
5        0.5096             0.4879    0.4982    0.4943          0.5057
6        0.5274             0.5021    0.5004    0.4968          0.5032
7        0.5270             0.5277    0.5334    0.5078          0.4922
8        0.5295             0.5400    0.5573    0.5003          0.4997
9        0.5030             0.5138    0.5518    0.5088          0.4912
10       0.5203             0.5213    0.5461    0.4997          0.5003
11       0.5057             0.5079    0.5079    0.4917          0.5083
12       0.4996             0.5004    0.4618    0.4918          0.5082

Per fold: balanced_accuracy
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1        0.5049             0.4951       0.5    0.4941          0.5059
2        0.5214             0.5083       0.5    0.4934          0.5066
3        0.5066             0.4925       0.5    0.4920          0.5080
4        0.5174             0.5085       0.5    0.4897          0.5103
5        0.5102             0.4884       0.5    0.4943          0.5057
6        0.5273             0.5020       0.5    0.4968          0.5032
7        0.5223             0.5183       0.5    0.5057          0.4943
8        0.5159             0.5315       0.5    0.4938          0.5062
9        0.4886             0.4987       0.5    0.5030          0.4970
10       0.5079             0.5020       0.5    0.4952          0.5048
11       0.5025             0.5062       0.5    0.4917          0.5083
12       0.5190             0.5120       0.5    0.4889          0.5111

Per fold: auc
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1        0.5091             0.5225       0.5    0.4848          0.5152
2        0.5270             0.5096       0.5    0.4980          0.5020
3        0.4934             0.4895       0.5    0.5022          0.4978
4        0.5116             0.5076       0.5    0.5042          0.4958
5        0.5080             0.5017       0.5    0.4830          0.5170
6        0.5367             0.5046       0.5    0.4915          0.5085
7        0.5298             0.5233       0.5    0.5161          0.4839
8        0.5195             0.5444       0.5    0.4875          0.5125
9        0.4872             0.5155       0.5    0.5007          0.4993
10       0.5076             0.5070       0.5    0.4909          0.5091
11       0.5037             0.5124       0.5    0.4992          0.5008
12       0.5166             0.5178       0.5    0.4930          0.5070

Per fold: train_accuracy
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1        0.5411             0.6414    0.5231    0.4869          0.5131
2        0.5311             0.5910    0.5187    0.4882          0.5118
3        0.5318             0.6243    0.5170    0.4888          0.5112
4        0.5266             0.6167    0.5128    0.4893          0.5107
5        0.5261             0.6149    0.5098    0.4895          0.5105
6        0.5236             0.5951    0.5086    0.4899          0.5101
7        0.5253             0.5594    0.5079    0.4906          0.5094
8        0.5254             0.5941    0.5101    0.4919          0.5081
9        0.5268             0.5920    0.5137    0.4926          0.5074
10       0.5275             0.5909    0.5164    0.4937          0.5063
11       0.5266             0.5901    0.5185    0.4942          0.5058
12       0.5263             0.5867    0.5178    0.4940          0.5060

Per fold: bps_per_trade
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1         -0.60              -1.42     -1.48      0.48           -0.48
2          1.63               0.79      0.66     -0.01            0.01
3         -0.36              -0.53     -0.66     -0.90            0.90
4          1.41              -0.41      0.08      0.19           -0.19
5         -0.22              -0.60      0.71      0.78           -0.78
6          1.28               0.46      0.81     -0.22            0.22
7          1.57               0.75      1.56      0.48           -0.48
8          1.05               2.23      1.59      0.08           -0.08
9         -0.83              -0.52      3.15      1.53           -1.53
10         1.58               0.59      3.30      1.03           -1.03
11        -1.28              -2.25     -0.92     -0.55            0.55
12         0.65               0.09     -2.07     -0.04            0.04

Per fold: accuracy on the 20% most confident predictions
model  logistic  gradient_boosting
fold                              
1        0.5027             0.5420
2        0.5200             0.5235
3        0.4681             0.5089
4        0.4878             0.4895
5        0.4991             0.5080
6        0.5475             0.5141
7        0.5613             0.5258
8        0.5486             0.5712
9        0.5269             0.5520
10       0.5445             0.5375
11       0.5211             0.5064
12       0.4869             0.4963

Overall (all test blocks pooled):
                   n_test  accuracy  balanced_accuracy     auc  mean_train_accuracy  bps_per_trade  top20_accuracy
model                                                                                                             
logistic            33751    0.5137             0.5096  0.5079               0.5282         0.5014          0.5181
gradient_boosting   33751    0.5083             0.5048  0.5088               0.5997        -0.0550          0.5231
majority            33751    0.5111             0.5000  0.5000               0.5145         0.5809             NaN
momentum            33751    0.4968             0.4965  0.4978               0.4908         0.2414             NaN
mean_reversion      33751    0.5032             0.5035  0.5022               0.5092        -0.2414             NaN

Folds where the model beats a baseline (accuracy), out of 12
  logistic beats majority: 7
  logistic beats momentum: 11
  logistic beats mean_reversion: 8
  gradient_boosting beats majority: 5
  gradient_boosting beats momentum: 9
  gradient_boosting beats mean_reversion: 5

Sanity check: gradient boosting trained on shuffled labels (seed 42)
 fold test_start  accuracy  share_predicted_up
    1 2021-01-01    0.4980              0.9889
    2 2021-07-01    0.5019              0.9621
    3 2022-01-01    0.4869              0.9734
    4 2022-07-01    0.4848              0.9287
    5 2023-01-01    0.4954              0.8629
    6 2023-07-01    0.4986              0.9518
    7 2024-01-01    0.5263              0.8622
    8 2024-07-01    0.5625              0.9510
    9 2025-01-01    0.5460              0.9577
   10 2025-07-01    0.5468              0.9979
   11 2026-01-01    0.5090              0.9871
   12 2026-07-01    0.4611              0.9708
Overall shuffled-label accuracy: 0.5101
Overall share of y == 1 in the test blocks: 0.5111

Permutation importance, gradient boosting, last fold (test from 2026-07-01), top 10:
                      mean_accuracy_drop     std
dist_low_120                      0.0061  0.0037
dist_prev_day_low                 0.0054  0.0026
cal_hours_since_last              0.0050  0.0022
ret_24                            0.0049  0.0029
macd_hist                         0.0039  0.0061
close_vs_sma_20                   0.0036  0.0019
hour                              0.0034  0.0021
lower_wick                        0.0033  0.0032
day_of_week                       0.0028  0.0019
vol_24                            0.0027  0.0032

OLD (27) vs NEW (27 + 4 calendar), all 12 folds pooled (bps per trade is before costs):
                            accuracy  balanced_accuracy     auc  bps_per_trade folds_won_vs_majority
model             features                                                                          
gradient_boosting old         0.5053             0.5019  0.5062        -0.3211               5 of 12
                  new         0.5083             0.5048  0.5088        -0.0550               5 of 12
logistic          old         0.5131             0.5087  0.5067         0.3158               7 of 12
                  new         0.5137             0.5096  0.5079         0.5014               7 of 12
majority          old         0.5111             0.5000  0.5000         0.5809                     -
                  new         0.5111             0.5000  0.5000         0.5809                     -

OLD vs NEW, the 6 folds from 2024-01 onwards:
                            accuracy  balanced_accuracy     auc  bps_per_trade folds_won_vs_majority
model             features                                                                          
gradient_boosting old         0.5145             0.5070  0.5111        -0.1931                1 of 6
                  new         0.5188             0.5113  0.5172         0.1728                1 of 6
logistic          old         0.5107             0.5015  0.5031         0.0620                1 of 6
                  new         0.5145             0.5062  0.5060         0.4721                1 of 6
majority          old         0.5272             0.5000  0.5000         1.1447                     -
                  new         0.5272             0.5000  0.5000         1.1447                     -

Saved: D:\Projects\gold-bot\data\oos_predictions_cal.csv (33751 rows)

Backtest on the new predictions (same rules and costs):
                                         trades  win_rate_gross  win_rate_net  gross_usd  spread_cost  slippage_cost  swap_cost   net_usd  net_bps_per_trade  max_drawdown_usd
strategy                                                                                                                                                                      
logistic (27 + 4 features)               8542.0          0.5145        0.4940    1640.04       1618.5         512.52    109.688  -600.668            -0.3631          1357.868
logistic (27 features, Part 2)           8542.0          0.5123        0.4919    1404.54       1618.5         512.52    108.648  -835.128            -0.3871          1256.162
gradient_boosting (27 + 4 features)      8542.0          0.5062        0.4875    -401.52       1618.5         512.52    105.128 -2637.668            -1.2563          2719.120
gradient_boosting (27 features, Part 2)  8542.0          0.5057        0.4862     -71.42       1618.5         512.52    102.968 -2305.408            -1.0201          2342.082

Noise check: 1000 random-direction runs on the same trade schedule:
                                     trades  gross_usd  random_gross_mean  random_gross_std  random_gross_95th  share_random_at_least_as_good  share_random_net_above_0
strategy                                                                                                                                                               
logistic (27 + 4 features)           8542.0    1640.04            70.5516         1503.1294           2581.486                          0.152                     0.086
gradient_boosting (27 + 4 features)  8542.0    -401.52            70.5516         1503.1294           2581.486                          0.614                     0.086

Net USD per year, new predictions:
      logistic  gradient_boosting
year                             
2021    -84.13            -452.97
2022   -418.96            -765.96
2023   -219.87            -194.33
2024     55.80             -43.14
2025    232.51            -155.39
2026   -166.03           -1025.89

================================================================================================
PASS RULE
================================================================================================
All three must be true: >= 9 of 12 folds won vs majority, >= 4 of 6 folds from 2024-01,
and gross backtest better than 95% of random runs (share at least as good < 5%).

       step             model  folds_won_of_12  rule1_ge_9  folds_won_2024_of_6  rule2_ge_4  gross_usd  net_usd  share_random_as_good  rule3_lt_5pct         result
  3a filter          logistic                7       False                    1       False     550.30 -1263.80                 0.335          False no improvement
  3a filter gradient_boosting                6       False                    1       False    -161.18 -1970.00                 0.543          False no improvement
3b features          logistic                7       False                    1       False    1640.04  -600.67                 0.152          False no improvement
3b features gradient_boosting                5       False                    1       False    -401.52 -2637.67                 0.614          False no improvement

Saved: D:\Projects\gold-bot\data\backtest_equity_exp3.png
```


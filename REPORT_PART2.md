# Gold Bot – Report Part 2: Costs, backtest and other-market features

Date: 2026-12-24
**Server for all data and all costs: MetaQuotes-Demo** (a demo server; a real broker's prices, spreads and swaps will differ)
Scripts: `broker_info.py`, `pull_markets.py`, `backtest.py`, `features_x.py`, `walk_forward_x.py` (plus `walk_forward.py`, now also saving predictions)

## Verdict

**1. Does any strategy make money after costs? No.**

- Every model strategy lost money after costs, with the old and with the new features. On a 0.01 lot over 2021–2026 the eight model results range from -$53 to -$3,992.
- Costs are about $2,240 per 8,542 trades (about $0.26 per trade). The best model gross result was $2,076, which does not cover them.
- The only positive net number in the whole report is **random direction with seed 42: +$48**. That is luck: across 1,000 random seeds the average net result was -$2,152 and only 8.6% ended above zero.
- The model results are not distinguishable from that luck. Random trading has a gross P&L standard deviation of about $1,504 on this trade schedule. The logistic model's gross $1,405 (old features) was matched or beaten by 18.8% of random runs, and its $2,076 (new features) by 10.1%.

**2. Did the other-market features improve out-of-sample results? Slightly on paper, but it is not stable and looks like noise.**

- Logistic accuracy went from 51.31% to 51.73% (+0.42 points) and gradient boosting from 50.53% to 50.88% (+0.35 points). The majority baseline is 51.11%.
- Folds won against the majority baseline did not improve: logistic 7 of 12 before and after, gradient boosting 5 of 12 before and 4 of 12 after.
- From 2024-01 onwards both models still lose to the majority baseline (52.72%) and win only 1 of 6 folds, with old and with new features.
- Logistic with new features was more accurate than with old features in only 6 of 12 folds.
- The two models disagree about whether the features help in money terms: logistic gross went from $1,405 to $2,076, gradient boosting from -$71 to -$1,755.

Nothing here is tradeable. No profit is promised or implied.

## Leakage and cost-bug checks

Nothing crossed the alarm levels, so no leak hunt was triggered, but these were checked anyway:

- **Accuracy:** highest pooled accuracy is 51.73%, far below 56%.
- **Shuffled labels with the new features:** 50.98%, against 51.11% of test rows being "up". The model again predicts "up" almost every time, which is the expected no-bug result.
- **Refactor check:** `walk_forward.py` was restructured so the same test can be reused. Its output is identical to Part 1 line by line, apart from the new "saved predictions" line.
- **Other-market alignment:** all files come from one server; each gold candle only receives other-market candles with a time stamp at or before its own (`merge_asof`, backward, 2-hour tolerance).
- **Backtest:** no strategy is "very profitable". Always-long and random use exactly the same trade schedule and costs as the models.

## Step A – Broker information

Account: demo, currency USD. Gold symbol: `XAUUSD` (saved in `data/broker_info.json`).

| Field | Value |
|---|---|
| name | XAUUSD |
| point | 0.01 |
| digits | 2 |
| trade_contract_size | 100 |
| spread (current) | 15 points |
| swap_mode | 1 (points) |
| swap_long | -12.6 |
| swap_short | -4.6 |
| swap_rollover3days | 3 (Wednesday) |
| volume_min | 0.01 |
| volume_step | 0.01 |
| trade_stops_level | 0 |

### Other markets on this server

| Market | Result | Exact symbol |
|---|---|---|
| EURUSD | Found | `EURUSD` |
| USDJPY | Found | `USDJPY` |
| USDCNH | Found | `USDCNH` |
| XAGUSD (silver) | Found | `XAGUSD` |
| XPTUSD (platinum) | Found | `XPTUSD` |
| S&P 500 index | Found | `US500` (trading disabled, history available; `US500M` also exists) |
| Dollar index | Not found | – |
| Crude oil | Not found | – |
| BTCUSD | Not found | – |
| VIX | Not found | – |
| US 10-year yield | Not found | – |

The server lists 13,087 symbols, of which 12,921 are US stocks and ETFs. Several tickers match the wanted names by prefix but are something else, and were ignored: `DX` (Dynex Capital), `USDX` (an ETF), `WTI` (W&T Offshore), `VIXM` and `VIXY` (VIX-futures ETFs, not the index), `TNXT` and `TNXP`.

## Step B – Data from one server

`data/source.txt` contains `MetaQuotes-Demo`. This is the same server the gold data came from, so gold was not pulled again.

| Symbol | Rows | From | To | File |
|---|---|---|---|---|
| EURUSD | 50,000 | 2018-12-06 11:00 | 2026-12-24 12:00 | `data/eurusd_h1.csv` |
| USDJPY | 50,000 | 2018-12-06 14:00 | 2026-12-24 12:00 | `data/usdjpy_h1.csv` |
| USDCNH | 50,000 | 2018-12-06 04:00 | 2026-12-24 12:00 | `data/usdcnh_h1.csv` |
| XAGUSD | 50,000 | 2018-07-12 09:00 | 2026-12-24 12:00 | `data/xagusd_h1.csv` |
| XPTUSD | 50,000 | 2018-07-10 03:00 | 2026-12-24 12:00 | `data/xptusd_h1.csv` |
| US500 | 50,000 | 2018-05-07 22:00 | 2026-12-24 12:00 | `data/us500_h1.csv` |

The three currency pairs start in December 2018, about five months after the gold dataset, so their features are missing for about 5% of rows.

## Step C – Backtest

Out-of-sample period 2021-01-04 to 2026-12-24. Decide at the close of candle t, enter at the open of t+1, exit at the close of t+4, one position at a time, 0.01 lot (1 ounce).

### Cost assumptions (0.01 lot)

| Cost | Value |
|---|---|
| Spread | 15 points = $0.15 per trade (current spread 15, median non-zero historical spread 5; the larger is used) |
| Wide-spread hours | Spread x3 = $0.45 if the entry or exit candle is in server hour 23, 0 or 1 |
| Slippage | 3 points per side = $0.06 per trade |
| Swap | Mode 1 (points), converted exactly: long -$0.126, short -$0.046 per night, x3 on the Wednesday rollover |
| Commission | 0 (the symbol data has no commission field) |

### Results with the old 27 features

| Strategy | Trades | Win rate (gross) | Win rate (net) | Gross USD | Spread | Slippage | Swap | Net USD | Net bps per trade | Max drawdown USD |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic | 8,542 | 51.23% | 49.19% | +1,404.54 | 1,618.50 | 512.52 | 108.65 | **-835.13** | -0.39 | 1,256.16 |
| Gradient boosting | 8,542 | 50.57% | 48.62% | -71.42 | 1,618.50 | 512.52 | 102.97 | **-2,305.41** | -1.02 | 2,342.08 |
| Logistic, 0.55/0.45 only | 2,357 | 52.61% | 50.74% | -371.60 | 476.55 | 141.42 | 47.19 | **-1,036.76** | -1.61 | 1,493.44 |
| Gradient boosting, 0.55/0.45 only | 3,396 | 50.91% | 48.97% | -1,144.92 | 673.20 | 203.76 | 66.45 | **-2,088.33** | -1.92 | 2,281.79 |
| Always long | 8,542 | 50.94% | 48.84% | +1,114.32 | 1,618.50 | 512.52 | 134.57 | **-1,151.27** | -0.52 | 2,308.24 |
| Random direction (seed 42) | 8,542 | 50.77% | 48.82% | +2,268.22 | 1,618.50 | 512.52 | 88.97 | **+48.23** | -0.14 | 1,945.29 |

Net bps per trade is the average of each trade's net P&L divided by its own entry value, so its sign can differ from the USD total when the price level changes a lot (as it does for random direction).

### Net USD per year, old features

| Year | Logistic | Gradient boosting | Logistic 0.55/0.45 | Gradient boosting 0.55/0.45 | Always long | Random |
|---|---|---|---|---|---|---|
| 2021 | -88.09 | -493.87 | -102.73 | -407.83 | -429.47 | +137.53 |
| 2022 | -306.32 | -791.58 | -228.09 | -318.76 | -481.74 | +85.16 |
| 2023 | -173.73 | +30.71 | -153.58 | +60.16 | -214.65 | -192.03 |
| 2024 | +183.78 | +54.70 | -222.48 | +15.07 | +127.40 | -474.66 |
| 2025 | -171.85 | +711.73 | +135.43 | +49.39 | +1,138.81 | -783.79 |
| 2026 | -278.93 | -1,817.11 | -465.31 | -1,486.37 | -1,291.63 | +1,276.01 |

Trades and gross P&L per year are in the raw output at the end.

### Noise check: 1,000 random-direction runs on the same trade schedule

| | Gross USD | Net USD |
|---|---|---|
| Mean | +70.55 | -2,152.26 |
| Standard deviation | 1,503.88 | 1,503.85 |
| 5th percentile | -2,541.72 | -4,762.77 |
| Median | +66.77 | -2,156.18 |
| 95th percentile | +2,581.49 | +359.52 |

- 8.6% of random runs ended with a net profit.
- Old features: 18.8% of random runs had a gross result at least as good as logistic, and 52.5% at least as good as gradient boosting.
- New features: 10.1% for logistic and 90.1% for gradient boosting.

Charts: `data/backtest_equity.png` (old features) and `data/backtest_equity_x.png` (new features), gross and net equity per strategy.

## Step D – Experiment 1: other-market features

20 new features: log returns over 1, 4 and 24 bars for each of the 6 markets (18), plus the 4-bar and 24-bar change of the gold/silver ratio (2). Total 47 features on the same 47,786 rows.

**Warning printed by the script:** the feature count is high for this data size. The first training set has 14,035 rows, roughly 3,509 independent ones because targets overlap 4 candles, which is about 75 independent rows per feature.

### Old vs new, all 12 folds pooled

| Model | Features | Accuracy | Balanced accuracy | AUC | bps per trade (no costs) | Folds won vs majority |
|---|---|---|---|---|---|---|
| Logistic | Old (27) | 51.31% | 50.87% | 0.5067 | +0.32 | 7 of 12 |
| Logistic | New (47) | 51.73% | 51.34% | 0.5132 | +0.60 | 7 of 12 |
| Gradient boosting | Old (27) | 50.53% | 50.19% | 0.5062 | -0.32 | 5 of 12 |
| Gradient boosting | New (47) | 50.88% | 50.51% | 0.5129 | -0.36 | 4 of 12 |
| Majority baseline | – | 51.11% | 50.00% | 0.5000 | +0.58 | – |

### Old vs new, folds from 2024-01 onwards only

| Model | Features | Accuracy | Balanced accuracy | AUC | bps per trade (no costs) | Folds won vs majority |
|---|---|---|---|---|---|---|
| Logistic | Old (27) | 51.07% | 50.15% | 0.5031 | +0.06 | 1 of 6 |
| Logistic | New (47) | 51.94% | 51.15% | 0.5119 | +0.34 | 1 of 6 |
| Gradient boosting | Old (27) | 51.45% | 50.70% | 0.5111 | -0.19 | 1 of 6 |
| Gradient boosting | New (47) | 51.41% | 50.48% | 0.5134 | -0.57 | 1 of 6 |
| Majority baseline | – | 52.72% | 50.00% | 0.5000 | +1.14 | – |

### Accuracy per fold, old vs new

| Fold | Test start | Logistic old | Logistic new | Gradient boosting old | Gradient boosting new | Majority |
|---|---|---|---|---|---|---|
| 1 | 2021-01-01 | 50.63% | 50.34% | 49.84% | 48.52% | 49.62% |
| 2 | 2021-07-01 | 52.80% | 53.08% | 50.96% | 50.78% | 50.78% |
| 3 | 2022-01-01 | 50.07% | 50.46% | 47.73% | 48.90% | 48.23% |
| 4 | 2022-07-01 | 51.52% | 52.39% | 50.09% | 51.24% | 48.69% |
| 5 | 2023-01-01 | 51.14% | 50.85% | 48.44% | 49.15% | 49.82% |
| 6 | 2023-07-01 | 53.03% | 51.90% | 50.74% | 53.52% | 50.04% |
| 7 | 2024-01-01 | 52.31% | 53.12% | 52.10% | 52.24% | 53.34% |
| 8 | 2024-07-01 | 52.85% | 52.85% | 53.68% | 54.20% | 55.73% |
| 9 | 2025-01-01 | 49.44% | 51.77% | 50.81% | 51.59% | 55.18% |
| 10 | 2025-07-01 | 51.92% | 53.98% | 51.89% | 52.37% | 54.61% |
| 11 | 2026-01-01 | 50.35% | 50.35% | 49.98% | 49.36% | 50.79% |
| 12 | 2026-07-01 | 49.36% | 49.33% | 50.04% | 48.39% | 46.18% |

New features were more accurate than old in 6 of 12 folds for logistic and 8 of 12 for gradient boosting.

Other numbers with the new features: mean train accuracy 53.38% (logistic) and 61.13% (gradient boosting, so it overfits more than before); accuracy on the 20% most confident predictions 51.97% and 53.44%. Full per-fold tables are in the raw output.

### Backtest with the new 47 features

| Strategy | Trades | Win rate (gross) | Win rate (net) | Gross USD | Spread | Slippage | Swap | Net USD | Net bps per trade | Max drawdown USD |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic | 8,542 | 51.92% | 49.85% | +2,076.30 | 1,618.50 | 512.52 | 107.13 | **-161.85** | +0.00 | 1,534.91 |
| Gradient boosting | 8,542 | 50.85% | 48.81% | -1,754.98 | 1,618.50 | 512.52 | 105.53 | **-3,991.53** | -1.53 | 4,133.77 |
| Logistic, 0.55/0.45 only | 3,178 | 51.51% | 49.78% | -513.80 | 631.80 | 190.68 | 60.54 | **-1,396.82** | -1.33 | 2,271.52 |
| Gradient boosting, 0.55/0.45 only | 4,078 | 52.21% | 50.37% | +1,087.74 | 812.10 | 244.68 | 84.36 | **-53.40** | -0.34 | 849.60 |
| Always long | 8,542 | 50.94% | 48.84% | +1,114.32 | 1,618.50 | 512.52 | 134.57 | **-1,151.27** | -0.52 | 2,308.24 |
| Random direction (seed 42) | 8,542 | 50.77% | 48.82% | +2,268.22 | 1,618.50 | 512.52 | 88.97 | **+48.23** | -0.14 | 1,945.29 |

### Net USD per year, new features

| Year | Logistic | Gradient boosting | Logistic 0.55/0.45 | Gradient boosting 0.55/0.45 |
|---|---|---|---|---|
| 2021 | -63.47 | -363.91 | -248.13 | -204.68 |
| 2022 | +171.70 | -538.84 | -108.21 | -234.58 |
| 2023 | -283.81 | -208.07 | -247.79 | +7.42 |
| 2024 | -7.72 | +11.94 | +183.37 | +215.01 |
| 2025 | +429.65 | -927.29 | -431.21 | +139.53 |
| 2026 | -408.21 | -1,965.37 | -544.85 | +23.89 |

## Assumptions and caveats

- **Demo server.** All prices, spreads and swaps are from MetaQuotes-Demo. A real broker will differ, and real fills are worse than a simulation.
- **Spread.** The 15-point spread is one snapshot of the current symbol spread, taken on 24 December. The historical spread column is unreliable (median 5 points, 6.6% zeros), which is why the larger value is used.
- **Fills.** The simulation enters exactly at the candle open and exits exactly at the candle close, plus fixed slippage. No requotes or missed fills.
- **Exit hour.** For the wide-spread rule, the exit hour is the hour of the exit candle (candle t+4).
- **Swap.** A swap is charged for each server midnight strictly inside the holding period; the night ending Wednesday counts three times.
- **Commission.** Assumed 0, because symbol information has no commission field. A real account may charge one.
- **Gap rule.** Decisions exist only where Part 1's dataset has a row, which already excludes horizons longer than 6 hours.
- **Noise check.** This was added beyond the brief, to show how large pure luck is. It was not used to change any setting.
- **No tuning.** Model settings, folds, purge and the 0.55/0.45 thresholds are fixed and were not changed after seeing results.
- **Read-only.** MT5 was used only to read symbol information and price history. No trade was placed, modified or closed. `data/xauusd_h1.csv`, `data/xauusd_h1_clean.csv` and `data/dataset.csv` were not modified.

## Raw script output

### broker_info.py

```
Server: MetaQuotes-Demo
Account currency: USD
Demo account: True
Symbols on this server: 13087

Gold candidates: ['XAUUSD']

Gold symbol info:
  name: XAUUSD
  point: 0.01
  digits: 2
  trade_contract_size: 100.0
  spread: 15
  swap_mode: 1
  swap_long: -12.6
  swap_short: -4.6
  swap_rollover3days: 3
  volume_min: 0.01
  volume_step: 0.01
  trade_stops_level: 0

Other markets:
  FOUND     EURUSD: EURUSD = Euro vs US Dollar  [path Forex\EURUSD, tradable: True]  (all matches: ['EURUSD'])
  FOUND     USDJPY: USDJPY = US Dollar vs Yen  [path Forex\USDJPY, tradable: True]  (all matches: ['USDJPY'])
  FOUND     USDCNH: USDCNH = US Dollar vs Chinese Yuan  [path Forex\USDCNH, tradable: True]  (all matches: ['USDCNH'])
  NOT FOUND Dollar index  (ignored stock/ETF tickers: ['DXD', 'DXJ', 'DX', 'DX-PC', 'DXC', 'DXCM', 'DXLG', 'DXPE', 'DXYZ', 'USDX', 'DXST', 'DXR', 'DXIV', 'DXUV', 'DXF', 'DX-PD'])
  FOUND     XAGUSD: XAGUSD = Silver vs US Dollar  [path Metals\XAGUSD, tradable: True]  (all matches: ['XAGUSD'])
  FOUND     XPTUSD: XPTUSD = Platinum vs US Dollar  [path Metals\XPTUSD, tradable: True]  (all matches: ['XPTUSD'])
  FOUND     S&P 500: US500 = US SPX 500 Index  [path Indexes\US500, tradable: False]  (all matches: ['US500', 'US500M'])
  NOT FOUND Crude oil  (ignored stock/ETF tickers: ['WTID', 'WTI', 'WTIP', 'WTIU'])
  NOT FOUND BTCUSD
  NOT FOUND VIX  (ignored stock/ETF tickers: ['VIXM', 'VIXY'])
  NOT FOUND US 10-year yield  (ignored stock/ETF tickers: ['TNXT', 'TNXP'])

Saved: D:\Projects\gold-bot\data\broker_info.json
```

### pull_markets.py

```
Server: MetaQuotes-Demo
Saved: D:\Projects\gold-bot\data\source.txt
Same server as the existing gold data: gold is NOT pulled again.

Other markets:
  EURUSD (EURUSD): 50000 rows, 2018-12-06 11:00:00 to 2026-12-24 12:00:00 -> eurusd_h1.csv
  USDJPY (USDJPY): 50000 rows, 2018-12-06 14:00:00 to 2026-12-24 12:00:00 -> usdjpy_h1.csv
  USDCNH (USDCNH): 50000 rows, 2018-12-06 04:00:00 to 2026-12-24 12:00:00 -> usdcnh_h1.csv
  XAGUSD (XAGUSD): 50000 rows, 2018-07-12 09:00:00 to 2026-12-24 12:00:00 -> xagusd_h1.csv
  XPTUSD (XPTUSD): 50000 rows, 2018-07-10 03:00:00 to 2026-12-24 12:00:00 -> xptusd_h1.csv
  US500 (S&P 500): 50000 rows, 2018-05-07 22:00:00 to 2026-12-24 12:00:00 -> us500_h1.csv
```

### walk_forward.py (unchanged results, now saves predictions)

```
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
1        0.5063             0.4984    0.4962    0.4941          0.5059
2        0.5280             0.5096    0.5078    0.4936          0.5064
3        0.5007             0.4773    0.4823    0.4926          0.5074
4        0.5152             0.5009    0.4869    0.4900          0.5100
5        0.5114             0.4844    0.4982    0.4943          0.5057
6        0.5303             0.5074    0.5004    0.4968          0.5032
7        0.5231             0.5210    0.5334    0.5078          0.4922
8        0.5285             0.5368    0.5573    0.5003          0.4997
9        0.4944             0.5081    0.5518    0.5088          0.4912
10       0.5192             0.5189    0.5461    0.4997          0.5003
11       0.5035             0.4998    0.5079    0.4917          0.5083
12       0.4936             0.5004    0.4618    0.4918          0.5082

Per fold: balanced_accuracy
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1        0.5082             0.4998       0.5    0.4941          0.5059
2        0.5238             0.5061       0.5    0.4934          0.5066
3        0.5071             0.4826       0.5    0.4920          0.5080
4        0.5214             0.5063       0.5    0.4897          0.5103
5        0.5120             0.4849       0.5    0.4943          0.5057
6        0.5301             0.5073       0.5    0.4968          0.5032
7        0.5176             0.5115       0.5    0.5057          0.4943
8        0.5148             0.5276       0.5    0.4938          0.5062
9        0.4802             0.4936       0.5    0.5030          0.4970
10       0.5020             0.4988       0.5    0.4952          0.5048
11       0.4999             0.4983       0.5    0.4917          0.5083
12       0.5143             0.5116       0.5    0.4889          0.5111

Per fold: auc
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1        0.5122             0.5219       0.5    0.4848          0.5152
2        0.5277             0.5062       0.5    0.4980          0.5020
3        0.4916             0.4883       0.5    0.5022          0.4978
4        0.5130             0.5208       0.5    0.5042          0.4958
5        0.5070             0.4962       0.5    0.4830          0.5170
6        0.5319             0.5093       0.5    0.4915          0.5085
7        0.5229             0.5111       0.5    0.5161          0.4839
8        0.5116             0.5308       0.5    0.4875          0.5125
9        0.4786             0.5123       0.5    0.5007          0.4993
10       0.5205             0.5042       0.5    0.4909          0.5091
11       0.5030             0.5090       0.5    0.4992          0.5008
12       0.5140             0.5126       0.5    0.4930          0.5070

Per fold: train_accuracy
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1        0.5389             0.6362    0.5231    0.4869          0.5131
2        0.5291             0.6006    0.5187    0.4882          0.5118
3        0.5326             0.6228    0.5170    0.4888          0.5112
4        0.5272             0.6146    0.5128    0.4893          0.5107
5        0.5261             0.6076    0.5098    0.4895          0.5105
6        0.5245             0.5874    0.5086    0.4899          0.5101
7        0.5268             0.5564    0.5079    0.4906          0.5094
8        0.5274             0.5933    0.5101    0.4919          0.5081
9        0.5302             0.5909    0.5137    0.4926          0.5074
10       0.5272             0.5867    0.5164    0.4937          0.5063
11       0.5267             0.5873    0.5185    0.4942          0.5058
12       0.5260             0.5877    0.5178    0.4940          0.5060

Per fold: bps_per_trade
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1         -0.47              -1.38     -1.48      0.48           -0.48
2          1.51               0.18      0.66     -0.01            0.01
3         -0.01              -1.41     -0.66     -0.90            0.90
4          1.33              -0.02      0.08      0.19           -0.19
5         -0.46              -0.83      0.71      0.78           -0.78
6          1.44               0.74      0.81     -0.22            0.22
7          1.31               0.22      1.56      0.48           -0.48
8          1.02               2.10      1.59      0.08           -0.08
9         -1.09              -0.57      3.15      1.53           -1.53
10         0.86               1.13      3.30      1.03           -1.03
11        -2.15              -3.07     -0.92     -0.55            0.55
12         0.32              -1.19     -2.07     -0.04            0.04

Per fold: accuracy on the 20% most confident predictions
model  logistic  gradient_boosting
fold                              
1        0.5027             0.5510
2        0.5322             0.5183
3        0.4752             0.4982
4        0.4983             0.5192
5        0.5009             0.5187
6        0.5440             0.5194
7        0.5400             0.5115
8        0.5295             0.5590
9        0.5179             0.5412
10       0.5497             0.5079
11       0.5174             0.4899
12       0.4775             0.4869

Overall (all test blocks pooled):
                   n_test  accuracy  balanced_accuracy     auc  mean_train_accuracy  bps_per_trade  top20_accuracy
model                                                                                                             
logistic            33751    0.5131             0.5087  0.5067               0.5286         0.3158          0.5157
gradient_boosting   33751    0.5053             0.5019  0.5062               0.5976        -0.3211          0.5187
majority            33751    0.5111             0.5000  0.5000               0.5145         0.5809             NaN
momentum            33751    0.4968             0.4965  0.4978               0.4908         0.2414             NaN
mean_reversion      33751    0.5032             0.5035  0.5022               0.5092        -0.2414             NaN

Folds where the model beats a baseline (accuracy), out of 12
  logistic beats majority: 7
  logistic beats momentum: 11
  logistic beats mean_reversion: 9
  gradient_boosting beats majority: 5
  gradient_boosting beats momentum: 9
  gradient_boosting beats mean_reversion: 6

Sanity check: gradient boosting trained on shuffled labels (seed 42)
 fold test_start  accuracy  share_predicted_up
    1 2021-01-01    0.4980              0.9889
    2 2021-07-01    0.5037              0.9729
    3 2022-01-01    0.4879              0.9723
    4 2022-07-01    0.4974              0.8301
    5 2023-01-01    0.4957              0.8952
    6 2023-07-01    0.4979              0.9666
    7 2024-01-01    0.5245              0.8590
    8 2024-07-01    0.5573              0.9972
    9 2025-01-01    0.5457              0.9746
   10 2025-07-01    0.5457              0.9920
   11 2026-01-01    0.5101              0.9860
   12 2026-07-01    0.4637              0.9742
Overall shuffled-label accuracy: 0.5109
Overall share of y == 1 in the test blocks: 0.5111

Permutation importance, gradient boosting, last fold (test from 2026-07-01), top 10:
                   mean_accuracy_drop     std
rsi_14                         0.0073  0.0054
dist_low_120                   0.0072  0.0042
volume_ratio                   0.0061  0.0043
lower_wick                     0.0057  0.0032
day_of_week                    0.0054  0.0016
dist_prev_day_low              0.0046  0.0023
close_vs_sma_20                0.0046  0.0031
hour                           0.0038  0.0026
ret_72                         0.0033  0.0028
ret_2                          0.0031  0.0024

Saved: D:\Projects\gold-bot\data\oos_predictions.csv (33751 rows)
Saved: D:\Projects\gold-bot\data\walk_forward.png
```

### backtest.py (old features)

```
Data and costs from server: MetaQuotes-Demo
Predictions file: D:\Projects\gold-bot\data\oos_predictions.csv
Out-of-sample period: 2021-01-04 01:00:00 to 2026-12-24 08:00:00

Cost assumptions for a 0.01 lot:
  current spread 15 points, median non-zero historical spread 5 points -> using 15 points
  spread per trade:   0.1500 USD (x3 if entry or exit is in server hours [23, 0, 1])
  slippage per trade: 0.0600 USD (3 points per side)
  swap per night:     long -0.1260 USD, short -0.0460 USD (triple on MT5 weekday 3; 3 = Wednesday)
  swap mode 1 (points per night): converted exactly
  commission: 0 (no commission field in the symbol data)

Summary (USD for a 0.01 lot; costs are shown as positive numbers):
                         trades  win_rate_gross  win_rate_net  gross_usd  spread_cost  slippage_cost  swap_cost   net_usd  net_bps_per_trade  max_drawdown_usd
strategy                                                                                                                                                      
logistic                   8542          0.5123        0.4919    1404.54      1618.50         512.52    108.648  -835.128            -0.3871          1256.162
gradient_boosting          8542          0.5057        0.4862     -71.42      1618.50         512.52    102.968 -2305.408            -1.0201          2342.082
logistic_55_45             2357          0.5261        0.5074    -371.60       476.55         141.42     47.194 -1036.764            -1.6111          1493.440
gradient_boosting_55_45    3396          0.5091        0.4897   -1144.92       673.20         203.76     66.454 -2088.334            -1.9224          2281.792
always_long                8542          0.5094        0.4884    1114.32      1618.50         512.52    134.568 -1151.268            -0.5189          2308.238
random_direction           8542          0.5077        0.4882    2268.22      1618.50         512.52     88.968    48.232            -0.1403          1945.290

Results per year (by exit date): trades, gross USD, net USD

logistic:
      trades  gross_usd  net_usd
year                            
2021    1430     289.49   -88.09
2022    1436      70.61  -306.32
2023    1430     202.07  -173.73
2024    1441     560.70   183.78
2025    1431     204.72  -171.85
2026    1374      76.95  -278.93

gradient_boosting:
      trades  gross_usd  net_usd
year                            
2021    1430    -116.37  -493.87
2022    1436    -413.93  -791.58
2023    1430     405.55    30.71
2024    1441     430.98    54.70
2025    1431    1087.74   711.73
2026    1374   -1465.39 -1817.11

logistic_55_45:
      trades  gross_usd  net_usd
year                            
2021     627      68.16  -102.73
2022     469    -102.15  -228.09
2023     293     -70.86  -153.58
2024     246    -149.02  -222.48
2025     338     237.77   135.43
2026     384    -355.50  -465.31

gradient_boosting_55_45:
      trades  gross_usd  net_usd
year                            
2021     732    -205.78  -407.83
2022     715    -124.98  -318.76
2023     471     187.70    60.16
2024     299     106.42    15.07
2025     513     196.69    49.39
2026     666   -1304.97 -1486.37

always_long:
      trades  gross_usd  net_usd
year                            
2021    1430     -47.81  -429.47
2022    1436     -99.29  -481.74
2023    1430     166.19  -214.65
2024    1441     508.72   127.40
2025    1431    1518.58  1138.81
2026    1374    -932.07 -1291.63

random_direction:
      trades  gross_usd  net_usd
year                            
2021    1430     512.07   137.53
2022    1436     460.57    85.16
2023    1430     182.41  -192.03
2024    1441     -98.86  -474.66
2025    1431    -411.06  -783.79
2026    1374    1623.09  1276.01

Noise check: 1000 random-direction runs on the same trade schedule (USD)
       gross_usd  net_usd
count    1000.00  1000.00
mean       70.55 -2152.26
std      1503.88  1503.85
min     -4800.10 -7022.65
5%      -2541.72 -4762.77
50%        66.77 -2156.18
95%      2581.49   359.52
max      5042.80  2820.01
  logistic: gross 1404.54 USD; 18.8% of random runs did at least as well
  gradient_boosting: gross -71.42 USD; 52.5% of random runs did at least as well
  share of random runs with net P&L above 0: 8.6%

Saved: D:\Projects\gold-bot\data\backtest_equity.png
```

### features_x.py

```
Server: MetaQuotes-Demo
Other markets used: EURUSD, USDJPY, USDCNH, XAGUSD, XPTUSD, US500

Old features: 27
New features: 20
Total features: 47
New feature names: eurusd_ret_1, eurusd_ret_4, eurusd_ret_24, usdjpy_ret_1, usdjpy_ret_4, usdjpy_ret_24, usdcnh_ret_1, usdcnh_ret_4, usdcnh_ret_24, xagusd_ret_1, xagusd_ret_4, xagusd_ret_24, gold_silver_ratio_chg_4, gold_silver_ratio_chg_24, xptusd_ret_1, xptusd_ret_4, xptusd_ret_24, us500_ret_1, us500_ret_4, us500_ret_24

Rows: 47786 (same as dataset.csv)

Share of missing values per new feature:
eurusd_ret_1                0.0501
eurusd_ret_4                0.0502
eurusd_ret_24               0.0506
usdjpy_ret_1                0.0502
usdjpy_ret_4                0.0503
usdjpy_ret_24               0.0507
usdcnh_ret_1                0.0502
usdcnh_ret_4                0.0503
usdcnh_ret_24               0.0507
xagusd_ret_1                0.0016
xagusd_ret_4                0.0017
xagusd_ret_24               0.0021
gold_silver_ratio_chg_4     0.0017
gold_silver_ratio_chg_24    0.0021
xptusd_ret_1                0.0008
xptusd_ret_4                0.0009
xptusd_ret_24               0.0013
us500_ret_1                 0.0188
us500_ret_4                 0.0188
us500_ret_24                0.0188

Saved: D:\Projects\gold-bot\data\dataset_x.csv
```

### walk_forward_x.py

```
Old feature count: 27
New feature count: 47
Rows: 47786; rows in the first training set: 14035
Roughly independent rows in the first training set (targets overlap 4 candles): 3509
That is about 75 independent rows per feature.
WARNING: the feature count is high for this data size. With a signal this weak, extra features mostly give the models more noise to fit.

==============================================================================
FULL REPORT WITH OLD + NEW FEATURES
==============================================================================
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
1        0.5034             0.4852    0.4962    0.4941          0.5059
2        0.5308             0.5078    0.5078    0.4936          0.5064
3        0.5046             0.4890    0.4823    0.4926          0.5074
4        0.5239             0.5124    0.4869    0.4900          0.5100
5        0.5085             0.4915    0.4982    0.4943          0.5057
6        0.5190             0.5352    0.5004    0.4968          0.5032
7        0.5312             0.5224    0.5334    0.5078          0.4922
8        0.5285             0.5420    0.5573    0.5003          0.4997
9        0.5177             0.5159    0.5518    0.5088          0.4912
10       0.5398             0.5237    0.5461    0.4997          0.5003
11       0.5035             0.4936    0.5079    0.4917          0.5083
12       0.4933             0.4839    0.4618    0.4918          0.5082

Per fold: balanced_accuracy
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1        0.5052             0.4865       0.5    0.4941          0.5059
2        0.5267             0.5042       0.5    0.4934          0.5066
3        0.5102             0.4953       0.5    0.4920          0.5080
4        0.5290             0.5163       0.5    0.4897          0.5103
5        0.5091             0.4919       0.5    0.4943          0.5057
6        0.5189             0.5351       0.5    0.4968          0.5032
7        0.5247             0.5092       0.5    0.5057          0.4943
8        0.5151             0.5318       0.5    0.4938          0.5062
9        0.5082             0.5049       0.5    0.5030          0.4970
10       0.5248             0.4938       0.5    0.4952          0.5048
11       0.5007             0.4920       0.5    0.4917          0.5083
12       0.5108             0.4998       0.5    0.4889          0.5111

Per fold: auc
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1        0.5017             0.5088       0.5    0.4848          0.5152
2        0.5409             0.5115       0.5    0.4980          0.5020
3        0.5084             0.5045       0.5    0.5022          0.4978
4        0.5291             0.5282       0.5    0.5042          0.4958
5        0.5065             0.4982       0.5    0.4830          0.5170
6        0.5206             0.5436       0.5    0.4915          0.5085
7        0.5313             0.5316       0.5    0.5161          0.4839
8        0.5161             0.5507       0.5    0.4875          0.5125
9        0.4952             0.5102       0.5    0.5007          0.4993
10       0.5330             0.4958       0.5    0.4909          0.5091
11       0.4980             0.4953       0.5    0.4992          0.5008
12       0.5241             0.5173       0.5    0.4930          0.5070

Per fold: train_accuracy
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1        0.5440             0.6558    0.5231    0.4869          0.5131
2        0.5357             0.6377    0.5187    0.4882          0.5118
3        0.5357             0.6381    0.5170    0.4888          0.5112
4        0.5355             0.6131    0.5128    0.4893          0.5107
5        0.5344             0.6130    0.5098    0.4895          0.5105
6        0.5295             0.6097    0.5086    0.4899          0.5101
7        0.5325             0.5731    0.5079    0.4906          0.5094
8        0.5325             0.6065    0.5101    0.4919          0.5081
9        0.5336             0.6055    0.5137    0.4926          0.5074
10       0.5310             0.5896    0.5164    0.4937          0.5063
11       0.5311             0.5986    0.5185    0.4942          0.5058
12       0.5301             0.5951    0.5178    0.4940          0.5060

Per fold: bps_per_trade
model  logistic  gradient_boosting  majority  momentum  mean_reversion
fold                                                                  
1         -0.52              -1.44     -1.48      0.48           -0.48
2          1.81               0.18      0.66     -0.01            0.01
3          0.23              -0.30     -0.66     -0.90            0.90
4          2.65               0.33      0.08      0.19           -0.19
5         -0.01              -1.38      0.71      0.78           -0.78
6          0.88               1.61      0.81     -0.22            0.22
7          1.65               0.87      1.56      0.48           -0.48
8          0.81               1.87      1.59      0.08           -0.08
9         -0.60              -1.02      3.15      1.53           -1.53
10         2.53               1.13      3.30      1.03           -1.03
11        -2.75              -3.01     -0.92     -0.55            0.55
12         0.25              -3.55     -2.07     -0.04            0.04

Per fold: accuracy on the 20% most confident predictions
model  logistic  gradient_boosting
fold                              
1        0.5206             0.5188
2        0.5496             0.5617
3        0.4628             0.4982
4        0.4965             0.5385
5        0.5044             0.5027
6        0.5246             0.5475
7        0.5702             0.5684
8        0.5503             0.5938
9        0.4659             0.5233
10       0.5707             0.5567
11       0.5064             0.4972
12       0.5112             0.5000

Overall (all test blocks pooled):
                   n_test  accuracy  balanced_accuracy     auc  mean_train_accuracy  bps_per_trade  top20_accuracy
model                                                                                                             
logistic            33751    0.5173             0.5134  0.5132               0.5338         0.5993          0.5197
gradient_boosting   33751    0.5088             0.5051  0.5129               0.6113        -0.3606          0.5344
majority            33751    0.5111             0.5000  0.5000               0.5145         0.5809             NaN
momentum            33751    0.4968             0.4965  0.4978               0.4908         0.2414             NaN
mean_reversion      33751    0.5032             0.5035  0.5022               0.5092        -0.2414             NaN

Folds where the model beats a baseline (accuracy), out of 12
  logistic beats majority: 7
  logistic beats momentum: 12
  logistic beats mean_reversion: 8
  gradient_boosting beats majority: 4
  gradient_boosting beats momentum: 8
  gradient_boosting beats mean_reversion: 7

Sanity check: gradient boosting trained on shuffled labels (seed 42)
 fold test_start  accuracy  share_predicted_up
    1 2021-01-01    0.4995              0.9932
    2 2021-07-01    0.5030              0.9373
    3 2022-01-01    0.4844              0.9858
    4 2022-07-01    0.4869              0.8623
    5 2023-01-01    0.4876              0.8210
    6 2023-07-01    0.5063              0.9448
    7 2024-01-01    0.5249              0.8572
    8 2024-07-01    0.5598              0.9934
    9 2025-01-01    0.5450              0.9789
   10 2025-07-01    0.5468              0.9979
   11 2026-01-01    0.5068              0.9864
   12 2026-07-01    0.4633              0.9581
Overall shuffled-label accuracy: 0.5098
Overall share of y == 1 in the test blocks: 0.5111

Permutation importance, gradient boosting, last fold (test from 2026-07-01), top 10:
                 mean_accuracy_drop     std
rsi_14                       0.0024  0.0036
us500_ret_1                  0.0016  0.0009
us500_ret_24                 0.0015  0.0041
vol_72                       0.0008  0.0027
ret_72                       0.0005  0.0038
ret_24                       0.0002  0.0021
eurusd_ret_4                 0.0002  0.0030
day_of_week                  0.0000  0.0021
close_vs_sma_20              0.0000  0.0019
after_gap                    0.0000  0.0000

==============================================================================
OLD vs NEW, all 12 folds pooled (bps per trade is before costs)
==============================================================================
                            accuracy  balanced_accuracy     auc  bps_per_trade folds_won_vs_majority
model             features                                                                          
gradient_boosting old         0.5053             0.5019  0.5062        -0.3211               5 of 12
                  new         0.5088             0.5051  0.5129        -0.3606               4 of 12
logistic          old         0.5131             0.5087  0.5067         0.3158               7 of 12
                  new         0.5173             0.5134  0.5132         0.5993               7 of 12
majority          old         0.5111             0.5000  0.5000         0.5809                     -
                  new         0.5111             0.5000  0.5000         0.5809                     -

==============================================================================
OLD vs NEW, folds from 2024-01 onwards only
==============================================================================
                            accuracy  balanced_accuracy     auc  bps_per_trade folds_won_vs_majority
model             features                                                                          
gradient_boosting old         0.5145             0.5070  0.5111        -0.1931                1 of 6
                  new         0.5141             0.5048  0.5134        -0.5657                1 of 6
logistic          old         0.5107             0.5015  0.5031         0.0620                1 of 6
                  new         0.5194             0.5115  0.5119         0.3441                1 of 6
majority          old         0.5272             0.5000  0.5000         1.1447                     -
                  new         0.5272             0.5000  0.5000         1.1447                     -

Accuracy per fold, old vs new:
      logistic_old  gradient_boosting_old  logistic_new  gradient_boosting_new  majority
fold                                                                                    
1           0.5063                 0.4984        0.5034                 0.4852    0.4962
2           0.5280                 0.5096        0.5308                 0.5078    0.5078
3           0.5007                 0.4773        0.5046                 0.4890    0.4823
4           0.5152                 0.5009        0.5239                 0.5124    0.4869
5           0.5114                 0.4844        0.5085                 0.4915    0.4982
6           0.5303                 0.5074        0.5190                 0.5352    0.5004
7           0.5231                 0.5210        0.5312                 0.5224    0.5334
8           0.5285                 0.5368        0.5285                 0.5420    0.5573
9           0.4944                 0.5081        0.5177                 0.5159    0.5518
10          0.5192                 0.5189        0.5398                 0.5237    0.5461
11          0.5035                 0.4998        0.5035                 0.4936    0.5079
12          0.4936                 0.5004        0.4933                 0.4839    0.4618
  logistic: new features more accurate than old in 6 of 12 folds
  gradient_boosting: new features more accurate than old in 8 of 12 folds

Saved: D:\Projects\gold-bot\data\oos_predictions_x.csv (33751 rows)
Saved: D:\Projects\gold-bot\data\walk_forward_x.png
```

### backtest.py data/oos_predictions_x.csv (new features)

```
Data and costs from server: MetaQuotes-Demo
Predictions file: data\oos_predictions_x.csv
Out-of-sample period: 2021-01-04 01:00:00 to 2026-12-24 08:00:00

Cost assumptions for a 0.01 lot:
  current spread 15 points, median non-zero historical spread 5 points -> using 15 points
  spread per trade:   0.1500 USD (x3 if entry or exit is in server hours [23, 0, 1])
  slippage per trade: 0.0600 USD (3 points per side)
  swap per night:     long -0.1260 USD, short -0.0460 USD (triple on MT5 weekday 3; 3 = Wednesday)
  swap mode 1 (points per night): converted exactly
  commission: 0 (no commission field in the symbol data)

Summary (USD for a 0.01 lot; costs are shown as positive numbers):
                         trades  win_rate_gross  win_rate_net  gross_usd  spread_cost  slippage_cost  swap_cost   net_usd  net_bps_per_trade  max_drawdown_usd
strategy                                                                                                                                                      
logistic                   8542          0.5192        0.4985    2076.30       1618.5         512.52    107.128  -161.848             0.0047          1534.912
gradient_boosting          8542          0.5085        0.4881   -1754.98       1618.5         512.52    105.528 -3991.528            -1.5345          4133.772
logistic_55_45             3178          0.5151        0.4978    -513.80        631.8         190.68     60.538 -1396.818            -1.3287          2271.518
gradient_boosting_55_45    4078          0.5221        0.5037    1087.74        812.1         244.68     84.364   -53.404            -0.3387           849.602
always_long                8542          0.5094        0.4884    1114.32       1618.5         512.52    134.568 -1151.268            -0.5189          2308.238
random_direction           8542          0.5077        0.4882    2268.22       1618.5         512.52     88.968    48.232            -0.1403          1945.290

Results per year (by exit date): trades, gross USD, net USD

logistic:
      trades  gross_usd  net_usd
year                            
2021    1430     314.59   -63.47
2022    1436     548.55   171.70
2023    1430      91.51  -283.81
2024    1441     369.36    -7.72
2025    1431     805.42   429.65
2026    1374     -53.13  -408.21

gradient_boosting:
      trades  gross_usd  net_usd
year                            
2021    1430      13.75  -363.91
2022    1436    -161.03  -538.84
2023    1430     167.17  -208.07
2024    1441     388.06    11.94
2025    1431    -550.80  -927.29
2026    1374   -1612.13 -1965.37

logistic_55_45:
      trades  gross_usd  net_usd
year                            
2021     702     -55.01  -248.13
2022     625      61.65  -108.21
2023     437    -124.58  -247.79
2024     372     290.28   183.37
2025     501    -290.18  -431.21
2026     541    -395.96  -544.85

gradient_boosting_55_45:
      trades  gross_usd  net_usd
year                            
2021     975      65.61  -204.68
2022     810     -11.97  -234.58
2023     518     154.84     7.42
2024     347     321.72   215.01
2025     743     348.76   139.53
2026     685     208.78    23.89

always_long:
      trades  gross_usd  net_usd
year                            
2021    1430     -47.81  -429.47
2022    1436     -99.29  -481.74
2023    1430     166.19  -214.65
2024    1441     508.72   127.40
2025    1431    1518.58  1138.81
2026    1374    -932.07 -1291.63

random_direction:
      trades  gross_usd  net_usd
year                            
2021    1430     512.07   137.53
2022    1436     460.57    85.16
2023    1430     182.41  -192.03
2024    1441     -98.86  -474.66
2025    1431    -411.06  -783.79
2026    1374    1623.09  1276.01

Noise check: 1000 random-direction runs on the same trade schedule (USD)
       gross_usd  net_usd
count    1000.00  1000.00
mean       70.55 -2152.26
std      1503.88  1503.85
min     -4800.10 -7022.65
5%      -2541.72 -4762.77
50%        66.77 -2156.18
95%      2581.49   359.52
max      5042.80  2820.01
  logistic: gross 2076.30 USD; 10.1% of random runs did at least as well
  gradient_boosting: gross -1754.98 USD; 90.1% of random runs did at least as well
  share of random runs with net P&L above 0: 8.6%

Saved: data\backtest_equity_x.png
```


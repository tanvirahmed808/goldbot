# Gold Bot – Report Part 1: Can we predict XAUUSD 4 hours ahead?

Date: 2026-12-24
Data: `data/xauusd_h1_clean.csv`, 50,000 H1 candles from the MetaQuotes-Demo server, broker server time
Question: is the close 4 candles ahead higher than the current close?
Scripts: `features.py`, `make_dataset.py`, `baseline.py`, `walk_forward.py`

## Verdict

**Neither model is meaningfully better than the naive baselines out of sample. This is a coin flip, and nothing here is tradeable.**

- **Logistic regression:** 51.31% walk-forward accuracy against 51.11% for "always predict the majority class". That is 0.20 percentage points better, which is inside the noise. It beat the majority baseline in 7 of 12 folds.
- **Gradient boosting:** 50.53%, which is 0.58 points *worse* than the majority baseline. It beat it in 5 of 12 folds.
- **Money measure:** logistic made +0.32 basis points per trade before costs; gradient boosting lost 0.32. Simply being long every time made +0.58. At the current price, 0.32 basis points is about $0.12 per ounce, less than the 15-point ($0.15) spread on the latest candles of this feed, so costs would more than erase it.
- **Stability:** not stable. Logistic ranged from 49.4% to 53.0% across folds and was below 50% in 2 of 12. Gradient boosting ranged from 47.7% to 53.7%.
- **Overfitting:** gradient boosting scored about 60% on its training data and 50.5% on test, a gap of about 9 points. Logistic had a gap of about 1.6 points.

There is one faint pattern worth noting without over-reading it: logistic was above 50% in 10 of 12 folds and its balanced accuracy was 50.87% overall. That is too small and too unstable to trade, and it has not been tested for statistical significance.

## Leakage check

Overall walk-forward accuracy is 51.3% and 50.5%, well under the 56% alarm level, so nothing suggests look-ahead. The shuffled-label check agrees: gradient boosting trained on shuffled labels scored 51.09%, the same as the share of "up" candles in the test blocks (51.11%). With shuffled labels the model predicts "up" almost every time (83% to 100% of rows per fold), so it simply reproduces the majority baseline. That is the expected result when there is no bug.

## Step A – Features

27 features, each using only candles up to and including the current one. The spread column is not used.

| Group | Features |
|---|---|
| Log returns | `ret_1`, `ret_2`, `ret_4`, `ret_8`, `ret_24`, `ret_72` |
| Trend | `close_vs_sma_20`, `close_vs_sma_50`, `close_vs_sma_200`, `sma_20_slope` |
| Oscillators | `rsi_14`, `macd_hist` |
| Volatility | `atr_14`, `vol_24`, `vol_72` |
| Candle shape | `range`, `body`, `upper_wick`, `lower_wick` |
| Levels (in ATRs) | `dist_prev_day_high`, `dist_prev_day_low`, `dist_high_120`, `dist_low_120` |
| Volume | `volume_ratio` |
| Time and gaps | `hour`, `day_of_week`, `after_gap` |

## Step B – Dataset

| Item | Value |
|---|---|
| Candles read | 50,000 |
| Dropped: no 4 future candles | 4 |
| Dropped: horizon longer than 6 hours | 2,020 |
| Dropped: warm-up rows | 199 |
| Rows in `data/dataset.csv` | 47,786 |
| Date range | 2018-07-09 01:00 to 2026-12-24 08:00 |
| Share of y = 1 (up) | 51.46% |

The three drop reasons overlap, so they do not add up to the difference.

| Year | Rows | Share up |
|---|---|---|
| 2018 | 2,732 | 50.40% |
| 2019 | 5,631 | 51.78% |
| 2020 | 5,672 | 53.76% |
| 2021 | 5,668 | 50.21% |
| 2022 | 5,681 | 48.46% |
| 2023 | 5,658 | 49.93% |
| 2024 | 5,694 | 54.55% |
| 2025 | 5,655 | 54.89% |
| 2026 | 5,395 | 48.51% |

## Step C – Single split

Train: 31,038 rows up to 2023-12-29 (last 4 rows purged). Test: 16,744 rows from 2024-01-02. Share up: train 50.79%, test 52.72%.

| Model | Train accuracy | Test accuracy | Balanced accuracy | ROC AUC |
|---|---|---|---|---|
| Majority class | 50.79% | 52.72% | 50.00% | 0.5000 |
| Momentum | 49.06% | 50.01% | 49.86% | 0.4999 |
| Mean reversion | 50.94% | 49.99% | 50.14% | 0.5001 |
| Logistic regression | 52.68% | 50.74% | 50.39% | 0.5033 |
| Gradient boosting | 55.64% | 50.93% | 50.44% | 0.5065 |

Both models are below the majority baseline on this split. Confusion matrices are in the raw output at the end.

## Step D – Walk-forward

12 test blocks of 6 months, from 2021-01-01 to 2026-12-24, 33,751 test rows in total. Expanding training window, 4-row purge, scaler and model refitted in every fold.

### Overall (all test blocks pooled)

| Model | Accuracy | Balanced accuracy | ROC AUC | Mean train accuracy | bps per trade (no costs) | Accuracy, top 20% confident |
|---|---|---|---|---|---|---|
| Logistic regression | 51.31% | 50.87% | 0.5067 | 52.86% | +0.32 | 51.57% |
| Gradient boosting | 50.53% | 50.19% | 0.5062 | 59.76% | -0.32 | 51.87% |
| Majority class | 51.11% | 50.00% | 0.5000 | 51.45% | +0.58 | n/a |
| Momentum | 49.68% | 49.65% | 0.4978 | 49.08% | +0.24 | n/a |
| Mean reversion | 50.32% | 50.35% | 0.5022 | 50.92% | -0.24 | n/a |

### Accuracy per fold

| Fold | Test start | Rows | Logistic | Gradient boosting | Majority | Momentum | Mean reversion |
|---|---|---|---|---|---|---|---|
| 1 | 2021-01-01 | 2,795 | 50.63% | 49.84% | 49.62% | 49.41% | 50.59% |
| 2 | 2021-07-01 | 2,873 | 52.80% | 50.96% | 50.78% | 49.36% | 50.64% |
| 3 | 2022-01-01 | 2,820 | 50.07% | 47.73% | 48.23% | 49.26% | 50.74% |
| 4 | 2022-07-01 | 2,861 | 51.52% | 50.09% | 48.69% | 49.00% | 51.00% |
| 5 | 2023-01-01 | 2,816 | 51.14% | 48.44% | 49.82% | 49.43% | 50.57% |
| 6 | 2023-07-01 | 2,842 | 53.03% | 50.74% | 50.04% | 49.68% | 50.32% |
| 7 | 2024-01-01 | 2,816 | 52.31% | 52.10% | 53.34% | 50.78% | 49.22% |
| 8 | 2024-07-01 | 2,878 | 52.85% | 53.68% | 55.73% | 50.03% | 49.97% |
| 9 | 2025-01-01 | 2,791 | 49.44% | 50.81% | 55.18% | 50.88% | 49.12% |
| 10 | 2025-07-01 | 2,864 | 51.92% | 51.89% | 54.61% | 49.97% | 50.03% |
| 11 | 2026-01-01 | 2,723 | 50.35% | 49.98% | 50.79% | 49.17% | 50.83% |
| 12 | 2026-07-01 | 2,672 | 49.36% | 50.04% | 46.18% | 49.18% | 50.82% |

Logistic beat the majority baseline in every fold from 2021 to 2023 and in the last one, but lost to it in all five folds from 2024-01 to 2026-06. In the 2024–2025 uptrend, "always up" was simply the better call.

### Folds won (accuracy, out of 12)

| Model | vs majority | vs momentum | vs mean reversion |
|---|---|---|---|
| Logistic regression | 7 | 11 | 9 |
| Gradient boosting | 5 | 9 | 6 |

### Basis points per trade, before costs, per fold

| Fold | Logistic | Gradient boosting | Majority | Momentum | Mean reversion |
|---|---|---|---|---|---|
| 1 | -0.47 | -1.38 | -1.48 | +0.48 | -0.48 |
| 2 | +1.51 | +0.18 | +0.66 | -0.01 | +0.01 |
| 3 | -0.01 | -1.41 | -0.66 | -0.90 | +0.90 |
| 4 | +1.33 | -0.02 | +0.08 | +0.19 | -0.19 |
| 5 | -0.46 | -0.83 | +0.71 | +0.78 | -0.78 |
| 6 | +1.44 | +0.74 | +0.81 | -0.22 | +0.22 |
| 7 | +1.31 | +0.22 | +1.56 | +0.48 | -0.48 |
| 8 | +1.02 | +2.10 | +1.59 | +0.08 | -0.08 |
| 9 | -1.09 | -0.57 | +3.15 | +1.53 | -1.53 |
| 10 | +0.86 | +1.13 | +3.30 | +1.03 | -1.03 |
| 11 | -2.15 | -3.07 | -0.92 | -0.55 | +0.55 |
| 12 | +0.32 | -1.19 | -2.07 | -0.04 | +0.04 |

### Accuracy on the 20% most confident predictions, per fold

| Fold | Logistic | Gradient boosting |
|---|---|---|
| 1 | 50.27% | 55.10% |
| 2 | 53.22% | 51.83% |
| 3 | 47.52% | 49.82% |
| 4 | 49.83% | 51.92% |
| 5 | 50.09% | 51.87% |
| 6 | 54.40% | 51.94% |
| 7 | 54.00% | 51.15% |
| 8 | 52.95% | 55.90% |
| 9 | 51.79% | 54.12% |
| 10 | 54.97% | 50.79% |
| 11 | 51.74% | 48.99% |
| 12 | 47.75% | 48.69% |

Being more confident did not make the models reliably more accurate: 51.57% and 51.87% overall.

### Sanity check: gradient boosting with shuffled training labels (seed 42)

| Fold | Accuracy | Share predicted up |
|---|---|---|
| 1 | 49.80% | 98.89% |
| 2 | 50.37% | 97.29% |
| 3 | 48.79% | 97.23% |
| 4 | 49.74% | 83.01% |
| 5 | 49.57% | 89.52% |
| 6 | 49.79% | 96.66% |
| 7 | 52.45% | 85.90% |
| 8 | 55.73% | 99.72% |
| 9 | 54.57% | 97.46% |
| 10 | 54.57% | 99.20% |
| 11 | 51.01% | 98.60% |
| 12 | 46.37% | 97.42% |

Overall 51.09%, against 51.11% of test rows being "up".

### Permutation importance, gradient boosting, last fold (test from 2026-07-01)

| Feature | Mean accuracy drop | Std |
|---|---|---|
| `rsi_14` | 0.0073 | 0.0054 |
| `dist_low_120` | 0.0072 | 0.0042 |
| `volume_ratio` | 0.0061 | 0.0043 |
| `lower_wick` | 0.0057 | 0.0032 |
| `day_of_week` | 0.0054 | 0.0016 |
| `dist_prev_day_low` | 0.0046 | 0.0023 |
| `close_vs_sma_20` | 0.0046 | 0.0031 |
| `hour` | 0.0038 | 0.0026 |
| `ret_72` | 0.0033 | 0.0028 |
| `ret_2` | 0.0031 | 0.0024 |

Every value is under one percentage point and close to its own standard deviation, on a model that scored 50.04% on this block. These rankings are mostly noise and should not guide feature choices.

### Chart

`data/walk_forward.png` – accuracy per fold for both models and the three baselines.

## Caveats

- Targets overlap (each looks 4 candles ahead), so neighbouring rows are not independent. The effective sample is smaller than the 33,751 test rows suggest, which makes small differences even less trustworthy.
- No statistical significance test was run.
- "Basis points per trade" assumes a new 4-hour trade at every candle with no spread, commission or slippage.
- A target with `future_ret` exactly 0 counts as "down", as specified.
- This is MetaQuotes-Demo data. A real broker's prices, spreads and session hours may differ.
- No settings were tuned and nothing was changed after seeing test results.
- No MT5 connection was made, no trade was placed, and the two input CSV files were not modified (file hashes identical before and after).

## Raw script output

### features.py

```
Rows: 50000
Feature count: 27
Features: ret_1, ret_2, ret_4, ret_8, ret_24, ret_72, close_vs_sma_20, close_vs_sma_50, close_vs_sma_200, sma_20_slope, rsi_14, macd_hist, atr_14, vol_24, vol_72, range, body, upper_wick, lower_wick, dist_prev_day_high, dist_prev_day_low, dist_high_120, dist_low_120, volume_ratio, hour, day_of_week, after_gap

NaN per feature (warm-up rows at the start of the data):
ret_1                   1
ret_2                   2
ret_4                   4
ret_8                   8
ret_24                 24
ret_72                 72
close_vs_sma_20        19
close_vs_sma_50        49
close_vs_sma_200      199
sma_20_slope           24
rsi_14                 14
macd_hist               0
atr_14                 13
vol_24                 24
vol_72                 72
range                   0
body                    0
upper_wick              0
lower_wick              0
dist_prev_day_high     22
dist_prev_day_low      22
dist_high_120         119
dist_low_120          119
volume_ratio           23
hour                    0
day_of_week             0
after_gap               0
```

### make_dataset.py

```
Feature count: 27
Candles read: 50000

Rows dropped:
  no 4 future candles:         4
  horizon longer than 6 hours: 2020
  warm-up (NaN features):      199

Saved: D:\Projects\gold-bot\data\dataset.csv
Rows: 47786
Date range: 2018-07-09 01:00:00 to 2026-12-24 08:00:00
Share of y == 1 overall: 0.5146

Share of y == 1 per year:
      rows  share_up
year                
2018  2732    0.5040
2019  5631    0.5178
2020  5672    0.5376
2021  5668    0.5021
2022  5681    0.4846
2023  5658    0.4993
2024  5694    0.5455
2025  5655    0.5489
2026  5395    0.4851
```

### baseline.py

```
Features: 27
Train: 31038 rows, 2018-07-09 01:00:00 to 2023-12-29 15:00:00
Test:  16744 rows, 2024-01-02 01:00:00 to 2026-12-24 08:00:00
Share of y == 1: train 0.5079, test 0.5272

Results (test = 2024-01-01 onwards):
                   train_accuracy  test_accuracy  balanced_accuracy     auc
model                                                                      
majority                   0.5079         0.5272             0.5000  0.5000
momentum                   0.4906         0.5001             0.4986  0.4999
mean_reversion             0.5094         0.4999             0.5014  0.5001
logistic                   0.5268         0.5074             0.5039  0.5033
gradient_boosting          0.5564         0.5093             0.5044  0.5065

Confusion matrices on the test set
(rows = actual, columns = predicted; order is [down, up])

majority:
             pred_down  pred_up
actual_down          0     7917
actual_up            0     8827

momentum:
             pred_down  pred_up
actual_down       3732     4185
actual_up         4185     4642

mean_reversion:
             pred_down  pred_up
actual_down       4185     3732
actual_up         4642     4185

logistic:
             pred_down  pred_up
actual_down       3479     4438
actual_up         3810     5017

gradient_boosting:
             pred_down  pred_up
actual_down       3277     4640
actual_up         3576     5251
```

### walk_forward.py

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

Saved: D:\Projects\gold-bot\data\walk_forward.png
```


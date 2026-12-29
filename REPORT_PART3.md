# Gold Bot – Report Part 3: Experiment 2, predicting big moves only

Date: 2026-12-24
Data and costs: MetaQuotes-Demo server (demo). No MT5 connection was used in this part.
Script: `experiment2.py`. Old 27 features, same 12 walk-forward folds, same 4-row purge, same model settings as Part 1. Nothing was tuned.

## Verdict

**No improvement. Neither variant passes the pass rule with either model.**

| Variant | Model | Folds won vs majority (need 9 of 12) | Folds won from 2024-01 (need 4 of 6) | Random runs at least as good (need under 5%) | Result |
|---|---|---|---|---|---|
| A – train on big moves | Logistic | 8 – fail | 2 – fail | 4.4% – pass | **No improvement** |
| A – train on big moves | Gradient boosting | 3 – fail | 1 – fail | 28.9% – fail | **No improvement** |
| B – three classes | Logistic | 4 – fail | 3 – fail | 38.5% – fail | **No improvement** |
| B – three classes | Gradient boosting | 7 – fail | 4 – pass | 77.2% – fail | **No improvement** |

Changing the target to big moves did not produce a usable edge. Accuracy stayed at coin-flip level (49.7% to 51.3% pooled), and three of the four backtests lost money after costs.

### The one result that needs explaining: Variant A, logistic

This is the only strategy with a positive net result (+$382 on a 0.01 lot over six years) and the only one to pass the random-run test (4.4%). It is **not** counted as an improvement, and it should not be read as an edge:

- It fails both fold rules: 8 of 12 folds, and only 2 of 6 since 2024.
- Its accuracy is 51.27%, practically the same as Part 1's logistic (51.31%) and the majority baseline (51.11%).
- It is almost the same model as Part 1's logistic: the two agree on direction for 84.2% of test rows.
- The profit is not spread over time. Net results were negative in each of 2021, 2022, 2023 and 2024, and the whole gain came from 2025 (+$953) and 2026 (+$163), the most volatile period in the data.
- Average net per trade is still slightly negative in basis points (-0.09).
- This is one of 12 model strategies backtested across Parts 2 and 3 (8 in Part 2, 4 here). With that many tries, one landing inside the best 5% of random runs is close to what chance alone gives.

This is exactly the situation the pass rule was written for: a single good-looking number without stability behind it.

## Leakage and bug checks

The pooled accuracies are all far below 56%, and no backtest is "very profitable", so nothing forced a leak hunt. One per-fold number did cross 56%, so it was checked:

- **Variant B, logistic, fold 6: 56.20% directional accuracy** on 395 traded rows. With 395 rows the sampling error alone is about ±2.5 points, and neighbouring rows overlap, so the real uncertainty is larger. The same model scored between 46.0% and 55.2% in the other eleven folds and 51.25% pooled. This is consistent with a small-sample fluctuation, not a leak.
- **Shuffled labels, Variant A:** 51.01% accuracy against 51.11% of test rows being "up"; the shuffled model predicts "up" 91% of the time. Expected no-bug result.
- **Shuffled labels, Variant B:** the shuffled model predicts "small" almost always, trading only 9 of 33,751 rows. Its 3-class accuracy (45.92%) equals the share of "small" rows (45.92%). Expected no-bug result. The 33.3% directional accuracy on those 9 rows is meaningless at that sample size.
- **Target construction:** "big" uses `vol_24`, which is known at candle t, and the future return, which is only used as a training label. Training rows still have the 4-row purge. Test predictions use features only.
- **Part 1 rerun:** the Part 1 columns in this report come from rerunning the unchanged walk-forward; the backtest numbers match Part 2 exactly (-$835.13 and -$2,305.41).

## Definitions

- `vol_24` = standard deviation of 1-bar log returns over the past 24 bars, known at candle t.
- A move is **big** if abs(4-bar future return) > `vol_24` at candle t, otherwise **small**.
- **Variant A:** train only on big moves (up or down), predict every test row.
- **Variant B:** three classes (big up, big down, small), train on all rows, trade only when the predicted class is big up (long) or big down (short).

### How "beats the majority baseline" was measured (fixed before running)

- **Variant A:** accuracy on all test rows of the fold against the majority baseline's accuracy on the same rows, as in Part 1.
- **Variant B:** it only trades some rows, so the comparison is on those rows: directional accuracy on traded rows against the majority baseline's accuracy on the same traded rows. This choice was written into the script before the run. The alternative comparison (against the Part 1 majority number for the whole fold) is shown too; it gives 6 of 12 for logistic and 3 of 12 for gradient boosting, so the verdict is the same either way.

## Share of big moves

Overall **54.06%** of rows are big moves (25,833 of 47,786): 28.07% big up, 25.99% big down, 45.94% small. Among big moves, 51.92% are up.

| Year | Rows | Big | Big up | Big down | Small |
|---|---|---|---|---|---|
| 2018 | 2,732 | 57.61% | 28.59% | 29.03% | 42.39% |
| 2019 | 5,631 | 53.47% | 27.56% | 25.91% | 46.53% |
| 2020 | 5,672 | 52.84% | 29.11% | 23.73% | 47.16% |
| 2021 | 5,668 | 52.45% | 26.59% | 25.86% | 47.55% |
| 2022 | 5,681 | 54.20% | 26.25% | 27.95% | 45.80% |
| 2023 | 5,658 | 51.01% | 25.70% | 25.31% | 48.99% |
| 2024 | 5,694 | 54.83% | 30.24% | 24.59% | 45.17% |
| 2025 | 5,655 | 56.27% | 32.01% | 24.26% | 43.73% |
| 2026 | 5,395 | 55.77% | 26.78% | 28.99% | 44.23% |

## Variant A – trained on big moves only

### Pooled, next to Part 1 and the majority baseline

| Model | Scope | Accuracy | Balanced accuracy | AUC | bps per trade (no costs) | Accuracy on rows that turned out big (diagnostic) | Part 1 accuracy | Majority accuracy |
|---|---|---|---|---|---|---|---|---|
| Logistic | All 12 folds | 51.27% | 50.80% | 0.5074 | +0.81 | 51.48% | 51.31% | 51.11% |
| Gradient boosting | All 12 folds | 50.74% | 50.42% | 0.5109 | +0.07 | 50.53% | 50.53% | 51.11% |
| Logistic | 6 folds from 2024-01 | 51.95% | 50.96% | 0.5088 | +1.18 | 52.40% | 51.07% | 52.72% |
| Gradient boosting | 6 folds from 2024-01 | 51.40% | 50.67% | 0.5154 | +0.35 | 51.24% | 51.45% | 52.72% |

Even on the rows that later turned out to be big moves, accuracy is 51.5% and 50.5%. Training on big moves did not make the models better at big moves.

### Accuracy per fold

| Fold | Test start | A logistic | Part 1 logistic | A gradient boosting | Part 1 gradient boosting | Majority |
|---|---|---|---|---|---|---|
| 1 | 2021-01-01 | 49.91% | 50.63% | 48.69% | 49.84% | 49.62% |
| 2 | 2021-07-01 | 51.55% | 52.80% | 50.71% | 50.96% | 50.78% |
| 3 | 2022-01-01 | 49.04% | 50.07% | 47.55% | 47.73% | 48.23% |
| 4 | 2022-07-01 | 50.37% | 51.52% | 51.77% | 50.09% | 48.69% |
| 5 | 2023-01-01 | 50.60% | 51.14% | 49.08% | 48.44% | 49.82% |
| 6 | 2023-07-01 | 52.11% | 53.03% | 52.60% | 50.74% | 50.04% |
| 7 | 2024-01-01 | 53.91% | 52.31% | 50.99% | 52.10% | 53.34% |
| 8 | 2024-07-01 | 53.09% | 52.85% | 53.30% | 53.68% | 55.73% |
| 9 | 2025-01-01 | 52.88% | 49.44% | 52.53% | 50.81% | 55.18% |
| 10 | 2025-07-01 | 51.99% | 51.92% | 52.03% | 51.89% | 54.61% |
| 11 | 2026-01-01 | 50.24% | 50.35% | 49.65% | 49.98% | 50.79% |
| 12 | 2026-07-01 | 49.36% | 49.36% | 49.74% | 50.04% | 46.18% |

Folds won vs majority: logistic 8 of 12 (2 of 6 from 2024-01), gradient boosting 3 of 12 (1 of 6 from 2024-01). Part 1 had 7 of 12 and 5 of 12.

Balanced accuracy, AUC, bps and big-row accuracy per fold are in the raw output.

## Variant B – three classes, trade only predicted big moves

The models rarely predict a big move: logistic calls "small" on 90.3% of test rows and gradient boosting on 78.4%.

### Pooled

| Model | Scope | Test rows | Traded rows | Share traded | Directional accuracy on traded rows | bps per trade on traded rows (no costs) | Majority on same rows | Part 1 model on same rows | 3-class accuracy |
|---|---|---|---|---|---|---|---|---|---|
| Logistic | All 12 folds | 33,751 | 3,268 | 9.68% | 51.25% | -0.40 | 51.65% | 52.23% | 45.97% |
| Gradient boosting | All 12 folds | 33,751 | 7,293 | 21.61% | 49.73% | -0.36 | 49.79% | 50.21% | 47.13% |
| Logistic | 6 folds from 2024-01 | 16,744 | 1,443 | 8.62% | 52.25% | -2.14 | 52.53% | 53.01% | 44.55% |
| Gradient boosting | 6 folds from 2024-01 | 16,744 | 3,168 | 18.92% | 50.82% | +0.55 | 51.61% | 51.96% | 45.61% |

On the rows it chose to trade, each model was less accurate than the majority baseline and less accurate than the plain Part 1 model on those same rows. The 3-class accuracy (46% to 47%) is about the same as always answering "small" (45.9%).

### Per fold

| Fold | Test start | Logistic: traded rows | Logistic: directional accuracy | Logistic: majority on same rows | Gradient boosting: traded rows | Gradient boosting: directional accuracy | Gradient boosting: majority on same rows |
|---|---|---|---|---|---|---|---|
| 1 | 2021-01-01 | 358 | 47.77% | 51.68% | 664 | 48.19% | 49.85% |
| 2 | 2021-07-01 | 405 | 49.88% | 54.07% | 718 | 52.37% | 49.86% |
| 3 | 2022-01-01 | 247 | 51.01% | 54.25% | 668 | 47.16% | 51.50% |
| 4 | 2022-07-01 | 218 | 49.08% | 49.54% | 621 | 50.24% | 44.61% |
| 5 | 2023-01-01 | 202 | 46.04% | 49.50% | 622 | 49.20% | 45.98% |
| 6 | 2023-07-01 | 395 | 56.20% | 46.58% | 832 | 46.63% | 48.08% |
| 7 | 2024-01-01 | 232 | 55.17% | 52.59% | 646 | 50.31% | 50.15% |
| 8 | 2024-07-01 | 215 | 54.42% | 54.42% | 560 | 54.82% | 53.75% |
| 9 | 2025-01-01 | 169 | 49.70% | 56.21% | 528 | 52.84% | 55.11% |
| 10 | 2025-07-01 | 188 | 48.94% | 53.19% | 569 | 46.05% | 54.48% |
| 11 | 2026-01-01 | 452 | 52.21% | 51.77% | 528 | 50.76% | 46.97% |
| 12 | 2026-07-01 | 187 | 51.87% | 48.13% | 337 | 50.15% | 47.77% |

Folds won vs majority on the same traded rows: logistic 4 of 12 (3 of 6 from 2024-01), gradient boosting 7 of 12 (4 of 6 from 2024-01). bps per fold are in the raw output.

## Backtest with costs

Same rules and costs as Part 2: decide at the close of candle t, enter at the open of t+1, exit at the close of t+4, one position at a time, 0.01 lot; spread $0.15 per trade (x3 in server hours 23, 0, 1), slippage $0.06, swap long -$0.126 and short -$0.046 per night (x3 on the Wednesday rollover), commission 0.

| Strategy | Trades | Win rate (gross) | Win rate (net) | Gross USD | Spread | Slippage | Swap | Net USD | Net bps per trade | Max drawdown USD |
|---|---|---|---|---|---|---|---|---|---|---|
| Part 1 logistic | 8,542 | 51.23% | 49.19% | +1,404.54 | 1,618.50 | 512.52 | 108.65 | **-835.13** | -0.39 | 1,256.16 |
| Part 1 gradient boosting | 8,542 | 50.57% | 48.62% | -71.42 | 1,618.50 | 512.52 | 102.97 | **-2,305.41** | -1.02 | 2,342.08 |
| A logistic | 8,542 | 50.89% | 48.75% | +2,636.56 | 1,618.50 | 512.52 | 123.69 | **+381.85** | -0.09 | 1,365.27 |
| A gradient boosting | 8,542 | 50.42% | 48.33% | +848.66 | 1,618.50 | 512.52 | 111.93 | **-1,394.29** | -1.08 | 2,316.80 |
| B logistic | 1,509 | 51.76% | 50.10% | +293.48 | 239.55 | 90.54 | 15.86 | **-52.47** | -0.40 | 764.49 |
| B gradient boosting | 2,661 | 49.15% | 47.84% | -670.15 | 429.75 | 159.66 | 5.11 | **-1,264.67** | -1.61 | 1,596.15 |
| Always long | 8,542 | 50.94% | 48.84% | +1,114.32 | 1,618.50 | 512.52 | 134.57 | **-1,151.27** | -0.52 | 2,308.24 |

### Noise check: 1,000 random-direction runs on each strategy's own trade schedule

| Strategy | Trades | Gross USD | Random gross: mean | Random gross: std | Random gross: 95th percentile | Random runs at least as good | Random runs with net above 0 |
|---|---|---|---|---|---|---|---|
| Part 1 logistic | 8,542 | +1,404.54 | +70.55 | 1,503.13 | +2,581.49 | 18.8% | 8.6% |
| Part 1 gradient boosting | 8,542 | -71.42 | +70.55 | 1,503.13 | +2,581.49 | 52.5% | 8.6% |
| A logistic | 8,542 | +2,636.56 | +70.55 | 1,503.13 | +2,581.49 | 4.4% | 8.6% |
| A gradient boosting | 8,542 | +848.66 | +70.55 | 1,503.13 | +2,581.49 | 28.9% | 8.6% |
| B logistic | 1,509 | +293.48 | +34.54 | 747.89 | +1,241.72 | 38.5% | 35.9% |
| B gradient boosting | 2,661 | -670.15 | +3.34 | 950.77 | +1,523.39 | 77.2% | 27.1% |

Trading less (Variant B) cuts costs, which is why B logistic loses only $52. But about 36% of random runs on the same 1,509 trades end with a profit, so a small loss or gain there says nothing about skill.

### Net USD per year

| Year | Part 1 logistic | Part 1 gradient boosting | A logistic | A gradient boosting | B logistic | B gradient boosting | Always long |
|---|---|---|---|---|---|---|---|
| 2021 | -88.09 | -493.87 | -254.81 | -698.71 | +90.00 | -302.46 | -429.47 |
| 2022 | -306.32 | -791.58 | -133.36 | -437.04 | -153.12 | -120.61 | -481.74 |
| 2023 | -173.73 | +30.71 | -193.65 | -668.03 | -18.34 | -32.53 | -214.65 |
| 2024 | +183.78 | +54.70 | -151.74 | -368.42 | -142.55 | +351.84 | +127.40 |
| 2025 | -171.85 | +711.73 | +952.75 | +898.81 | +308.80 | -131.48 | +1,138.81 |
| 2026 | -278.93 | -1,817.11 | +162.65 | -120.91 | -137.26 | -1,029.44 | -1,291.63 |

Chart: `data/backtest_equity_exp2.png` (gross and net equity for the six model strategies). Predictions: `data/exp2_predictions.csv`.

## Caveats

- All prices and costs are from the MetaQuotes-Demo server; a real broker will differ. The cost assumptions and their limits are listed in Part 2.
- Targets overlap 4 candles, so fold accuracies are noisier than their row counts suggest.
- No statistical significance test was run beyond the random-run comparison.
- Variant A's backtest trades every signal (long if the probability of up is above 0.5, otherwise short), like the main strategy in Part 2.
- Two things were decided by me before running because the brief left them open: how Variant B is compared with the majority baseline, and that a fold with no trades counts as not won (this did not occur).
- No settings, definitions or thresholds were changed after seeing results. No existing data file or earlier report was modified (file hashes identical before and after).

## Raw script output

### experiment2.py

```
Features: 27 (the old Part 1 features only)

==========================================================================================
SHARE OF BIG MOVES   (big = abs(4-bar future return) > vol_24 at candle t)
==========================================================================================
Overall: 0.5406  (25833 of 47786 rows)
      rows  share_big  share_big_up  share_big_down  share_small
year                                                            
2018  2732     0.5761        0.2859          0.2903       0.4239
2019  5631     0.5347        0.2756          0.2591       0.4653
2020  5672     0.5284        0.2911          0.2373       0.4716
2021  5668     0.5245        0.2659          0.2586       0.4755
2022  5681     0.5420        0.2625          0.2795       0.4580
2023  5658     0.5101        0.2570          0.2531       0.4899
2024  5694     0.5483        0.3024          0.2459       0.4517
2025  5655     0.5627        0.3201          0.2426       0.4373
2026  5395     0.5577        0.2678          0.2899       0.4423

Overall class shares: big up 0.2807, big down 0.2599, small 0.4594
Share of 'up' among big moves: 0.5192

==========================================================================================
RUNNING THE WALK-FORWARDS
==========================================================================================
Part 1 (original target) is rerun unchanged, for the side-by-side columns.
Experiment 2:
  fold  1 done: train 14031 rows (7580 big), test 2795 rows
  fold  2 done: train 16826 rows (9065 big), test 2873 rows
  fold  3 done: train 19699 rows (10551 big), test 2820 rows
  fold  4 done: train 22519 rows (12086 big), test 2861 rows
  fold  5 done: train 25380 rows (13632 big), test 2816 rows
  fold  6 done: train 28196 rows (15073 big), test 2842 rows
  fold  7 done: train 31038 rows (16518 big), test 2816 rows
  fold  8 done: train 33854 rows (18048 big), test 2878 rows
  fold  9 done: train 36732 rows (19641 big), test 2791 rows
  fold 10 done: train 39523 rows (21219 big), test 2864 rows
  fold 11 done: train 42387 rows (22822 big), test 2723 rows
  fold 12 done: train 45110 rows (24289 big), test 2672 rows

==========================================================================================
VARIANT A - trained on big moves only, tested on ALL test rows
==========================================================================================

Variant A, logistic, per fold:
      accuracy  balanced_accuracy     auc  bps_per_trade  accuracy_on_big_rows  part1_accuracy  majority_accuracy
fold                                                                                                             
1       0.4991             0.5009  0.4934         0.2732                0.4993          0.5063             0.4962
2       0.5155             0.5113  0.5182         1.0320                0.5171          0.5280             0.5078
3       0.4904             0.4978  0.4944        -1.2630                0.4762          0.5007             0.4823
4       0.5037             0.5103  0.5033         1.4489                0.5142          0.5152             0.4869
5       0.5060             0.5068  0.5065        -0.1197                0.5010          0.5114             0.4982
6       0.5211             0.5209  0.5403         1.2255                0.5239          0.5303             0.5004
7       0.5391             0.5327  0.5377         2.5995                0.5480          0.5231             0.5334
8       0.5309             0.5143  0.5098         0.2687                0.5198          0.5285             0.5573
9       0.5288             0.5121  0.5043         1.4650                0.5471          0.4944             0.5518
10      0.5199             0.5028  0.5114         1.7249                0.5134          0.5192             0.5461
11      0.5024             0.4984  0.5084         1.3712                0.5184          0.5035             0.5079
12      0.4936             0.5130  0.5120        -0.4001                0.4971          0.4936             0.4618

Variant A, gradient_boosting, per fold:
      accuracy  balanced_accuracy     auc  bps_per_trade  accuracy_on_big_rows  part1_accuracy  majority_accuracy
fold                                                                                                             
1       0.4869             0.4885  0.5124        -1.9990                0.4805          0.4984             0.4962
2       0.5071             0.5048  0.5051         0.4023                0.5124          0.5096             0.5078
3       0.4755             0.4809  0.4801        -1.3289                0.4703          0.4773             0.4823
4       0.5177             0.5220  0.5302         1.7204                0.5174          0.5009             0.4869
5       0.4908             0.4913  0.5018        -0.3675                0.4955          0.4844             0.4982
6       0.5260             0.5260  0.5334         0.2922                0.5121          0.5074             0.5004
7       0.5099             0.5016  0.5082        -0.5931                0.4964          0.5210             0.5334
8       0.5330             0.5178  0.5305         2.1796                0.5525          0.5368             0.5573
9       0.5253             0.5120  0.5227         1.1691                0.5244          0.5081             0.5518
10      0.5203             0.5002  0.5079         1.5259                0.5122          0.5189             0.5461
11      0.4965             0.4948  0.5042        -1.1833                0.4911          0.4998             0.5079
12      0.4974             0.5045  0.5094        -1.1566                0.4951          0.5004             0.4618

Variant A, pooled over all 12 folds:
                   accuracy  balanced_accuracy     auc  bps_per_trade  accuracy_on_big_rows  part1_accuracy  majority_accuracy
model                                                                                                                         
logistic             0.5127             0.5080  0.5074         0.8072                0.5148          0.5131             0.5111
gradient_boosting    0.5074             0.5042  0.5109         0.0729                0.5053          0.5053             0.5111

Variant A, pooled over the 6 folds from 2024-01:
                   accuracy  balanced_accuracy     auc  bps_per_trade  accuracy_on_big_rows  part1_accuracy  majority_accuracy
model                                                                                                                         
logistic             0.5195             0.5096  0.5088         1.1818                0.5240          0.5107             0.5272
gradient_boosting    0.5140             0.5067  0.5154         0.3537                0.5124          0.5145             0.5272

Variant A, folds won vs the majority baseline (accuracy on all test rows):
  logistic: 8 of 12; from 2024-01: 2 of 6
  gradient_boosting: 3 of 12; from 2024-01: 1 of 6

==========================================================================================
VARIANT B - three classes, only predicted big moves are traded
==========================================================================================

Variant B, logistic, per fold:
      test_rows  traded_rows  share_traded  class3_accuracy  directional_accuracy  bps_per_trade  majority_same_rows  part1_same_rows  majority_all_rows
fold                                                                                                                                                    
1          2795          358        0.1281           0.4658                0.4777        -1.3843              0.5168           0.4888             0.4962
2          2873          405        0.1410           0.4796                0.4988         4.5413              0.5407           0.5185             0.5078
3          2820          247        0.0876           0.4596                0.5101        -3.7192              0.5425           0.5628             0.4823
4          2861          218        0.0762           0.4586                0.4908         3.2795              0.4954           0.4954             0.4869
5          2816          202        0.0717           0.4872                0.4604        -3.6803              0.4950           0.4653             0.4982
6          2842          395        0.1390           0.4909                0.5620         3.4764              0.4658           0.5468             0.5004
7          2816          232        0.0824           0.4634                0.5517         3.5427              0.5259           0.5259             0.5334
8          2878          215        0.0747           0.4604                0.5442        -0.6021              0.5442           0.5860             0.5573
9          2791          169        0.0606           0.4375                0.4970        -2.1416              0.5621           0.4793             0.5518
10         2864          188        0.0656           0.4420                0.4894         0.3712              0.5319           0.5266             0.5461
11         2723          452        0.1660           0.4440                0.5221        -7.3192              0.5177           0.5465             0.5079
12         2672          187        0.0700           0.4244                0.5187        -0.9546              0.4813           0.4813             0.4618

Variant B, gradient_boosting, per fold:
      test_rows  traded_rows  share_traded  class3_accuracy  directional_accuracy  bps_per_trade  majority_same_rows  part1_same_rows  majority_all_rows
fold                                                                                                                                                    
1          2795          664        0.2376           0.4805                0.4819        -3.7715              0.4985           0.4864             0.4962
2          2873          718        0.2499           0.5026                0.5237         2.0682              0.4986           0.5167             0.5078
3          2820          668        0.2369           0.4621                0.4716        -2.7979              0.5150           0.4895             0.4823
4          2861          621        0.2171           0.4810                0.5024         2.6730              0.4461           0.4750             0.4869
5          2816          622        0.2209           0.5007                0.4920        -1.3925              0.4598           0.4807             0.4982
6          2842          832        0.2928           0.4901                0.4663        -2.7574              0.4808           0.4820             0.5004
7          2816          646        0.2294           0.4798                0.5031        -0.0229              0.5015           0.5433             0.5334
8          2878          560        0.1946           0.4785                0.5482         5.3151              0.5375           0.5179             0.5573
9          2791          528        0.1892           0.4450                0.5284         0.7615              0.5511           0.5076             0.5518
10         2864          569        0.1987           0.4462                0.4605        -1.6459              0.5448           0.5325             0.5461
11         2723          528        0.1939           0.4668                0.5076         2.7441              0.4697           0.5057             0.5079
12         2672          337        0.1261           0.4184                0.5015        -6.3489              0.4777           0.4955             0.4618

Variant B, pooled over all 12 folds:
                   test_rows  traded_rows  share_traded  class3_accuracy  directional_accuracy  bps_per_trade  majority_same_rows  part1_same_rows  majority_all_rows
model                                                                                                                                                                
logistic             33751.0       3268.0        0.0968           0.4597                0.5125        -0.4029              0.5165           0.5223             0.5111
gradient_boosting    33751.0       7293.0        0.2161           0.4713                0.4973        -0.3636              0.4979           0.5021             0.5111

Variant B, pooled over the 6 folds from 2024-01:
                   test_rows  traded_rows  share_traded  class3_accuracy  directional_accuracy  bps_per_trade  majority_same_rows  part1_same_rows  majority_all_rows
model                                                                                                                                                                
logistic             16744.0       1443.0        0.0862           0.4455                0.5225        -2.1389              0.5253           0.5301             0.5272
gradient_boosting    16744.0       3168.0        0.1892           0.4561                0.5082         0.5482              0.5161           0.5196             0.5272

Variant B, folds won vs the majority baseline:
  logistic: on the same traded rows (used for the pass rule): 4 of 12; from 2024-01: 3 of 6
  logistic: vs the Part 1 majority number (all rows of the fold): 6 of 12; from 2024-01: 3 of 6
  gradient_boosting: on the same traded rows (used for the pass rule): 7 of 12; from 2024-01: 4 of 6
  gradient_boosting: vs the Part 1 majority number (all rows of the fold): 3 of 12; from 2024-01: 1 of 6

Variant B, predicted classes (share of test rows):
  logistic: small 0.9032, big up 0.0666, big down 0.0302
  gradient_boosting: small 0.7839, big up 0.1270, big down 0.0891

==========================================================================================
SHUFFLED-LABEL SANITY CHECK (gradient boosting, seed 42)
==========================================================================================
Variant A with shuffled training labels:
  accuracy on all test rows: 0.5101   (share predicted up: 0.9100; share of y == 1: 0.5111)
Variant B with shuffled training labels:
  traded rows: 9 of 33751 (0.0003)
  directional accuracy on traded rows: 0.3333
  bps per trade on traded rows: -21.5019
  3-class accuracy: 0.4592   (share of 'small' in test: 0.4592)

==========================================================================================
BACKTEST WITH COSTS (same rules and costs as Part 2, 0.01 lot)
==========================================================================================
Spread 0.15 USD per trade (x3 in server hours 23, 0, 1), slippage 0.06 USD, swap long -0.126 / short -0.046 USD per night, commission 0.

Summary (USD for a 0.01 lot; costs are positive numbers):
                         trades  win_rate_gross  win_rate_net  gross_usd  spread_cost  slippage_cost  swap_cost   net_usd  net_bps_per_trade  max_drawdown_usd
strategy                                                                                                                                                      
part1_logistic             8542          0.5123        0.4919    1404.54      1618.50         512.52    108.648  -835.128            -0.3871          1256.162
part1_gradient_boosting    8542          0.5057        0.4862     -71.42      1618.50         512.52    102.968 -2305.408            -1.0201          2342.082
A_logistic                 8542          0.5089        0.4875    2636.56      1618.50         512.52    123.688   381.852            -0.0884          1365.266
A_gradient_boosting        8542          0.5042        0.4833     848.66      1618.50         512.52    111.928 -1394.288            -1.0784          2316.802
B_logistic                 1509          0.5176        0.5010     293.48       239.55          90.54     15.862   -52.472            -0.3976           764.492
B_gradient_boosting        2661          0.4915        0.4784    -670.15       429.75         159.66      5.112 -1264.672            -1.6060          1596.146
always_long                8542          0.5094        0.4884    1114.32      1618.50         512.52    134.568 -1151.268            -0.5189          2308.238

Noise check: 1000 random-direction runs on each strategy's own trade schedule:
                         trades  gross_usd  random_gross_mean  random_gross_std  random_gross_95th  share_random_at_least_as_good  share_random_net_above_0
strategy                                                                                                                                                   
part1_logistic             8542    1404.54            70.5516         1503.1294           2581.486                          0.188                     0.086
part1_gradient_boosting    8542     -71.42            70.5516         1503.1294           2581.486                          0.525                     0.086
A_logistic                 8542    2636.56            70.5516         1503.1294           2581.486                          0.044                     0.086
A_gradient_boosting        8542     848.66            70.5516         1503.1294           2581.486                          0.289                     0.086
B_logistic                 1509     293.48            34.5407          747.8872           1241.724                          0.385                     0.359
B_gradient_boosting        2661    -670.15             3.3387          950.7684           1523.389                          0.772                     0.271
always_long                8542    1114.32            70.5516         1503.1294           2581.486                          0.241                     0.086

Net USD per year (by exit date):
      part1_logistic  part1_gradient_boosting  A_logistic  A_gradient_boosting  B_logistic  B_gradient_boosting  always_long
year                                                                                                                        
2021          -88.09                  -493.87     -254.81              -698.71       90.00              -302.46      -429.47
2022         -306.32                  -791.58     -133.36              -437.04     -153.12              -120.61      -481.74
2023         -173.73                    30.71     -193.65              -668.03      -18.34               -32.53      -214.65
2024          183.78                    54.70     -151.74              -368.42     -142.55               351.84       127.40
2025         -171.85                   711.73      952.75               898.81      308.80              -131.48      1138.81
2026         -278.93                 -1817.11      162.65              -120.91     -137.26             -1029.44     -1291.63

Trades per year:
      part1_logistic  part1_gradient_boosting  A_logistic  A_gradient_boosting  B_logistic  B_gradient_boosting  always_long
year                                                                                                                        
2021            1430                     1430        1430                 1430         316                  489         1430
2022            1436                     1436        1436                 1436         223                  465         1436
2023            1430                     1430        1430                 1430         263                  507         1430
2024            1441                     1441        1441                 1441         222                  444         1441
2025            1431                     1431        1431                 1431         185                  407         1431
2026            1374                     1374        1374                 1374         300                  349         1374

==========================================================================================
PASS RULE
==========================================================================================
All three must be true: >= 9 of 12 folds won vs majority, >= 4 of 6 folds from 2024-01,
and gross backtest better than 95% of random runs (share at least as good < 5%).

variant             model  folds_won_of_12  rule1_ge_9  folds_won_2024_of_6  rule2_ge_4  share_random_as_good  rule3_lt_5pct         result
      A          logistic                8       False                    2       False                 0.044           True no improvement
      A gradient_boosting                3       False                    1       False                 0.289          False no improvement
      B          logistic                4       False                    3       False                 0.385          False no improvement
      B gradient_boosting                7       False                    4        True                 0.772          False no improvement

Saved: D:\Projects\gold-bot\data\exp2_predictions.csv
Saved: D:\Projects\gold-bot\data\backtest_equity_exp2.png
```


# Gold Bot – Report Part 5: Predicting volatility instead of direction

Date: 2026-12-24
Data and calendar: MetaQuotes-Demo server (demo). No MT5 connection was used in this part.
Script: `volatility.py`
Setup: same 12 walk-forward folds (6-month test blocks from 2021-01-01, expanding window), same 4-row purge. Nothing was tuned.

## Verdict

**Gradient boosting passes the pass rule: it is useful for predicting volatility. Ridge does not pass.**

| Model | Folds won vs best naive baseline (need 9 of 12) | Folds won from 2024-01 (need 4 of 6) | Pooled MAE | Best baseline pooled MAE | Pooled R² | Result |
|---|---|---|---|---|---|---|
| Gradient boosting | 12 – pass | 6 – pass | 0.3205 | 0.4133 | 0.579 | **Useful** |
| Ridge | 5 – fail | 3 – fail | 0.3703 | 0.4133 | 0.428 | **No improvement over naive** |

- Gradient boosting beat the best naive baseline of the fold in every one of the 12 folds, by 5.6% to 23.5% on MAE.
- When its predictions are sorted into five groups, the realised range of the next 4 candles rises at every step, from $11.07 in the lowest group to $30.10 in the highest (2.7 times). The best baseline manages 1.8 times.
- Ridge has a lower pooled MAE than every baseline, but it loses to the best baseline of the fold in 7 of 12 folds, so it fails the rule as written.

This is the first result in the project that passes a pre-set rule. Three things keep it in proportion:

**1. This says nothing about direction and is not a trading signal by itself.** The model predicts how much gold will move in the next 4 hours, not which way. Parts 1 to 4 showed that direction is not predictable with these features. Knowing that the next 4 hours will be busy does not tell you whether to buy or sell, and no backtest was run here.

**2. Volatility is known to be predictable, so this is expected, not surprising.** Markets are calmer at some hours than others and busy periods cluster. The model's two most important inputs are the hour of day and the recent average range (ATR), plus the time to the next scheduled news event.

**3. The naive baselines were simple.** Each of the four uses one idea only (recent range, or hour of day, or a constant). The model wins largely by combining hour of day with the recent level. A smarter single baseline that combines those two was not part of the brief, so how much the model adds beyond that is not measured here.

The predictions are still rough: a typical error factor of 1.38, meaning the realised range is commonly 38% above or below the predicted one (the best baseline: 1.51).

## Leakage check

Pooled R² is 0.428 for ridge, inside the 0.2 to 0.5 range the brief calls plausible, and 0.579 for gradient boosting, a little above that range but below the 0.7 alarm. No leak hunt was triggered, but because 0.579 is on the high side, the two checks the brief describes were run anyway, as direct tests:

- **Target uses only candles t+1..t+4.** For 1,000 random rows, y was recomputed straight from the four following candles. Largest difference: 0.
- **No feature uses a candle after t.** For 25 random rows, the candle file was cut off right after candle t and all 27 price features and both range baselines were rebuilt from that shortened file. Largest difference: 0. If any feature looked ahead, its value would have changed.
- **Calendar features** use the published schedule of future events on purpose (event times only, never actual or forecast values). Caveat from Part 4 still applies: late-announced events appear in the history as if known in advance.
- **Shuffled target:** gradient boosting trained on shuffled y scored a pooled R² of -0.002 (per fold -0.027 to +0.011). Expected no-bug result.
- **One fold is above 0.7:** fold 11 (2026 first half) has R² 0.782. This is not a leak. R² here is measured against the training mean, and in 2026 volatility jumped far above its historical average, so the training mean was badly wrong (MAE 0.79) and anything that tracked the new level scored well. The simple rolling-mean baseline also reached 0.756 in that fold.

## Target

`future_range` = (highest high of candles t+1..t+4 minus lowest low of candles t+1..t+4) / close[t], and y = log(`future_range`).

Rows: 47,786, from 2018-07-09 to 2026-12-24, exactly the same rows as the Part 1 dataset. Dropped: 4 rows without 4 future candles, 2,020 with a horizon longer than 6 hours, 199 warm-up rows, 0 with a zero range.

Overall: y mean -5.327, std 0.624. The next-4-candle range has a median of 47.3 basis points of the close ($9.45) and a mean of 59.8 basis points ($15.39).

| Year | Rows | y mean | y std | y 10th pct | y median | y 90th pct | Median range, bps | Median range, USD | Mean range, USD |
|---|---|---|---|---|---|---|---|---|---|
| 2018 | 2,732 | -5.701 | 0.471 | -6.279 | -5.723 | -5.097 | 32.7 | 4.00 | 4.57 |
| 2019 | 5,631 | -5.639 | 0.587 | -6.367 | -5.669 | -4.866 | 34.5 | 4.75 | 6.01 |
| 2020 | 5,672 | -5.164 | 0.600 | -5.902 | -5.205 | -4.394 | 54.9 | 9.79 | 12.26 |
| 2021 | 5,668 | -5.441 | 0.557 | -6.137 | -5.472 | -4.690 | 42.0 | 7.55 | 9.17 |
| 2022 | 5,681 | -5.354 | 0.551 | -6.045 | -5.381 | -4.633 | 46.0 | 8.28 | 10.01 |
| 2023 | 5,658 | -5.551 | 0.582 | -6.268 | -5.588 | -4.758 | 37.4 | 7.24 | 9.02 |
| 2024 | 5,694 | -5.400 | 0.551 | -6.098 | -5.419 | -4.691 | 44.3 | 10.72 | 12.68 |
| 2025 | 5,655 | -5.150 | 0.552 | -5.841 | -5.165 | -4.428 | 57.1 | 19.36 | 23.88 |
| 2026 | 5,395 | -4.705 | 0.519 | -5.318 | -4.745 | -4.045 | 86.9 | 37.69 | 46.77 |

2026 is far more volatile than any earlier year: the typical 4-hour range is about double that of 2024 in relative terms and more than three times in dollars.

## Features, baselines and models

**Features (31):** the 27 price and time features from Part 1 plus the 4 calendar features from Part 4, with the summer-time clock correction.

| Baseline | Prediction of y |
|---|---|
| Persistence | Log of the range of the last 4 candles (t-3..t) / close[t] |
| Rolling mean | Mean of the persistence value over the last 24 rows |
| Hour-of-day mean | Mean of y for that server hour, from the fold's training rows only |
| Training mean | One constant: the mean of y in the fold's training rows |

**Models (fixed):** Ridge = `Pipeline(StandardScaler, Ridge(alpha=1.0))`. Gradient boosting = `HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, random_state=42)`.

## Pooled results

MAE and RMSE are in log units (lower is better). R² is out-of-sample, measured against each fold's training mean, so the training-mean baseline is 0 by definition.

### All 12 folds (33,751 test rows)

| Predictor | MAE | RMSE | R² | Spearman, mean of folds | Spearman, pooled | Mean train MAE | Mean test MAE | Typical error factor |
|---|---|---|---|---|---|---|---|---|
| **Gradient boosting** | **0.3205** | 0.4091 | **0.579** | 0.660 | 0.750 | 0.3034 | 0.3207 | 1.38 |
| Ridge | 0.3703 | 0.4769 | 0.428 | 0.561 | 0.676 | 0.3609 | 0.3707 | 1.45 |
| Rolling mean | 0.4133 | 0.5230 | 0.313 | 0.304 | 0.505 | 0.4136 | 0.4129 | 1.51 |
| Hour-of-day mean | 0.4332 | 0.5709 | 0.181 | 0.470 | 0.465 | 0.4080 | 0.4353 | 1.54 |
| Training mean | 0.4991 | 0.6307 | 0.000 | n/a | 0.221 | 0.4773 | 0.5007 | 1.65 |
| Persistence | 0.5147 | 0.6455 | -0.048 | 0.283 | 0.436 | 0.5074 | 0.5143 | 1.67 |

- **Read the mean-of-folds Spearman, not the pooled one.** Pooling mixes calm and wild years, which rewards anything that tracks the overall level: even the training mean, a constant inside each fold, gets a pooled Spearman of 0.22.
- **Overfitting is small.** Gradient boosting's train MAE is 0.303 against 0.321 on test; ridge 0.361 against 0.371.
- **Persistence is the worst predictor**, worse than a constant: one 4-candle range is too noisy on its own. Averaging 24 of them (rolling mean) makes it the best baseline.

### The 6 folds from 2024-01 (16,744 test rows)

| Predictor | MAE | RMSE | R² | Spearman, mean of folds | Mean train MAE | Mean test MAE |
|---|---|---|---|---|---|---|
| **Gradient boosting** | **0.3247** | 0.4177 | **0.629** | 0.624 | 0.3060 | 0.3250 |
| Ridge | 0.3738 | 0.4901 | 0.489 | 0.555 | 0.3618 | 0.3745 |
| Rolling mean | 0.3907 | 0.4938 | 0.482 | 0.376 | 0.4178 | 0.3904 |
| Persistence | 0.4942 | 0.6189 | 0.186 | 0.301 | 0.5133 | 0.4938 |
| Hour-of-day mean | 0.5043 | 0.6620 | 0.068 | 0.336 | 0.4010 | 0.5074 |
| Training mean | 0.5425 | 0.6858 | 0.000 | n/a | 0.4746 | 0.5450 |

## Per fold

### MAE and folds won against the best baseline of the fold

| Fold | Test start | Gradient boosting | Ridge | Persistence | Rolling mean | Hour-of-day mean | Training mean | Best baseline | Gradient boosting gain | Ridge gain |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2021-01-01 | 0.3258 | 0.3678 | 0.5333 | 0.4144 | 0.3614 | 0.4304 | Hour mean | +9.9% win | -1.8% lose |
| 2 | 2021-07-01 | 0.3170 | 0.3696 | 0.5479 | 0.4507 | 0.3504 | 0.4549 | Hour mean | +9.5% win | -5.5% lose |
| 3 | 2022-01-01 | 0.3092 | 0.3618 | 0.5047 | 0.4259 | 0.3811 | 0.4713 | Hour mean | +18.9% win | +5.1% win |
| 4 | 2022-07-01 | 0.3066 | 0.3534 | 0.5117 | 0.4273 | 0.3247 | 0.4183 | Hour mean | +5.6% win | -8.9% lose |
| 5 | 2023-01-01 | 0.3184 | 0.3599 | 0.5554 | 0.4526 | 0.3411 | 0.4503 | Hour mean | +6.7% win | -5.5% lose |
| 6 | 2023-07-01 | 0.3217 | 0.3893 | 0.5562 | 0.4417 | 0.4208 | 0.5132 | Hour mean | +23.5% win | +7.5% win |
| 7 | 2024-01-01 | 0.3187 | 0.3651 | 0.5284 | 0.4470 | 0.3830 | 0.4729 | Hour mean | +16.8% win | +4.7% win |
| 8 | 2024-07-01 | 0.3053 | 0.3459 | 0.5271 | 0.4084 | 0.3334 | 0.4113 | Hour mean | +8.4% win | -3.7% lose |
| 9 | 2025-01-01 | 0.3252 | 0.3433 | 0.4764 | 0.3713 | 0.4591 | 0.4838 | Rolling mean | +12.4% win | +7.5% win |
| 10 | 2025-07-01 | 0.3174 | 0.3516 | 0.4859 | 0.3726 | 0.4727 | 0.5004 | Rolling mean | +14.8% win | +5.6% win |
| 11 | 2026-01-01 | 0.3402 | 0.4499 | 0.4645 | 0.3788 | 0.7854 | 0.7898 | Rolling mean | +10.2% win | -18.7% lose |
| 12 | 2026-07-01 | 0.3433 | 0.3910 | 0.4804 | 0.3642 | 0.6110 | 0.6118 | Rolling mean | +5.7% win | -7.4% lose |

**Folds won:** gradient boosting 12 of 12 (6 of 6 from 2024-01); ridge 5 of 12 (3 of 6 from 2024-01).

Against each single baseline, ridge wins 12 of 12 vs persistence, 10 of 12 vs rolling mean, 7 of 12 vs hour-of-day mean and 12 of 12 vs the training mean. It fails because the best baseline changes: hour-of-day mean is strong until 2024, then breaks when the volatility level shifts, and the rolling mean takes over.

Gradient boosting's MAE is steady across folds (0.305 to 0.343), including 2026, where two of the baselines roughly doubled their error.

### R² per fold

| Fold | Gradient boosting | Ridge | Persistence | Rolling mean | Hour-of-day mean |
|---|---|---|---|---|---|
| 1 | 0.451 | 0.284 | -0.461 | 0.072 | 0.304 |
| 2 | 0.493 | 0.314 | -0.492 | -0.022 | 0.391 |
| 3 | 0.547 | 0.388 | -0.137 | 0.190 | 0.285 |
| 4 | 0.446 | 0.273 | -0.479 | -0.042 | 0.358 |
| 5 | 0.500 | 0.350 | -0.523 | -0.028 | 0.402 |
| 6 | 0.584 | 0.411 | -0.243 | 0.212 | 0.314 |
| 7 | 0.512 | 0.380 | -0.287 | 0.077 | 0.305 |
| 8 | 0.436 | 0.280 | -0.572 | 0.003 | 0.289 |
| 9 | 0.541 | 0.484 | 0.069 | 0.428 | 0.033 |
| 10 | 0.590 | 0.493 | 0.051 | 0.431 | 0.070 |
| 11 | 0.782 | 0.566 | 0.625 | 0.756 | -0.017 |
| 12 | 0.642 | 0.543 | 0.342 | 0.615 | -0.037 |

### Spearman rank correlation per fold

| Fold | Gradient boosting | Ridge | Persistence | Rolling mean | Hour-of-day mean |
|---|---|---|---|---|---|
| 1 | 0.652 | 0.519 | 0.226 | 0.263 | 0.554 |
| 2 | 0.697 | 0.554 | 0.234 | 0.143 | 0.646 |
| 3 | 0.737 | 0.633 | 0.384 | 0.398 | 0.554 |
| 4 | 0.669 | 0.525 | 0.254 | 0.130 | 0.614 |
| 5 | 0.704 | 0.587 | 0.241 | 0.176 | 0.638 |
| 6 | 0.717 | 0.587 | 0.257 | 0.283 | 0.611 |
| 7 | 0.725 | 0.636 | 0.353 | 0.331 | 0.547 |
| 8 | 0.653 | 0.532 | 0.184 | 0.197 | 0.538 |
| 9 | 0.648 | 0.624 | 0.369 | 0.505 | 0.305 |
| 10 | 0.698 | 0.639 | 0.404 | 0.545 | 0.313 |
| 11 | 0.628 | 0.559 | 0.381 | 0.460 | 0.176 |
| 12 | 0.394 | 0.340 | 0.115 | 0.220 | 0.139 |

**The last fold is the weakest.** In 2026 second half gradient boosting's rank correlation drops to 0.39, from 0.63 to 0.74 in every earlier fold. It still has the lowest MAE there, but its ability to rank calm and busy periods was clearly worse in the most recent six months. That is worth watching.

RMSE and train MAE per fold are in the raw output.

## Bucket table

Each fold's test predictions are split into 5 equal groups, from lowest (1) to highest (5) predicted volatility, then pooled; about 6,750 rows per group. The training mean is left out because a constant cannot rank. The best baseline on pooled MAE is the **rolling mean**.

### Mean realised range of the next 4 candles, in USD

| Predictor | Group 1 | Group 2 | Group 3 | Group 4 | Group 5 | Group 5 / Group 1 | Rises at every step |
|---|---|---|---|---|---|---|---|
| **Gradient boosting** | 11.07 | 13.66 | 16.51 | 20.44 | 30.10 | 2.72 | Yes |
| Ridge | 11.73 | 14.07 | 16.38 | 20.43 | 29.17 | 2.49 | Yes |
| **Rolling mean (best baseline)** | 14.38 | 15.31 | 16.67 | 18.99 | 26.43 | 1.84 | Yes |
| Persistence | 14.08 | 16.24 | 17.43 | 19.29 | 24.75 | 1.76 | Yes |
| Hour-of-day mean | 15.42 | 16.45 | 15.93 | 18.37 | 25.61 | 1.66 | No |

### The same in basis points of the close (removes the price-level effect)

| Predictor | Group 1 | Group 2 | Group 3 | Group 4 | Group 5 | Group 5 / Group 1 | Rises at every step |
|---|---|---|---|---|---|---|---|
| **Gradient boosting** | 37.6 | 46.9 | 56.6 | 70.8 | 102.3 | 2.72 | Yes |
| Ridge | 40.5 | 48.7 | 56.5 | 70.3 | 98.1 | 2.42 | Yes |
| **Rolling mean (best baseline)** | 52.0 | 54.2 | 57.7 | 64.6 | 85.7 | 1.65 | Yes |
| Persistence | 48.7 | 56.8 | 60.8 | 66.6 | 81.4 | 1.67 | Yes |
| Hour-of-day mean | 49.2 | 54.0 | 55.1 | 64.7 | 91.3 | 1.86 | Yes |

Both models show a clear, steady rise and separate the groups more widely than any baseline. The basis-point table was added beyond the brief because the gold price more than doubled over the test period, which distorts dollar ranges.

## Permutation importance, last fold (test from 2026-07-01)

Rise in MAE when one feature is scrambled.

| Rank | Gradient boosting | MAE increase | Ridge | MAE increase |
|---|---|---|---|---|
| 1 | `hour` | 0.0208 | `cal_event_next_4h` | 0.0446 |
| 2 | `atr_14` | 0.0156 | `atr_14` | 0.0117 |
| 3 | `cal_hours_to_next` | 0.0052 | `dist_high_120` | 0.0111 |
| 4 | `day_of_week` | 0.0016 | `rsi_14` | 0.0082 |
| 5 | `close_vs_sma_20` | 0.0003 | `macd_hist` | 0.0072 |
| 6 | `dist_prev_day_low` | 0.0003 | `day_of_week` | 0.0059 |
| 7 | `dist_low_120` | 0.0003 | `close_vs_sma_20` | 0.0036 |
| 8 | `macd_hist` | 0.0002 | `range` | 0.0028 |
| 9 | `body` | 0.0002 | `sma_20_slope` | 0.0025 |
| 10 | `vol_24` | 0.0001 | `cal_hours_since_last` | 0.0019 |

Gradient boosting relies on three things: the hour of day, the recent average range, and the time to the next high-impact event. Everything else adds almost nothing. The calendar features, which did nothing for direction in Part 4, do carry information about volatility. Permutation importance understates features that overlap with each other (for example `atr_14`, `vol_24` and `vol_72`), and this is one fold only.

## Shuffled-target sanity check (gradient boosting, seed 42)

| Fold | MAE | R² | Spearman |
|---|---|---|---|
| 1 | 0.4317 | -0.005 | -0.120 |
| 2 | 0.4548 | 0.000 | -0.020 |
| 3 | 0.4710 | 0.002 | 0.091 |
| 4 | 0.4163 | 0.009 | 0.249 |
| 5 | 0.4500 | 0.001 | 0.142 |
| 6 | 0.5110 | 0.008 | 0.091 |
| 7 | 0.4724 | 0.003 | 0.124 |
| 8 | 0.4117 | -0.002 | -0.132 |
| 9 | 0.4830 | 0.003 | 0.093 |
| 10 | 0.5001 | 0.001 | 0.166 |
| 11 | 0.8004 | -0.027 | -0.202 |
| 12 | 0.6071 | 0.011 | -0.149 |

Pooled: MAE 0.4992, **R² -0.002**. As expected, a model trained on shuffled targets is no better than the training mean (MAE 0.4991).

## Files

- `data/oos_vol_predictions.csv` – 33,751 out-of-sample rows: time, fold, y, realised range in USD, both models and all four baselines.
- `data/vol_walk_forward.png` – MAE per fold for models and baselines.

## Caveats

- **Not a trading signal.** Volatility is not direction. No backtest was run, no costs were applied, and no profit is promised or implied.
- **Simple baselines.** The model was compared with the four baselines in the brief. A baseline combining hour of day with the recent level, or a standard volatility model, could be considerably stronger; this was not tested.
- **One data source.** MetaQuotes-Demo prices and the MetaQuotes calendar. A real broker's candles (especially highs and lows) may differ.
- **Regime change.** 2026 is much more volatile than the training history, and the latest fold shows the weakest ranking ability.
- **Overlapping targets.** Each target covers 4 candles, so neighbouring rows share most of their information; the 33,751 test rows are worth far fewer independent ones.
- **Beyond the brief:** the basis-point bucket table, the mean-of-folds Spearman, the typical error factor and the two direct look-ahead tests were added. Nothing else was changed.
- **No tuning.** Target, features, baselines, model settings, folds and purge were fixed in advance and not changed after seeing results. No existing data file or earlier report was modified (file hashes identical before and after).

## Raw output

### volatility.py

```

================================================================================================
DATASET
================================================================================================
Candles read: 50000
Rows dropped:
  no 4 future candles:                4
  horizon longer than 6 hours:        2020
  warm-up (NaN features or baselines): 199
  future range is exactly zero:       0

Features: 31 (27 price/time + 4 calendar)
Rows: 47786
Date range: 2018-07-09 01:00:00 to 2026-12-24 08:00:00
Same rows as the Part 1 dataset: True

================================================================================================
TARGET  y = log(future_range),  future_range = range of candles t+1..t+4 / close[t]
================================================================================================
y: mean -5.3266, std 0.6244
future_range in basis points of the close: mean 59.8, median 47.3
future range in USD: mean 15.39, median 9.45

Target per year:
      rows  y_mean   y_std   y_p10  y_median   y_p90  range_usd_median  range_usd_mean  range_bps_median
year                                                                                                    
2018  2732 -5.7008  0.4711 -6.2787   -5.7231 -5.0970             4.000          4.5695           32.6968
2019  5631 -5.6393  0.5868 -6.3666   -5.6691 -4.8664             4.750          6.0131           34.5106
2020  5672 -5.1638  0.5999 -5.9018   -5.2049 -4.3941             9.790         12.2641           54.8975
2021  5668 -5.4413  0.5571 -6.1368   -5.4718 -4.6896             7.550          9.1734           42.0357
2022  5681 -5.3535  0.5512 -6.0453   -5.3808 -4.6332             8.280         10.0149           46.0408
2023  5658 -5.5506  0.5823 -6.2675   -5.5884 -4.7578             7.235          9.0242           37.4117
2024  5694 -5.4000  0.5511 -6.0984   -5.4189 -4.6914            10.720         12.6832           44.3217
2025  5655 -5.1503  0.5521 -5.8414   -5.1650 -4.4280            19.360         23.8780           57.1299
2026  5395 -4.7052  0.5192 -5.3180   -4.7450 -4.0447            37.690         46.7747           86.9482

================================================================================================
SELF-CHECKS AGAINST LOOK-AHEAD
================================================================================================
Target check: y recomputed from candles t+1..t+4 for 1000 random rows, largest difference 0.00e+00
Feature check: 27 price features + 2 baselines rebuilt from candles up to t only, for 25 random rows, largest difference 0.00e+00
Calendar features use the published SCHEDULE of future events on purpose (event times only, no actual or forecast values).

================================================================================================
WALK-FORWARD
================================================================================================
 fold test_start  n_train  n_test
    1 2021-01-01    14031    2795
    2 2021-07-01    16826    2873
    3 2022-01-01    19699    2820
    4 2022-07-01    22519    2861
    5 2023-01-01    25380    2816
    6 2023-07-01    28196    2842
    7 2024-01-01    31038    2816
    8 2024-07-01    33854    2878
    9 2025-01-01    36732    2791
   10 2025-07-01    39523    2864
   11 2026-01-01    42387    2723
   12 2026-07-01    45110    2672

Per fold: mae
model   ridge  gradient_boosting  persistence  rolling_mean  hour_mean  train_mean
fold                                                                              
1      0.3678             0.3258       0.5333        0.4144     0.3614      0.4304
2      0.3696             0.3170       0.5479        0.4507     0.3504      0.4549
3      0.3618             0.3092       0.5047        0.4259     0.3811      0.4713
4      0.3534             0.3066       0.5117        0.4273     0.3247      0.4183
5      0.3599             0.3184       0.5554        0.4526     0.3411      0.4503
6      0.3893             0.3217       0.5562        0.4417     0.4208      0.5132
7      0.3651             0.3187       0.5284        0.4470     0.3830      0.4729
8      0.3459             0.3053       0.5271        0.4084     0.3334      0.4113
9      0.3433             0.3252       0.4764        0.3713     0.4591      0.4838
10     0.3516             0.3174       0.4859        0.3726     0.4727      0.5004
11     0.4499             0.3402       0.4645        0.3788     0.7854      0.7898
12     0.3910             0.3433       0.4804        0.3642     0.6110      0.6118

Per fold: rmse
model   ridge  gradient_boosting  persistence  rolling_mean  hour_mean  train_mean
fold                                                                              
1      0.4675             0.4094       0.6679        0.5321     0.4610      0.5525
2      0.4686             0.4030       0.6912        0.5722     0.4416      0.5659
3      0.4602             0.3956       0.6271        0.5294     0.4972      0.5881
4      0.4511             0.3940       0.6436        0.5401     0.4241      0.5292
5      0.4531             0.3972       0.6934        0.5697     0.4345      0.5619
6      0.4802             0.4034       0.6976        0.5553     0.5181      0.6257
7      0.4602             0.4083       0.6634        0.5617     0.4876      0.5847
8      0.4420             0.3912       0.6532        0.5201     0.4392      0.5209
9      0.4388             0.4138       0.5896        0.4621     0.6009      0.6111
10     0.4490             0.4038       0.6141        0.4757     0.6081      0.6305
11     0.6289             0.4457       0.5845        0.4719     0.9631      0.9551
12     0.5012             0.4435       0.6010        0.4601     0.7547      0.7410

Per fold: r2
model   ridge  gradient_boosting  persistence  rolling_mean  hour_mean  train_mean
fold                                                                              
1      0.2841             0.4509      -0.4612        0.0724     0.3037         0.0
2      0.3144             0.4928      -0.4917       -0.0224     0.3910         0.0
3      0.3875             0.5474      -0.1372        0.1895     0.2851         0.0
4      0.2734             0.4456      -0.4793       -0.0417     0.3577         0.0
5      0.3497             0.5003      -0.5231       -0.0279     0.4020         0.0
6      0.4109             0.5844      -0.2432        0.2123     0.3144         0.0
7      0.3804             0.5124      -0.2873        0.0773     0.3047         0.0
8      0.2802             0.4360      -0.5722        0.0032     0.2891         0.0
9      0.4843             0.5413       0.0690        0.4281     0.0332         0.0
10     0.4928             0.5897       0.0513        0.4307     0.0696         0.0
11     0.5664             0.7823       0.6254        0.7559    -0.0168         0.0
12     0.5425             0.6418       0.3421        0.6145    -0.0374         0.0

Per fold: spearman
model   ridge  gradient_boosting  persistence  rolling_mean  hour_mean  train_mean
fold                                                                              
1      0.5187             0.6516       0.2261        0.2627     0.5535         NaN
2      0.5537             0.6974       0.2338        0.1428     0.6460         NaN
3      0.6331             0.7371       0.3835        0.3981     0.5539         NaN
4      0.5248             0.6694       0.2543        0.1303     0.6140         NaN
5      0.5869             0.7044       0.2407        0.1755     0.6375         NaN
6      0.5874             0.7174       0.2573        0.2828     0.6108         NaN
7      0.6360             0.7251       0.3525        0.3306     0.5470         NaN
8      0.5321             0.6525       0.1838        0.1974     0.5379         NaN
9      0.6241             0.6482       0.3686        0.5051     0.3050         NaN
10     0.6388             0.6984       0.4035        0.5451     0.3132         NaN
11     0.5589             0.6275       0.3810        0.4598     0.1759         NaN
12     0.3404             0.3942       0.1151        0.2203     0.1387         NaN

Per fold: train_mae
model   ridge  gradient_boosting  persistence  rolling_mean  hour_mean  train_mean
fold                                                                              
1      0.3588             0.2974       0.4892        0.4008     0.4403      0.4946
2      0.3599             0.3002       0.4964        0.4029     0.4276      0.4846
3      0.3606             0.3011       0.5040        0.4099     0.4144      0.4793
4      0.3608             0.3016       0.5041        0.4119     0.4109      0.4787
5      0.3602             0.3016       0.5050        0.4137     0.4016      0.4724
6      0.3602             0.3029       0.5100        0.4176     0.3954      0.4703
7      0.3621             0.3039       0.5142        0.4198     0.3957      0.4727
8      0.3624             0.3049       0.5154        0.4221     0.3948      0.4729
9      0.3612             0.3050       0.5163        0.4209     0.3901      0.4682
10     0.3600             0.3066       0.5135        0.4175     0.3959      0.4698
11     0.3596             0.3074       0.5116        0.4144     0.4021      0.4723
12     0.3651             0.3080       0.5088        0.4123     0.4273      0.4919

================================================================================================
POOLED RESULTS (all test predictions together)
================================================================================================
All 12 folds:
                   n_test     mae    rmse      r2  spearman  mean_fold_spearman  mean_train_mae  mean_test_mae
model                                                                                                         
ridge               33751  0.3703  0.4769  0.4283    0.6755              0.5612          0.3609         0.3707
gradient_boosting   33751  0.3205  0.4091  0.5793    0.7496              0.6603          0.3034         0.3207
persistence         33751  0.5147  0.6455 -0.0475    0.4364              0.2833          0.5074         0.5143
rolling_mean        33751  0.4133  0.5230  0.3125    0.5050              0.3042          0.4136         0.4129
hour_mean           33751  0.4332  0.5709  0.1808    0.4651              0.4695          0.4080         0.4353
train_mean          33751  0.4991  0.6307  0.0000    0.2206                 NaN          0.4773         0.5007

The 6 folds from 2024-01:
                   n_test     mae    rmse      r2  spearman  mean_fold_spearman  mean_train_mae  mean_test_mae
model                                                                                                         
ridge               16744  0.3738  0.4901  0.4893    0.6775              0.5551          0.3618         0.3745
gradient_boosting   16744  0.3247  0.4177  0.6291    0.7247              0.6243          0.3060         0.3250
persistence         16744  0.4942  0.6189  0.1857    0.4659              0.3007          0.5133         0.4938
rolling_mean        16744  0.3907  0.4938  0.4815    0.5827              0.3764          0.4178         0.3904
hour_mean           16744  0.5043  0.6620  0.0681    0.3591              0.3363          0.4010         0.5074
train_mean          16744  0.5425  0.6858  0.0000    0.4383                 NaN          0.4746         0.5450

MAE is in log units: an MAE of m means the prediction is typically off by a factor of exp(m).
model
ridge                1.448
gradient_boosting    1.378
persistence          1.673
rolling_mean         1.512
hour_mean            1.542
train_mean           1.647

================================================================================================
FOLDS WHERE A MODEL BEATS THE BEST BASELINE OF THAT FOLD (MAE)
================================================================================================
     best_baseline  best_baseline_mae  ridge_mae  ridge_wins  ridge_mae_gain_pct  gradient_boosting_mae  gradient_boosting_wins  gradient_boosting_mae_gain_pct
fold                                                                                                                                                           
1        hour_mean             0.3614     0.3678       False             -1.7769                 0.3258                    True                          9.8558
2        hour_mean             0.3504     0.3696       False             -5.4949                 0.3170                    True                          9.5381
3        hour_mean             0.3811     0.3618        True              5.0782                 0.3092                    True                         18.8707
4        hour_mean             0.3247     0.3534       False             -8.8672                 0.3066                    True                          5.5501
5        hour_mean             0.3411     0.3599       False             -5.5044                 0.3184                    True                          6.6736
6        hour_mean             0.4208     0.3893        True              7.4752                 0.3217                    True                         23.5434
7        hour_mean             0.3830     0.3651        True              4.6753                 0.3187                    True                         16.8000
8        hour_mean             0.3334     0.3459       False             -3.7308                 0.3053                    True                          8.4310
9     rolling_mean             0.3713     0.3433        True              7.5484                 0.3252                    True                         12.4136
10    rolling_mean             0.3726     0.3516        True              5.6359                 0.3174                    True                         14.8212
11    rolling_mean             0.3788     0.4499       False            -18.7470                 0.3402                    True                         10.1990
12    rolling_mean             0.3642     0.3910       False             -7.3594                 0.3433                    True                          5.7282
  ridge: 5 of 12; from 2024-01: 3 of 6
  gradient_boosting: 12 of 12; from 2024-01: 6 of 6

Best baseline on pooled MAE: rolling_mean
Folds won by each model against each single baseline (MAE):
  ridge: persistence 12/12, rolling_mean 10/12, hour_mean 7/12, train_mean 12/12
  gradient_boosting: persistence 12/12, rolling_mean 12/12, hour_mean 12/12, train_mean 12/12

================================================================================================
BUCKET TABLE: realised future range by predicted-volatility group
================================================================================================
Each fold's test predictions are split into 5 equal groups (1 = lowest predicted
volatility, 5 = highest), then pooled. A useful predictor rises clearly from 1 to 5.
The best baseline is rolling_mean. train_mean is left out: a constant cannot rank.

Mean realised future range in USD:
                     group_1    group_2    group_3    group_4    group_5 group5_div_group1 rises_every_step
predictor                                                                                                  
ridge              11.733948  14.070196  16.384919  20.426861  29.167302          2.485719             True
gradient_boosting  11.073512   13.66025  16.508622  20.444847  30.096149           2.71785             True
persistence        14.079331   16.23519  17.430317  19.287387  24.750834          1.757955             True
rolling_mean       14.383671  15.308433  16.674466   18.98625  26.428814          1.837418             True
hour_mean          15.421236  16.449475  15.927214  18.371899  25.611253          1.660778            False

Mean realised future range in basis points of the close (removes the price-level effect):
                     group_1    group_2    group_3    group_4     group_5 group5_div_group1 rises_every_step
predictor                                                                                                   
ridge              40.462524  48.745503  56.545765  70.330934   98.072372          2.423783             True
gradient_boosting  37.597187  46.862552   56.60024  70.756565  102.341196          2.722044             True
persistence        48.675818  56.751774  60.811453   66.56443   81.353792          1.671339             True
rolling_mean       51.991692  54.176091  57.710815  64.592331   85.679627          1.647948             True
hour_mean          49.170314  53.974974  55.061974  64.665336   91.278359          1.856371             True

Rows per group: about 6750

================================================================================================
PERMUTATION IMPORTANCE on the last fold's test block (rise in MAE when a feature is scrambled)
================================================================================================

ridge, test from 2026-07-01, top 10:
                      mae_increase     std
cal_event_next_4h           0.0446  0.0031
atr_14                      0.0117  0.0025
dist_high_120               0.0111  0.0005
rsi_14                      0.0082  0.0006
macd_hist                   0.0072  0.0007
day_of_week                 0.0059  0.0006
close_vs_sma_20             0.0036  0.0005
range                       0.0028  0.0014
sma_20_slope                0.0025  0.0001
cal_hours_since_last        0.0019  0.0010

gradient_boosting, test from 2026-07-01, top 10:
                   mae_increase     std
hour                     0.0208  0.0031
atr_14                   0.0156  0.0026
cal_hours_to_next        0.0052  0.0010
day_of_week              0.0016  0.0001
close_vs_sma_20          0.0003  0.0003
dist_prev_day_low        0.0003  0.0001
dist_low_120             0.0003  0.0001
macd_hist                0.0002  0.0001
body                     0.0002  0.0002
vol_24                   0.0001  0.0001

================================================================================================
SHUFFLED-TARGET SANITY CHECK (gradient boosting, seed 42)
================================================================================================
         mae    rmse      r2  spearman
fold                                  
1     0.4317  0.5539 -0.0050   -0.1198
2     0.4548  0.5659  0.0001   -0.0198
3     0.4710  0.5874  0.0022    0.0911
4     0.4163  0.5269  0.0087    0.2487
5     0.4500  0.5615  0.0013    0.1422
6     0.5110  0.6232  0.0078    0.0909
7     0.4724  0.5840  0.0025    0.1244
8     0.4117  0.5214 -0.0017   -0.1318
9     0.4830  0.6100  0.0034    0.0925
10    0.5001  0.6302  0.0010    0.1661
11    0.8004  0.9677 -0.0267   -0.2019
12    0.6071  0.7369  0.0110   -0.1489
Pooled: MAE 0.4992, R2 -0.0022, Spearman 0.2156
Expected: R2 about 0 or negative.

================================================================================================
PASS RULE
================================================================================================
Useful only if the model beats the best naive baseline of the fold on MAE in
>= 9 of 12 folds AND in >= 4 of the 6 folds from 2024-01.

            model  folds_won_of_12  rule1_ge_9  folds_won_2024_of_6  rule2_ge_4  pooled_mae  best_baseline_pooled_mae  pooled_r2                    result
            ridge                5       False                    3       False      0.3703                    0.4133     0.4283 no improvement over naive
gradient_boosting               12        True                    6        True      0.3205                    0.4133     0.5793                    USEFUL

Highest pooled R2: 0.5793 (below the 0.7 leakage alarm)

Saved: D:\Projects\gold-bot\data\oos_vol_predictions.csv (33751 rows)
Saved: D:\Projects\gold-bot\data\vol_walk_forward.png
```


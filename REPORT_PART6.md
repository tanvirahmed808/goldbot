# Gold Bot – Report Part 6: A small PyTorch network for the volatility problem

Date: 2026-12-24
Data and calendar: MetaQuotes-Demo server (demo). No MT5 connection was used in this part.
Script: `volatility_nn.py` (hand-written training loop). Learning notes: `LEARN_PYTORCH.md`.
PyTorch: **2.16.0+cpu** (CPU only), added to `requirements.txt`.
Setup: same target, same 31 features, same 12 walk-forward folds, same 4-row purge as Part 5. Nothing was tuned.

## Verdict

**The network passes the pass rule, but it is worse than gradient boosting in every one of the 12 folds.** Gradient boosting also still passes against the new, stronger baseline. Ridge does not.

| Model | Folds won vs best naive baseline (need 9 of 12) | Folds won from 2024-01 (need 4 of 6) | Pooled MAE | Pooled R² | Folds won vs gradient boosting | Result |
|---|---|---|---|---|---|---|
| Gradient boosting (Part 5) | 12 – pass | 6 – pass | **0.3205** | **0.579** | – | **Useful** |
| Network, average of 3 seeds | 11 – pass | 6 – pass | 0.3329 | 0.546 | 0 of 12 | **Useful**, but worse than gradient boosting |
| Combined baseline (new, naive) | – | – | 0.3514 | 0.490 | – | best naive baseline |
| Ridge (Part 5) | 1 – fail | 1 – fail | 0.3703 | 0.428 | – | **No improvement over naive** |
| Rolling mean (best Part 5 baseline) | – | – | 0.4133 | 0.313 | – | naive |

"Best naive baseline" now means the best of five in each fold: the four from Part 5 plus the new combined one. MAE is in log units, lower is better.

- **Network vs naive:** the 3-seed average beats the best naive baseline in 11 of 12 folds, by 1.6% to 8.5% on MAE. It loses fold 1 by 0.0004 (0.3467 against 0.3463).
- **Network vs gradient boosting:** worse in all 12 folds, by 1.9% to 6.4% on MAE (3.9% pooled). No single seed beats gradient boosting in any fold either. As the brief expected for small tabular data, the network is not better.
- **Seeds:** the three seeds are close. Pooled MAE runs from 0.3351 to 0.3367, a range of 0.0016. The gap to gradient boosting is 0.0124, about eight times that range, so the gap is not seed luck.
- **Part 5 re-check:** gradient boosting still wins 12 of 12 folds against the stronger baseline, but its margin is smaller: 4.3% to 10.9% per fold, down from 5.6% to 23.5% in Part 5.
- **Ridge is now behind a naive baseline:** the combined baseline has a lower pooled MAE (0.3514) than ridge (0.3703), and ridge wins only 1 fold of 12.

Three things keep this in proportion:

**1. This says nothing about direction and is not a trading signal by itself.** Both models predict how much gold will move in the next 4 hours, not which way. Parts 1 to 4 found no directional edge. No backtest was run and no profit is implied.

**2. Most of what the models know is simple.** The combined baseline uses only two ideas: the recent level of volatility and the hour of day. On pooled MAE it closes about two thirds of the gap between the best Part 5 baseline (rolling mean, 0.4133) and gradient boosting (0.3205). What the models add on top of it is real but modest: 8.8% lower MAE for gradient boosting, 5.3% for the network.

**3. The network adds nothing here that gradient boosting does not already do better**, and it needs more machinery: a validation split, early stopping, three seeds and 650 seconds to train 36 networks. Its value in this part is as a learning exercise.

## What was run

**Network (fixed):** 31 inputs → Linear 32 → ReLU → Dropout 0.1 → Linear 16 → ReLU → Linear 1. That is 1,569 trainable weights. Loss MSE. Adam, learning rate 0.001, weight decay 0.0001. Batch size 256. At most 50 epochs. Early stopping after 5 epochs without a better validation loss, then the best weights are restored. Seeds 42, 43 and 44 for every fold; `nn_avg` is the average of the three predictions.

**How each fold's training window is split, in time order:**

`[ fit part ][ 4 rows purged ][ validation: last 10% ]` then `[ 4 rows purged ][ test block ]`

- The scaler and the weights only see the fit part.
- The validation part only decides when training stops.
- The test block is used once, for the final score.

**Training loop:** written by hand in `train_network()` with a comment on every step: Dataset, DataLoader (shuffle only for the fit set), `model.train()`, forward pass, loss, `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`, `model.eval()` with `torch.no_grad()` for validation, and saving the best weights.

**Choices the brief left open.** All were fixed before the first run and not changed afterwards.

| Choice | What was done | Why |
|---|---|---|
| Target scaling | y is standardised with the mean and standard deviation of the fit part; predictions are converted back to log units before scoring | y averages about -5.3 and an untrained network starts near 0, so without this the first epochs are spent learning the offset. The loss is therefore in standardised units: 1.0 means as bad as always predicting the mean |
| Which network the pass rule judges | The 3-seed average; each seed is also reported | The brief asks for both, and one of them has to be the headline |
| Ridge, gradient boosting, Part 5 baselines | Not refitted: read from `data/oos_vol_predictions.csv` | Guarantees they are exactly the Part 5 predictions |
| Validation size | `int(10% of the training window)` rows, taken from the end | The brief's rule, made exact |
| CPU threads | 1 | The same seed gives the same numbers on every run |

## The stronger baseline

**Combined baseline** = rolling mean (24 rows of the last-4-candle log range) + (hour-of-day mean of y − overall mean of y). Both means come from the fold's training rows only.

| Predictor | Pooled MAE | Pooled R² | Spearman, mean of folds | Best naive baseline of the fold in |
|---|---|---|---|---|
| Combined (new) | 0.3514 | 0.490 | 0.587 | 7 of 12 folds |
| Rolling mean | 0.4133 | 0.313 | 0.304 | 2 of 12 folds |
| Hour-of-day mean | 0.4332 | 0.181 | 0.470 | 3 of 12 folds |

The combined baseline is clearly stronger than either of its two parts. It is the best naive baseline in folds 1, 2, 3, 6, 7, 9 and 10. Hour-of-day mean alone is still best in folds 4, 5 and 8, and the rolling mean alone in folds 11 and 12 (2026), where the hour-of-day pattern learned from calmer years hurts more than it helps.

**Part 5 re-checked.** Against the four Part 5 baselines only, gradient boosting won 12 of 12. Against all five it still wins 12 of 12 and 6 of 6 from 2024-01, so the Part 5 verdict stands. Ridge drops from 5 of 12 to 1 of 12.

## Pooled results

MAE and RMSE are in log units (lower is better). R² is out-of-sample, measured against each fold's training mean, as in Part 5. The error factor is exp(MAE): 1.40 means the realised range is typically 40% above or below the prediction.

### All 12 folds (33,751 test rows)

| Predictor | MAE | RMSE | R² | Spearman, mean of folds | Spearman, pooled | Error factor |
|---|---|---|---|---|---|---|
| **Gradient boosting** | **0.3205** | 0.4091 | **0.5793** | 0.6603 | 0.7496 | 1.378 |
| Network, 3-seed average | 0.3329 | 0.4250 | 0.5459 | 0.6326 | 0.7274 | 1.395 |
| Network, seed 43 | 0.3351 | 0.4278 | 0.5399 | 0.6257 | 0.7220 | 1.398 |
| Network, seed 44 | 0.3357 | 0.4282 | 0.5392 | 0.6253 | 0.7212 | 1.399 |
| Network, seed 42 | 0.3367 | 0.4299 | 0.5354 | 0.6267 | 0.7209 | 1.400 |
| Combined baseline | 0.3514 | 0.4506 | 0.4897 | 0.5872 | 0.6975 | 1.421 |
| Ridge | 0.3703 | 0.4769 | 0.4283 | 0.5612 | 0.6755 | 1.448 |
| Rolling mean | 0.4133 | 0.5230 | 0.3125 | 0.3042 | 0.5050 | 1.512 |
| Hour-of-day mean | 0.4332 | 0.5709 | 0.1808 | 0.4695 | 0.4651 | 1.542 |
| Training mean | 0.4991 | 0.6307 | 0.0000 | n/a | 0.2206 | 1.647 |
| Persistence | 0.5147 | 0.6455 | -0.0475 | 0.2833 | 0.4364 | 1.673 |

As in Part 5, read the mean-of-folds Spearman, not the pooled one: pooling mixes calm and wild years and rewards anything that tracks the overall level.

### The 6 folds from 2024-01 (16,744 test rows)

| Predictor | MAE | RMSE | R² | Spearman, mean of folds |
|---|---|---|---|---|
| **Gradient boosting** | **0.3247** | 0.4177 | **0.6291** | 0.6243 |
| Network, 3-seed average | 0.3372 | 0.4344 | 0.5987 | 0.6009 |
| Network, seed 43 | 0.3402 | 0.4385 | 0.5913 | 0.5906 |
| Network, seed 44 | 0.3403 | 0.4378 | 0.5926 | 0.5926 |
| Network, seed 42 | 0.3419 | 0.4404 | 0.5877 | 0.5964 |
| Combined baseline | 0.3620 | 0.4622 | 0.5458 | 0.5464 |
| Ridge | 0.3738 | 0.4901 | 0.4893 | 0.5551 |
| Rolling mean | 0.3907 | 0.4938 | 0.4815 | 0.3764 |
| Persistence | 0.4942 | 0.6189 | 0.1857 | 0.3007 |
| Hour-of-day mean | 0.5043 | 0.6620 | 0.0681 | 0.3363 |
| Training mean | 0.5425 | 0.6858 | 0.0000 | n/a |

The order is the same in the recent folds: gradient boosting, then the network, then the combined baseline, then ridge.

## Per fold

### MAE, and folds won against the best naive baseline of the fold

"Best naive" is the lowest MAE among persistence, rolling mean, hour-of-day mean, training mean and the combined baseline. Gain = how much lower the model's MAE is than that baseline's.

| Fold | Test start | Network avg | Seed 42 | Seed 43 | Seed 44 | Gradient boosting | Ridge | Rolling mean | Combined | Best naive | Network avg gain | Gradient boosting gain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2021-01-01 | 0.3467 | 0.3500 | 0.3503 | 0.3477 | 0.3258 | 0.3678 | 0.4144 | 0.3463 | Combined 0.3463 | -0.1% lose | +5.9% win |
| 2 | 2021-07-01 | 0.3359 | 0.3389 | 0.3353 | 0.3411 | 0.3170 | 0.3696 | 0.4507 | 0.3478 | Combined 0.3478 | +3.4% win | +8.9% win |
| 3 | 2022-01-01 | 0.3170 | 0.3202 | 0.3165 | 0.3205 | 0.3092 | 0.3618 | 0.4259 | 0.3288 | Combined 0.3288 | +3.6% win | +6.0% win |
| 4 | 2022-07-01 | 0.3175 | 0.3187 | 0.3206 | 0.3201 | 0.3066 | 0.3534 | 0.4273 | 0.3382 | Hour mean 0.3247 | +2.2% win | +5.6% win |
| 5 | 2023-01-01 | 0.3243 | 0.3255 | 0.3265 | 0.3258 | 0.3184 | 0.3599 | 0.4526 | 0.3486 | Hour mean 0.3411 | +4.9% win | +6.7% win |
| 6 | 2023-07-01 | 0.3308 | 0.3362 | 0.3311 | 0.3327 | 0.3217 | 0.3893 | 0.4417 | 0.3362 | Combined 0.3362 | +1.6% win | +4.3% win |
| 7 | 2024-01-01 | 0.3271 | 0.3288 | 0.3298 | 0.3284 | 0.3187 | 0.3651 | 0.4470 | 0.3575 | Combined 0.3575 | +8.5% win | +10.9% win |
| 8 | 2024-07-01 | 0.3176 | 0.3218 | 0.3178 | 0.3202 | 0.3053 | 0.3459 | 0.4084 | 0.3366 | Hour mean 0.3334 | +4.7% win | +8.4% win |
| 9 | 2025-01-01 | 0.3332 | 0.3329 | 0.3361 | 0.3370 | 0.3252 | 0.3433 | 0.3713 | 0.3586 | Combined 0.3586 | +7.1% win | +9.3% win |
| 10 | 2025-07-01 | 0.3345 | 0.3438 | 0.3426 | 0.3355 | 0.3174 | 0.3516 | 0.3726 | 0.3472 | Combined 0.3472 | +3.7% win | +8.6% win |
| 11 | 2026-01-01 | 0.3596 | 0.3635 | 0.3609 | 0.3624 | 0.3402 | 0.4499 | 0.3788 | 0.3902 | Rolling mean 0.3788 | +5.1% win | +10.2% win |
| 12 | 2026-07-01 | 0.3533 | 0.3625 | 0.3559 | 0.3605 | 0.3433 | 0.3910 | 0.3642 | 0.3845 | Rolling mean 0.3642 | +3.0% win | +5.7% win |

**Folds won against the best naive baseline:**

| Model | Of 12 | Of the 6 from 2024-01 |
|---|---|---|
| Gradient boosting | 12 | 6 |
| Network, 3-seed average | 11 | 6 |
| Network, seed 43 | 11 | 6 |
| Network, seed 44 | 11 | 6 |
| Network, seed 42 | 10 | 6 |
| Ridge | 1 | 1 |

Against each single naive baseline, the network average wins 12 of 12 except against the combined baseline, where it wins 11 of 12. Gradient boosting wins 12 of 12 against all five.

### RMSE per fold

| Fold | Network avg | Seed 42 | Seed 43 | Seed 44 | Gradient boosting | Ridge | Rolling mean | Combined |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.4381 | 0.4436 | 0.4408 | 0.4396 | 0.4094 | 0.4675 | 0.5321 | 0.4389 |
| 2 | 0.4275 | 0.4317 | 0.4280 | 0.4320 | 0.4030 | 0.4686 | 0.5722 | 0.4516 |
| 3 | 0.4051 | 0.4078 | 0.4053 | 0.4095 | 0.3956 | 0.4602 | 0.5294 | 0.4264 |
| 4 | 0.4052 | 0.4082 | 0.4083 | 0.4074 | 0.3940 | 0.4511 | 0.5401 | 0.4390 |
| 5 | 0.4052 | 0.4061 | 0.4082 | 0.4082 | 0.3972 | 0.4531 | 0.5697 | 0.4456 |
| 6 | 0.4110 | 0.4176 | 0.4109 | 0.4131 | 0.4034 | 0.4802 | 0.5553 | 0.4305 |
| 7 | 0.4185 | 0.4195 | 0.4216 | 0.4208 | 0.4083 | 0.4602 | 0.5617 | 0.4601 |
| 8 | 0.4078 | 0.4127 | 0.4076 | 0.4101 | 0.3912 | 0.4420 | 0.5201 | 0.4374 |
| 9 | 0.4276 | 0.4269 | 0.4318 | 0.4320 | 0.4138 | 0.4388 | 0.4621 | 0.4487 |
| 10 | 0.4257 | 0.4388 | 0.4364 | 0.4255 | 0.4038 | 0.4490 | 0.4757 | 0.4454 |
| 11 | 0.4702 | 0.4780 | 0.4726 | 0.4724 | 0.4457 | 0.6289 | 0.4719 | 0.4929 |
| 12 | 0.4567 | 0.4655 | 0.4603 | 0.4656 | 0.4435 | 0.5012 | 0.4601 | 0.4890 |

### R² per fold

| Fold | Network avg | Seed 42 | Seed 43 | Seed 44 | Gradient boosting | Ridge | Rolling mean | Combined |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.371 | 0.355 | 0.363 | 0.367 | 0.451 | 0.284 | 0.072 | 0.369 |
| 2 | 0.429 | 0.418 | 0.428 | 0.417 | 0.493 | 0.314 | -0.022 | 0.363 |
| 3 | 0.525 | 0.519 | 0.525 | 0.515 | 0.547 | 0.388 | 0.190 | 0.474 |
| 4 | 0.414 | 0.405 | 0.405 | 0.407 | 0.446 | 0.273 | -0.042 | 0.312 |
| 5 | 0.480 | 0.478 | 0.472 | 0.472 | 0.500 | 0.350 | -0.028 | 0.371 |
| 6 | 0.568 | 0.555 | 0.569 | 0.564 | 0.584 | 0.411 | 0.212 | 0.527 |
| 7 | 0.488 | 0.485 | 0.480 | 0.482 | 0.512 | 0.380 | 0.077 | 0.381 |
| 8 | 0.387 | 0.373 | 0.388 | 0.380 | 0.436 | 0.280 | 0.003 | 0.295 |
| 9 | 0.510 | 0.512 | 0.501 | 0.500 | 0.541 | 0.484 | 0.428 | 0.461 |
| 10 | 0.544 | 0.516 | 0.521 | 0.545 | 0.590 | 0.493 | 0.431 | 0.501 |
| 11 | 0.758 | 0.749 | 0.755 | 0.755 | 0.782 | 0.566 | 0.756 | 0.734 |
| 12 | 0.620 | 0.605 | 0.614 | 0.605 | 0.642 | 0.542 | 0.615 | 0.564 |

### Spearman rank correlation per fold

| Fold | Network avg | Seed 42 | Seed 43 | Seed 44 | Gradient boosting | Ridge | Rolling mean | Combined |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.578 | 0.563 | 0.577 | 0.573 | 0.652 | 0.519 | 0.263 | 0.604 |
| 2 | 0.645 | 0.638 | 0.646 | 0.631 | 0.697 | 0.554 | 0.143 | 0.614 |
| 3 | 0.721 | 0.718 | 0.720 | 0.711 | 0.737 | 0.633 | 0.398 | 0.679 |
| 4 | 0.643 | 0.640 | 0.633 | 0.640 | 0.669 | 0.525 | 0.130 | 0.578 |
| 5 | 0.690 | 0.686 | 0.685 | 0.686 | 0.704 | 0.587 | 0.176 | 0.621 |
| 6 | 0.708 | 0.696 | 0.705 | 0.706 | 0.717 | 0.587 | 0.283 | 0.672 |
| 7 | 0.708 | 0.707 | 0.703 | 0.703 | 0.725 | 0.636 | 0.331 | 0.637 |
| 8 | 0.624 | 0.615 | 0.625 | 0.617 | 0.652 | 0.532 | 0.197 | 0.568 |
| 9 | 0.635 | 0.637 | 0.624 | 0.630 | 0.648 | 0.624 | 0.505 | 0.604 |
| 10 | 0.667 | 0.646 | 0.643 | 0.668 | 0.698 | 0.639 | 0.545 | 0.651 |
| 11 | 0.598 | 0.601 | 0.589 | 0.586 | 0.627 | 0.559 | 0.460 | 0.526 |
| 12 | 0.374 | 0.373 | 0.360 | 0.352 | 0.394 | 0.340 | 0.220 | 0.292 |

The last fold (2026 second half) is the weakest for ranking for every predictor: 0.374 for the network, 0.394 for gradient boosting, 0.292 for the combined baseline. This is the same weakness Part 5 flagged.

## Network against gradient boosting, and the spread between seeds

| Fold | Gradient boosting MAE | Network avg MAE | Network avg minus gradient boosting | In % | Best single seed | Worst single seed | Range between seeds | Network (any version) beats gradient boosting |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.3258 | 0.3467 | +0.0209 | +6.4% | 0.3477 | 0.3503 | 0.0025 | no |
| 2 | 0.3170 | 0.3359 | +0.0189 | +6.0% | 0.3353 | 0.3411 | 0.0057 | no |
| 3 | 0.3092 | 0.3170 | +0.0078 | +2.5% | 0.3165 | 0.3205 | 0.0040 | no |
| 4 | 0.3066 | 0.3175 | +0.0108 | +3.5% | 0.3187 | 0.3206 | 0.0019 | no |
| 5 | 0.3184 | 0.3243 | +0.0059 | +1.9% | 0.3255 | 0.3265 | 0.0010 | no |
| 6 | 0.3217 | 0.3308 | +0.0091 | +2.8% | 0.3311 | 0.3362 | 0.0051 | no |
| 7 | 0.3187 | 0.3271 | +0.0084 | +2.6% | 0.3284 | 0.3298 | 0.0014 | no |
| 8 | 0.3053 | 0.3176 | +0.0123 | +4.0% | 0.3178 | 0.3218 | 0.0040 | no |
| 9 | 0.3252 | 0.3332 | +0.0080 | +2.5% | 0.3329 | 0.3370 | 0.0041 | no |
| 10 | 0.3174 | 0.3345 | +0.0171 | +5.4% | 0.3355 | 0.3438 | 0.0083 | no |
| 11 | 0.3402 | 0.3596 | +0.0194 | +5.7% | 0.3609 | 0.3635 | 0.0026 | no |
| 12 | 0.3433 | 0.3533 | +0.0100 | +2.9% | 0.3559 | 0.3625 | 0.0065 | no |

- **Folds where the network beats gradient boosting: 0 of 12** for the 3-seed average and 0 of 12 for each single seed (0 of 6 from 2024-01).
- The gap is 0.0059 to 0.0209 per fold. In every fold it is larger than the range between the three seeds (0.0010 to 0.0083), so no choice of seed would have changed the result.
- **Seed spread, pooled:** MAE 0.3351 to 0.3367 (range 0.0016, standard deviation 0.0008). R² 0.5354 to 0.5399 (range 0.0045).
- **Seed spread, per fold:** mean range 0.0039; largest 0.0083, in fold 10.
- **Seeds agree on the level but not on every row:** the seeds' predictions correlate 0.974 to 0.978, and two seeds differ by 0.071 log units on a typical row (about 7%).
- **Averaging helps a little:** the average has a pooled MAE of 0.3329 against 0.3358 for the mean of the single seeds, and it beats all three single seeds in 9 of 12 folds.
- The network average and gradient boosting make similar predictions (correlation 0.946). The network beats ridge in 12 of 12 folds.

## Train, validation and test MAE, and epochs used

Mean of the three seeds for the MAE columns. All three are measured with the restored best weights and dropout off. The full per-seed table, including the loss values, is in the raw output.

| Fold | Fit rows | Validation rows | Test rows | Epochs run (seed 42 / 43 / 44) | Best epoch (seed 42 / 43 / 44) | Train MAE | Validation MAE | Test MAE |
|---|---|---|---|---|---|---|---|---|
| 1 | 12,624 | 1,403 | 2,795 | 20 / 25 / 19 | 15 / 20 / 14 | 0.3190 | 0.3436 | 0.3493 |
| 2 | 15,140 | 1,682 | 2,873 | 28 / 30 / 15 | 23 / 25 / 10 | 0.3155 | 0.3519 | 0.3384 |
| 3 | 17,726 | 1,969 | 2,820 | 29 / 28 / 17 | 24 / 23 / 12 | 0.3152 | 0.3202 | 0.3190 |
| 4 | 20,264 | 2,251 | 2,861 | 30 / 31 / 19 | 25 / 26 / 14 | 0.3130 | 0.3140 | 0.3198 |
| 5 | 22,838 | 2,538 | 2,816 | 34 / 32 / 32 | 29 / 27 / 27 | 0.3071 | 0.3117 | 0.3259 |
| 6 | 25,373 | 2,819 | 2,842 | 33 / 40 / 42 | 28 / 35 / 37 | 0.3041 | 0.3216 | 0.3333 |
| 7 | 27,931 | 3,103 | 2,816 | 24 / 21 / 24 | 19 / 16 / 19 | 0.3103 | 0.3307 | 0.3290 |
| 8 | 30,465 | 3,385 | 2,878 | 25 / 32 / 17 | 20 / 27 / 12 | 0.3140 | 0.3355 | 0.3199 |
| 9 | 33,055 | 3,673 | 2,791 | 37 / 37 / 26 | 32 / 32 / 21 | 0.3081 | 0.3112 | 0.3353 |
| 10 | 35,567 | 3,952 | 2,864 | 8 / 7 / 20 | 3 / 2 / 15 | 0.3324 | 0.3303 | 0.3406 |
| 11 | 38,145 | 4,238 | 2,723 | 7 / 7 / 7 | 2 / 2 / 2 | 0.3452 | 0.3478 | 0.3623 |
| 12 | 40,595 | 4,511 | 2,672 | 7 / 32 / 8 | 2 / 27 / 3 | 0.3313 | 0.3481 | 0.3596 |

- **Overfitting is small.** Mean over all 36 runs: train MAE 0.3179, validation 0.3305, test 0.3361. For comparison, gradient boosting had train 0.3034 and test 0.3207 in Part 5.
- **Early stopping ended every run.** All 36 networks stopped before epoch 50: between 7 and 42 epochs, median 25. The best epoch ran from 2 to 37, median 20.
- **Some runs in the last three folds stopped very early.** Seven runs kept the weights of epoch 2 or 3: two in fold 10, all three in fold 11 and two in fold 12. Their train MAE is about 0.34 to 0.35, against about 0.31 for the runs that trained longer, so these stopped while still under-trained, not because they had started to memorise.
- **Why there:** in those folds the validation part is the most recent 10% of the window, which falls in 2025 and 2026, when volatility was rising quickly. It looks different from most of the fit part, so the validation loss is bumpy and five epochs without a new best arrives quickly.
- **In hindsight** the seeds that trained longer in those folds did slightly better on test (fold 10: 0.3355 against 0.3426 and 0.3438; fold 12: 0.3559 against 0.3605 and 0.3625). So a longer patience might have helped the network a little. The setting was fixed in the brief and was not changed. It would not change the comparison: even in the folds where every seed trained for more than 25 epochs (5, 6 and 9), the network is 1.9% to 2.8% behind gradient boosting.

## Bucket table

Each fold's test predictions are split into 5 equal groups (group 1 = lowest predicted volatility, group 5 = highest), then pooled. About 6,750 rows per group.

**Mean realised range of the next 4 candles, USD:**

| Predictor | Group 1 | Group 2 | Group 3 | Group 4 | Group 5 | Group 5 / Group 1 |
|---|---|---|---|---|---|---|
| Network, 3-seed average | 11.06 | 13.87 | 16.70 | 20.37 | 29.78 | 2.69 |
| Gradient boosting | 11.07 | 13.66 | 16.51 | 20.44 | 30.10 | 2.72 |
| Combined baseline | 12.16 | 14.15 | 16.50 | 20.28 | 28.69 | 2.36 |
| Rolling mean | 14.38 | 15.31 | 16.67 | 18.99 | 26.43 | 1.84 |

**Same in basis points of the close (removes the price-level effect):**

| Predictor | Group 1 | Group 2 | Group 3 | Group 4 | Group 5 | Group 5 / Group 1 |
|---|---|---|---|---|---|---|
| Network, 3-seed average | 37.7 | 47.6 | 57.3 | 70.8 | 100.7 | 2.67 |
| Gradient boosting | 37.6 | 46.9 | 56.6 | 70.8 | 102.3 | 2.72 |
| Combined baseline | 41.3 | 48.4 | 56.8 | 70.6 | 97.0 | 2.35 |
| Rolling mean | 52.0 | 54.2 | 57.7 | 64.6 | 85.7 | 1.65 |

All four rise at every step. The network separates calm from busy periods almost as well as gradient boosting (2.69 against 2.72 times) and better than the combined baseline (2.36 times).

## Loss curve of the last fold

Chart: `data/nn_loss_curve.png`. Test block from 2026-07-01; fit part 40,595 rows, validation 4,511 rows. Loss is MSE on the standardised target.

| Seed | Epochs run | Best epoch | Training loss: epoch 1 → best → last | Validation loss: epoch 1 → best → last | Test MAE |
|---|---|---|---|---|---|
| 42 | 7 | 2 | 0.697 → 0.584 → 0.514 | 0.633 → 0.614 → 0.617 | 0.3625 |
| 43 | 32 | 27 | 0.716 → 0.463 → 0.460 | 0.653 → 0.549 → 0.560 | 0.3559 |
| 44 | 8 | 3 | 0.694 → 0.553 → 0.500 | 0.627 → 0.602 → 0.605 | 0.3605 |

- Training loss falls in every epoch for all three seeds.
- Validation loss falls for the first two or three epochs and then stops improving for seeds 42 and 44, while their training loss keeps falling. Early stopping returned those two networks to epoch 2 and epoch 3.
- Seed 43 had a bumpy but slowly falling validation loss, kept improving until epoch 27 and ended with the best test MAE of the three.
- The three seeds differ only in their random starting weights and batch order. That one of them trained four times longer shows how much the stopping point depends on noise in the validation loss.

The per-epoch loss for every fold and seed is saved in `data/nn_loss_history.csv`.

## Checks

**Leakage alarm.** The highest pooled R² is 0.579 (gradient boosting); the network's is 0.546. Both are below the 0.7 alarm, so no leak hunt was triggered. What was checked anyway:

- **Same data as Part 5.** The dataset is rebuilt by the Part 5 code. The 33,751 test rows match `data/oos_vol_predictions.csv` row for row, with a largest difference in y of 0. The two look-ahead tests of Part 5 (target recomputed from candles t+1..t+4; features rebuilt from candles up to t) therefore still apply.
- **Combined baseline.** Recomputed from the Part 5 columns (rolling mean + hour-of-day mean − training mean): largest difference 8.9e-16, which is rounding.
- **Shuffled target, network, last fold, seed 42.** Test R² -0.022, Spearman -0.075, MAE 0.619. Its best validation loss was 0.988, which is what a network that learned nothing should score (1.0 = predicting the mean). The real network on the same fold: R² 0.605, MAE 0.3625.
- **One fold above 0.7.** The network's R² in fold 11 (2026 first half) is 0.758. This is the regime effect explained in Part 5, not a leak: R² is measured against the training mean, which was badly wrong in 2026, and the plain rolling-mean baseline also scores 0.756 there.
- **No test rows in training.** The scaler, the target scaling and the weights use the fit part only. Validation rows are used only for early stopping. Test rows are used only for the final scores.

## Caveats

- **Demo-server prices and calendar.** A real broker may differ.
- **Overlapping targets.** Each target covers 4 candles, so there are far fewer independent rows than 33,751.
- **Recent predictions run low.** In the last four folds both models under-predict on average, because volatility kept rising above anything in the training window. In the last fold the mean error is +0.16 log units for the network and +0.09 for gradient boosting.
- **One architecture, not tuned.** This result is for this fixed small network. It does not show that no network could match gradient boosting, only that this one does not.
- **A 50/50 blend of the network and gradient boosting** was not part of the brief. It was computed once for information and is not judged: pooled MAE 0.3221, slightly worse than gradient boosting alone (0.3205).
- **Charts were redrawn once** after the run to fix their layout (panel widths, axis range, label position). They were drawn from the saved results; nothing was retrained and no number changed.
- No setting was changed after seeing results. No existing data file or earlier report was modified; the only existing file changed is `requirements.txt`, as the brief asked.

## Files

| File | Content |
|---|---|
| `volatility_nn.py` | The script, with the commented training loop |
| `LEARN_PYTORCH.md` | Learning notes in Roman Urdu |
| `data/oos_vol_predictions_nn.csv` | 33,751 test rows: time, fold, y, future_range_usd, the three seeds, their average, gradient boosting, ridge and the five naive baselines |
| `data/nn_loss_history.csv` | Training and validation loss per epoch, every fold and seed (850 rows) |
| `data/nn_loss_curve.png` | Loss per epoch, last fold, three seeds |
| `data/nn_vs_gb.png` | MAE per fold: network, gradient boosting, combined baseline |
| `requirements.txt` | Now includes `torch==2.16.0+cpu` and the PyTorch CPU index line |

## Raw output of `volatility_nn.py`

```
================================================================================================
SETUP
================================================================================================
torch version: 2.16.0+cpu
CPU threads used by torch: 1
Network: 31 -> Linear 32 -> ReLU -> Dropout 0.1 -> Linear 16 -> ReLU -> Linear 1
Loss MSE; Adam lr 0.001, weight_decay 0.0001; batch 256; max 50 epochs; early stopping patience 5; seeds [42, 43, 44]
Trainable weights: 1569

================================================================================================
DATASET (rebuilt with the Part 5 code)
================================================================================================
Candles read: 50000
Rows dropped:
  no 4 future candles:                4
  horizon longer than 6 hours:        2020
  warm-up (NaN features or baselines): 199
  future range is exactly zero:       0

Features: 31
Rows: 47786 from 2018-07-09 01:00:00 to 2026-12-24 08:00:00

================================================================================================
WALK-FORWARD: training the network (3 seeds per fold)
================================================================================================
fold  1 (2021-01-01) seed 42: fit 12624, val 1403, test 2795, epochs 20 (best 15), MAE train 0.3238 val 0.3449 test 0.3500, 7s
fold  1 (2021-01-01) seed 43: fit 12624, val 1403, test 2795, epochs 25 (best 20), MAE train 0.3134 val 0.3436 test 0.3503, 6s
fold  1 (2021-01-01) seed 44: fit 12624, val 1403, test 2795, epochs 19 (best 14), MAE train 0.3198 val 0.3422 test 0.3477, 4s
fold  2 (2021-07-01) seed 42: fit 15140, val 1682, test 2873, epochs 28 (best 23), MAE train 0.3131 val 0.3523 test 0.3389, 7s
fold  2 (2021-07-01) seed 43: fit 15140, val 1682, test 2873, epochs 30 (best 25), MAE train 0.3098 val 0.3500 test 0.3353, 13s
fold  2 (2021-07-01) seed 44: fit 15140, val 1682, test 2873, epochs 15 (best 10), MAE train 0.3236 val 0.3534 test 0.3411, 9s
fold  3 (2022-01-01) seed 42: fit 17726, val 1969, test 2820, epochs 29 (best 24), MAE train 0.3124 val 0.3176 test 0.3202, 25s
fold  3 (2022-01-01) seed 43: fit 17726, val 1969, test 2820, epochs 28 (best 23), MAE train 0.3128 val 0.3176 test 0.3165, 21s
fold  3 (2022-01-01) seed 44: fit 17726, val 1969, test 2820, epochs 17 (best 12), MAE train 0.3205 val 0.3252 test 0.3205, 8s
fold  4 (2022-07-01) seed 42: fit 20264, val 2251, test 2861, epochs 30 (best 25), MAE train 0.3106 val 0.3133 test 0.3187, 15s
fold  4 (2022-07-01) seed 43: fit 20264, val 2251, test 2861, epochs 31 (best 26), MAE train 0.3102 val 0.3143 test 0.3206, 17s
fold  4 (2022-07-01) seed 44: fit 20264, val 2251, test 2861, epochs 19 (best 14), MAE train 0.3182 val 0.3145 test 0.3201, 9s
fold  5 (2023-01-01) seed 42: fit 22838, val 2538, test 2816, epochs 34 (best 29), MAE train 0.3064 val 0.3094 test 0.3255, 21s
fold  5 (2023-01-01) seed 43: fit 22838, val 2538, test 2816, epochs 32 (best 27), MAE train 0.3078 val 0.3130 test 0.3265, 21s
fold  5 (2023-01-01) seed 44: fit 22838, val 2538, test 2816, epochs 32 (best 27), MAE train 0.3071 val 0.3125 test 0.3258, 25s
fold  6 (2023-07-01) seed 42: fit 25373, val 2819, test 2842, epochs 33 (best 28), MAE train 0.3059 val 0.3212 test 0.3362, 37s
fold  6 (2023-07-01) seed 43: fit 25373, val 2819, test 2842, epochs 40 (best 35), MAE train 0.3044 val 0.3209 test 0.3311, 24s
fold  6 (2023-07-01) seed 44: fit 25373, val 2819, test 2842, epochs 42 (best 37), MAE train 0.3018 val 0.3228 test 0.3327, 33s
fold  7 (2024-01-01) seed 42: fit 27931, val 3103, test 2816, epochs 24 (best 19), MAE train 0.3104 val 0.3308 test 0.3288, 13s
fold  7 (2024-01-01) seed 43: fit 27931, val 3103, test 2816, epochs 21 (best 16), MAE train 0.3123 val 0.3331 test 0.3298, 13s
fold  7 (2024-01-01) seed 44: fit 27931, val 3103, test 2816, epochs 24 (best 19), MAE train 0.3083 val 0.3282 test 0.3284, 15s
fold  8 (2024-07-01) seed 42: fit 30465, val 3385, test 2878, epochs 25 (best 20), MAE train 0.3137 val 0.3347 test 0.3218, 16s
fold  8 (2024-07-01) seed 43: fit 30465, val 3385, test 2878, epochs 32 (best 27), MAE train 0.3112 val 0.3339 test 0.3178, 21s
fold  8 (2024-07-01) seed 44: fit 30465, val 3385, test 2878, epochs 17 (best 12), MAE train 0.3172 val 0.3378 test 0.3202, 10s
fold  9 (2025-01-01) seed 42: fit 33055, val 3673, test 2791, epochs 37 (best 32), MAE train 0.3061 val 0.3101 test 0.3329, 43s
fold  9 (2025-01-01) seed 43: fit 33055, val 3673, test 2791, epochs 37 (best 32), MAE train 0.3093 val 0.3118 test 0.3361, 69s
fold  9 (2025-01-01) seed 44: fit 33055, val 3673, test 2791, epochs 26 (best 21), MAE train 0.3090 val 0.3117 test 0.3370, 46s
fold 10 (2025-07-01) seed 42: fit 35567, val 3952, test 2864, epochs  8 (best  3), MAE train 0.3421 val 0.3343 test 0.3438, 15s
fold 10 (2025-07-01) seed 43: fit 35567, val 3952, test 2864, epochs  7 (best  2), MAE train 0.3443 val 0.3321 test 0.3426, 12s
fold 10 (2025-07-01) seed 44: fit 35567, val 3952, test 2864, epochs 20 (best 15), MAE train 0.3109 val 0.3246 test 0.3355, 19s
fold 11 (2026-01-01) seed 42: fit 38145, val 4238, test 2723, epochs  7 (best  2), MAE train 0.3471 val 0.3498 test 0.3635, 5s
fold 11 (2026-01-01) seed 43: fit 38145, val 4238, test 2723, epochs  7 (best  2), MAE train 0.3436 val 0.3461 test 0.3609, 5s
fold 11 (2026-01-01) seed 44: fit 38145, val 4238, test 2723, epochs  7 (best  2), MAE train 0.3449 val 0.3476 test 0.3624, 5s
fold 12 (2026-07-01) seed 42: fit 40595, val 4511, test 2672, epochs  7 (best  2), MAE train 0.3477 val 0.3551 test 0.3625, 6s
fold 12 (2026-07-01) seed 43: fit 40595, val 4511, test 2672, epochs 32 (best 27), MAE train 0.3107 val 0.3368 test 0.3559, 26s
fold 12 (2026-07-01) seed 44: fit 40595, val 4511, test 2672, epochs  8 (best  3), MAE train 0.3356 val 0.3524 test 0.3605, 6s

Total training time: 650 seconds for 36 networks

Consistency with Part 5:
  same test rows as Part 5: True
  largest y difference vs Part 5 file: 0.00e+00
  largest rolling_mean difference vs Part 5 file: 0.00e+00
  largest combined-baseline difference vs Part 5 columns: 8.88e-16

================================================================================================
PER FOLD: MAE, RMSE, R2, SPEARMAN
================================================================================================

Per fold: mae
model  nn_seed42  nn_seed43  nn_seed44  nn_avg  gradient_boosting   ridge  rolling_mean  combined
fold                                                                                             
1         0.3500     0.3503     0.3477  0.3467             0.3258  0.3678        0.4144    0.3463
2         0.3389     0.3353     0.3411  0.3359             0.3170  0.3696        0.4507    0.3478
3         0.3202     0.3165     0.3205  0.3170             0.3092  0.3618        0.4259    0.3288
4         0.3187     0.3206     0.3201  0.3175             0.3066  0.3534        0.4273    0.3382
5         0.3255     0.3265     0.3258  0.3243             0.3184  0.3599        0.4526    0.3486
6         0.3362     0.3311     0.3327  0.3308             0.3217  0.3893        0.4417    0.3362
7         0.3288     0.3298     0.3284  0.3271             0.3187  0.3651        0.4470    0.3575
8         0.3218     0.3178     0.3202  0.3176             0.3053  0.3459        0.4084    0.3366
9         0.3329     0.3361     0.3370  0.3332             0.3252  0.3433        0.3713    0.3586
10        0.3438     0.3426     0.3355  0.3345             0.3174  0.3516        0.3726    0.3472
11        0.3635     0.3609     0.3624  0.3596             0.3402  0.4499        0.3788    0.3902
12        0.3625     0.3559     0.3605  0.3533             0.3433  0.3910        0.3642    0.3845

Per fold: rmse
model  nn_seed42  nn_seed43  nn_seed44  nn_avg  gradient_boosting   ridge  rolling_mean  combined
fold                                                                                             
1         0.4436     0.4408     0.4396  0.4381             0.4094  0.4675        0.5321    0.4389
2         0.4317     0.4280     0.4320  0.4275             0.4030  0.4686        0.5722    0.4516
3         0.4078     0.4053     0.4095  0.4051             0.3956  0.4602        0.5294    0.4264
4         0.4082     0.4083     0.4074  0.4052             0.3940  0.4511        0.5401    0.4390
5         0.4061     0.4082     0.4082  0.4052             0.3972  0.4531        0.5697    0.4456
6         0.4176     0.4109     0.4131  0.4110             0.4034  0.4802        0.5553    0.4305
7         0.4195     0.4216     0.4208  0.4185             0.4083  0.4602        0.5617    0.4601
8         0.4127     0.4076     0.4101  0.4078             0.3912  0.4420        0.5201    0.4374
9         0.4269     0.4318     0.4320  0.4276             0.4138  0.4388        0.4621    0.4487
10        0.4388     0.4364     0.4255  0.4257             0.4038  0.4490        0.4757    0.4454
11        0.4780     0.4726     0.4724  0.4702             0.4457  0.6289        0.4719    0.4929
12        0.4655     0.4603     0.4656  0.4567             0.4435  0.5012        0.4601    0.4890

Per fold: r2
model  nn_seed42  nn_seed43  nn_seed44  nn_avg  gradient_boosting   ridge  rolling_mean  combined
fold                                                                                             
1         0.3553     0.3635     0.3668  0.3712             0.4509  0.2841        0.0724    0.3690
2         0.4181     0.4279     0.4172  0.4293             0.4928  0.3144       -0.0224    0.3631
3         0.5191     0.5251     0.5152  0.5254             0.5474  0.3875        0.1895    0.4743
4         0.4050     0.4046     0.4074  0.4138             0.4456  0.2734       -0.0417    0.3117
5         0.4777     0.4722     0.4722  0.4798             0.5003  0.3497       -0.0279    0.3710
6         0.5546     0.5688     0.5641  0.5684             0.5844  0.4109        0.2123    0.5267
7         0.4852     0.4802     0.4821  0.4877             0.5124  0.3804        0.0773    0.3808
8         0.3725     0.3878     0.3802  0.3873             0.4360  0.2802        0.0032    0.2950
9         0.5118     0.5006     0.5002  0.5104             0.5413  0.4843        0.4281    0.4609
10        0.5155     0.5208     0.5446  0.5441             0.5897  0.4928        0.4307    0.5010
11        0.7495     0.7552     0.7554  0.7576             0.7823  0.5664        0.7559    0.7336
12        0.6054     0.6141     0.6052  0.6201             0.6418  0.5425        0.6145    0.5644

Per fold: spearman
model  nn_seed42  nn_seed43  nn_seed44  nn_avg  gradient_boosting   ridge  rolling_mean  combined
fold                                                                                             
1         0.5635     0.5766     0.5733  0.5779             0.6516  0.5187        0.2627    0.6041
2         0.6385     0.6458     0.6305  0.6454             0.6974  0.5537        0.1428    0.6145
3         0.7181     0.7197     0.7115  0.7210             0.7371  0.6331        0.3981    0.6792
4         0.6396     0.6325     0.6405  0.6429             0.6694  0.5248        0.1303    0.5775
5         0.6865     0.6850     0.6861  0.6905             0.7044  0.5869        0.1755    0.6214
6         0.6962     0.7052     0.7059  0.7079             0.7174  0.5874        0.2828    0.6719
7         0.7066     0.7026     0.7035  0.7083             0.7251  0.6360        0.3306    0.6370
8         0.6150     0.6252     0.6173  0.6237             0.6525  0.5321        0.1974    0.5683
9         0.6370     0.6242     0.6302  0.6346             0.6482  0.6241        0.5051    0.6039
10        0.6455     0.6430     0.6676  0.6668             0.6984  0.6388        0.5451    0.6509
11        0.6007     0.5889     0.5856  0.5976             0.6275  0.5589        0.4598    0.5262
12        0.3735     0.3596     0.3518  0.3744             0.3942  0.3404        0.2203    0.2921

Per fold: MAE of the other naive baselines (needed for 'best naive baseline')
model  persistence  hour_mean  train_mean
fold                                     
1           0.5333     0.3614      0.4304
2           0.5479     0.3504      0.4549
3           0.5047     0.3811      0.4713
4           0.5117     0.3247      0.4183
5           0.5554     0.3411      0.4503
6           0.5562     0.4208      0.5132
7           0.5284     0.3830      0.4729
8           0.5271     0.3334      0.4113
9           0.4764     0.4591      0.4838
10          0.4859     0.4727      0.5004
11          0.4645     0.7854      0.7898
12          0.4804     0.6110      0.6118

================================================================================================
POOLED RESULTS (all test predictions together)
================================================================================================
All 12 folds:
                   n_test     mae    rmse      r2  spearman  mean_fold_mae  mean_fold_spearman
model                                                                                         
nn_seed42           33751  0.3367  0.4299  0.5354    0.7209         0.3369              0.6267
nn_seed43           33751  0.3351  0.4278  0.5399    0.7220         0.3353              0.6257
nn_seed44           33751  0.3357  0.4282  0.5392    0.7212         0.3360              0.6253
nn_avg              33751  0.3329  0.4250  0.5459    0.7274         0.3331              0.6326
gradient_boosting   33751  0.3205  0.4091  0.5793    0.7496         0.3207              0.6603
ridge               33751  0.3703  0.4769  0.4283    0.6755         0.3707              0.5612
persistence         33751  0.5147  0.6455 -0.0475    0.4364         0.5143              0.2833
rolling_mean        33751  0.4133  0.5230  0.3125    0.5050         0.4129              0.3042
hour_mean           33751  0.4332  0.5709  0.1808    0.4651         0.4353              0.4695
train_mean          33751  0.4991  0.6307  0.0000    0.2206         0.5007                 NaN
combined            33751  0.3514  0.4506  0.4897    0.6975         0.3517              0.5872

The 6 folds from 2024-01:
                   n_test     mae    rmse      r2  spearman  mean_fold_mae  mean_fold_spearman
model                                                                                         
nn_seed42           16744  0.3419  0.4404  0.5877    0.7009         0.3422              0.5964
nn_seed43           16744  0.3402  0.4385  0.5913    0.6976         0.3405              0.5906
nn_seed44           16744  0.3403  0.4378  0.5926    0.6988         0.3407              0.5926
nn_avg              16744  0.3372  0.4344  0.5987    0.7062         0.3376              0.6009
gradient_boosting   16744  0.3247  0.4177  0.6291    0.7247         0.3250              0.6243
ridge               16744  0.3738  0.4901  0.4893    0.6775         0.3745              0.5551
persistence         16744  0.4942  0.6189  0.1857    0.4659         0.4938              0.3007
rolling_mean        16744  0.3907  0.4938  0.4815    0.5827         0.3904              0.3764
hour_mean           16744  0.5043  0.6620  0.0681    0.3591         0.5074              0.3363
train_mean          16744  0.5425  0.6858  0.0000    0.4383         0.5450                 NaN
combined            16744  0.3620  0.4622  0.5458    0.6724         0.3624              0.5464

MAE is in log units: an MAE of m means the prediction is typically off by a factor of exp(m).
model
nn_seed42            1.400
nn_seed43            1.398
nn_seed44            1.399
nn_avg               1.395
gradient_boosting    1.378
ridge                1.448
persistence          1.673
rolling_mean         1.512
hour_mean            1.542
train_mean           1.647
combined             1.421

================================================================================================
NETWORK: TRAIN, VALIDATION AND TEST MAE, AND EPOCHS USED
================================================================================================
train_mae = fit part, val_mae = last 10% of the training window, test_mae = the test block.
All three are measured with the restored best weights, dropout off.

 fold test_start  seed  n_fit  n_val  n_test  epochs_run  best_epoch  stopped_early  train_loss_at_best  best_val_loss  train_mae  val_mae  test_mae
    1 2021-01-01    42  12624   1403    2795          20          15           True              0.4483         0.5078     0.3238   0.3449    0.3500
    1 2021-01-01    43  12624   1403    2795          25          20           True              0.4221         0.5093     0.3134   0.3436    0.3503
    1 2021-01-01    44  12624   1403    2795          19          14           True              0.4349         0.5049     0.3198   0.3422    0.3477
    2 2021-07-01    42  15140   1682    2873          28          23           True              0.4371         0.5162     0.3131   0.3523    0.3389
    2 2021-07-01    43  15140   1682    2873          30          25           True              0.4333         0.5146     0.3098   0.3500    0.3353
    2 2021-07-01    44  15140   1682    2873          15          10           True              0.4696         0.5213     0.3236   0.3534    0.3411
    3 2022-01-01    42  17726   1969    2820          29          24           True              0.4527         0.4489     0.3124   0.3176    0.3202
    3 2022-01-01    43  17726   1969    2820          28          23           True              0.4535         0.4479     0.3128   0.3176    0.3165
    3 2022-01-01    44  17726   1969    2820          17          12           True              0.4730         0.4621     0.3205   0.3252    0.3205
    4 2022-07-01    42  20264   2251    2861          30          25           True              0.4503         0.4401     0.3106   0.3133    0.3187
    4 2022-07-01    43  20264   2251    2861          31          26           True              0.4501         0.4444     0.3102   0.3143    0.3206
    4 2022-07-01    44  20264   2251    2861          19          14           True              0.4675         0.4434     0.3182   0.3145    0.3201
    5 2023-01-01    42  22838   2538    2816          34          29           True              0.4454         0.4336     0.3064   0.3094    0.3255
    5 2023-01-01    43  22838   2538    2816          32          27           True              0.4470         0.4431     0.3078   0.3130    0.3265
    5 2023-01-01    44  22838   2538    2816          32          27           True              0.4413         0.4412     0.3071   0.3125    0.3258
    6 2023-07-01    42  25373   2819    2842          33          28           True              0.4517         0.4564     0.3059   0.3212    0.3362
    6 2023-07-01    43  25373   2819    2842          40          35           True              0.4455         0.4547     0.3044   0.3209    0.3311
    6 2023-07-01    44  25373   2819    2842          42          37           True              0.4360         0.4593     0.3018   0.3228    0.3327
    7 2024-01-01    42  27931   3103    2816          24          19           True              0.4677         0.4869     0.3104   0.3308    0.3288
    7 2024-01-01    43  27931   3103    2816          21          16           True              0.4770         0.4917     0.3123   0.3331    0.3298
    7 2024-01-01    44  27931   3103    2816          24          19           True              0.4633         0.4789     0.3083   0.3282    0.3284
    8 2024-07-01    42  30465   3385    2878          25          20           True              0.4739         0.5131     0.3137   0.3347    0.3218
    8 2024-07-01    43  30465   3385    2878          32          27           True              0.4624         0.5114     0.3112   0.3339    0.3178
    8 2024-07-01    44  30465   3385    2878          17          12           True              0.4802         0.5162     0.3172   0.3378    0.3202
    9 2025-01-01    42  33055   3673    2791          37          32           True              0.4462         0.4375     0.3061   0.3101    0.3329
    9 2025-01-01    43  33055   3673    2791          37          32           True              0.4491         0.4436     0.3093   0.3118    0.3361
    9 2025-01-01    44  33055   3673    2791          26          21           True              0.4568         0.4464     0.3090   0.3117    0.3370
   10 2025-07-01    42  35567   3952    2864           8           3           True              0.5647         0.5234     0.3421   0.3343    0.3438
   10 2025-07-01    43  35567   3952    2864           7           2           True              0.5784         0.5177     0.3443   0.3321    0.3426
   10 2025-07-01    44  35567   3952    2864          20          15           True              0.4668         0.4976     0.3109   0.3246    0.3355
   11 2026-01-01    42  38145   4238    2723           7           2           True              0.5931         0.5873     0.3471   0.3498    0.3635
   11 2026-01-01    43  38145   4238    2723           7           2           True              0.5864         0.5739     0.3436   0.3461    0.3609
   11 2026-01-01    44  38145   4238    2723           7           2           True              0.5836         0.5805     0.3449   0.3476    0.3624
   12 2026-07-01    42  40595   4511    2672           7           2           True              0.5838         0.6138     0.3477   0.3551    0.3625
   12 2026-07-01    43  40595   4511    2672          32          27           True              0.4634         0.5492     0.3107   0.3368    0.3559
   12 2026-07-01    44  40595   4511    2672           8           3           True              0.5532         0.6025     0.3356   0.3524    0.3605

Mean of the three seeds per fold:
      epochs_run_mean  best_epoch_mean  train_mae  val_mae  test_mae
fold                                                                
1             21.3333          16.3333     0.3190   0.3436    0.3493
2             24.3333          19.3333     0.3155   0.3519    0.3384
3             24.6667          19.6667     0.3152   0.3202    0.3190
4             26.6667          21.6667     0.3130   0.3140    0.3198
5             32.6667          27.6667     0.3071   0.3117    0.3259
6             38.3333          33.3333     0.3041   0.3216    0.3333
7             23.0000          18.0000     0.3103   0.3307    0.3290
8             24.6667          19.6667     0.3140   0.3355    0.3199
9             33.3333          28.3333     0.3081   0.3112    0.3353
10            11.6667           6.6667     0.3324   0.3303    0.3406
11             7.0000           2.0000     0.3452   0.3478    0.3623
12            15.6667          10.6667     0.3313   0.3481    0.3596

All 36 runs: epochs run min 7, median 25, max 42; best epoch min 2, median 20, max 37; stopped early in 36 of 36 runs
Mean over all runs: train MAE 0.3179, validation MAE 0.3305, test MAE 0.3361

================================================================================================
FOLDS WHERE A MODEL BEATS THE BEST NAIVE BASELINE OF THAT FOLD (MAE)
================================================================================================
Naive baselines: persistence, rolling_mean, hour_mean, train_mean, combined 

        best_naive  best_naive_mae  best_part5_baseline_mae  nn_avg_mae  nn_avg_wins  nn_avg_gain_pct  gradient_boosting_mae  gradient_boosting_wins  gradient_boosting_gain_pct  ridge_mae  ridge_wins  ridge_gain_pct
fold                                                                                                                                                                                                                   
1         combined          0.3463                   0.3614      0.3467        False          -0.1080                 0.3258                    True                      5.9392     0.3678       False         -6.1990
2         combined          0.3478                   0.3504      0.3359         True           3.4263                 0.3170                    True                      8.8685     0.3696       False         -6.2756
3         combined          0.3288                   0.3811      0.3170         True           3.5847                 0.3092                    True                      5.9678     0.3618       False        -10.0182
4        hour_mean          0.3247                   0.3247      0.3175         True           2.2092                 0.3066                    True                      5.5501     0.3534       False         -8.8672
5        hour_mean          0.3411                   0.3411      0.3243         True           4.9447                 0.3184                    True                      6.6736     0.3599       False         -5.5044
6         combined          0.3362                   0.4208      0.3308         True           1.6014                 0.3217                    True                      4.3152     0.3893       False        -15.7941
7         combined          0.3575                   0.3830      0.3271         True           8.5128                 0.3187                    True                     10.8576     0.3651       False         -2.1330
8        hour_mean          0.3334                   0.3334      0.3176         True           4.7396                 0.3053                    True                      8.4310     0.3459       False         -3.7308
9         combined          0.3586                   0.3713      0.3332         True           7.0810                 0.3252                    True                      9.3206     0.3433        True          4.2836
10        combined          0.3472                   0.3726      0.3345         True           3.6656                 0.3174                    True                      8.5949     0.3516       False         -1.2618
11    rolling_mean          0.3788                   0.3788      0.3596         True           5.0667                 0.3402                    True                     10.1990     0.4499       False        -18.7470
12    rolling_mean          0.3642                   0.3642      0.3533         True           2.9842                 0.3433                    True                      5.7282     0.3910       False         -7.3594

Folds won against the best naive baseline (including the combined one):
  nn_seed42: 10 of 12; from 2024-01: 6 of 6
  nn_seed43: 11 of 12; from 2024-01: 6 of 6
  nn_seed44: 11 of 12; from 2024-01: 6 of 6
  nn_avg: 11 of 12; from 2024-01: 6 of 6
  gradient_boosting: 12 of 12; from 2024-01: 6 of 6
  ridge: 1 of 12; from 2024-01: 1 of 6

For comparison, against the four Part 5 baselines only (the Part 5 rule):
  nn_seed42: 12 of 12; from 2024-01: 6 of 6
  nn_seed43: 12 of 12; from 2024-01: 6 of 6
  nn_seed44: 12 of 12; from 2024-01: 6 of 6
  nn_avg: 12 of 12; from 2024-01: 6 of 6
  gradient_boosting: 12 of 12; from 2024-01: 6 of 6
  ridge: 5 of 12; from 2024-01: 3 of 6

How often is the combined baseline the best naive baseline of the fold: 7 of 12
Folds won against each single naive baseline (MAE):
  nn_avg: persistence 12/12, rolling_mean 12/12, hour_mean 12/12, train_mean 12/12, combined 11/12
  gradient_boosting: persistence 12/12, rolling_mean 12/12, hour_mean 12/12, train_mean 12/12, combined 12/12
  ridge: persistence 12/12, rolling_mean 10/12, hour_mean 7/12, train_mean 12/12, combined 1/12

================================================================================================
NETWORK vs GRADIENT BOOSTING (MAE per fold)
================================================================================================
      gradient_boosting  nn_seed42  nn_seed43  nn_seed44  nn_avg  nn_avg_minus_gb  nn_avg_minus_gb_pct  nn_avg_beats_gb
fold                                                                                                                   
1                0.3258     0.3500     0.3503     0.3477  0.3467           0.0209               6.4290            False
2                0.3170     0.3389     0.3353     0.3411  0.3359           0.0189               5.9718            False
3                0.3092     0.3202     0.3165     0.3205  0.3170           0.0078               2.5343            False
4                0.3066     0.3187     0.3206     0.3201  0.3175           0.0108               3.5373            False
5                0.3184     0.3255     0.3265     0.3258  0.3243           0.0059               1.8525            False
6                0.3217     0.3362     0.3311     0.3327  0.3308           0.0091               2.8362            False
7                0.3187     0.3288     0.3298     0.3284  0.3271           0.0084               2.6304            False
8                0.3053     0.3218     0.3178     0.3202  0.3176           0.0123               4.0313            False
9                0.3252     0.3329     0.3361     0.3370  0.3332           0.0080               2.4698            False
10               0.3174     0.3438     0.3426     0.3355  0.3345           0.0171               5.3929            False
11               0.3402     0.3635     0.3609     0.3624  0.3596           0.0194               5.7152            False
12               0.3433     0.3625     0.3559     0.3605  0.3533           0.0100               2.9108            False

Folds where the network has a lower MAE than gradient boosting:
  nn_seed42: 0 of 12; from 2024-01: 0 of 6
  nn_seed43: 0 of 12; from 2024-01: 0 of 6
  nn_seed44: 0 of 12; from 2024-01: 0 of 6
  nn_avg: 0 of 12; from 2024-01: 0 of 6
Folds where nn_avg has a lower MAE than ridge: 12 of 12; from 2024-01: 6 of 6

Correlation between nn_avg and gradient boosting predictions (pooled): 0.9457
(A 50/50 blend of the two was NOT part of the brief; shown for information only, not judged: pooled MAE 0.3221)

================================================================================================
BUCKET TABLE: realised future range by predicted-volatility group
================================================================================================
Each fold's test predictions are split into 5 equal groups (1 = lowest predicted
volatility, 5 = highest), then pooled.

Mean realised future range in USD:
                     group_1    group_2    group_3    group_4    group_5 group5_div_group1 rises_every_step
predictor                                                                                                  
nn_avg             11.063148  13.872819  16.695116  20.370839   29.78165          2.691969             True
gradient_boosting  11.073512   13.66025  16.508622  20.444847  30.096149           2.71785             True
combined           12.163496  14.149352  16.504817  20.276473  28.688833          2.358601             True
rolling_mean       14.383671  15.308433  16.674466   18.98625  26.428814          1.837418             True

Mean realised future range in basis points of the close (removes the price-level effect):
                     group_1    group_2    group_3    group_4     group_5 group5_div_group1 rises_every_step
predictor                                                                                                   
nn_avg             37.734385  47.613866  57.269975  70.843511  100.696839           2.66857             True
gradient_boosting  37.597187  46.862552   56.60024  70.756565  102.341196          2.722044             True
combined           41.292145   48.41896  56.830851  70.577167    97.03755          2.350024             True
rolling_mean       51.991692  54.176091  57.710815  64.592331   85.679627          1.647948             True

Rows per group: about 6750

================================================================================================
SPREAD BETWEEN THE THREE SEEDS
================================================================================================
Test MAE per fold:
model  nn_seed42  nn_seed43  nn_seed44  lowest  highest   range  range_pct_of_mean  nn_avg  avg_beats_all_3  gap_to_gb
fold                                                                                                                  
1         0.3500     0.3503     0.3477  0.3477   0.3503  0.0025             0.7283  0.3467             True     0.0209
2         0.3389     0.3353     0.3411  0.3353   0.3411  0.0057             1.6878  0.3359            False     0.0189
3         0.3202     0.3165     0.3205  0.3165   0.3205  0.0040             1.2411  0.3170            False     0.0078
4         0.3187     0.3206     0.3201  0.3187   0.3206  0.0019             0.5960  0.3175             True     0.0108
5         0.3255     0.3265     0.3258  0.3255   0.3265  0.0010             0.3212  0.3243             True     0.0059
6         0.3362     0.3311     0.3327  0.3311   0.3362  0.0051             1.5310  0.3308             True     0.0091
7         0.3288     0.3298     0.3284  0.3284   0.3298  0.0014             0.4226  0.3271             True     0.0084
8         0.3218     0.3178     0.3202  0.3178   0.3218  0.0040             1.2430  0.3176             True     0.0123
9         0.3329     0.3361     0.3370  0.3329   0.3370  0.0041             1.2097  0.3332            False     0.0080
10        0.3438     0.3426     0.3355  0.3355   0.3438  0.0083             2.4423  0.3345             True     0.0171
11        0.3635     0.3609     0.3624  0.3609   0.3635  0.0026             0.7293  0.3596             True     0.0194
12        0.3625     0.3559     0.3605  0.3559   0.3625  0.0065             1.8151  0.3533             True     0.0100

Pooled, per seed:
              mae    rmse      r2  spearman
model                                      
nn_seed42  0.3367  0.4299  0.5354    0.7209
nn_seed43  0.3351  0.4278  0.5399    0.7220
nn_seed44  0.3357  0.4282  0.5392    0.7212
nn_avg     0.3329  0.4250  0.5459    0.7274

Pooled MAE across seeds: lowest 0.3351, highest 0.3367, range 0.0016, standard deviation 0.0008
Pooled R2 across seeds:  lowest 0.5354, highest 0.5399, range 0.0045
Largest per-fold MAE range between seeds: 0.0083 (fold 10); mean per-fold range 0.0039
Gap between nn_avg and gradient boosting on pooled MAE: +0.0124
Averaging: pooled MAE of nn_avg 0.3329 vs mean of the three seeds 0.3358
Correlation between the seeds' test predictions (pooled):
           nn_seed42  nn_seed43  nn_seed44
nn_seed42     1.0000     0.9783     0.9775
nn_seed43     0.9783     1.0000     0.9743
nn_seed44     0.9775     0.9743     1.0000
Mean absolute difference between two seeds' predictions for the same row: 0.0714 log units

================================================================================================
SHUFFLED-TARGET SANITY CHECK (network, last fold, seed 42)
================================================================================================
Test block from 2026-07-01. The training targets (fit + validation part) were shuffled before training.
Shuffled: epochs run 11, best epoch 6, best validation loss 0.9877
Shuffled: test MAE 0.6193, R2 -0.0218, Spearman -0.0754
Real    : test MAE 0.3625, R2 0.6054, Spearman 0.3735
Expected for shuffled: R2 about 0 or negative.

================================================================================================
PASS RULE (same as Part 5, now including the combined baseline)
================================================================================================
Useful only if the model beats the best naive baseline of the fold on MAE in
>= 9 of 12 folds AND in >= 4 of the 6 folds from 2024-01.

            model  folds_won_of_12  rule1_ge_9  folds_won_2024_of_6  rule2_ge_4  pooled_mae  best_naive_pooled_mae  pooled_r2                    result
        nn_seed42               10        True                    6        True      0.3367                 0.3514     0.5354                    USEFUL
        nn_seed43               11        True                    6        True      0.3351                 0.3514     0.5399                    USEFUL
        nn_seed44               11        True                    6        True      0.3357                 0.3514     0.5392                    USEFUL
           nn_avg               11        True                    6        True      0.3329                 0.3514     0.5459                    USEFUL
gradient_boosting               12        True                    6        True      0.3205                 0.3514     0.5793                    USEFUL
            ridge                1       False                    1       False      0.3703                 0.3514     0.4283 no improvement over naive

Best naive baseline on pooled MAE: combined
The pass rule is applied to nn_avg; the single seeds are shown for information.
Highest pooled R2: 0.5793 (gradient_boosting) (below the 0.7 leakage alarm)
Highest single-fold R2 of a network: 0.7576 (fold 11)

================================================================================================
FILES
================================================================================================
Saved: D:\Projects\gold-bot\data\oos_vol_predictions_nn.csv (33751 rows)
Saved: D:\Projects\gold-bot\data\nn_loss_history.csv (850 rows: loss per epoch for every fold and seed)

Loss per epoch, last fold (fold 12):
 seed  epoch  train_loss  val_loss  is_best
   42      1      0.6973    0.6332    False
   42      2      0.5838    0.6138     True
   42      3      0.5653    0.6159    False
   42      4      0.5449    0.6250    False
   42      5      0.5289    0.6303    False
   42      6      0.5201    0.6259    False
   42      7      0.5140    0.6169    False
   43      1      0.7163    0.6531    False
   43      2      0.5763    0.6213    False
   43      3      0.5478    0.6148    False
   43      4      0.5305    0.5951    False
   43      5      0.5190    0.5907    False
   43      6      0.5126    0.5925    False
   43      7      0.5063    0.5785    False
   43      8      0.5043    0.5778    False
   43      9      0.5002    0.5792    False
   43     10      0.4955    0.5977    False
   43     11      0.4921    0.5977    False
   43     12      0.4911    0.5784    False
   43     13      0.4863    0.5768    False
   43     14      0.4837    0.5759    False
   43     15      0.4823    0.5858    False
   43     16      0.4809    0.5789    False
   43     17      0.4776    0.5698    False
   43     18      0.4765    0.5795    False
   43     19      0.4742    0.5652    False
   43     20      0.4737    0.5679    False
   43     21      0.4722    0.5809    False
   43     22      0.4710    0.5620    False
   43     23      0.4689    0.5644    False
   43     24      0.4680    0.5744    False
   43     25      0.4644    0.5591    False
   43     26      0.4656    0.5614    False
   43     27      0.4634    0.5492     True
   43     28      0.4613    0.5530    False
   43     29      0.4612    0.5594    False
   43     30      0.4632    0.5621    False
   43     31      0.4613    0.5649    False
   43     32      0.4604    0.5596    False
   44      1      0.6937    0.6266    False
   44      2      0.5748    0.6087    False
   44      3      0.5532    0.6025     True
   44      4      0.5340    0.6072    False
   44      5      0.5212    0.6071    False
   44      6      0.5140    0.6155    False
   44      7      0.5065    0.6060    False
   44      8      0.4996    0.6046    False
Saved: D:\Projects\gold-bot\data\nn_loss_curve.png
Saved: D:\Projects\gold-bot\data\nn_vs_gb.png
```

# Gold Bot – News sentiment experiment (direction model)

Date: 2026-12-25. Offline research only. No trade was placed, the MT5 terminal was not contacted, the bot was not changed.

## Verdict

**No evidence that these news features help the direction model.**

The rule was fixed before the run. All three conditions had to be true; for the bot's model (logistic regression) none of them is.

| Condition (fixed in advance) | Result for the bot's model (logistic regression) | Met? |
|---|---|---|
| 1. Out-of-sample accuracy higher than the baseline by more than 2 standard errors | 51.31% → 50.99%, a change of **-0.32** percentage points (standard error 0.23) | No – it went down |
| 2. More accurate than the baseline in a majority of folds (7 of 12) | 3 of 12 folds | No |
| 3. Net backtest not worse than the baseline | -835.13 → -930.83 USD | No |

- With the news features the direction model is still a coin flip: 50.99% accuracy against 51.11% for "always say up". The backtest still loses money after costs.
- The second model (gradient boosting) went from 50.53% to 50.93%. That is +0.40 points, but it is only 1.4 standard errors, its net backtest got worse (-2,305 → -2,927 USD), and **seven columns of pure random numbers produced changes of the same size** (+0.04 to +0.49 points, see "Placebo"). It also fails the rule.
- Nothing in this report is a reason to trade, and nothing here promises a profit. The direction model has no proven edge, with or without these features.

## What "news sentiment" means here – and what it does not

This project has **no headlines and no text**. Nothing was read, and no new data was downloaded. The only news data is the economic calendar already in the project (`data/calendar_usd_v2.csv`, US dollar events, 2018 to 2027).

So "news sentiment" in this report means only two things:

1. **The surprise of a release:** the published number minus the forecast number (for example payrolls came in higher than expected).
2. **The market's own reaction:** how much gold moved in the one-hour candle in which the news came out.

It does **not** mean: sentiment of news articles, social media, central-bank speeches, or anything a person would call "the mood of the news". Speeches and press conferences have no number and no forecast, so they have no surprise (they only count in the reaction features). A real text-sentiment test would need a new data source and a new brief.

## The seven features (fixed before any result was seen)

Words used below:

- **Release:** a calendar row with importance HIGH or MODERATE that has both an actual value and a forecast.
- **Release time:** converted to the candle clock exactly as in Experiment 3 (+1 hour during European summer time). I re-checked this on the v2 calendar: after the correction the big candle sits on the release hour for payrolls and CPI in winter and in summer; without it the summer releases are one hour early.
- **Known:** the decision is made when a candle closes. A release is used only if it came out **before** that close. A release at exactly the close is not used.
- **Surprise** = actual - forecast.
- **z** = surprise divided by the usual size of that event's earlier surprises (standard deviation of its strictly earlier surprises; at least 8 are needed; capped at -5 and +5). This makes different events comparable.
- **Reaction** = return of the gold candle that contains the release (close against open).
- **Learned sign:** for each event, whether a positive surprise has gone with gold rising (+1) or falling (-1) so far. It is learned only from that event's earlier releases whose reaction candle had already closed (at least 12 needed, otherwise 0).

| Feature | Meaning |
|---|---|
| `news_abs_z_4h` | How big the surprises of the last 4 hours were (sum of the sizes of z) |
| `news_abs_z_24h` | The same for the last 24 hours |
| `news_signed_4h` | Surprises of the last 4 hours, each turned into "good or bad for gold" with the learned sign |
| `news_signed_24h` | The same for the last 24 hours |
| `news_reaction_4h` | Gold's move inside the HIGH-importance news candles among the last 4 closed candles |
| `news_reaction_24h` | The same for the last 24 closed candles |
| `news_count_24h` | Number of releases in the last 24 hours |

All are 0 when there is nothing to sum. The exact definitions are at the top of `features_news.py`.

Details I had to settle that the definitions left open (all decided before the run):

- Standard deviation uses the usual sample formula (n - 1).
- A few times the calendar has two rows of the same event at the same time with different values (two delayed months published together). Both are kept as releases; neither counts as "earlier" than the other. This involves 38 of 10,146 releases.
- "Reaction candle closed before the release" means its close time is at or before the release time.
- "Last 4 / 24 closed candles" is counted in candles of the candle file, so across a weekend it reaches back to Friday.

## How it was tested

Exactly the Experiment 3 protocol (REPORT_PART4.md). The existing functions were imported, not copied.

- Same 47,786 dataset rows (`data/dataset.csv`), same label (is the close 4 candles later higher?).
- Same walk-forward: 12 test blocks of 6 months from 2021-01, the model is trained only on data before each block, 4 rows removed in between. 33,751 out-of-sample rows.
- Same two models with the same settings: logistic regression (the model the bot uses) and gradient boosting.
- Same backtest and costs: 0.01 lot, spread, slippage, swap, 8,542 trades, and the same 1,000 random-direction runs.

Runs:

| Name | Features | Purpose |
|---|---|---|
| base27 | the 27 price/time features | Baseline. This is the bot's direction model. |
| news34 | 27 + 7 news | **Primary comparison** |
| cal31 | 27 + 4 calendar-schedule features of Experiment 3 | Second baseline |
| calnews38 | 27 + 4 + 7 news | Secondary comparison |
| placebo | 27 + 7 columns of random numbers, 5 different seeds | Yardstick: how much do the numbers move when the added columns mean nothing? |

Nothing else differs between a baseline and its news run.

**Decision rule (fixed in advance):** the news features "help" only if accuracy improves by more than 2 standard errors AND the improvement is there in at least 7 of 12 folds AND the net backtest does not get worse. It is applied to base27 vs news34 with the logistic regression. The same checks are shown for the other model and the other pair.

**Standard error:** for each test row, did the new model get it right minus did the old model get it right. Neighbouring rows are not independent, so whole weeks were resampled 2,000 times (seed 42). This choice was written into the script before the run. Two other estimates are shown for comparison.

**One run.** The real experiment was run once. Before that, the script was tested end to end with the seven news columns replaced by random numbers and all outputs sent to a temporary folder, so that the script could be debugged without looking at the real result. No feature, setting or threshold was changed after the real run. One line was added to the script between the test run and the real run (it makes the log file update line by line); it changes no number.

## The baseline was reproduced exactly

| Check | Result |
|---|---|
| base27 predictions vs `data/oos_predictions.csv` | identical: largest difference in any probability 0, no row with a different up/down call |
| cal31 predictions vs `data/oos_predictions_cal.csv` | identical: largest difference 0 |
| 20 numbers of REPORT_PART4.md for 27 features (accuracy, balanced accuracy, AUC, bps, folds won, trades, gross, net) | all 20 match to the printed digits |
| 20 numbers of REPORT_PART4.md for 27 + 4 features | all 20 match |
| Majority baseline | 51.11% overall, 52.72% since 2024 – as reported |

## Coverage – how much news there is to work with

| Item | Number |
|---|---|
| Calendar rows with importance HIGH or MODERATE | 16,599 |
| Releases (actual and forecast both present) | 10,146 (61%), from 82 different events |
| – HIGH rows usable | 3,965 of 4,693 (84%) |
| – MODERATE rows usable | 6,181 of 11,906 (52%) |
| Releases with a z (8 earlier releases exist) | 9,502 (122 of them capped at ±5) |
| Releases with a reaction candle | 9,548 |
| Releases with a learned sign | 8,459 |
| Candles that contain a HIGH-importance event | 2,611 of 50,000 (5.2%) |

About 1,000 to 1,200 releases per year. Because the calendar starts in 2018, the learned sign is rare at first: 64 releases have one in 2018, 605 in 2019, then about 1,100 per year.

Dataset rows with a non-zero feature (out-of-sample rows in brackets):

| Feature | Rows not zero |
|---|---|
| `news_abs_z_4h` | 18.7% (18.7%) |
| `news_abs_z_24h` | 69.2% (68.8%) |
| `news_signed_4h` | 17.2% (18.6%) |
| `news_signed_24h` | 64.5% (68.8%) |
| `news_reaction_4h` | 17.1% (16.9%) |
| `news_reaction_24h` | 72.3% (71.2%) |
| `news_count_24h` | 70.0% (69.2%) |
| any of the seven | 81.6% (80.7%) |

So the features are not empty. The test is a fair one.

## Results

### Headline, all 12 folds pooled (33,751 rows)

| Model | Features | Accuracy | Balanced accuracy | AUC | bps per trade (no costs) | Top-20% confidence accuracy | Folds won vs majority |
|---|---|---|---|---|---|---|---|
| Logistic | 27 (baseline) | 51.31% | 50.87% | 0.5067 | +0.32 | 51.57% | 7 of 12 |
| Logistic | 27 + 7 news | **50.99%** | 50.64% | 0.5038 | +0.27 | 51.26% | 8 of 12 |
| Gradient boosting | 27 (baseline) | 50.53% | 50.19% | 0.5062 | -0.32 | 51.87% | 5 of 12 |
| Gradient boosting | 27 + 7 news | **50.93%** | 50.67% | 0.5077 | -0.25 | 51.99% | 6 of 12 |
| Majority ("always up") | – | 51.11% | 50.00% | 0.5000 | +0.58 | – | – |

The 6 folds from 2024-01: logistic 51.07% → 50.53%, gradient boosting 51.45% → 51.68%, majority 52.72%. Both models are below "always up" with or without news.

### The difference, with its uncertainty

| | Logistic | Gradient boosting |
|---|---|---|
| Accuracy change (percentage points) | **-0.32** | **+0.40** |
| Standard error (weeks resampled) | 0.23 | 0.28 |
| 95% range of the change | -0.75 to +0.13 | -0.17 to +0.92 |
| Change divided by standard error (rule needs more than +2) | -1.40 | +1.43 |
| Other standard errors: per row (too optimistic) / over the 12 folds | 0.17 / 0.27 | 0.22 / 0.33 |
| Rows where the up/down call changed | 3,456 (1,674 became right, 1,782 became wrong) | 5,594 (2,864 became right, 2,730 became wrong) |
| Folds more accurate than the baseline | 3 of 12 (1 of 6 since 2024) | 7 of 12 (3 of 6 since 2024) |
| AUC change (standard error) | -0.0029 (0.0019) | +0.0015 (0.0028) |

In plain words: the news features changed about one call in ten for the logistic model, and the changed calls were right about as often as they were wrong. That is what noise looks like.

### Accuracy per fold

| Fold | Test start | Rows | Logistic 27 | Logistic 27+7 | Change | Boosting 27 | Boosting 27+7 | Change | Majority |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2021-01-01 | 2,795 | 50.63% | 51.16% | +0.54 | 49.84% | 50.70% | +0.86 | 49.62% |
| 2 | 2021-07-01 | 2,873 | 52.80% | 51.34% | -1.46 | 50.96% | 50.89% | -0.07 | 50.78% |
| 3 | 2022-01-01 | 2,820 | 50.07% | 49.79% | -0.28 | 47.73% | 49.26% | +1.52 | 48.23% |
| 4 | 2022-07-01 | 2,861 | 51.52% | 51.17% | -0.35 | 50.09% | 51.03% | +0.94 | 48.69% |
| 5 | 2023-01-01 | 2,816 | 51.14% | 52.13% | +0.99 | 48.44% | 48.62% | +0.18 | 49.82% |
| 6 | 2023-07-01 | 2,842 | 53.03% | 53.03% | 0.00 | 50.74% | 50.67% | -0.07 | 50.04% |
| 7 | 2024-01-01 | 2,816 | 52.31% | 52.13% | -0.18 | 52.10% | 51.88% | -0.21 | 53.34% |
| 8 | 2024-07-01 | 2,878 | 52.85% | 50.49% | -2.36 | 53.68% | 51.84% | -1.84 | 55.73% |
| 9 | 2025-01-01 | 2,791 | 49.44% | 48.91% | -0.54 | 50.81% | 53.42% | +2.62 | 55.18% |
| 10 | 2025-07-01 | 2,864 | 51.92% | 51.64% | -0.28 | 51.89% | 52.86% | +0.98 | 54.61% |
| 11 | 2026-01-01 | 2,723 | 50.35% | 51.16% | +0.81 | 49.98% | 50.68% | +0.70 | 50.79% |
| 12 | 2026-07-01 | 2,672 | 49.36% | 48.73% | -0.64 | 50.04% | 49.21% | -0.82 | 46.18% |

Balanced accuracy, AUC, bps and top-20% accuracy per fold are in `data/news_experiment_output.txt`.

### Net backtest (same rules and costs as Experiment 3; USD for a 0.01 lot)

| Strategy | Trades | Win rate (net) | Gross USD | Costs (spread + slippage + swap) | Net USD | Max drawdown | Random runs at least as good (gross) |
|---|---|---|---|---|---|---|---|
| Logistic, 27 | 8,542 | 49.19% | +1,404.54 | 2,239.67 | **-835.13** | 1,256.16 | 18.8% |
| Logistic, 27 + 7 news | 8,542 | 49.19% | +1,305.32 | 2,236.15 | **-930.83** | 1,253.21 | 20.3% |
| Gradient boosting, 27 | 8,542 | 48.62% | -71.42 | 2,233.99 | **-2,305.41** | 2,342.08 | 52.5% |
| Gradient boosting, 27 + 7 news | 8,542 | 48.65% | -696.06 | 2,231.27 | **-2,927.33** | 3,030.17 | 69.9% |

Net change: logistic -95.70 USD (standard error 758), gradient boosting -621.92 USD (standard error 1,200). Both changes are far smaller than their uncertainty, and both are in the wrong direction. Every strategy loses money after costs, and none beats the random-direction runs.

Net USD per year:

| Year | Logistic 27 | Logistic 27+7 | Boosting 27 | Boosting 27+7 |
|---|---|---|---|---|
| 2021 | -88.09 | -245.99 | -493.87 | -470.05 |
| 2022 | -306.32 | -230.56 | -791.58 | -573.72 |
| 2023 | -173.73 | +40.13 | +30.71 | -558.87 |
| 2024 | +183.78 | +35.52 | +54.70 | +26.58 |
| 2025 | -171.85 | -278.51 | +711.73 | -751.97 |
| 2026 | -278.93 | -251.43 | -1,817.11 | -599.31 |

### Secondary comparison: on top of the Experiment 3 calendar features (27 + 4 → 27 + 4 + 7)

| | Logistic | Gradient boosting |
|---|---|---|
| Accuracy | 51.37% → 50.97% (-0.40 points, standard error 0.22) | 50.83% → 50.88% (+0.06 points, standard error 0.28) |
| Folds more accurate than the baseline | 3 of 12 (0 of 6 since 2024) | 6 of 12 (2 of 6 since 2024) |
| AUC | 0.5079 → 0.5049 | 0.5088 → 0.5092 |
| Net backtest | -600.67 → -986.23 USD | -2,637.67 → -3,649.61 USD |
| By the rule | no evidence | no evidence |

Same picture. The +0.40 points of gradient boosting in the primary comparison shrinks to +0.06 here, which is one more sign that it was noise.

### Placebo: seven columns of random numbers instead of news

The same test, but the seven added columns are pure random numbers (5 different seeds). This shows how much the results move when the added columns mean nothing at all.

| Model | Accuracy change with random columns (5 seeds) | Folds "improved" | Net backtest change, USD |
|---|---|---|---|
| Logistic | -0.10 to -0.26 points | 2 to 6 of 12 | -152 to -646 |
| Gradient boosting | +0.04 to +0.49 points | 6 to 10 of 12 | -1,712 to +818 |

Compare with the real news features: logistic -0.32 points, gradient boosting +0.40 points in 7 of 12 folds. **The news features did about what random numbers do.** Gradient boosting "improving" by a few tenths of a point in most folds is something meaningless columns also achieve here, once in 10 of 12 folds. Only five seeds were run, so this is a rough yardstick, not a precise one.

### Rows right after news (description only, not part of the rule)

| Out-of-sample rows | Rows | Always up | Logistic 27 | Logistic 27+7 | Boosting 27 | Boosting 27+7 |
|---|---|---|---|---|---|---|
| A 4-hour news feature is not zero | 7,071 | 51.62% | 50.21% | 50.35% | 49.88% | 50.30% |
| All other rows | 26,680 | 50.98% | 51.60% | 51.15% | 50.71% | 51.10% |

Even in the hours right after a release, where these features should matter most, the models with news stay below "always up".

### Were the features used at all?

Yes, the models used them. No, that did not make the predictions better.

**Logistic regression coefficients** (features are put on one scale, so sizes are comparable; mean over the 12 folds):

| Feature | Mean coefficient | Range over folds | Rank among 34 (1 = biggest) |
|---|---|---|---|
| `news_abs_z_24h` | +0.052 | +0.018 to +0.097 | 13 |
| `news_reaction_4h` | +0.030 | +0.011 to +0.038 | 18 |
| `news_abs_z_4h` | -0.029 | -0.046 to -0.018 | 19 |
| `news_signed_4h` | +0.027 | +0.017 to +0.046 | 20 |
| `news_signed_24h` | -0.023 | -0.048 to -0.009 | 23 |
| `news_count_24h` | +0.007 | -0.036 to +0.038 | 22 |
| `news_reaction_24h` | +0.007 | -0.034 to +0.046 | 24 |

For scale, the biggest price features are `macd_hist` 0.160, `sma_20_slope` 0.116, `atr_14` 0.110. The news coefficients are small, and the largest one (`news_abs_z_24h`) shrinks steadily from 0.088 in fold 1 to 0.018 in fold 12 as more data arrives – typical for an effect that was fitted to early noise. A coefficient keeping its sign in all 12 folds proves little here: each fold trains on almost the same data as the one before, and in the test run even random columns kept their sign in 12 of 12 folds.

**Permutation importance on the out-of-sample blocks** (scramble one feature in the test block and see how much worse the fitted model gets; mean over 12 folds):

| Feature | Logistic: accuracy drop | Logistic: AUC drop | Boosting: accuracy drop | Boosting: AUC drop |
|---|---|---|---|---|
| `news_abs_z_4h` | +0.0013 | +0.0008 | -0.0005 | -0.0007 |
| `news_abs_z_24h` | +0.0017 | +0.0017 | +0.0025 | +0.0018 |
| `news_signed_4h` | +0.0010 | +0.0002 | +0.0008 | +0.0015 |
| `news_signed_24h` | +0.0001 | -0.0003 | +0.0022 | +0.0015 |
| `news_reaction_4h` | +0.0007 | -0.0008 | -0.0010 | -0.0011 |
| `news_reaction_24h` | +0.0004 | -0.0010 | +0.0018 | -0.0001 |
| `news_count_24h` | -0.0017 | -0.0012 | +0.0013 | -0.0002 |
| All seven together (sum) | +0.0035 | -0.0006 | +0.0071 | +0.0028 |

A drop of 0.0017 means 0.17 percentage points. The most used news feature is `news_abs_z_24h` (rank 7 of 34 for logistic and 6 of 34 for boosting by AUC drop). These numbers say that a model which was trained with the news features leans on them a little. They do not say the features add value: the direct comparison above (with against without) is the real test, and there the model with news is not better.

## Leakage and bug checks

No pooled accuracy is anywhere near 56% and no backtest is profitable, so there was no alarm. The checks were run anyway:

- **Self-test of the feature code** (`python features_news.py`, 71 checks on hand-made data): a release at or after the candle close is never used; z uses only earlier releases and never the release's own value; the learned sign uses only earlier releases whose candle had closed (a second release 30 minutes later in the same candle does not see the first one's reaction); the 4-hour and 24-hour windows are exact at both edges; a candle with several events counts once; the fast code gives the same numbers as a slow, plain-loop version written straight from the definitions. One expected value in the self-test itself was wrong on its first run (a count that I had worked out by hand incorrectly); the test was corrected before any model was fitted, and the feature code was not changed.
- **Look-ahead check on the real data:** the features were recomputed five times with everything after a cut-off date removed (calendar rows and candles). Every row that had already closed came out identical (difference exactly 0, up to 47,443 rows compared).
- **Shuffled labels:** gradient boosting trained on shuffled labels with the news features scores 51.05%, against 51.11% of test rows being "up". No leak.
- **Small subsets above 56%:** the 20% most confident predictions of gradient boosting reached 58.85% in fold 8 and 56.17% in fold 1 (about 570 rows each); pooled over all folds it is 51.99%. The baseline without news shows the same kind of single-fold spikes (REPORT_PART4.md, 57.12% in fold 8). These are small-sample fluctuations in the 2024 uptrend, not an edge.
- **Costs:** the backtest function and the cost file are the ones Experiment 3 used; the baseline's trades, costs and net result match the earlier report to the cent.
- **Refit check:** the models refitted for the feature-usefulness tables give exactly the walk-forward predictions.

## Limits

- **This is not text sentiment.** A negative result here says nothing about real headline or article sentiment. It says that calendar surprises plus the candle reaction, defined this way, do not predict gold's direction 4 hours ahead.
- **The calendar is one snapshot taken in December 2026.** Forecasts are the final exported values. I cannot verify that every "actual" is the first published number rather than a later revision. If revised values slipped in, the features would look better than they could live – and they showed no benefit even so.
- **Forecasts are missing for 39% of HIGH/MODERATE rows** (48% of MODERATE rows). Speeches, press conferences and auctions have no surprise number at all, although some of them move gold a lot. They appear only in the reaction features.
- **Events added after the fact.** The calendar history may contain unscheduled events as if they had been scheduled. The reaction features only use events in the past, so this matters less here than in Experiment 3.
- **Hourly candles.** The reaction is the whole candle, including the minutes before the release. With H1 data the first reaction is already over when the model decides.
- **The scaling never forgets.** The usual surprise size is measured on all earlier releases, so the extreme numbers of 2020 make later surprises look small for good.
- **Thin early history.** The learned sign needs about 20 earlier releases of an event, so in the first training window (up to end of 2020) the signed features are mostly zero for monthly events.
- **US dollar events only.** No other currencies, no geopolitical news.
- **Multiple testing.** This is one more look at the same 2021–2026 history. Part 4 counted 16 model strategies backtested without a pass; this adds four more (two models, two feature sets), plus the placebo runs. Had one of them looked good, it should have been doubted for that reason alone.
- **Folds are not independent.** Each training window contains the previous one, and neighbouring rows share most of their 4-candle target. The standard errors try to allow for this by resampling weeks, but they remain rough.
- **Demo server data.** Calendar, prices and costs come from MetaQuotes-Demo, as in all earlier parts.

## What was NOT changed

- `bot.py`, `test_bot.py`, `risk.py`, `run_bot.bat` and every other existing script: not edited, and `bot.py` / `test_bot.py` were not even opened.
- The models in `models/`: untouched. The bot's direction model is still the 27-feature logistic regression and the bot does not use any of the new features.
- Existing data files and earlier reports: untouched. 58 existing files (everything in `data/` except the bot database, `models/`, `REPORT_PART*.md` and the imported scripts) were hashed before and after the run: all identical.
- No connection to the MT5 terminal, no import of MetaTrader5, no order of any kind, no download.
- The Part 9 fix decisions are not affected.

## Files and how to reproduce

New files (nothing else was created in the project):

| File | What it is |
|---|---|
| `features_news.py` | The seven features (one pure function) and its self-test |
| `experiment_news.py` | The experiment |
| `REPORT_NEWS_SENTIMENT.md` | This report |
| `data/dataset_news.csv` | `dataset.csv` plus the seven news columns (47,786 rows) |
| `data/oos_predictions_news.csv` | Out-of-sample predictions with 27 + 7 features (33,751 rows) |
| `data/oos_predictions_news_cal.csv` | The same with 27 + 4 + 7 features |
| `data/news_experiment_output.txt` | Everything the experiment printed (all per-fold tables) |
| `data/news_experiment_results.json` | The main numbers in machine-readable form |

Commands, run from `D:\Projects\gold-bot`:

```
.venv\Scripts\python.exe features_news.py        (self-test, a few seconds)
.venv\Scripts\python.exe experiment_news.py      (the experiment, about 13 minutes; rewrites the data/*news* files above)
```

The run is deterministic (fixed seeds), so a repeat gives the same numbers.

## For planning the next steps

- The cheapest "news sentiment" proxy available without new data has now been tried on the direction model and adds nothing. More variations of the same calendar numbers (other windows, other scalings) would mostly be more looks at the same history.
- If the owner still wants real news sentiment, it needs a new data source with honest time stamps (when was each headline actually published) and a new brief. That is outside this task.
- The calendar does carry information about **how much** gold moves (the volatility model already uses the schedule). Whether surprises and reactions add to that is the question of the next section.

## Volatility model

to be added

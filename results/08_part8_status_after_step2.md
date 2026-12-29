# Gold Bot – Part 8 status: Steps 0 to 2 done, stopped as instructed

Date: 2026-12-24
Project: D:\Projects\gold-bot (venv D:\Projects\gold-bot\.venv)
No order has been sent. `order_send` does not appear anywhere in the project yet.

## Where it stands

Steps 0, 1 and 2 are finished. Work is stopped at the end of Step 2, as the brief says, waiting for the user to attach `ExportCalendarEA` to a chart. Steps 3 (bot.py), 4 (tests), 5 (`--once` dry run) and REPORT_PART8.md are not started.

## Step 0 – server check (`server_check.py`, read-only)

| Item | Result |
|---|---|
| Server | MetaQuotes-Demo |
| trade_mode | 0 = DEMO |
| Same as data/source.txt | Yes, so nothing was re-pulled and the Part 5 walk-forward was not rerun |
| XAUUSD | trade_mode 4 (full access), spread 15 points, stops level 0, volume min 0.01, step 0.01 |
| Terminal algo trading (`terminal_info().trade_allowed`) | **False** |
| Server time at the check | 2026-12-24 17:40 (UTC+2) |

Observation: the first `copy_rates_from_pos` call returned stale history (newest closed candle 13:00 while ticks were at 17:39). A second call a few seconds later returned the correct candle (16:00). The bot's fresh-data check has to catch this and retry.

## Step 1 – final models (`train_final.py`)

| Item | Result |
|---|---|
| Volatility model | `models/vol_gradient_boosting.joblib`, HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, random_state=42), 31 features |
| Direction model | `models/direction_logistic.joblib`, Pipeline(StandardScaler, LogisticRegression(max_iter=1000)), 27 features |
| Training rows | 47,786, from 2018-07-09 01:00 to 2026-12-24 08:00 |
| Check against data/dataset.csv (Part 1) | Same rows, same feature names and order, largest feature difference 0, same target |
| Reload from disk, last 200 rows | Largest prediction difference 0 for both models |
| `models/models.json` | Training end time, feature lists in order, server, symbol, library versions (Python 3.13.17, scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2, joblib 1.6.0), typical spread 15 points, SHA-256 of the training files, and the no-edge warning |

The JSON states that the direction model has NO PROVEN EDGE and is used only to exercise the machinery. In-sample it predicts "up" 75% of the time, so it behaves mostly like "always long".

## Step 2 – calendar Expert Advisor (`mql5/ExportCalendarEA.mq5`)

- Compile result: `0 errors, 0 warnings`.
- A few seconds after it is attached, and then every 60 minutes, it rewrites `MQL5\Files\calendar_usd_live.csv` with USD events from 2018-01-01 to 14 days ahead. Same columns as the Part 4 export.
- It writes a temporary file and moves it into place in one step. If an export fails it keeps the old file and retries after 60 seconds.
- A search of the source for OrderSend, OrderCheck, CTrade, Position*, History*, #include, #import and WebRequest found nothing.
- The compiled file is in the terminal's `MQL5\Experts` folder. It has **not** been attached to a chart.

## Waiting for the user

1. Attach `ExportCalendarEA` to a chart once (Navigator → Expert Advisors → Refresh → drag it onto a new XAUUSD chart → OK), and confirm the line `ExportCalendarEA: ... rows (... in the future) written to MQL5\Files\calendar_usd_live.csv` appears in the Experts tab.
2. Decide about the Algo Trading button. It is off. With it off, the bot's first check fails and the `--once` run will stop there with that reason. With it on, the cycle can reach features, predictions and `order_check`.

## Open points for the next steps

- The market may close early on 2026-12-24 and be closed on 2026-12-25 (Christmas; not verified on this server), so the `--once` run may end in "stale data" or "market closed". That is a valid dry-run result.
- Nothing existing was modified: 71 existing files checked by SHA-256, 0 changed.

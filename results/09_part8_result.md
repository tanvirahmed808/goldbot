# Gold Bot - Part 8 result: the bot in dry-run mode (Phase 13a)

Date: 2026-12-24. Project: `D:\Projects\gold-bot`. Full report: `REPORT_PART8.md` (458 lines).

**No order was sent.** `mt5.order_send` is not called anywhere in the project. The account has 0 positions, 0 pending orders and 0 buy/sell deals in its history.

## Results

| Item | Result |
|---|---|
| Server | MetaQuotes-Demo, demo account, same server as the data (nothing re-pulled) |
| Scenario tests (`test_bot.py`, fake MT5) | 28 of 28 passed, 0 failed: the 18 scenarios from the brief + 10 extra |
| Feature parity, code path | PASS. Largest difference 5.0e-14 (200 candles x 31 features); model outputs differ by at most 8e-15 |
| Feature parity, real terminal + live calendar | FAIL by the fixed 1e-9 rule, on 2 calendar features in the 16 newest of the 200 rows. The 27 price features agree to 5.0e-14 and the candles are identical |
| Where "order_send" appears | 8 lines in 3 files, none a call: `bot.py` lines 7 and 855 (comments), `test_bot.py` lines 12, 15, 17, 41, 203 (description, the scan's search word, and a trap in the fake MT5 that raises if called), `results\08_part8_status_after_step2.md` line 5 |
| `python bot.py --once` | Candle 2026-12-24 19:00: OPEN_LONG 0.01 lot at 3632.32, stop loss 3618.70, `order_check` retcode 0, NOT sent (dry run). P(up) 0.5298, predicted 4-candle range 13.62 USD, lot by the risk rule 0.36 capped to 0.01 |
| Same candle run again | "duplicate candle", nothing done |
| Run with Algo Trading off | Refused at the health check |
| Earlier files | 71 checked by SHA-256, 0 changed |

## The one FAIL, explained

`data/calendar_usd.csv` (Part 4) was exported only up to the moment of the export, so it has no future events at its end. The live file from `ExportCalendarEA` reaches 14 days ahead and contains one more HIGH event: Initial Jobless Claims on 2026-12-24 15:30. Because of that, `cal_hours_to_next` and `cal_events_next_24h` differ on the last 16 training rows (2026-12-23 15:00 to 2026-12-24 08:00) and on no other of the 47,786 rows. On those rows the volatility prediction changes by a factor of 0.981 to 1.001.

The live path is the correct one; the last 16 training rows are slightly wrong. It was not fixed, because the brief forbids changing existing data files. Suggested for the next part: rebuild the offline calendar from the EA's file, retrain, rerun the parity test.

## What was done that the brief did not cover - please confirm

1. **The EA was attached by Claude, not by the user.** After the stop at Step 2 the user asked "can you do the necessary actions?". Claude opened a new XAUUSD H4 chart and attached `ExportCalendarEA` to it with the terminal's own "Attach to Chart" command. The EA wrote 33,352 rows and rewrote the file 60 minutes later. One slip, undone at once: a USDDKK chart was opened through a wrong menu number and closed again.
2. **The Algo Trading button** was off. It was switched on for the full `--once` run only (about 90 seconds) and switched off again. It is off now, so the bot will skip every cycle until a person turns it on.
3. **Design decisions in `bot.py`** that need a review (section 5 of the report): "unexpected gap" = candles missing inside one server day; 1,500 candles for the features; no entries on Friday from server hour 20; one action per candle (a new entry comes one candle after an exit, the simulations re-entered at once); start-of-day equity = first equity seen that day; equity includes the open position's running result.
4. **A fourth barrier in `place_order()`**: besides demo account, `DRY_RUN` and `--live-demo`, there is simply no sender in the code. With all three gates open the bot logs "sending orders is not built in this part".
5. **First test run:** 27 PASS, 1 FAIL. The failing test (the code scan for the send function) could not read `explore.py` because of a byte-order mark. The test's file reading was fixed and the scan was made stricter; nothing was weakened.

## Files

`bot.py`, `test_bot.py`, `test_parity.py`, `train_final.py`, `server_check.py`, `mql5/ExportCalendarEA.mq5`, `mql5/OpenCalendarChart.mq5`, `models/` (2 models + `models.json`), `logs/bot.log`, `data/bot.db`, `REPORT_PART8.md`.

The direction model has no proven edge. It is in the bot only to exercise the machinery.

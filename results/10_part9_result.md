# Gold Bot - Part 9 result: calendar fix and the demo order sender (Phase 13b)

Date: 2026-12-25. Project: `D:\Projects\gold-bot`. Full report: `REPORT_PART9.md`.

**No order was sent by the assistant.** `smoke_test_demo.py`, `run_bot.bat`, `bot.py --live-demo` and `review_demo.py` were written and not run. The demo account has 0 positions, 0 pending orders and only the opening balance in its history. `DRY_RUN = True` is still set in `bot.py`; the Algo Trading button is off.

## Results

| Item | Result |
|---|---|
| New calendar `data/calendar_usd_v2.csv` | Copy of the EA's live file: 33,352 rows, 4,693 HIGH events, to 2027-01-07. All 33,272 old rows unchanged in time, event and importance; 80 rows added (8 HIGH). `data/calendar_usd.csv` not modified |
| New dataset `data/dataset_vol_v2.csv` | 47,786 rows (same rows). Features changed on 16 rows only, in 2 calendar features. Target unchanged |
| Walk-forward, gradient boosting, old vs new | Pooled MAE 0.320512 -> 0.320517. Pooled R2 0.579288 -> 0.579280. From 2024-01: MAE 0.324681 -> 0.324690, R2 0.629053 -> 0.629038. Folds won 12 of 12 -> 12 of 12 (from 2024-01: 6 of 6 -> 6 of 6). Only fold 12 moved. **Pass rule: PASS** |
| Retraining | Both final models retrained, `models.json` updated. Part 8 models kept in `models/part8/` |
| Feature parity, code path | **PASS**. Largest difference 5.035e-14 over 200 candles x 31 features |
| Feature parity, real terminal + live calendar | **PASS**. Largest difference 5.035e-14. Fixed rule 1e-9, not changed. 1,756 overlapping candles identical |
| Tests (`test_bot.py`, fake MT5 only) | **52 of 52 passed, 0 failed**: 18 Part 8 scenarios + 16 sender tests from the brief + 18 extra |
| Mutation check | The sender was broken on purpose in 17 ways (in memory): all 17 were caught by the tests |
| `test_risk.py` | 28 of 28 passed |

## Where `order_send` appears

Called in exactly two functions:

```
CALL     bot.py:1158:      result = self.mt5.order_send(current)     in Bot.place_order
CALL     bot.py:1209:      result = self.mt5.order_send(current)     in Bot.close_position
no call  test_bot.py:45:   SEND = "order_send"                       text constant for the scan
no call  test_bot.py:234:  def order_send(self, request):            the FAKE terminal's function
```

No other code file contains it (`smoke_test_demo.py`, `review_demo.py`, `run_bot.bat` and the `.mq5` files have none).

## The sender in short

- Gates on every call and every retry: account is DEMO; `DRY_RUN` is False; `--live-demo` given; server equals the `models.json` server; no file named `STOP`. Any gate closed: logged, nothing sent.
- Hard limits as constants with asserts: 0.01 lot; 1 open position with our magic number; 12 orders per server day (counted in SQLite before the send, so a restart cannot reset it).
- Every entry carries its stop loss. Symbol's filling mode, deviation 30 points, magic number, comment. `order_check` before every send.
- Return codes: done -> confirm with `positions_get`; partial fill -> real volume recorded; requote or price changed -> at most 2 retries with a fresh tick; rejected, no money, market closed, trade disabled -> logged, no retry.
- Stored per fill: intended price, filled price, slippage in points, spread at the time.
- `close_position()` closes only positions with our magic number.
- Start-of-day equity, peak equity and the kill switch are kept in SQLite across restarts.

## Things to know

1. **`DRY_RUN = True` was left in `bot.py` on purpose.** The user must change line 74 to `DRY_RUN = False` by hand. Until then every command is a rehearsal.
2. **The sender has only ever talked to a fake terminal.** The first real fill will be the user's smoke test.
3. **The gold market is closed for Christmas** (last price 2026-12-24 20:44:59 server time). The smoke test stops by itself when the market is closed. Expected reopening Monday 28 December, about 04:00 PC time - not confirmed.
4. **The STOP file and the 12-per-day limit also block exits.** A position then stays open with its stop loss on the server.
5. Stopping the bot never closes an open position.
6. The walk-forward was run before retraining, so a failed pass rule would have left the old models in place.
7. **The direction model has no proven edge.** The demo run tests the machinery, not profitability. Under about 100 trades the result says very little. No profit is promised.

## Commands for the user (by hand, when the market is open)

First: open the MT5 terminal (demo account, XAUUSD H4 chart with `ExportCalendarEA`), change `DRY_RUN = True` to `DRY_RUN = False` in `bot.py` line 74, switch the Algo Trading button on.

```
cd /d D:\Projects\gold-bot
.venv\Scripts\activate
python smoke_test_demo.py
```

Type `YES` when asked. It must end with `CONFIRMED: 0 open positions of this smoke test.` Only then:

```
run_bot.bat
```

To stop: `type nul > D:\Projects\gold-bot\STOP` (delete the file to go on), or close the window. Then check the Trade tab for an open position.

After some days, read-only: `python review_demo.py`

## Files

Changed: `bot.py`, `test_bot.py`, `test_parity.py`, `train_final.py`, `calendar_check.py`, `models/models.json`, `models/vol_gradient_boosting.joblib`, `data/bot.db`, `logs/bot.log`.
New: `data/calendar_usd_v2.csv`, `data/dataset_vol_v2.csv`, `data/oos_vol_predictions_v2.csv`, `make_calendar_v2.py`, `walk_forward_v2.py`, `models/part8/`, `smoke_test_demo.py`, `run_bot.bat`, `review_demo.py`, `REPORT_PART9.md`.
No earlier report and no original data file was changed.

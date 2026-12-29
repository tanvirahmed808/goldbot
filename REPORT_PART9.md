# REPORT PART 9 (Phase 13b) - calendar fix and the demo order sender

Date: 2026-12-25. Project folder: `D:\Projects\gold-bot`. Python 3.13.17 in `.venv`.

**Updated on 2026-12-25 after two fixes** (the STOP fix, and the weekend and adoption fix) **and a change to
`run_bot.bat`.** Sections 0, 2, 3, 4 and 7 describe the bot as it is now. The results of the Part 9 run itself
(Step A, the parity test, the hash check in section 5) are unchanged. Details of the changes:
`results/11_part9_stop_fix_result.md`, `results/12_weekend_and_adoption_fix_result.md`,
`results/13_run_bot_and_report_update.md`.

## 0. Summary

| Item | Result |
|---|---|
| Step A - new calendar file, dataset, models | done; `data/calendar_usd.csv` not modified |
| Walk-forward, gradient boosting, old vs new | almost unchanged: pooled MAE 0.320512 -> 0.320517, R2 0.579288 -> 0.579280, folds won 12 of 12 -> 12 of 12. **Pass rule: PASS** |
| Feature parity against the real terminal and the live calendar | **PASS** - largest difference 5.035e-14, fixed rule 1e-9 (not changed) |
| Step B - order sender | written in `bot.py`: `place_order()` and `close_position()` |
| Step C - tests on the fake MT5 | **81 of 81 passed, 0 failed** (1 added on 2026-12-29 for break-even; 52 in Part 9; 15 added by the two fixes; 9 by the third fix; 3 for patterns and take profit; 1 for hold time and ATR stop) |
| Code scan | `mt5.order_send` is called in exactly three functions (the third added on 2026-12-29, section 9): `bot.py:1751` (`Bot.place_order`) and `bot.py:1807` (`Bot.close_position`), `bot.py:1911` (`Bot.move_stop_to_breakeven`: changes the stop loss of our own position only) |
| Step D - files for you | `smoke_test_demo.py`, `run_bot.bat`, `review_demo.py` written. Run on 2026-12-28 on the owner's instruction (section 8) |
| Orders sent by the assistant | Until 2026-12-28: none. On 2026-12-28, on the owner's instruction: the smoke test (one round trip) and one stop/target change on the bot's open position (section 8) |

Three things you should know before anything else:

1. **`DRY_RUN = False` is now set in `bot.py` (line 104)**, changed on 2026-12-28 on the owner's instruction.
   With `--live-demo` the bot sends real orders to the DEMO account. Set it back to `True` and nothing can be
   sent, by any code path (run guide, section 7.7).
2. **The gold market is closed for Christmas.** The last XAUUSD price in the terminal is from
   2026-12-24 20:44:59 server time. The smoke test stops by itself while the market is closed. I expect the
   market to open again on Monday 28 December at about 01:00 server time (04:00 on your PC), but I could not
   confirm the broker's holiday hours.
3. **The direction model has NO PROVEN EDGE** (Parts 1 to 4: no better than a coin flip after costs). The demo
   run tests the machinery - sending, filling, closing, record keeping. It is not expected to make money and
   nothing in this report is a promise of profit.

---

## 1. Step A - the calendar mismatch of Part 8

### 1.1 What was wrong

In Part 8 the parity test failed because the offline calendar file (`data/calendar_usd.csv`, exported once)
ended on 2026-12-23, while the EA's live file also contains the events of the coming days. Two calendar
features (`cal_hours_to_next`, `cal_events_next_24h`) therefore differed on the newest candles.

### 1.2 New calendar file (`make_calendar_v2.py`)

`data/calendar_usd_v2.csv` is a byte-for-byte copy of the EA's live file `calendar_usd_live.csv`
(SHA-256 starts `fc75127d1689`). `data/calendar_usd.csv` was not touched.

| | old `calendar_usd.csv` | new `calendar_usd_v2.csv` |
|---|---|---|
| rows | 33,272 | 33,352 |
| HIGH-impact events | 4,685 | 4,693 |
| last event | 2026-12-23 20:00 | 2027-01-07 18:30 |

- All 33,272 old rows are in the new file with the same time, event and importance.
- 16 old rows differ in another column (name, actual, forecast, previous). No feature uses these columns.
- 80 rows were added after the end of the old file, 8 of them HIGH impact (24 Dec to 6 Jan).

### 1.3 New dataset

`data/dataset_vol_v2.csv`: 47,786 rows, 2018-07-09 01:00 to 2026-12-24 08:00, 31 features - the same rows as
before. Features changed on **16 of 47,786 rows** (2026-12-23 15:00 to 2026-12-24 08:00), only in
`cal_hours_to_next` (14 values) and `cal_events_next_24h` (16 values). Target and baselines are unchanged in
every row.

### 1.4 Walk-forward, gradient boosting, old vs new (`walk_forward_v2.py`)

Same folds, same settings, same code as Part 5; only the calendar file changed. I ran this **before**
retraining the final models, so that a failed pass rule would have left the old models in place.

| | old (Part 5 calendar) | new (v2 calendar) | new minus old |
|---|---|---|---|
| pooled MAE, 12 folds | 0.320512 | 0.320517 | +0.000004 |
| pooled R2, 12 folds | 0.579288 | 0.579280 | -0.000009 |
| pooled MAE, 6 folds from 2024-01 | 0.324681 | 0.324690 | +0.000009 |
| pooled R2, 6 folds from 2024-01 | 0.629053 | 0.629038 | -0.000015 |
| folds won vs best naive baseline (MAE) | 12 of 12 | 12 of 12 | 0 |
| folds won from 2024-01 | 6 of 6 | 6 of 6 | 0 |

Per fold (MAE of gradient boosting):

| fold | old | new | best baseline | baseline MAE | new wins | gain |
|---|---|---|---|---|---|---|
| 1 | 0.325776 | 0.325776 | hour_mean | 0.361394 | yes | 9.9% |
| 2 | 0.316958 | 0.316958 | hour_mean | 0.350377 | yes | 9.5% |
| 3 | 0.309198 | 0.309198 | hour_mean | 0.381117 | yes | 18.9% |
| 4 | 0.306632 | 0.306632 | hour_mean | 0.324651 | yes | 5.6% |
| 5 | 0.318354 | 0.318354 | hour_mean | 0.341119 | yes | 6.7% |
| 6 | 0.321707 | 0.321707 | hour_mean | 0.420771 | yes | 23.5% |
| 7 | 0.318695 | 0.318695 | hour_mean | 0.383047 | yes | 16.8% |
| 8 | 0.305321 | 0.305321 | hour_mean | 0.333432 | yes | 8.4% |
| 9 | 0.325210 | 0.325210 | rolling_mean | 0.371302 | yes | 12.4% |
| 10 | 0.317360 | 0.317360 | rolling_mean | 0.372581 | yes | 14.8% |
| 11 | 0.340195 | 0.340195 | rolling_mean | 0.378832 | yes | 10.2% |
| 12 | 0.343329 | 0.343383 | rolling_mean | 0.364190 | yes | 5.7% |

Folds 1 to 11 are identical. Only fold 12 moved, because the 16 changed rows are in it: 16 of 33,751 test
predictions changed, the largest by 0.0250 log units.

**PASS RULE (at least 9 of 12 folds and at least 4 of 6 from 2024-01): PASS.** The result is almost
unchanged, as expected. Predicting volatility says nothing about direction; it is not a trading signal by
itself.

### 1.5 Retraining (`train_final.py`)

- Both final models were retrained on the v2 dataset: 47,786 rows, 2018-07-09 01:00 to 2026-12-24 08:00.
- Checks inside the script: same rows and features as `data/dataset.csv` (Part 1), difference 0; same as
  `data/dataset_vol_v2.csv`, difference 0; models reloaded from disk give the same predictions, difference 0.
- In-sample only (this says nothing about the future): volatility MAE 0.3099, direction accuracy 0.5244.
- `models/models.json` was updated (calendar file `data/calendar_usd_v2.csv`, created 2026-12-24T23:40:06).
- The direction model file is byte-identical to the Part 8 one (it uses no calendar feature). The volatility
  model file changed.
- The Part 8 models are kept in `models/part8/`.

### 1.6 Parity test against the real terminal (`test_parity.py`, read-only)

The rule `TOLERANCE = 1e-9` was not changed. The test was run twice: once after retraining and once more
after the final code was finished and the EA had rewritten its live file.

| Comparison | Values compared | Largest difference | Rule | Result |
|---|---|---|---|---|
| LIVE A - the bot's code path on the raw candle file, 1,500-candle window | 6,200 (200 rows x 31 features) | 5.035e-14 (`sma_20_slope`) | below 1e-9 | PASS |
| LIVE B - candles from the real terminal + the EA's live calendar file | 6,200 | 5.035e-14 (`sma_20_slope`) | below 1e-9 | PASS |

- Predictions on LIVE A: volatility model difference 0, direction model difference 7.994e-15.
- LIVE B read 1,764 candles from MetaQuotes-Demo; the 1,756 that are also in `data/xauusd_h1.csv` are
  identical in open, high, low, close and tick volume.
- Live calendar file and offline v2 file both hold 4,693 HIGH-impact events.

**FEATURE PARITY: PASS.**

The two files will drift apart again as the EA adds future events, but only on candles later than the
training data; the bot always reads the live file, and the models were trained with the same kind of file.

---

## 2. Step B - the order sender

### 2.1 Where orders can be sent

Three functions in the whole project call `mt5.order_send` (two until 2026-12-29):

- `Bot.place_order(request, decision_id)` - opens a position (`bot.py:1751`)
- `Bot.close_position(position, decision_id, comment)` - closes one of our positions (`bot.py:1807`)
- `Bot.move_stop_to_breakeven(position)` - moves the stop loss of one of our positions to its entry price; opens and closes nothing (`bot.py:1911`, section 9)

Everything around the send is in helper functions that contain no send call: `_before_send` (gates, limits,
`order_check`), `_confirm` (reads the position back), `_after_send` (return codes, retries, records).

### 2.2 Gates - checked on every single call, including every retry

| # | Gate | If closed |
|---|---|---|
| 1 | account `trade_mode` is DEMO (read fresh from the terminal) | `REFUSED_NOT_DEMO`, logged, nothing sent |
| 2 | `DRY_RUN` is False (master switch in `bot.py`) | "DRY RUN - NOT SENT", logged, nothing sent |
| 3 | the `--live-demo` flag was given | same as gate 2 |
| 4 | server equals the server in `models.json` (MetaQuotes-Demo) | `REFUSED_WRONG_SERVER` |
| 5 | no file named `STOP` in the project folder - **for an entry only** | `REFUSED_STOP_FILE`, logged, no entry sent |

Gates 1 to 4 apply to entries and to exits. Gate 5 applies to entries only: an exit (closing a position that
carries our magic number) is not held back by the STOP file, because closing reduces risk. The log says so
when it happens: `STOP FILE PRESENT (...): it blocks new entries only. This EXIT is allowed`.

In a dry run `mt5.order_check` is still called, because it places nothing and tells us whether the request
would have been accepted.

### 2.3 Hard limits - constants with asserts

| Constant | Value | Meaning |
|---|---|---|
| `MAX_VOLUME` | 0.01 | a request with a larger volume is never sent |
| `MAX_OPEN_POSITIONS` | 1 | open positions with our magic number |
| `MAX_ORDERS_PER_DAY` | 12 | orders sent per server day; every send counts, also retries and exits. Once it is reached no new entry is sent; exits are still sent |
| `MAX_CLOSE_ATTEMPTS_PER_DAY` | 30 | close orders sent per server day: the runaway protection for exits |
| `DEVIATION_POINTS` | 30 | allowed slippage in a request |

- Asserts at import time stop the program if someone raises a constant above these values.
- Each limit is checked twice for the requests it applies to: once in `_before_send` (logged refusal) and again by an `assert` directly in
  front of the send call. The tests prove the asserts stop an order even when the first check is bypassed.
- `bot.py` refuses to start under `python -O`, because that would switch the asserts off.
- Both daily counts are stored in SQLite **before** the send, so a crash or restart cannot reset them.

### 2.4 The request

- An entry always carries its stop loss in the same request; an entry without a stop loss is refused
  (`REFUSED_NO_STOP_LOSS`).
- Filling mode: taken from the symbol (`filling_mode` 3 on XAUUSD here, the bot uses FOK).
- Deviation 30 points, magic number 86130081, a comment that starts with `goldbot` (entries add the
  candle's month, day and hour; exits say `goldbot time exit` or `goldbot weekend exit`).
- `mt5.order_check` runs before every send. If it does not accept the request: `CHECK_FAILED`, nothing sent.

### 2.5 Return codes

| Answer of the terminal | What the bot does |
|---|---|
| done (10009), placed (10008) | confirms with `positions_get`, stores the fill |
| partial fill (10010) | stores the **real** filled volume; no second order for the rest |
| requote (10004), price changed (10020) | at most 2 retries, each with a fresh tick and all gates checked again |
| rejected (10006), no money (10019), market closed (10018), trade disabled (10017), no answer | logs it, **no retry** |

After a send the bot reads the position back with `positions_get` and stores: intended price, filled price,
slippage in points, spread at the time, filled volume, position ticket, the stop loss the server shows. If
the terminal reported success but the position cannot be seen, the status is `UNCONFIRMED` and an error is
logged.

### 2.6 Closing

`close_position()` reads the position again from the terminal by its ticket. If it is no longer open:
`ALREADY_CLOSED`. If its magic number is not ours: `REFUSED_NOT_OURS`, nothing sent. A position you open by
hand is never touched by the bot.

### 2.7 Kept from Part 8, and what is persisted

Unchanged: one action per candle, 1,500-candle window, gap definition, equity definitions, risk rules in
`risk.py` (not edited). Start-of-day equity, peak equity and
the kill switch are stored in SQLite (`data/bot.db`, table `state`) and survive a restart - tested.

The existing `data/bot.db` from Part 8 was upgraded in place (new columns only, no row lost).

**The weekend rule (changed on 2026-12-25): no trade is held over the weekend.**

- `FRIDAY_CLOSE_HOUR = 23`: on a Friday the gold market on this server closes at 23:00 server time. Evidence
  from `data/xauusd_h1.csv`: on the 37 Fridays from 2026-04-10 to 2026-12-18 the last candle opens at 22:00
  on 34 and earlier on 3 (holidays). Before April 2026 the usual Friday close was 24:00 (356 of 395 Fridays).
- An entry is allowed only if its time exit (the close of its 4th candle) comes at least 1 hour before the
  Friday close. The last Friday entry is in server hour 18; its time exit is at 22:00. From hour 19 the bot
  logs `NO TRADE: would be held over the weekend`. In Part 9 the rule was "no entries from server hour 20".
- A position of ours that is still open on Friday at 22:00 server time is closed then, whatever its age
  (order comment `goldbot weekend exit`).

**Reconciliation with the terminal (added on 2026-12-25).** In every cycle, also the first after a start,
positions in MT5 with our magic number are the source of truth:

- A position that MT5 has and the database does not (the bot stopped after the order was accepted and before
  the fill was written) is adopted: open time, price, volume and stop loss are read from `positions_get` and
  `history_deals_get`, and a fill row is written with the note `adopted after restart`. Its exit is managed
  as usual. Log: `ADOPTED AFTER RESTART: position ...`.
- A trade that the database has and MT5 no longer has (stopped out while the bot was down) gets its exit
  recorded from the deal history, with the reason (`exit recorded from history: stop loss; ...`). No close
  order is sent. Log: `EXIT RECORDED FROM HISTORY: position ...`.
- If that exit happened today before the bot first looked at the account today, the start-of-day equity is
  corrected, so that the daily loss limit counts the loss.

### 2.8 Consequences of this design you should know

- **The STOP file and the 12-per-day limit block new entries only** (changed on 2026-12-25; in Part 9 they
  also blocked exits). A position of ours is still closed at its time exit. Exits have their own limit of 30
  close orders per server day; after that the position stays open with its stop loss on the server and must
  be closed by hand.
- **To stop everything, exits included,** close the `run_bot.bat` window or switch the Algo Trading button
  off. The STOP file does not do that.
- A Friday that closes early (a holiday) cannot be known from `FRIDAY_CLOSE_HOUR`. On such a day a position
  can still be held over the weekend, with its stop loss.
- From Monday to Thursday a trade opened in server hours 19 to 22 has its time exit at 23:00 or later, when
  the market is closed for the night. It is closed at the next opening (01:00).
- The volume limit applies to closes too. A position of ours above 0.01 lot (which the bot cannot create) is
  refused and left for a person to look at.
- If a new position shows no stop loss on the server, the bot logs an error. It does not close it by itself.
- At 0.01 lot (the minimum lot) a partial fill cannot really happen on this symbol. The partial-fill tests
  use a finer lot step on the fake terminal.

---

## 3. Step C - tests (`test_bot.py`, fake MT5 only)

**81 of 81 tests passed, 0 failed** (final run on 2026-12-28). One test was added on 2026-12-29 for the break-even option (group 9, section 9). Part 9 itself had 52 tests; the two fixes added 15 (groups 4 and 5 below); the third fix added 9 (group 6) and patterns, take profit and fixed stop added 3 (group 7) and hold time and ATR stop added 1 (group 8), see section 8.
No test was weakened. Five older assertions described behaviour that the fixes changed on purpose; they were changed to the new behaviour and are listed in the result files 11 and 12.

The fake terminal's send function is a trap: it raises unless a test has opened it on purpose, and it counts
every send that was not preceded by an `order_check` of the same request. Result of the run: trap sends 0,
sends without an `order_check` 0, the real MetaTrader5 package was never loaded (False).

### Group 1 - the 18 scenarios of Part 8 (all PASS)

terminal closed; not logged in; connection drops mid-cycle; account not demo; wrong symbol; market closed or
weekend; missing candles; stale calendar; duplicate candle; restart with a position open; restart after the
exit time; order rejected; requote; partial fill; slippage stored; spread too wide; daily limit reached;
kill switch.

Two of these tests had to be adapted to the new code, not weakened: they call the new `place_order()`
signature, and the partial-fill test uses a fake lot step of 0.001 because volume is now limited to 0.01.

### Group 2 - the sender, the list in the brief (all PASS)

| # | Test | Result |
|---|---|---|
| 1 | gate closed: DRY_RUN is True | PASS |
| 2 | gate closed: --live-demo flag not given | PASS |
| 3 | gate closed: server is not the models' server | PASS |
| 4 | gate closed: not demo (real, contest, unreadable) | PASS |
| 5 | gate closed for entries: STOP file (cycle, `place_order`, between retries, in the middle of a cycle) | PASS |
| 6 | volume above 0.01 refused | PASS |
| 7 | second position refused | PASS |
| 8 | 12-per-day limit for entries (exits count, retries, restart, next day) | PASS |
| 9 | requote then success | PASS |
| 10 | requote three times | PASS |
| 11 | partial fill (entry and exit) | PASS |
| 12 | reject, no money, market closed, trade disabled: no retry | PASS |
| 13 | close only our own magic number | PASS |
| 14 | restart with an open position | PASS |
| 15 | restart after the exit time | PASS |
| 16 | code scan: the send call is in exactly three functions | PASS |

### Group 3 - extra checks (18, all PASS)

normal dry-run cycle; live-demo round trip through cycles and what is stored; `order_check` refuses; entry
without a proper stop loss or a malformed request; confirmation with `positions_get`; start-of-day and peak
equity survive a restart; hard-limit constants and asserts; a Part 8 database is upgraded with nothing lost;
algo trading off / wrong server / terminal offline; blocked hour and Friday rule; broker stops level and
minimum lot; candle history not updated yet; clock mismatch and late start; positions of others ignored;
a failed close is tried again; `smoke_test_demo.py` logic on the fake; `review_demo.py` logic on the fake;
the real MetaTrader5 package was never loaded.

### Group 4 - the STOP fix (8, all PASS)

STOP present with an open position past its exit time: closed, no new entry; the same after a restart;
12-per-day limit reached with an open position: the exit still happens, no new entry; close attempts limit
(30 per server day, retries count, a restart does not reset it); the four other gates still block an exit;
only a real close of our own position passes the STOP file and the 12; an exit while STOP is present is
logged before and after the send; a STOP file during the smoke test's wait no longer leaves its position open.

### Group 5 - the weekend rule and the reconciliation (7, all PASS)

Friday entry whose exit would be too late: skipped with the reason, and the earlier Friday entry allowed;
open position in the last hour before the Friday close: closed; crash after the order was accepted: position
adopted on restart, exit at the right time; other adoption cases; stopped out while the bot was down: exit
recorded from history, no second close sent, equity state; other exits recorded from history; `run_bot.bat`
starts the bot also when a STOP file exists (the file is read by the test, not run).

### Code scan - every line that contains `order_send`

In the project's code files (`*.py`, `*.bat`, `mql5/*.mq5`):

```
CALL     bot.py:1751:      result = self.mt5.order_send(current)        in Bot.place_order
CALL     bot.py:1807:      result = self.mt5.order_send(current)        in Bot.close_position
CALL     bot.py:1911:      result = self.mt5.order_send(request)        in Bot.move_stop_to_breakeven
no call  test_bot.py:87:   SEND = "order_send"       (a text constant used by the scan)
no call  test_bot.py:277:  def order_send(self, request):               (the FAKE terminal's function)
```

`smoke_test_demo.py`, `review_demo.py`, `run_bot.bat` and the three `.mq5` files contain no `order_send`.
The words also appear as plain text in `REPORT_PART8.md` and two older files in `results/`.

### Do the tests really bite? (mutation check)

I broke the sender on purpose, 17 different ways, in a copy held in memory (the file on disk was never
changed), and ran the tests against each broken copy: removed each of the five gates, the volume limit, the
daily limit, the position limit, the stop-loss requirement, the magic-number check, the retry limit, the
`order_check` call, and so on. **All 17 broken versions were caught by at least one failing test.**

After the two fixes the check was repeated with 78 broken versions: the 17 above, 35 for the STOP fix (for example: STOP
blocks exits again, the 30 limit removed or off by one, an exit skips the demo gate) and 26 for the weekend rule and
the reconciliation. **All 78 were caught.**

### Other runs

- `test_risk.py`: 28 of 28 passed (`risk.py` unchanged).
- `python bot.py --once` (dry run, no `--live-demo`): started in DRY_RUN mode, logged the NO PROVEN EDGE
  warning, and skipped with "algo trading is switched off in the terminal". 0 orders sent.

---

## 4. Step D - files for you to run by hand

I wrote these files and did **not** run them. Their logic was exercised only inside `test_bot.py`, against
the fake terminal.

| File | What it does |
|---|---|
| `smoke_test_demo.py` | Checks demo account, server, Algo Trading button, STOP file, market open, spread. Asks you to type YES. Opens 0.01 lot XAUUSD with a stop loss 10 USD away, waits 10 seconds, closes it, prints fill prices, slippage, spread and the cost of the round trip, and confirms 0 open positions. It uses the bot's own `place_order()` and `close_position()`, its own magic number, and its own files `data/smoke_test.db` and `logs/smoke_test.log`. |
| `run_bot.bat` | Activates the venv and runs `python bot.py --live-demo`; restarts it 30 seconds after it exits. It starts the bot also when a STOP file exists (changed on 2026-12-25; before, it waited): the bot itself then opens nothing new and only closes a position of its own. |
| `review_demo.py` | Read-only (Phase 14). Reads `data/bot.db` and the account history: decisions per skip reason, trades, win rate, P&L, slippage and spread actually paid vs the backtest assumptions, and trade by trade what the backtest engine would have done on the same candles. States the number of trades and that under about 100 trades the result says very little. Writes `data/review_demo_trades.csv`. |

---

## 5. What was changed

Changed files (hash check against the list taken before Part 9, 86 files): `bot.py`, `test_bot.py`,
`test_parity.py`, `train_final.py`, `calendar_check.py`, `models/models.json`,
`models/vol_gradient_boosting.joblib`, `data/bot.db` (upgraded, plus one dry-run cycle), `logs/bot.log`
(appended). Nothing is missing.

New files: `data/calendar_usd_v2.csv`, `data/dataset_vol_v2.csv`, `data/oos_vol_predictions_v2.csv`,
`make_calendar_v2.py`, `walk_forward_v2.py`, `models/part8/` (3 files), `smoke_test_demo.py`, `run_bot.bat`,
`review_demo.py`, `REPORT_PART9.md`, `results/10_part9_result.md`.

Not changed: every earlier report, every original data file (`data/xauusd_h1.csv`, `data/calendar_usd.csv`,
the datasets of Parts 1 to 7), `risk.py`, `features.py`, `volatility.py`, the EA.

`calendar_check.py` was edited so that it can read a calendar file given by path; its results on the old
file are identical.

In the terminal I changed nothing in Part 9. The Algo Trading button is **off**.

Changed after Part 9, on 2026-12-25: `bot.py`, `test_bot.py`, `run_bot.bat` and this report; new files
`results/11_part9_stop_fix_result.md`, `results/12_weekend_and_adoption_fix_result.md` and
`results/13_run_bot_and_report_update.md`. The next time the bot opens `data/bot.db` it adds one column
(`fills.note`); no row is changed.

---

## 6. What I did not do, and what is not proven

- I sent no order and did not run `smoke_test_demo.py`, `run_bot.bat`, `bot.py --live-demo` or
  `review_demo.py`.
- **The sender has never talked to the real terminal.** It is tested only against a fake one. Real fills,
  real requotes and the real filling mode are seen for the first time in your smoke test. That is what the
  smoke test is for.
- The code added on 2026-12-25 (weekend exit, adoption, exits recorded from history) has also only run
  against the fake terminal. How the real terminal answers `history_deals_get` for one position will first be
  seen in the demo run.
- I could not confirm when the broker opens gold again after Christmas.
- The direction model has no proven edge. The volatility model passed its walk-forward rule; that is not a
  trading signal by itself.

---

## 7. Run guide

Read this once completely before you start. Everything here is on the **demo** account only.

### 7.1 Before the first run (once)

1. **Wait until the market is open.** Gold is closed now for Christmas; it should open again on Monday
   28 December, about 04:00 PC time (not confirmed). In the terminal the XAUUSD price must be moving.
2. **Open the MetaTrader 5 terminal**, logged in to the demo account. The XAUUSD H4 chart with
   `ExportCalendarEA` must be open - the bot needs the calendar file it writes.
3. **`bot.py`, line 104:** `DRY_RUN = False` (already done on 2026-12-28). Before that date this step read: change `DRY_RUN = True` to `DRY_RUN = False` and save. Until you do this,
   every command below is only a rehearsal and sends nothing.
4. **Switch on the "Algo Trading" button** in the terminal toolbar (it must be green).
5. Make sure there is **no file named `STOP`** in `D:\Projects\gold-bot`.

### 7.2 First: the smoke test

Open a Command Prompt and type:

```
cd /d D:\Projects\gold-bot
.venv\Scripts\activate
python smoke_test_demo.py
```

What you should see:

- `Account: DEMO, server MetaQuotes-Demo, equity ...`
- a plan: `BUY 0.01 lot XAUUSD at about ... with a stop loss at ...`
- a question. Type `YES` (capital letters) and press Enter. Anything else: nothing is sent.
- `OPENED: 0.01 lot, position ...` with intended price, fill price, slippage, spread, and
  `stop loss on the server: ... OK`
- `Waiting 10 seconds ...`
- `CLOSED: 0.01 lot` with prices and slippage
- `RESULT OF THE ROUND TRIP (account history): ...` - a small loss is normal: that is the spread.
  At 0.01 lot one point is 0.01 USD, so the typical spread of 15 points costs about 0.15 USD.
- `CONFIRMED: 0 open positions of this smoke test.`

If it prints `STOP: ...`, nothing was sent; read the reason (market closed, wide spread, Algo Trading off,
STOP file, not demo). If it prints `DRY_RUN is True ... REHEARSAL`, step 3 above was not done.
If it prints `A SMOKE-TEST POSITION IS STILL OPEN`, close it by hand: Trade tab, right-click the XAUUSD
position, "Close Position".

**Do not start the bot until the smoke test has ended with "CONFIRMED: 0 open positions".** If anything looks
different from the list above, stop and share the output and `logs/smoke_test.log`.

### 7.3 Then: the bot

Double-click `run_bot.bat`, or type in the same Command Prompt:

```
run_bot.bat
```

What you should see:

- `Starting: python bot.py --live-demo`
- `Gold bot starting. Mode: LIVE_DEMO (DRY_RUN=False, --live-demo=True)`
- `LIVE DEMO: orders WILL be sent, to a DEMO account only. Hard limits: 0.01 lot, 1 open position, 12 orders per server day (then no new entry; exits go on, at most 30 close attempts per server day). To stop NEW ENTRIES: create a file named STOP in ...`
- the NO PROVEN EDGE warning
- then one line per hour, a few seconds after each H1 candle closes: `SKIP`, `NO_TRADE`, `HOLD`,
  `OPEN_LONG`, `OPEN_SHORT` or `CLOSE`, with the reason, and `Next attempt in ... s.`

If the first line says `Mode: DRY_RUN`, step 3 was not done. Many hours with `SKIP` or `NO_TRADE` are normal
(blocked hours 23, 0, 1; Friday from server hour 19; spread too wide; daily limit; a position already open).
A position is held for 4 candles and then closed by the bot, unless its stop loss is hit first. On Friday at
22:00 server time the bot closes any position it still has, so that nothing is held over the weekend.

Leave the window open. The PC must stay on and must not go to sleep; the terminal must stay open.

### 7.4 How to stop the bot

*Changed on 2026-12-25: the STOP file and the 12-orders-per-day limit block NEW ENTRIES only; an exit is
always allowed. `run_bot.bat` starts the bot also when a STOP file exists. In Part 9 the STOP file stopped
everything and `run_bot.bat` waited. Details: `results/11_part9_stop_fix_result.md`,
`results/12_weekend_and_adoption_fix_result.md`, `results/13_run_bot_and_report_update.md`.*

There are two ways to stop, and they do different things.

**To stop everything, exits included: close the `run_bot.bat` window, or switch the Algo Trading button off
in the terminal (way 2 below).** The STOP file does not do that: it stops new entries only, and a close that
fails is still tried again.

**1. The STOP file - "open nothing new, but finish the open trade"**

- Create an empty file named `STOP` (no extension) in `D:\Projects\gold-bot`. In a Command Prompt:
  `type nul > D:\Projects\gold-bot\STOP`. Leave the `run_bot.bat` window open.
- From then on the bot opens **no new position**. Both the cycle and `place_order()` refuse.
- A position the bot has already opened is **still closed by the bot at its normal time exit** (after its
  4th candle). Closing reduces risk, so the STOP file does not hold it back. The STOP file does not close
  the position at once; before the time exit the position is protected by its stop loss on the server, as
  always.
- An exit still needs the other four gates: demo account, `DRY_RUN = False`, `--live-demo`, the right
  server. The terminal must be open and connected and the Algo Trading button green.
- What you see while the file exists:
  - no position open: `SKIP: STOP file found (...): no new entry is opened while the file exists.`
  - a position open: every hour `HOLD: ... | STOP file present: no new entry, but an exit is still allowed`
  - at the time exit: `STOP FILE PRESENT (...): it blocks new entries only. This EXIT is allowed, because
    closing reduces risk`, then `FILLED: CLOSE ...`, then
    `THIS EXIT WAS SENT WHILE THE STOP FILE IS PRESENT (...)`.
- To go on, delete the file: `del D:\Projects\gold-bot\STOP`. No restart is needed: the bot notices
  at its next attempt. That is within 5 minutes while the window shows `SKIP: STOP file found`; after an
  exit or a `HOLD` it is a few seconds after the next full hour. A new trade is decided on the next closed
  candle.
- **After a crash or a PC restart, start `run_bot.bat` again, also when the STOP file exists.** It prints
  `A file named STOP exists in this folder: the bot starts, but it opens nothing new.` and starts the bot.
  Started while the file exists, the bot closes a position whose exit time has passed and opens nothing new.
  Run only one copy of the bot: one `run_bot.bat` window, and no `python bot.py --live-demo` beside it.

**2. Closing the window - "the bot does nothing at all"**

- Close the window of `run_bot.bat` (or press Ctrl+C and answer Y). Nothing is sent any more: no entry and
  **no exit**.
- Switching the Algo Trading button off in the terminal has the same effect while it is off: the bot skips
  every cycle, entries and exits.
- **This does not close an open position.** The position keeps its stop loss on the server. Look at the
  Trade tab of the terminal and close it by hand if you want it closed.

**The daily limits**

- After 12 orders sent on one server day (entries, exits and retries all count) the bot opens no new
  position until the next server day: `REFUSED_DAILY_ORDER_LIMIT`. An exit is still sent; the log then says
  `DAILY ORDER LIMIT REACHED (...): it blocks new entries only. This EXIT is allowed`.
- Exits have their own hard limit against a runaway loop: at most 30 close orders per server day. If the
  log shows `REFUSED_DAILY_CLOSE_LIMIT`, the bot has tried 30 times to close a position and failed. The
  position is still open with its stop loss: look at the terminal and close it by hand.

### 7.5 What to check each day

1. The `run_bot.bat` window is still open and the last line is less than about an hour old.
2. `logs\bot.log`: search for `ERROR`, `REFUSED`, `REJECTED`, `UNCONFIRMED`, `NOT CONFIRMED`, `NO STOP LOSS`,
   `kill switch`. Any of these: share the lines. Meanwhile, to stop new trades create the STOP file; to
   stop everything, exits included, close the window or switch Algo Trading off (7.4).
   `ADOPTED AFTER RESTART` and `EXIT RECORDED FROM HISTORY` are warnings, not errors: the bot found a
   position, or the end of one, that its database had missed. Share these lines too.
3. Terminal, Trade tab: at most **one** XAUUSD position of 0.01 lot, and it **has a stop loss**. Anything else:
   close the window (that stops everything), then look.
4. The terminal is connected, the Algo Trading button is green, the XAUUSD H4 chart with `ExportCalendarEA` is
   still open (if the calendar file gets old the bot skips with "stale calendar").
5. Normally not more than 12 orders in one day (History tab). At 12 the bot opens nothing new; exits are
   still sent, at most 30 close orders in one day.
6. Equity. The bot stops opening trades for the day after a 2% daily loss, and for good once equity is 10%
   below its peak (kill switch). At 0.01 lot these limits are very far away; if one triggers, something is
   wrong - stop and report.
7. If the PC restarted, start `run_bot.bat` again, also when a STOP file exists. The bot finds its open
   position and its stored equity values by itself. A position whose fill it could not write down before the
   restart is adopted, and an exit that happened while it was down is recorded from the account history.
8. Friday: the last entry is in server hour 18, and at 22:00 server time the bot closes any position it still
   has. In winter that is 01:00 on Saturday on your PC. Over the weekend the Trade tab should show no XAUUSD
   position of the bot. If it shows one (for example after an early holiday close), it has its stop loss;
   close it by hand if you do not want to hold it.

### 7.6 After some days: the review

```
cd /d D:\Projects\gold-bot
.venv\Scripts\activate
python review_demo.py
```

It only reads. It prints the decisions per reason, the trades, win rate, P&L, the slippage and spread
actually paid against the backtest assumptions (15 points spread, 3 points slippage per side), and a
trade-by-trade comparison with the backtest engine, saved in `data\review_demo_trades.csv`.

**It states the number of trades. Under about 100 trades the win rate and the P&L say very little** - with
one position at a time and 4-candle holds that is many weeks. What a short demo run can show is whether the
machinery works and what trading really costs. It cannot show that the strategy makes money, and the
direction model has no proven edge.

### 7.7 To go back to a dry run

Change line 104 of `bot.py` back to `DRY_RUN = True`. Then nothing can be sent, whatever command is used.

---

## 8. Update of 2026-12-28: third fix, patterns, take profit, live demo run

Details: `results/15_third_fix_news_and_patterns.md` and `results/16_terminal_50pip_ideas_and_news.md`.

### 8.1 Third fix

- An exit is never held back by the candle key, by unreadable candles, by a failed reconciliation or by a PC
  clock that runs behind. In those cases only new entries are blocked.
- An open trade in the database that MT5 cannot explain blocks new entries.
- No answer from the terminal gives the status `NO_ANSWER` (before: `REJECTED`). `test_p12` now expects `NO_ANSWER`.
- Only one live copy of the bot can run (`data/bot.lock`). The nightly break is server hours 23 and 0.
- Group 6 of the tests (9 tests, `test_h01` to `test_h09`).

### 8.2 New options

- `--strategy NAME`: `model` (default) or one of 12 pattern names of `patterns.py`. A pattern gives the direction only.
- `--tp-r X`: take profit at X stop distances, in the entry order (default 2.0). `--sl-usd X`: fixed stop distance (default 0 = volatility model).
- A wrong-side take profit is refused (`REFUSED_BAD_TAKE_PROFIT`). A close never carries a stop loss or take profit.
- `--hold-candles N`: time exit after N closed H1 candles (default 4). 0 = no time exit: the trade ends at its take profit, its stop loss or the weekend exit; it needs a take profit, and then there is no entry on a Friday.
- `--sl-atr X`: stop distance = X times ATR(14) of the closed H1 candles (default 0 = not used; not together with `--sl-usd`).
- Group 7 of the tests (3 tests, `test_i01` to `test_i03`) and group 8 (1 test, `test_j01`).
- `run_bot.bat` is unchanged. `run_bot_strategy.bat NAME` and `run_bot_custom.bat` (used by the dashboard's Start button) pass options.

### 8.3 Tests and mutation check

**81 of 81 tests passed** on the final code with `DRY_RUN = False` on disk; the send trap counted 0 real sends and
the MetaTrader5 package was not loaded by the tests. Mutation check on the final code: NOT FINISHED. A run on the final code of 2026-12-29 (175 broken versions, 26 of them for the break-even and profit-lock move) was started on 2026-12-29 and takes several hours; its result is not known at the time of writing. Two earlier runs were stopped when the code changed: 36 of 149 and 42 of 170 had finished, all of them caught

### 8.4 What was run on the demo account

On the owner's instruction: Algo Trading on, the smoke test (round trip -0.43 USD), the bot in LIVE_DEMO mode, and a
take profit added by hand to the first trade, which was opened before `--tp-r` existed.

### 8.5 The dashboard

`python dashboard.py`, then `http://127.0.0.1:8765`. It reads only; it contains no send call. Its Start button
opens `run_bot_custom.bat`; Stop closes the bot's window; Pause creates the STOP file.

### 8.6 Still true

The direction model and all 12 patterns have no proven edge after costs. No profit is promised.

## 9. Update of 2026-12-29: break-even option, manual close, dashboard fixes

### 9.1 Break-even (`--breakeven-r X`, default 0 = off)

- Once a trade is ahead by X times its risk (entry to stop loss), the bot moves the stop loss to the entry price.
- This is the third function that calls `mt5.order_send`: `Bot.move_stop_to_breakeven` (`bot.py:1911`).
  It opens nothing and closes nothing. The request is a stop-loss change of a position with our magic number;
  the take profit is sent unchanged.
- It can only reduce the risk: the new stop must be better than the present one, and the price must be beyond it
  by more than the server's minimum distance. A stop that is already at or beyond the entry is never touched.
- Gates: demo account, `DRY_RUN` False, `--live-demo`, the server of the models, `order_check` first, and the
  answer is confirmed by reading the position again. Hard limit: 5 stop changes per server day
  (`MAX_STOP_MOVES_PER_DAY`), counted in SQLite; they also count towards the 12 orders of the day.
- Like an exit, it is not blocked by the STOP file.
- The bot looks at its open position every 30 seconds between two candles (only when the option is on).
- `--lock-r Y` (default 0): the stop is moved to the entry price plus Y times the risk instead of exactly the
  entry, so a part of the profit is kept. Y must be 0 or smaller than X. Same function, same gates, same limit.
- When the bot runs in a loop it asks Windows not to go to sleep (`keep_pc_awake`). Closing the lid or
  pressing the sleep button still stops it.
- Not proven to improve results. Back-test of 2026-12-29 (`experiment_manage.py`, `results/18`): no break-even,
  profit-lock or trailing rule was better than the fixed stop on both the development and the hold-out years.

### 9.2 Tests

- **81 of 81 passed, 0 failed** (one new test, group 9, with 11 parts). Send trap: 0. MetaTrader5 not loaded.
- The code scan now expects exactly three call sites: `bot.py:1751`, `bot.py:1807`, `bot.py:1911`.
- The fake MT5 learned the stop-loss change request (action 6). No existing test was weakened.
- Checked on the real terminal in dry-run mode: `order_check` accepted the request (retcode 0); nothing was sent.
- Mutation check: NOT FINISHED. A run on the final code of 2026-12-29 (175 broken versions, 26 of them for the break-even and profit-lock move) was started on 2026-12-29 and takes several hours; its result is not known at the time of writing. Two earlier runs were stopped when the code changed: 36 of 149 and 42 of 170 had finished, all of them caught

### 9.4 Manual entry (`manual_trade.py`, BUY / SELL buttons of the dashboard)

- A person chooses the direction; the script opens one 0.01-lot trade. It contains no send call: it calls
  `Bot.place_order`, so every gate and hard limit of an entry applies (demo account, `DRY_RUN` False, STOP file,
  one open position, 12 orders per server day, stop loss in the same request, `order_check` first). It also
  refuses when the kill switch is on, when the daily loss limit would be passed, and near the Friday close.
- Stop loss: `--sl-atr` x ATR(14) of the closed H1 candles, or a distance in USD (`--sl-usd`, a level setup).
  Take profit: `--tp-r` x the stop, or `--tp-usd`.
- The trade carries the bot's magic number and is stored with the strategy name "manual", so the running bot
  manages it: time exit, weekend exit, break-even / profit lock.
- `--dry` (the "Check only" box) asks the terminal with `order_check` and sends nothing. This is the only
  path that was run so far; no manual order has been sent.
- The number of call sites of `mt5.order_send` is unchanged: three, all in `bot.py`. 81 of 81 tests pass.

### 9.3 Manual close (`close_now.py`)

- Closes the bot's own open position at the market. It contains no send call: it calls `Bot.close_position`,
  so all gates and limits apply. `--dry` only asks the terminal.
- The dashboard's "Close position now" button starts this script after a confirmation dialog.
- Tested in dry mode only (the terminal accepted the request). No real close was sent by the tests.

### 9.4 Other changes

- `run_bot_custom.bat` passes `--breakeven-r` like the other options. The dashboard starts the bot through a
  helper that ends at once, so stopping or restarting the dashboard no longer stops the bot.
- Dashboard: see `results/17_test_report_fixes.md`.

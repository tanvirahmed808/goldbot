# REPORT PART 8 - The trading bot in DRY-RUN mode (Phase 13a)

Date: 2026-12-24. Project: `D:\Projects\gold-bot`. Server: **MetaQuotes-Demo** (demo account).

**No order was sent in this part.** The MT5 function `order_send` is not called anywhere in the project. The bot only calls `mt5.order_check`, which asks the terminal whether a request would be accepted and places nothing.

**The direction model has no proven edge.** It is used only so that the bot has a signal with which to exercise the machinery. Nothing in this report is a reason to trade.

## 1. Summary

| Item | Result |
|---|---|
| Server | MetaQuotes-Demo, demo account (trade_mode 0), same server as the data: nothing was re-pulled |
| Final models | Gradient boosting for the 4-candle range (31 features) and logistic regression for direction (27 features), trained on 47,786 rows to 2026-12-24 08:00 |
| Calendar EA | `ExportCalendarEA` compiled with 0 errors and 0 warnings, attached to its own XAUUSD H4 chart, rewrites the calendar file every 60 minutes |
| Scenario tests | **28 of 28 passed, 0 failed** (18 from the brief, 10 extra), all with a fake MT5 object |
| Feature parity | Code path (the bot's functions on the training candles): **PASS**, largest difference 5.0e-14 over 200 candles x 31 features. Real terminal + live calendar file: **FAIL by the fixed rule**, in 2 calendar features on 16 of the 200 candles; the 27 price features agree to 5.0e-14 there too. Cause found: the offline calendar file ends at its export time and lacks one event. The live path is right; the last 16 training rows are slightly wrong (section 6.1) |
| `order_send` in the project | 8 lines in 3 files, none of them a call: 2 comment lines in `bot.py`, 5 lines in `test_bot.py` (the trap of the fake MT5 and its description), 1 line in an earlier status note |
| `python bot.py --once` | Candle 2026-12-24 19:00: **OPEN_LONG, 0.01 lot at 3632.32, stop loss 3618.70; `order_check` retcode 0; NOT sent (dry run)**. A second run on the same candle did nothing (duplicate candle). An earlier run with Algo Trading off was refused by the health check |
| Earlier files | 71 files existed before Part 8; 0 changed (SHA-256) |

## 2. Step 0 - server check

`server_check.py` (read-only) printed (this is its second run, a few minutes after the first):

```
Server:                 MetaQuotes-Demo
Account currency:       USD
Leverage:               1:100
trade_mode:             0 (DEMO)
Terminal connected:     True
Terminal algo trading:  False
XAUUSD: visible True, trade_mode 4 (4 = full access), spread 15 points, stops level 0, volume min 0.01, step 0.01
Newest closed H1 candle (server time): 2026-12-24 16:00:00
Last tick (server time):               2026-12-24 17:42:31

Server in data/source.txt: MetaQuotes-Demo
Same server as the data: no re-pull needed.
```

The server is the one in `data/source.txt`, so the history, broker information and calendar were not pulled again and the Part 5 walk-forward was not rerun.

One thing seen here mattered for the bot: the first history call returned old candles (newest closed candle 13:00 while ticks were arriving at 17:39); a second call a few seconds later returned the right candle. The bot's fresh-data check retries for this case (extra test 7 below).

## 3. Step 1 - final models (`train_final.py`)

| | Volatility model | Direction model |
|---|---|---|
| File | `models/vol_gradient_boosting.joblib` | `models/direction_logistic.joblib` |
| Type | `HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, random_state=42)` (Part 5 settings) | `Pipeline(StandardScaler, LogisticRegression(max_iter=1000))` (Part 1 settings) |
| Predicts | log(range of candles t+1..t+4 / close[t]) | P(close[t+4] > close[t]) |
| Features | 31 (27 price/time + 4 calendar) | 27 |
| Evidence | Part 5: beat the best naive baseline in 12 of 12 folds | **None. No proven edge.** |

Both were trained on all 47,786 usable rows, from 2018-07-09 01:00 to 2026-12-24 08:00. Before training, the rebuilt dataset was compared with `data/dataset.csv` from Part 1: same rows, same feature names and order, largest feature difference 0, same target. After saving, both models were loaded again and gave identical predictions on the last 200 rows (largest difference 0).

`models/models.json` records the training end time, both feature lists in order, the server name, the symbol, the library versions (Python 3.13.17, scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2, joblib 1.6.0), the typical spread (15 points) and the SHA-256 of the two training files. It contains this sentence, which the bot also writes into its log at every start:

> The direction model has NO PROVEN EDGE (Parts 1-4: no better than a coin flip after costs). It is used only so that the bot has a signal to exercise the machinery. It is not a reason to trade.

In-sample the direction model predicts "up" for 75% of the candles, so it behaves mostly like "always long".

## 4. Step 2 - the calendar Expert Advisor (`mql5/ExportCalendarEA.mq5`)

The EA only reads the economic calendar. Five seconds after it is attached, and then every 60 minutes, it writes the USD calendar from 2018-01-01 to 14 days ahead into `MQL5\Files\calendar_usd_live.csv`, with the same columns as the Part 4 export. It writes a temporary file first and moves it into place in one step; if an export fails, the old file stays and the EA tries again after 60 seconds.

Compile log (last line): `Result: 0 errors, 0 warnings, 1683 ms elapsed, cpu='X64 Regular'`

A search of the EA's code for `OrderSend`, `OrderCheck`, `CTrade`, `Position...`, `History...`, `#include`, `#import` and `WebRequest` found nothing. It contains no trading functions.

**Attaching it.** The brief said to stop here and wait. After the stop the user asked "can you do the necessary actions?", so the EA was attached by Claude through the terminal's own Navigator command "Attach to Chart":

1. The Navigator panel was closed; it was opened again (View > Navigator).
2. A helper script, `mql5/OpenCalendarChart.mq5` (one `ChartOpen` call, no trading functions, compiled with 0 errors and 0 warnings), opened a new XAUUSD H4 chart, so that the user's own XAUUSD H1 chart was not touched.
3. `ExportCalendarEA` was attached to that new chart. The dialog was confirmed with OK; its "Allow Algo Trading" box was unticked and was left unticked.

One mistake on the way, already undone: a first attempt to open the chart through the File > New Chart menu used a menu number that turned out to belong to USDDKK, so a USDDKK H1 chart opened. It was closed again immediately. The terminal window was also restored from its minimised state.

Result, from the terminal's Experts log (PC time, which is server time + 3 hours):

```
22:02:12.498  OpenCalendarChart (XAUUSD,H1)	OpenCalendarChart: opened XAUUSD H4 chart, id 134959869131406
22:02:45.918  ExportCalendarEA (XAUUSD,H4)	ExportCalendarEA started: read-only calendar export, no trading functions.
22:02:55.198  ExportCalendarEA (XAUUSD,H4)	ExportCalendarEA: 33352 rows (74 in the future) written to MQL5\Files\calendar_usd_live.csv at server time 2026.12.24 19:02:51
```

Check of the file it wrote: 33,352 rows from 2018-01-01 to 2027-01-07, the same columns as the Part 4 file. The 33,272 rows up to the end of the Part 4 file are identical to it in time, event id and importance. 74 rows were in the future, 7 of them HIGH. No temporary file was left behind. The 60-minute rewrite was seen once: the file was written at 22:02:55 and again at 23:02:56 (PC time).

## 5. Step 3 - what `bot.py` does

### Fixed settings

| Setting | Value |
|---|---|
| `DRY_RUN` | `True` by default |
| Lot cap | 0.01 (lot = min(position size from the risk rule, 0.01)) |
| Magic number | 86130081 |
| Risk per trade | 0.5% of equity (Part 7, unchanged) |
| Stop distance | 1.0 x predicted 4-candle range, at least 3 x spread (Part 7, unchanged) |
| Daily loss limit | 2% of the equity at the start of the server day. **Fix 2:** a trade opens only if today's loss so far plus the new trade's risk stays within the 2% |
| Kill switch | **Fix 1:** 10% below the highest equity seen (peak), not below the starting equity. Stored in SQLite, never resets by itself |
| Open positions | 1 at most |
| Blocked hours | server hours 23, 0, 1 (Part 7, unchanged) |
| Exit | at the close of the 4th candle after entry; stop loss on the server from the moment of entry; no take profit |
| Direction rule | long if P(up) > 0.5, else short (the rule simulated in Part 7). No proven edge |
| Spread limit | current spread at most 3 x typical spread (3 x 15 = 45 points) |
| Fresh candle | the newest closed candle must be the expected one and under 90 minutes old (so the bot acts only in the first 30 minutes after a candle closes) |
| Fresh calendar | file under 3 hours old and containing future events |
| Requote retries | 2 at most |

The risk functions of `risk.py` are used as they are (`can_open_trade`, `stop_distance`, `explain_position_size`); `risk.py` itself was not changed. The two fixes are two small functions in `bot.py` (`update_peak_and_kill`, `daily_limit_allows`); for fix 1 the peak equity is passed to `risk.py` in the place of the starting equity.

### One cycle

1. **Health.** MT5 reachable, logged in, terminal connected, account is demo, server equals the server in `models.json`, symbol exists and is fully tradable, algo trading allowed. Any failure: no trading, the reason is logged and stored, and the loop retries with backoff (5, 10, 20, ... up to 300 seconds).
2. **Clock.** Server time is computed from the PC clock (UTC+2 in winter, UTC+3 in European summer time) and cross-checked with the time of the last tick. More than 60 seconds of disagreement: skip with "clock mismatch".
3. **Reconcile.** Positions in MT5 with the magic number are read. They are the source of truth; the bot keeps no position memory of its own.
4. **Fresh data.** Closed candles are read (1,500 of them). The newest must be the expected one, under 90 minutes old, with no unexpected gap in the last 250 candles; the last tick must be under 5 minutes old. If ticks arrive but the candle is old, the history call is repeated up to 3 times, 2 seconds apart. Otherwise: skip with the reason "stale data".
5. **One decision per candle.** The candle time is a UNIQUE key in the `decisions` table and is reserved before anything is done. A restart, or a second copy of the bot, cannot decide twice on one candle.
6. **Position open.** The closed candles since the entry are counted. From 4 on, the position is closed, also if the bot was down when that time passed. A close that fails gives the candle key back, so that it is tried again on the next attempt.
7. **No position.** The calendar file is checked, the features are built with the same functions as the offline pipeline (`features.build_features`, `experiment3.calendar_features`), both models predict, then the rules are applied in this order: kill switch, daily limit, blocked hour, weekend rule, spread, stop distance against the broker's stops level, position size, lot cap, daily limit including this trade's risk.
8. **`place_order()`.** The only function from which an order could ever be sent.

### `place_order()` and the three gates

`place_order()` re-checks three things itself, whatever its caller did: the account is a demo account, `DRY_RUN` is False, and the `--live-demo` command-line flag was given. In this part it runs `mt5.order_check`, stores and logs the full request, and stops.

There is a fourth barrier that was added on purpose: even with all three gates open the function has nothing to send with. The bot object has a `sender` that is always `None`, and `bot.py` contains no send call. With `DRY_RUN = False` and `--live-demo` the log says "sending orders is not built in this part" (extra test 2).

The handling of a real answer is written and tested, with a simulated sender that exists only in `test_bot.py`:

| Answer | Handling | Test |
|---|---|---|
| Rejected | logged, not retried; the candle is used up | 12 |
| Requote or price changed | at most 2 retries, each at a fresh price, the stop keeps its distance; then give up | 13 |
| Partial fill | the real filled volume is stored; no second order for the rest | 14 |
| Slippage | the intended price and the filled price are both stored, plus the difference in points | 15 |

### Logging

`logs/bot.log` (text) and `data/bot.db` (SQLite) with four tables: `decisions` (one row for every attempt, including skips with their reason), `orders` (every request, the `order_check` answer, and whether it was sent: always 0 in this part), `fills`, and `state` (peak equity, kill switch, start-of-day equity).

### Decisions I made that the brief did not spell out - please review

1. **What "unexpected gap" means.** In the 8.5 years of history, 2,194 of the 2,201 gaps run across a server midnight (daily break, weekend, holiday). The other 7 are holes inside a day. So the bot treats missing candles inside one server day as unexpected, and checks the last 250 candles (the longest feature window is 200).
2. **1,500 candles for the features.** RSI, ATR and MACD are exponential averages that remember all history. With 1,500 candles the live values equal the offline values to within 5e-14 (section 6).
3. **Friday evening.** The simulations skipped trades whose 4 candles crossed a long gap. Live, the bot skips entries on Friday from server hour 20, because the 4 candles would not fit before the weekend. Holidays are not known in advance: a position can be held over a holiday closure with its stop loss on the server and is closed at its 4th candle afterwards.
4. **One action per candle.** When a position is closed at its 4th candle, a new entry is considered at the next candle, not in the same cycle. The simulations re-entered at once. This makes the live bot trade slightly less often than the simulation.
5. **Start-of-day equity** is the first equity the bot sees on a server day. If the bot starts in the middle of a day, losses from earlier that day are not counted.
6. **Equity includes the open position's running profit or loss** (MT5's `equity`), for the daily limit and the kill switch. The Part 7 simulation used closed trades only. This is the stricter reading.
7. **Skips that use up no candle.** Health failures and stale data do not reserve the candle, so the bot can still act if the problem clears within the 30-minute window. A rejected entry order does reserve it: no second try on the same candle.
8. **The calendar clock.** As in Part 4, calendar times get +1 hour inside European summer time. The server-time rule (UTC+2 / UTC+3) is checked against the tick time in every cycle; today they agreed to the second.

## 6. Step 4 - tests

No real order can be sent by the tests: the scenario tests talk to a fake MT5 object, and the parity test only reads candles.

### 6.1 Feature parity

`python test_parity.py`. Rule fixed before the first run: largest absolute difference below 1e-9.

```
OFFLINE dataset (volatility.build_dataset, as used for training):
Candles read: 50000
Rows dropped:
  no 4 future candles:                4
  horizon longer than 6 hours:        2020
  warm-up (NaN features or baselines): 199
  future range is exactly zero:       0
Last 200 rows: 2026-12-10 21:00:00 to 2026-12-24 08:00:00
data/dataset.csv has the same 200 candle times: True; largest difference to it: 0.000e+00
Calendar loader of the bot gives the same HIGH-impact times as the offline loader: True (4685 events)

LIVE A - the bot's code path (fake MT5 with the raw candle file, 1,500-candle window)
  rows compared: 200, features compared: 31, values compared: 6200
  values that are exactly equal: 5510 of 6200
  missing in one table but not in the other: 0
  LARGEST ABSOLUTE DIFFERENCE: 5.035e-14  (feature sma_20_slope, candle 2026-12-22 02:00:00, offline value -0.325491)
  largest difference per feature (top 5):
    sma_20_slope           5.035e-14
    close_vs_sma_20        4.441e-16
    close_vs_sma_50        3.331e-16
    close_vs_sma_200       3.331e-16
    vol_24                 3.491e-17
  PASS  (rule: below 1e-09)
  largest difference in predicted log range (volatility model): 0.000e+00
  largest difference in P(up) (direction model): 7.994e-15

LIVE B - the real terminal as it is now (read-only) and the live calendar file
  server: MetaQuotes-Demo
  candles read from MT5: 2100, 2026-08-13 12:00:00 to 2026-12-24 19:00:00
  candles also in data/xauusd_h1.csv: 2093; values that differ today: {'open': 0, 'high': 0, 'low': 0, 'close': 0, 'tick_volume': 0}
  live calendar file: 4693 HIGH-impact events (offline file: 4685)

LIVE B - candles from the real terminal + live calendar file, 1,500-candle window
  rows compared: 200, features compared: 31, values compared: 6200
  values that are exactly equal: 5480 of 6200
  missing in one table but not in the other: 0
  LARGEST ABSOLUTE DIFFERENCE: 6.550e+01  (feature cal_hours_to_next, candle 2026-12-24 08:00:00, offline value 72)
  largest difference per feature (top 5):
    cal_hours_to_next      6.550e+01
    cal_events_next_24h    1.000e+00
    sma_20_slope           5.035e-14
    close_vs_sma_20        4.441e-16
    close_vs_sma_50        3.331e-16
  FAIL  (rule: below 1e-09)

FEATURE PARITY: FAIL. Largest difference over 2 comparison(s): 6.550e+01 (rule: below 1e-09).
```

**Reading this result.**

- **LIVE A passes.** 5,510 of the 6,200 values are bit-for-bit equal; the largest difference is 5.0e-14 (in `sma_20_slope`). The models' outputs differ by at most 8e-15. The bot's code builds the same features as the offline pipeline.
- **LIVE B fails the rule, and it is reported as a FAIL.** The rule was not changed after seeing the result. What differs is narrow: `cal_hours_to_next` and `cal_events_next_24h`, on the 16 newest rows (2026-12-23 15:00 to 2026-12-24 08:00). The 27 price/time features agree to 5.0e-14, and all 2,093 candles that the terminal returns today and that are also in the training file are identical (open, high, low, close, tick volume: 0 differences).
- **Cause (checked afterwards, not assumed).** `data/calendar_usd.csv` was exported in Part 4 on 2026-12-24 at about 14:51 server time, and that script exported events only up to the moment of the export. Its last HIGH event is 2026-12-23 17:30. The live file, which reaches 14 days ahead, also has the next one: *Initial Jobless Claims, 2026-12-24 15:30*. So for the candles before that release the bot sees an event 6.5 to 13.5 hours ahead, while the offline dataset saw none (72 = "nothing within 72 hours"). All 4,685 HIGH events up to 2026-12-23 17:30 are identical in the two files. Rebuilding the calendar features of all 47,786 training rows with the live calendar changes exactly these 16 rows and no other.
- **Size.** On those 16 rows the volatility model's predicted range changes by a factor of 0.981 to 1.001 (median 0.990). The direction model does not use calendar features.
- **What it means.** The live path is the correct one. The last 16 rows of the training data (0.03%) carried slightly wrong calendar features, because the offline calendar had no future events at its end. The same 16 rows are the tail of the Part 5 dataset. I did not fix this here: the brief says not to modify existing data files. **Recommended before any live-demo run:** rebuild the offline calendar from the EA's file (which has the future events), retrain with `train_final.py`, and rerun this test; LIVE B should then pass.
- **A general point this exposes.** Offline, the calendar knows the whole schedule with hindsight. Live, the bot knows only what the terminal's calendar holds at that moment; events that are added or moved late will be seen later than in the history.

### 6.2 Scenario tests

`python test_bot.py`. The fake MT5 serves the real candles of `data/xauusd_h1.csv` and the real saved models are used, so each test runs the whole cycle.

```
SCENARIOS FROM THE BRIEF
  PASS   1. terminal closed
  PASS   2. not logged in
  PASS   3. connection drops mid-cycle
  PASS   4. account not demo (bot must refuse)
  PASS   5. wrong symbol
  PASS   6. market closed or weekend
  PASS   7. missing candles
  PASS   8. stale calendar
  PASS   9. duplicate candle
  PASS  10. restart with a position open
  PASS  11. restart after the exit time has passed
  PASS  12. order rejected
  PASS  13. requote
  PASS  14. partial fill
  PASS  15. slippage: intended vs filled price stored
  PASS  16. spread too wide
  PASS  17. daily limit reached
  PASS  18. kill switch

EXTRA CHECKS
  PASS   1. normal dry-run cycle: checked, not sent, lot cap 0.01
  PASS   2. gates: DRY_RUN and --live-demo, and no sender exists
  PASS   3. the MT5 send function is used nowhere in the project's code
  PASS   4. algo trading off, wrong server, terminal offline
  PASS   5. blocked hour and Friday-evening rule
  PASS   6. broker stops level and minimum lot
  PASS   7. candle history not updated yet: retry, then give up
  PASS   8. clock mismatch and late start
  PASS   9. positions of others ignored; two of ours
  PASS  10. a failed close is tried again on the next attempt

28 of 28 tests passed, 0 failed.
Fake MT5 objects created: 42. Calls to the MT5 send function: 0. order_check calls: 25. Requests given to the SIMULATED sender: 11.
```

What each scenario from the brief checks:

| # | Scenario | What the bot must do, and does |
|---|---|---|
| 1 | Terminal closed | Skip with the reason, no candle used up, waits 5, 10, 20 s; when the terminal is back the same candle is decided |
| 2 | Not logged in | Skip "not logged in" |
| 3 | Connection drops mid-cycle | The history call (then the positions call) returns nothing after a good health check: skip "MT5 problem, no trading", disconnect, no order check |
| 4 | Account not demo | Skip "NOT a demo account"; and `place_order()` called directly with all gates open on a real account refuses before even checking the order |
| 5 | Wrong symbol | Skip "does not exist on this server"; also skip if the symbol is not fully tradable |
| 6 | Market closed or weekend | Saturday: skip "stale data: newest closed candle is Friday 22:00, expected Saturday 11:00"; no pointless retries |
| 7 | Missing candles | Three candles removed inside a day: skip "stale data: unexpected gap" |
| 8 | Stale calendar | File 4 hours old, file without future events, file missing: skip "stale data" each time |
| 9 | Duplicate candle | A second cycle and a restarted bot on the same candle do nothing: 1 decision, 1 order check |
| 10 | Restart with a position open | A bot with an empty memory finds the position in MT5: "2 of 4 candles closed, holding", no order |
| 11 | Restart after the exit time has passed | 10 candles closed since entry: close request for that ticket, opposite side, same volume. Also exactly at the 4th candle: close; at the 3rd: hold |
| 12 | Order rejected | Logged, sent once, not retried, no fill stored; no second try on that candle |
| 13 | Requote | Requote, price changed, done: 3 sends at 3 different prices, same stop distance. Five requotes in a row: stops after 3 sends |
| 14 | Partial fill | 0.02 filled of 0.05 requested: 0.02 stored, no second order (the lot cap was raised to 0.05 in this one test only, to make a partial fill possible) |
| 15 | Slippage | Filled 7 points from the request: intended price, filled price and the 7 points are stored |
| 16 | Spread too wide | 46 points: no trade; exactly 45: allowed |
| 17 | Daily limit reached | (a) day already down 2.01%: no trade. (b) down 1.995% with 5 USD of room: no trade because of this trade's risk (fix 2). Next server day: allowed again |
| 18 | Kill switch | Peak 112,000, equity 100,500: no trade although equity is above the starting 100,000 (fix 1). Still off after equity recovers and after a restart |

**Notes on this run.**

- **One test failed on the first full run, and it was the test's own fault.** The first run gave 27 PASS and 1 FAIL. All 18 scenarios from the brief passed. The failing one was extra check 3 (the scan for the send function): the test could not read `explore.py`, because that file starts with a byte-order mark. The test's file reading was corrected (`utf-8-sig`). The check was not weakened; it was then made stricter (it now also catches `from MetaTrader5 import ... as ...` and fetching the function by its name) and it first proves on four small code samples that it does catch a use. The output above is the run after these changes.
- **"Requests given to the SIMULATED sender: 11".** Tests 12 to 15 and extra check 10 run the bot with all three gates open against the fake MT5, so that the handling of rejected orders, requotes, partial fills and slippage can be exercised. The simulated sender is a method of the fake object in `test_bot.py` that plays back prepared answers. It is not an MT5 function and nothing leaves the test process. `bot.py` itself never has a sender.
- **"Calls to the MT5 send function: 0".** The fake MT5 has a trap under the real function's name; any call raises an error and is counted. The counter is checked after every test.
- The tests use the real saved models and real candles, so the whole run takes a few minutes (reading the calendar file takes about 6 seconds per cycle).

### 6.3 Every line in the project that contains "order_send"

Searched: every file in `D:\Projects\gold-bot` except the Python environment folder `.venv`.

```
bot.py:7:      in this project (search the project for "order_send" to confirm).
bot.py:855:        logs what it would have sent. The MT5 send function (order_send) is not
results\08_part8_status_after_step2.md:5:No order has been sent. `order_send` does not appear anywhere in the project yet.
test_bot.py:12:    - FakeMT5.order_send is a TRAP: any call is counted and raises an error.
test_bot.py:15:      order_send appears.)
test_bot.py:17:      order_send is used anywhere in real code (called, stored, imported, or
test_bot.py:41:FORBIDDEN = "order_send"               # the name of the MT5 function that must never be used
test_bot.py:203:    def order_send(self, *args, **kwargs):
```

Reading the 8 lines:

- `bot.py` lines 7 and 855 are text inside two descriptions (the file header and the header of `place_order()`), saying that the function is not called.
- `test_bot.py` lines 12, 15 and 17 are the file's description; line 41 is the name the code scan looks for; line 203 is the trap in the fake MT5, which raises an error if anything calls it.
- `results\08_part8_status_after_step2.md` is the status note written after Step 2.
- This report and `results\09_part8_result.md` also contain the word; they were written after the search.

There is no line where the function is called, stored or imported. Extra check 3 confirms this by parsing the code of all Python files in the project (comments and descriptions are ignored by it, real code is not). Not searched: the `.venv` folder, which holds the MetaTrader5 library itself (the library of course defines the function), and `__pycache__`, which holds compiled copies of the two files above.

## 7. Step 5 - `python bot.py --once`

Three runs, all with `DRY_RUN = True`. The complete output of each run is below; the same 32 lines are in `logs/bot.log`. Times at the start of each line are PC time (UTC+5); server time is 3 hours earlier.

### Run 1 - the terminal as it was found (Algo Trading off), 19:39 server time

```
2026-12-24 22:39:17,097 INFO    ==============================================================================
2026-12-24 22:39:17,099 INFO    Gold bot starting. Mode: DRY_RUN (DRY_RUN=True, --live-demo=False)
2026-12-24 22:39:17,099 INFO    DRY RUN: no order will be sent. Only mt5.order_check is called (it places nothing).
2026-12-24 22:39:17,099 INFO    WARNING: The direction model has NO PROVEN EDGE (Parts 1-4: no better than a coin flip after costs). It is used only so that the bot has a signal to exercise the machinery. It is not a reason to trade.
2026-12-24 22:39:17,099 INFO    Models: server MetaQuotes-Demo, symbol XAUUSD, trained to 2026-12-24 08:00:00 (47786 rows). Volatility: 31 features. Direction: 27 features.
2026-12-24 22:39:17,100 INFO    Settings: lot cap 0.01, magic 86130081, risk/trade 0.5%, daily limit 2% (incl. the new trade's risk), kill switch 10% below PEAK equity, max 1 open trade, blocked hours [23, 0, 1], hold 4 candles.
2026-12-24 22:39:17,193 WARNING SKIP: algo trading is switched off in the terminal (the Algo Trading button)
2026-12-24 22:39:17,199 INFO    RESULT of this cycle: SKIP - algo trading is switched off in the terminal (the Algo Trading button)
```

The health check refused, as it should. The attempt is stored as a skip that uses up no candle.

### Run 2 - one minute after the 19:00 candle closed, with Algo Trading on

The Algo Trading button was off, and with it off the bot stops at the health check. The user had asked me to do the necessary actions, so I switched the button on for this run (state read through the MT5 API before and after: False, then True) and switched it off again right after run 3 (True, then False). The only Expert Advisor attached is `ExportCalendarEA`, which has no trading functions.

```
2026-12-24 23:01:05,130 INFO    ==============================================================================
2026-12-24 23:01:05,132 INFO    Gold bot starting. Mode: DRY_RUN (DRY_RUN=True, --live-demo=False)
2026-12-24 23:01:05,133 INFO    DRY RUN: no order will be sent. Only mt5.order_check is called (it places nothing).
2026-12-24 23:01:05,133 INFO    WARNING: The direction model has NO PROVEN EDGE (Parts 1-4: no better than a coin flip after costs). It is used only so that the bot has a signal to exercise the machinery. It is not a reason to trade.
2026-12-24 23:01:05,133 INFO    Models: server MetaQuotes-Demo, symbol XAUUSD, trained to 2026-12-24 08:00:00 (47786 rows). Volatility: 31 features. Direction: 27 features.
2026-12-24 23:01:05,134 INFO    Settings: lot cap 0.01, magic 86130081, risk/trade 0.5%, daily limit 2% (incl. the new trade's risk), kill switch 10% below PEAK equity, max 1 open trade, blocked hours [23, 0, 1], hold 4 candles.
2026-12-24 23:01:05,202 INFO    Cycle: server time 2026-12-24 20:01:05, expected candle 2026-12-24 19:00:00, equity 100000.00, last tick 1 s ago
2026-12-24 23:01:05,232 INFO    Positions on XAUUSD: 0 in total, 0 with our magic number 86130081
2026-12-24 23:01:11,833 INFO    Candle 2026-12-24 19:00:00 close 3629.96 | P(up) 0.5298 -> LONG (NO PROVEN EDGE) | predicted 4-candle range 13.62 USD
2026-12-24 23:01:11,841 INFO    Decision: LONG 0.01 lot at 3632.32, stop 3618.70 (distance 13.62 USD = risk 13.62 USD, 0.01% of equity); lot by the risk rule 0.36 (ok: sized by risk), capped at 0.01
2026-12-24 23:01:11,852 INFO    order_check: retcode 0 (Done), margin needed 36.33
2026-12-24 23:01:11,852 INFO    Request: {"action": 1, "symbol": "XAUUSD", "volume": 0.01, "type": 0, "price": 3632.32, "sl": 3618.7, "deviation": 10, "magic": 86130081, "comment": "goldbot 122419", "type_time": 0, "type_filling": 0}
2026-12-24 23:01:11,852 INFO    DRY RUN - NOT SENT. Would have sent: OPEN BUY 0.01 XAUUSD at 3632.32, stop loss 3618.70
2026-12-24 23:01:11,867 INFO    RESULT of this cycle: OPEN_LONG - dry run: order checked, NOT sent
```

| | |
|---|---|
| Candle decided on | 2026-12-24 19:00 (closed at 20:00), close 3,629.96 |
| P(up) from the direction model | 0.5298, so "long". Barely above 0.5, and the model has no proven edge |
| Predicted range of the next 4 candles | 13.62 USD |
| Stop distance | 13.62 USD (1.0 x the predicted range; the 3 x spread minimum of 0.45 USD did not bind) |
| Lot by the risk rule | 0.36 (0.5% of 100,000 = 500 USD, divided by 13.62 x 100) |
| Lot after the cap | **0.01** |
| Risk of this trade | 13.62 USD = 0.014% of equity |
| Request | BUY 0.01 XAUUSD at 3,632.32 (the ask), stop loss 3,618.70, magic 86130081 |
| `order_check` | retcode 0 ("Done"): the terminal would accept it; margin needed 36.33 USD |
| Sent | **No.** "DRY RUN - NOT SENT" |
| Calendar file | 0.97 hours old, 33,352 rows, 74 future events |
| Time for the cycle | 6.7 seconds, almost all of it reading the calendar file |

### Run 3 - the same candle again

```
2026-12-24 23:01:24,485 INFO    ==============================================================================
2026-12-24 23:01:24,486 INFO    Gold bot starting. Mode: DRY_RUN (DRY_RUN=True, --live-demo=False)
2026-12-24 23:01:24,486 INFO    DRY RUN: no order will be sent. Only mt5.order_check is called (it places nothing).
2026-12-24 23:01:24,486 INFO    WARNING: The direction model has NO PROVEN EDGE (Parts 1-4: no better than a coin flip after costs). It is used only so that the bot has a signal to exercise the machinery. It is not a reason to trade.
2026-12-24 23:01:24,488 INFO    Models: server MetaQuotes-Demo, symbol XAUUSD, trained to 2026-12-24 08:00:00 (47786 rows). Volatility: 31 features. Direction: 27 features.
2026-12-24 23:01:24,490 INFO    Settings: lot cap 0.01, magic 86130081, risk/trade 0.5%, daily limit 2% (incl. the new trade's risk), kill switch 10% below PEAK equity, max 1 open trade, blocked hours [23, 0, 1], hold 4 candles.
2026-12-24 23:01:24,542 INFO    Cycle: server time 2026-12-24 20:01:24, expected candle 2026-12-24 19:00:00, equity 100000.00, last tick 1 s ago
2026-12-24 23:01:24,543 INFO    Positions on XAUUSD: 0 in total, 0 with our magic number 86130081
2026-12-24 23:01:24,579 INFO    duplicate candle: 2026-12-24 19:00:00 was already decided (OPEN_LONG). Nothing is done twice.
2026-12-24 23:01:24,586 INFO    RESULT of this cycle: SKIP - duplicate candle: 2026-12-24 19:00:00 was already decided (OPEN_LONG). Nothing is done twice.
```

The unique key on the candle time stopped a second decision.

### What is in `data/bot.db` afterwards

```
decisions
  id 1  candle -                    SKIP       algo trading is switched off in the terminal (the Algo Trading button)
  id 2  candle 2026-12-24 19:00:00  OPEN_LONG  dry run: order checked, NOT sent | P(up) 0.5298, range 13.62 USD, lot 0.01, stop 13.62 USD, equity 100000, spread 15 points, order status DRY_RUN
  id 3  candle -                    SKIP       duplicate candle: 2026-12-24 19:00:00 was already decided (OPEN_LONG). Nothing is done twice.
orders
  id 1  decision 2  OPEN  order_check retcode 0 (Done), margin 36.33  sent 0  status DRY_RUN
fills
  (no rows)
state
  peak_equity 100000.0, kill_switch false, day 2026-12-24, day_start_equity 100000.0
```

### The account afterwards (read through the MT5 API)

Positions: 0. Pending orders: 0. Balance 100,000.00, equity 100,000.00. Buy or sell deals in the account history: 0. Orders in the account history: 0. Algo Trading: off again.

## 8. Checklist - review this before orders are enabled on demo

Nothing below has been done. Each line is something a person should decide or verify first.

**The decision itself**

- [ ] The direction model has no proven edge. Parts 1-4 found it no better than a coin flip after costs; In Part 7, with these rules, the simulated account reached the kill switch in the logistic run and in all 1,000 random-direction runs. Enabling orders on demo tests the machinery, not a strategy. Expect the demo account to lose slowly through costs.
- [ ] Agree what the demo run is for and when it ends (for example: 2 weeks, or 30 trades), and what will be compared afterwards (fills and slippage against the Part 2 cost assumptions; live decisions against an offline replay of the same candles).

**The code**

- [ ] Read `place_order()` in `bot.py`. It is the only function that will change. The marked block "DESIGN FOR A LATER PART" is where the single send call would go.
- [ ] Confirm the three gates are wanted exactly as they are: demo account, `DRY_RUN = False` in the file, and the `--live-demo` flag on the command line.
- [ ] Review the eight design decisions in section 5, especially 4 (one action per candle), 5 (start-of-day equity) and 6 (equity includes the open position).
- [ ] Decide what happens to an entry that is filled only partly. Now: the real volume is recorded and kept; no second order.
- [ ] Decide the allowed slippage in the request (now 10 points; Part 2 assumed 3 points of slippage per side).
- [ ] The filling type is chosen from what the symbol reports (this symbol reports both fill-or-kill and immediate-or-cancel; the bot picks fill-or-kill). Confirm with the first real `order_check` answer and the first fill.

**Things only a real fill can show**

- [ ] That the stop loss is really attached to the position on the server (look at the position in the terminal after the first entry).
- [ ] That the time exit closes the right position (this account is a hedging account; the close request names the position ticket).
- [ ] The real spread at 01:00-02:00 and 22:00-23:00 server time, and real slippage, against the Part 2 assumptions.
- [ ] What `order_check` and the server answer when the market is closed, and that the bot's skip reasons match.

**Operations**

- [ ] The Algo Trading button must be on for the bot to pass its health check. It was off when this part started; it was switched on only for the dry run in section 7 and switched off again afterwards.
- [ ] `ExportCalendarEA` must stay attached and the terminal must stay open; if the calendar file gets older than 3 hours the bot stops deciding ("stale data").
- [ ] Decide how the bot is started and watched (it is a console program; if the PC sleeps or restarts, it stops). A restart is safe: positions come from MT5 and decisions from SQLite.
- [ ] Decide who resets the kill switch and how. Now it is a value in the `state` table of `data/bot.db`; there is no command for it on purpose.
- [ ] The PC clock must be right. The bot refuses to act if the tick time is more than 60 seconds ahead of the PC clock, but a clock that is behind by less than that only delays it.
- [ ] Reading the calendar file takes about 6 seconds per cycle (the Part 4 clock-correction function is slow on 33,000 rows). It is harmless at one cycle per hour, but it is the slowest step.
- [ ] Keep `DRY_RUN = True` running for some days first and read `data/bot.db`: every candle should have exactly one row, and the skip reasons should make sense (daily break, weekend, holidays).
- [ ] The models were trained to 2026-12-24 08:00. Decide how often they are retrained; the bot refuses to start if the scikit-learn version differs from the one in `models.json`.

## 9. What was changed on this PC in Part 8

- New files in the project: `server_check.py`, `train_final.py`, `bot.py`, `test_bot.py`, `test_parity.py`, `mql5/ExportCalendarEA.mq5`, `mql5/OpenCalendarChart.mq5`, `models/` (2 model files and `models.json`), `logs/bot.log`, `data/bot.db`, `REPORT_PART8.md`, and two files in `results/`.
- In the MT5 terminal's data folder: `MQL5\Experts\ExportCalendarEA.mq5` and `.ex5`, `MQL5\Scripts\OpenCalendarChart.mq5` and `.ex5`, and the file the EA writes, `MQL5\Files\calendar_usd_live.csv`.
- In the running terminal: the Navigator panel was reopened; one new chart (XAUUSD H4) with `ExportCalendarEA` attached; the window was restored from minimised; a USDDKK chart was opened by mistake and closed again (USDDKK is now in the Market Watch list; it may have been added when that chart opened, and can be removed there with right-click > Hide); the Algo Trading button was switched on for the dry run and off again.
- Earlier files: Files that existed before Part 8: 71. Changed: 0. Missing: 0. No existing data file or earlier report was modified.
- No trade was placed, changed or closed. The account has no positions and no pending orders.

## 10. How to run

```
cd D:\Projects\gold-bot
.venv\Scripts\python.exe bot.py --once      (one cycle on the newest closed candle, dry run)
.venv\Scripts\python.exe bot.py             (loop, one cycle per closed H1 candle, dry run)
.venv\Scripts\python.exe test_bot.py        (28 scenario tests, fake MT5, a few minutes)
.venv\Scripts\python.exe test_parity.py     (feature parity, about 20 minutes; reads candles from MT5, read-only)
```

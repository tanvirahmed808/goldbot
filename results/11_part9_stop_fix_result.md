# Gold Bot - fix after Part 9: STOP and the 12-per-day limit block new entries only

Date: 2026-12-25. Project: `D:\Projects\gold-bot`. Files changed: `bot.py`, `test_bot.py`, `REPORT_PART9.md` (section 7.4 only). Nothing else was changed.

**No order was sent by the assistant.** `bot.py` was not run in any mode. `smoke_test_demo.py`, `run_bot.bat` and `review_demo.py` were not run. All tests use the fake MT5 object; the real MetaTrader5 package was never loaded. `DRY_RUN = True` is still set in `bot.py`.

## Result

| Check | Result |
|---|---|
| `python test_bot.py` (fake MT5 only) | **60 of 60 passed, 0 failed**: 18 Part 8 + 16 Part 9 + 18 extra + 8 new |
| Code scan for `order_send` | Called in **exactly two functions**: `bot.py:1233` (`Bot.place_order`) and `bot.py:1289` (`Bot.close_position`). The other two lines with the name are not calls: `test_bot.py:54` (a text constant) and `test_bot.py:243` (the fake terminal's function) |
| Trap sends / sends without `order_check` | 0 / 0 |
| Mutation check (bot.py broken on purpose in memory, file on disk untouched) | **52 of 52 caught** by at least one failing test: the 17 of Part 9 plus 35 for this fix |
| File hashes against the snapshot taken before the fix (99 files) | 3 changed (`bot.py`, `test_bot.py`, `REPORT_PART9.md`), 0 missing, 0 new. This result file was added afterwards |

## What changed

| | Before | Now |
|---|---|---|
| STOP file, no position open | Bot does nothing | No new entry. `SKIP: STOP file found` |
| STOP file, position of ours open | Position not closed by the bot | **Closed at its normal time exit** (after its 4th candle), also after a restart past the exit time |
| 12 orders sent on a server day | Entries and exits refused | Entries refused (`REFUSED_DAILY_ORDER_LIMIT`). **Exits are still sent** |
| Runaway protection for exits | The same 12 | Own hard limit: **30 close orders per server day**, then `REFUSED_DAILY_CLOSE_LIMIT` |
| Other gates on `close_position` | Demo account, `DRY_RUN` False, `--live-demo`, server match | Unchanged. Each still blocks an exit |

STOP does **not** close a position at once. Until the time exit the position is protected by its stop loss on the server, as before.

Log lines when an exit happens while STOP is present:

```
WARNING STOP FILE PRESENT (...): it blocks new entries only. This EXIT is allowed, because closing reduces risk: ...
WARNING THIS EXIT WAS SENT WHILE THE STOP FILE IS PRESENT (...): position ..., result FILLED. ...
```

The order's row in `data/bot.db` gets the note `exit allowed although the STOP file is present`. The same is done when an exit goes out after the 12 are reached (`DAILY ORDER LIMIT REACHED ... This EXIT is allowed, as close attempt N of at most 30 today`).

## The three tests asked for

| Asked for | Test | Passed |
|---|---|---|
| STOP present, open position past its exit time -> closed, no new entry | `test_f01` (at the time exit), `test_f02` (after a restart, also with stale candle data) | yes |
| 12-per-day limit reached, open position -> exit still happens, no new entry | `test_f03` (also: the server rejects the close three times, every attempt is still sent) | yes |
| Close attempts limit | `test_f04`: 30 sent, the 31st refused without `order_check`; a restart does not reset it; retries count; the 30th is still sent; only CLOSE orders count, also on a day with entries (orders 13 to 36); an attempt counts before it is sent; a new server day starts at 0 | yes |

Five more new tests: the other four gates still block an exit (`f05`); only a real close of our own position gets the exemption (`f06`); the log lines and the note (`f07`); a STOP file created during the smoke test's wait no longer leaves its position open (`f08`).

**Old assertions that were changed, because they asserted the old behaviour** (nothing else was loosened):
- `test_p05`: "the cycle does not talk to the terminal while STOP exists" and "`close_position` refuses under STOP" were removed. The test now asserts: no entry by the cycle or by `place_order`, no candle used, entry again when the file is deleted, also when the file appears in the middle of a cycle.
- `test_p08`: the retry of a close that is order 13 of the day is now sent. The entry after it is still refused.
- `test_x07`: the assert in `close_position` now guards the 30 close attempts instead of the 12 orders.

## Decisions I made - please confirm

1. **Every send still counts towards the 12** (entries, exits, retries). Reaching 12 blocks entries only. A normal day is still at most about 6 round trips.
2. **A "close attempt" is a close order that was really sent**, requote retries included. A close that was only checked, refused or a dry run does not count.
3. **With STOP present the bot keeps working each cycle** (health check, equity state, positions). It must, to see when an exit is due. Before the fix it did nothing while the file existed.

## Not changed - needs your decision

1. **`run_bot.bat` does not start the bot while a STOP file exists.** A running bot closes its position under STOP. But if the bot is not running (crash, window closed, PC restart) and STOP exists, `run_bot.bat` only prints "The bot is not started", so the exit after a restart does not happen through `run_bot.bat`. Started by hand with `python bot.py --live-demo`, the bot does close it. `bot.py` now refuses entries under STOP by itself, so that check in `run_bot.bat` is no longer needed. I did not change the file ("do not change anything else"). Section 7.4 describes the limit and three ways out.
2. **`REPORT_PART9.md` outside section 7.4 is partly out of date.** The most important one: **`DRY_RUN` is now on line 82 of `bot.py`, not 74** (the description at the top of the file got longer). Section 0, step 3 of 7.1 and 7.7 still say line 74. Also old: 52 tests and send calls at 1158/1209 (sections 0, 2.1, 3); STOP and the 12 limit blocking exits (2.2, 2.3, 2.8, 3, item 5 of 7.5); "create the STOP file" as the emergency reaction (items 2, 3 of 7.5); "start `run_bot.bat` again" after a restart (item 7 of 7.5). All of this is listed in the note at the top of 7.4.
3. The comment at the top of `run_bot.bat` ("the bot then does nothing") and item 4 of `results/10_part9_result.md` ("STOP and the 12-per-day limit also block exits") describe the old behaviour.

## Things to know

- **To stop every send, exits included: close the `run_bot.bat` window or switch Algo Trading off.** The STOP file no longer does that. A close that the server rejects is tried again, up to 30 times per server day.
- Run `python test_bot.py` with no STOP file in the project folder. One older test (the smoke-test rehearsal) reads the real file and would then fail, although nothing is wrong.
- Older than this fix, not changed, found while reviewing: (a) if the terminal dies in the second after it accepted an order, the fill is not written to the database, although the order counts and no second order follows; (b) a trade opened in server hour 19 has its time exit due at 23:00:05, when the market has already closed, so it is closed at the next opening - on a Friday that is after the weekend. Both are read from the code, not seen on the real terminal.
- A review by four independent AI review agents (read-only, each finding checked by a second agent) found no way to send an entry under STOP or after 12 orders, and no way inside `bot.py` for STOP or the 12 to block an exit. Their smaller points (test gaps, wording in 7.4) were fixed before the final run above. The review's last step, a completeness check, did not run because the session was interrupted.
- The gold market is closed for Christmas. The Algo Trading button is off. The direction model has no proven edge; nothing here is a promise of profit.

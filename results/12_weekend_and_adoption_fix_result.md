# Gold Bot - second fix after Part 9: no trade over the weekend; the database follows MT5

Date: 2026-12-25. Project: `D:\Projects\gold-bot`. Files changed: `bot.py`, `test_bot.py`, `REPORT_PART9.md`, `run_bot.bat` (comment only). Nothing else was changed.

**No order was sent by the assistant.** `bot.py` was not run in any mode. `smoke_test_demo.py`, `run_bot.bat` and `review_demo.py` were not run. All tests use the fake MT5 object; the real MetaTrader5 package was never loaded and the real terminal was not contacted. `DRY_RUN = True` is still set in `bot.py`, **on line 89**.

## Result

| Check | Result |
|---|---|
| `python test_bot.py` (fake MT5 only) | **66 of 66 passed, 0 failed**: 18 Part 8 + 16 Part 9 + 18 extra + 8 first fix + 6 new |
| Code scan for `order_send` | Called in **exactly two functions**: `bot.py:1458` (`Bot.place_order`) and `bot.py:1514` (`Bot.close_position`). The other two lines with the name are not calls: `test_bot.py:67` (a text constant) and `test_bot.py:256` (the fake terminal's function) |
| Trap sends / sends without `order_check` | 0 / 0 |
| Mutation check (bot.py broken on purpose in memory, file on disk untouched) | **78 of 78 caught** by at least one failing test: the 52 from before plus 26 for this fix |
| File hashes against the snapshot taken before the first fix (99 files) | 4 changed (`bot.py`, `test_bot.py`, `REPORT_PART9.md`, `run_bot.bat`), 0 missing, new: the two result files 11 and 12 |
| Line number of `DRY_RUN = True` | **89** (it was 82 after the first fix and 74 in Part 9) |

## Fix 1 - no trade may be held over the weekend

**Friday close hour found: 23:00 server time.** Constant `FRIDAY_CLOSE_HOUR = 23` in `bot.py`, with the evidence in its comment.

Evidence, from `data/xauusd_h1.csv` (50,000 H1 candles of this server, 432 Fridays, no candle on any Saturday or Sunday):

| Period | Fridays | Last candle opens at | So the market closes at |
|---|---|---|---|
| 2026-04-10 to 2026-12-18 | 37 | 22:00 on 34; earlier on 3 (20:00, 20:00, 21:00) | **23:00** |
| 2018-06-29 to 2026-03-27 | 395 | 23:00 on 356; 22:00 on 28; earlier on 11 | 24:00 |

Since 2026-04-06 no candle opens at hour 23 on any day (0 of 4,145). The schedule changed in April 2026. I used 23: it is the usual close now, and it is the earlier of the two, so it is also safe if the old schedule comes back.

**New cut-off.** An entry is allowed only if its time exit (close of its 4th candle) comes at least 1 hour before the Friday close, so at 22:00 at the latest.

| | Before | Now |
|---|---|---|
| Last Friday entry hour | 19 (no entries from hour 20) | **18** (no entries from hour 19) |
| Time exit of that last entry | 23:00, at the close | 22:00, one hour before the close |
| Position still open on Friday at 22:00 | Held | **Closed by the bot** ("weekend exit"), whatever its age |
| Reason logged for a skipped entry | "the 4-candle holding period would cross the weekend" | "**would be held over the weekend**: ..." |

Monday to Thursday are not touched by the rule. The weekend exit needs the same gates as every exit; a STOP file does not hold it back.

## Fix 2 - positions in MT5 are the source of truth

In every cycle, so also in the first one after a start, right after the positions are read:

- **Position in MT5 with our magic number, not in the database** (the bot died after the order was accepted): it is adopted. Open time, price, volume and stop loss are read from `positions_get` and the entry deal from `history_deals_get`. A fill row is written with the note `adopted after restart`. If the order row that the crash left behind is found (same side, same stop loss price), the fill is tied to it and to its decision, so the slippage is known again. Its exit is managed as usual. Log: `ADOPTED AFTER RESTART: position ...`.
- **Open trade in the database, no longer in MT5** (stopped out while the bot was down): the closing deal is read from the history and a fill row is written with the note `exit recorded from history: stop loss; net ... USD` (or `closed by hand`, `take profit`, `stop out`, `closed by a program`). **No close order is sent.** Log: `EXIT RECORDED FROM HISTORY: position ...`.
- **Equity state.** Peak equity and the kill switch are read from the account in every cycle. One correction was added: if the exit happened today before the bot first looked at the account today, the start-of-day equity is corrected, so that the daily loss limit counts that loss.

## The tests asked for

| Asked for | Test | Passed |
|---|---|---|
| Friday entry whose exit would be too late -> skipped with the reason; earlier Friday entry -> allowed | `test_g01`: Friday 19:00 to 22:00 skipped with the reason; Friday 18:00 allowed; Thursday not touched; the rule hour by hour for a whole week; the evidence re-read from the candle file | yes |
| Open position in the last hour before the Friday close -> closed | `test_g02`: held at 21:00, closed at 22:00; also with stale candle data, after a rejected first attempt, with a STOP file, and as a dry run; a Thursday is held | yes |
| Crash after the order was accepted -> adopted on restart, exit at the right time | `test_g03`: adopted once, no second entry, held for candles 13 to 16, closed at 17:00; `test_g04`: other adoption cases | yes |
| Stopped out while the bot was down -> exit recorded from history, no second close sent | `test_g05`: recorded once with the reason, no close sent or checked, equity state; `test_g06`: stopped out while running, closed by hand, crash after the bot's own close, closing deal not in the history yet | yes |

**Two older assertions were changed, because the new rules make them false** (nothing else was loosened):
- "blocked hour and Friday-evening rule": the reason text is the new one, and the last allowed Friday hour is 18 instead of 19.
- "a failed close is tried again": its hand-made position is now adopted first, so the database has an OPEN fill before the CLOSE fill.

## Also corrected, as asked

- `REPORT_PART9.md`: the `DRY_RUN` line number is now 89 in section 0, step 3 of 7.1 and 7.7.
- `REPORT_PART9.md` 7.4: new line at the top - to stop everything, exits included, close the `run_bot.bat` window or switch the Algo Trading button off.
- `run_bot.bat`: the comment at the top now says what the STOP file does and how to stop everything. What the file does was not changed.
- The dated note in 7.4 was brought up to date (line numbers, 66 tests, one sentence on this fix).

## Decisions I made - please confirm

1. **23 and not 24** for the Friday close, although 356 of the 432 Fridays in the file closed at 24:00. Reason: the last 37 Fridays.
2. **The weekend exit applies from 22:00 until midnight on Friday**, not only from 22:00 to 23:00. If the market is still open after 23:00, the bot keeps trying.
3. **The start-of-day equity correction** described above. It puts back the whole result of the trade, which is the cautious choice.
4. **An exit recorded from history is stored with `confirmed = 0`**, because it is not the result of an order the bot sent. `review_demo.py` (not changed) therefore keeps working as before.
5. **After an exit is recorded, the same cycle may open a new trade**, because MT5 shows no position.
6. The note `adopted after restart` is also used when the bot did not restart but lost the terminal right after the send.
7. In the database: one new column `fills.note` and one new state value `day_start_time`. The setting `weekend_close_hour` was replaced by the constant.

## Limits you should know

- **A Friday that closes early (a holiday) cannot be known from the constant.** 3 of the last 37 Fridays closed at 21:00 or 22:00. On such a day a position can still be held over the weekend; it keeps its stop loss.
- **Monday to Thursday:** a trade opened in server hours 19 to 22 has its time exit at 23:00 or later, when the market is closed for the night. It is closed at the next opening (01:00). This is older than this fix and was not part of it.
- **The new code has only ever talked to the fake terminal.** How the real terminal answers `history_deals_get` for one position will first be seen in the demo run.
- If the database has an open trade that MT5 does not have and the history shows no closing deal, the bot records nothing, sends nothing and writes an ERROR line in every cycle until the deal is found. This would also happen if the bot were pointed at another account with the old `data/bot.db`.
- `run_bot.bat` still does not start the bot while a STOP file exists (only its comment was corrected, as asked).
- Other sections of `REPORT_PART9.md` still describe Part 9 as it was (sections 2.x, 3, items 2, 3, 5, 7 of 7.5). They are listed in the note at the top of 7.4.
- The gold market is closed for Christmas. The Algo Trading button is off. The direction model has no proven edge; nothing here is a promise of profit.

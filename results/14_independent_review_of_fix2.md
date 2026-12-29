# Result 14 - independent read-only review of the second fix

Date: 2026-12-25. Project: `D:\Projects\gold-bot`.

## What was done

- A separate reviewer read `bot.py`, `test_bot.py`, `run_bot.bat` and `review_demo.py` and looked for faults in the
  weekend rule and in the adoption / exit-from-history code (results 12 and 13).
- Each finding was then checked again against the code. All ten below are confirmed by reading the code.
- **Nothing was changed.** No project file was edited, no program was run, no order was sent, the MT5 terminal was
  not contacted. `DRY_RUN = True` is still on line 89 of `bot.py`. The tests were not rerun, because no code changed
  since the last run (67 of 67 passed, 78 of 78 mutations caught).
- The real `data/bot.db` was read (read-only): 4 decisions, 0 orders sent, 0 fills.

## Result in one line

No critical fault: no path was found where the new code sends an order, adopts a position twice or records an exit
twice in one running bot. But there are four rare situations in which an exit comes late or a second trade is
opened, and six smaller bookkeeping faults. None of them is fixed.

## Findings (not fixed)

| # | Weight | What can happen | When | Where |
|---|--------|-----------------|------|-------|
| 1 | major, rare | A new trade is opened while the database still has an open trade that MT5 does not show and the history does not explain. | The terminal is switched to another demo account on the same server, or MT5 returns an empty position list just after a restart. | `bot.py` 816-820, 921, then the entry path |
| 2 | major, rare | An exit is skipped for the rest of the hour. On Friday in the 22:00 hour this means the position is held over the weekend. | (a) The bot is killed, or an unexpected error occurs, in the moment between taking the candle key and sending the close. (b) Somebody runs `python bot.py --once` (dry run) in that hour before the live bot: the dry run takes the candle key. | `bot.py` 940-946 (duplicate-candle check) runs before 949 (exits) |
| 3 | minor | A trade is missing from the database, and the start-of-day equity is not corrected for it. | The entry was never confirmed in the database (crash, or MT5 slow to show the position) and the stop loss is hit before the next cycle. | `bot.py` 517, 526-531, 736-743 |
| 4 | minor, rare | The time exit and the weekend exit are not sent. | MT5 returns no candles while positions and sending still work. | `bot.py` 673-675, 927 before 949 |
| 5 | minor | An adopted position is not linked to its order and decision; `review_demo.py` prints "not found in data/bot.db" for it. The exit is still managed. | `order_send` gave no answer, but the order was executed. The order row is stored as REJECTED. | `bot.py` 1429, 537 |
| 6 | minor, very rare | `review_demo.py` stops with an error on every run. | The bot is killed in the few milliseconds between writing a fill and finishing its decision row. | `bot.py` 1388 to 1062, 782 to 800; `review_demo.py` 280 |
| 7 | minor | An adoption or an exit is recorded twice, and the start-of-day equity is corrected twice. | Two copies of the bot run on the same database. | `bot.py` 737-743, 846-849 |
| 8 | minor, rare | Any error inside the reconciliation skips the whole cycle, exits included. | Another program locks `data/bot.db` for more than 5 seconds, or the disk is full. No way was found for the bot's own data to cause it. | `bot.py` 921 before 949 |
| 9 | note | Wrong adoption or exit on an account where the position ticket and the position identifier differ. | Netting accounts, or brokers that reopen positions at rollover. Not expected on MetaQuotes-Demo hedging. | `bot.py` 737, 758, 814 |
| 10 | note | Yesterday's start-of-day equity or first-look time is used for one day. | The bot is killed at 00:00:05 between three small writes. | `bot.py` 717-719 |

## Checked and found in order

- The weekend rule has no off-by-one: Friday hour 18 is the last entry hour, its time exit is at 22:00:05. From
  Friday 22:00 either the time exit or the weekend exit fires, never both. Daylight saving changes on a Sunday.
- One position is adopted once; one exit is recorded once; the order match needs the same side and the same stop
  price. The sign of the start-of-day correction is right.
- `order_send` is called only at `bot.py` 1458 and 1514. The three reconciliation functions only read MT5.
- `history_deals_get(position=...)`, the deal fields and all the constants used exist in the installed
  MetaTrader5 package (5.0.6231). Not verified on the real terminal: that a deal sent from Python carries the
  reason code "expert"; if not, only the text of the note is wrong.
- `run_bot.bat`: the syntax is right. With a STOP file and no position the bot writes one SKIP row about every
  5 minutes; that is harmless.
- The smoke test uses another magic number and its own database, so its positions are never adopted.
- An old database gets the new column at the next start.

## Until these are fixed: rules for the demo run

1. Run one copy of the bot only (already in the run guide).
2. Do not run `python bot.py --once` while `run_bot.bat` is running.
3. Do not switch the terminal to another account while the bot is running.
4. On Friday from 22:00 server time (01:00 on Saturday, PC time, in winter) look at the terminal: if a position
   with the comment goldbot is still open, close it by hand before 23:00 server time.
5. If the log shows "is open in the database but not in MT5 ... no closing deal", create the STOP file and look at
   the terminal.

## Decision needed

Findings 1, 2, 4 and 8 touch the two rules of results 11 and 12 (exits must always go through; no trade over the
weekend). Fixing them means a change to `bot.py` and new tests in `test_bot.py`; that needs a new brief or a clear
yes, because the decisions in results 11 and 12 were confirmed with "no further changes".

# Gold Bot - run_bot.bat starts with a STOP file; REPORT_PART9.md brought up to date

Date: 2026-12-25. Project: `D:\Projects\gold-bot`. Files changed: `run_bot.bat`, `test_bot.py` (one new test), `REPORT_PART9.md`. `bot.py` was not changed.

**No order was sent by the assistant.** `run_bot.bat`, `bot.py` and `smoke_test_demo.py` were not run. `run_bot.bat` was only edited and read. All tests use the fake MT5 object. `DRY_RUN = True` is still set in `bot.py`, on line 89.

## Result

| Task | Result |
|---|---|
| 1. `run_bot.bat` starts the bot also when a STOP file exists | **Done** |
| 2. Outdated sections of `REPORT_PART9.md` | **Done** |
| 3. Delete the old folder `C:\goldbot` | **Not done** - the assistant's tools refuse to delete that path. It has to be deleted by hand (see below) |
| `python test_bot.py` (fake MT5 only) | **67 of 67 passed, 0 failed** (66 from before + 1 new) |
| Code scan for `order_send` | Still exactly two functions: `bot.py:1458` (`Bot.place_order`) and `bot.py:1514` (`Bot.close_position`) |
| Trap sends / sends without `order_check` | 0 / 0 |
| Mutation check | Not repeated: `bot.py` did not change since the last run (78 of 78 caught) |

## 1. run_bot.bat

| | Before | Now |
|---|---|---|
| A STOP file exists when the window starts, or when the bot has exited | Prints "The bot is not started" every 30 seconds and never starts the bot | Prints one notice and **starts the bot** |
| What the started bot does while the file exists | - | Opens nothing new; closes a position of its own at its time exit (this is in `bot.py`, unchanged) |
| Restart of the bot 30 seconds after it exits | Yes, unless a STOP file exists | Yes, always |

Why: after a crash or a PC restart with a STOP file present, the exit of an open position was blocked at the launcher. `bot.py` refuses new entries under STOP by itself, in the cycle and in `place_order()`, so the launcher's check protected nothing any more.

The notice it prints: `A file named STOP exists in this folder: the bot starts, but it opens nothing new.`

New test `test_g07`: it reads `run_bot.bat` as text (it does not run it) and checks that nothing between `:loop` and the line `python bot.py --live-demo` can jump away or end the script, and that the restart loop is still there. It then checks on the fake that a bot started with a STOP file closes a position past its exit time and opens nothing.

**Not tested by running:** the batch file itself was not executed by the assistant. Its first real run is yours.

## 2. REPORT_PART9.md

Brought up to date with the bot as it is now:

- Top of the report: a note that it was updated after the two fixes.
- Section 0: 67 tests; send calls at `bot.py:1458` and `bot.py:1514`.
- Section 2.1 to 2.4: line numbers; the STOP gate is for entries only; the limit of 30 close attempts; the `goldbot weekend exit` comment.
- Section 2.7: the weekend rule (Friday close 23:00, last Friday entry hour 18, weekend exit at 22:00) and the reconciliation (adoption, exits recorded from history).
- Section 2.8: STOP and the 12 limit block entries only; how to stop everything; the two known limits (early Friday close; Monday to Thursday late entries).
- Section 3: 67 tests, groups 4 and 5, the current code scan lines, the mutation check with 78 versions.
- Section 4, 5, 6: what `run_bot.bat` does now; what was changed after Part 9; the new code has only run against the fake terminal.
- Section 7.3: the full start-up line; Friday from hour 19; the Friday 22:00 close.
- Section 7.4: the long note of outdated places is gone (they are corrected); after a crash or restart, start `run_bot.bat` again, also with a STOP file.
- Section 7.5: items 2, 3, 5, 7 corrected; new item 8 (what to expect on Friday).

Not changed: Step A, the parity test, the hash check of Part 9 in section 5, and the older reports and result files. Result files 10, 11 and 12 describe the state at their own time (for example, file 12 still says that `run_bot.bat` does not start the bot under STOP).

## 3. C:\goldbot

- It contains only an old Python environment: one folder `.venv`, 27,127 files, 590 MB. No project file is in it.
- No running program uses it. The project in `D:\Projects\gold-bot` has its own `.venv` and does not depend on it.
- The assistant's delete was refused by a safety rule of its tools ("this path is protected from removal"). Nothing was deleted and nothing was worked around.

To delete it by hand, in a Command Prompt:

```
rmdir /s /q C:\goldbot
```

## Still open

- The decisions listed in result files 11 and 12 under "please confirm" are not confirmed yet.
- The demo run is yours to do by hand, when the market is open: run guide, section 7 of `REPORT_PART9.md`.
- The Algo Trading button is off. The direction model has no proven edge; nothing here is a promise of profit.

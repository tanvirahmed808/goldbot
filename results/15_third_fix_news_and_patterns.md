# Result 15 - Third fix, patterns, take profit, first live demo trade

Date: 2026-12-28. Demo account (MetaQuotes-Demo), XAUUSD, 0.01 lot. No password or account number is in this file.

## 1. Summary

| Item | Result |
|---|---|
| Third fix of `bot.py` (exits are never held back) | done |
| Tests on the fake MT5 | **80 of 80 passed, 0 failed** |
| Mutation check (175 broken versions of the final code) | NOT FINISHED. A run on the final code of 2026-12-29 (175 broken versions, 26 of them for the break-even and profit-lock move) was started on 2026-12-29 and takes several hours; its result is not known at the time of writing. Two earlier runs were stopped when the code changed: 36 of 149 and 42 of 170 had finished, all of them caught |
| `order_send` calls | exactly two: `bot.py:1726` (`Bot.place_order`) and `bot.py:1782` (`Bot.close_position`) |
| `DRY_RUN` | **`False`** in `bot.py` line 104, changed on the owner's instruction on 2026-12-28 |
| Smoke test on the real demo account | passed: opened and closed 0.01 lot, cost -0.43 USD, 0 positions left |
| Bot in LIVE_DEMO mode | running since 2026-12-28 21:41 (PC time) |
| First live demo trade | closed on 2026-12-29 at its entry price, result -0.13 USD: BUY 0.01 lot from 3,590.15. It was ahead by about +21 USD at its best; at +20.64 the new break-even rule moved the stop loss to the entry (14:57 PC time), the price came back and the stop was hit. See results/18 |
| News features for the direction model | no improvement (51.31% to 50.99%) |
| Chart patterns and Fair Value Gaps, H1, H4, M15 | 12 strategies x 3 time frames: **none passed the back-test rule** |

The direction model and every pattern have **no proven edge**. The demo run tests the machinery. Nothing here is a promise of profit.

## 2. Third fix

What changed in `bot.py`:

- An exit is never held back by the "one decision per candle" key, by unreadable candles, by a failed
  reconciliation, or by a PC clock that runs behind. In those cases only new entries are blocked.
- An open trade in the database that MT5 cannot explain blocks new entries.
- An order that got no answer from the terminal now has the status `NO_ANSWER`. It is no longer called `REJECTED`.
- Only one live copy of the bot can run (lock file `data/bot.lock`).
- The nightly market break is server hours 23 and 0 (`NIGHT_BREAK_HOURS`).
- The day state is written in a safe order, and a decision cut off after its fill is completed at the next start.

Tests added (group 6, 9 tests): `test_h01` to `test_h09`.

One older assertion was changed, and this is not a weakening: `test_p12` expected the status `REJECTED` for
"no answer from the terminal"; it now expects `NO_ANSWER`, the more exact status.

Limits left on purpose: the bot does not close a position when the Algo Trading button is off or the terminal is
closed (it cannot). A position keeps its stop loss, and its take profit if it has one, on the server.

## 3. New options of the bot

| Option | Meaning | Default |
|---|---|---|
| `--strategy NAME` | `model`, or one of 12 pattern names. A pattern gives the direction only. No signal on a candle means no trade. | `model` |
| `--tp-r X` | take profit at X times the stop distance, sent in the same order as the entry | 2.0 |
| `--sl-usd X` | a fixed stop distance in USD of price. 0 means from the volatility model. | 0 |
| `--sl-atr X` | stop distance = X times ATR(14) of the closed H1 candles. Not together with `--sl-usd`. | 0 |
| `--hold-candles N` | time exit after N closed H1 candles. 0 = no time exit: the trade ends at take profit, stop loss or the weekend exit. Needs a take profit; then no entry on a Friday. | 4 |

A take profit on the wrong side of the price is refused (`REFUSED_BAD_TAKE_PROFIT`). A closing order never carries a
stop loss or a take profit. Tests added: group 7 (`test_i01`, `test_i02`, `test_i03`) and group 8 (`test_j01`, hold time and ATR stop).

Pattern names: `fibonacci_38.2`, `fibonacci_50.0`, `fibonacci_61.8`, `engulfing_with_trend`, `pin_bar_with_trend`,
`donchian_20_breakout`, `sma_20_50_cross`, `rsi_30_70_reversal`, `trend_pullback_sma`, `fvg_retest_with_trend`,
`fvg_retest_any_trend`, `fvg_momentum`.

## 4. Back-tests of the patterns (0.01 lot, costs included)

Rules fixed before the run. Pass rule: profit, profit in two thirds of the years, t above 3, better than a coin-flip side.

| Strategy | H1 2018-2026 net USD (t) | H4 2011-2026 net USD (t) | M15 2022-2026 net USD (t) |
|---|---|---|---|
| fibonacci_38.2 | -1,196 (-1.12) | -1,486 (-1.19) | +758 (0.76) |
| fibonacci_50.0 | -259 | -1,798 | -280 |
| fibonacci_61.8 | -4 | -2,552 (-3.11) | -237 |
| engulfing_with_trend | -246 | +1,175 (1.15) | +731 (0.72) |
| pin_bar_with_trend | -695 | +1,126 (1.03) | -92 |
| donchian_20_breakout | -612 | +973 | -1,645 |
| sma_20_50_cross | **+1,159 (1.72), 7 of 9 years** | -565 | -569 |
| rsi_30_70_reversal | -225 | +286 | -1,084 |
| trend_pullback_sma | -23 | +595 | -443 |
| fvg_retest_with_trend | +808 (1.01) | -200 | +265 (0.38) |
| fvg_retest_any_trend | +738 (0.84) | -380 | +170 (0.23) |
| fvg_momentum | +290 (0.26) | +72 | +288 (0.28) |

**No strategy passed on any time frame.** A high win rate is not a profit: `fibonacci_38.2` wins 54% of its H1 trades and loses money.

## 5. News features for the direction model

`REPORT_NEWS_SENTIMENT.md`. Seven features from the economic calendar (surprise of a release, gold's reaction).
Accuracy of the bot's model went from 51.31% to 50.99%. Verdict: no evidence that they help.
Not done: the volatility experiment and the independent verification of this study (the run hit a usage limit).
Result 16 has the later news work: how gold moves after each release, and today's news sentiment.

## 6. What was run on the real demo account (2026-12-28)

All on the owner's instruction ("dry run false kro r start kro", "real time trade lgao").

1. Algo Trading button switched on in the terminal.
2. Smoke test: BUY 0.01 at 3586.27 with a stop loss, closed at 3585.84. Spread cost 0.20 USD, round trip -0.43 USD, 0 positions left.
3. Bot started in LIVE_DEMO mode. First trade at 22:05 PC time: BUY 0.01, asked 3590.04, filled 3590.15 (slippage 11 points),
   stop loss 3570.51. The model's P(up) was 0.5091, which is a coin flip.
4. That trade was opened before the take-profit option existed. A take profit of 3629.43 (2 x the stop distance) was
   added to it by hand with a one-off change request. New trades get their take profit in the entry order.
5. The first live demo trade is closed on 2026-12-29 at its entry price, result -0.13 USD: BUY 0.01 lot from 3,590.15. It was ahead by about +21 USD at its best; at +20.64 the new break-even rule moved the stop loss to the entry (14:57 PC time), the price came back and the stop was hit. See results/18. See results/17 for the changes made since.

One incident: a test run of mine used all CPU cores and delayed one bot cycle by 9 minutes; the bot skipped that
candle's entry ("clock mismatch"). Heavy runs are now done at low priority. No order was affected.

## 7. Other things added

- `notify_telegram.py`: Telegram alerts for every trade. It needs a bot token and chat id in `telegram_config.json`
  (not provided yet). Test with `python notify_telegram.py --test`.
- Dashboard: see Result 16.
- Signal Pro app: its formula is not published and it has no verified track record. It was not taken apart.
  Only the public Fair Value Gap idea was implemented and tested (section 4).
- A 100-USD account: 0.01 lot of gold is too large for it. A 20-USD stop is 20% of the account. Use a cent account or stay on demo.

## 8. Still open

- Change the mql5.com password (it was pasted into a chat earlier).
- Delete the old folder `C:\goldbot` by hand.
- Keep the PC, the terminal and the `run_bot.bat` window on while the bot should run.

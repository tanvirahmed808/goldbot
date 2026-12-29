# Result 19 - Why the winning trade ended at a loss, the missed sell, and what was changed

Date: 2026-12-29. Account: MetaQuotes-Demo (demo), XAUUSD.

## 1. The complaint is correct

- The trade (BUY 0.01 from 3,590.15) was ahead by **29.27 USD** at its best: bid 3,619.42 at 08:42 server
  time (11:42 PC time). My earlier figure of "about 21 USD" was wrong; it was only what I had seen myself.
- It closed at the entry price with a result of **-0.13 USD** (0.00 on the price, -0.13 overnight swap).
- Three causes, all on my side:
  1. **The PC was asleep** from 23:55 to 14:41 PC time, so the bot was not running at the peak.
  2. **The take profit was too far.** This trade was opened with the old setting (target 2 x the stop,
     +39 USD). With the setting the bot runs now (target 1 x the stop, +19.64 USD) the take profit would
     have been hit and the trade would have closed about +19.6 USD.
  3. **No profit protection existed** when the peak came. The break-even rule was added 3 hours later.

## 2. What was changed

| Change | What it does | Checked how |
|---|---|---|
| The bot asks Windows to stay awake | While the bot runs in its loop, Windows does not go to sleep by itself. It does not help against a closed lid, the sleep button or a shutdown. | The log line shows Windows accepted the request. Not checked over a night yet. |
| Profit lock (`--lock-r`) | With break-even: the stop goes to the entry price **plus** a part of the risk, so a part of the profit is kept. | New test parts for long and short; 81 of 81 tests passed. |
| Running setting | Stop 2 x ATR, target 1 x the stop, up to 24 candles; at 1 x the risk the stop goes to entry + 0.3 x the risk. | Bot restarted with it; log confirms. |
| Dashboard | New field "Then keep, x risk" (default 0.3); break-even default 1. | API start message. |

With a target at 1 x the stop the take profit is reached at the same price as the lock trigger, so the lock
only acts if the take profit is set higher. It is on so that a wider target can never again give back a
whole 1 x risk profit. In the back-test this lock was neither better nor worse than a fixed stop on average
(result 18); it is a protection, not an edge.

## 3. The missed sell near 3,619

- The dashboard did show it: resistance at 3,621.82, and H1, H4 and D1 pointing down. The price turned at
  3,619.42 and fell about 29 USD. The bot's rule (SMA 20/50 cross) has no signal for that, and the bot was
  asleep.
- I wrote that kind of trade down as a fixed rule and tested it (`experiment_levels.py`): a rejection candle at
  a known swing high or low, with and without the trend, stop 0.5 x ATR beyond the level, target 1.5 or 2 x
  the stop, 4,482 signals in 8.5 years.

| Version | 2018-2022 net / win | 2023-2026 net / win / t |
|---|---|---|
| No trend filter, target 1.5 | -142 / 40% | -2,372 / 39% / -3.05 |
| No trend filter, target 2 | -193 / 36% | -2,389 / 34% / -2.93 |
| With the trend, target 1.5 | +163 / 42% | -1,509 / 39% / -2.89 |
| With the trend, target 2 | +243 / 38% | -1,570 / 34% / -2.87 |

- **None of the 4 passed.** In 2023-2026 the rule lost clearly, most of it in 2026.
- So this setup worked on 2026-12-29, but as a mechanical rule it loses. A person picks the good ones by
  looking at more than a rule can hold; the test cannot say whether a person's picks would win.
- The honest way to take such trades is a manual BUY / SELL button: the person decides, the bot does the
  lot size, stop loss, take profit and exit. That is not built; it needs a decision first.

## 4. State

- Bot running, LIVE DEMO, no open position. Balance 99,999.44.
- Tests: 81 of 81 passed. Send calls in `bot.py`: lines 1751, 1807, 1911.
- Mutation check restarted on the new code (175 broken versions); result pending.
- No rule has passed its back-test rule. No profit is promised.

Files: `bot.py`, `test_bot.py`, `dashboard.py`, `dashboard.html`, `experiment_levels.py` (new),
`data/levels_results.json`, `data/levels_output.txt`.

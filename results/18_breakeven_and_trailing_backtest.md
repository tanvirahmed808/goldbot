# Result 18 - "Improve it": is break-even or a trailing stop really better? Back-test, and what changed

Date: 2026-12-29, about 17:00 PC time. Account: MetaQuotes-Demo (demo), XAUUSD. Offline test; nothing was sent by it.

## 1. What happened to the live trade

- BUY 0.01 lot from 3,590.15. At its best it was ahead by about 21 USD.
- At 14:57 PC time it was ahead by 20.64 USD (more than 1 x its risk of 19.64), so the new break-even rule
  moved the stop loss from 3,570.51 to the entry price. This was the first real stop change; it was confirmed.
- The price came back and the stop was hit at the entry. Result: -0.13 USD.
- Without the move the trade would still have been open at about +2 USD two hours later. One trade proves
  nothing either way. That is why the rule was tested on past data.

## 2. The test (`experiment_manage.py`)

- 16 entry rules, H1 candles, stop 2 x ATR, at most 24 candles, costs included.
- Three targets: 2 x ATR (= 1 x the risk, what the bot runs), 3 x ATR and 4 x ATR.
- Ways to manage the stop: none (fixed stop), break-even at 0.5 x risk, break-even at 1.0 x risk,
  lock a small profit at 1.0 x risk, trailing stop 2 x ATR.
- Rule fixed before the run: a way is "better" only if, in both periods (2018-2022 and 2023-2026), the
  pooled result of the 16 rules is higher and at least 11 of the 16 rules are higher than with a fixed stop.
- The stop-moving simulator was checked against the project's own simulator: same 487 trades, same results.

## 3. Result: better in 0 of 10 cases

Pooled net result of the 16 rules in USD (0.01 lot), difference to the fixed stop of the same target:

| Target | Managing | 2018-2022 | Rules better | 2023-2026 | Rules better |
|---|---|---|---|---|---|
| 2 ATR | break-even at 0.5 | -818 | 6 of 16 | -256 | 8 of 16 |
| 2 ATR | trailing 2 ATR | -60 | 7 of 16 | -231 | 8 of 16 |
| 3 ATR | break-even at 0.5 | -278 | 6 of 16 | +301 | 7 of 16 |
| 3 ATR | break-even at 1.0 | -256 | 7 of 16 | -66 | 9 of 16 |
| 3 ATR | lock profit at 1.0 | +306 | 8 of 16 | -219 | 7 of 16 |
| 3 ATR | trailing 2 ATR | +155 | 6 of 16 | -943 | 8 of 16 |
| 4 ATR | break-even at 0.5 | -1,037 | 7 of 16 | +1,603 | 8 of 16 |
| 4 ATR | break-even at 1.0 | -549 | 4 of 16 | +435 | 7 of 16 |
| 4 ATR | lock profit at 1.0 | +88 | 7 of 16 | -376 | 7 of 16 |
| 4 ATR | trailing 2 ATR | -384 | 7 of 16 | +683 | 6 of 16 |

- No way of moving the stop is better in both periods. About half of the rules get better and half get worse
  each time, which is what chance looks like.
- Break-even at 0.5 x risk cuts the share of winning trades from about 50% to about 34%.
- For the rule the bot runs (`sma_20_50_cross`, target 2 ATR): fixed stop +270 and +658; break-even at 0.5
  -49 and +391; trailing +194 and +813. Mixed, not an improvement.
- With the target at 1 x the risk (the bot's setting), break-even at 1.0 can never act: the take profit is
  reached at the same price first.

One correction made during the work, stated openly: the first version of the script compared every way with
the 2 x ATR baseline and listed break-even at 1.0 for the 2 x ATR target. Its first run showed that case
equal to the baseline (for the reason above) and had a wrong "difference" column. The list and the column
were corrected before any result was used.

## 4. What was changed because of this

- The bot was restarted WITHOUT the break-even move (it could not act with this target anyway).
- The "Careful preset" on the dashboard sets break-even to 0, and the field's default is 0 (off).
  The option stays available; its tooltip states the back-test result.
- Nothing else was changed. No setting was tuned to the hold-out period.

## 5. Honest position

- A break-even or trailing stop feels safer, but on 8.5 years of data it did not earn more than a fixed stop.
- The wider targets look good in 2023-2026 only. Gold rose strongly in those years, and the same settings
  lose in 2018-2022, so that is not evidence of an edge.
- No rule has passed its back-test rule. No profit is promised.

## 6. State and open items

- Bot: running, LIVE DEMO, `sma_20_50_cross`, stop 2 x ATR, target 2 x ATR, up to 24 candles. No open position.
- Tests: 81 of 81 passed on the current `bot.py`.
- Mutation check: still running (27 of 170 finished, all caught). The PC must stay awake for it and for the bot.

Files: `experiment_manage.py` (new), `data/manage_results.json`, `data/manage_output.txt`, `dashboard.html`.

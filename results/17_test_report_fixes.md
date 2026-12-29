# Result 17 - Answer to the dashboard test report, and the fixes made

Date: 2026-12-28, about 23:35 PC time (20:35 server time). Account: MetaQuotes-Demo (demo), XAUUSD.
This answers the report "Gold Bot Terminal: test report and product roadmap", point by point.

## 1. State now

- The bot is running in LIVE DEMO mode with the "Careful preset": rule `sma_20_50_cross`, stop loss 2 x ATR,
  take profit at the same distance, time exit after 24 candles (it was 4 before).
- The open trade is unchanged: BUY 0.01 lot, entry 3,590.15, stop loss 3,570.51, take profit 3,629.43.
  Floating result at 23:28 PC time: -0.40 USD. The bot recognised it after the restart.
- Because of the new setting the bot now holds this trade for up to 24 H1 candles, not 4. It ends earlier
  at the stop loss, the take profit or the weekend exit.

## 2. High-priority findings

### 2.1 "Bot flipped from RUNNING to STOPPED" - cause found, fixed

- The tester did not cause it and it was not a crash. I stopped the bot at about 23:16 PC time to restart
  it with the Careful preset, and the restart failed.
- Cause of the failed restart: the Start button opened a window in which the bot never started.
  Two defects: `run_bot_custom.bat` had Unix line endings, and the window was started in a way that
  depended on how the dashboard itself had been started.
- The bot was down from about 23:16 to 23:23 PC time. In that time the position had only its stop loss
  and take profit on the broker's server. Nothing was traded.
- Fixes: both batch files rewritten with Windows line endings; the Start button now opens the bot's
  window directly. Tested for real: Stop then Start from the dashboard, the bot came up in 30 seconds
  (down for about 10 seconds during that test).
- The status is a real process check, not a staleness timer. The header now gives the reason when the
  bot is stopped, and a red bar plus a pop-up appear when it is stopped while a position is open.

### 2.2 "Take profit may not be on the order" - checked: it is on the position

- Read directly from the position in MT5: stop loss 3,570.51 and take profit 3,629.43 are both set on
  the broker's server.
- Why the logged order had no `tp`: this trade was opened before the take-profit option existed. The
  take profit was added afterwards with one separate change of the position.
- New trades carry stop loss and take profit in the entry order itself.
- The dashboard now says that both values are read from the position on the server, not from the log.

### 2.3 "Market bias numbers contradict each other" - fixed

- "0 up / 7 down" was a sum of weights, not a count of time frames, and M1 had weight 0. That was
  misleading.
- New formula: `score = sum(weight x direction) / sum(weight)`, from -1 to +1. Weights: M1 0.5,
  M5 1, M15 1, H1 2, H4 2, D1 2. The time frames that point up, down or flat are listed by name.
  At 23:28: score -0.65, down M15, H1, H4, D1; up M1, M5.
- The "3 buy / 0 sell" are entry rules that fired on the last H1 candle. Several are bounce rules that
  buy a falling market. They are now shown on their own line, marked "against the bias", and are no
  longer mixed into the score.
- Trade ideas that go against the bot's open position are now marked as such. The table header says
  they are signals only: the bot does not trade them.

## 3. Medium and low priority

| # | Finding | What was done |
|---|---|---|
| 4 | Three clocks, unlabelled | Decisions and Orders tables now show server time, like the chart. A line under the menu states the clocks: server UTC+2, this PC UTC+5. The log keeps the PC clock and is labelled. No selector yet. |
| 4 | 548-second clock mismatch in the log | One event only. A heavy test run of mine took the whole processor and delayed one bot cycle by 9 minutes. Heavy runs now use idle priority. The PC clock was not wrong. |
| 5 | Ideas table repeats one trade | One row per side. The rules that agree are listed inside the row. |
| 6 | "Hit rate 100%" from 3 signals | Below 30 signals it says "too few to say" and shows the count and the Wilson 95% range (3 of 3: 44% to 100%). |
| 7 | News tone polluted | Local-currency price pages and repeated stories are left out (29 pages and 4 repeats in the last fetch). CFTC rows of other markets are removed; the gold CFTC row stays. |
| 8 | Chart downloaded in full every 3 s | After the first load only the newest 2 candles are sent and merged. Still polling, not push. |
| 9 | Accessibility | The chart buttons and checkboxes moved out of the heading into a labelled toolbar. Table roles not done. |

## 4. Safety items

- Confirmation dialogs on Start and Stop: already there.
- Control endpoint: listens on 127.0.0.1 only, checks the request's origin, and now also needs a secret
  token that is created at each start of the dashboard. A request without it is refused (tested: 403).
- Demo banner: the header shows "DEMO ACCOUNT", or a red warning if the account is not a demo account.
  The bot itself refuses to trade on a non-demo account.
- "Close position now" button: not built. The dashboard is read-only by design; a button that sends an
  order needs a separate decision.
- Telegram alert: `notify_telegram.py` exists but needs a bot token and chat id, which were not given.

## 5. "Formulas to fix" table

| # | Status |
|---|---|
| 1 Stop, target and hold from one volatility measure | Done. Options `--sl-atr` and `--hold-candles`; the running setting is stop 2 x ATR, target 2 x ATR, up to 24 candles. |
| 2 Trade only when expected value is positive | Not done. The running rule is not the P(up) model any more. |
| 3 Triple-barrier label for the model | Not done. Needs a retrained model and a new back-test. |
| 4 ATR-based stop for the trade ideas | Partly. The 50-pip target was asked for, so it stays. Each idea now shows its stop in ATR of its chart and flags a stop under 1 ATR (M15: 0.4). |
| 5 Bias score | Done, see 2.3. |
| 6 News tone | Done: `tone = sum(s x e^(-age / 12 h)) / sum(e^(-age / 12 h))` after filtering and removing repeats. Last value -0.44. |
| 7 Multiple-testing correction | Not added to the Strategy lab. The last formula search already used a separate hold-out period. Nothing passes even without a correction. |
| 8 Hit rate with interval | Done for the signal check. Expectancy in R not added. |

## 6. Not done from the roadmap

Push updates (WebSocket or SSE), settings page, CSV export, equity curve with the floating trade,
mobile layout, installer and documentation, multi-symbol, running the bot as a Windows service.

## 7. Honest position on the strategy

- No rule has passed its back-test rule on any time frame. The Careful preset is the least bad
  candidate (hold-out 2023-2026: +657.54 USD, t 1.10, 4 of 4 years positive, but inside the range of
  random entries). It is not a proven edge.
- The trade ideas reached their target in 32% of back-test cases; break-even needs 36%.
- No profit is promised.

## 8. Checks run

- All API routes answer. Bias, ideas, headlines, hit rate and the chart update were read from the API
  and seen on screenshots of the Overview, News and Performance tabs.
- Start and Stop were tested through the control endpoint with the token, not by clicking in a browser.
- `bot.py` and `test_bot.py` were not changed by these fixes. Last full test run: 80 of 80 passed.
- Still running: the mutation run of the bot's tests (21 of 149 finished, all caught so far).

## 9. Files changed

`dashboard.py`, `dashboard.html`, `analysis.py`, `run_bot_custom.bat`, `run_bot_strategy.bat` (line endings).

## 10. Second round, 2026-12-29 (this replaces the "not built" items of sections 4 to 6)

State at 14:55 PC time: the bot runs in LIVE DEMO mode. The trade is still open: BUY 0.01 from 3,590.15,
floating about +16 USD, stop loss 3,570.51, take profit 3,629.43, 14 of 24 candles used.
The PC was asleep from 23:55 to 14:41, so the bot did not run in that time; the position had its
server-side stop loss and take profit.

### 10.1 Break-even option (asked for on 2026-12-29)

- New option `--breakeven-r X`, and a field "Break-even at, x risk" on the dashboard. Default 0 = off.
- Once the trade is ahead by X times its risk, the bot moves the stop loss to the entry price.
  The take profit stays. It only ever reduces the risk and only touches the bot's own position.
- The bot looks every 30 seconds. At most 5 stop changes per server day.
- Running now with X = 1. For the open trade that means: when the bid reaches 3,609.79 the stop loss
  goes from 3,570.51 to 3,590.15. It had not triggered at the time of writing (bid 3,606.71).
- Tests: 81 of 81 passed (one new test with 11 parts). The real terminal accepted the request in a
  dry check; no real stop change had been sent yet when this was written.
- Not proven to improve results, and not back-tested: it cuts some losers and also some trades
  that would have recovered.

### 10.2 Built in this round

| Item | What was done | How it was checked |
|---|---|---|
| Close position now | Button on the dashboard, with a confirmation dialog. It starts `close_now.py`, which uses the bot's own close function and all its gates. | Dry check only: the terminal accepted the close request. No real close was sent. |
| Push updates | Price, position and status are pushed once a second (server-sent events). Polling only when the stream is down. | 2 events received in 3 seconds. |
| CSV export | "Download CSV" for the trade history and the decisions. Ticket and account numbers are left out. | Both files downloaded and read. |
| Equity curve | The running trade is added as a ringed last point at its floating result. | Code only; not seen on a screenshot with closed trades (there are none yet). |
| Mobile layout | The page reflows under 760 px. | Screenshot at 430 px width. The news and table tabs were not checked at that width. |
| Settings | Read-only list of the bot's fixed limits. They are still changed in the code, with its tests. | Read from the API. |
| Multiple-testing correction | Strategy lab states the Bonferroni threshold: with 36 tests a rule needs t of at least 3.2. | Screenshot. No rule comes close (best t 1.72). |
| Bot independent of the dashboard | Restarting or stopping the dashboard no longer stops the bot. | Tested: the bot survived a forced stop of the dashboard. |

A mistake of mine in this round: one restart of the dashboard also stopped the bot for about
2.5 minutes (23:50 to 23:53 on 2026-12-28), because the bot's window was a child of the dashboard.
That is the defect the last row fixes.

### 10.3 Still not done

- Telegram alert: needs a bot token and a chat id.
- Expected-value entry filter and the triple-barrier model: both need new research and a back-test.
- Settings that can be edited on the page, multi-symbol, installer, user guide, Windows service.
- Table roles for screen readers.
- The mutation check of the new code (170 broken versions) is still running.

### 10.4 Files changed in this round

`bot.py`, `test_bot.py`, `close_now.py` (new), `dashboard.py`, `dashboard.html`, `REPORT_PART9.md` (new section 9).

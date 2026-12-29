# 20. BUY / SELL buttons and better signals (level setups + signal journal)

Date: 2026-12-29. Account: MetaQuotes demo, XAUUSD, 0.01 lot. No real money.

## 1. What was asked

"Build the buttons, but improve your signals." So: (a) BUY and SELL buttons on the dashboard, where a person
decides the direction and the bot does everything else; (b) better signals on the dashboard.

## 2. What was built

### 2.1 BUY / SELL buttons (Overview tab, card "Bot control", part "Trade by hand")

- Two buttons, BUY 0.01 and SELL 0.01, with two fields: stop loss in ATR of the H1 chart (default 2) and take
  profit as a multiple of the stop (default 1.5). A confirmation box shows the stop and target before anything is sent.
- A "Check only" box: the terminal is asked whether it would accept the order; nothing is sent.
- New script `manual_trade.py`. It has no send call of its own. It uses the bot's own order function, so all the
  bot's safety gates apply: demo account only, 0.01 lot, at most one open position, at most 12 orders per server
  day, stop loss inside the same request, check with the terminal first, STOP file, kill switch, daily loss limit,
  no entry near the Friday close.
- The trade is stored with the strategy name "manual" and carries the bot's magic number. The running bot then
  manages it like its own trade: profit lock (stop to entry + 0.3 x risk when ahead by 1 x risk), time exit,
  weekend exit. If the bot is not running, the answer says so in a warning.
- The dashboard itself still sends nothing. The send call is still in exactly three functions of `bot.py`.

### 2.2 Level setups (new table on the Overview tab)

The trade a person sees on the chart: sell at resistance, buy at support.

- Levels: the two nearest H1 swing highs above the price and swing lows below it.
- State of each level: FAR, NEAR (within 1 ATR), IN ZONE (within 0.25 ATR), REJECTED (the last closed M15
  candle touched the zone, closed back, and its wick is at least as long as its body).
- Each row gives entry (price now), stop loss beyond the level (level + 0.5 ATR), take profit at the next level
  on the other side (at least 1.2 x and at most 3 x the stop) and the reward : risk.
- Five checks, shown one by one: H1 + H4 + D1 trend agrees; M15 rejection candle; a real level gives enough
  room; no high-impact US news within 1 hour; stop between 0.5 and 2 usual H1 candles.
- Grade A = all 5, B = 4 with the trend, C = the rest. A trade against the trend is never better than C.
- Each row has its own BUY or SELL button that uses the row's stop and target.
- A pop-up appears when a grade A or B setup becomes REJECTED.

### 2.3 Signal journal (below the level setups)

- Every setup that reaches REJECTED is written down by itself, once per level in 6 hours, with its grade. This
  runs inside the dashboard once a minute, also when no browser is open. File: `data/signals.db` (the bot's
  database is only read).
- Each signal is scored later with the M1 candles: target first = WON, stop first = LOST (both inside one
  candle counts as LOST), neither after 24 hours = closed at the price. Cost: spread at the entry plus 0.06 USD.
- Shown per group (grade A and B, grade C, all): won of closed, 95% range of the hit rate, net USD at 0.01 lot,
  and the hit rate needed to break even. Under 30 closed signals the page says "too few to say".

## 3. What was checked

| Check | Result |
|---|---|
| `manual_trade.py --dry`, sell, stop 2 x ATR, target 1.5 x | terminal accepted (order_check retcode 0); nothing sent |
| `manual_trade.py --dry`, buy, stop 12 USD, target 20 USD | terminal accepted; nothing sent |
| Buttons through the dashboard (`sell_check`, `buy_check`) | same answers; text shown in the message box |
| Bad number in a field | refused: "Stop loss and take profit must be numbers." |
| Request without the page token | refused (403) |
| Open positions on the account after all checks | 0 |
| Full test suite | 81 of 81 passed, 0 failed; send trap 0 |
| Code scan for the send call | 3 call sites, all in `bot.py` (unchanged) |
| Screenshot of the Overview tab | buttons, level setups and journal are shown correctly |
| Header after a check | still "LIVE DEMO orders" (a check is not written as a bot decision) |

Not checked: a real manual order. No BUY or SELL was sent. The first real click is the owner's.
The path after a real fill (writing the trade into the database) was only checked against a copy of the database.

Mutation check of `bot.py`: not finished. A run of 175 broken versions was started on 2026-12-29 and takes
several hours. Two earlier runs were stopped when the code changed (36 of 149 and 42 of 170 finished, all caught).

## 4. Honest limits

- A mechanical "rejection at a level" rule LOST in the back-test of 2018 to 2026 (`results/19`: hold-out years
  -2,372 USD, t -3.05, for the main variant). The new grades add a trend filter and a news filter. Whether that
  helps is NOT known. The grade is a checklist, not a forecast.
- The signal journal is the measure that counts from now on. It has 1 open signal and 0 closed ones today.
  It needs at least 30 closed signals before its hit rate means anything.
- At the moment of the check all four setups were grade C (the nearest one is a BUY against a market that is
  down on every time frame).
- No rule of this project has passed a back-test. The buttons make the person the decision maker; the bot only
  keeps the risk fixed. No profit is promised. Demo account only.

## 5. How to use it

1. Open http://127.0.0.1:8765 (the dashboard must run; the bot should run too, so the trade is managed).
2. Tick "Check only" and press BUY or SELL once to see the stop and target without sending.
3. Untick it. Press BUY 0.01 or SELL 0.01 (or the button in a level-setup row) and confirm.
4. The trade appears under "Running trades". "Close position now" closes it by hand.

## 6. Files

- New: `manual_trade.py`, `data/signals.db`, this report.
- Changed: `dashboard.py` (buy / sell actions, journal, level setups in the analysis), `dashboard.html`
  (buttons, two new tables), `analysis.py` (`level_setups`), `REPORT_PART9.md` (sections 9.1, 9.2, new 9.4),
  `results/15_third_fix_news_and_patterns.md` (mutation line).
- Not changed: `bot.py`, `test_bot.py`.

## 7. Addendum, 2026-12-29 evening

- **First real manual trade.** The owner pressed BUY 0.01 on a grade C level setup (against the trend on H1, H4
  and D1) at 14:47 server time: entry 3,589.30, stop 3,577.99, target 3,611.76. The stop was hit; result about
  -11.31 USD. Balance 99,988.13. The order path worked as built (filled, stored as "manual", held by the bot).
  Gold then fell to about 3,553.
- **Why the bot looked dead.** The PC went to sleep again (19:02 to 21:57 PC time). Windows gives the reason
  as "Battery": the laptop runs on battery and Windows puts it to sleep when the battery is low. The bot's
  request to stay awake cannot stop that. The charger must stay plugged in.
- **Why the bot opened nothing by itself.** Its rule (SMA 20/50 cross on H1) fires about 2 to 3 times a week.
  The last cross was on 2026-12-28 13:00 server time, before the bot was switched to this rule.
- **Added: paper trades of all 12 entry rules.** Every H1 signal of every rule is written down at the moment
  the candle closes and scored later (stop 2 x ATR, target the same distance, costs included). Nothing is
  sent. A rule should get the demo account only after 30 or more closed paper trades with a net result above
  zero. Checked with made-up signals on a copy of the journal; no real signal has been recorded yet.
- **Added: stronger warning** in the BUY / SELL confirmation box: it now names the failed checks and says
  when the trade goes against the market bias.
- The two level-setup signals in the journal (both BUY, grade C) are closed: both LOST (-13.03, -15.58 USD on paper).
- No trade was forced. No rule has an edge that was shown; opening trades just to be active would only add costs.
- The code was pushed to the owner's GitHub repository (branch main). Market data, logs and the local
  databases are left out.

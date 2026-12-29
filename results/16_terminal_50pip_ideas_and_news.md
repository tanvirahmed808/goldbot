# Result 16 - Professional terminal, analysis from the 1-minute chart, 50-pip ideas, news

Date: 2026-12-28. Demo account (MetaQuotes-Demo), XAUUSD, 0.01 lot. No password or account number is in this file.

## 1. What was asked

1. Make the bot look and work like a professional product, with proper analysis.
2. Analyse from the 1-minute candle upwards, and show any trade that can be taken for a 50-pip profit.
3. Keep news sentiment: research online what the news says now, and how the chart behaves after news.

## 2. What was built

### The terminal (dashboard)

Start it with `python dashboard.py`, then open `http://127.0.0.1:8765` in a browser. It runs on this PC only.
It reads from the MT5 terminal and from the bot's database. **It cannot send an order**; only `bot.py` can.

| Tab | What it shows |
|---|---|
| Overview | Live price, spread, balance, equity. Candle chart (M1, M5, M15, H1, H4, D1) with moving averages, support and resistance, Fibonacci levels, Fair Value Gaps, and the entry, stop-loss and take-profit lines of the open trade. Running trades with live profit or loss. Market bias gauge. Start / pause / stop buttons with strategy, stop loss and take profit. The 50-pip idea list. |
| Market analysis | Trend, RSI, momentum, ATR and volatility on M1, M5, M15, H1, H4 and D1. The signal of each of the 12 strategies. Support, resistance, daily pivots, Fibonacci levels, open Fair Value Gaps. The bot's own model reading. |
| News | Gold headlines of the last 2 days with their tone. Next US releases with the usual size of gold's move after each. The last releases and what the chart did after them. A table of 36 release types over 2022-2026. |
| Performance | Net result, win rate, profit factor, expectancy, average win and loss, drawdown, equity curve, results per strategy, full trade history, signals right or wrong. |
| Strategy lab | Back-test table of every strategy on H1, H4 and M15, with costs. |
| Activity & log | Every decision, every order, the bot's log. |
| TradingView | The TradingView chart (OANDA prices, not the bot's broker). |

Pop-ups appear for every new trade, every fill and every new 50-pip idea with 2 or more stars (M5 and M15).

New files: `dashboard.py` (rewritten), `dashboard.html`, `analysis.py`, `run_bot_custom.bat`, `pull_m1_m5.py`,
`experiment_scalp.py`, `news_reaction.py`, and the data files they write. `bot.py` and `test_bot.py` were **not**
changed for this part.

### 50-pip ideas

"50 pips" is taken as **5.00 USD of price** (1 pip of gold = 0.10). At 0.01 lot that is 5.00 USD.

The terminal scans the last 3 closed candles of M1, M5 and M15 with all 12 rules. For each rule that fired it shows:
side, entry at the current price, take profit 50 pips away, stop loss 25 pips away, whether it goes with the H1
trend, the room to the next H1 support or resistance, and how the same rule did in the back-test.

The bot does **not** take these trades by itself. The bot decides once per closed H1 candle. To give its own trades a
50-pip target, start it from the terminal with stop loss `5` and take profit `1` (5.00 USD stop, 5.00 USD target),
or stop loss `2.5` and take profit `2`.

## 3. Does a 50-pip target make money? Back-test result: no

`experiment_scalp.py`, rules fixed before the run. 144 combinations: 3 time frames (M1, M5, M15) x 12 entry rules
x 2 stops (5.00 and 2.50 USD) x with or without an H1 trend filter. Target 5.00 USD, time limit 4 hours,
costs 0.21 USD per trade.

| Time frame | Data | Result |
|---|---|---|
| M1 | 99,000 candles, 2026-09-11 to 2026-12-28 | all 48 combinations lose |
| M5 | 99,000 candles, 2025-07-23 to 2026-12-28 | all 48 lose |
| M15 | 99,000 candles, 2022-10-06 to 2026-12-28 | all 48 lose |

- **0 of 144 combinations ended above zero.** None passed the rule.
- With a 1 : 1 stop the target was reached in 46% to 51% of trades. With a 2 : 1 target it was reached in 30% to 35%.
  A random entry gives 50% and 33%. So the rules pick winners no better than chance, and the costs make the total negative.
- Example, M1, no filter, stop 5.00: `sma_20_50_cross` 1,600 trades, 50.6% reached the target, net -257.88 USD;
  `fibonacci_38.2` 3,571 trades, 49.1%, net -1,096.48 USD.
- Known bias: if stop and target are both inside one candle, the stop is counted first. That makes the M5 and M15
  numbers too pessimistic. M1 has almost none of that and is the fairest test. It still loses.
- Limit: the M1 data is only 3.5 months. That is all the terminal provides.

So the 50-pip list is a list of candidates to look at. It is not a list of winning trades, and nothing here
promises a profit.

## 4. How gold behaved after US news (our own data)

`news_reaction.py`: every HIGH-importance US release in the MT5 calendar, against M15 candles 2022-10 to 2026-12.
Moves are medians, in USD of price. "Quiet" is the usual 15-minute move at the same hour on any day.

| Release | Releases | Move in 15 min | Quiet 15 min | Move in 60 min | Range in 60 min | 1-in-10 move, 60 min | First move carried on |
|---|---|---|---|---|---|---|---|
| FOMC press conference | 34 | 8.85 | 1.09 | 16.96 | 26.68 | 37.44 | 59% |
| Nonfarm payrolls | 48 | 10.02 | 1.69 | 11.56 | 24.93 | 47.81 | 42% |
| CPI | 50 | 9.62 | 1.69 | 10.15 | 22.69 | 29.14 | 50% |
| Fed interest rate decision | 34 | 6.69 | 1.09 | 9.22 | 24.88 | 40.71 | 53% |
| Fed Chair Powell speech | 35 | 3.43 | 1.53 | 7.54 | 15.08 | 15.24 | 49% |
| GDP q/q | 48 | 4.81 | 1.69 | 6.18 | 15.95 | 23.59 | 58% |
| Initial jobless claims | 212 | 4.24 | 1.69 | 5.62 | 13.06 | 17.37 | 54% |
| PPI m/m | 50 | 4.71 | 1.69 | 5.41 | 14.28 | 17.03 | 50% |
| Retail sales m/m | 51 | 4.64 | 1.69 | 4.46 | 13.06 | 14.54 | 41% |

The full table of 36 releases is in `data/news_reaction_output.txt` and on the News tab.

What it says:

- **The size of the move is reliable.** Payrolls, CPI and the FOMC move gold 5 to 8 times more than a normal
  15 minutes. A 50-pip (5.00 USD) stop is inside the normal first-15-minute move of these releases.
- **The direction is not.** After the first 15 minutes the move carried on about half the time (39% to 63%
  by release). That is a coin flip.
- **Surprise:** when payrolls came in above the forecast, gold fell in the first 15 minutes 71% of the time (48 releases).
  For average hourly earnings 74% (34). For most other releases it is near 50%. This is known only after the number
  is out, when the spread is wide and the first move has already happened.
- Earlier test (Result 15, `REPORT_NEWS_SENTIMENT.md`): adding news features to the direction model did not improve
  it (51.31% to 50.99%).

Practical use: the terminal warns before a HIGH release and shows the usual move size. The sensible rule is not to
open a trade just before payrolls, CPI or the FOMC, not to guess the direction.

## 5. News sentiment now (online research, 2026-12-28)

Tone: **bearish in the short term, mixed for 2027.** The terminal's own headline count agrees: of 25 gold headlines,
11 falling, 1 rising, 13 neutral.

Reported facts:

- Gold fell about 1% to roughly 3,585-3,605 USD, below 3,600. Reuters headline: "Gold slides over 1% as strong dollar, Fed hike bets weigh".
- Third weekly loss in a row. About 16% down this year, the worst year since 2013.
- Fed: FXStreet reports rates at 4.00-4.25% after 50 bp of hikes this year, and a January hike priced at 82-85%.
- Dollar index about 106.4, its strongest year since 2022.
- US strikes on Cuba did not lift gold; the dollar took the safe-haven demand (Kitco).
- World Gold Council: 1.6 billion USD of ETF outflows in November.

Opinions: FXStreet's analyst is bearish near term (support 3,600, 3,568, 3,427). GraniteShares expects new record
highs in 2027.

Next events (US Eastern time): FOMC minutes Wed 30 Dec 14:00. Nonfarm payrolls Fri 8 Jan 08:30. CPI Wed 13 Jan 08:30.
FOMC decision 27 Jan 14:00. The week is thin because of the New Year holiday.

Published research on gold after news:

- Academic studies (Cai, Cheung and Wong 2001; Elder, Miao and Ramchander; Smales and Yang 2015) agree that
  employment, CPI and GDP move gold most, and that the reaction is fast.
- A trader's study on MQL5 (low to medium reliability) found the median largest move in 30 minutes: payrolls 0.94%,
  FOMC press conference 0.93%, CPI 0.72%. It found the spread about 8 times normal in the release minute.
- The same study found the first payrolls move continued in only 10 of 30 cases. Our own figure is 42% of 48.

Caveat: the Reuters and CNBC points come from search summaries of syndicated copies, not the original pages.

Sources:

- https://www.fxstreet.com/news/gold-heads-for-a-dismal-end-to-2026-amid-hawkish-fed-outlook-strong-us-dollar-202612281106
- https://www.cnbc.com/2026/12/28/gold-price-today-metals-federal-reserve.html
- https://www.brecorder.com/news/40455588/gold-slips-as-firm-dollar-fed-rate-hike-bets-weigh
- https://www.gold.org/goldhub/research/gold-etfs-holdings-and-flows/2026/12
- https://www.bls.gov/schedule/2027/01_sched_list.htm
- https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm
- https://ideas.repec.org/a/wly/jfutmk/v21y2001i3p257-278.html
- https://www.mql5.com/en/blogs/post/786266
- https://fxstreet.com/analysis/us-october-nonfarm-payrolls-preview-analyzing-gold-prices-reaction-to-nfp-surprises-202311021000

The headline list in the terminal comes from the public Google News feed (search words "gold price"). The tone is
a simple count of rising and falling words. It is crude.

## 6. "Improve the formulas more": a wider search, done the honest way

`experiment_improve.py`. Method fixed before the run:

1. Development period 2018-2022: 192 formulas were tried and ranked (16 entry rules x 4 trend filters x 3 exit
   brackets). Four entry rules are new: London-open break of the Asian range, 20-day momentum at 09:00,
   RSI(2) pull-back, Bollinger squeeze break-out.
2. Hold-out period 2023-2026: only the 3 best formulas of the development period were run on it, once.
3. Pass rule on the hold-out: profit, t-statistic above 2.5, profit in 3 of 4 years, better than a coin-flip side.

Development: 32 of 192 formulas ended above zero. The best had t = 2.05, which is what luck alone gives when 192 are tried.

| Formula (hold-out 2023-2026) | Trades | Win rate | Net USD | t | Years in profit | Coin-flip 95% | Result |
|---|---|---|---|---|---|---|---|
| SMA 20/50 cross, with the 20-day move, stop 1.5 ATR, target 3 ATR | 226 | 38.5% | +45.42 | 0.13 | 1 of 4 | 494.39 | did not pass |
| SMA 20/50 cross, with the 20-day move, stop 2 ATR, target 2 ATR | 226 | 54.0% | +85.17 | 0.22 | 3 of 4 | 473.82 | did not pass |
| SMA 20/50 cross, no filter, stop 2 ATR, target 2 ATR | 422 | 53.6% | +657.54 | 1.10 | 4 of 4 | 905.31 | did not pass |

**None of the three passed.** The good development results did not repeat strongly enough.

The least bad candidate is the plain SMA 20/50 cross with stop 2 ATR and target 2 ATR: profit in all 4 hold-out
years and 3 of 5 development years, but t = 1.10 and below the coin-flip bar. That is not proof. It is the most
reasonable rule to watch on the demo account: start the bot with strategy `sma_20_50_cross` and take profit `1`.

What this means, plainly: I have now tested more than 350 formula variants on gold from M1 to H4. More formulas will not
create an edge that the data does not show. What can honestly improve results is risk handling (small fixed stop,
no trade before big news, low costs), and a long demo record of one fixed rule.

## 7. Candle reader: which candle formed and why

New on the Market analysis tab, and in the chart's tool-tip when the mouse is on a candle.

- It names the newest closed candle of M1, M5, M15, H1, H4 and D1, and the last 6 H1 candles: doji, dragonfly and
  gravestone doji, hammer, hanging man, shooting star, inverted hammer, marubozu, spinning top, inside bar,
  bullish and bearish engulfing, morning and evening star, three white soldiers, three black crows.
- For each candle it says what happened inside it (for example "Opened 3596.20, dipped to 3584.20 and came back,
  closed 3590.39"), how big it was against the usual candle, whether it reached a support or resistance level and
  held or broke it, whether it crossed a moving average, and whether a HIGH news release came out during it.
- It gives the usual reading of the pattern.

**Why it formed.** For every candle the terminal collects measurable evidence and ranks it (1 to 3 dots):

- US news releases inside the candle, with the surprise (actual against forecast) and whether gold reacted the usual way;
- the US dollar in the same candle (EURUSD, USDJPY), silver, and US stocks (US500);
- levels: a break of the 20-candle high or low, a failed break (stop hunt), yesterday's high and low, support and
  resistance known before the candle, round numbers;
- trading activity against the usual, and session opens (London, New York);
- what the press wrote during the candle.

The answer reads, for example: "Most likely: US dollar, together with Failed break (stop hunt)". A quiet candle is
called an ordinary candle; a big candle with no evidence is called "no visible cause". Click any candle on the chart
to get the answer for that candle.

Limit: the reader explains what can be seen on the chart and in other markets. The true cause of a candle is the orders behind it,
which nobody outside the market can see. And in the back-tests (Result 15) candle patterns alone did not beat a coin flip.

## 8. What is not proven

- No strategy, on any time frame from M1 to H4, has passed its back-test rule. The analysis describes the market.
  It does not predict it.
- The bot runs on a demo account. Nothing here is a reason to trade real money.
- The terminal was checked by calling each data route and by screenshots of four tabs. The Start and Stop buttons
  of the new version were not clicked in this session, because the bot is running with an open trade.

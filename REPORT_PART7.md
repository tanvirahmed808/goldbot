# Gold Bot – Report Part 7: Risk management rules, tested and simulated

Date: 2026-12-24
Data and costs: MetaQuotes-Demo server (demo). No MT5 connection was used and no order was placed in this part.
Scripts: `risk.py` (the rules), `test_risk.py` (28 tests), `simulate_risk.py` (the simulation).
Inputs: Part 1 logistic direction predictions, Part 5 gradient boosting volatility predictions, Part 2 cost assumptions. The risk settings are the ones in the brief and were not changed after seeing results.

## Verdict

**The rules do what they were built to do: they keep each loss close to its intended limit. They do not make the strategy profitable, and with these settings the account hits the kill switch in every run.**

**The direction signal has no proven edge (Parts 1 to 4). A negative expected result after costs is therefore normal here, and it is what the simulation shows.** Nothing in this report is a profit claim.

| Case | Trades | Final equity | Max drawdown | Worst trade | Worst day | Kill switch |
|---|---|---|---|---|---|---|
| 1. Logistic, fixed 0.01 lot, no stop (Part 2 setup) | 8,542 | 9,164.87 USD (-8.35%) | 12.45% | 2.48% | -4.22% | not used; equity fell below 9,000 on 2026-02-04 |
| 2. Logistic with the risk rules | 675 | 8,963.50 USD (-10.36%) | 12.63% | 0.51% | -1.74% | fired 2021-06-17 |
| 3. Random direction (seed 42) with the risk rules | 387 | 8,984.19 USD (-10.16%) | 12.38% | 0.52% | -2.19% | fired 2021-04-09 |
| 4. 1,000 random runs with the risk rules | 523 (median) | 8,988 USD median; 8,954 to 9,000 | 12.08% median; 24.40% worst | 0.74% worst of all runs | -2.46% worst of all runs | fired in 1,000 of 1,000 runs |

Worst trade and worst day are in percent of equity. Starting equity is 10,000 USD in every case.

### Do the rules keep losses inside the intended limits?

Yes, with small overshoots that all have a simple cause.

| Limit | Intended | Worst in the four cases | Worst in the extra check (all years) | Why it can be exceeded |
|---|---|---|---|---|
| Loss per trade | 0.5% of equity | 0.74% | 0.99% | Costs are not part of the lot size; the price can open beyond the stop after the daily break |
| Loss per day | 2% of start-of-day equity | 2.46% | 2.45% | The limit is checked before a trade opens, so the last trade of the day can add its own loss |
| Kill switch | 10% below starting equity | 10.46% | 10.44% | Same reason: the trade that crosses the level adds its own loss |
| Notional | 2 x equity | 2.00 x | same code | Never exceeded |
| Open trades | 1 | 1 | same code | Never exceeded |
| Entries in server hours 23, 0, 1 | none | none | same code | Never happened |

The last three rows were checked directly on the saved trades of cases 2 and 3. All other runs go through the same functions, but their trades were not checked one by one.

**Did any single trade lose more than 1% of equity? No.** Not one of the 685,187 trades in the 1,000 random runs, and none in cases 2 and 3.

- **Ordinary stop exits** lose a little more than 0.5% because the lot size ignores costs. In case 2 the 106 stop exits lost a median of 0.46% and at most 0.51%; costs added a median of 2.3% on top of the planned loss. In the 1,000 runs, 2.3% of all trades lost more than 0.5%.
- **Gaps are the only source of clearly larger losses.** The largest loss in the four cases, 0.74%, was a long trade entered at 22:00 on 2022-06-13 and held over the daily break; the market reopened below the stop, which cost an extra 0.25% of equity.
- **In the extra check on 2025 and 2026 data the worst trade was 0.99%**, again a gap over the daily break. That is just under 1%, and nothing in the rules would stop a larger gap from going over it.

By contrast, case 1 without rules had 22 trades that lost more than 1% (20 of them in 2026), a worst trade of 2.48% and a worst day of -4.22%, both on 2026-01-30.

### What the rules do NOT fix

1. **They do not create an edge.** The rules limit how much one trade, one day or the whole account can lose. They cannot turn a coin flip into a profit. All 1,000 random runs and the logistic run ended at the kill switch.
2. **Costs decide the result.** In case 2, costs were 898.83 USD of the 1,036.50 USD lost (87%). In the 1,000 random runs the mean was 904 USD of costs out of 1,014 USD lost.
3. **With these settings the rules lose money faster than the Part 2 setup, not slower.** Risking 0.5% per trade meant a median lot of 0.05 in 2021, about 0.95 times equity in gold, against 0.18 times for the fixed 0.01 lot. Five times the size means five times the costs. Case 2 lost 10% in five and a half months; case 1 lost 8.35% in six years.
4. **The kill switch is measured from the starting equity, not from the highest equity.** A run that first rises can give back much more than 10%. The largest peak-to-trough drawdown in the 1,000 runs was 24.4%, in a run that had reached 11,900 USD first; 142 runs had a drawdown above 15%.
5. **A stop is not a guarantee.** Gaps over the daily break fill beyond the stop. Weekend gaps were never tested, because candles whose 4-candle horizon crosses a long gap have no prediction at all (the Part 1 dataset rule), so no trade was ever held over a weekend.
6. **Slippage on stops is a fixed 3 points per side**, the Part 2 assumption. In a fast market a stop can fill much worse.
7. **The minimum lot is too coarse for a 10,000 USD account in 2026.** In the extra check, 14% of signals in 2026 could not be traded because even 0.01 lot would risk more than 0.5%, and the median lot was 0.01.
8. **Hourly candles hide the order of events inside a candle**, and stops are checked on the candle prices as stored. In real trading a short is stopped on the ask price, which is one spread higher, so shorts would be stopped slightly more often than simulated.
9. **The daily limit resets at server midnight and counts closed trades only.** Two bad days in a row can lose about 5% in under 48 hours.

## Step A: the rules (`risk.py`)

All settings are in one `RiskConfig`. No function in the file calls MT5.

| Setting | Value |
|---|---|
| Risk per trade | 0.5% of current equity |
| Stop distance | 1.0 x predicted range of the next 4 candles in USD = exp(gradient boosting prediction) x close; at least 3 x spread = 0.45 USD |
| Exit | Stop loss, or time exit at the close of candle t+4, whichever comes first. No take profit |
| Max open trades | 1 |
| Max daily loss | 2% of the equity at the start of the server day; then no new trades until the next server day |
| Kill switch | No new trades once equity is 10% below starting equity; never resets |
| Max notional | 2 x equity |
| Blocked hours | Server hours 23, 0 and 1 |

| Function or object | What it does |
|---|---|
| `position_size(equity, stop_distance_usd, cfg, symbol_info)` | Lot size, rounded down to the volume step. Returns 0.0 if the minimum lot would risk more than allowed, if the notional cap is below the minimum lot, or if any input is zero, negative, NaN or infinite |
| `explain_position_size(...)` | Same calculation, also returns the reason (used to count skipped signals) |
| `stop_distance(predicted_range_usd, spread_usd, cfg)` | 1.0 x predicted range, at least 3 x spread; NaN for bad input |
| `can_open_trade(state, now, cfg)` | Returns (True or False, reason). Checks, in this order: kill switch, daily loss limit, max open trades, blocked hours. Does not change the state |
| `RiskState` | Tracks equity, start-of-day equity, open trades and the kill switch |

Sizing arithmetic: loss if the stop is hit = stop distance x contract size (100 ounces) x lots. Example: equity 10,000 USD, stop 10 USD. Risk = 50 USD. One lot loses 10 x 100 = 1,000 USD. Lot size = 50 / 1,000 = 0.05.

## Step B: tests (`test_risk.py`)

**28 of 28 tests passed, 0 failed.** The full output is at the end of this report.

| Group | Tests | What is covered |
|---|---|---|
| Position size, normal cases | 01 to 04, 15 | Arithmetic shown in a comment; rounding down to the step (0.0833 gives 0.08, 0.0998 gives 0.09); a step that floating-point arithmetic would lose (0.29 must not become 0.28); a symbol with a 0.10 step; smaller equity gives a smaller lot |
| Position size, refusals | 05, 06, 08 | Minimum lot too risky gives 0; minimum lot exactly at the limit is allowed; notional cap below the minimum lot gives 0 |
| Position size, safety | 07, 09, 14 | A 0.45 USD stop gives 0.10 lot, not 1.11 lots (notional cap); contract size 100 is used, so 0.05 lot is returned, not 5.0; a grid of 336 combinations never exceeds the risk or the notional limit and is always a multiple of the step |
| Bad inputs | 10 to 13, 16 | NaN, infinite, None, zero and negative inputs give 0, including two negatives together; bad symbol data gives 0; bad stop-distance input gives 0 |
| Stop distance | 16 | Normal value and the 3 x spread minimum |
| Open-trade rules | 17 to 19 | A fresh state may trade; a second trade is blocked while one is open; hours 23, 0, 1 are blocked and hours 2, 12, 22 are not |
| Daily loss limit | 20 to 23 | Blocks at 2%; resets on the next server day with a new start-of-day equity; is measured from the start of the day; losses on two days do not add up |
| Kill switch | 24 to 26 | Fires at exactly 10% below the start; never resets, not even if equity is back above the start; blocks even if the flag was never set |
| Other | 27, 28 | `can_open_trade` does not change the state; the settings equal the ones in the brief |

## Step C: simulation (`simulate_risk.py`)

**Setup.** Starting equity 10,000 USD. 33,751 signals (candles with both predictions) from 2021-01-04 to 2026-12-24. Entry as in `backtest.py`: decide at the close of candle t, enter at the open of candle t+1.

**Stop handling.** The stop price is the entry price minus (long) or plus (short) the stop distance. Candles t+1 to t+4 are walked in order:

- a later candle opens beyond the stop: exit at that open ("gap");
- the candle's low (long) or high (short) crosses the stop: exit at the stop price ("stop");
- otherwise: exit at the close of candle t+4 ("time").

**Costs.** The Part 2 assumptions from `data/broker_info.json`, scaled by the lot size: spread 0.15 USD per ounce (tripled if the entry or exit candle is in server hours 23, 0 or 1), slippage 0.03 USD per ounce per side on every exit including stops, swap per night held (long -0.126, short -0.046 USD per ounce), commission 0.

**Predicted range, which is the stop distance.** Median 10.76 USD over the whole period, but it changes a lot by year:

| Year | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| Median predicted 4-candle range, USD | 7.66 | 8.10 | 7.67 | 10.47 | 18.80 | 35.10 |

**Choices the brief left open.** All were fixed before the first run.

| Choice | What was done |
|---|---|
| When is a signal considered | Every candle with a prediction is a signal. While a trade is open, the "max open trades" rule blocks it. After a stop-out, the next signal may be taken at the close of the candle in which the stop was hit |
| Time used for the rules | The entry time (open of candle t+1) |
| Equity and price used for the lot size | Equity and close price at the decision |
| Costs in the lot size | Not included: risk = stop distance x lots x 100 |
| Day a result belongs to | The server day on which the trade closes |
| Order of checks | Risk rules, then the 6-hour gap rule of `backtest.py`, then the lot size |
| Random direction | One coin per candle from numpy `default_rng(seed)`; case 3 uses seed 42, case 4 seeds 0 to 999 |
| Exit time of a stop | The start of the candle in which it was hit (the minute is unknown) |

### Case 1: logistic direction, fixed 0.01 lot, no stop

This is `backtest.simulate` from Part 2, unchanged. It reproduces Part 2 exactly: 8,542 trades, net -835.13 USD.

| Item | Value |
|---|---|
| Trades taken | 8,542 (no rules, so nothing is skipped by a rule) |
| Stopped out | 0% (no stop) |
| Lot size, min / median / max | 0.01 / 0.01 / 0.01 |
| Loss per losing trade, % of equity: median / 95th percentile / worst | 0.047% / 0.324% / 2.480% |
| Trades that lost more than 0.5% / more than 1% | 93 / 22 |
| Worst day | -4.218% (2026-01-30) |
| Days with a loss of 2% or more | 4 (no limit was applied) |
| Kill switch | Not used. Lowest equity 8,834.88 USD; the 9,000 USD level was first reached on 2026-02-04 |
| Max drawdown | 12.45% |
| Final equity | 9,164.87 USD (-8.35%) |
| P&L split | Gross +1,404.54; spread -1,618.50; slippage -512.52; swap -108.65; net -835.13 USD |

| Year | Trades | Net USD | Equity at start | Equity at end | Return |
|---|---|---|---|---|---|
| 2021 | 1,430 | -88.09 | 10,000.00 | 9,911.91 | -0.88% |
| 2022 | 1,436 | -306.32 | 9,911.91 | 9,605.59 | -3.09% |
| 2023 | 1,430 | -173.73 | 9,605.59 | 9,431.87 | -1.81% |
| 2024 | 1,441 | +183.78 | 9,431.87 | 9,615.65 | +1.95% |
| 2025 | 1,431 | -171.85 | 9,615.65 | 9,443.80 | -1.79% |
| 2026 | 1,374 | -278.93 | 9,443.80 | 9,164.87 | -2.95% |

A fixed 0.01 lot is a small position in 2021 and a much riskier one in 2026, because the price and the volatility both rose. The worst trade was a long entered on 2026-01-30 at 5,438.40 and closed four candles later at 5,196.47: -242.14 USD on 0.01 lot. All 22 trades that lost more than 1% fall in 2025 (2) and 2026 (20).

### Case 2: logistic direction with the risk rules

| Item | Value |
|---|---|
| Signals | 33,751 |
| Trades taken | 675 |
| Skipped: kill switch | 31,165 |
| Skipped: daily loss limit | 0 |
| Skipped: max open trades | 1,850 |
| Skipped: blocked hour | 61 |
| Skipped: gap over 6 hours in the holding period | 0 |
| Skipped: minimum lot would risk too much | 0 |
| Skipped: notional cap below minimum lot | 0 |
| Lot size decided by | Risk rule 666 trades; notional cap 9 trades |
| Exits | Time 569; stop 106; gap beyond the stop 0 |
| Stopped out | 15.7% of trades |
| Lot size, min / median / max | 0.01 / 0.05 / 0.11 |
| Loss per losing trade, % of equity: median / 95th percentile / worst | 0.200% / 0.491% / 0.514% (362 losing trades) |
| Trades that lost more than 0.5% / more than 1% | 11 / 0 |
| Worst day | -1.743% |
| Days the daily limit was hit | 0 |
| Kill switch | **Fired on 2021-06-17 13:00** |
| Max drawdown | 12.63% (from a high of 10,259.69 USD) |
| Final equity | 8,963.50 USD (-10.36%) |
| P&L split | Gross -137.66; spread -611.70; slippage -215.76; swap -71.37; net -1,036.50 USD |

| Year | Trades | Stopped | Net USD | Equity at start | Equity at end | Return |
|---|---|---|---|---|---|---|
| 2021 | 675 | 106 | -1,036.50 | 10,000.00 | 8,963.50 | -10.36% |

No trades from 2021-06-17 onwards: the kill switch blocked the remaining 31,165 signals.

### Case 3: random direction (seed 42) with the risk rules

| Item | Value |
|---|---|
| Signals | 33,751 |
| Trades taken | 387 |
| Skipped: kill switch | 32,243 |
| Skipped: daily loss limit | 6 |
| Skipped: max open trades | 1,079 |
| Skipped: blocked hour | 36 |
| Skipped: gap rule / minimum lot / notional cap below minimum lot | 0 / 0 / 0 |
| Lot size decided by | Risk rule 385 trades; notional cap 2 trades |
| Exits | Time 328; stop 59; gap beyond the stop 0 |
| Stopped out | 15.2% of trades |
| Lot size, min / median / max | 0.01 / 0.05 / 0.10 |
| Loss per losing trade, % of equity: median / 95th percentile / worst | 0.178% / 0.489% / 0.518% (217 losing trades) |
| Trades that lost more than 0.5% / more than 1% | 6 / 0 |
| Worst day | -2.186% |
| Days the daily limit was hit | 1 |
| Kill switch | **Fired on 2021-04-09 14:00** |
| Max drawdown | 12.38% (from a high of 10,253.67 USD) |
| Final equity | 8,984.19 USD (-10.16%) |
| P&L split | Gross -554.05; spread -316.80; slippage -113.04; swap -31.92; net -1,015.81 USD |

| Year | Trades | Stopped | Net USD | Equity at start | Equity at end | Return |
|---|---|---|---|---|---|---|
| 2021 | 387 | 59 | -1,015.81 | 10,000.00 | 8,984.19 | -10.16% |

### Notes on the skipped signals (cases 2 and 3)

- **Max open trades** is the count of candles on which a trade was already open. That is by design, as in `backtest.py`.
- **The 6-hour gap rule never triggers** because those candles have no prediction in the first place: Part 1 dropped every row whose 4-candle horizon is longer than 6 hours. The rule is still in the code as a second safeguard.
- **Minimum lot too risky never triggers here** only because every run ends in 2021 to 2023, when stop distances were small. See the extra check below for 2025 and 2026.

### Case 4: 1,000 random-direction runs with the risk rules

Seeds 0 to 999. Seed 42 of these runs ends at 8,984.19 USD, the same as case 3.

| Per run | Mean | Min | 5% | 25% | Median | 75% | 95% | Max |
|---|---|---|---|---|---|---|---|---|
| Trades taken | 685 | 70 | 225 | 388 | 523 | 876 | 1,496 | 3,591 |
| Stopped out, % of trades | 14.9 | 11.7 | 13.0 | 13.8 | 14.7 | 15.7 | 17.8 | 25.7 |
| Smallest lot | 0.012 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 | 0.02 |
| Median lot | 0.050 | 0.04 | 0.04 | 0.05 | 0.05 | 0.05 | 0.06 | 0.06 |
| Largest lot | 0.105 | 0.07 | 0.08 | 0.10 | 0.11 | 0.11 | 0.12 | 0.13 |
| Loss per losing trade, median, % | 0.193 | 0.160 | 0.174 | 0.185 | 0.193 | 0.200 | 0.212 | 0.246 |
| Loss per losing trade, 95th percentile, % | 0.496 | 0.474 | 0.486 | 0.493 | 0.497 | 0.500 | 0.503 | 0.506 |
| Worst trade, % | 0.521 | 0.496 | 0.508 | 0.515 | 0.519 | 0.522 | 0.540 | 0.739 |
| Worst day, % | -1.847 | -2.462 | -2.303 | -2.071 | -1.840 | -1.644 | -1.373 | -1.016 |
| Days the daily limit was hit | 0.42 | 0 | 0 | 0 | 0 | 1 | 2 | 3 |
| Max drawdown, % | 12.65 | 10.01 | 10.14 | 10.97 | 12.08 | 13.76 | 17.03 | 24.40 |
| Final equity, USD | 8,985.69 | 8,954.44 | 8,964.77 | 8,977.58 | 8,988.34 | 8,995.06 | 8,999.23 | 8,999.97 |
| Trades sized by the notional cap, % | 1.08 | 0.00 | 0.00 | 0.48 | 0.85 | 1.44 | 2.91 | 3.93 |

**Kill switch.**

| Item | Value |
|---|---|
| Runs in which it fired | 1,000 of 1,000 |
| Earliest / median / latest | 2021-01-20 / 2021-05-12 / 2023-06-14 |
| Days from the first signal: min / median / max | 16 / 128 / 891 |
| Fired in 2021 / 2022 / 2023 | 941 / 56 / 3 runs |
| Runs that ended above the starting equity | 0 of 1,000 |
| Lowest final equity of all runs | 8,954.44 USD (-10.46%) |
| Highest equity reached in any run before it fell | 11,899.52 USD |

**Losses.**

| Item | Value |
|---|---|
| Trades in all runs | 685,187 |
| Trades that lost more than 1% of equity | 0 |
| Trades that lost more than 0.5% of equity | 15,919 (2.3%) |
| Trades that lost more than 0.55% of equity | 11: 8 stop exits and 3 gap exits, from 5 different market events |
| Worst single trade | 0.739% of equity |
| Exits at a gap beyond the stop | 4 |
| Runs with at least one day at or below -2% | 348 of 1,000 |
| Worst single day | -2.462% |
| Largest max drawdown | 24.40%; above 15% in 142 runs, above 20% in 8 runs |
| P&L split, mean per run | Gross -110.17; spread -623.25; slippage -223.33; swap -57.57; net -1,014.31 USD |

**Signals skipped per rule, mean per run:** kill switch 31,105.6; max open trades 1,899.2; blocked hour 59.1; daily loss limit 2.0 (at most 20 in one run); all other reasons 0.

**Results per year** (only the runs that still traded in that year):

| Year | Runs still trading | Mean trades | Mean net USD | Median net USD | Mean return | Worst return | Best return |
|---|---|---|---|---|---|---|---|
| 2021 | 1,000 | 658.9 | -976.84 | -1,010.73 | -9.77% | -10.46% | +7.71% |
| 2022 | 59 | 429.5 | -584.11 | -491.54 | -5.92% | -16.54% | +8.90% |
| 2023 | 3 | 326.0 | -1,004.35 | -1,302.06 | -9.77% | -14.25% | -2.37% |

No run traded after June 2023.

### The largest single-trade losses and their causes

`planned` = stop distance x lots, `gap` = filled beyond the stop, `costs` = spread + slippage + swap. All in percent of equity.

| Source | Entry time | Direction | Lots | Stop distance, USD | Exit | Loss | Planned | Gap | Costs |
|---|---|---|---|---|---|---|---|---|---|
| Case 4, seed 944 | 2022-06-13 22:00 | long | 0.06 | 7.02 | gap | 0.739% | 0.453% | 0.245% | 0.041% |
| Case 4, seed 509 | 2022-08-31 22:00 | long | 0.10 | 4.68 | stop | 0.585% | 0.492% | 0 | 0.093% |
| Case 4, seed 274 | 2022-09-19 22:00 | short | 0.10 | 4.86 | stop | 0.556% | 0.499% | 0 | 0.057% |
| Case 4, seed 421 | 2021-07-19 22:00 | short | 0.10 | 4.64 | stop | 0.555% | 0.500% | 0 | 0.055% |
| Case 2, worst | 2021-06-04 02:00 | long | 0.07 | 6.68 | stop | 0.514% | 0.499% | 0 | 0.016% |
| Case 3, worst | 2021-04-09 06:00 | long | 0.09 | 5.00 | stop | 0.518% | 0.497% | 0 | 0.021% |

- The stop exits above 0.55% were all entered at 21:00 or 22:00 and held over the daily break, where the spread is tripled and a swap is charged. That is where costs are highest.
- Costs matter most when the stop distance is small: 0.21 USD of spread and slippage is 4.5% of a 4.68 USD stop but 0.6% of a 35 USD stop.

### Did the simulator obey the rules?

Checked directly on the saved trades of cases 2 and 3. All 18 checks passed.

| Check | Case 2 | Case 3 |
|---|---|---|
| No entry in server hours 23, 0, 1 | pass | pass |
| Never two trades open at once | pass | pass |
| Lot is a multiple of 0.01 and at least 0.01 | pass | pass |
| Planned loss at most 0.5% of equity at the decision | pass | pass |
| Notional at most 2 x equity at the decision | pass | pass |
| Stop distance at least 3 x spread | pass | pass |
| Sum of trade results equals the change in equity | pass | pass |
| No entry after the kill switch fired | pass | pass |
| No entry after the daily limit was reached that day | pass | pass |

## Extra check, not in the brief: the same rules restarted at the start of each year

**Why.** In the four cases the kill switch stops almost every run in 2021, so the stop and gap handling was hardly tested on the much more volatile data of 2025 and 2026. Here every run starts again with 10,000 USD on the first signal of each year: the logistic run and 200 random runs (seeds 0 to 199). **No risk setting was changed.** These numbers are not part of the four cases and do not change their results.

| Start | Direction | Runs | Kill switch fired | Median days to kill | Median lot | Signals skipped: minimum lot too risky | Stopped out | Gap exits | Worst trade | Trades over 1% | Worst day | Largest max drawdown | Lowest / median final equity, USD | Runs above start |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2021 | logistic | 1 | yes | 164 | 0.05 | 0.0% | 15.7% | 0 | 0.514% | 0 | -1.74% | 12.6% | 8,964 | 0 |
| 2021 | random | 200 | 100% | 128 | 0.05 | 0.0% | 15.0% | 1 | 0.737% | 0 | -2.43% | 21.0% | 8,957 / 8,988 | 0 |
| 2022 | logistic | 1 | yes | 71 | 0.06 | 0.0% | 16.6% | 0 | 0.509% | 0 | -2.10% | 13.0% | 8,986 | 0 |
| 2022 | random | 200 | 100% | 122 | 0.05 | 0.0% | 14.8% | 13 | 0.810% | 0 | -2.39% | 24.4% | 8,956 / 8,990 | 0 |
| 2023 | logistic | 1 | yes | 514 | 0.05 | 0.0% | 12.7% | 0 | 0.531% | 0 | -1.82% | 14.4% | 8,999 | 0 |
| 2023 | random | 200 | 100% | 170 | 0.05 | 0.1% | 14.3% | 21 | 0.949% | 0 | -2.41% | 23.5% | 8,958 / 8,990 | 0 |
| 2024 | logistic | 1 | yes | 129 | 0.05 | 0.0% | 14.6% | 0 | 0.530% | 0 | -1.80% | 12.6% | 8,994 | 0 |
| 2024 | random | 200 | 98% | 128 | 0.05 | 0.9% | 14.7% | 91 | 0.963% | 0 | -2.45% | 26.9% | 8,956 / 8,989 | 3 |
| 2025 | logistic | 1 | yes | 204 | 0.02 | 0.2% | 18.0% | 0 | 0.529% | 0 | -1.68% | 12.5% | 8,956 | 0 |
| 2025 | random | 200 | 85% | 161 | 0.02 | 3.6% | 16.4% | 386 | 0.976% | 0 | -2.35% | 24.8% | 8,959 / 8,993 | 18 |
| 2026 | logistic | 1 | yes | 322 | 0.01 | 13.7% | 17.8% | 10 | 0.909% | 0 | -1.70% | 13.7% | 8,956 | 0 |
| 2026 | random | 200 | 42.5% | 251 | 0.01 | 14.1% | 17.4% | 1,252 | 0.986% | 0 | -2.38% | 22.4% | 8,964 / 9,290 | 53 |

A run that survives its start year keeps trading into later years, so each row also includes later data.

What this adds:

- **No trade lost more than 1% in any year, but 2026 comes very close: 0.986%.** Of the 734 trades above 0.55%, 703 were gap exits. The largest are long trades entered at 20:00 to 22:00 in 2026 and held over the daily break, where the market reopened far below the stop; the gap alone cost up to 0.49% of equity on top of the planned 0.5%.
- **The logistic run hits the kill switch from every start year**, after 71 to 514 days.
- **The daily limit and the kill switch hold in every year**: worst day -2.45%, lowest final equity 8,955.63 USD (-10.44%).
- **Gaps become common when volatility is high**: 1,252 gap exits in the 2026 runs against 1 in the 2021 runs.
- **The minimum lot becomes a problem**: from 2026, 14% of signals are skipped because 0.01 lot would risk more than 0.5%, and the median lot is 0.01. The risk actually taken is then uneven and often below 0.5%.
- **Fewer random runs reach the kill switch in later start years, and some end above the start** (53 of 200 from 2026). This is not an edge. Two things explain it: the 2026 runs have only one year of data, and costs are fixed per ounce while the stop distance grew from about 8 USD to 35 USD, so costs fell from about 2.7% to 0.6% of the risk taken per trade. The direction is still a coin. The spread is also assumed constant at 15 points in every year; real spreads probably widen when volatility rises.

## Caveats

- **Demo-server prices and costs.** A real broker may have different spreads, swaps, stop slippage and minimum lot.
- **One starting equity.** All results are for 10,000 USD. A smaller account meets the minimum-lot problem much earlier.
- **The stop distance depends on the Part 5 volatility model**, which predicted too low in 2025 and 2026 (Part 6). Consistent with that, the share of trades stopped out is about 15% in the runs started in 2021 to 2024 and 16% to 18% in the runs started in 2025 and 2026.
- **The script was run twice.** The second run added output lines (P&L split, cause of the largest losses) and the extra check. The numbers of the four cases were identical in both runs.
- **The chart was redrawn once** from the saved trades to fix overlapping labels. No number changed.
- No risk setting was changed after seeing results. No existing data file or earlier report was modified.

## Files

| File | Content |
|---|---|
| `risk.py` | `RiskConfig`, `position_size`, `stop_distance`, `can_open_trade`, `RiskState` |
| `test_risk.py` | 28 tests, plain asserts |
| `simulate_risk.py` | The four cases, the rule checks, the extra check, the chart |
| `data/risk_equity.png` | Equity curves of cases 1 to 3 |
| `data/risk_trades_logistic.csv` | The 675 trades of case 2 |
| `data/risk_trades_random42.csv` | The 387 trades of case 3 |
| `data/risk_random_runs.csv` | One row per random run of case 4 (1,000 rows) |
| `data/risk_restart_check.csv` | The table of the extra check |

## Raw output of `test_risk.py`

```
PASS  test_01_normal_case
PASS  test_02_rounds_down_to_the_step
PASS  test_03_exact_step_is_not_lost_to_float_error
PASS  test_04_other_volume_step
PASS  test_05_minimum_lot_too_risky_gives_zero
PASS  test_06_minimum_lot_exactly_at_the_limit_is_allowed
PASS  test_07_tiny_stop_cannot_produce_a_huge_lot
PASS  test_08_notional_cap_below_minimum_lot_gives_zero
PASS  test_09_contract_size_100_is_handled
PASS  test_10_nan_and_infinite_inputs_give_zero
PASS  test_11_zero_inputs_give_zero
PASS  test_12_negative_inputs_give_zero
PASS  test_13_bad_symbol_info_gives_zero
PASS  test_14_never_above_the_risk_or_the_cap_on_a_grid
PASS  test_15_smaller_equity_gives_a_smaller_lot
PASS  test_16_stop_distance_and_its_minimum
PASS  test_17_fresh_state_may_trade
PASS  test_18_second_trade_blocked_while_one_is_open
PASS  test_19_blocked_hours
PASS  test_20_daily_loss_limit_blocks_trades
PASS  test_21_daily_loss_limit_resets_on_the_next_server_day
PASS  test_22_daily_loss_is_measured_from_the_start_of_the_day
PASS  test_23_losses_on_two_days_do_not_add_up_for_the_daily_limit
PASS  test_24_kill_switch_fires_at_10_percent_below_starting_equity
PASS  test_25_kill_switch_never_resets
PASS  test_26_kill_switch_blocks_even_if_the_flag_was_never_set
PASS  test_27_can_open_trade_does_not_change_the_state
PASS  test_28_settings_are_the_ones_in_the_brief

28 of 28 tests passed, 0 failed
```

## Raw output of `simulate_risk.py`

```
====================================================================================================
SETUP
====================================================================================================
Server: MetaQuotes-Demo
Starting equity: 10,000 USD
Risk settings: RiskConfig(risk_per_trade=0.005, stop_range_multiple=1.0, min_stop_spreads=3.0, hold_candles=4, max_open_trades=1, max_daily_loss=0.02, kill_switch_drawdown=0.1, max_notional_multiple=2.0, blocked_hours=(23, 0, 1))
Signals: 33751 candles with both predictions, 2021-01-04 01:00:00 to 2026-12-24 08:00:00
Costs per ounce: spread 0.15 USD (x3 in server hours 23, 0, 1), slippage 0.06 USD (both sides), swap per night long -0.126 / short -0.046 USD
Minimum stop distance: 3 x spread = 0.45 USD
Predicted 4-candle range in USD (= stop distance before the minimum):
count    33751.00
mean        15.97
std         13.58
min          3.12
5%           4.92
25%          7.34
50%         10.76
75%         19.42
95%         43.27
max        142.01
Median predicted range per year: {2021: 7.66, 2022: 8.1, 2023: 7.67, 2024: 10.47, 2025: 18.8, 2026: 35.1}

====================================================================================================
CASE 1: logistic direction, fixed 0.01 lot, no stop (the Part 2 setup)
====================================================================================================
Trades taken: 8542   (no risk rules in this case, nothing is skipped by a rule)
Exits: time 8542, stop 0, gap beyond the stop 0   -> stopped out: 0.0% of trades
Lot size: min 0.01, median 0.01, max 0.01
Losing trades: 4340. Loss per losing trade as % of equity: median 0.047%, 95th percentile 0.324%, worst 2.480%
Trades that lost more than 0.5% of equity: 93;  more than 1%: 22
Worst day: -4.218% of the start-of-day equity
Days with a loss of 2% or more (daily limit hit): 4
Kill switch: not used in this case (lowest equity 8,834.88 USD; the 9,000 USD level was first reached at 2026-02-04 04:00:00)
P&L split: gross +1,404.54 USD, spread -1,618.50, slippage -512.52, swap -108.65  ->  net -835.13 USD
Max drawdown: 12.45%   Lowest equity: 8,834.88 USD   Final equity: 9,164.87 USD (-8.35%)
First entry 2021-01-04 02:00:00, last exit 2026-12-24 12:00:00

Results per year (by exit date):
      trades  stopped  net_usd  equity_start  equity_end  return_pct
year                                                                
2021    1430        0   -88.09      10000.00     9911.91       -0.88
2022    1436        0  -306.32       9911.91     9605.59       -3.09
2023    1430        0  -173.73       9605.59     9431.87       -1.81
2024    1441        0   183.78       9431.87     9615.65        1.95
2025    1431        0  -171.85       9615.65     9443.80       -1.79
2026    1374        0  -278.93       9443.80     9164.87       -2.95

Check against Part 2: 8542 trades, net -835.13 USD (Part 2 reported 8542 trades and -835.13 USD)

====================================================================================================
CASE 2: logistic direction with the risk rules
====================================================================================================
Signals (candles with a prediction): 33751
Trades taken: 675   Signals skipped: 33076   (taken + skipped = 33751)
Skipped per rule:
  kill switch                                31165
  daily loss limit                               0
  max open trades                             1850
  blocked hour                                  61
  gap over 6 hours in holding period             0
  minimum lot would risk too much                0
  notional cap below minimum lot                 0
  invalid input                                  0
Lot size decided by: {'sized by risk': 666, 'limited by notional cap': 9}
Exits: time 569, stop 106, gap beyond the stop 0   -> stopped out: 15.7% of trades
Lot size: min 0.01, median 0.05, max 0.11
Losing trades: 362. Loss per losing trade as % of equity: median 0.200%, 95th percentile 0.491%, worst 0.514%
Trades that lost more than 0.5% of equity: 11;  more than 1%: 0
Worst day: -1.743% of the start-of-day equity
Days with a loss of 2% or more (daily limit hit): 0
Kill switch: FIRED at 2021-06-17 13:00:00
P&L split: gross -137.66 USD, spread -611.70, slippage -215.76, swap -71.37  ->  net -1,036.50 USD
Max drawdown: 12.63%   Lowest equity: 8,963.50 USD   Final equity: 8,963.50 USD (-10.36%)
First entry 2021-01-04 02:00:00, last exit 2021-06-17 13:00:00

Results per year (by exit date):
      trades  stopped  net_usd  equity_start  equity_end  return_pct
year                                                                
2021     675      106  -1036.5       10000.0      8963.5      -10.36

====================================================================================================
CASE 3: random direction (seed 42) with the risk rules
====================================================================================================
Signals (candles with a prediction): 33751
Trades taken: 387   Signals skipped: 33364   (taken + skipped = 33751)
Skipped per rule:
  kill switch                                32243
  daily loss limit                               6
  max open trades                             1079
  blocked hour                                  36
  gap over 6 hours in holding period             0
  minimum lot would risk too much                0
  notional cap below minimum lot                 0
  invalid input                                  0
Lot size decided by: {'sized by risk': 385, 'limited by notional cap': 2}
Exits: time 328, stop 59, gap beyond the stop 0   -> stopped out: 15.2% of trades
Lot size: min 0.01, median 0.05, max 0.10
Losing trades: 217. Loss per losing trade as % of equity: median 0.178%, 95th percentile 0.489%, worst 0.518%
Trades that lost more than 0.5% of equity: 6;  more than 1%: 0
Worst day: -2.186% of the start-of-day equity
Days with a loss of 2% or more (daily limit hit): 1
Kill switch: FIRED at 2021-04-09 14:00:00
P&L split: gross -554.05 USD, spread -316.80, slippage -113.04, swap -31.92  ->  net -1,015.81 USD
Max drawdown: 12.38%   Lowest equity: 8,984.19 USD   Final equity: 8,984.19 USD (-10.16%)
First entry 2021-01-04 02:00:00, last exit 2021-04-09 14:00:00

Results per year (by exit date):
      trades  stopped  net_usd  equity_start  equity_end  return_pct
year                                                                
2021     387       59 -1015.81       10000.0     8984.19      -10.16

====================================================================================================
CHECK: did the simulated trades obey the rules? (cases 2 and 3)
====================================================================================================
  case 2: PASS  no entry in server hours 23, 0, 1
  case 2: PASS  never two trades open at once
  case 2: PASS  lot is a multiple of 0.01 and at least 0.01
  case 2: PASS  planned loss <= 0.5% of equity at the decision
  case 2: PASS  notional <= 2 x equity at the decision
  case 2: PASS  stop distance >= 3 x spread
  case 2: PASS  sum of trade results = change in equity
  case 2: PASS  no entry after the kill switch fired
  case 2: PASS  no entry after the daily limit was reached that day
  case 3: PASS  no entry in server hours 23, 0, 1
  case 3: PASS  never two trades open at once
  case 3: PASS  lot is a multiple of 0.01 and at least 0.01
  case 3: PASS  planned loss <= 0.5% of equity at the decision
  case 3: PASS  notional <= 2 x equity at the decision
  case 3: PASS  stop distance >= 3 x spread
  case 3: PASS  sum of trade results = change in equity
  case 3: PASS  no entry after the kill switch fired
  case 3: PASS  no entry after the daily limit was reached that day

====================================================================================================
LARGEST SINGLE-TRADE LOSSES (cases 2 and 3), as % of equity
====================================================================================================
planned_pct = stop distance x lots; gap_excess_pct = filled beyond the stop; costs_pct = spread + slippage + swap

case 2:
         entry_time  dir  lots        sizing  stop_dist exit  loss_pct  price_move_pct  planned_pct  gap_excess_pct  costs_pct
2021-06-04 02:00:00    1 0.070 sized by risk      6.678 stop     0.514           0.499        0.499           0.000      0.016
2021-03-30 02:00:00    1 0.090 sized by risk      5.390 stop     0.512           0.492        0.492           0.000      0.019
2021-04-12 02:00:00    1 0.100 sized by risk      4.802 stop     0.511           0.490        0.490           0.000      0.021
2021-06-10 07:00:00    1 0.070 sized by risk      6.602 stop     0.508           0.493        0.493           0.000      0.016
2021-04-21 03:00:00   -1 0.080 sized by risk      5.982 stop     0.507           0.490        0.490           0.000      0.017
2021-05-04 06:00:00    1 0.080 sized by risk      5.745 stop     0.507           0.489        0.489           0.000      0.018
2021-04-28 02:00:00    1 0.100 sized by risk      4.641 stop     0.506           0.484        0.484           0.000      0.022
2021-01-12 06:00:00   -1 0.050 sized by risk      9.693 stop     0.505           0.494        0.494           0.000      0.011
2021-05-28 19:00:00   -1 0.080 sized by risk      5.832 stop     0.503           0.485        0.485           0.000      0.017
2021-04-19 14:00:00    1 0.040 sized by risk     12.138 stop     0.502           0.493        0.493           0.000      0.009
Trades that lost more than 0.5% of equity: 11 of 675; by exit type: {'stop': 11}
Ordinary stop exits (106): loss median 0.464%, max 0.514% of equity; costs add a median of 2.3% (max 5.3%) on top of the planned loss

case 3:
         entry_time  dir  lots        sizing  stop_dist exit  loss_pct  price_move_pct  planned_pct  gap_excess_pct  costs_pct
2021-04-09 06:00:00    1 0.090 sized by risk      4.998 stop     0.518           0.497        0.497           0.000      0.021
2021-04-07 03:00:00    1 0.090 sized by risk      4.951 stop     0.510           0.490        0.490           0.000      0.021
2021-02-25 02:00:00    1 0.060 sized by risk      8.087 stop     0.509           0.496        0.496           0.000      0.013
2021-02-16 14:00:00    1 0.040 sized by risk     12.140 stop     0.505           0.497        0.497           0.000      0.009
2021-03-18 06:00:00    1 0.050 sized by risk      9.487 stop     0.503           0.492        0.492           0.000      0.011
2021-01-20 11:00:00    1 0.060 sized by risk      7.933 stop     0.502           0.489        0.489           0.000      0.013
2021-03-17 18:00:00   -1 0.050 sized by risk      9.448 stop     0.498           0.487        0.487           0.000      0.011
2021-02-16 02:00:00   -1 0.080 sized by risk      5.895 stop     0.493           0.476        0.476           0.000      0.017
2021-04-06 03:00:00   -1 0.090 sized by risk      4.812 stop     0.491           0.470        0.470           0.000      0.021
2021-02-12 02:00:00    1 0.070 sized by risk      6.910 stop     0.490           0.476        0.476           0.000      0.014
Trades that lost more than 0.5% of equity: 6 of 387; by exit type: {'stop': 6}
Ordinary stop exits (59): loss median 0.456%, max 0.518% of equity; costs add a median of 2.2% (max 4.8%) on top of the planned loss

====================================================================================================
CASE 4: 1000 random-direction runs (seeds 0-999) with the risk rules
====================================================================================================
Time: 235 seconds
Check: seed 42 of these runs ends at 8,984.19 USD; case 3 ended at 8,984.19 USD

Distribution over the runs:
                         mean       min        5%       25%    median       75%       95%       max
trades                685.187    70.000   225.000   388.000   523.000   876.000  1496.300  3591.000
stopped_share_pct      14.907    11.709    12.950    13.757    14.711    15.741    17.751    25.714
lot_min                 0.012     0.010     0.010     0.010     0.010     0.010     0.020     0.020
lot_median              0.050     0.040     0.040     0.050     0.050     0.050     0.060     0.060
lot_max                 0.105     0.070     0.080     0.100     0.110     0.110     0.120     0.130
loss_pct_median         0.193     0.160     0.174     0.185     0.193     0.200     0.212     0.246
loss_pct_p95            0.496     0.474     0.486     0.493     0.497     0.500     0.503     0.506
loss_pct_worst          0.521     0.496     0.508     0.515     0.519     0.522     0.540     0.739
worst_day_pct          -1.847    -2.462    -2.303    -2.071    -1.840    -1.644    -1.373    -1.016
days_limit_hit          0.422     0.000     0.000     0.000     0.000     1.000     2.000     3.000
max_drawdown_pct       12.645    10.005    10.144    10.972    12.084    13.760    17.027    24.397
lowest_equity        8985.687  8954.436  8964.771  8977.581  8988.336  8995.055  8999.230  8999.967
final_equity         8985.687  8954.436  8964.771  8977.581  8988.336  8995.055  8999.230  8999.967
cap_sized_share_pct     1.083     0.000     0.000     0.479     0.847     1.443     2.909     3.926

Kill switch fired in 1000 of 1000 runs (100.0%)
  earliest 2021-01-20 06:00:00, median 2021-05-12 15:00:00, latest 2023-06-14 23:00:00
  days from the first signal to the kill switch: min 16, median 128, max 891
  kill switch fired in year: {2021: 941, 2022: 56, 2023: 3}
  final equity of the runs where it fired: lowest 8,954.44, median 8,988.34, highest 8,999.97 USD
Runs that ended above the starting equity: 0 of 1000
Runs with at least one day at or below -2%: 348 of 1000
Lowest final equity of all runs: 8,954.44 USD (-10.46%)
Largest max drawdown of all runs: 24.40%
Worst single trade of all runs: 0.739% of equity
Worst single day of all runs: -2.462% of the start-of-day equity
Runs with a trade that lost more than 1% of equity: 0 of 1000 (0 such trades among 685187 trades in all runs)
Trades that lost more than 0.5% of equity, all runs: 15919 of 685187
Exits at a gap beyond the stop, all runs: 4
P&L split, mean per run: gross -110.17 USD, spread -623.25, slippage -223.33, swap -57.57  ->  net -1,014.31 USD
Highest equity reached in any run: 11,899.52 USD (the kill switch is measured from the STARTING equity, not from the highest equity)

Signals skipped per rule, mean per run:
  blocked hour                             mean      59.1   max     329
  daily loss limit                         mean       2.0   max      20
  kill switch                              mean   31105.6   max   33486
  max open trades                          mean    1899.2   max    9984
  signals per run: 33751

Results per year over the runs (only runs that still traded in that year):
      runs_trading  trades_mean  net_usd_mean  net_usd_median  return_pct_mean  return_pct_worst  return_pct_best
year                                                                                                             
2021          1000       658.87       -976.84        -1010.73            -9.77            -10.46             7.71
2022            59       429.47       -584.11         -491.54            -5.92            -16.54             8.90
2023             3       326.00      -1004.35        -1302.06            -9.77            -14.25            -2.37

Trades that lost more than 0.55% of equity, all runs: 11; by exit type: {'stop': 8, 'gap': 3}; more than 1%: 0
Different market events behind them (entry time and direction): 5. The largest:
 seed          entry_time  dir  lots        sizing  stop_dist exit  loss_pct  price_move_pct  planned_pct  gap_excess_pct  costs_pct
  944 2022-06-13 22:00:00    1 0.060 sized by risk      7.024  gap     0.739           0.698        0.453           0.245      0.041
  509 2022-08-31 22:00:00    1 0.100 sized by risk      4.682 stop     0.585           0.492        0.492           0.000      0.093
  274 2022-09-19 22:00:00   -1 0.100 sized by risk      4.861 stop     0.556           0.499        0.499           0.000      0.057
  421 2021-07-19 22:00:00   -1 0.100 sized by risk      4.642 stop     0.555           0.500        0.500           0.000      0.055
  224 2022-08-31 21:00:00    1 0.080 sized by risk      5.460 stop     0.553           0.476        0.476           0.000      0.077

====================================================================================================
EXTRA CHECK (not in the brief): the same rules and settings, restarted at the start of each year
====================================================================================================
Why: in the four cases above the kill switch stops almost every run in 2021, so the stop and gap
handling is hardly tested on the far more volatile data of 2025 and 2026. Here every run starts
again with 10,000 USD on the first signal of the year: the logistic run and 200 random runs
(seeds 0-199). No risk setting is changed. These numbers are not part of the four cases.

     start direction  runs  kill_fired_pct  days_to_kill_median  trades_mean  lot_median  min_lot_skips_pct  stopped_pct  gap_exits  worst_trade_pct  trades_over_1pct  worst_day_pct  max_drawdown_pct  final_equity_min  final_equity_median  final_equity_max  runs_above_start
2021-01-04  logistic     1           100.0                164.0      675.000        0.05              0.000       15.704          0            0.514                 0         -1.743            12.634          8963.503             8963.503          8963.503                 0
2021-01-04    random   200           100.0                127.5      667.315        0.05              0.000       14.995          1            0.737                 0         -2.429            20.988          8957.246             8988.261          8999.932                 0
2022-01-03  logistic     1           100.0                 71.0      296.000        0.06              0.000       16.554          0            0.509                 0         -2.101            12.979          8986.212             8986.212          8986.212                 0
2022-01-03    random   200           100.0                122.0      647.250        0.05              0.000       14.816         13            0.810                 0         -2.392            24.398          8955.633             8989.822          8999.838                 0
2023-01-03  logistic     1           100.0                514.0     2064.000        0.05              0.000       12.694          0            0.531                 0         -1.818            14.424          8999.450             8999.450          8999.450                 0
2023-01-03    random   200           100.0                169.5      801.050        0.05              0.116       14.285         21            0.949                 0         -2.408            23.483          8957.957             8989.562          8999.877                 0
2024-01-02  logistic     1           100.0                129.0      529.000        0.05              0.000       14.556          0            0.530                 0         -1.796            12.599          8993.744             8993.744          8993.744                 0
2024-01-02    random   200            98.0                128.0      836.185        0.05              0.875       14.679         91            0.963                 0         -2.452            26.918          8956.043             8989.024         11552.404                 3
2025-01-02  logistic     1           100.0                204.0      828.000        0.02              0.189       17.995          0            0.529                 0         -1.676            12.465          8956.264             8956.264          8956.264                 0
2025-01-02    random   200            85.0                160.5     1065.455        0.02              3.626       16.397        386            0.976                 0         -2.352            24.801          8959.457             8992.543         13451.549                18
2026-01-02  logistic     1           100.0                322.0     1116.000        0.01             13.695       17.832         10            0.909                 0         -1.702            13.670          8956.204             8956.204          8956.204                 0
2026-01-02    random   200            42.5                251.0     1033.950        0.01             14.058       17.421       1252            0.986                 0         -2.378            22.356          8964.333             9290.300         12286.799                53

min_lot_skips_pct = share of the signals before the kill switch that were skipped because the
minimum 0.01 lot would have risked more than 0.5% of equity.

Trades that lost more than 0.55% of equity, all runs: 734; by exit type: {'gap': 703, 'stop': 31}; more than 1%: 0
Different market events behind them (entry time and direction): 38. The largest:
 seed          entry_time  dir  lots        sizing  stop_dist exit  loss_pct  price_move_pct  planned_pct  gap_excess_pct  costs_pct
  140 2026-09-29 22:00:00    1 0.020 sized by risk     23.124  gap     0.986           0.973        0.500           0.473      0.014
   63 2026-06-25 21:00:00    1 0.020 sized by risk     23.113  gap     0.979           0.965        0.499           0.466      0.014
   89 2026-07-14 21:00:00    1 0.020 sized by risk     20.502  gap     0.953           0.939        0.448           0.490      0.014
  188 2026-06-30 22:00:00    1 0.030 sized by risk     16.909  gap     0.935           0.916        0.499           0.417      0.019
  118 2026-11-19 21:00:00    1 0.020 sized by risk     29.041  gap     0.924           0.913        0.484           0.429      0.011
  107 2026-09-17 21:00:00    1 0.020 sized by risk     23.429  gap     0.922           0.909        0.498           0.411      0.014
   16 2026-12-15 22:00:00    1 0.030 sized by risk     17.578  gap     0.883           0.865        0.498           0.367      0.018
  177 2026-07-14 20:00:00    1 0.020 sized by risk     23.822  gap     0.873           0.860        0.491           0.369      0.013
  137 2026-09-15 22:00:00    1 0.020 sized by risk     21.798  gap     0.862           0.848        0.480           0.368      0.014
    0 2026-06-25 22:00:00    1 0.020 sized by risk     27.141  gap     0.812           0.801        0.486           0.315      0.011
  126 2022-06-13 22:00:00    1 0.070 sized by risk      7.024  gap     0.810           0.765        0.496           0.269      0.045
   53 2026-08-03 22:00:00    1 0.030 sized by risk     17.532  gap     0.768           0.750        0.500           0.250      0.018

====================================================================================================
FILES
====================================================================================================
Saved: D:\Projects\gold-bot\data\risk_trades_logistic.csv (675 trades)
Saved: D:\Projects\gold-bot\data\risk_trades_random42.csv (387 trades)
Saved: D:\Projects\gold-bot\data\risk_random_runs.csv (1000 runs)
Saved: D:\Projects\gold-bot\data\risk_equity.png

====================================================================================================
SUMMARY OF CASES 1 TO 3
====================================================================================================
        trades  stopped_share_pct  gap_exits  lot_min  lot_median  lot_max  losing_trades  loss_pct_median  loss_pct_p95  loss_pct_worst  trades_over_half_pct  trades_over_1pct  worst_day_pct  days_limit_hit  max_drawdown_pct  lowest_equity  highest_equity  final_equity  gross_usd  spread_usd  slippage_usd  swap_usd   net_usd
case 1  8542.0              0.000        0.0     0.01        0.01     0.01         4340.0            0.047         0.324           2.480                  93.0              22.0         -4.218             4.0            12.448       8834.884       10091.046      9164.872   1404.540      1618.5        512.52   108.648  -835.128
case 2   675.0             15.704        0.0     0.01        0.05     0.11          362.0            0.200         0.491           0.514                  11.0               0.0         -1.743             0.0            12.634       8963.503       10259.690      8963.503   -137.663       611.7        215.76    71.374 -1036.497
case 3   387.0             15.245        0.0     0.01        0.05     0.10          217.0            0.178         0.489           0.518                   6.0               0.0         -2.186             1.0            12.381       8984.188       10253.673      8984.188   -554.050       316.8        113.04    31.922 -1015.812
```

"""PART 7, STEP B - tests for risk.py. Plain asserts, no test framework.

Run with:  python test_risk.py
Every test prints its name with PASS or FAIL. The exit code is 1 if any test fails.
"""
import copy
import math
import sys
from datetime import datetime

from risk import (
    BLOCKED_HOUR,
    DAILY_LOSS_LIMIT,
    KILL_SWITCH,
    MAX_OPEN_TRADES,
    MIN_LOT_TOO_RISKY,
    NOTIONAL_CAP_BELOW_MIN_LOT,
    OK,
    SIZED_BY_NOTIONAL_CAP,
    SIZED_BY_RISK,
    RiskConfig,
    RiskState,
    SymbolInfo,
    can_open_trade,
    explain_position_size,
    position_size,
    stop_distance,
)

CFG = RiskConfig()
# XAUUSD as in data/broker_info.json, with a round price for easy arithmetic.
GOLD = SymbolInfo(contract_size=100.0, volume_min=0.01, volume_step=0.01, price=2000.0)

MONDAY_10 = datetime(2024, 3, 4, 10, 0)     # an ordinary trading hour
TUESDAY_10 = datetime(2024, 3, 5, 10, 0)    # the next server day


def close(a, b):
    return abs(a - b) < 1e-9


# ---------------------------------------------------------------------------
# position_size
# ---------------------------------------------------------------------------
def test_01_normal_case():
    # equity 10,000 x 0.5%           = 50 USD of risk
    # stop 10 USD x 100 oz per lot   = 1,000 USD lost per 1.0 lot
    # 50 / 1,000                     = 0.05 lot
    # notional cap: 2 x 10,000 / (2,000 x 100) = 0.10 lot, so the cap does not bind
    lots, reason = explain_position_size(10_000, 10.0, CFG, GOLD)
    assert close(lots, 0.05), lots
    assert reason == SIZED_BY_RISK, reason
    assert close(position_size(10_000, 10.0, CFG, GOLD), 0.05)


def test_02_rounds_down_to_the_step():
    # stop 6 USD: 50 / 600 = 0.0833 lot -> 0.08, never 0.09
    assert close(position_size(10_000, 6.0, CFG, GOLD), 0.08)
    # stop 5.01 USD: 50 / 501 = 0.0998 lot -> 0.09, even though it is almost 0.10
    assert close(position_size(10_000, 5.01, CFG, GOLD), 0.09)


def test_03_exact_step_is_not_lost_to_float_error():
    # equity 58,000 x 0.5% = 290 USD; stop 10 USD -> 0.29 lot exactly.
    # In a computer 0.29 / 0.01 = 28.999999999999996; a naive floor would give 0.28.
    assert close(position_size(58_000, 10.0, CFG, GOLD), 0.29)


def test_04_other_volume_step():
    # A symbol with step 0.10 and minimum 0.10: 50 / (2 x 100) = 0.25 lot -> 0.20
    symbol = SymbolInfo(contract_size=100.0, volume_min=0.10, volume_step=0.10, price=20.0)
    assert close(position_size(10_000, 2.0, CFG, symbol), 0.20)


def test_05_minimum_lot_too_risky_gives_zero():
    # stop 60 USD: the minimum 0.01 lot would lose 60 x 100 x 0.01 = 60 USD > 50 USD allowed
    lots, reason = explain_position_size(10_000, 60.0, CFG, GOLD)
    assert lots == 0.0 and reason == MIN_LOT_TOO_RISKY, (lots, reason)


def test_06_minimum_lot_exactly_at_the_limit_is_allowed():
    # stop 50 USD: 0.01 lot loses exactly 50 USD = the allowed risk -> 0.01
    assert close(position_size(10_000, 50.0, CFG, GOLD), 0.01)


def test_07_tiny_stop_cannot_produce_a_huge_lot():
    # stop 0.45 USD: the risk rule alone would allow 50 / 45 = 1.11 lots
    # = 222,222 USD of gold on a 10,000 USD account.
    # The notional cap allows 2 x 10,000 / (2,000 x 100) = 0.10 lot.
    lots, reason = explain_position_size(10_000, 0.45, CFG, GOLD)
    assert close(lots, 0.10), lots
    assert reason == SIZED_BY_NOTIONAL_CAP, reason
    assert lots * GOLD.contract_size * GOLD.price <= 2 * 10_000 + 1e-6


def test_08_notional_cap_below_minimum_lot_gives_zero():
    # equity 500, price 4,000: cap = 2 x 500 / (4,000 x 100) = 0.0025 lot < 0.01
    # (the risk rule alone would allow 2.5 / 50 = 0.05 lot)
    symbol = SymbolInfo(contract_size=100.0, volume_min=0.01, volume_step=0.01, price=4000.0)
    lots, reason = explain_position_size(500, 0.50, CFG, symbol)
    assert lots == 0.0 and reason == NOTIONAL_CAP_BELOW_MIN_LOT, (lots, reason)


def test_09_contract_size_100_is_handled():
    # Forgetting the contract size would give 50 / 10 = 5.0 lots (100 times too big).
    lots = position_size(10_000, 10.0, CFG, GOLD)
    assert close(lots, 0.05) and not close(lots, 5.0), lots
    # The real loss at the stop is the allowed 50 USD, not 5,000 USD.
    loss_at_stop = lots * GOLD.contract_size * 10.0
    assert close(loss_at_stop, 50.0), loss_at_stop
    # A symbol with contract size 1 gets a lot number 100 times larger for the same
    # risk; the notional cap is lifted here to show the pure risk arithmetic.
    loose = RiskConfig(max_notional_multiple=1000.0)
    one_ounce = SymbolInfo(contract_size=1.0, volume_min=0.01, volume_step=0.01, price=2000.0)
    assert close(position_size(10_000, 10.0, loose, one_ounce), 5.0)


def test_10_nan_and_infinite_inputs_give_zero():
    assert position_size(math.nan, 10.0, CFG, GOLD) == 0.0
    assert position_size(10_000, math.nan, CFG, GOLD) == 0.0
    assert position_size(math.inf, 10.0, CFG, GOLD) == 0.0
    assert position_size(10_000, math.inf, CFG, GOLD) == 0.0
    assert position_size(None, 10.0, CFG, GOLD) == 0.0


def test_11_zero_inputs_give_zero():
    assert position_size(0, 10.0, CFG, GOLD) == 0.0
    assert position_size(10_000, 0, CFG, GOLD) == 0.0


def test_12_negative_inputs_give_zero():
    assert position_size(-10_000, 10.0, CFG, GOLD) == 0.0
    assert position_size(10_000, -10.0, CFG, GOLD) == 0.0
    assert position_size(-10_000, -10.0, CFG, GOLD) == 0.0      # two negatives must not cancel


def test_13_bad_symbol_info_gives_zero():
    for bad in [0.0, -100.0, math.nan, math.inf]:
        assert position_size(10_000, 10.0, CFG, SymbolInfo(bad, 0.01, 0.01, 2000.0)) == 0.0
        assert position_size(10_000, 10.0, CFG, SymbolInfo(100.0, bad, 0.01, 2000.0)) == 0.0
        assert position_size(10_000, 10.0, CFG, SymbolInfo(100.0, 0.01, bad, 2000.0)) == 0.0
        assert position_size(10_000, 10.0, CFG, SymbolInfo(100.0, 0.01, 0.01, bad)) == 0.0


def test_14_never_above_the_risk_or_the_cap_on_a_grid():
    # 7 equities x 12 stops x 4 prices = 336 combinations.
    checked = 0
    for equity in [300, 1_000, 5_000, 9_000, 10_000, 25_000, 1_000_000]:
        for stop in [0.45, 0.9, 2, 3.33, 5, 7.77, 10, 15, 25, 40, 50, 80]:
            for price in [1_200, 1_800, 2_650, 4_300]:
                symbol = SymbolInfo(contract_size=100.0, volume_min=0.01, volume_step=0.01, price=price)
                lots = position_size(equity, stop, CFG, symbol)
                assert lots >= 0
                assert lots * 100 * stop <= equity * 0.005 + 1e-6, (equity, stop, price, lots)   # risk
                assert lots * 100 * price <= 2 * equity + 1e-6, (equity, stop, price, lots)       # notional
                assert close(lots / 0.01, round(lots / 0.01)), lots                               # multiple of the step
                checked += 1
    assert checked == 336


def test_15_smaller_equity_gives_a_smaller_lot():
    # After losses the size shrinks: 5,000 x 0.5% = 25 USD; 25 / 1,000 = 0.025 -> 0.02
    assert close(position_size(5_000, 10.0, CFG, GOLD), 0.02)
    assert position_size(5_000, 10.0, CFG, GOLD) < position_size(10_000, 10.0, CFG, GOLD)


# ---------------------------------------------------------------------------
# stop_distance
# ---------------------------------------------------------------------------
def test_16_stop_distance_and_its_minimum():
    # Normal: 1.0 x predicted range of 12 USD = 12 USD
    assert close(stop_distance(12.0, 0.15, CFG), 12.0)
    # Predicted range 0.20 USD is below 3 x spread = 0.45 USD -> 0.45
    assert close(stop_distance(0.20, 0.15, CFG), 0.45)
    # Bad inputs give NaN, and NaN gives a lot size of 0
    for bad in [math.nan, 0.0, -5.0, math.inf]:
        assert math.isnan(stop_distance(bad, 0.15, CFG))
        assert position_size(10_000, stop_distance(bad, 0.15, CFG), CFG, GOLD) == 0.0


# ---------------------------------------------------------------------------
# can_open_trade and the state
# ---------------------------------------------------------------------------
def fresh_state(now=MONDAY_10):
    state = RiskState.new(10_000)
    state.start_day_if_new(now)
    return state


def test_17_fresh_state_may_trade():
    assert can_open_trade(fresh_state(), MONDAY_10, CFG) == (True, OK)


def test_18_second_trade_blocked_while_one_is_open():
    state = fresh_state()
    state.trade_opened()
    assert can_open_trade(state, MONDAY_10, CFG) == (False, MAX_OPEN_TRADES)
    state.trade_closed(+20.0, MONDAY_10, CFG)        # the trade closes
    assert can_open_trade(state, MONDAY_10, CFG) == (True, OK)


def test_19_blocked_hours():
    for hour in [23, 0, 1]:
        now = datetime(2024, 3, 4, hour, 0)
        assert can_open_trade(fresh_state(now), now, CFG) == (False, BLOCKED_HOUR), hour
    for hour in [2, 12, 22]:
        now = datetime(2024, 3, 4, hour, 0)
        assert can_open_trade(fresh_state(now), now, CFG) == (True, OK), hour


def lose(state, usd, now):
    """Open and close one losing trade."""
    state.trade_opened()
    state.trade_closed(-usd, now, CFG)


def test_20_daily_loss_limit_blocks_trades():
    # Start of day 10,000 -> the limit is 2% = 200 USD.
    state = fresh_state()
    lose(state, 150.0, MONDAY_10)
    assert can_open_trade(state, MONDAY_10, CFG) == (True, OK)                 # 150 < 200
    lose(state, 50.0, MONDAY_10)
    assert can_open_trade(state, MONDAY_10, CFG) == (False, DAILY_LOSS_LIMIT)  # 200 >= 200
    # Later the same day it is still blocked.
    assert can_open_trade(state, datetime(2024, 3, 4, 22, 0), CFG) == (False, DAILY_LOSS_LIMIT)


def test_21_daily_loss_limit_resets_on_the_next_server_day():
    state = fresh_state()
    lose(state, 200.0, MONDAY_10)
    assert can_open_trade(state, MONDAY_10, CFG)[0] is False
    # can_open_trade already answers correctly for the next day...
    assert can_open_trade(state, TUESDAY_10, CFG) == (True, OK)
    # ...and after the day has started, the new limit is 2% of 9,800 = 196 USD.
    state.start_day_if_new(TUESDAY_10)
    assert close(state.day_start_equity, 9_800.0)
    lose(state, 195.0, TUESDAY_10)
    assert can_open_trade(state, TUESDAY_10, CFG) == (True, OK)
    lose(state, 1.0, TUESDAY_10)
    assert can_open_trade(state, TUESDAY_10, CFG) == (False, DAILY_LOSS_LIMIT)


def test_22_daily_loss_is_measured_from_the_start_of_the_day():
    # +300 then -250 on the same day: equity 10,050, above the start of the day -> allowed.
    state = fresh_state()
    state.trade_opened()
    state.trade_closed(+300.0, MONDAY_10, CFG)
    lose(state, 250.0, MONDAY_10)
    assert can_open_trade(state, MONDAY_10, CFG) == (True, OK)


def test_23_losses_on_two_days_do_not_add_up_for_the_daily_limit():
    state = fresh_state()
    lose(state, 150.0, MONDAY_10)
    state.start_day_if_new(TUESDAY_10)
    lose(state, 150.0, TUESDAY_10)
    assert can_open_trade(state, TUESDAY_10, CFG) == (True, OK)    # 150 < 2% of 9,850 = 197


def test_24_kill_switch_fires_at_10_percent_below_starting_equity():
    # Kill level = 10,000 x 0.90 = 9,000. Losses are spread over days so that
    # the daily limit is not the rule that blocks.
    state = fresh_state()
    day = 4
    while state.equity > 9_100:
        now = datetime(2024, 3, day, 10, 0)
        state.start_day_if_new(now)
        lose(state, 100.0, now)
        day += 1
    now = datetime(2024, 3, day, 10, 0)
    state.start_day_if_new(now)
    lose(state, 99.0, now)                                   # equity 9,001: still above the level
    assert state.kill_switch is False
    assert can_open_trade(state, now, CFG) == (True, OK)
    lose(state, 1.0, now)                                    # equity 9,000: at the level
    assert state.kill_switch is True and state.kill_switch_time == now
    assert can_open_trade(state, now, CFG) == (False, KILL_SWITCH)


def test_25_kill_switch_never_resets():
    state = fresh_state()
    lose(state, 1_000.0, MONDAY_10)
    assert state.kill_switch is True
    # Not on the next day, not a year later...
    assert can_open_trade(state, TUESDAY_10, CFG) == (False, KILL_SWITCH)
    assert can_open_trade(state, datetime(2025, 3, 4, 10, 0), CFG) == (False, KILL_SWITCH)
    # ...and not even if the equity is somehow back above the starting equity.
    state.equity = 12_000.0
    state.start_day_if_new(datetime(2025, 3, 5, 10, 0))
    assert can_open_trade(state, datetime(2025, 3, 5, 10, 0), CFG) == (False, KILL_SWITCH)
    assert state.kill_switch_time == MONDAY_10               # the first time is kept


def test_26_kill_switch_blocks_even_if_the_flag_was_never_set():
    # Equity is at the kill level but nobody called trade_closed: still blocked.
    state = RiskState.new(10_000)
    state.equity = 8_500.0
    assert can_open_trade(state, MONDAY_10, CFG) == (False, KILL_SWITCH)


def test_27_can_open_trade_does_not_change_the_state():
    state = fresh_state()
    lose(state, 120.0, MONDAY_10)
    before = copy.deepcopy(state)
    for now in [MONDAY_10, TUESDAY_10, datetime(2024, 3, 4, 23, 0)]:
        can_open_trade(state, now, CFG)
    assert state == before


def test_28_settings_are_the_ones_in_the_brief():
    assert CFG.risk_per_trade == 0.005
    assert CFG.stop_range_multiple == 1.0
    assert CFG.min_stop_spreads == 3.0
    assert CFG.hold_candles == 4
    assert CFG.max_open_trades == 1
    assert CFG.max_daily_loss == 0.02
    assert CFG.kill_switch_drawdown == 0.10
    assert CFG.max_notional_multiple == 2.0
    assert CFG.blocked_hours == (23, 0, 1)


# ---------------------------------------------------------------------------
def main():
    tests = [(name, function) for name, function in sorted(globals().items())
             if name.startswith("test_") and callable(function)]
    failed = 0
    for name, function in tests:
        try:
            function()
            print(f"PASS  {name}")
        except AssertionError as error:
            failed += 1
            print(f"FAIL  {name}   assert failed: {error}")
        except Exception as error:      # a crash is also a failure
            failed += 1
            print(f"FAIL  {name}   {type(error).__name__}: {error}")
    print(f"\n{len(tests) - failed} of {len(tests)} tests passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

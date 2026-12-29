"""PART 7 - risk rules as pure functions (Phase 12).

No MT5 calls and no orders in this file. Every function only does arithmetic
on the numbers it is given, so it can be tested without a broker.

THE RULES (all settings live in RiskConfig below)
    1. Risk per trade     0.5% of current equity.
    2. Stop distance      1.0 x predicted range of the next 4 candles in USD,
                          but never less than 3 x spread.
    3. Exit               stop loss, or time exit at the close of candle t+4,
                          whichever comes first. No take profit.
    4. Max open trades    1.
    5. Max daily loss     2% of the equity at the start of the server day.
                          After that: no new trades until the next server day.
    6. Kill switch        no new trades at all once equity is 10% below the
                          starting equity. It never switches back on.
    7. Max notional       2 x equity. A hard cap on the lot size, whatever the
                          stop distance is.
    8. Blocked hours      no new trades in server hours 23, 0 and 1.

UNITS
    stop_distance_usd is a PRICE distance in USD per ounce (for example 12.50).
    One lot of XAUUSD is contract_size = 100 ounces, so
        loss in USD if the stop is hit = stop_distance_usd x contract_size x lots
        notional in USD                = price x contract_size x lots
"""
import math
from dataclasses import dataclass
from datetime import date, datetime


# ---------------------------------------------------------------------------
# Settings. Fixed. Do not tune after seeing results.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade: float = 0.005          # 0.5% of current equity
    stop_range_multiple: float = 1.0       # stop = 1.0 x predicted 4-candle range
    min_stop_spreads: float = 3.0          # stop is at least 3 x spread
    hold_candles: int = 4                  # time exit at the close of candle t+4
    max_open_trades: int = 1
    max_daily_loss: float = 0.02           # 2% of the start-of-day equity
    kill_switch_drawdown: float = 0.10     # 10% below the starting equity
    max_notional_multiple: float = 2.0     # notional never above 2 x equity
    blocked_hours: tuple = (23, 0, 1)      # server hours without new trades


@dataclass(frozen=True)
class SymbolInfo:
    """The few symbol facts the sizing needs.

    They map to MT5's symbol_info fields: trade_contract_size, volume_min,
    volume_step, volume_max, and the current price (ask or bid).
    """
    contract_size: float                   # ounces per 1.0 lot (XAUUSD: 100)
    volume_min: float                      # smallest lot the broker accepts
    volume_step: float                     # lots must be a multiple of this
    price: float                           # current price, USD per ounce
    volume_max: float = math.inf           # largest lot the broker accepts


# Reasons returned by explain_position_size() and can_open_trade().
SIZED_BY_RISK = "ok: sized by risk"
SIZED_BY_NOTIONAL_CAP = "ok: limited by notional cap"
SIZED_BY_VOLUME_MAX = "ok: limited by broker maximum lot"
INVALID_INPUT = "invalid input"
MIN_LOT_TOO_RISKY = "minimum lot would risk too much"
NOTIONAL_CAP_BELOW_MIN_LOT = "notional cap below minimum lot"

OK = "ok"
KILL_SWITCH = "kill switch"
DAILY_LOSS_LIMIT = "daily loss limit"
MAX_OPEN_TRADES = "max open trades"
BLOCKED_HOUR = "blocked hour"


def _is_positive_number(x):
    """True only for a real, finite number above 0 (not NaN, not infinite)."""
    try:
        return math.isfinite(x) and x > 0
    except TypeError:          # None, text, ...
        return False


# ---------------------------------------------------------------------------
# Stop distance
# ---------------------------------------------------------------------------
def stop_distance(predicted_range_usd, spread_usd, cfg):
    """Stop distance in USD per ounce.

    = stop_range_multiple x predicted range, but at least min_stop_spreads x spread.
    Returns NaN if an input is not a positive finite number (position_size then gives 0).
    """
    if not (_is_positive_number(predicted_range_usd) and _is_positive_number(spread_usd)):
        return math.nan
    return max(cfg.stop_range_multiple * predicted_range_usd, cfg.min_stop_spreads * spread_usd)


# ---------------------------------------------------------------------------
# Position size
# ---------------------------------------------------------------------------
def explain_position_size(equity, stop_distance_usd, cfg, symbol_info):
    """Return (lots, reason). position_size() is this function without the reason."""
    # --- Refuse anything that is zero, negative, NaN or infinite -------------
    numbers = [
        equity, stop_distance_usd,
        symbol_info.contract_size, symbol_info.volume_min, symbol_info.volume_step, symbol_info.price,
        cfg.risk_per_trade, cfg.max_notional_multiple,
    ]
    if not all(_is_positive_number(x) for x in numbers):
        return 0.0, INVALID_INPUT

    # --- Lot size allowed by the risk rule ------------------------------------
    # USD we are willing to lose on this trade.
    risk_usd = equity * cfg.risk_per_trade
    # USD lost by ONE lot if the stop is hit. The contract size is used here,
    # so "0.05 lot" really means 0.05 x 100 ounces.
    loss_per_lot = stop_distance_usd * symbol_info.contract_size
    lots_by_risk = risk_usd / loss_per_lot

    # --- Lot size allowed by the notional cap ---------------------------------
    # USD value of ONE lot at the current price.
    notional_per_lot = symbol_info.price * symbol_info.contract_size
    lots_by_cap = cfg.max_notional_multiple * equity / notional_per_lot

    # --- Minimum lot checks ----------------------------------------------------
    # 1e-9 lots of tolerance, so that a value that is exactly the minimum lot
    # is not lost to floating-point noise (0.01 stored as 0.00999999...).
    if lots_by_risk < symbol_info.volume_min - 1e-9:
        return 0.0, MIN_LOT_TOO_RISKY            # even the smallest lot risks more than allowed
    if lots_by_cap < symbol_info.volume_min - 1e-9:
        return 0.0, NOTIONAL_CAP_BELOW_MIN_LOT   # even the smallest lot is too large for the account

    # --- Take the smallest of the limits --------------------------------------
    lots, reason = lots_by_risk, SIZED_BY_RISK
    if lots_by_cap < lots:
        lots, reason = lots_by_cap, SIZED_BY_NOTIONAL_CAP
    if symbol_info.volume_max < lots:
        lots, reason = symbol_info.volume_max, SIZED_BY_VOLUME_MAX

    # --- Round DOWN to the volume step -----------------------------------------
    # The tiny 1e-9 stops floating-point noise from losing a whole step
    # (0.29 / 0.01 is 28.999999999999996 in a computer, which would floor to 28).
    steps = math.floor(lots / symbol_info.volume_step + 1e-9)
    lots = round(steps * symbol_info.volume_step, 8)
    if lots < symbol_info.volume_min:
        return 0.0, MIN_LOT_TOO_RISKY
    return lots, reason


def position_size(equity, stop_distance_usd, cfg, symbol_info):
    """Lot size for one trade, rounded DOWN to the volume step.

    Returns 0.0 (= do not trade) if
    - the minimum lot would risk more than risk_per_trade,
    - the notional cap is hit below the minimum lot,
    - any input is zero, negative, NaN or infinite.
    """
    lots, _ = explain_position_size(equity, stop_distance_usd, cfg, symbol_info)
    return lots


# ---------------------------------------------------------------------------
# State: what the rules need to remember between trades
# ---------------------------------------------------------------------------
@dataclass
class RiskState:
    starting_equity: float                 # equity on day one; the kill switch is measured from here
    equity: float                          # current equity (closed trades only)
    day: date = None                       # the server day the state is in
    day_start_equity: float = None         # equity at the start of that day
    open_trades: int = 0
    kill_switch: bool = False              # once True it stays True
    kill_switch_time: datetime = None

    @classmethod
    def new(cls, starting_equity):
        return cls(starting_equity=starting_equity, equity=starting_equity)

    def start_day_if_new(self, now):
        """Call with the current server time. Starts a new day when the date changes."""
        if self.day != now.date():
            self.day = now.date()
            self.day_start_equity = self.equity

    def trade_opened(self):
        self.open_trades += 1

    def trade_closed(self, pnl_usd, now, cfg):
        """Book a closed trade: update equity and check the kill switch."""
        self.start_day_if_new(now)         # the result belongs to the day the trade closed
        self.equity += pnl_usd
        self.open_trades -= 1
        kill_level = self.starting_equity * (1 - cfg.kill_switch_drawdown)
        if not self.kill_switch and self.equity <= kill_level:
            self.kill_switch = True        # never set back to False anywhere
            self.kill_switch_time = now


# ---------------------------------------------------------------------------
# May a new trade be opened?
# ---------------------------------------------------------------------------
def can_open_trade(state, now, cfg):
    """Return (True, "ok") or (False, reason). Does not change the state.

    now = server time at which the trade would be opened.
    The rules are checked in this order; the first one that blocks is the reason.
    """
    # 1. Kill switch: permanent. Also blocks if equity is at the kill level
    #    but nobody has set the flag yet.
    kill_level = state.starting_equity * (1 - cfg.kill_switch_drawdown)
    if state.kill_switch or state.equity <= kill_level:
        return False, KILL_SWITCH

    # 2. Daily loss limit. If "now" is a new server day, the day starts with
    #    the current equity, so the loss of the day is 0 (the limit has reset).
    same_day = state.day == now.date() and state.day_start_equity is not None
    day_start_equity = state.day_start_equity if same_day else state.equity
    loss_today = day_start_equity - state.equity
    if loss_today >= cfg.max_daily_loss * day_start_equity:
        return False, DAILY_LOSS_LIMIT

    # 3. Only one trade at a time.
    if state.open_trades >= cfg.max_open_trades:
        return False, MAX_OPEN_TRADES

    # 4. Blocked server hours.
    if now.hour in cfg.blocked_hours:
        return False, BLOCKED_HOUR

    return True, OK

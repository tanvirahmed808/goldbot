"""Pattern signals for the live bot: the direction of a new trade, from the closed candles.

The pattern rules themselves live in experiment_patterns.py (Fibonacci retracement, engulfing,
pin bar, Donchian breakout, moving-average cross, RSI reversal, trend pull-back), so that the
bot uses exactly the code that was back-tested. That back-test found NO EDGE AFTER COSTS for
any of them (see results/15_third_fix_news_and_patterns.md). A pattern is offered here only
so that the demo bot can exercise it; it is not a reason to trade real money.

In the bot a pattern gives the DIRECTION only (+1 buy, -1 sell, 0 no signal on this candle).
The stop loss, the lot size, the 4-candle time exit and every safety rule stay the bot's own.
This is not the same exit as in the back-test (pattern stop and target).
"""
import pandas as pd

from experiment_fvg import STRATEGIES as FVG_STRATEGIES
from experiment_patterns import STRATEGIES as PATTERN_STRATEGIES
from experiment_patterns import indicators

STRATEGIES = {**PATTERN_STRATEGIES, **FVG_STRATEGIES}
NAMES = tuple(STRATEGIES)


def signal(candles: pd.DataFrame, name: str) -> int:
    """+1, -1 or 0 for the LAST row of `candles` (closed candles only, oldest first)."""
    if name not in STRATEGIES:
        raise ValueError(f"unknown pattern {name!r}; known: {', '.join(NAMES)}")
    frame = indicators(candles[["time", "open", "high", "low", "close"]].reset_index(drop=True).copy())
    side = STRATEGIES[name](frame)[0]
    return int(side[-1]) if len(side) else 0

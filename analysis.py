"""Market analysis for the dashboard: trend on several time frames, momentum, volatility,
support and resistance, pivot points, Fibonacci levels, Fair Value Gaps, the current signal of
every strategy, and a confluence reading.

Pure calculations on candle tables (columns time, open, high, low, close). Nothing here talks
to MetaTrader 5 or can send an order. The analysis DESCRIBES the market; none of these readings
has a proven edge on gold after costs (see the back-test tables).
"""
import numpy as np
import pandas as pd

import patterns
from experiment_fvg import gaps
from experiment_patterns import indicators


def _f(value, digits=2):
    return None if value is None or not np.isfinite(value) else round(float(value), digits)


def enrich(candles):
    """The indicator columns used everywhere: atr, sma20/50/200, rsi, body."""
    return indicators(candles[["time", "open", "high", "low", "close"]].reset_index(drop=True).copy())


def timeframe_reading(candles, name):
    """One row of the multi-time-frame table, from CLOSED candles."""
    c = enrich(candles)
    last = c.iloc[-1]
    close = float(last["close"])
    above = [close > last[k] for k in ("sma20", "sma50", "sma200") if np.isfinite(last[k])]
    stacked_up = np.isfinite(last["sma200"]) and last["sma20"] > last["sma50"] > last["sma200"]
    stacked_down = np.isfinite(last["sma200"]) and last["sma20"] < last["sma50"] < last["sma200"]
    score = sum(1 if a else -1 for a in above)
    if stacked_up and score == len(above):
        trend, bias = "strong up", 2
    elif stacked_down and score == -len(above):
        trend, bias = "strong down", -2
    elif score > 0:
        trend, bias = "up", 1
    elif score < 0:
        trend, bias = "down", -1
    else:
        trend, bias = "sideways", 0
    rsi = float(last["rsi"]) if np.isfinite(last["rsi"]) else None
    momentum = ("overbought" if rsi is not None and rsi >= 70 else "oversold" if rsi is not None and rsi <= 30
                else "bullish" if rsi is not None and rsi >= 55 else "bearish" if rsi is not None and rsi <= 45 else "neutral")
    atr = float(last["atr"]) if np.isfinite(last["atr"]) else None
    atr_usual = float(c["atr"].tail(200).median()) if c["atr"].notna().sum() > 20 else None
    volatility = (None if not atr or not atr_usual else
                  "high" if atr > 1.3 * atr_usual else "low" if atr < 0.7 * atr_usual else "normal")
    change = float(c["close"].iloc[-1] / c["close"].iloc[-21] - 1) * 100 if len(c) > 21 else None
    return {"timeframe": name, "close": _f(close), "trend": trend, "bias": bias, "sma20": _f(last["sma20"]), "sma50": _f(last["sma50"]),
            "sma200": _f(last["sma200"]), "rsi": _f(rsi, 1), "momentum": momentum, "atr": _f(atr), "volatility": volatility,
            "change_20": _f(change), "last_candle": str(last["time"])}


def swing_levels(candles, width=5, keep=4):
    """Support and resistance: recent swing lows below the price and swing highs above it.
    A swing high is a candle whose high is the highest of `width` candles on each side."""
    high, low = candles["high"].to_numpy(), candles["low"].to_numpy()
    price = float(candles["close"].iloc[-1])
    highs, lows = [], []
    for i in range(width, len(candles) - width):
        if high[i] == high[i - width:i + width + 1].max():
            highs.append(float(high[i]))
        if low[i] == low[i - width:i + width + 1].min():
            lows.append(float(low[i]))
    resistance = sorted({round(h, 2) for h in highs if h > price})[:keep]
    support = sorted({round(l, 2) for l in lows if l < price}, reverse=True)[:keep]
    return support, resistance


def pivots(daily):
    """Classic floor pivots from the last CLOSED daily candle."""
    daily = daily[daily["high"] > daily["low"]]              # a holiday leaves a flat candle: skip it
    if len(daily) < 1:
        return {}
    d = daily.iloc[-1]
    high, low, close = float(d["high"]), float(d["low"]), float(d["close"])
    p = (high + low + close) / 3
    return {"R2": _f(p + (high - low)), "R1": _f(2 * p - low), "P": _f(p), "S1": _f(2 * p - high), "S2": _f(p - (high - low)),
            "day": str(d["time"])[:10], "day_high": _f(high), "day_low": _f(low)}


def fibonacci_levels(candles, window=48):
    """The retracement levels of the leg inside the last `window` candles (the same leg the
    Fibonacci strategies use)."""
    part = candles.tail(window)
    i_high, i_low = int(part["high"].to_numpy().argmax()), int(part["low"].to_numpy().argmin())
    top, bottom = float(part["high"].max()), float(part["low"].min())
    leg = top - bottom
    if leg <= 0 or i_high == i_low:
        return None
    up = i_low < i_high
    levels = {f"{r * 100:.1f}%": _f(top - r * leg if up else bottom + r * leg) for r in (0.236, 0.382, 0.5, 0.618, 0.786)}
    return {"direction": "up-leg (pull-backs are buys)" if up else "down-leg (pull-backs are sells)", "up": bool(up),
            "high": _f(top), "low": _f(bottom), "levels": levels}


def open_gaps(candles, life=48, keep=6):
    """Fair Value Gaps of the last `life` candles that the price has not filled yet."""
    c = enrich(candles)
    kind, bottom, top = gaps(c)
    high, low = c["high"].to_numpy(), c["low"].to_numpy()
    found = []
    for t in range(max(2, len(c) - life), len(c)):
        if kind[t] == 0:
            continue
        later_low = low[t + 1:].min() if t + 1 < len(c) else np.inf
        later_high = high[t + 1:].max() if t + 1 < len(c) else -np.inf
        filled = later_low <= bottom[t] if kind[t] == 1 else later_high >= top[t]
        if not filled:
            found.append({"kind": "bullish" if kind[t] == 1 else "bearish", "bottom": _f(bottom[t]), "top": _f(top[t]),
                          "time": int(pd.Timestamp(c["time"].iloc[t]).timestamp()), "label": str(c["time"].iloc[t])})
    return found[-keep:]


def strategy_signals(candles):
    """What every strategy says for the newest CLOSED candle: 1 buy, -1 sell, 0 nothing."""
    out = []
    for name in patterns.NAMES:
        try:
            value = patterns.signal(candles, name)
        except Exception as error:                      # one failing rule must not take the page down
            out.append({"name": name, "signal": 0, "error": str(error)[:80]})
            continue
        out.append({"name": name, "signal": int(value)})
    return out


def read_candle(c, i=-1, support=(), resistance=(), events=(), minutes=60):
    """Names the candle at row i of an enriched table and says, in plain words, what happened
    inside it and how traders usually read it.

    'Why it formed' is answered with what can be SEEN: who pushed the price where inside the
    candle, how big it was against the usual size, whether it touched a support or resistance
    level, and whether a US news release came out during it. The real cause of a candle is
    orders nobody can see; and a pattern's usual reading is a tradition, not a tested edge."""
    i = i if i >= 0 else len(c) + i
    row = c.iloc[i]
    o, h, l, cl = (float(row[k]) for k in ("open", "high", "low", "close"))
    span, body = h - l, abs(cl - o)
    atr = float(row["atr"]) if np.isfinite(row["atr"]) else None
    if span <= 0:
        return {"time": str(row["time"]), "name": "Flat candle", "bias": 0, "what": "The price did not move.", "meaning": "No trading interest.",
                "context": [], "size": None}
    upper, lower = h - max(o, cl), min(o, cl) - l
    up = cl > o
    body_share, upper_share, lower_share = body / span, upper / span, lower / span
    before = float(c["close"].iloc[i - 5]) if i >= 5 else o
    after_fall, after_rise = o < before - (atr or 0) * 0.5, o > before + (atr or 0) * 0.5
    prev = c.iloc[i - 1] if i >= 1 else None
    name, bias, meaning = None, 0, ""

    if i >= 2:                                                      # three-candle patterns first
        a, b = c.iloc[i - 2], c.iloc[i - 1]
        a_body, b_body = float(a["close"] - a["open"]), float(b["close"] - b["open"])
        a_mid = float(a["open"] + a["close"]) / 2
        big = (atr or span) * 0.6
        if a_body < -big and abs(b_body) < abs(a_body) * 0.4 and up and cl > a_mid:
            name, bias, meaning = "Morning star", 1, ("A strong fall, then a small undecided candle, then buyers took back more than half of the fall. "
                                                      "Usually read as a turn upward.")
        elif a_body > big and abs(b_body) < abs(a_body) * 0.4 and not up and cl < a_mid:
            name, bias, meaning = "Evening star", -1, ("A strong rise, then a small undecided candle, then sellers took back more than half of the rise. "
                                                       "Usually read as a turn downward.")
        elif a_body > big * 0.8 and b_body > big * 0.8 and up and body > big * 0.8 and cl > b["close"] > a["close"]:
            name, bias, meaning = "Three white soldiers", 1, "Three strong rising candles in a row: buyers are in control. Usually read as continuation upward."
        elif a_body < -big * 0.8 and b_body < -big * 0.8 and not up and body > big * 0.8 and cl < b["close"] < a["close"]:
            name, bias, meaning = "Three black crows", -1, "Three strong falling candles in a row: sellers are in control. Usually read as continuation downward."
    if name is None and prev is not None:
        p_o, p_c, p_h, p_l = (float(prev[k]) for k in ("open", "close", "high", "low"))
        if p_c < p_o and up and cl >= p_o and o <= p_c and body > abs(p_c - p_o):
            name, bias, meaning = "Bullish engulfing", 1, ("This rising candle's body covers the whole body of the falling candle before it: "
                                                           "buyers overpowered the sellers. Usually read as a turn upward, stronger after a fall.")
        elif p_c > p_o and not up and cl <= p_o and o >= p_c and body > abs(p_c - p_o):
            name, bias, meaning = "Bearish engulfing", -1, ("This falling candle's body covers the whole body of the rising candle before it: "
                                                            "sellers overpowered the buyers. Usually read as a turn downward, stronger after a rise.")
    if name is None:
        if body_share <= 0.1:
            if lower_share >= 0.6 and upper_share <= 0.15:
                name, bias, meaning = "Dragonfly doji", 1, "Sellers pushed far down and buyers brought it all the way back to the open. Usually read as rejection of lower prices."
            elif upper_share >= 0.6 and lower_share <= 0.15:
                name, bias, meaning = "Gravestone doji", -1, "Buyers pushed far up and sellers brought it all the way back to the open. Usually read as rejection of higher prices."
            else:
                name, bias, meaning = "Doji", 0, "Open and close are almost the same: buyers and sellers were in balance. Usually read as indecision; the next candle decides."
        elif lower >= 2 * body and lower_share >= 0.6 and upper_share <= 0.15:
            if after_rise:
                name, bias, meaning = "Hanging man", -1, "A long lower wick after a rise: sellers showed up for the first time. Usually read as a warning that the rise is tiring."
            else:
                name, bias, meaning = "Hammer", 1, "Sellers pushed the price down and buyers took almost all of it back. Usually read as rejection of lower prices, stronger after a fall."
        elif upper >= 2 * body and upper_share >= 0.6 and lower_share <= 0.15:
            if after_fall:
                name, bias, meaning = "Inverted hammer", 1, "A long upper wick after a fall: buyers tried to lift the price for the first time. Usually read as a possible turn upward; needs a rising candle next."
            else:
                name, bias, meaning = "Shooting star", -1, "Buyers pushed the price up and sellers took almost all of it back. Usually read as rejection of higher prices, stronger after a rise."
        elif body_share >= 0.9:
            name, bias, meaning = ("Bullish marubozu", 1, "Almost no wicks: buyers were in control from the open to the close. Usually read as strength.") if up else \
                                  ("Bearish marubozu", -1, "Almost no wicks: sellers were in control from the open to the close. Usually read as weakness.")
        elif prev is not None and h <= float(prev["high"]) and l >= float(prev["low"]):
            name, bias, meaning = "Inside bar", 0, "The whole candle stayed inside the range of the candle before: the market paused. Traders watch which side of that range breaks."
        elif body_share <= 0.3:
            name, bias, meaning = "Spinning top", 0, "A small body with wicks on both sides: both sides tried and neither won. Usually read as indecision."
        else:
            name, bias, meaning = ("Rising candle", 1, "Buyers won this candle.") if up else ("Falling candle", -1, "Sellers won this candle.")

    low_first = (min(o, cl) - l) >= (h - max(o, cl))
    path = (f"dipped to {l:.2f} and came back" if lower_share >= 0.3 and upper_share < 0.3 else
            f"spiked to {h:.2f} and fell back" if upper_share >= 0.3 and lower_share < 0.3 else
            f"swung between {l:.2f} and {h:.2f}" if upper_share >= 0.3 and lower_share >= 0.3 else
            f"moved almost straight from {o:.2f} to {cl:.2f}")
    what = (f"Opened {o:.2f}, {path}, closed {cl:.2f} ({cl - o:+.2f}). Body {body_share:.0%} of the candle, "
            f"upper wick {upper_share:.0%}, lower wick {lower_share:.0%}.")
    context = []
    size = None
    if atr:
        size = round(span / atr, 1)
        context.append(f"Size {span:.2f} USD = {size}x the usual candle: " + (
            "a big candle, many orders hit the market at once." if size >= 1.5 else
            "a small candle, little interest." if size <= 0.5 else "a normal candle."))
    near = (atr or span) * 0.1
    for level in resistance:
        if abs(h - level) <= near or l < level < h:
            context.append(f"It reached resistance {level:.2f}" + (" and closed below it: sellers defended the level." if cl < level else " and closed above it: the level broke."))
            break
    for level in support:
        if abs(l - level) <= near or l < level < h:
            context.append(f"It reached support {level:.2f}" + (" and closed above it: buyers defended the level." if cl > level else " and closed below it: the level broke."))
            break
    start = pd.Timestamp(row["time"])
    during = [e for e in events if start <= e[0] < start + pd.Timedelta(minutes=minutes)]
    if during:
        context.append("News during this candle: " + ", ".join(sorted({e[1] for e in during})[:3]) + ". A release is the most likely reason for a sudden move.")
    for column, label in (("sma20", "20"), ("sma50", "50"), ("sma200", "200")):
        value = row[column]
        if np.isfinite(value) and l <= value <= h and (o - value) * (cl - value) < 0:
            context.append(f"It crossed the {label}-candle average ({value:.2f}) and closed {'above' if cl > value else 'below'} it.")
            break
    return {"time": str(row["time"]), "name": name, "bias": bias, "what": what, "meaning": meaning, "context": context, "size": size,
            "low_first": bool(low_first)}


INVERTED_RELEASES = ("unemployment rate", "jobless claims")        # a HIGHER number is BAD for the dollar
NO_DIRECTION = ("auction", "speech", "crude", "cftc", "press conference", "minutes", "baker hughes", "natural gas")


def _usual_pct(table):
    move = (table["close"] / table["open"] - 1).abs() * 100
    return float(move.tail(200).median()) or 1e-9


def explain_candle(candles, i=-1, minutes=60, others=None, events=(), headlines=(), reaction=None):
    """WHY did this candle form? Collects the evidence that can be measured and ranks it.

    Evidence used: (1) economic releases inside the candle, with their surprise; (2) headlines
    published inside it; (3) what the US dollar (EURUSD, USDJPY), silver and US stocks did in the
    SAME candle; (4) levels that broke or held: the 20-candle range, yesterday's high and low,
    swing support / resistance known BEFORE the candle, round numbers; (5) volume and session.
    Each reason has a weight 1-3. The answer is 'most likely', never certain: the orders
    themselves are not visible to anyone outside the market."""
    others, reaction = others or {}, reaction or {}
    c = enrich(candles)
    i = i if i >= 0 else len(c) + i
    row = c.iloc[i]
    start = pd.Timestamp(row["time"])
    end = start + pd.Timedelta(minutes=minutes)
    o, h, l, cl = (float(row[k]) for k in ("open", "high", "low", "close"))
    atr = float(row["atr"]) if np.isfinite(row["atr"]) else max(h - l, 0.01)
    direction = 1 if cl > o else -1 if cl < o else 0
    word = "rose" if direction == 1 else "fell" if direction == -1 else "did not move"
    size = (h - l) / atr
    before = c.iloc[max(0, i - 300):i]
    support, resistance = swing_levels(before) if len(before) > 20 else ([], [])
    base = read_candle(c, i, support, resistance, (), minutes)
    reasons = []

    def add(weight, title, text):
        reasons.append({"weight": int(weight), "title": title, "text": text})

    # 1. economic releases inside the candle
    for e in events:
        if not (start <= e["time"] < end):
            continue
        name, low_name = e["name"], e["name"].lower()
        past = reaction.get(name)
        usual = f" After this release gold usually moves {past['move_15']:.2f} USD in 15 minutes (a quiet 15 minutes: {past['usual_15']:.2f})." if past else ""
        when = str(e["time"])[11:16]
        actual, forecast = e.get("actual"), e.get("forecast")
        if actual is not None and forecast is not None and actual != forecast and not any(k in low_name for k in NO_DIRECTION):
            strong_usd = (actual > forecast) != any(k in low_name for k in INVERTED_RELEASES)
            expected = -1 if strong_usd else 1
            agrees = direction == expected
            add(3 if e["importance"] == "HIGH" else 2, f"News: {name}",
                f"{name} came out at {when}: {actual:g} against a forecast of {forecast:g}. That is "
                f"{'good' if strong_usd else 'bad'} for the US dollar, which normally pushes gold {'down' if strong_usd else 'up'}. "
                f"Gold {word}: " + ("it reacted the usual way." if agrees else "AGAINST the usual reaction, so something else was stronger "
                                    "(or the market had expected an even bigger surprise).") + usual)
        elif e["importance"] == "HIGH" and not any(k in low_name for k in ("crude", "auction", "baker hughes", "natural gas", "cftc")):
            add(2, f"News: {name}",
                f"{name} was at {when}" + (f" ({actual:g}, as forecast)" if actual is not None and actual == forecast else "")
                + ". Traders reposition around such an event even without a surprise in the number." + usual)
    news_reasons = sorted(reasons, key=lambda r: -r["weight"])
    if len(news_reasons) > 4:                                       # a daily candle can hold a dozen releases
        reasons[:] = news_reasons[:4]
        reasons.append({"weight": 1, "title": "More news", "text": f"{len(news_reasons) - 4} more releases came out inside this candle."})

    # 2. headlines published inside the candle
    junk = ("rate today", "price today", "prices today", " tk ", " rs ", "22k", "24k", "bhari", "per gram", "tola", "city-wise")
    press = [x for x in headlines if start <= x["time"] < end and not any(k in f" {x['title'].lower()} " for k in junk)]
    for item in press[:2]:
        add(1, "What the press wrote then", f"Published at {str(item['time'])[11:16]}: \"{item['title']}\" ({item['source']}).")

    # 3. other markets in the same candle
    def other(symbol):
        table = others.get(symbol)
        if table is None:
            return None
        hit = table[table["time"] == start]
        if hit.empty:
            return None
        pct = float(hit["close"].iloc[0] / hit["open"].iloc[0] - 1) * 100
        return pct, abs(pct) / _usual_pct(table[table["time"] < start])

    gold_pct = (cl / o - 1) * 100
    gold_ratio = abs(gold_pct) / _usual_pct(c.iloc[:i]) if i > 20 else 1.0
    eur, jpy = other("EURUSD"), other("USDJPY")
    dollar = None
    if eur and eur[1] >= 1.5 and abs(eur[0]) >= 0.04 and size >= 0.6:
        dollar = (-1 if eur[0] > 0 else 1, f"EURUSD {eur[0]:+.2f}%, {eur[1]:.1f}x its usual move", eur[1], abs(eur[0]))
    elif jpy and jpy[1] >= 1.5 and abs(jpy[0]) >= 0.04 and size >= 0.6:
        dollar = (1 if jpy[0] > 0 else -1, f"USDJPY {jpy[0]:+.2f}%, {jpy[1]:.1f}x its usual move", jpy[1], abs(jpy[0]))
    if dollar and direction:
        confirmed = eur and jpy and (eur[0] < 0) == (jpy[0] > 0) and min(eur[1], jpy[1]) >= 1.0
        if dollar[0] == -direction:
            add(3 if dollar[2] >= 2.5 and dollar[3] >= 0.15 else 2, "US dollar",
                f"The US dollar {'strengthened' if dollar[0] == 1 else 'weakened'} in the same candle ({dollar[1]}"
                + (", and USDJPY agrees" if confirmed and eur and eur[1] >= 1.5 else "") + "). Gold is priced in dollars, so a "
                f"{'stronger' if dollar[0] == 1 else 'weaker'} dollar pushes it {'down' if dollar[0] == 1 else 'up'}. This matches the candle.")
        else:
            add(1, "US dollar", f"The US dollar {'strengthened' if dollar[0] == 1 else 'weakened'} too ({dollar[1]}), which normally moves gold "
                                f"the other way. Gold {word} anyway: the move came from gold itself (safe-haven or metal-specific orders).")
    elif eur and gold_ratio >= 1.5 and eur[1] < 0.8:
        add(1, "US dollar", f"The dollar was quiet (EURUSD {eur[0]:+.2f}%): this move did not come from the currency side.")
    silver = other("XAGUSD")
    if silver and direction and gold_ratio >= 1.2:
        if silver[1] >= 1.5 and abs(silver[0]) >= 0.08 and (silver[0] > 0) == (direction == 1):
            add(2, "All metals", f"Silver moved the same way ({silver[0]:+.2f}%, {silver[1]:.1f}x its usual move): the whole metals market was "
                                 f"{'bought' if direction == 1 else 'sold'}, not gold alone.")
        elif silver[1] < 0.8:
            add(1, "Gold alone", f"Silver hardly moved ({silver[0]:+.2f}%): the orders were in gold only.")
    stocks = other("US500")
    if stocks and stocks[1] >= 1.5 and abs(stocks[0]) >= 0.08 and direction and size >= 0.6:
        fell = stocks[0] < 0
        text = ("Stocks fell and gold rose: money moved to safety (safe-haven buying)." if fell and direction == 1 else
                "Stocks fell and gold fell too: broad selling, traders raising cash." if fell else
                "Stocks rose and gold fell: money moved out of safety into risk." if direction == -1 else
                "Stocks and gold rose together: broad buying, usually on a weaker dollar or lower rate expectations.")
        add(2, "US stocks", f"US500 {stocks[0]:+.2f}% ({stocks[1]:.1f}x its usual move). {text}")

    # 4. levels
    if len(before) >= 20:
        top, bottom = float(before["high"].tail(20).max()), float(before["low"].tail(20).min())
        if cl > top:
            add(2, "Break-out", f"It closed above the high of the 20 candles before ({top:.2f}). Above such a high sit the stop orders of "
                                "sellers and the buy orders of break-out traders; when they trigger, they push the price further up.")
        elif cl < bottom:
            add(2, "Break-down", f"It closed below the low of the 20 candles before ({bottom:.2f}). Below such a low sit the stop orders of "
                                 "buyers and the sell orders of break-out traders; when they trigger, they push the price further down.")
        elif h > top and cl < top:
            add(2, "Failed break (stop hunt)", f"It went above the 20-candle high ({top:.2f}) to {h:.2f} and closed back below it. "
                                               "The stops above the high were triggered, no new buyers followed, and sellers took over.")
        elif l < bottom and cl > bottom:
            add(2, "Failed break (stop hunt)", f"It went below the 20-candle low ({bottom:.2f}) to {l:.2f} and closed back above it. "
                                               "The stops below the low were triggered, no new sellers followed, and buyers took over.")
    if minutes < 1440:
        days = c.iloc[:i + 1].groupby(c["time"].iloc[:i + 1].dt.date).agg(high=("high", "max"), low=("low", "min"))
        if len(days) >= 2:
            y_high, y_low = float(days["high"].iloc[-2]), float(days["low"].iloc[-2])
            if l < y_high < h:
                add(2, "Yesterday's high", f"It traded through yesterday's high ({y_high:.2f}) and closed {'above' if cl > y_high else 'back below'} it. "
                                           "Many traders place orders at that level.")
            if l < y_low < h:
                add(2, "Yesterday's low", f"It traded through yesterday's low ({y_low:.2f}) and closed {'below' if cl < y_low else 'back above'} it. "
                                          "Many traders place orders at that level.")
    near = atr * 0.1
    for level in support[:3]:
        if l - near <= level <= h:
            held = cl > level
            add(2, "Support", f"It reached the support {level:.2f} (a low where the price turned before)" + (
                " and closed above it: buy orders waiting there absorbed the selling." if held else
                " and closed below it: the buyers there gave up, and their stop orders added to the selling."))
            break
    for level in resistance[:3]:
        if l <= level <= h + near:
            held = cl < level
            add(2, "Resistance", f"It reached the resistance {level:.2f} (a high where the price turned before)" + (
                " and closed below it: sell orders waiting there absorbed the buying." if held else
                " and closed above it: the sellers there gave up, and their stop orders added to the buying."))
            break
    step = 50 if cl > 1000 else 5
    figure = round(cl / step) * step
    if l < figure < h and size >= 0.8:
        add(1, "Round number", f"It crossed the round number {figure:.0f} and closed {'above' if cl > figure else 'below'} it. "
                               "Round numbers attract orders and option barriers.")

    # 5. volume and session
    if "tick_volume" in candles.columns and i > 30:
        volume = candles["tick_volume"].to_numpy()
        usual = float(np.median(volume[max(0, i - 50):i])) or 1.0
        ratio = float(volume[i]) / usual
        if ratio >= 1.5:
            add(1, "Heavy trading", f"Activity was {ratio:.1f}x the usual: many traders took part, so the move has weight.")
        elif ratio <= 0.6 and size >= 1.0:
            add(1, "Thin trading", f"Activity was only {ratio:.1f}x the usual: few orders moved the price a lot, so the move is easy to reverse.")
    if minutes <= 60 and size >= 1.2:
        hour = start.hour
        opening = {10: "the London open", 15: "the New York open", 16: "the New York open (US data and stock-market hours)", 1: "the market's re-opening after the nightly break"}.get(hour)
        if opening:
            add(1, "Session", f"It formed at {opening}: a new group of traders arrives and volume jumps at this hour every day.")

    reasons.sort(key=lambda r: -r["weight"])
    strongest = reasons[0]["weight"] if reasons else 0
    if size < 0.6 and strongest < 2:
        cause, confidence = "No special cause: a quiet candle, ordinary back-and-forth of small orders.", "none needed"
    elif strongest < 2 and size < 1.3:
        cause, confidence = "An ordinary candle: no news, no level broken, no push from the dollar. Normal trading.", "none needed"
    elif strongest < 2:
        cause, confidence = ("No visible cause for a candle this big: no news, no level, no move in the dollar, silver or stocks. "
                             "Most likely a few large orders, which cannot be seen from outside."), "unknown"
    else:
        cause = "Most likely: " + reasons[0]["title"] + (f", together with {reasons[1]['title']}" if len(reasons) > 1 and reasons[1]["weight"] >= 2 else "") + "."
        confidence = {3: "strong evidence", 2: "likely"}.get(strongest, "weak evidence")
    return {**base, "cause": cause, "confidence": confidence, "reasons": reasons, "move_pct": round(gold_pct, 3),
            "epoch": int(start.timestamp())}


def candle_names(candles):
    """The pattern name of every candle (for the chart's tool-tip). Plain rising / falling candles give ''."""
    c = enrich(candles)
    out = []
    for i in range(len(c)):
        name = read_candle(c, i)["name"] if i >= 14 else ""
        out.append("" if name in ("Rising candle", "Falling candle") else name)
    return out


PIP = 0.10                     # one pip of gold = 0.10 USD of price = 10 points
SCALP_TARGET_PIPS = 50
SCALP_STOP_PIPS = 25


def scalp_ideas(frames, bid, ask, h1_bias, h1_atr, support, resistance, history=None):
    """Short-term trade ideas with a 50-pip target, from the M1, M5 and M15 charts.

    An idea = one strategy rule that fired on one of the 3 newest CLOSED candles of that time frame.
    Entry at the price now, take profit 50 pips (5.00 USD), stop loss 25 pips (2.50 USD).
    Stars (0-3): with the H1 trend, room of 50 pips before the next H1 level, and an H1 candle
    that usually moves at least 50 pips. Each idea also says how much room there is to the next H1
    level in its way, and what the same rule did in the back-test (data/scalp_results.json).
    A list of candidates, NOT a recommendation: no rule beat a coin flip after costs."""
    history = history or {}
    target, stop = SCALP_TARGET_PIPS * PIP, SCALP_STOP_PIPS * PIP
    ideas = []
    for name, candles in frames.items():
        c = enrich(candles.tail(320))
        atr = _f(c["atr"].iloc[-1])
        for strategy in patterns.NAMES:
            try:
                last = [int(v) for v in patterns.STRATEGIES[strategy](c)[0][-3:]]
            except Exception:
                continue
            age = next((k for k, v in enumerate(reversed(last)) if v != 0), None)      # 0 = the newest closed candle
            if age is None:
                continue
            side = last[-1 - age]
            entry = ask if side == 1 else bid
            wall = (resistance[0] if resistance else None) if side == 1 else (support[0] if support else None)
            room = None if wall is None else round(abs(wall - entry), 2)
            with_trend = (h1_bias > 0) == (side == 1) if h1_bias else None
            past = history.get(f"{name}|{strategy}|sl{stop:g}|{'h1trend' if with_trend else 'nofilter'}") or {}
            quality = (1 if with_trend else 0) + (1 if room is None or room >= target else 0) + (1 if h1_atr and h1_atr >= target else 0)
            ideas.append({"timeframe": name, "strategy": strategy, "side": "BUY" if side == 1 else "SELL",
                          "candle": str(c["time"].iloc[-1 - age])[5:16], "age": age, "entry": _f(entry), "tp": _f(entry + side * target),
                          "sl": _f(entry - side * stop), "tp_usd": target, "sl_usd": stop, "atr": atr,
                          "with_h1_trend": with_trend, "room": room, "room_ok": room is None or room >= target,
                          "stars": quality, "past_trades": past.get("trades"), "past_win_rate": past.get("win_rate"),
                          "past_net": past.get("net_usd")})
    return sorted(ideas, key=lambda i: -i["stars"])


def level_setups(h1, m15, readings, support, resistance, bid, ask, news_hours=None):
    """Trades AT a level: sell at H1 resistance, buy at H1 support. One row per level (two nearest per side).

    Each row has a state (FAR, NEAR, IN ZONE, REJECTED), an entry at the price now, a stop beyond the
    level (level + 0.5 ATR), a target at the next level on the other side (at least 1.2 x and at most
    3 x the stop) and five yes/no checks. Grade A = 5 checks, B = 4 with the trend, C = the rest
    (a trade against the H1 + H4 + D1 trend is never better than C).

    HONEST NOTE: a mechanical version of this rule lost money in the back-test (experiment_levels.py,
    results/19). These rows are an aid for a person who decides; the signal journal of the dashboard
    measures what they are worth from now on."""
    atr = float(enrich(h1)["atr"].iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        return []
    by_name = {r["timeframe"]: r["bias"] for r in readings}
    big = sum(by_name.get(name, 0) for name in ("H1", "H4", "D1"))
    trend_side = 1 if big >= 2 else -1 if big <= -2 else 0
    last = m15.iloc[-1]
    o, h, l, c = (float(last[k]) for k in ("open", "high", "low", "close"))
    body, zone = abs(c - o), 0.25 * atr
    out = []
    for side, levels, others in ((-1, resistance, support), (1, support, resistance)):
        price = bid if side == -1 else ask
        for level in levels[:2]:
            distance = (level - price) * -side                      # how far the price still is from the level
            if distance < -zone:
                continue                                            # the level is already broken
            if side == -1:
                wick, touched, back = h - max(o, c), h >= level - zone, c < level
            else:
                wick, touched, back = min(o, c) - l, l <= level + zone, c > level
            rejected = bool(touched and back and wick >= max(body, 0.05 * atr))
            state = "REJECTED" if rejected and distance <= atr else "IN ZONE" if distance <= zone else "NEAR" if distance <= atr else "FAR"
            stop = level - side * 0.5 * atr
            stop_usd = abs(stop - price)
            room = [abs(x - price) for x in others if abs(x - price) >= 1.2 * stop_usd]
            target_usd = min(min(room), 3 * stop_usd) if room else 1.5 * stop_usd
            checks = [
                ["H1 + H4 + D1 trend agrees", trend_side == side],
                ["M15 candle rejected the level", rejected],
                ["a real level gives 1.2 x the stop or more", bool(room)],
                ["no high-impact US news within 1 hour", news_hours is None or news_hours > 1],
                ["stop is 0.5 to 2 usual H1 candles", 0.5 * atr <= stop_usd <= 2 * atr],
            ]
            passed = sum(1 for _, ok in checks if ok)
            out.append({"side": "SELL" if side == -1 else "BUY", "level": round(level, 2), "state": state,
                        "distance": round(distance, 2), "distance_atr": round(distance / atr, 2), "entry": round(price, 2),
                        "sl": round(stop, 2), "tp": round(price + side * target_usd, 2), "sl_usd": round(stop_usd, 2),
                        "tp_usd": round(target_usd, 2), "ratio": round(target_usd / stop_usd, 2) if stop_usd else None,
                        "checks": checks, "passed": passed, "grade": "A" if passed == 5 else "B" if passed == 4 and trend_side == side else "C",
                        "atr": round(atr, 2), "candle": str(last["time"])})
    order = {"REJECTED": 0, "IN ZONE": 1, "NEAR": 2, "FAR": 3}
    return sorted(out, key=lambda r: (order[r["state"]], -r["passed"], r["distance"]))


def confluence(readings, signals):
    """The market bias: score = sum(weight x direction) / sum(weight) over the time frames, from -1 to +1.
    The longer time frames weigh more. The entry rules that fired on the last H1 candle are counted
    apart: several of them are bounce rules that buy a falling market, so they are not part of the bias.
    Descriptive only."""
    weights = {"M1": 0.5, "M5": 1, "M15": 1, "H1": 2, "H4": 2, "D1": 2}
    used = [(r["timeframe"], weights.get(r["timeframe"], 1), (r["bias"] > 0) - (r["bias"] < 0)) for r in readings]
    total = sum(w for _, w, _ in used) or 1
    score = sum(w * s for _, w, s in used) / total
    buys = sum(1 for s in signals if s["signal"] == 1)
    sells = sum(1 for s in signals if s["signal"] == -1)
    label = ("bullish" if score >= 0.6 else "slightly bullish" if score >= 0.2 else
             "bearish" if score <= -0.6 else "slightly bearish" if score <= -0.2 else "mixed")
    return {"label": label, "score": round(score, 2), "scale": 1,
            "up": [n for n, _, s in used if s > 0], "down": [n for n, _, s in used if s < 0],
            "flat": [n for n, _, s in used if s == 0], "weights": weights,
            "buy_signals": int(buys), "sell_signals": int(sells), "rules": len(signals)}


def session(server_time):
    """Which trading session the server hour falls in (the server clock is about UTC+2/+3)."""
    hour = pd.Timestamp(server_time).hour
    if hour in (23, 0):
        return "nightly break (market closed)"
    if 1 <= hour < 9:
        return "Asian session (usually quiet)"
    if 9 <= hour < 15:
        return "London session"
    if 15 <= hour < 19:
        return "London + New York overlap (usually the most active hours)"
    return "New York session"

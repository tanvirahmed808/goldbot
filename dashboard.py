"""Gold bot terminal: a local dashboard for the XAUUSD demo bot.

Run:   python dashboard.py        then open  http://127.0.0.1:8765  in a browser.

What it does
- Live price, chart with overlays, running trades with their profit or loss (read from the
  MT5 terminal: copy_rates_from_pos, symbol_info_tick, positions_get, account_info).
- Market analysis (analysis.py): trend on M15 / H1 / H4 / D1, momentum, volatility, support and
  resistance, pivots, Fibonacci levels, Fair Value Gaps, the signal of every strategy, news.
- Performance: every trade of the bot, win rate, profit factor, equity curve, per strategy,
  and the back-test tables.
- Controls: start or stop the bot's own window and create or delete the STOP file.

- Level setups (sell at resistance, buy at support) with a signal journal that scores every setup afterwards.
- BUY / SELL buttons: they start manual_trade.py, which opens one 0.01-lot trade through bot.py.

What it cannot do: SEND AN ORDER. There is no send call in this file. Only bot.py trades.
It listens on this PC only (127.0.0.1). The page is dashboard.html.
"""
import csv
import io
import json
import math
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

import analysis
import patterns

HERE = Path(__file__).resolve().parent
DB = HERE / "data" / "bot.db"
LOG = HERE / "logs" / "bot.log"
PAGE = HERE / "dashboard.html"
STOP_FILE = HERE / "STOP"
JOURNAL = HERE / "data" / "signals.db"      # the signal journal: the dashboard's own file (bot.db is only read)
JOURNAL_HOURS = 24          # a journal signal that reached neither target nor stop is closed at the price after this
JOURNAL_COST_USD = 0.06     # slippage of 3 points on each side, 0.01 lot (the spread is in the prices already)
PORT = 8765
SYMBOL = "XAUUSD"
ALIVE_MINUTES = 70          # the bot writes at least one line per hour
CONTRACT_SIZE = 100         # XAUUSD: 1 lot = 100 ounces, so 0.01 lot gains 1 USD per 1.00 of price
STRATEGIES = ("model",) + patterns.NAMES
MT5_LOCK = threading.Lock()
JOURNAL_LOCK = threading.Lock()
CACHE = {}
TOKEN = secrets.token_hex(16)   # written into the page; a control request without it is refused
MESSAGE = {"text": "", "time": 0.0}
PROCESSES = {"list": [], "time": 0.0}


# ----------------------------------------------------------------------------- helpers
def cached(key, seconds, make):
    now = time.time()
    hit = CACHE.get(key)
    if hit and now - hit[0] < seconds:
        return hit[1]
    value = make()
    CACHE[key] = (now, value)
    return value


def query(sql, args=()):
    if not DB.exists():
        return [], []
    db = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True, timeout=5)
    try:
        cursor = db.execute(sql, args)
        return [d[0] for d in cursor.description], cursor.fetchall()
    finally:
        db.close()


def records(sql, args=()):
    columns, rows = query(sql, args)
    return [dict(zip(columns, row)) for row in rows]


def epoch(text):
    """Server-time text -> seconds, read as if it were UTC (the chart uses the same convention)."""
    try:
        return int(datetime.fromisoformat(str(text)[:19]).replace(tzinfo=timezone.utc).timestamp())
    except ValueError:
        return None


def mt5_module():
    import MetaTrader5 as mt5
    if not mt5.initialize():
        raise RuntimeError(f"the MT5 terminal is not reachable: {mt5.last_error()}")
    return mt5


def candles(timeframe, count, start=0, symbol=SYMBOL):
    """Candles from the terminal, oldest first. start=1 leaves the forming candle out."""
    with MT5_LOCK:
        mt5 = mt5_module()
        frame = {"M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15, "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4,
                 "D1": mt5.TIMEFRAME_D1}[timeframe]
        rates = mt5.copy_rates_from_pos(symbol, frame, start, count)
    if rates is None or len(rates) == 0:
        raise RuntimeError("the terminal gave no candles")
    table = pd.DataFrame(rates)[["time", "open", "high", "low", "close", "tick_volume"]]
    table["epoch"] = table["time"].astype(int)
    table["time"] = pd.to_datetime(table["time"], unit="s")
    return table


# ----------------------------------------------------------------------------- the bot's processes and controls
def bot_processes():
    """(process id, parent id, command line) of every running bot.py. Asked at most every 10 s."""
    if time.time() - PROCESSES["time"] < 10:
        return PROCESSES["list"]
    script = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'bot\\.py' } | "
              "ForEach-Object { \"$($_.ProcessId)|$($_.ParentProcessId)|$($_.CommandLine)\" }")
    found = []
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            parts = line.strip().split("|", 2)
            if len(parts) == 3 and parts[0].isdigit():
                found.append((int(parts[0]), int(parts[1]), parts[2]))
    except Exception:
        pass
    PROCESSES.update(list=found, time=time.time())
    return found


def control(action, strategy="model", sl_usd="", tp_r="", sl_atr="", hold="", breakeven="", lock="", tp_usd=""):
    """The buttons. They start or stop the bot's own window and create or delete the STOP file."""
    PROCESSES["time"] = 0.0
    running = bot_processes()
    if action == "start":
        if running:
            return "The bot is already running. Stop it first to start it with other settings."
        if strategy not in STRATEGIES:
            return "Unknown strategy."
        arguments = [] if strategy == "model" else ["--strategy", strategy]
        try:
            stop, reward = float(sl_usd or 0), float(tp_r if tp_r != "" else 2)
            stop_atr, candles_held = float(sl_atr or 0), int(hold if hold != "" else 4)
            even, keep = float(breakeven or 0), float(lock or 0)
        except ValueError:
            return "Stop loss, take profit and hold time must be numbers."
        if not 0 <= stop <= 500 or not 0 <= reward <= 20 or not 0 <= stop_atr <= 10 or not 0 <= candles_held <= 120:
            return ("Stop loss must be from 0 to 500 USD (or 0 to 10 ATR), the take-profit ratio from 0 to 20 "
                    "and the hold time from 0 to 120 candles.")
        if not 0 <= even <= 20:
            return "Break-even must be from 0 (off) to 20 times the risk."
        if even == 0:
            keep = 0.0
        if keep < 0 or (keep > 0 and keep >= even):
            return "The locked profit must be 0 or more, and below the break-even trigger."
        if stop > 0 and stop_atr > 0:
            return "Give the stop loss in USD or in ATR, not both."
        if candles_held == 0 and reward == 0:
            return "Without a time exit (hold 0) a take profit is needed."
        if stop > 0:
            arguments += ["--sl-usd", f"{stop:g}"]
        if stop_atr > 0:
            arguments += ["--sl-atr", f"{stop_atr:g}"]
        arguments += ["--tp-r", f"{reward:g}", "--hold-candles", str(candles_held)]
        if even > 0:
            arguments += ["--breakeven-r", f"{even:g}"]
            if keep > 0:
                arguments += ["--lock-r", f"{keep:g}"]
        # The bot gets its own console window, started through a helper that ends at once. So the bot is
        # not a child of this server: stopping or restarting the dashboard can never take the bot with it.
        line = " ".join([f'"{HERE / "run_bot_custom.bat"}"', *arguments])
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"Start-Process cmd.exe -ArgumentList '/k', '{line}' -WorkingDirectory '{HERE}'"],
                       cwd=str(HERE), capture_output=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        PROCESSES["time"] = 0.0
        return (f"Started the bot in its own window: strategy {strategy}, stop loss "
                f"{f'{stop_atr:g} x ATR' if stop_atr else 'from the volatility model' if stop == 0 else f'{stop:g} USD'}, take profit "
                f"{'none' if reward == 0 else f'{reward:g} x the stop'}, "
                f"{'no time exit' if candles_held == 0 else f'time exit after {candles_held} candles'}, "
                f"{f'stop loss to the entry price plus {keep:g} x the risk when ahead by {even:g} x the risk' if even else 'no break-even move'}. "
                "The first log lines appear within a minute.")
    if action == "stop":
        if not running:
            return "No bot is running."
        ids = {pid for pid, _, _ in running}
        roots = {parent for _, parent, _ in running if parent not in ids}       # the windows that restart the bot
        for pid in roots | ids:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        PROCESSES["time"] = 0.0
        return ("The bot is stopped: nothing is sent any more, no entry and NO EXIT. An open position is NOT closed by this; "
                "it keeps its stop loss and take profit on the server. Look at the Trade tab of the terminal.")
    if action in ("close", "close_check"):
        # The dashboard sends no order itself. It starts close_now.py, which calls the bot's own
        # close function with all of its gates. "close_check" only asks the terminal (nothing is sent).
        done = subprocess.run([sys.executable, str(HERE / "close_now.py")] + (["--dry"] if action == "close_check" else []),
                              cwd=str(HERE), capture_output=True, text=True, timeout=120,
                              creationflags=subprocess.CREATE_NO_WINDOW)
        lines = [line for line in (done.stdout or "").splitlines() if line.strip()]
        CACHE.clear()
        return lines[-1] if lines else f"The close script gave no answer (exit code {done.returncode}). Look at the bot log."
    if action in ("buy", "sell", "buy_check", "sell_check"):
        # A trade by hand. The dashboard still sends nothing itself: it starts manual_trade.py, which uses
        # the bot's own order function with all of its gates. "..._check" only asks the terminal.
        side, check = action.split("_")[0], action.endswith("_check")
        try:
            stop, target = float(sl_usd or 0), float(tp_usd or 0)
            stop_atr, reward = float(sl_atr or 2), float(tp_r if tp_r != "" else 1.5)
        except ValueError:
            return "Stop loss and take profit must be numbers."
        arguments = ["--side", side] + (["--sl-usd", f"{stop:g}", "--tp-usd", f"{target:g}"] if stop > 0
                                        else ["--sl-atr", f"{stop_atr:g}", "--tp-r", f"{reward:g}"]) + (["--dry"] if check else [])
        done = subprocess.run([sys.executable, str(HERE / "manual_trade.py")] + arguments, cwd=str(HERE), capture_output=True,
                              text=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
        lines = [line for line in (done.stdout or "").splitlines() if line.strip()]
        CACHE.clear()
        answer = lines[-1] if lines else f"The trade script gave no answer (exit code {done.returncode}). Look at the bot log."
        if answer.startswith("OPENED") and not running:
            answer += (" WARNING: the bot is NOT running, so only the stop loss and take profit on the server protect this trade "
                       "(no profit lock, no time exit). Start the bot to have it managed.")
        return answer
    if action == "pause":
        STOP_FILE.write_text("", encoding="utf-8")
        return "New entries are paused (STOP file created). A position the bot has is still closed at its exit."
    if action == "resume":
        if STOP_FILE.exists():
            STOP_FILE.unlink()
        return "New entries are allowed again (STOP file deleted)."
    return "Unknown action."


# ----------------------------------------------------------------------------- live
def live():
    with MT5_LOCK:
        mt5 = mt5_module()
        tick = mt5.symbol_info_tick(SYMBOL)
        open_positions = mt5.positions_get(symbol=SYMBOL) or ()
        account = mt5.account_info()
        terminal = mt5.terminal_info()
    positions = [{"side": "BUY" if p.type == 0 else "SELL", "volume": float(p.volume),
                  "entry": float(p.price_open), "sl": float(p.sl), "tp": float(p.tp), "now": float(p.price_current),
                  "profit": float(p.profit) + float(getattr(p, "swap", 0.0)), "opened": int(p.time),
                  "by": "bot" if str(p.comment).startswith("goldbot") else "other"} for p in open_positions]
    running = bot_processes()
    last = records("SELECT created_utc, server_time, action, reason, mode, candle_time FROM decisions "
                   "WHERE NOT (mode = 'DRY_RUN' AND reason LIKE 'manual %') ORDER BY id DESC LIMIT 1")    # not a "check only" of a button
    state = dict(query("SELECT key, value FROM state")[1])
    log_age = (time.time() - LOG.stat().st_mtime) / 60 if LOG.exists() else None
    command = next((c for _, _, c in running if "bot.py" in c), "")
    age = "no log file" if log_age is None else f"last log line {log_age:.0f} min ago"
    reason = "" if running else (f"No bot.py process is running on this PC ({age}). It was stopped, its window was closed, "
                                 "or it could not start. Nothing is sent: no entry and no exit.")
    unmanaged = not running and any(p["by"] == "bot" for p in positions)
    return {
        "server_offset_hours": round((int(tick.time) - time.time()) / 3600),
        "bot_reason": reason, "unmanaged_position": unmanaged,
        "bid": float(tick.bid), "ask": float(tick.ask), "spread_points": round((tick.ask - tick.bid) * 100), "tick_time": int(tick.time),
        "session": analysis.session(pd.Timestamp(int(tick.time), unit="s")),
        "positions": positions, "floating": sum(p["profit"] for p in positions),
        "equity": float(account.equity), "balance": float(account.balance), "margin_free": float(account.margin_free),
        "demo": account.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO, "server": account.server,
        "algo_trading": bool(terminal.trade_allowed), "connected": bool(terminal.connected),
        "bot": {"running": bool(running), "alive": log_age is not None and log_age < ALIVE_MINUTES, "command": command[-90:],
                "log_age_minutes": None if log_age is None else round(log_age, 1), "paused": STOP_FILE.exists(),
                "mode": last[0]["mode"] if last else None, "last": last[0] if last else None,
                "kill_switch": state.get("kill_switch") == "true", "peak_equity": state.get("peak_equity"),
                "day_start_equity": state.get("day_start_equity")},
        "message": MESSAGE["text"] if time.time() - MESSAGE["time"] < 120 else "",
    }


# ----------------------------------------------------------------------------- chart
def chart_update(timeframe, since=None):
    """The whole chart, or (with `since`, a candle's opening time) only the candles from that one on."""
    full = cached(f"chart{timeframe}", 2, lambda: chart(timeframe))
    try:
        since = int(since)
    except (TypeError, ValueError):
        return full
    first = next((i for i, c in enumerate(full["candles"]) if c[0] >= since), None)
    if not first:
        return full
    return {**full, "update": True, **{key: full[key][first:] for key in ("candles", "sma20", "sma50", "sma200", "patterns")}}


def chart(timeframe):
    table = candles(timeframe, 300)
    enriched = analysis.enrich(table)
    closed = table.iloc[:-1]
    support, resistance = analysis.swing_levels(closed)
    marks = []
    for when, purpose, price in query("SELECT server_time, purpose, fill_price FROM fills WHERE fill_price IS NOT NULL "
                                      "AND server_time IS NOT NULL ORDER BY id DESC LIMIT 80")[1]:
        stamp = epoch(when)
        if stamp is not None:
            marks.append([stamp, purpose, price])

    def line(column):
        return [None if not np.isfinite(v) else round(float(v), 2) for v in enriched[column]]
    return {"timeframe": timeframe,
            "candles": [[int(r.epoch), r.open, r.high, r.low, r.close] for r in table.itertuples()],
            "sma20": line("sma20"), "sma50": line("sma50"), "sma200": line("sma200"),
            "support": support, "resistance": resistance, "gaps": analysis.open_gaps(closed),
            "fibonacci": analysis.fibonacci_levels(closed), "marks": marks, "patterns": analysis.candle_names(table)}


# ----------------------------------------------------------------------------- analysis
def upcoming_news(server_now, hours=72, keep=8):
    try:
        import bot                                         # only for its calendar reader; nothing is traded here
        calendar = bot.read_calendar(bot.LIVE_CALENDAR_FILE)
    except Exception as error:
        return {"error": f"calendar not readable: {type(error).__name__}", "events": []}
    soon = calendar[(calendar["server_time"] > server_now) & (calendar["server_time"] <= server_now + pd.Timedelta(hours=hours))
                    & calendar["importance"].isin(["HIGH", "MODERATE"]) & calendar["event_name"].map(concerns_gold)].sort_values("server_time")
    high_first = pd.concat([soon[soon["importance"] == "HIGH"], soon[soon["importance"] != "HIGH"]]).head(keep).sort_values("server_time")
    events = [{"time": str(r.server_time)[:16], "name": r.event_name, "importance": r.importance,
               "hours": round((r.server_time - server_now).total_seconds() / 3600, 1),
               "forecast": None if pd.isna(r.forecast) else float(r.forecast),
               "previous": None if pd.isna(r.previous) else float(r.previous)} for r in high_first.itertuples()]
    next_high = soon[soon["importance"] == "HIGH"].head(1)
    return {"events": events, "next_high_hours": None if next_high.empty else
            round((next_high["server_time"].iloc[0] - server_now).total_seconds() / 3600, 1)}


def concerns_gold(event_name):
    """False for the weekly CFTC position reports of other markets (Nasdaq 100, S&P 500, crude oil ...)."""
    name = str(event_name)
    return "CFTC" not in name or "Gold" in name


def json_file(name):
    path = HERE / "data" / name
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except ValueError:
        return {}


def with_reaction(event):
    """Adds what gold usually did after this release (data/news_reaction.json, made by news_reaction.py)."""
    past = cached("reaction", 600, lambda: json_file("news_reaction.json")).get(event["name"])
    if past:
        event.update(usual_move_15=past["move_15"], usual_move_60=past["move_60"], usual_range_60=past["range_60"],
                     big_move_60=past["big_move_60"], quiet_15=past["usual_15"], releases=past["releases"],
                     continue_share=past["continue_share"], against_surprise_share=past["against_surprise_share"])
    return event


def recent_releases(server_now, days=7, keep=10):
    """The HIGH releases of the last days and what gold did in the 15 and 60 minutes after each."""
    try:
        import bot
        calendar = bot.read_calendar(bot.LIVE_CALENDAR_FILE)
    except Exception:
        return []
    done = calendar[(calendar["server_time"] <= server_now - pd.Timedelta(minutes=20)) & (calendar["importance"] == "HIGH")
                    & (calendar["server_time"] > server_now - pd.Timedelta(days=days))].sort_values("server_time").tail(keep)
    if done.empty:
        return []
    table = candles("M5", 2500, start=1).set_index("time")
    out = []
    for r in done.itertuples():
        start = pd.Timestamp(r.server_time).floor("5min")
        if start not in table.index:
            continue
        first, hour = table.loc[start:start + pd.Timedelta(minutes=10)], table.loc[start:start + pd.Timedelta(minutes=55)]
        open_price = float(first["open"].iloc[0])
        out.append(with_reaction({
            "time": str(r.server_time)[:16], "name": r.event_name,
            "actual": None if pd.isna(r.actual) else float(r.actual), "forecast": None if pd.isna(r.forecast) else float(r.forecast),
            "previous": None if pd.isna(r.previous) else float(r.previous),
            "move_15": round(float(first["close"].iloc[-1]) - open_price, 2),
            "move_60": round(float(hour["close"].iloc[-1]) - open_price, 2) if len(hour) >= 12 else None,
            "range_60": round(float(hour["high"].max() - hour["low"].min()), 2) if len(hour) >= 12 else None}))
    return out[::-1]


UP_WORDS = ("rise", "rises", "rising", "rally", "rallies", "surge", "surges", "gain", "gains", "jump", "jumps", "climb", "climbs",
            "soar", "soars", "record", "rebound", "rebounds", "higher", "bullish", "safe-haven", "safe haven", "boost", "up ")
DOWN_WORDS = ("fall", "falls", "falling", "drop", "drops", "slump", "slumps", "slide", "slides", "tumble", "tumbles", "plunge",
              "plunges", "decline", "declines", "slip", "slips", "sink", "sinks", "retreat", "retreats", "lower", "bearish", "sell-off", "selloff", "loses", "pressure", "dip", "dips",
              "weak", "weaker", "down ")


LOCAL_PRICE_PAGE = re.compile(
    r"gold rate|silver rate|rate today|rates today|price today in|prices today in|today in [a-z]|per gram|/gram|10 ?g\b|10 grams|"
    r"\btola\b|\bbhori\b|\bbhari\b|\b(18|22|24) ?(k|kt|carat|karat)\b|rupee|\brs\.? ?\d|\binr\b|\bpkr\b|\btk\b|\btaka\b|"
    r"\bdirham|\baed\b|\briyal|\bmcx\b|\bsovereign\b|\bin (india|pakistan|bangladesh|dubai|uae|nepal|sri lanka)\b|"
    r"\b(delhi|mumbai|chennai|kolkata|hyderabad|bengaluru|bangalore|kerala|pune|ahmedabad|jaipur|lucknow|patna|karachi|lahore|dhaka)\b")
TONE_HALF_LIFE_HOURS = 12      # tau of the decay: a headline 12 hours old counts e^-1 = 0.37 of a new one


def headline_key(title):
    """The same story sold on to several sites has the same first words."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", title.lower()).split()[:7])


def headlines():
    """Gold headlines from the public Google News feed, with a crude tone:
    tone = sum(s x e^(-age / 12 h)) / sum(e^(-age / 12 h)), s = +1 rising, -1 falling, 0 neutral, from -1 to +1.
    Local-currency price pages (a city's gold rate, per gram, per tola ...) and repeats of one story are left out.
    Only the fixed search words 'gold price' are sent; nothing about this PC or account."""
    import urllib.request
    import xml.etree.ElementTree as ElementTree
    from email.utils import parsedate_to_datetime
    url = "https://news.google.com/rss/search?q=gold+price+when:2d&hl=en-US&gl=US&ceid=US:en"
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (news reader)"})
        with urllib.request.urlopen(request, timeout=10) as answer:
            root = ElementTree.fromstring(answer.read())
    except Exception as error:
        return {"error": f"headlines not reachable ({type(error).__name__})", "items": [], "up": 0, "down": 0, "neutral": 0}
    items, dropped = [], {"local": 0, "repeat": 0}
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        if "gold" not in title.lower():
            continue
        short = title.rsplit(" - ", 1)[0]
        if LOCAL_PRICE_PAGE.search(short.lower()):
            dropped["local"] += 1
            continue
        try:
            when = parsedate_to_datetime(item.findtext("pubDate"))
        except (TypeError, ValueError):
            continue
        text = f" {title.lower()} "
        up, down = sum(w in text for w in UP_WORDS), sum(w in text for w in DOWN_WORDS)
        source = (item.findtext("source") or "").strip()
        items.append({"epoch": when.timestamp(), "title": title.rsplit(" - ", 1)[0], "source": source, "link": item.findtext("link") or "",
                      "age_hours": round((datetime.now(timezone.utc) - when).total_seconds() / 3600, 1),
                      "tone": "up" if up > down else "down" if down > up else "neutral"})
    unique, seen = [], set()
    for item in sorted(items, key=lambda i: i["age_hours"]):
        key = headline_key(item["title"])
        if key in seen:
            dropped["repeat"] += 1
            continue
        seen.add(key)
        unique.append(item)
    items = unique[:25]
    count = {tone: sum(1 for i in items if i["tone"] == tone) for tone in ("up", "down", "neutral")}
    decided = count["up"] + count["down"]
    weight = [math.exp(-max(i["age_hours"], 0) / TONE_HALF_LIFE_HOURS) for i in items]
    sign = [1 if i["tone"] == "up" else -1 if i["tone"] == "down" else 0 for i in items]
    score = sum(w * s for w, s in zip(weight, sign)) / sum(weight) if items else 0.0
    label = ("no clear tone" if decided < 4 or abs(score) < 0.2 else
             "mostly positive for gold" if score > 0 else "mostly negative for gold")
    return {"items": items, **count, "label": label, "score": round(score, 2), "dropped": dropped}


def calendar_events():
    """The HIGH and MODERATE releases as dicts, for 'news inside this candle'."""
    try:
        import bot
        calendar = bot.read_calendar(bot.LIVE_CALENDAR_FILE)
    except Exception:
        return []
    rows = calendar[calendar["importance"].isin(["HIGH", "MODERATE"]) & calendar["event_name"].map(concerns_gold)]
    return [{"time": pd.Timestamp(r.server_time), "name": r.event_name, "importance": r.importance,
             "actual": None if pd.isna(r.actual) else float(r.actual), "forecast": None if pd.isna(r.forecast) else float(r.forecast)}
            for r in rows.itertuples()]


MINUTES = {"M1": 1, "M5": 5, "M15": 15, "H1": 60, "H4": 240, "D1": 1440}
OTHER_MARKETS = ("EURUSD", "USDJPY", "XAGUSD", "US500")


def why_context(timeframe):
    """Everything explain_candle needs for one time frame: gold, the other markets, news, headlines."""
    gold = candles(timeframe, 500, start=1)
    gold = gold[gold["high"] > gold["low"]].reset_index(drop=True)              # a holiday leaves flat candles
    others = {}
    for symbol in OTHER_MARKETS:
        try:
            others[symbol] = candles(timeframe, 500, start=1, symbol=symbol)
        except Exception:
            pass
    with MT5_LOCK:
        tick = mt5_module().symbol_info_tick(SYMBOL)
    offset = round((int(tick.time) - time.time()) / 3600) * 3600               # the server clock against UTC
    news = cached("headlines", 600, headlines)
    stories = [{"time": pd.Timestamp(int(item["epoch"] + offset), unit="s"), "title": item["title"], "source": item["source"]}
               for item in news.get("items", []) if "epoch" in item]
    return gold, others, cached("calendar_events", 900, calendar_events), stories


def why(timeframe, stamp=None, last=1):
    """Why did a candle form? `stamp`: the candle's opening time (chart seconds); None = the newest closed ones."""
    if timeframe not in MINUTES:
        raise ValueError("unknown time frame")
    gold, others, events, stories = cached(f"why_context{timeframe}", 20, lambda: why_context(timeframe))
    reaction = cached("reaction", 600, lambda: json_file("news_reaction.json"))
    if stamp is not None:
        hits = np.flatnonzero(gold["epoch"].to_numpy() == int(stamp))
        if len(hits) == 0:
            raise ValueError("that candle is not closed yet, or is too old")
        rows = [int(hits[0])]
    else:
        rows = [len(gold) - k for k in range(1, last + 1)]
    return [{"timeframe": timeframe, **analysis.explain_candle(gold, i, MINUTES[timeframe], others, events, stories, reaction)}
            for i in rows if i >= 30]


def candle_readings():
    """The newest closed candle of every time frame, and the last 6 of H1: named, and explained."""
    latest = []
    for name in ("M5", "M15", "H1", "H4", "D1"):
        try:
            latest += why(name)
        except Exception as error:
            latest.append({"timeframe": name, "name": "not available", "bias": 0, "time": "", "what": f"{type(error).__name__}: {error}",
                           "meaning": "", "context": [], "cause": "", "confidence": "", "reasons": []})
    return {"latest": latest, "h1": why("H1", last=6)}

def group_ideas(ideas, held_sides):
    """One row per side instead of one row per rule: the rules that agree are listed inside the row.
    Also says how the fixed 25-pip stop compares with one usual candle (ATR) of each chart, and whether
    the idea goes against a position the bot holds now."""
    groups = {}
    for i in ideas:
        g = groups.setdefault(i["side"], {**{k: i[k] for k in ("side", "entry", "tp", "sl", "tp_usd", "sl_usd", "with_h1_trend",
                                                               "room", "room_ok")}, "stars": 0, "rules": [], "stop_in_atr": {}})
        g["stars"] = max(g["stars"], i["stars"])
        g["rules"].append({k: i[k] for k in ("timeframe", "strategy", "candle", "age", "stars", "past_trades", "past_win_rate")})
        if i["atr"]:
            g["stop_in_atr"][i["timeframe"]] = round(i["sl_usd"] / i["atr"], 1)
    for g in groups.values():
        tested = [r for r in g["rules"] if r["past_trades"] and r["past_win_rate"] is not None]
        trades = sum(r["past_trades"] for r in tested)
        g["past_trades"] = trades
        g["past_win_rate"] = sum(r["past_trades"] * r["past_win_rate"] for r in tested) / trades if trades else None
        g["against_position"] = any(side != g["side"] for side in held_sides)
    return sorted(groups.values(), key=lambda g: -g["stars"])


# ----------------------------------------------------------------------------- the signal journal
def journal_db():
    db = sqlite3.connect(JOURNAL, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE IF NOT EXISTS signals (id INTEGER PRIMARY KEY, epoch INTEGER, server_time TEXT, side TEXT, level REAL, "
               "entry REAL, sl REAL, tp REAL, spread REAL, grade TEXT, checks TEXT, state TEXT DEFAULT 'OPEN', closed_time TEXT, "
               "exit REAL, net REAL)")
    if "source" not in [row[1] for row in db.execute("PRAGMA table_info(signals)")]:
        db.execute("ALTER TABLE signals ADD COLUMN source TEXT DEFAULT 'level setup'")
    return db


def journal_record_rules(h1, signals, tick):
    """Paper trades: every entry rule that fires on the newest closed H1 candle is written down as if it had
    been traded with the Careful settings (stop 2 x ATR, target the same distance). Nothing is sent. Only in
    the first 5 minutes after the candle closed, so the entry price is the one the bot would have had."""
    fired = [s for s in signals if s["signal"] != 0]
    candle = h1["time"].iloc[-1]
    now = int(tick.time)
    if not fired or not 0 <= now - (int(h1["epoch"].iloc[-1]) + 3600) < 300:
        return
    atr = float(analysis.enrich(h1)["atr"].iloc[-1])
    if not atr > 0:
        return
    with JOURNAL_LOCK, journal_db() as db:
        for s in fired:
            if db.execute("SELECT 1 FROM signals WHERE source = ? AND checks = ?", (s["name"], str(candle))).fetchone():
                continue
            side = s["signal"]
            entry = float(tick.ask) if side == 1 else float(tick.bid)
            db.execute("INSERT INTO signals (epoch, server_time, side, level, entry, sl, tp, spread, grade, checks, source) "
                       "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (now, str(pd.Timestamp(now, unit="s")), "BUY" if side == 1 else "SELL", 0.0, round(entry, 2),
                        round(entry - side * 2 * atr, 2), round(entry + side * 2 * atr, 2),
                        round(float(tick.ask) - float(tick.bid), 2), "-", str(candle), s["name"]))


def journal_record(setups, tick):
    """Write down every setup that is REJECTED right now (all grades), once per side and level in 6 hours."""
    ready = [s for s in setups if s["state"] == "REJECTED"]
    if not ready:
        return
    now = int(tick.time)
    with JOURNAL_LOCK, journal_db() as db:
        for s in ready:
            if db.execute("SELECT 1 FROM signals WHERE side = ? AND ABS(level - ?) < 0.5 AND epoch > ?",
                          (s["side"], s["level"], now - 6 * 3600)).fetchone():
                continue
            db.execute("INSERT INTO signals (epoch, server_time, side, level, entry, sl, tp, spread, grade, checks) VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (now, str(pd.Timestamp(now, unit="s")), s["side"], s["level"], s["entry"], s["sl"], s["tp"],
                        round(float(tick.ask) - float(tick.bid), 2), s["grade"],
                        ", ".join(name for name, ok in s["checks"] if not ok) or "all passed"))


def journal_score():
    """Close the open journal rows with the M1 candles since the signal: target first = WON, stop first
    (or both inside one candle) = LOST, neither after JOURNAL_HOURS = closed at the price (EXPIRED)."""
    with JOURNAL_LOCK, journal_db() as db:
        rows = db.execute("SELECT * FROM signals WHERE state = 'OPEN'").fetchall()
        if not rows:
            return
        table = candles("M1", 1500, start=1)
        for r in rows:
            side = 1 if r["side"] == "BUY" else -1
            extra = 0.0 if side == 1 else r["spread"]              # a sell is closed at the ask = bid + spread
            state = exit_price = closed = None
            for c in table[table["epoch"] >= r["epoch"] + 60].itertuples():
                stop_hit = c.low <= r["sl"] if side == 1 else c.high + extra >= r["sl"]
                target_hit = c.high >= r["tp"] if side == 1 else c.low + extra <= r["tp"]
                if stop_hit or target_hit:
                    state, exit_price, closed = ("LOST", r["sl"], c.time) if stop_hit else ("WON", r["tp"], c.time)
                    break
                if c.epoch - r["epoch"] >= JOURNAL_HOURS * 3600:
                    state, exit_price, closed = "EXPIRED", float(c.close) + extra, c.time
                    break
            if state:
                net = round((exit_price - r["entry"]) * side - JOURNAL_COST_USD, 2)
                db.execute("UPDATE signals SET state = ?, closed_time = ?, exit = ?, net = ? WHERE id = ?",
                           (state, str(closed), round(exit_price, 2), net, r["id"]))


def wilson(wins, n):
    if not n:
        return None, None
    p, z = wins / n, 1.96
    middle, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)


def journal_summary():
    if not JOURNAL.exists():
        return {"rows": [], "groups": [], "rules": []}
    with JOURNAL_LOCK, journal_db() as db:
        rows = [dict(r) for r in db.execute("SELECT * FROM signals WHERE source = 'level setup' ORDER BY id DESC LIMIT 200")]
        paper = [dict(r) for r in db.execute("SELECT * FROM signals WHERE source != 'level setup' ORDER BY id DESC LIMIT 2000")]
    rules = []
    for name in sorted({r["source"] for r in paper}) + ["all rules together"]:
        mine = [r for r in paper if name in (r["source"], "all rules together")]
        done = [r for r in mine if r["state"] != "OPEN"]
        wins = sum(1 for r in done if r["net"] > 0)
        low, high = wilson(wins, len(done))
        rules.append({"name": name, "n": len(done), "wins": wins, "open": len(mine) - len(done), "low": low, "high": high,
                      "net": round(sum(r["net"] for r in done), 2), "running": bool(name in " ".join(c for _, _, c in bot_processes()))})
    rules.sort(key=lambda r: (r["name"] == "all rules together", -r["net"]))
    groups = []
    for name, grades in (("Grade A and B", ("A", "B")), ("Grade C", ("C",)), ("All", ("A", "B", "C"))):
        done = [r for r in rows if r["grade"] in grades and r["state"] != "OPEN"]
        wins = sum(1 for r in done if r["net"] > 0)
        low, high = wilson(wins, len(done))
        risk = sum(abs(r["entry"] - r["sl"]) for r in done)
        reward = sum(abs(r["tp"] - r["entry"]) for r in done)
        groups.append({"name": name, "n": len(done), "wins": wins, "open": sum(1 for r in rows if r["grade"] in grades and r["state"] == "OPEN"),
                       "low": low, "high": high, "net": round(sum(r["net"] for r in done), 2),
                       "needed": risk / (risk + reward) if done and risk + reward else None})
    return {"rows": rows[:30], "groups": groups, "rules": rules if paper else [], "paper": paper[:30]}


def journal_loop():
    """Runs inside the dashboard, once a minute, also when no browser is open: looks for setups, writes
    the rejected ones into the journal and scores the open ones."""
    while True:
        try:
            cached("analysis", 15, market_analysis)
            journal_score()
        except Exception:
            pass                                                # market closed or terminal away: try again in a minute
        time.sleep(60)


def market_analysis():
    names = ("M1", "M5", "M15", "H1", "H4", "D1")
    frames = {name: candles(name, 400, start=1) for name in names}                           # closed candles only
    readings = [analysis.timeframe_reading(frames[name], name) for name in names]
    signals = analysis.strategy_signals(frames["H1"])
    support, resistance = analysis.swing_levels(frames["H1"])
    with MT5_LOCK:
        tick = mt5_module().symbol_info_tick(SYMBOL)
    server_now = pd.Timestamp(int(tick.time), unit="s")
    model = records("SELECT candle_time, action, p_up, predicted_range_usd, stop_distance_usd, spread_points, reason, mode FROM decisions "
                    "WHERE p_up IS NOT NULL ORDER BY id DESC LIMIT 1")
    h1 = readings[3]
    price = float(tick.bid)
    ideas = analysis.scalp_ideas({name: frames[name] for name in ("M1", "M5", "M15")}, float(tick.bid), float(tick.ask), h1["bias"],
                                 h1["atr"], support, resistance, cached("scalp", 600, lambda: json_file("scalp_results.json")))
    with MT5_LOCK:
        held_sides = ["BUY" if p.type == 0 else "SELL" for p in (mt5_module().positions_get(symbol=SYMBOL) or ())]
    ideas = group_ideas(ideas, held_sides)
    notes = []
    trends = {r["timeframe"]: r["trend"] for r in readings}
    notes.append("Trend: " + ", ".join(f"{name} {trends[name]}" for name in names) + ".")
    if h1["rsi"] is not None:
        notes.append(f"H1 momentum is {h1['momentum']} (RSI {h1['rsi']}); H1 volatility is {h1['volatility'] or 'unknown'} "
                     f"(ATR {h1['atr']} USD per candle).")
    if support:
        notes.append(f"Nearest H1 support {support[0]} ({price - support[0]:.2f} below the price).")
    if resistance:
        notes.append(f"Nearest H1 resistance {resistance[0]} ({resistance[0] - price:.2f} above the price).")
    active = [s for s in signals if s["signal"] != 0]
    notes.append("Strategies with a signal on the last closed H1 candle: " + (
        ", ".join(f"{s['name']} ({'buy' if s['signal'] == 1 else 'sell'})" for s in active) if active else "none") + ".")
    news = upcoming_news(server_now)
    news["events"] = [with_reaction(e) for e in news["events"]]
    try:
        news["recent"] = recent_releases(server_now)
    except Exception as error:
        news["recent"], news["recent_error"] = [], f"{type(error).__name__}: {error}"
    news["headlines"] = cached("headlines", 600, headlines)
    setups = analysis.level_setups(frames["H1"], frames["M15"], readings, support, resistance, float(tick.bid), float(tick.ask),
                                   news.get("next_high_hours"))
    if abs(float(frames["M1"]["epoch"].iloc[-1]) - int(tick.time)) < 300:
        journal_record(setups, tick)                            # only while the market is moving
        journal_record_rules(frames["H1"], signals, tick)
    if news.get("next_high_hours") is not None and news["next_high_hours"] <= 2:
        notes.append(f"A HIGH-impact US release is due in {news['next_high_hours']} hours: expect a jump in volatility.")
    notes.append(f"Headline tone (crude word count of {len(news['headlines']['items'])} gold headlines): "
                 f"{news['headlines'].get('label', 'not available')}.")
    return {"setups": setups, "journal": journal_summary(), "candles": candle_readings(), "ideas": ideas, "readings": readings, "signals": signals, "confluence": analysis.confluence(readings, signals),
            "support": support, "resistance": resistance, "pivots": analysis.pivots(frames["D1"]),
            "fibonacci": analysis.fibonacci_levels(frames["H1"]), "gaps": analysis.open_gaps(frames["H1"]),
            "model": model[0] if model else None, "news": news, "notes": notes, "price": price,
            "server_time": str(server_now), "session": analysis.session(server_now)}


# ----------------------------------------------------------------------------- performance
def strategies_by_candle():
    """Which strategy decided each candle: from the decision's details, or from the log line
    'Strategy NAME on candle TIME' of older versions. No entry means the model."""
    found = {}
    if LOG.exists():
        with open(LOG, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if " Strategy " in line and " on candle " in line:
                    name, rest = line.split(" Strategy ", 1)[1].split(" on candle ", 1)
                    found[rest[:19]] = name.strip()
    return found


def trades():
    """One row per position the bot opened. Built from the fills table. The result is price
    difference x volume (before swap); an exit recorded from the account history carries the
    account's own net figure in its note, and that is used when present."""
    opens = records("SELECT f.position_ticket AS ticket, f.server_time AS opened, f.volume_filled AS volume, f.fill_price AS entry, "
                    "f.position_sl AS sl, f.slippage_points AS slippage, d.direction, f.note, d.candle_time, d.p_up, d.details "
                    "FROM fills f LEFT JOIN decisions d ON d.id = f.decision_id WHERE f.purpose = 'OPEN' ORDER BY f.id")
    closed = {}
    for row in records("SELECT position_ticket, server_time, volume_filled, fill_price, note FROM fills WHERE purpose = 'CLOSE' ORDER BY id"):
        closed.setdefault(row["position_ticket"], []).append(row)
    used = strategies_by_candle()
    out = []
    for o in opens:
        direction = o["direction"]
        if direction not in (1, -1) and o["sl"] and o["entry"]:
            direction = 1 if o["sl"] < o["entry"] else -1            # an adopted position: the stop is below a long
        details = {}
        try:
            details = json.loads(o["details"] or "{}")
        except ValueError:
            pass
        strategy = (details.get("strategy") or used.get(str(o["candle_time"])[:19]) or ("model" if o["candle_time"] else "unknown (adopted)"))
        take_profit = (details.get("request") or {}).get("tp")
        trade = {"ticket": o["ticket"], "side": {1: "LONG", -1: "SHORT"}.get(direction, "?"), "volume": o["volume"],
                 "opened": o["opened"], "entry": o["entry"], "sl": o["sl"], "tp": take_profit, "strategy": strategy,
                 "p_up": o["p_up"], "closed": None, "exit": None, "net": None, "result": "RUNNING", "how": "", "note": o["note"] or ""}
        exits = closed.get(o["ticket"], [])
        if exits:
            last = exits[-1]
            note = last["note"] or ""
            net = None
            if "net " in note:
                try:
                    net = float(note.split("net ")[1].split(" USD")[0])
                except ValueError:
                    net = None
            if net is None and direction in (1, -1) and o["entry"]:
                net = sum(direction * (e["fill_price"] - o["entry"]) * (e["volume_filled"] or 0) * CONTRACT_SIZE for e in exits if e["fill_price"])
            how = ("take profit" if "take profit" in note else "stop loss" if "stop loss" in note else
                   "by hand" if "by hand" in note else "time exit" if not note else "recorded from history")
            trade.update(closed=last["server_time"], exit=last["fill_price"], net=None if net is None else round(net, 2), how=how,
                         result="?" if net is None else "WON" if net > 0 else "LOST" if net < 0 else "FLAT", note=note or trade["note"])
        out.append(trade)
    return out


def statistics(rows):
    done = [t for t in rows if t["net"] is not None]
    wins, losses = [t["net"] for t in done if t["net"] > 0], [t["net"] for t in done if t["net"] < 0]
    curve, total, peak, drawdown = [], 0.0, 0.0, 0.0
    for t in done:
        total += t["net"]
        peak = max(peak, total)
        drawdown = max(drawdown, peak - total)
        curve.append([epoch(t["closed"]) or 0, round(total, 2)])
    streak = longest = 0
    for t in done:
        streak = streak + 1 if t["net"] < 0 else 0
        longest = max(longest, streak)
    return {"closed": len(done), "running": sum(1 for t in rows if t["result"] == "RUNNING"), "won": len(wins), "lost": len(losses),
            "win_rate": len(wins) / len(done) if done else None, "net": round(sum(t["net"] for t in done), 2),
            "gross_profit": round(sum(wins), 2), "gross_loss": round(-sum(losses), 2),
            "profit_factor": round(sum(wins) / -sum(losses), 2) if losses else None,
            "average_win": round(float(np.mean(wins)), 2) if wins else None, "average_loss": round(float(np.mean(losses)), 2) if losses else None,
            "expectancy": round(sum(t["net"] for t in done) / len(done), 2) if done else None,
            "best": max((t["net"] for t in done), default=None), "worst": min((t["net"] for t in done), default=None),
            "max_drawdown": round(drawdown, 2), "longest_losing_streak": longest, "curve": curve}


def per_strategy(rows):
    groups = {}
    for t in rows:
        groups.setdefault(t["strategy"], []).append(t)
    out = []
    for name, group in groups.items():
        s = statistics(group)
        out.append({"strategy": name, "trades": len(group), "running": s["running"], "won": s["won"], "lost": s["lost"],
                    "win_rate": s["win_rate"], "net": s["net"], "profit_factor": s["profit_factor"]})
    return out


def signal_score():
    """How many entry signals (dry-run ones included) pointed the right way 4 candles later.
    Direction only, before costs, stop loss ignored."""
    signals = records("SELECT candle_time, direction, mode FROM decisions WHERE action IN ('OPEN_LONG', 'OPEN_SHORT') "
                      "AND candle_time IS NOT NULL AND direction IN (1, -1) ORDER BY id")
    if not signals:
        return {"right": 0, "wrong": 0, "waiting": 0, "rows": []}
    table = candles("H1", 1000)
    closes = dict(zip(table["epoch"], table["close"]))
    times = sorted(closes)
    newest_closed = times[-2] if len(times) > 1 else None
    right = wrong = waiting = 0
    rows = []
    for s in signals:
        start = epoch(s["candle_time"])
        later = [t for t in times if start is not None and t > start]
        target = later[3] if len(later) >= 4 else None
        row = {"candle": s["candle_time"], "mode": s["mode"], "side": "LONG" if s["direction"] == 1 else "SHORT"}
        if start not in closes or target is None or newest_closed is None or target > newest_closed:
            waiting += 1
            rows.append({**row, "result": "WAITING"})
            continue
        move = (closes[target] - closes[start]) * s["direction"]
        right, wrong = right + (move > 0), wrong + (move <= 0)
        rows.append({**row, "then": round(closes[start], 2), "later": round(closes[target], 2), "move": round(move, 2),
                     "result": "RIGHT" if move > 0 else "WRONG"})
    n = int(right + wrong)
    low = high = None
    if n:                                                   # Wilson 95% interval of the hit rate
        p, z = right / n, 1.96
        middle, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        low, high = (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)
    return {"right": int(right), "wrong": int(wrong), "waiting": waiting, "n": n, "low": low, "high": high, "rows": rows[::-1]}


def backtests():
    out = {}
    for tag, label in (("", "H1, 2018-2026"), ("_h4", "H4, 2011-2026"), ("_m15", "M15, 2022-2026")):
        rows = []
        for stem in ("patterns_results", "fvg_results"):
            for path in (HERE / "data" / f"{stem}{tag}.json", HERE / "data" / f"{stem}{tag or '_h1'}.json"):
                if path.exists():
                    for name, r in json.loads(path.read_text(encoding="utf-8")).items():
                        rows.append({"strategy": name, "trades": r.get("trades", 0), "win_rate": r.get("win_rate"),
                                     "net": r.get("net_usd"), "per_trade": r.get("net_per_trade"), "t": r.get("t_stat"),
                                     "years_positive": r.get("years_positive"), "years": r.get("years"),
                                     "drawdown": r.get("max_drawdown_usd"), "passes": bool(r.get("passes"))})
                    break
        if rows:
            out[label] = rows
    return out


def export_csv(what):
    """The trade history or all decisions as CSV text. Ticket and account numbers are left out."""
    if what == "trades":
        rows = [{k: v for k, v in t.items() if k not in ("ticket", "details")} for t in trades()]
    else:
        rows = records("SELECT id, created_utc, server_time, candle_time, action, mode, p_up, direction, lots, stop_distance_usd, "
                       "spread_points, order_status, reason FROM decisions ORDER BY id")
        for r in rows:
            r["reason"] = re.sub(r"\b\d{8,}\b", "#", r["reason"] or "")
    names = list(dict.fromkeys(key for row in rows for key in row))
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=names or ["empty"])
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def bot_settings():
    """The bot's fixed limits, read from bot.py. Shown only; they are changed in the code, with its tests."""
    import dataclasses
    import bot
    risk = dataclasses.asdict(bot.RISK) if dataclasses.is_dataclass(bot.RISK) else dict(vars(bot.RISK))
    return {"orders are sent (DRY_RUN is False)": not bot.DRY_RUN, "largest volume, lot": bot.MAX_VOLUME,
            "open positions at most": bot.MAX_OPEN_POSITIONS, "orders per server day at most": bot.MAX_ORDERS_PER_DAY,
            "close attempts per server day at most": bot.MAX_CLOSE_ATTEMPTS_PER_DAY,
            "stop-loss changes per server day at most": bot.MAX_STOP_MOVES_PER_DAY,
            **{key.replace("_", " "): value for key, value in risk.items() if isinstance(value, (int, float, str, bool, list, tuple))}}


def performance():
    rows = trades()
    try:                                                    # a running trade: the stop and target the server holds now
        with MT5_LOCK:
            held = {int(p.ticket): p for p in (mt5_module().positions_get(symbol=SYMBOL) or ())}
        for t in rows:
            if t["result"] == "RUNNING" and t["ticket"] in held:
                p = held[t["ticket"]]
                t.update(sl=float(p.sl) or t["sl"], tp=float(p.tp) or t["tp"], floating=round(float(p.profit), 2))
    except Exception:
        pass
    for t in rows:
        t.pop("ticket", None)
    try:
        score = signal_score()
    except Exception as error:
        score = {"right": 0, "wrong": 0, "waiting": 0, "rows": [], "error": str(error)}
    tests = cached("backtests", 300, backtests)
    count = sum(len(table) for table in tests.values())
    # Bonferroni: with `count` rules tested, each needs p < 0.05 / count (two-sided) to count as a pass.
    needed = round(NormalDist().inv_cdf(1 - 0.025 / count), 2) if count else None
    return {"trades": rows[::-1], "statistics": statistics(rows), "per_strategy": per_strategy(rows), "signals": score,
            "backtests": tests, "multiple": {"tests": count, "t_needed": needed}}


def activity():
    tail = []
    if LOG.exists():
        with open(LOG, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - 40000))
            tail = handle.read().decode("utf-8", errors="replace").splitlines()[-80:]
    return {
        "decisions": records("SELECT id, created_utc, server_time, candle_time, action, mode, p_up, direction, lots, stop_distance_usd, "
                             "spread_points, order_status, reason FROM decisions ORDER BY id DESC LIMIT 80"),
        "orders": records("SELECT id, created_utc, decision_id, purpose, attempt, sent, check_retcode, send_retcode, status, note "
                          "FROM orders ORDER BY id DESC LIMIT 40"),
        "log": tail,
    }


def events():
    out = []
    for r in records("SELECT id, action, mode, lots, order_status, candle_time, reason FROM decisions "
                     "WHERE action IN ('OPEN_LONG', 'OPEN_SHORT', 'CLOSE') AND NOT (mode = 'DRY_RUN' AND reason LIKE 'manual %') ORDER BY id DESC LIMIT 5"):
        sent = "NOT sent (dry run)" if r["mode"] == "DRY_RUN" else f"status {r['order_status']}"
        out.append({"id": r["id"], "kind": "d", "title": f"{r['action'].replace('_', ' ')} - {sent}",
                    "text": f"candle {r['candle_time'] or ''}  {r['lots'] or ''} lot. {(r['reason'] or '')[:140]}"})
    for r in records("SELECT id, purpose, volume_filled, fill_price, position_sl, note FROM fills ORDER BY id DESC LIMIT 5"):
        out.append({"id": r["id"], "kind": "f", "title": f"FILLED: {r['purpose']} {r['volume_filled']} lot at {r['fill_price']}",
                    "text": f"stop loss {r['position_sl'] or '-'}. {r['note'] or ''}"})
    return out


# ----------------------------------------------------------------------------- the server
ROUTES = {
    "/api/live": lambda q: live(),
    "/api/chart": lambda q: chart_update(q.get("tf", ["H1"])[0], q.get("since", [None])[0]),
    "/api/analysis": lambda q: cached("analysis", 15, market_analysis),
    "/api/performance": lambda q: cached("performance", 8, performance),
    "/api/activity": lambda q: cached("activity", 5, activity),
    "/api/events": lambda q: events(),
    "/api/options": lambda q: {"strategies": list(STRATEGIES), "settings": cached("settings", 600, bot_settings)},
    "/api/why": lambda q: cached(f"why{q.get('tf', ['H1'])[0]}{q.get('t', [''])[0]}", 20,
                                 lambda: why(q.get("tf", ["H1"])[0], q.get("t", [None])[0])),
    "/api/reactions": lambda q: cached("reaction", 600, lambda: json_file("news_reaction.json")),
}


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind="application/json", status=200, download=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        route = ROUTES.get(url.path)
        if url.path == "/api/stream":
            return self.stream()
        if url.path == "/api/export":
            what = "trades" if urllib.parse.parse_qs(url.query).get("what", ["trades"])[0] == "trades" else "decisions"
            try:
                return self.reply(export_csv(what).encode("utf-8-sig"), "text/csv; charset=utf-8", download=f"goldbot_{what}.csv")
            except Exception as error:
                return self.reply(json.dumps({"error": f"{type(error).__name__}: {error}"}).encode("utf-8"), status=500)
        if route is None:
            return self.reply(PAGE.read_bytes().replace(b"__TOKEN__", TOKEN.encode()), "text/html; charset=utf-8")
        try:
            data = route(urllib.parse.parse_qs(url.query))
        except Exception as error:
            data = {"error": f"{type(error).__name__}: {error}"}
        self.reply(json.dumps(data, default=str).encode("utf-8"))

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        form = urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8", errors="replace"))
        origin = self.headers.get("Origin") or self.headers.get("Referer") or ""
        if self.path != "/api/control" or not origin.startswith((f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}")):
            return self.reply(b'{"error": "not allowed"}', status=403)

        def one(name, default=""):
            return form.get(name, [default])[0]
        if not secrets.compare_digest(one("token"), TOKEN):
            return self.reply(b'{"error": "not allowed: reload the page (the dashboard was restarted)"}', status=403)
        try:
            text = control(one("action"), one("strategy", "model"), one("sl_usd"), one("tp_r"), one("sl_atr"), one("hold"), one("breakeven"), one("lock"), one("tp_usd"))
        except Exception as error:
            text = f"That did not work: {type(error).__name__}: {error}"
        MESSAGE.update(text=text, time=time.time())
        self.reply(json.dumps({"message": text}).encode("utf-8"))

    def stream(self):
        """Server-sent events: the live figures once a second, pushed to the page (no polling)."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                try:
                    data = live()
                except Exception as error:
                    data = {"error": f"{type(error).__name__}: {error}"}
                self.wfile.write(b"data: " + json.dumps(data, default=str).encode("utf-8") + b"\n\n")
                self.wfile.flush()
                time.sleep(1)
        except OSError:
            return                                          # the page was closed

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"Gold bot terminal: http://127.0.0.1:{PORT}   (close this window to stop the dashboard; the bot is not affected)")
    threading.Thread(target=journal_loop, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

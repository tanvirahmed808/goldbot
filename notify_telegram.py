"""Telegram alerts for the gold bot. READ-ONLY for the bot: it watches data/bot.db and
logs/bot.log and sends a message when something happens. It does not import bot.py or
MetaTrader 5 and can send no order.

Set-up (once, by you):
  1. In Telegram, talk to @BotFather, send /newbot, and copy the token it gives you.
  2. Send any message to your new bot, then open
     https://api.telegram.org/bot<TOKEN>/getUpdates  and copy the number at "chat":{"id": ...}.
  3. Create the file telegram_config.json in this folder:
        {"token": "123456:ABC...", "chat_id": "123456789"}
     Keep this file private. It is not used by anything else.
Run:   python notify_telegram.py            (leave the window open)
       python notify_telegram.py --test     (sends one test message and stops)
       python notify_telegram.py --print    (no Telegram: prints the messages instead)

What it reports: every entry and exit decision, every fill, every order that was refused,
rejected or has an unknown result, the kill switch, ERROR lines of the log, and - so that
no trade is missed without you knowing - a warning when the bot has written nothing for
more than 75 minutes (it is probably not running), and again when it is back.
"""
import json
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE / "data" / "bot.db"
LOG = HERE / "logs" / "bot.log"
CONFIG = HERE / "telegram_config.json"
STATE = HERE / "data" / "notify_state.json"
POLL_SECONDS = 20
SILENT_MINUTES = 75
BAD = ("REJECTED", "REFUSED", "NO_ANSWER", "UNCONFIRMED", "CHECK_FAILED", "MT5_ERROR", "PARTIAL")


def rows(sql, args=()):
    db = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        return db.execute(sql, args).fetchall()
    finally:
        db.close()


def make_sender(mode):
    if mode == "--print":
        return lambda text: print(f"[{datetime.now():%H:%M:%S}] {text}\n")
    if not CONFIG.exists():
        sys.exit("telegram_config.json not found. Read the set-up steps at the top of notify_telegram.py.")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    url = f"https://api.telegram.org/bot{config['token']}/sendMessage"

    def send(text):
        data = urllib.parse.urlencode({"chat_id": config["chat_id"], "text": text[:3900]}).encode()
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, data=data, timeout=20) as answer:
                    if answer.status == 200:
                        return
            except Exception as error:
                print(f"Telegram send failed ({type(error).__name__}), attempt {attempt + 1} of 3")
                time.sleep(5)
    return send


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    send = make_sender(mode)
    if mode == "--test":
        send("Gold bot: test message. The alerts are connected.")
        print("Test message sent.")
        return
    if STATE.exists():
        state = json.loads(STATE.read_text(encoding="utf-8"))
    else:                                   # first start: report only what happens from now on
        state = {"decision": 0, "order": 0, "fill": 0, "log": LOG.stat().st_size if LOG.exists() else 0,
                 "silent": False, "kill": "false"}
        if DB.exists():
            for key, name in (("decision", "decisions"), ("order", "orders"), ("fill", "fills")):
                state[key] = rows(f"SELECT COALESCE(MAX(id), 0) AS m FROM {name}")[0]["m"]
    send("Gold bot alerts started. You get a message for every entry, exit and problem, and if the bot goes silent.")
    while True:
        try:
            if DB.exists():
                for r in rows("SELECT * FROM decisions WHERE id > ? ORDER BY id", (state["decision"],)):
                    if r["action"] == "PENDING":
                        break                               # not finished yet: look again next time
                    if r["action"] in ("OPEN_LONG", "OPEN_SHORT", "CLOSE"):
                        send(f"{r['action']} [{r['mode']}] candle {r['candle_time'] or r['expected_candle_time']}\n"
                             f"lots {r['lots']}, p_up {r['p_up']}, status {r['order_status']}\n{r['reason']}")
                    state["decision"] = r["id"]
                for r in rows("SELECT * FROM fills WHERE id > ? ORDER BY id", (state["fill"],)):
                    send(f"FILL {r['purpose']}: {r['volume_filled']} lot at {r['fill_price']} (intended {r['intended_price']}, "
                         f"slippage {r['slippage_points']} points), stop loss {r['position_sl']}. {r['note'] or ''}")
                    state["fill"] = r["id"]
                for r in rows("SELECT * FROM orders WHERE id > ? ORDER BY id", (state["order"],)):
                    if r["status"] in ("SENDING", None):
                        break                               # not finished yet: look again next time
                    if str(r["status"]).startswith(BAD):
                        send(f"PROBLEM with an order ({r['purpose']}): {r['status']} - {r['send_comment'] or r['check_comment'] or ''} "
                             f"{r['note'] or ''}\nLook at the terminal.")
                    state["order"] = r["id"]
                kill = dict((r["key"], r["value"]) for r in rows("SELECT key, value FROM state")).get("kill_switch", "false")
                if kill != state["kill"]:
                    send(f"KILL SWITCH is now {kill}." + (" The bot opens no new trade." if kill == "true" else ""))
                    state["kill"] = kill
            if LOG.exists():
                size = LOG.stat().st_size
                if size < state["log"]:
                    state["log"] = 0
                if size > state["log"]:
                    with open(LOG, "rb") as handle:
                        handle.seek(state["log"])
                        fresh = handle.read().decode("utf-8", errors="replace").splitlines()
                    errors = [line for line in fresh if " ERROR " in line or "NO ANSWER" in line or "no new entry" in line]
                    if errors:
                        send("Bot log:\n" + "\n".join(errors[-8:]))
                    state["log"] = size
                silent = (time.time() - LOG.stat().st_mtime) / 60 > SILENT_MINUTES
                if silent and not state["silent"]:
                    send(f"WARNING: the bot has written nothing for more than {SILENT_MINUTES} minutes. It is probably NOT RUNNING "
                         "(PC asleep, window closed, crash). Trades can be missed and an open position is not managed - it has only "
                         "its stop loss. Start run_bot.bat again.")
                elif state["silent"] and not silent:
                    send("The bot is writing again.")
                state["silent"] = silent
            STATE.write_text(json.dumps(state), encoding="utf-8")
        except Exception as error:
            print(f"[{datetime.now():%H:%M:%S}] could not read ({type(error).__name__}: {error}); trying again")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()

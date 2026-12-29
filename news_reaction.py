"""How did gold move after US news releases? An event study on our own data.

OFFLINE ONLY. Reads data/calendar_usd_v2.csv (the MT5 economic calendar, HIGH-importance US
events) and data/xauusd_m15.csv (M15 candles, 2022-10 to 2026-12). Writes
data/news_reaction.json, which the dashboard shows next to each upcoming release.

For every HIGH event name with at least 15 releases inside the candle data:
- move_15 / move_60 / move_240: the median ABSOLUTE price move (USD) from the open of the
  release candle to 15, 60 and 240 minutes later;
- range_60: the median high-low range of the first hour;
- usual_15 / usual_60: the same medians over ALL candles that start at the same server hour
  (the comparison: what gold does at that time of day anyway);
- continue_share: of the releases with a first 15-minute move, the share where minutes
  15-60 went on in the same direction (50% = a coin flip);
- surprise: when 'actual' and 'forecast' are both known and differ, the share of releases
  where gold's first 15 minutes went AGAINST the surprise (actual above forecast -> gold down).

This DESCRIBES the past. The direction after a release was not predictable in our tests
(REPORT_NEWS_SENTIMENT.md); the size of the move is what is reliable.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import bot                      # only for read_calendar (clock correction); nothing is traded

HERE = Path(__file__).resolve().parent
MIN_RELEASES = 15


def main():
    candles = pd.read_csv(HERE / "data" / "xauusd_m15.csv", parse_dates=["time"]).reset_index(drop=True)
    index = pd.Series(np.arange(len(candles)), index=candles["time"])
    open_, high, low, close = (candles[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(candles)

    def measures(i):
        """From candle i (it opens at the release): signed moves and the first hour's range."""
        if i + 16 >= n or (candles["time"].iloc[i + 3] - candles["time"].iloc[i]) != pd.Timedelta(minutes=45):
            return None                                             # a hole in the data (weekend, break)
        return {"m15": close[i] - open_[i], "m60": close[i + 3] - open_[i], "m240": close[i + 15] - open_[i],
                "r60": high[i:i + 4].max() - low[i:i + 4].min(), "later": close[i + 3] - close[i]}

    # what gold usually does at each server hour
    usual = {}
    hours = candles["time"].dt.hour.to_numpy()
    for hour in range(24):
        rows = [m for m in (measures(i) for i in np.flatnonzero(hours == hour)[::4]) if m]
        if rows:
            usual[hour] = (float(np.median([abs(m["m15"]) for m in rows])), float(np.median([abs(m["m60"]) for m in rows])))

    calendar = bot.read_calendar(HERE / "data" / "calendar_usd_v2.csv")
    high_events = calendar[(calendar["importance"] == "HIGH") & (calendar["server_time"] >= candles["time"].iloc[0])
                           & (calendar["server_time"] <= candles["time"].iloc[-1])]
    out = {}
    for name, group in high_events.groupby("event_name"):
        rows = []
        for event in group.itertuples():
            stamp = pd.Timestamp(event.server_time).floor("15min")
            if stamp not in index.index:
                continue
            m = measures(int(index[stamp]))
            if m:
                surprise = (event.actual - event.forecast) if pd.notna(event.actual) and pd.notna(event.forecast) else np.nan
                rows.append({**m, "surprise": surprise, "hour": stamp.hour})
        if len(rows) < MIN_RELEASES:
            continue
        t = pd.DataFrame(rows)
        hour = int(t["hour"].mode().iloc[0])
        moved = t[t["m15"] != 0]
        surprised = t[t["surprise"].notna() & (t["surprise"] != 0) & (t["m15"] != 0)]
        out[name] = {
            "releases": int(len(t)), "usual_hour": hour,
            "move_15": round(float(t["m15"].abs().median()), 2), "move_60": round(float(t["m60"].abs().median()), 2),
            "move_240": round(float(t["m240"].abs().median()), 2), "range_60": round(float(t["r60"].median()), 2),
            "big_move_60": round(float(t["m60"].abs().quantile(0.9)), 2),
            "usual_15": round(usual.get(hour, (np.nan, np.nan))[0], 2), "usual_60": round(usual.get(hour, (np.nan, np.nan))[1], 2),
            "up_share_60": round(float((t["m60"] > 0).mean()), 3),
            "continue_share": round(float((np.sign(moved["m15"]) == np.sign(moved["later"])).mean()), 3) if len(moved) else None,
            "surprise_releases": int(len(surprised)),
            "against_surprise_share": round(float((np.sign(surprised["surprise"]) != np.sign(surprised["m15"])).mean()), 3)
            if len(surprised) >= MIN_RELEASES else None,
        }
    ordered = dict(sorted(out.items(), key=lambda kv: -kv[1]["move_60"]))
    (HERE / "data" / "news_reaction.json").write_text(json.dumps(ordered, indent=1), encoding="utf-8")
    print(f"Candles {candles['time'].iloc[0]} to {candles['time'].iloc[-1]}; {len(ordered)} HIGH events with at least {MIN_RELEASES} releases.\n")
    print(f"{'event':44s} {'n':>4s} {'15m':>6s} {'usual':>6s} {'60m':>6s} {'usual':>6s} {'range60':>8s} {'90% 60m':>8s} {'cont.':>6s} {'against surprise':>17s}")
    for name, r in ordered.items():
        against = "-" if r["against_surprise_share"] is None else f"{r['against_surprise_share']:.0%} of {r['surprise_releases']}"
        print(f"{name[:44]:44s} {r['releases']:4d} {r['move_15']:6.2f} {r['usual_15']:6.2f} {r['move_60']:6.2f} {r['usual_60']:6.2f} "
              f"{r['range_60']:8.2f} {r['big_move_60']:8.2f} {r['continue_share']:6.0%} {against:>17s}")
    print("\nSaved: data/news_reaction.json")


if __name__ == "__main__":
    main()

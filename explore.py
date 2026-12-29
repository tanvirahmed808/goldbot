"""Exploratory report on data/xauusd_h1.csv.

Read-only on the data: nothing is cleaned, dropped, fixed or written back to the CSV.
No MT5 connection. Writes two charts: data/close.png and data/returns_hist.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
CSV_FILE = DATA_DIR / "xauusd_h1.csv"
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 200)


def section(number: int, title: str) -> None:
    print(f"\n{'=' * 78}\n{number}. {title}\n{'=' * 78}")


def style_axes(ax) -> None:
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b0b0b0")
    ax.tick_params(colors="#555555")


def main() -> None:
    df = pd.read_csv(CSV_FILE, parse_dates=["time"])
    price_cols = ["open", "high", "low", "close"]

    section(1, "Shape, dtypes, NaN counts")
    print("Shape:", df.shape)
    print("\nDtypes:")
    print(df.dtypes.to_string())
    print("\nNaN per column:")
    print(df.isna().sum().to_string())

    section(2, "Duplicate timestamps / ordering")
    print("Duplicate timestamps:", int(df["time"].duplicated().sum()))
    diffs = df["time"].diff().dropna()
    print("Strictly increasing:", bool((diffs > pd.Timedelta(0)).all()))

    section(3, "Bad candles")
    body_max = df[["open", "close"]].max(axis=1)
    body_min = df[["open", "close"]].min(axis=1)
    print("high < low:               ", int((df["high"] < df["low"]).sum()))
    print("high < max(open, close):  ", int((df["high"] < body_max).sum()))
    print("low > min(open, close):   ", int((df["low"] > body_min).sum()))
    print("any price <= 0:           ", int((df[price_cols] <= 0).any(axis=1).sum()))

    section(4, "Time gaps between consecutive candles")
    gaps = pd.DataFrame(
        {
            "start": df["time"].shift(1),
            "end": df["time"],
            "hours": df["time"].diff().dt.total_seconds() / 3600,
        }
    ).dropna()
    print("Gap length in hours, value counts (top 10):")
    print(gaps["hours"].value_counts().head(10).to_string())

    # Normal weekend gap: last candle on Friday, next candle on Sunday or Monday,
    # and no longer than 3 days.
    is_weekend = (
        (gaps["start"].dt.day_of_week == 4)
        & (gaps["end"].dt.day_of_week.isin([6, 0]))
        & (gaps["hours"] <= 72)
    )
    print("\nNormal weekend gaps (Fri -> Sun/Mon, <= 72h):", int(is_weekend.sum()))
    non_weekend = gaps[(gaps["hours"] > 1) & ~is_weekend]
    print("Gaps > 1h that are NOT normal weekend gaps:", len(non_weekend))
    print("\n15 largest non-weekend gaps:")
    top = non_weekend.sort_values("hours", ascending=False).head(15).copy()
    top["start_day"] = top["start"].dt.day_name().str[:3]
    top["end_day"] = top["end"].dt.day_name().str[:3]
    print(top[["start", "start_day", "end", "end_day", "hours"]].to_string(index=False))

    section(5, "Candle count per weekday and per hour (server time)")
    per_day = df["time"].dt.day_of_week.value_counts().sort_index()
    per_day.index = [WEEKDAYS[i] for i in per_day.index]
    print("Per weekday:")
    print(per_day.to_string())
    print("\nPer hour of day:")
    print(df["time"].dt.hour.value_counts().sort_index().to_string())

    section(6, "Per year")
    per_year = df.groupby(df["time"].dt.year).agg(
        rows=("close", "size"),
        first_close=("close", "first"),
        last_close=("close", "last"),
        min_low=("low", "min"),
        max_high=("high", "max"),
    )
    per_year.index.name = "year"
    print(per_year.to_string())

    section(7, "Hourly close-to-close return (%)")
    ret = df["close"].pct_change() * 100
    print(f"mean: {ret.mean():.6f}")
    print(f"std:  {ret.std():.6f}")
    print(f"min:  {ret.min():.4f}")
    print(f"max:  {ret.max():.4f}")
    print("\n10 largest absolute moves:")
    biggest = ret.abs().nlargest(10).index
    moves = pd.DataFrame(
        {
            "time": df.loc[biggest, "time"],
            "prev_close": df["close"].shift(1).loc[biggest],
            "close": df.loc[biggest, "close"],
            "return_pct": ret.loc[biggest].round(4),
            "gap_hours": (df["time"].diff().dt.total_seconds() / 3600).loc[biggest],
        }
    )
    print(moves.to_string(index=False))

    section(8, "Spread")
    print(df["spread"].describe().to_string())
    print("\nMean spread per hour of day:")
    print(df.groupby(df["time"].dt.hour)["spread"].mean().round(2).to_string())

    section(9, "tick_volume")
    print(df["tick_volume"].describe().to_string())
    print("\nCandles with tick_volume == 0:", int((df["tick_volume"] == 0).sum()))

    section(10, "Charts")
    color = "#2a6fb0"

    fig, ax = plt.subplots(figsize=(12, 5), dpi=120)
    ax.plot(df["time"], df["close"], color=color, linewidth=1)
    ax.set_title("XAUUSD H1 close (broker server time)", loc="left")
    ax.set_ylabel("Close, USD")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(DATA_DIR / "close.png")
    plt.close(fig)
    print("Saved:", DATA_DIR / "close.png")

    fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
    ax.hist(ret.dropna(), bins=200, color=color)
    ax.set_yscale("log")
    ax.set_title("XAUUSD H1 close-to-close returns (log count)", loc="left")
    ax.set_xlabel("Hourly return, %")
    ax.set_ylabel("Candles")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(DATA_DIR / "returns_hist.png")
    plt.close(fig)
    print("Saved:", DATA_DIR / "returns_hist.png")


if __name__ == "__main__":
    main()

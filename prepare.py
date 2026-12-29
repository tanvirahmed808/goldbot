import pandas as pd

df = pd.read_csv("data/xauusd_h1.csv", parse_dates=["time"])

df = df.drop(columns=["real_volume"])          # har row mein 0 hai
df["gap_hours"] = df["time"].diff().dt.total_seconds() / 3600
df["after_gap"] = df["gap_hours"] > 1           # is candle se pehle market band thi

df.to_csv("data/xauusd_h1_clean.csv", index=False)

print("Rows:", len(df))
print("Gap ke baad wali candles:", df["after_gap"].sum())
print(df.tail(3))

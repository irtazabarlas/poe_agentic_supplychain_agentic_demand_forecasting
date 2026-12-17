"""Basic exploration of the simulated data, for Part 2.

Prints the numbers quoted in the article, saves them to results/eda_summary.txt,
and draws three charts. Run from the cold-shelf folder:
    python3 articles/make_eda.py

Charts 1 and 2 use only observed.csv, what a planner would see.
Chart 3 also uses truth.csv and could only be drawn in a simulation.
"""
import io
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
OUT = Path(__file__).parent / "images"
OUT.mkdir(exist_ok=True)

observed = pd.read_csv(ROOT / "data" / "observed.csv", parse_dates=["date"])
truth = pd.read_csv(ROOT / "data" / "truth.csv", parse_dates=["date"])
df = observed.merge(truth, on=["date", "store_id", "product"], validate="one_to_one")

BINS = [-50, 10, 15, 20, 25, 30, 35, 60]
BAND_LABELS = ["under 10", "10 to 15", "15 to 20", "20 to 25", "25 to 30", "30 to 35", "over 35"]
df["band"] = pd.cut(df["temp_forecast_c"], BINS, labels=BAND_LABELS)
df["weekday"] = df["date"].dt.dayofweek
COLORS = {"water": "#1F4E79", "cola": "#C2410C", "sports_drink": "#2E8B57",
          "iced_tea": "#B8860B", "juice": "#7B5EA7"}
NAMES = {"water": "Water", "cola": "Cola", "sports_drink": "Sports drink",
         "iced_tea": "Iced tea", "juice": "Juice"}

buffer = io.StringIO()
with redirect_stdout(buffer):
    print(f"rows {len(observed):,}; columns in observed {observed.shape[1]}; "
          f"{observed['date'].min().date()} to {observed['date'].max().date()}; "
          f"{observed['store_id'].nunique()} stores; {observed['product'].nunique()} products")
    print(f"sold-out rows {int(observed['sold_out'].sum()):,} ({observed['sold_out'].mean():.1%}); "
          f"missing sellout_hour {int(observed['sellout_hour'].isna().sum()):,} "
          f"(equals not-sold-out rows: {observed['sellout_hour'].isna().sum() == (~observed['sold_out']).sum()})")
    print("\ncases sold per store-day, by product")
    print(df.groupby("product")["sales"].describe()[["mean", "50%", "max"]].round(1).to_string())
    size = df.groupby("store_id")["sales"].mean()
    print(f"\nstore average cases per product-day: smallest {size.min():.1f}, largest {size.max():.1f}")
    days = observed.drop_duplicates("date")
    print(f"\nactual temperature: {days['temp_c'].min()} to {days['temp_c'].max()} C, mean {days['temp_c'].mean():.1f}; "
          f"forecast error sd {(observed['temp_forecast_c'] - observed['temp_c']).std():.2f} C")
    print(f"heat-wave days {int(truth.drop_duplicates('date')['heat_wave'].sum())} of {len(days)}")
    summer = df["date"].dt.month.isin([6, 7, 8])
    print(f"promotion share of store-product-days: all {df['on_promo'].mean():.1%}, "
          f"summer {df[summer]['on_promo'].mean():.1%}, other months {df[~summer]['on_promo'].mean():.1%}")
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    by_day = df.groupby("weekday")["sold_out"].mean()
    print("\nsold-out share by weekday:", {n: f"{v:.1%}" for n, v in zip(names, by_day)})
    hours = df.loc[df["sold_out"], "sellout_hour"]
    print(f"last-sale time on sold-out days: median {hours.median():.1f}h, "
          f"10th pct {hours.quantile(.1):.1f}h, share at or after 18:00 {(hours >= 18).mean():.0%}")
    sold = df.pivot_table(index="band", columns="product", values="sales", aggfunc="mean", observed=True)
    print("\naverage cases sold by forecast-temperature band")
    print(sold.round(1).to_string())
    print(f"\nwater sold: {sold.loc['under 10', 'water']:.1f} under 10C -> {sold.loc['over 35', 'water']:.1f} over 35C "
          f"({sold.loc['over 35', 'water'] / sold.loc['under 10', 'water']:.1f}x); "
          f"juice {sold.loc['under 10', 'juice']:.1f} -> {sold.loc['over 35', 'juice']:.1f} "
          f"({sold.loc['over 35', 'juice'] / sold.loc['under 10', 'juice']:.1f}x)")
    water = df[df["product"] == "water"].groupby("band", observed=True)[["demand", "sales"]].mean()
    water["gap_pct"] = 100 * (1 - water["sales"] / water["demand"])
    print("\nwater wanted vs sold (simulation only)")
    print(water.round(1).to_string())
    print("\ndays per band:", df.drop_duplicates("date").groupby("band", observed=True).size().to_dict())
summary = buffer.getvalue()
print(summary)
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "eda_summary.txt").write_text(summary)

# Chart 1: cases sold by temperature, one line per product
fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
for product in COLORS:
    ax.plot(BAND_LABELS, sold[product], marker="o", lw=2.4, color=COLORS[product])
    ax.text(len(BAND_LABELS) - 0.9, sold[product].iloc[-1], NAMES[product], color=COLORS[product],
            va="center", fontsize=10)
ax.set_xlim(-0.3, len(BAND_LABELS) + 0.6)
ax.set_xlabel("Day-ahead temperature forecast (°C)")
ax.set_ylabel("Average cases sold per store per day")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "part2-eda-temperature.png")
plt.close(fig)

# Chart 2: when stores sell out
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), dpi=160)
names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
bars = left.bar(names, 100 * by_day.values, color=["#5B8DB8"] * 5 + ["#C2410C"] * 2)
for bar, value in zip(bars, by_day.values):
    left.text(bar.get_x() + bar.get_width() / 2, 100 * value + 0.8, f"{100 * value:.0f}%", ha="center", fontsize=9)
left.set_ylabel("Days a product sold out in a store")
left.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
left.set_ylim(0, 36)
left.set_title("By day of the week", fontsize=11)
right.hist(hours, bins=np.arange(12, 22.5, 0.5), color="#1F4E79", edgecolor="white")
right.set_xlabel("Time of the last sale (hour of day)")
right.set_ylabel("Sold-out days")
right.set_title("When the shelf ran out", fontsize=11)
for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "part2-eda-sellouts.png")
plt.close(fig)

# Chart 3: water wanted vs sold by temperature (simulation only)
fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
x = np.arange(len(BAND_LABELS))
ax.bar(x - 0.2, water["demand"], 0.4, color="#C2410C", label="Wanted (known only in a simulation)")
ax.bar(x + 0.2, water["sales"], 0.4, color="#1F4E79", label="Sold (what the books show)")
for i, gap in enumerate(water["gap_pct"]):
    ax.text(i, max(water["demand"].iloc[i], water["sales"].iloc[i]) + 2, f"{gap:.1f}% missing", ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(BAND_LABELS)
ax.set_xlabel("Day-ahead temperature forecast (°C)")
ax.set_ylabel("Average cases of water per store per day")
ax.set_ylim(0, 105)
ax.legend(frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "part2-eda-water-gap.png")
print("wrote", sorted(p.name for p in OUT.glob("part2-eda-*.png")))

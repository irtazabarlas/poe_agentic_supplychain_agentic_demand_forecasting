"""Chart for Part 1: cases wanted vs sold around a heat wave.

Run from the cold-shelf folder: python3 articles/make_chart.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent.parent
observed = pd.read_csv(ROOT / "data" / "observed.csv", parse_dates=["date"])
truth = pd.read_csv(ROOT / "data" / "truth.csv", parse_dates=["date"])

water = observed.merge(truth, on=["date", "store_id", "product"])
water = water[water["product"] == "water"]
daily = water.groupby("date")[["demand", "sales"]].sum().loc["2025-06-04":"2025-06-15"]

fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
ax.plot(daily.index, daily.demand, color="#C2410C", lw=2.5, marker="o", label="Wanted")
ax.plot(daily.index, daily.sales, color="#1F4E79", lw=2.5, marker="o", label="Sold")
ax.fill_between(daily.index, daily.sales, daily.demand, color="#C2410C", alpha=0.15)
ax.axvspan(pd.Timestamp("2025-06-07 12:00"), pd.Timestamp("2025-06-11 12:00"),
           color="#F2B134", alpha=0.12)
ax.text(pd.Timestamp("2025-06-09 12:00"), 1900, "Heat wave", ha="center", color="#7A5200")

peak = pd.Timestamp("2025-06-08")
gap = int(daily.demand[peak] - daily.sales[peak])
ax.annotate(f"{gap} cases nobody recorded", xy=(peak, (daily.demand[peak] + daily.sales[peak]) / 2),
            xytext=(pd.Timestamp("2025-06-04"), 1800),
            arrowprops={"arrowstyle": "->", "color": "#444444"})

ax.set_ylim(800, 1980)
ax.set_ylabel("Cases of water, all 20 stores")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%b %d"))
ax.xaxis.set_major_locator(mdates.DayLocator())
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()

out = Path(__file__).parent / "images" / "wanted-vs-sold.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out)
print(f"Wrote {out}; gap on {peak.date()}: {gap}")

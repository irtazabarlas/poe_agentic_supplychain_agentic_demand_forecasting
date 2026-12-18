"""Charts for Part 5, drawn from results/part5_policies.csv.

Run from the cold-shelf folder: python3 articles/make_part5_charts.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent.parent
OUT = Path(__file__).parent / "images"
table = pd.read_csv(ROOT / "results" / "part5_policies.csv", index_col=0)

ORDER = ["Today's rule", "Today's rule, buffer re-tuned", "A: average, raw sales",
         "B: average, corrected", "C: cost-based range"]
LABELS = ["Today's rule", "Today's rule,\nbuffer re-tuned", "A: average\nof raw sales",
          "B: average,\ncorrected", "C: cost-based\nrange"]
NAVY, ORANGE, GREY = "#1F4E79", "#C2410C", "#9AA5B1"
table = table.loc[ORDER]

# Chart 1: what each policy costs, split into lost sales and carrying cost
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
x = range(len(ORDER))
ax.bar(x, table["lost_sales_cost"] / 1000, color=ORANGE, label="Lost sales ($6 a case)", width=0.62)
ax.bar(x, table["carrying_cost"] / 1000, bottom=table["lost_sales_cost"] / 1000, color=NAVY,
       label="Cases left on the shelf at close ($0.50 a night)", width=0.62)
for i, total in enumerate(table["total_cost"] / 1000):
    ax.text(i, total + 5, f"${total:,.0f}k", ha="center", fontsize=11, fontweight="bold")
ax.set_xticks(list(x))
ax.set_xticklabels(LABELS, fontsize=10)
ax.set_ylabel("Cost over June to December 2025 ($ thousands)")
ax.set_ylim(0, 335)
ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "part5-policy-cost.png")
plt.close(fig)

# Chart 2: how much each step saved
cost = table["total_cost"]
steps = [
    ("Re-tune the buffer on\ntoday's rule", cost[ORDER[0]] - cost[ORDER[1]], GREY),
    ("Use weather, weekday and\npromotion in the forecast", cost[ORDER[1]] - cost[ORDER[2]], NAVY),
    ("Correct for\nsold-out days", cost[ORDER[2]] - cost[ORDER[3]], NAVY),
    ("Order from the forecast's\nrange, set by cost", cost[ORDER[3]] - cost[ORDER[4]], NAVY),
]
fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
names = [s[0] for s in steps][::-1]
values = [s[1] / 1000 for s in steps][::-1]
colors = [s[2] for s in steps][::-1]
bars = ax.barh(names, values, color=colors, height=0.6)
for bar, value in zip(bars, values):
    ax.text(value + 1, bar.get_y() + bar.get_height() / 2, f"${value:,.1f}k", va="center", fontsize=11)
ax.set_xlabel("Cost saved by each step ($ thousands, June to December 2025)")
ax.set_xlim(0, 80)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "part5-savings-by-step.png")
print("wrote", sorted(p.name for p in OUT.glob("part5-*.png")))
print({s[0].replace(chr(10), " "): round(s[1]) for s in steps})

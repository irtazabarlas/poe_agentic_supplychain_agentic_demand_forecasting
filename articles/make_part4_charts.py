"""Charts for Part 4, drawn from results/part4_scores.csv.

Run from the cold-shelf folder after run_comparison.py:
    python3 articles/make_part4_charts.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent.parent
OUT = Path(__file__).parent / "images"
OUT.mkdir(exist_ok=True)
scores = pd.read_csv(ROOT / "results" / "part4_scores.csv")

LABELS = {
    "sales": "Sales as demand",
    "censored": "Sold out means\n“at least”",
    "lasttime": "Time of\nlast sale",
    "oracle": "True demand\n(not available)",
}
COLORS = {"sales": "#C2410C", "censored": "#5B8DB8", "lasttime": "#1F4E79", "oracle": "#8A8A8A"}
order = list(LABELS)


def pick(days, column):
    rows = scores[scores["days"] == days].set_index("method")
    return rows.loc[order, column]


# Chart 1: how far below the truth the forecast sits, weekdays and weekends
fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
width = 0.38
for offset, days, shade in ((-width / 2, "weekdays", 0.55), (width / 2, "weekends", 1.0)):
    values = pick(days, "bias_vs_true_pct")
    bars = ax.bar([i + offset for i in range(len(order))], values, width,
                  color=[COLORS[m] for m in order], alpha=shade,
                  label=f"{days.capitalize()}")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + (-0.35 if value < 0 else 0.15),
                f"{value:+.1f}%", ha="center", va="top" if value < 0 else "bottom", fontsize=10)
ax.axhline(0, color="#444444", lw=1)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([LABELS[m] for m in order])
ax.set_ylim(-8, 1.5)
ax.set_ylabel("Forecast vs true demand")
ax.yaxis.set_major_formatter(lambda v, _: "0%" if v == 0 else f"{v:+.0f}%")
ax.spines[["top", "right"]].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color="#444444", alpha=a) for a in (0.55, 1.0)]
ax.legend(handles, ["Weekdays (lighter)", "Weekends (darker)"], frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "part4-bias.png")
plt.close(fig)

# Chart 2: the same four models, scored two ways
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), dpi=160)
for ax, column, title, ylim, ticks in (
    (left, "error_vs_true_pct", "Scored against what really happened", (0, 6.5), [0, 1, 2, 3, 4, 5, 6]),
    (right, "error_vs_sales_pct", "Scored against recorded sales", (18.5, 20.5), [18.5, 19, 19.5, 20, 20.5]),
):
    values = pick("all days", column)
    xs = range(len(order))
    ax.plot(xs, values, color="#999999", lw=1, zorder=1)
    ax.scatter(xs, values, s=140, color=[COLORS[m] for m in order], zorder=2)
    for x, value in zip(xs, values):
        ax.text(x + 0.12, value + (ylim[1] - ylim[0]) * 0.05, f"{value:.1f}%", ha="center", fontsize=10)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([LABELS[m] for m in order], fontsize=8)
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
left.set_ylabel("Average forecast error")
right.annotate("Axis starts at 18.5%", xy=(0.02, 0.03), xycoords="axes fraction", fontsize=8, color="#666666")
fig.tight_layout()
fig.savefig(OUT / "part4-two-ways-to-score.png")
print("wrote", sorted(p.name for p in OUT.glob("part4-*.png")))

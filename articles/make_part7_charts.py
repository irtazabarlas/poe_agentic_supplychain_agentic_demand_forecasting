"""Chart for Part 7, drawn from results/part7_holdout_draws.csv and part7_before_after.csv.

Run from the cold-shelf folder: python3 articles/make_part7_charts.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
OUT = Path(__file__).parent / "images"
NAVY, ORANGE, GREY = "#1F4E79", "#C2410C", "#9AA5B1"
draws = pd.read_csv(ROOT / "results" / "part7_holdout_draws.csv") * 100
ba = pd.read_csv(ROOT / "results" / "part7_before_after.csv")
truth = ba["truth_all_stores"].iloc[0] * 100

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=160, gridspec_kw={"width_ratios": [1, 1.05]})

# Left: store holdout. Each estimate is one random split of the stores.
bins = np.linspace(18, 48, 61)
left.hist(draws["4_vs_4"], bins=bins, color=GREY, label="4 stores vs 4", alpha=0.9)
left.hist(draws["10_vs_10"], bins=bins, color=NAVY, label="10 stores vs 10", alpha=0.9)
top = left.get_ylim()[1] * 1.35
left.set_ylim(0, top)
left.axvline(truth, color=ORANGE, lw=2, ymax=0.84)
left.text(truth, top * 0.86, f"true saving {truth:.1f}%", color=ORANGE, fontsize=10, ha="center", va="bottom")
left.set_title("Randomized store holdout:\n2,000 random splits of the stores", fontsize=11)
left.set_xlabel("Estimated saving (%)")
left.set_yticks([])
left.legend(frameon=False, loc="upper left", fontsize=9, bbox_to_anchor=(0, 0.8))
left.spines[["top", "right", "left"]].set_visible(False)

# Right: before/after. Dot = what the comparison says, tick = the twin's true effect in the same weeks.
y = np.arange(len(ba))[::-1]
labels = pd.to_datetime(ba["switch"]).dt.strftime("%-d %b")
right.hlines(y, ba["true_effect_in_those_weeks"] * 100, ba["before_after_estimate"] * 100, color=GREY, lw=2)
right.scatter(ba["before_after_estimate"] * 100, y, color=ORANGE, s=55, zorder=3, label="before/after estimate")
right.scatter(ba["true_effect_in_those_weeks"] * 100, y, color=NAVY, marker="|", s=240, zorder=3, label="true effect, same weeks")
right.set_yticks(y)
right.set_yticklabels(labels, fontsize=9)
right.set_xlim(18, 48)
right.set_title("Before/after: 4 weeks either side\nof the date the new plan starts", fontsize=11)
right.set_xlabel("Saving (%)")
right.legend(frameon=False, loc="upper left", fontsize=9)
right.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "part7-holdout-vs-before-after.png")

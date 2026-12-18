"""Two charts: one for Part 3 (model families) and one for Part 2 (data splits).

1. part3-model-shapes.png: what each candidate does with the same water data (one store, weekdays,
   no promotion, temperature only). Fit on days up to 28C, to show what happens beyond the data.
2. part2-data-splits.png: the fit, selection, test and independent datasets on a timeline.

Run from the cold-shelf folder: python3 -W ignore articles/make_model_charts.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from forecast import fit_poisson  # noqa: E402

OUT = Path(__file__).parent / "images"
INK, GREY, BLUE, LIGHT, ORANGE = "#1a1a1a", "#8A8A8A", "#1F4E79", "#5B8DB8", "#C2410C"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": "#555555", "ytick.color": "#555555"})


def shapes():
    observed = pd.read_csv(ROOT / "data" / "observed.csv", parse_dates=["date"])
    truth = pd.read_csv(ROOT / "data" / "truth.csv", parse_dates=["date"])
    keep = ((observed["store_id"] == "S01") & (observed["product"] == "water") & ~observed["on_promo"]
            & (observed["date"].dt.dayofweek < 5) & (observed["date"] < "2025-06-01"))
    t = observed.loc[keep, "temp_forecast_c"].to_numpy()
    y = truth.loc[keep, "demand"].to_numpy(float)
    seen = t <= 28
    grid = np.linspace(t.min(), t.max(), 300)
    X = lambda v: np.column_stack([np.ones(len(v)), v - 18.0])  # noqa: E731
    models = {
        "Linear regression": (LinearRegression().fit(t[seen, None], y[seen]).predict(grid[:, None]), GREY,
                              "A straight line. Each degree adds the same number of cases."),
        "Log-linear Poisson": (np.exp(X(grid) @ fit_poisson(X(t[seen]), y[seen])), BLUE,
                               "A curve. Each degree multiplies demand by the same percentage."),
        "Random forest": (RandomForestRegressor(200, min_samples_leaf=10, random_state=0, n_jobs=-1)
                          .fit(t[seen, None], y[seen]).predict(grid[:, None]), LIGHT,
                          "Many trees averaged. Steps, and flat past the hottest day it saw."),
        "Gradient boosting": (HistGradientBoostingRegressor(loss="poisson", max_iter=100, max_leaf_nodes=15,
                                                            random_state=0).fit(t[seen, None], y[seen]).predict(grid[:, None]),
                              ORANGE, "Trees added one at a time. Finer steps, also flat past the data."),
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), sharex=True, sharey=True)
    for ax, (name, (line, color, note)) in zip(axes.ravel(), models.items()):
        ax.scatter(t[seen], y[seen], s=14, color="#BBBBBB", linewidths=0, label="days used to fit")
        ax.scatter(t[~seen], y[~seen], s=22, facecolors="none", edgecolors="#777777", linewidths=0.9,
                   label="hotter days, not seen")
        ax.plot(grid, line, color=color, linewidth=3)
        ax.axvline(28, color="#999999", linestyle=":", linewidth=1.2)
        ax.set_title(name, loc="left", fontsize=15, fontweight="bold", color=color if color != GREY else "#555555")
        ax.text(0.02, 0.92, note, transform=ax.transAxes, fontsize=10.5, va="top", color="#333333")
        ax.grid(axis="y", color="#EEEEEE")
    axes[0, 0].legend(loc="center left", bbox_to_anchor=(0.02, 0.70), frameon=False, fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Forecast temperature (°C)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cases wanted")
    fig.suptitle("Same data, four models: one store, water, weekdays, no promotion, fit on days up to 28°C",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "part3-model-shapes.png", dpi=150)
    plt.close(fig)


def splits():
    d = pd.Timestamp
    fig, ax = plt.subplots(figsize=(13, 5.8))
    ax.set_xlim(mdates.date2num(d("2024-01-01")), mdates.date2num(d("2026-01-01")))
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    def bar(y, start, end, color, label, text_color="white"):
        x0, x1 = mdates.date2num(d(start)), mdates.date2num(d(end) + pd.Timedelta(days=1))
        ax.add_patch(Rectangle((x0, y), x1 - x0, 0.9, color=color, linewidth=0))
        ax.text((x0 + x1) / 2, y + 0.45, label, ha="center", va="center", color=text_color, fontsize=11.5,
                fontweight="bold")
        return x0, x1

    def note(x, y, text, align="left"):
        ax.text(x, y, text, ha=align, va="top", fontsize=10.5, color="#333333", linespacing=1.35)

    ax.text(mdates.date2num(d("2024-01-01")), 8.45, "Main dataset (seed 42), in time order", fontsize=13,
            fontweight="bold", va="top")
    fx0, _ = bar(6.5, "2024-01-01", "2025-02-28", LIGHT, "Fit: 14 months")
    sx0, sx1 = bar(6.5, "2025-03-01", "2025-05-31", "#E8A87C", "Selection: 3 mo", INK)
    tx0, tx1 = bar(6.5, "2025-06-01", "2025-12-31", BLUE, "Test: 7 months")
    ax.annotate("", xy=(fx0, 6.25), xytext=(sx1, 6.25), arrowprops=dict(arrowstyle="-", color=INK, lw=1.4))
    ax.text((fx0 + sx1) / 2, 6.0, "Training set = fit + selection (17 months): the final model is refit on all of it",
            ha="center", va="top", fontsize=11, fontweight="bold")
    note(fx0, 5.35, "Fit: candidates learn from these months\nwhile I choose between them.")
    note(sx1 - 6, 5.35, "Selection: choose the family\nand tune it here. No other use.", align="right")
    note(tx0 + 8, 5.35, "Test: scored once, after the choice\nis frozen. Never used to choose.")
    for x, label, align in ((fx0, "1 Jan 2024", "left"), (sx0, "1 Mar 2025", "center"), (tx0, "1 Jun 2025", "center"),
                            (tx1, "31 Dec 2025", "right")):
        ax.text(x, 7.55, label, ha=align, va="bottom", fontsize=10, color="#666666")

    ax.text(mdates.date2num(d("2024-01-01")), 3.65, "Independent validation: five newly generated datasets (seeds 1 to 5)",
            fontsize=13, fontweight="bold", va="top")
    bar(2.3, "2024-01-01", "2025-05-31", LIGHT, "Train: 17 months, same dates")
    bar(2.3, "2025-06-01", "2025-12-31", BLUE, "Test: 7 months")
    note(mdates.date2num(d("2024-01-01")), 1.65,
         "Each seed is a different random world with the same rules. Same code, same frozen choices, run once per seed.\n"
         "Nothing was tuned or chosen on them.")
    ax.legend(handles=[Patch(color=LIGHT, label="fits a model"), Patch(color="#E8A87C", label="chooses and tunes"),
                       Patch(color=BLUE, label="scores")], loc="lower left", ncol=3, frameon=False, fontsize=11,
              bbox_to_anchor=(0.0, -0.02))
    fig.tight_layout()
    fig.savefig(OUT / "part2-data-splits.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    shapes()
    splits()

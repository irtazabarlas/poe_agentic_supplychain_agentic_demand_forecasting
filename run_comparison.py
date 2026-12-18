"""Part 4 comparison: train on 17 months, score on the last 7 (which hold a summer).

Writes results/part4_*.csv. Run: python3 run_comparison.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import METHODS, DemandModel

ROOT = Path(__file__).parent
SPLIT = pd.Timestamp("2025-06-01")


def load():
    observed = pd.read_csv(ROOT / "data" / "observed.csv", parse_dates=["date"])
    truth = pd.read_csv(ROOT / "data" / "truth.csv", parse_dates=["date"])
    return observed, truth


def score(pred, test, truth_test):
    """Bias and error, against what really happened and against what the books say."""
    true_mean = truth_test["mean_demand"]
    regimes = {
        "all days": np.ones(len(test), bool),
        "heat-wave days": truth_test["heat_wave"].to_numpy(),
        "other days": ~truth_test["heat_wave"].to_numpy(),
        "weekends": (test["date"].dt.dayofweek >= 5).to_numpy(),
        "weekdays": (test["date"].dt.dayofweek < 5).to_numpy(),
    }
    rows = []
    for name, mask in regimes.items():
        rows.append({
            "days": name,
            "bias_vs_true_pct": 100 * (pred[mask].sum() / true_mean[mask].sum() - 1),
            "error_vs_true_pct": 100 * (pred[mask] - true_mean[mask]).abs().mean() / true_mean[mask].mean(),
            "error_vs_sales_pct": 100 * (pred[mask] - test["sales"][mask]).abs().mean() / test["sales"][mask].mean(),
        })
    return pd.DataFrame(rows)


def across_seeds(seeds=(1, 2, 3, 4, 5)):
    """Repeat the whole experiment on freshly generated data to see how much results move."""
    from generate_data import generate

    rows = []
    for seed in seeds:
        observed, truth = generate(seed)
        train = observed["date"] < SPLIT
        test = observed[~train]
        for method in METHODS:
            model = DemandModel(method).fit(observed[train], truth)
            table = score(model.predict(test), test, truth.loc[test.index])
            row = table[table["days"] == "all days"].iloc[0]
            rows.append({"seed": seed, "method": method, "bias_vs_true_pct": row["bias_vs_true_pct"],
                         "error_vs_true_pct": row["error_vs_true_pct"],
                         "error_vs_sales_pct": row["error_vs_sales_pct"]})
    return pd.DataFrame(rows)


def main():
    observed, truth = load()
    train = observed["date"] < SPLIT
    test = observed[~train]
    truth_test = truth.loc[test.index]
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    scores, effects = [], []
    for method in METHODS:
        model = DemandModel(method).fit(observed[train], truth)
        pred = model.predict(test)
        table = score(pred, test, truth_test)
        table.insert(0, "method", method)
        scores.append(table)
        eff = model.effects()
        eff.insert(0, "method", method)
        effects.append(eff)

    scores = pd.concat(scores, ignore_index=True)
    effects = pd.concat(effects)
    scores.to_csv(out / "part4_scores.csv", index=False)
    effects.to_csv(out / "part4_effects.csv")

    planted = pd.DataFrame({
        "water": {"per_degree_c_pct": 100 * (np.exp(0.045) - 1), "promo_pct": 25.0},
        "sports_drink": {"per_degree_c_pct": 100 * (np.exp(0.035) - 1), "promo_pct": 35.0},
    }).T

    pd.options.display.float_format = "{:.1f}".format
    print(f"train rows {int(train.sum()):,}, test rows {len(test):,}, "
          f"sold out in training {observed[train]['sold_out'].mean():.1%}, "
          f"in test {test['sold_out'].mean():.1%}")
    print(scores.to_string(index=False))
    seeds = across_seeds()
    seeds.to_csv(out / "part4_seeds.csv", index=False)
    print("\nFive fresh datasets (all days): min to max")
    summary = seeds.groupby("method", sort=False).agg(["min", "max"]).drop(columns="seed")
    print(summary.to_string())

    print("\nFitted effects (water, sports_drink) vs planted")
    print(effects.loc[["water", "sports_drink"]].reset_index().to_string(index=False))
    print(planted)


if __name__ == "__main__":
    main()

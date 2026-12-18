"""Which model family? Four candidates on the same inputs, with the data splits defined up front.

Splits on the main dataset (seed 42, 1 Jan 2024 to 31 Dec 2025):

  fit          2024-01-01 to 2025-02-28   fits candidates while choosing
  selection    2025-03-01 to 2025-05-31   choose the family and tune it; nothing else
  train        fit + selection            the final model is refit on all of it
  test         2025-06-01 to 2025-12-31   scored once, after the choice is frozen

Independent validation: five newly generated datasets (seeds 1 to 5). Same code, same
frozen choices, train on the first 17 months, score on the last 7. Never used to choose.

All candidates get the same inputs (store, weekend, forecast temperature, promotion) and are
fit once per product. Each is trained twice: on sales (what a team has) and on true demand
(possible only in a simulation; shows what the family can do without the sold-out problem).

Writes results/part3_*.csv. Run: python3 -W ignore compare_models.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from forecast import design, fit_poisson
from generate_data import generate

ROOT = Path(__file__).parent
FIT_END, SELECTION_END = pd.Timestamp("2025-02-28"), pd.Timestamp("2025-05-31")
TEST_START = pd.Timestamp("2025-06-01")
FAMILIES = ("linear", "poisson", "forest", "boosting")
NAMES = {"linear": "Linear regression", "poisson": "Log-linear Poisson", "forest": "Random forest",
         "boosting": "Gradient boosting", "recent7": "7-day average"}
GRIDS = {
    "forest": [{"min_samples_leaf": m} for m in (5, 20, 50)],
    "boosting": [{"max_iter": i, "max_leaf_nodes": n} for i, n in ((100, 15), (300, 15), (100, 31))],
}


def fit_predict(family, params, X_train, y_train, X_new):
    """Fit one model for one product and predict expected cases for the new rows."""
    if family == "linear":
        # store columns act as intercepts; ordinary least squares can go below zero, so clip
        model = LinearRegression(fit_intercept=False).fit(X_train, y_train)
        return np.clip(model.predict(X_new), 0, None)
    if family == "poisson":
        return np.exp(np.clip(X_new @ fit_poisson(X_train, y_train), -20, 20))
    if family == "forest":
        model = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=0, **params)
        return model.fit(X_train, y_train).predict(X_new)
    model = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.1, random_state=0, **params)
    return model.fit(X_train, y_train).predict(X_new)


def predict_all(family, params, treatment, observed, truth, train_mask, new_mask):
    """Predictions for the rows in new_mask from a model fit on the rows in train_mask."""
    stores = sorted(observed["store_id"].unique())
    pred = pd.Series(np.nan, index=observed.index)
    for product, rows in observed.groupby("product"):
        tr, new = rows[train_mask[rows.index]], rows[new_mask[rows.index]]
        y = tr["sales"] if treatment == "sales" else truth.loc[tr.index, "demand"]
        pred[new.index] = fit_predict(family, params, design(tr, stores), y.to_numpy(float), design(new, stores))
    return pred


def recent7(observed, new_mask):
    """The forecast behind today's rule: the average of the last 7 days of sales, per series."""
    ordered = observed.sort_values("date")
    avg = ordered.groupby(["store_id", "product"])["sales"].transform(lambda s: s.shift(1).rolling(7).mean())
    return avg.reindex(observed.index)[new_mask]


def score(pred, observed, truth, mask, label):
    """Bias and error against true expected demand and against recorded sales."""
    p = pred[mask]
    keep = p.notna()
    p, o, t = p[keep], observed.loc[p.index[keep]], truth.loc[p.index[keep]]
    hot = (o["temp_forecast_c"] >= 33).to_numpy()
    return {
        "model": label,
        "bias_vs_true_pct": 100 * (p.sum() / t["mean_demand"].sum() - 1),
        "error_vs_true_pct": 100 * (p - t["mean_demand"]).abs().mean() / t["mean_demand"].mean(),
        "error_vs_sales_pct": 100 * (p - o["sales"]).abs().mean() / o["sales"].mean(),
        "hot_day_bias_pct": 100 * (p[hot].sum() / t["mean_demand"][hot].sum() - 1) if hot.any() else np.nan,
    }


def main():
    observed = pd.read_csv(ROOT / "data" / "observed.csv", parse_dates=["date"])
    truth = pd.read_csv(ROOT / "data" / "truth.csv", parse_dates=["date"])
    fit = (observed["date"] <= FIT_END).to_numpy()
    selection = ((observed["date"] > FIT_END) & (observed["date"] <= SELECTION_END)).to_numpy()
    train = fit | selection
    test = (observed["date"] >= TEST_START).to_numpy()
    fit, selection, train, test = (pd.Series(m, index=observed.index) for m in (fit, selection, train, test))
    print(f"rows: fit {fit.sum():,}  selection {selection.sum():,}  train {train.sum():,}  test {test.sum():,}")

    out = ROOT / "results"
    # --- 1. Selection: tune each family on the selection months, using only sales (what a team has).
    grid_rows, chosen = [], {"linear": {}, "poisson": {}}
    for family, grid in GRIDS.items():
        best = None
        for params in grid:
            pred = predict_all(family, params, "sales", observed, truth, fit, selection)
            s = score(pred, observed, truth, selection, family)
            grid_rows.append({"family": family, **params, "error_vs_sales_pct": s["error_vs_sales_pct"]})
            if best is None or s["error_vs_sales_pct"] < best[0]:
                best = (s["error_vs_sales_pct"], params)
        chosen[family] = best[1]
    pd.DataFrame(grid_rows).to_csv(out / "part3_tuning.csv", index=False)
    print("chosen settings:", chosen)

    rows = []
    for family in FAMILIES:
        for treatment in ("sales", "oracle"):
            t0 = time.time()
            pred = predict_all(family, chosen[family], treatment, observed, truth, fit, selection)
            rows.append({**score(pred, observed, truth, selection, NAMES[family]), "trained_on": treatment,
                         "seconds": time.time() - t0})
    rows.append({**score(recent7(observed, selection).reindex(observed.index), observed, truth, selection, NAMES["recent7"]),
                 "trained_on": "sales", "seconds": 0.0})
    selection_table = pd.DataFrame(rows)
    selection_table.to_csv(out / "part3_selection.csv", index=False)

    # --- 2. Test: refit the frozen choices on all 17 training months, score once.
    rows = []
    for family in FAMILIES:
        for treatment in ("sales", "oracle"):
            pred = predict_all(family, chosen[family], treatment, observed, truth, train, test)
            rows.append({**score(pred, observed, truth, test, NAMES[family]), "trained_on": treatment})
    rows.append({**score(recent7(observed, test).reindex(observed.index), observed, truth, test, NAMES["recent7"]),
                 "trained_on": "sales"})
    pd.DataFrame(rows).to_csv(out / "part3_test.csv", index=False)

    # --- 3. Independent validation: five new datasets, frozen choices, run once.
    rows = []
    for seed in range(1, 6):
        obs, tru = generate(seed)
        tr = pd.Series((obs["date"] < TEST_START).to_numpy(), index=obs.index)
        te = ~tr
        for family in FAMILIES:
            for treatment in ("sales", "oracle"):
                pred = predict_all(family, chosen[family], treatment, obs, tru, tr, te)
                rows.append({"seed": seed, **score(pred, obs, tru, te, NAMES[family]), "trained_on": treatment})
    pd.DataFrame(rows).to_csv(out / "part3_independent.csv", index=False)

    pd.options.display.float_format = "{:.1f}".format
    for name in ("selection", "test"):
        print(f"\n{name}")
        print(pd.read_csv(out / f"part3_{name}.csv").to_string(index=False))
    ind = pd.read_csv(out / "part3_independent.csv")
    print("\nindependent datasets: bias vs true demand, min to max over 5 seeds")
    print(ind.groupby(["model", "trained_on"], sort=False)["bias_vs_true_pct"].agg(["min", "max"]).to_string())
    print("\nindependent datasets: error vs true demand, mean over 5 seeds")
    print(ind.groupby(["model", "trained_on"], sort=False)["error_vs_true_pct"].mean().to_string())


if __name__ == "__main__":
    main()

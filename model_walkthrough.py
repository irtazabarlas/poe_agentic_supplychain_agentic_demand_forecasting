"""The demand model from Part 3, in one short file.

This is the same model as forecast.py, written to be read. The repo version adds
an exact gradient so it trains faster. Run it to see the weekend effect for water
under each way of treating a sold-out day:

    python3 -W ignore model_walkthrough.py

The -W ignore hides a harmless numpy warning that appears on some Macs.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammainc

HEAT_BASE_C = 18.0  # the heat effect counts degrees above 18 C


# ---------------------------------------------------------------------------
# 1. Features: what a planner knows the evening before
# ---------------------------------------------------------------------------
def features(df, stores):
    """One row per store-day: [one flag per store, weekend, degrees above 18, promo]."""
    store_flags = np.stack([(df["store_id"] == s).to_numpy(float) for s in stores], axis=1)
    weekend = (df["date"].dt.dayofweek >= 5).to_numpy(float)[:, None]  # Saturday or Sunday
    heat = (df["temp_forecast_c"].to_numpy(float) - HEAT_BASE_C)[:, None]  # forecast, never actual
    promo = df["on_promo"].to_numpy(float)[:, None]
    return np.hstack([store_flags, weekend, heat, promo])


# ---------------------------------------------------------------------------
# 2. The model: expected cases = exp(features . weights)
# ---------------------------------------------------------------------------
def expected_cases(X, weights):
    # Each weight is a log-scale effect, so exp() turns the sum into a product:
    # store level x weekend boost x heat boost x promotion boost. It is never negative.
    return np.exp(X @ weights)


# ---------------------------------------------------------------------------
# 3. The score: how likely is the history, if these weights were right?
# ---------------------------------------------------------------------------
def negative_score(weights, X, cases, sold_out):
    eta = np.clip(X @ weights, -20, 20)  # log of the expected cases; clipped to stay finite
    mu = np.exp(eta)  # expected cases for every store-day
    seen_in_full = ~sold_out

    # Days that did not sell out: we saw the demand. Poisson log-likelihood of exactly
    # `cases` when we expected `mu`. (The constant term, log(cases!), is dropped.)
    score = np.sum(cases[seen_in_full] * eta[seen_in_full] - mu[seen_in_full])

    # Days that sold out: all we know is demand >= cases. For a Poisson count,
    # P(demand >= cases) is the regularised incomplete gamma function. Clip so log() stays finite.
    if sold_out.any():
        at_least = gammainc(cases[sold_out], mu[sold_out])
        score += np.sum(np.log(np.clip(at_least, 1e-300, None)))

    return -score  # minimize() looks for the lowest number, so flip the sign


def fit(X, cases, sold_out=None):
    """Find the weights that make the history most likely.

    `sold_out=None` treats every day as seen in full. Pass a True/False array to say
    that those days only tell us "demand was at least this many".
    """
    cases = np.asarray(cases, float)
    sold_out = np.zeros(len(cases), bool) if sold_out is None else np.asarray(sold_out, bool)
    start = np.zeros(X.shape[1])
    start[:-3] = np.log(max(cases.mean(), 1.0))  # every store starts at the average, effects at zero
    return minimize(negative_score, start, args=(X, cases, sold_out), method="L-BFGS-B").x


# ---------------------------------------------------------------------------
# 4. Last-sale time: a clue about demand on sold-out days
# ---------------------------------------------------------------------------
HOURS = np.arange(7, 23)  # stores open 07:00 to 22:00
# Share of a normal day's demand that has arrived by each hour (44% by 14:00).
SHARE_BY_HOUR = np.array([0.00, 0.03, 0.07, 0.12, 0.18, 0.26, 0.36, 0.44,
                          0.50, 0.56, 0.64, 0.75, 0.85, 0.92, 0.97, 1.00])


def demand_from_last_sale(cases, sold_out, last_sale_hour):
    """Scale up a sold-out day: cases sold / share of the day that had passed."""
    hour = np.nan_to_num(last_sale_hour, nan=22.0)  # days with no sell-out have no hour
    share = np.interp(hour, HOURS, SHARE_BY_HOUR)
    share = np.clip(share, 0.10, 1.0)  # a sell-out in the first hour says little; never divide by less than 10%
    return np.where(sold_out, cases / share, cases)


# ---------------------------------------------------------------------------
# 5. The four versions, for one product
# ---------------------------------------------------------------------------
def fit_all_methods(rows, truth_rows, stores):
    X = features(rows, stores)
    cases = rows["sales"].to_numpy(float)
    sold_out = rows["sold_out"].to_numpy(bool)
    last_sale_hour = rows["sellout_hour"].to_numpy(float)
    return {
        # a) Sales as demand: what most reports do.
        "sales as demand": fit(X, cases),
        # b) Sold out means "at least": the sold-out days only set a floor.
        "sold out = at least": fit(X, cases, sold_out),
        # c) Time of the last sale: scale up the sold-out days, then treat it as demand.
        "time of last sale": fit(X, demand_from_last_sale(cases, sold_out, last_sale_hour)),
        # d) Reference: train on the true demand. Only possible in a simulation.
        "true demand": fit(X, truth_rows["demand"].to_numpy(float)),
    }


if __name__ == "__main__":
    observed = pd.read_csv("data/observed.csv", parse_dates=["date"])
    truth = pd.read_csv("data/truth.csv", parse_dates=["date"])
    stores = sorted(observed["store_id"].unique())

    # Train on the first 17 months only, for water.
    water = observed[(observed["product"] == "water") & (observed["date"] < "2025-06-01")]
    water_truth = truth.loc[water.index]

    print("Weekend effect for water (planted: +20%)")
    for name, weights in fit_all_methods(water, water_truth, stores).items():
        weekend, heat, promo = weights[-3:]
        print(f"  {name:<22} {100 * (np.exp(weekend) - 1):+5.1f}%   "
              f"heat {100 * (np.exp(heat) - 1):.1f}% per degree")

"""Demand models for Cold Shelf, Parts 2 and 3.

All models share one shape: log(expected cases) = store + weekend + heat + promotion.
They differ only in how a sold-out day is treated when fitting:

  sales     treat sales as demand (what most teams do)
  censored  treat a sold-out day as "demand was at least this much"
  lasttime  use the time of the last sale to estimate demand on sold-out days
  oracle    train on true demand (not available in real life; a ceiling)

Only columns in observed.csv are used as inputs. The weather input is the
day-ahead forecast, never the actual temperature.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammainc, gammaln

from generate_data import CLOCK, CUMULATIVE

# numpy built on Apple Accelerate warns on every matrix product, even finite ones.
# The tests check that predictions are finite, so only this message is silenced.
warnings.filterwarnings("ignore", message=".*encountered in matmul")

METHODS = ("sales", "censored", "lasttime", "oracle")
HEAT_BASE_C = 18.0
MIN_SHARE = 0.10  # a sellout in the first hour says little; do not divide by less


def design(df, stores):
    """Design matrix: one column per store, then weekend, heat and promotion."""
    store_cols = np.stack([(df["store_id"] == s).to_numpy(float) for s in stores], axis=1)
    weekend = (df["date"].dt.dayofweek >= 5).to_numpy(float)[:, None]
    heat = (df["temp_forecast_c"].to_numpy(float) - HEAT_BASE_C)[:, None]
    promo = df["on_promo"].to_numpy(float)[:, None]
    return np.hstack([store_cols, weekend, heat, promo])


def _censored_nll(beta, X, y, censored, ridge=1e-6):
    """Negative log-likelihood and gradient; censored rows count P(demand >= y)."""
    eta = np.clip(X @ beta, -20, 20)
    mu = np.exp(eta)
    unc = ~censored
    nll = np.sum(mu[unc] - y[unc] * eta[unc])
    grad = X[unc].T @ (mu[unc] - y[unc])
    if censored.any():
        s, m = y[censored], mu[censored]
        tail = np.clip(gammainc(s, m), 1e-300, None)  # P(Poisson(m) >= s)
        log_pmf = -m + (s - 1) * np.log(m) - gammaln(s)  # pmf at s - 1
        nll -= np.sum(np.log(tail))
        grad -= X[censored].T @ (np.exp(log_pmf - np.log(tail)) * m)
    return nll + ridge * beta @ beta, grad + 2 * ridge * beta


def fit_poisson(X, y, censored=None):
    """Poisson regression; if `censored` is given, those rows are 'at least y'."""
    censored = np.zeros(len(y), bool) if censored is None else np.asarray(censored, bool)
    y = np.asarray(y, float)
    start = np.zeros(X.shape[1])
    start[: X.shape[1] - 3] = np.log(max(y.mean(), 1.0))
    result = minimize(_censored_nll, start, args=(X, y, censored), jac=True, method="L-BFGS-B")
    return result.x


def last_sale_share(hour):
    """Share of a normal day's demand that has arrived by a clock hour (07:00 to 22:00)."""
    return np.interp(hour, CLOCK, CUMULATIVE)


def lasttime_demand(sales, sold_out, hour):
    """Demand estimate: stock sold by `hour` means sales / (share of the day by then)."""
    share = np.clip(last_sale_share(np.nan_to_num(hour, nan=22.0)), MIN_SHARE, 1.0)
    return np.where(sold_out, sales / share, sales)


class DemandModel:
    """One fitted model per product."""

    def __init__(self, method):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.method = method

    def fit(self, observed, truth=None):
        self.stores = sorted(observed["store_id"].unique())
        self.trained_through = observed["date"].max()
        self.censored_share = float(observed["sold_out"].mean())
        self.beta = {}
        for product, rows in observed.groupby("product"):
            X = design(rows, self.stores)
            sales = rows["sales"].to_numpy(float)
            sold_out = rows["sold_out"].to_numpy(bool)
            if self.method == "sales":
                beta = fit_poisson(X, sales)
            elif self.method == "censored":
                beta = fit_poisson(X, sales, censored=sold_out)
            elif self.method == "lasttime":
                y = lasttime_demand(sales, sold_out, rows["sellout_hour"].to_numpy(float))
                beta = fit_poisson(X, y)
            else:
                demand = truth.loc[rows.index, "demand"].to_numpy(float)
                beta = fit_poisson(X, demand)
            self.beta[product] = beta
        return self

    def predict(self, df):
        out = pd.Series(np.nan, index=df.index)
        for product, rows in df.groupby("product"):
            out[rows.index] = np.exp(design(rows, self.stores) @ self.beta[product])
        return out

    def effects(self):
        """Fitted heat, weekend and promotion effects, as percent change."""
        table = {}
        for product, beta in self.beta.items():
            weekend, heat, promo = beta[-3:]
            table[product] = {
                "weekend_pct": 100 * (np.exp(weekend) - 1),
                "per_degree_c_pct": 100 * (np.exp(heat) - 1),
                "promo_pct": 100 * (np.exp(promo) - 1),
            }
        return pd.DataFrame(table).T


def forecast_tool(model, store_id, product, date, temp_forecast_c, on_promo):
    """What an agent would call: one question in, one answer plus the caveats out."""
    row = pd.DataFrame({
        "date": [pd.Timestamp(date)], "store_id": [store_id], "product": [product],
        "temp_forecast_c": [temp_forecast_c], "on_promo": [bool(on_promo)],
    })
    cases = float(model.predict(row).iloc[0])
    caveats = ["Expected value only; no range yet.", "Weather input is a day-ahead forecast."]
    if model.method == "lasttime":
        caveats.append("Assumes the usual hourly sales pattern.")
    return {
        "expected_cases": round(cases, 1),
        "method": model.method,
        "trained_through": str(model.trained_through.date()),
        "share_of_training_days_sold_out": round(model.censored_share, 3),
        "caveats": caveats,
    }

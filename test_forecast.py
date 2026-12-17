"""Checks for the demand models.

Run: python3 -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from forecast import (
    CLOCK, DemandModel, _censored_nll, design, fit_poisson, forecast_tool,
    last_sale_share, lasttime_demand,
)
from generate_data import generate


def test_gradient_matches_numbers():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(200), rng.normal(size=200)])
    y = rng.poisson(np.exp(1.5 + 0.3 * X[:, 1])).astype(float) + 1
    censored = rng.random(200) < 0.3
    beta = np.array([1.2, 0.1])
    f = lambda b: _censored_nll(b, X, y, censored)[0]
    g = lambda b: _censored_nll(b, X, y, censored)[1]
    assert check_grad(f, g, beta) < 1e-3 * np.linalg.norm(g(beta)) + 1e-4


def test_censored_fit_recovers_what_the_naive_fit_misses():
    rng = np.random.default_rng(1)
    n = 20000
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    truth = np.array([3.0, 0.4])
    demand = rng.poisson(np.exp(X @ truth))
    cap = 22
    sales = np.minimum(demand, cap).astype(float)
    sold_out = demand >= cap
    naive = fit_poisson(X, sales)
    censored = fit_poisson(X, sales, censored=sold_out)
    assert abs(censored[0] - truth[0]) < 0.05 and abs(censored[1] - truth[1]) < 0.05
    assert naive[0] < truth[0] - 0.1


def test_hourly_share_at_two_pm_is_44_percent():
    assert last_sale_share(14.0) == pytest.approx(0.44)
    est = lasttime_demand(np.array([44.0]), np.array([True]), np.array([14.0]))
    assert est[0] == pytest.approx(100.0)


def test_unsold_out_days_keep_their_sales():
    est = lasttime_demand(np.array([30.0]), np.array([False]), np.array([np.nan]))
    assert est[0] == 30.0


@pytest.fixture(scope="module")
def small_data():
    observed, truth = generate()
    keep = observed["store_id"].isin(["S01", "S02", "S03"])
    return observed[keep].reset_index(drop=True), truth[keep].reset_index(drop=True)


def test_inputs_exclude_truth_and_actual_weather(small_data):
    observed, _ = small_data
    stores = sorted(observed["store_id"].unique())
    changed = observed.assign(temp_c=999.0)
    assert np.array_equal(design(observed, stores), design(changed, stores))


def test_methods_fit_and_predict(small_data):
    observed, truth = small_data
    for method in ("sales", "censored", "lasttime", "oracle"):
        model = DemandModel(method).fit(observed, truth)
        pred = model.predict(observed)
        assert pred.notna().all() and (pred > 0).all()


def test_tool_returns_an_answer_and_its_caveats(small_data):
    observed, truth = small_data
    model = DemandModel("censored").fit(observed)
    answer = forecast_tool(model, "S01", "water", "2026-07-04", 33.0, False)
    assert answer["expected_cases"] > 0
    assert answer["method"] == "censored"
    assert 0 < answer["share_of_training_days_sold_out"] < 1
    assert all(answer["caveats"])  # no empty caveats
    hourly = DemandModel("lasttime").fit(observed)
    assert any("hourly" in c for c in forecast_tool(hourly, "S01", "water", "2026-07-04", 33.0, False)["caveats"])


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        DemandModel("magic")

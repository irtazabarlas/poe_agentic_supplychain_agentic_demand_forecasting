"""Checks for the ordering policies and the digital twin (Part 5). Run: python3 -W ignore -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from replenish import (CARRY_COST, SHORT_COST, check_plan, critical_ratio, current_rule,
                       estimate_dispersion, quantile_level, run_twin, to_grid)
from run_comparison import SPLIT, load


def test_critical_ratio_matches_the_worked_example():
    assert critical_ratio(6, 2) == pytest.approx(0.75)
    assert critical_ratio() == pytest.approx(SHORT_COST / (SHORT_COST + CARRY_COST))


def test_quantile_level_covers_the_share_it_promises():
    rng = np.random.default_rng(0)
    r, mean = 25.0, np.full(200_000, 40.0)
    demand = rng.poisson(mean * rng.gamma(r, 1 / r, size=mean.shape))
    for q in (0.5, 0.8, 0.923):
        covered = np.mean(demand <= quantile_level(mean, r, q))
        assert covered >= q - 0.005 and covered < q + 0.03  # discrete counts overshoot slightly
    assert (quantile_level(mean, r, 0.95) > quantile_level(mean, r, 0.60)).all()


def test_dispersion_is_recovered_from_demand_and_forecast_alone():
    rng = np.random.default_rng(1)
    mean = rng.uniform(10, 80, 100_000)
    demand = rng.poisson(mean * rng.gamma(25, 1 / 25, size=mean.shape))
    assert estimate_dispersion(demand, mean) == pytest.approx(25, rel=0.15)


def test_twin_follows_the_rules_of_the_shelf():
    demand = np.array([[10, 50], [10, 50], [40, 5]], float)
    levels = np.array([[30, 30], [30, 30], [30, 30]], float)
    out = run_twin(levels, demand, np.zeros(2), [np.zeros(2)] * 7)
    assert (out["sales"] == np.minimum(demand, out["stock"])).all()
    assert (out["lost"] >= 0).all() and (out["leftover"] >= 0).all()
    assert (out["stock"] >= levels).all()            # always filled up to the level
    assert out["stock"][1, 0] == 30                  # 20 left over, topped up to 30, not to 50
    assert out["stock"][2, 1] == 30                  # 0 left over, topped up to 30
    assert out["lost"][0, 1] == 20 and out["lost"][2, 0] == 10


def test_twin_reproduces_the_real_history_under_todays_rule():
    observed, truth = load()
    train = observed["date"] < SPLIT
    test = observed[~train]
    last = observed[train]
    recent = to_grid(last[last["date"] >= last["date"].max() - pd.Timedelta(days=6)], "sales").to_numpy()
    day = last[last["date"] == last["date"].max()]
    leftover = to_grid(day.assign(x=day["stock_start"] - day["sales"]), "x").to_numpy()[0]
    demand = to_grid(test.assign(d=truth.loc[test.index, "demand"].to_numpy()), "d").to_numpy()
    out = run_twin(current_rule, demand, leftover, list(recent))
    assert (out["stock"] == to_grid(test, "stock_start").to_numpy()).all()
    assert (out["sales"] == to_grid(test, "sales").to_numpy()).all()


def test_plan_check_sends_back_a_thin_plan_and_accepts_a_generous_one():
    mean = np.full(100, 40.0)
    leftover = np.zeros(100)
    thin = check_plan(mean.copy(), mean, 25.0, leftover)
    generous = check_plan(np.full(100, 60.0), mean, 25.0, leftover)
    assert thin["verdict"] == "send back" and thin["reasons"]
    assert generous["verdict"] == "accept" and generous["reasons"] == []
    assert generous["fill_rate"] > thin["fill_rate"]


def test_plan_check_flags_a_plan_that_costs_more_than_the_current_rule():
    mean = np.full(100, 40.0)
    wasteful = np.full(100, 200.0)
    report = check_plan(wasteful, mean, 25.0, np.zeros(100), baseline_levels=np.full(100, 60.0))
    assert report["verdict"] == "send back"
    assert any("current rule" in reason for reason in report["reasons"])

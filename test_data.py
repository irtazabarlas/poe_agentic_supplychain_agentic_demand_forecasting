"""Checks that the synthetic data behaves as ASSUMPTIONS.md says.

Run: python3 -m pytest -q
"""
import numpy as np
import pytest

from generate_data import PRODUCTS, generate


@pytest.fixture(scope="module")
def data():
    return generate()


@pytest.fixture(scope="module")
def joined(data):
    observed, truth = data
    return observed.merge(truth, on=["date", "store_id", "product"], validate="one_to_one")


def test_one_row_per_store_product_day(joined):
    assert len(joined) == 731 * 20 * len(PRODUCTS)


def test_sales_are_demand_capped_by_stock(joined):
    assert (joined.sales == np.minimum(joined.demand, joined.stock_start)).all()
    assert (joined.sold_out == (joined.sales == joined.stock_start)).all()
    assert (joined.sellout_hour.notna() == joined.sold_out).all()


def test_truth_is_not_visible_to_the_planner(data):
    observed, _ = data
    hidden = {"demand", "lost_sales", "mean_demand", "mean_without_promo", "heat_wave"}
    assert hidden.isdisjoint(observed.columns)


def test_sellouts_are_common_but_not_the_norm(joined):
    assert 0.05 < joined.sold_out.mean() < 0.30


def test_heat_waves_cause_more_sellouts(joined):
    rate = joined.groupby("heat_wave").sold_out.mean()
    assert rate[True] > rate[False]


def test_simple_promo_comparison_overstates_lift(joined):
    """Promotions cluster in hot summer weeks, so heat gets credited to the promotion."""
    water = joined[joined["product"] == "water"]
    means = water.groupby("on_promo").demand.mean()
    assert means[True] / means[False] - 1 > PRODUCTS["water"]["lift"]


def test_same_seed_same_data(data):
    again, _ = generate()
    assert again.equals(data[0])

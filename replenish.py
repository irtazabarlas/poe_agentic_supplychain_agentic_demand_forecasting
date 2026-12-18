"""From forecast to order: ordering policies, a digital twin and a plan checker (Parts 4 and 5).

The pieces an orchestrating agent would call, each a plain function:

  quantile_level    cost-based order-up-to level from a forecast with a range
  run_twin          replay history with a different ordering policy
  check_plan        test one day's plan against many possible demands

Money assumptions (made up, and labeled as such wherever they are shown):
  SHORT_COST   a case of demand we could not serve loses $6 of margin
  CARRY_COST   a case left on the shelf at close costs $0.50 a night to keep
"""
import numpy as np
import pandas as pd
from scipy.stats import nbinom

from generate_data import ORDER_FACTOR

SHORT_COST = 6.0
CARRY_COST = 0.5


def critical_ratio(short=SHORT_COST, carry=CARRY_COST):
    """Share of days we want to be able to serve: short / (short + carry)."""
    return short / (short + carry)


# ---------------------------------------------------------------------------
# A forecast with a range
# ---------------------------------------------------------------------------
def estimate_dispersion(demand_estimate, mean):
    """How jumpy demand is around the forecast, from planner-visible data only.

    Demand is modeled as negative binomial: variance = mean + mean^2 / r.
    A small r means jumpy days. Solved by matching the observed variance.
    """
    excess = np.sum((demand_estimate - mean) ** 2 - mean)
    r = np.sum(mean ** 2) / excess if excess > 0 else 1000.0
    return float(np.clip(r, 1.0, 1000.0))


def quantile_level(mean, r, q):
    """Smallest number of cases that covers demand on a share q of days."""
    mean = np.asarray(mean, float)
    return nbinom.ppf(q, r, r / (r + mean)).astype(int)


# ---------------------------------------------------------------------------
# The digital twin
# ---------------------------------------------------------------------------
def to_grid(df, column):
    """Days x series table of one column (a series is one store-product)."""
    return df.pivot(index="date", columns=["store_id", "product"], values=column).sort_index()


def current_rule(t, recent_sales):
    """Today's ordering rule: fill to 1.4x the average of the last 7 days of sales."""
    return np.ceil(ORDER_FACTOR * np.mean(recent_sales, axis=0))


def run_twin(plan, demand, leftover0, recent_sales0):
    """Replay days with an ordering policy and the demand that really happened.

    plan            array (days x series) of order-up-to levels, or a function
                    f(day, last 7 days of sales) -> levels, for rules that react to sales
    demand          array (days x series) of what shoppers wanted
    leftover0       cases on the shelf before the first day
    recent_sales0   list of the 7 days of sales before the first day
    """
    days, n = demand.shape
    leftover, recent = leftover0.astype(float).copy(), list(recent_sales0)
    stock, sales = np.zeros((days, n)), np.zeros((days, n))
    for t in range(days):
        level = plan(t, recent) if callable(plan) else plan[t]
        # Order up to the level. We cannot send cases back, so leftover above it stays.
        stock[t] = np.maximum(leftover, np.maximum(level, 1))
        sales[t] = np.minimum(demand[t], stock[t])
        leftover = stock[t] - sales[t]
        recent = recent[1:] + [sales[t]]
    lost = demand - sales
    return {"stock": stock, "sales": sales, "lost": lost, "leftover": stock - sales}


def cost(result, short=SHORT_COST, carry=CARRY_COST):
    return short * result["lost"] + carry * result["leftover"]


def summarize(result, demand, short=SHORT_COST, carry=CARRY_COST):
    """One row of numbers per policy."""
    lost_cost = short * result["lost"].sum()
    carry_cost = carry * result["leftover"].sum()
    return {
        "total_cost": lost_cost + carry_cost,
        "lost_sales_cost": lost_cost,
        "carrying_cost": carry_cost,
        "fill_rate_pct": 100 * (1 - result["lost"].sum() / demand.sum()),
        "stockout_days_pct": 100 * (result["lost"] > 0).mean(),
        "avg_leftover_cases": result["leftover"].mean(),
    }


def tune_buffer(mean, demand, short=SHORT_COST, carry=CARRY_COST, grid=np.arange(0.8, 2.01, 0.05)):
    """Best single multiplier on the average forecast, found by replaying history.

    This is a generous baseline: a planner would rarely get to try 25 buffers on two
    years of history, and this replay uses the true demand.
    """
    zeros = np.zeros(demand.shape[1])
    best = None
    for k in grid:
        result = run_twin(np.ceil(k * mean), demand, zeros, [zeros] * 7)
        total = cost(result, short, carry).sum()
        if best is None or total < best[1]:
            best = (float(k), float(total))
    return best[0]


def tune_trailing_buffer(demand, short=SHORT_COST, carry=CARRY_COST, grid=np.arange(0.8, 2.01, 0.05)):
    """Best multiplier for today's rule (average of the last 7 days), keeping the rule's blind spots."""
    zeros = np.zeros(demand.shape[1])
    first_week = list(demand[:7])  # stand-in for the week before the first day
    best = None
    for k in grid:
        plan = lambda t, recent, k=k: np.ceil(k * np.mean(recent, axis=0))
        total = cost(run_twin(plan, demand, zeros, first_week), short, carry).sum()
        if best is None or total < best[1]:
            best = (float(k), float(total))
    return best[0]


# ---------------------------------------------------------------------------
# A check an evaluator agent would run before a plan reaches a person
# ---------------------------------------------------------------------------
def check_plan(levels, mean, r, leftover, baseline_levels=None, scenarios=2000, stress=1.25,
               min_fill=0.95, min_stress_fill=0.90, seed=0):
    """Replay one day's order-up-to levels against many possible demands.

    Demands come from the forecast's own range, plus a stress case where every
    demand is `stress` times larger (a heat wave the forecast missed).
    """
    rng = np.random.default_rng(seed)
    mean = np.asarray(mean, float)

    def replay(levels_, demand):
        stock = np.maximum(leftover, np.maximum(levels_, 1))
        sales = np.minimum(demand, stock)
        lost, left = demand - sales, stock - sales
        return {
            "fill": 1 - lost.sum() / demand.sum(),
            "cost": (SHORT_COST * lost + CARRY_COST * left).sum(axis=-1).mean(),
        }

    demand = rng.poisson(mean * rng.gamma(r, 1 / r, size=(scenarios, len(mean))))
    base = replay(levels, demand)
    hard = replay(levels, np.ceil(stress * demand))
    report = {"expected_cost": base["cost"], "fill_rate": base["fill"], "stress_fill_rate": hard["fill"]}

    problems = []
    if base["fill"] < min_fill:
        problems.append(f"fill rate {base['fill']:.1%} is below {min_fill:.0%}")
    if hard["fill"] < min_stress_fill:
        problems.append(f"fill rate in a +{stress - 1:.0%} demand surprise is {hard['fill']:.1%}, below {min_stress_fill:.0%}")
    if baseline_levels is not None:
        ref = replay(baseline_levels, demand)
        report["baseline_cost"] = ref["cost"]
        if base["cost"] > ref["cost"]:
            problems.append(f"expected cost ${base['cost']:,.0f} is above the current rule's ${ref['cost']:,.0f}")
    report["verdict"] = "accept" if not problems else "send back"
    report["reasons"] = problems
    return report

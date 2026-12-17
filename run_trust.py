"""Part 6: can we trust it? Two questions, answered with the digital twin.

1. The gate. Run the plan check on every night of the test period, for three kinds of plan.
   Does it let the good plans through, stop the thin ones, and do the checked numbers
   match what happened afterward?
2. The impact. How would we find out, on real stores, that the new way of ordering works?
   A randomized store holdout against a before/after comparison, and which one gets the
   twin's own answer right.

Run: python3 -W ignore run_trust.py     Writes results/part6_gate_audit.csv, part6_impact.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

from replenish import check_plan, cost, critical_ratio, current_rule, quantile_level, run_twin, to_grid
from run_comparison import load
from run_policies import prepare

ROOT = Path(__file__).parent


def todays_levels(ctx, today_sales):
    """What today's rule would order each night, from the sales it has seen so far."""
    history = list(ctx["recent0"]) + list(today_sales)
    return np.array([current_rule(d, history[d:d + 7]) for d in range(len(today_sales))])


def gate_audit(ctx):
    mean, demand, r = ctx["mean_last"], ctx["demand"], ctx["r"]
    today = run_twin(current_rule, demand, ctx["leftover0"], ctx["recent0"])
    baseline = todays_levels(ctx, today["sales"])
    plans = {
        "cost-based range (service level 0.923)": quantile_level(mean, r, critical_ratio()).astype(float),
        "range at service level 0.80": quantile_level(mean, r, 0.80).astype(float),
        "average forecast, no buffer": np.ceil(mean),
    }
    rows = []
    for name, levels in plans.items():
        twin = run_twin(levels, demand, ctx["leftover0"], ctx["recent0"])
        for d in range(len(levels)):
            left = ctx["leftover0"] if d == 0 else twin["leftover"][d - 1]
            rep = check_plan(levels[d], mean[d], r, left, baseline_levels=baseline[d], seed=d)
            rows.append({"plan": name, "day": d, "verdict": rep["verdict"], "reasons": " | ".join(rep["reasons"]),
                         "predicted_fill": rep["fill_rate"],
                         "predicted_stress_fill": rep["stress_fill_rate"],
                         "realized_fill": 1 - twin["lost"][d].sum() / demand[d].sum(),
                         "heat_wave": bool(ctx["heat"][d].mean() > 0.5),
                         "realized_cost": cost({"lost": twin["lost"][d], "leftover": twin["leftover"][d]}).sum(),
                         "todays_rule_cost": cost({"lost": today["lost"][d], "leftover": today["leftover"][d]}).sum()})
    return pd.DataFrame(rows)


def impact(ctx, rng):
    """Cost per demanded case, per store, for today's rule and for the new plan, over the test months."""
    demand = ctx["demand"]
    new = run_twin(quantile_level(ctx["mean_last"], ctx["r"], critical_ratio()).astype(float), demand, ctx["leftover0"], ctx["recent0"])
    old = run_twin(current_rule, demand, ctx["leftover0"], ctx["recent0"])
    cols = to_grid(ctx["test"], "sales").columns  # the same column order the twin's arrays use
    names = sorted(set(c[0] for c in cols))

    def per_store(result, days=slice(None)):
        c = cost(result)[days].sum(axis=0)
        return pd.Series(c, index=cols).groupby(level=0).sum()

    dem_store = pd.Series(demand.sum(axis=0), index=cols).groupby(level=0).sum()
    cost_new, cost_old = per_store(new), per_store(old)
    truth = 1 - cost_new.sum() / cost_old.sum()
    out = [f"truth (new plan vs today's rule, all 20 stores, all test days): {truth:.1%} lower cost"]

    # A randomized store holdout: half the stores get the new plan, half keep today's rule.
    draws = {}
    for k in (10, 4):
        est = []
        for _ in range(2000):
            treat = rng.choice(names, size=k, replace=False)
            control = rng.choice([s for s in names if s not in treat], size=k, replace=False)
            t = cost_new[treat].sum() / dem_store[treat].sum()
            c = cost_old[control].sum() / dem_store[control].sum()
            est.append(1 - t / c)
        est = np.array(est)
        draws[f"{k}_vs_{k}"] = est
        out.append(f"holdout, {k} stores vs {k}: median estimate {np.median(est):.1%}, middle 95% of estimates "
                   f"{np.percentile(est, 2.5):.1%} to {np.percentile(est, 97.5):.1%}; "
                   f"{(est > 0).mean():.1%} of draws show a saving")

    # A before/after comparison: everything switches on one date, compare the weeks before and after.
    dates = ctx["dates"]
    rows = []
    for switch in pd.to_datetime(["2025-07-15", "2025-08-01", "2025-08-15", "2025-09-01", "2025-09-15",
                                  "2025-10-01", "2025-10-15", "2025-11-01"]):
        s = int(np.searchsorted(dates, switch))
        w = 28
        if s - w < 0 or s + w > len(dates):
            continue
        before = cost(old)[s - w:s].sum() / demand[s - w:s].sum()
        after = cost(new)[s:s + w].sum() / demand[s:s + w].sum()
        same_after_old = cost(old)[s:s + w].sum() / demand[s:s + w].sum()
        rows.append({"switch": switch.date(), "before_after_estimate": 1 - after / before,
                     "true_effect_in_those_weeks": 1 - after / same_after_old})
    ba = pd.DataFrame(rows).sort_values("switch")
    out.append("\nbefore/after, 4 weeks either side of a switch date (estimate vs the twin's true effect in the same weeks):")
    out.append(ba.assign(before_after_estimate=ba["before_after_estimate"].map("{:.1%}".format),
                         true_effect_in_those_weeks=ba["true_effect_in_those_weeks"].map("{:.1%}".format)).to_string(index=False))
    return "\n".join(out), ba, draws, truth


def main():
    observed, truth = load()
    ctx = prepare(observed, truth)
    out = ROOT / "results"
    audit = gate_audit(ctx)
    audit.round(4).to_csv(out / "part6_gate_audit.csv", index=False)
    lines = [f"gate audit over {audit['day'].nunique()} nights x 100 store-products"]
    for name, g in audit.groupby("plan", sort=False):
        acc, sent = g[g["verdict"] == "accept"], g[g["verdict"] != "accept"]
        lines.append(f"\n{name}")
        lines.append(f"  accepted {len(acc)} nights, sent back {len(sent)}")
        lines.append(f"  mean predicted fill {g['predicted_fill'].mean():.1%}; mean realized fill {g['realized_fill'].mean():.1%}")
        if len(acc):
            lines.append(f"  accepted nights: realized fill {acc['realized_fill'].mean():.1%}, cost ${acc['realized_cost'].sum():,.0f} "
                         f"vs today's rule ${acc['todays_rule_cost'].sum():,.0f} on the same nights")
        if len(sent):
            lines.append(f"  sent-back nights: realized fill {sent['realized_fill'].mean():.1%}, cost ${sent['realized_cost'].sum():,.0f} "
                         f"vs today's rule ${sent['todays_rule_cost'].sum():,.0f} on the same nights")
        reasons = [x for r_ in sent["reasons"] for x in r_.split(" | ") if x]
        kinds = {"fill rate below 95%": sum("below 95%" in x for x in reasons),
                 "fill rate under a +25% surprise below 90%": sum("surprise" in x for x in reasons),
                 "expected cost above today's rule": sum("expected cost" in x for x in reasons)}
        if reasons:
            lines.append("  reasons given (a night can have several): " + "; ".join(f"{k}: {v}" for k, v in kinds.items()))
        lines.append(f"  correlation of predicted and realized fill across nights: {g['predicted_fill'].corr(g['realized_fill']):.2f}")
        lines.append(f"  nights where realized fill was under 95%: {(g['realized_fill'] < 0.95).sum()} "
                     f"({((g['realized_fill'] < 0.95) & (g['verdict'] == 'accept')).sum()} of them accepted)")
    text, ba, draws, truth_effect = impact(ctx, np.random.default_rng(0))
    pd.DataFrame(draws).round(5).to_csv(out / "part6_holdout_draws.csv", index=False)
    ba.round(5).assign(truth_all_stores=round(truth_effect, 5)).to_csv(out / "part6_before_after.csv", index=False)
    report = "\n".join(lines) + "\n\n" + text
    print(report)
    (out / "part6_trust.txt").write_text(report)


if __name__ == "__main__":
    main()

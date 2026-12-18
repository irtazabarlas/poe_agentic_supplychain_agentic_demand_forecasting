"""Part 5: compare ordering policies in the digital twin.

Trains on dates before 2025-06-01, then replays June to December 2025 with each
policy and the demand that really happened. Writes results/part5_*.csv and
results/part5_check.txt. Run: python3 -W ignore run_policies.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import DemandModel, lasttime_demand
from replenish import (CARRY_COST, SHORT_COST, check_plan, cost, critical_ratio, current_rule,
                       estimate_dispersion, quantile_level, run_twin, summarize, to_grid, tune_buffer,
                       tune_trailing_buffer)
from run_comparison import SPLIT, load

ROOT = Path(__file__).parent
TODAY, RETUNED, A, B, C = ("Today's rule", "Today's rule, buffer re-tuned", "A: average, raw sales",
                           "B: average, corrected", "C: cost-based range")
POLICIES = [TODAY, RETUNED, A, B, C]


def forecast_grid(model, rows):
    frame = rows[["date", "store_id", "product"]].copy()
    frame["mean"] = model.predict(rows).to_numpy()
    return to_grid(frame, "mean").to_numpy()


def demand_grid(rows, truth):
    frame = rows[["date", "store_id", "product"]].copy()
    frame["demand"] = truth.loc[rows.index, "demand"].to_numpy()
    return to_grid(frame, "demand").to_numpy()


def prepare(observed, truth):
    """Everything the policies need: forecasts, demand, and the state when testing starts."""
    train_mask = observed["date"] < SPLIT
    train, test = observed[train_mask], observed[~train_mask]
    sales_model = DemandModel("sales").fit(train)
    last_model = DemandModel("lasttime").fit(train)

    # How jumpy demand is around the forecast, from the training months only.
    corrected = lasttime_demand(train["sales"].to_numpy(float), train["sold_out"].to_numpy(bool),
                                train["sellout_hour"].to_numpy(float))
    r = estimate_dispersion(corrected, last_model.predict(train).to_numpy())

    last_day = train[train["date"] == train["date"].max()]
    last_days = train[train["date"] >= train["date"].max() - pd.Timedelta(days=6)]
    sales_hist = to_grid(last_days, "sales").to_numpy()
    leftover = to_grid(last_day.assign(left=last_day["stock_start"] - last_day["sales"]), "left").to_numpy()[0]
    heat = to_grid(test.assign(h=truth.loc[test.index, "heat_wave"].to_numpy()), "h").to_numpy()
    dates = to_grid(test, "sales").index
    return {
        "train": train, "test": test, "r": r, "dates": dates,
        "mean_sales_train": forecast_grid(sales_model, train), "mean_last_train": forecast_grid(last_model, train),
        "mean_sales": forecast_grid(sales_model, test), "mean_last": forecast_grid(last_model, test),
        "demand_train": demand_grid(train, truth), "demand": demand_grid(test, truth),
        "observed_sales": to_grid(test, "sales").to_numpy(), "observed_stock": to_grid(test, "stock_start").to_numpy(),
        "leftover0": leftover, "recent0": list(sales_hist),
        "weekend": np.asarray(dates.dayofweek >= 5)[:, None] & np.ones(heat.shape, bool),
        "heat": heat.astype(bool),
    }


def policies(ctx, short=SHORT_COST, carry=CARRY_COST):
    """Order-up-to levels for each policy (a function for today's rule, arrays for the rest)."""
    k_a = tune_buffer(ctx["mean_sales_train"], ctx["demand_train"], short, carry)
    k_b = tune_buffer(ctx["mean_last_train"], ctx["demand_train"], short, carry)
    k_t = tune_trailing_buffer(ctx["demand_train"], short, carry)
    q = critical_ratio(short, carry)
    return {
        TODAY: current_rule,
        RETUNED: lambda t, recent: np.ceil(k_t * np.mean(recent, axis=0)),
        A: np.ceil(k_a * ctx["mean_sales"]),
        B: np.ceil(k_b * ctx["mean_last"]),
        C: quantile_level(ctx["mean_last"], ctx["r"], q),
    }, {"buffer_today": k_t, "buffer_A": k_a, "buffer_B": k_b, "quantile_C": q}


def replay(ctx, plans, short=SHORT_COST, carry=CARRY_COST):
    return {name: run_twin(plan, ctx["demand"], ctx["leftover0"], ctx["recent0"]) for name, plan in plans.items()}


def compare(ctx, short=SHORT_COST, carry=CARRY_COST):
    plans, knobs = policies(ctx, short, carry)
    results = replay(ctx, plans)
    table = pd.DataFrame({name: summarize(res, ctx["demand"], short, carry) for name, res in results.items()}).T
    return table, results, plans, knobs


def main():
    observed, truth = load()
    ctx = prepare(observed, truth)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    log = []

    def say(text=""):
        print(text)
        log.append(text)

    days, series = ctx["demand"].shape
    say(f"test days {days}, series {series}; estimated dispersion r = {ctx['r']:.1f} (planted: 25)")

    # 1. Does the twin reproduce history? Replay today's rule and compare with the real test months.
    twin = run_twin(current_rule, ctx["demand"], ctx["leftover0"], ctx["recent0"])
    say(f"twin vs history, today's rule: stock matches on {100 * np.mean(twin['stock'] == ctx['observed_stock']):.2f}% "
        f"of store-product-days, sales on {100 * np.mean(twin['sales'] == ctx['observed_sales']):.2f}%")

    # 2. The main comparison.
    table, results, plans, knobs = compare(ctx)
    say(f"\ncosts: ${SHORT_COST:.2f} per lost case, ${CARRY_COST:.2f} per case left at close; "
        f"critical ratio {critical_ratio():.3f}; buffers tuned on training months: today's rule "
        f"x{knobs['buffer_today']:.2f} (was x1.40), A x{knobs['buffer_A']:.2f}, B x{knobs['buffer_B']:.2f}")
    say(table.round(1).to_string())
    table.round(2).to_csv(out / "part5_policies.csv")

    # 3. Where the money goes: weekends, weekdays, heat waves.
    rows = []
    for name, res in results.items():
        c = cost(res)
        for label, mask in {"weekend": ctx["weekend"], "weekday": ~ctx["weekend"],
                            "heat wave": ctx["heat"], "other": ~ctx["heat"]}.items():
            rows.append({"policy": name, "days": label, "cost_per_store_product_day": c[mask].mean(),
                         "lost_pct_of_demand": 100 * res["lost"][mask].sum() / ctx["demand"][mask].sum()})
    by_day = pd.DataFrame(rows)
    say("\ncost per store-product-day, and lost demand, by type of day")
    say(by_day.pivot(index="policy", columns="days", values="cost_per_store_product_day").round(2).to_string())
    say(by_day.pivot(index="policy", columns="days", values="lost_pct_of_demand").round(1).to_string())
    by_day.round(3).to_csv(out / "part5_by_day_type.csv", index=False)

    # 4. Does the answer depend on the costs? Re-tune everything for other cost settings.
    rows = []
    for short, carry in [(6.0, 0.5), (3.0, 1.0), (12.0, 0.25)]:
        t, _, _, k = compare(ctx, short, carry)
        for name in POLICIES:
            rows.append({"short": short, "carry": carry, "critical_ratio": critical_ratio(short, carry),
                         "policy": name, "total_cost": t.loc[name, "total_cost"],
                         "fill_rate_pct": t.loc[name, "fill_rate_pct"],
                         "avg_leftover_cases": t.loc[name, "avg_leftover_cases"]})
    sens = pd.DataFrame(rows)
    say("\ntotal cost when the costs change (everything re-tuned)")
    say(sens.pivot(index="policy", columns=["short", "carry"], values="total_cost").round(0).to_string())
    sens.round(2).to_csv(out / "part5_costs.csv", index=False)

    # 5. Is the cost-based quantile about right? Sweep it.
    sweep = []
    for q in [0.80, 0.85, 0.90, critical_ratio(), 0.95, 0.97, 0.99]:
        res = run_twin(quantile_level(ctx["mean_last"], ctx["r"], q), ctx["demand"], ctx["leftover0"], ctx["recent0"])
        sweep.append({"quantile": q, "total_cost": cost(res).sum()})
    sweep = pd.DataFrame(sweep)
    say("\nplan C at other quantiles")
    say(sweep.assign(quantile=sweep["quantile"].round(3), total_cost=sweep["total_cost"].round(0)).to_string(index=False))

    # 6. The evaluator's check on one hard day: a hot Saturday, all 100 store-products.
    day = int(np.flatnonzero(ctx["heat"].all(axis=1) & (ctx["dates"].dayofweek == 5))[0])
    prev = day - 1
    say(f"\nplan check for {ctx['dates'][day].date()} (heat-wave Saturday)")
    week = [results[TODAY]["sales"][day - 7 + i] for i in range(7)]
    today_levels = np.asarray(current_rule(day, week), float)
    candidates = {
        "order the average forecast, no buffer": np.ceil(ctx["mean_last"][day]),
        A: plans[A][day],
        C: plans[C][day],
    }
    for name, levels in candidates.items():
        # Each plan starts from the shelf its own policy left the night before (A and C), or from
        # today's rule's shelf for the no-buffer plan.
        leftover = results[name if name in results else A]["leftover"][prev]
        rep = check_plan(np.asarray(levels, float), ctx["mean_last"][day], ctx["r"], leftover, baseline_levels=today_levels)
        say(f"  {name}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rep.items()}))
    (out / "part5_check.txt").write_text("\n".join(log[-4:]))

    (out / "part5_run.txt").write_text("\n".join(log))


def across_seeds(seeds=(1, 2, 3, 4, 5)):
    from generate_data import generate

    rows = []
    for seed in seeds:
        observed, truth = generate(seed)
        table, *_ = compare(prepare(observed, truth))
        for name in POLICIES:
            rows.append({"seed": seed, "policy": name, **table.loc[name].to_dict()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
    seeds = across_seeds()
    wide = seeds.pivot(index="seed", columns="policy", values="total_cost")[POLICIES]
    print("\ntotal cost on five fresh datasets")
    print(wide.round(0).to_string())
    for label, base, new in [("A vs today's rule", TODAY, A), ("re-tuned today's rule vs today's rule", TODAY, RETUNED),
                             ("A vs re-tuned today's rule", RETUNED, A), ("B vs A", A, B), ("C vs B", B, C),
                             ("C vs today's rule", TODAY, C)]:
        print(f"cost saved, {label} (%):", (100 * (1 - wide[new] / wide[base])).round(1).tolist())
    seeds.round(2).to_csv(ROOT / "results" / "part5_seeds.csv", index=False)

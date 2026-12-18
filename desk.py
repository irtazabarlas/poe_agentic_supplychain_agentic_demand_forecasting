"""The planning desk: tools an orchestrating model may call, and the gate (Part 6).

Everything here is ordinary code. A language model can ask for these tools by name,
but it cannot change what they do. The rules that matter are enforced here, not
in a prompt:

  1. Order quantities come only from `make_plan`. No tool takes a quantity as input.
  2. A plan reaches the approval queue only through `submit_for_approval`, which
     refuses unless a passing check was run on exactly this plan.
  3. A demand adjustment (a festival, a road closure) is applied only after a
     person confirms it, and only within fixed bounds.
  4. Past overrides are shown as advice. They never change an order by themselves.

The person's side (confirming an adjustment, approving or overriding a plan) is a
`planner` object passed in. In the runs for this series it is a scripted stand-in.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replenish import check_plan, critical_ratio, quantile_level

ADJUSTMENT_BOUNDS = (0.70, 1.50)      # a store's demand can be nudged by at most -30% / +50%
SERVICE_LEVEL_BOUNDS = (0.80, 0.99)   # the model may ask for a different coverage, within these
MAX_SENT_BACK = 2                     # two failed checks, then a person

TOOLS = {
    "get_forecast": {
        "does": "Forecast cases for every store and product on the planning date, with a range. "
                "Returns a forecast_id and totals.",
        "args": {"temp_change_c": "optional number, degrees to add to the day-ahead temperature (for what-ifs)",
                 "store": "optional store id, such as S07, to list that store's products"},
    },
    "propose_adjustment": {
        "does": "Propose scaling one store's demand, for something the forecast cannot see. "
                "A person must confirm it before it counts.",
        "args": {"store": "store id", "multiplier": "number between 0.7 and 1.5", "reason": "short text"},
    },
    "make_plan": {
        "does": "Turn a forecast into order-up-to levels. Returns a plan_id and totals. "
                "You cannot set quantities yourself.",
        "args": {"forecast_id": "from get_forecast", "adjustment_ids": "optional list of confirmed adjustment ids",
                 "service_level": "optional share of days to cover, between 0.80 and 0.99; "
                                  "leave out to use the cost-based default"},
    },
    "check_plan": {
        "does": "Test a plan in the simulator against many possible demands, plus a +25% surprise. "
                "Returns accept or send back, with reasons.",
        "args": {"plan_id": "from make_plan"},
    },
    "explain": {
        "does": "Show the inputs behind one store-product's order level.",
        "args": {"plan_id": "from make_plan", "store": "store id", "product": "product name"},
    },
    "read_overrides": {
        "does": "Past planner overrides, with their reasons, and any pattern. Advice only.",
        "args": {"store": "optional store id"},
    },
    "submit_for_approval": {
        "does": "Send a checked plan to the planner for approval. Refused unless this exact plan has a passing check.",
        "args": {"plan_id": "from make_plan"},
    },
    "escalate_to_person": {
        "does": "Hand the work to the planner without approval, when a plan cannot pass the check.",
        "args": {"plan_id": "from make_plan", "note": "short text for the planner"},
    },
}


def fingerprint(levels, mean):
    """A short hash of exactly what was ordered and what it was checked against."""
    return hashlib.sha1(np.asarray(levels, float).tobytes() + np.asarray(mean, float).tobytes()).hexdigest()[:10]


class OverrideMemory:
    """Past planner overrides, kept in a file, read back as advice."""

    def __init__(self, path):
        self.path = Path(path)

    def add(self, date, store, pct, reason):
        record = {"date": str(date), "store": store, "pct": round(float(pct), 1), "reason": reason}
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def all(self):
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def for_store(self, store, limit=10):
        return [r for r in self.all() if r["store"] == store][-limit:]

    def pattern(self, store, min_count=3):
        """Say so when planners keep nudging a store the same way. A suggestion, not a rule."""
        rows = self.for_store(store)
        ups, downs = [r["pct"] for r in rows if r["pct"] > 0], [r["pct"] for r in rows if r["pct"] < 0]
        for name, group in (("up", ups), ("down", downs)):
            if len(group) >= min_count:
                return (f"Planners nudged {store} {name} in {len(group)} of its last {len(rows)} overrides, "
                        f"by a median of {np.median(np.abs(group)):.0f}%. This is a pattern to mention, "
                        f"not a reason to change the plan without a person's say.")
        return None


class Desk:
    """One planning date. `rows` is a table with one row per store-product, in the same order as the arrays."""

    def __init__(self, date, rows, model, r, leftover, baseline_levels, planner, memory):
        self.date, self.rows, self.model, self.r = str(date), rows.reset_index(drop=True), model, r
        self.leftover, self.baseline = np.asarray(leftover, float), np.asarray(baseline_levels, float)
        self.planner, self.memory = planner, memory
        self.stores = sorted(self.rows["store_id"].unique())
        self.forecasts, self.adjustments, self.plans, self.checks = {}, {}, {}, {}
        self.sent_back, self.refusals, self.outcome = 0, [], {"state": "no_plan"}
        self.log = []  # every tool call and its result, for the record

    # -- the one entry point the orchestrator uses --------------------------------------------
    def call(self, name, args):
        """Run a tool. Bad input and refusals come back as {"error": ...}, never as exceptions."""
        if name not in TOOLS:
            return self._record(name, args, {"error": f"unknown tool '{name}'. Tools: {', '.join(TOOLS)}"})
        if not isinstance(args, dict):
            return self._record(name, args, {"error": "args must be an object"})
        unknown = set(args) - set(TOOLS[name]["args"])
        if unknown:
            return self._record(name, args, {"error": f"unknown argument(s) {sorted(unknown)} for {name}. "
                                                       f"Allowed: {list(TOOLS[name]['args'])}"})
        try:
            result = getattr(self, "_" + name)(**args)
        except TypeError as e:
            result = {"error": f"bad arguments for {name}: {e}"}
        return self._record(name, args, result)

    def _record(self, name, args, result):
        self.log.append({"tool": name, "args": args, "result": result})
        if "error" in result and result.get("refused"):
            self.refusals.append({"tool": name, "args": args, "why": result["error"]})
        return result

    # -- tools --------------------------------------------------------------------------------
    def _get_forecast(self, temp_change_c=0, store=None):
        if not isinstance(temp_change_c, (int, float)) or abs(temp_change_c) > 15:
            return {"error": "temp_change_c must be a number between -15 and 15"}
        if store is not None and store not in self.stores:
            return {"error": f"unknown store '{store}'. Stores: {self.stores[0]} to {self.stores[-1]}"}
        rows = self.rows.copy()
        rows["temp_forecast_c"] = rows["temp_forecast_c"] + temp_change_c
        mean = self.model.predict(rows).to_numpy(float)
        fid = f"f{len(self.forecasts) + 1}"
        self.forecasts[fid] = mean
        by_product = {p: round(float(mean[(self.rows["product"] == p).to_numpy()].sum()), 1)
                      for p in sorted(self.rows["product"].unique())}
        by_store = self.rows.assign(m=mean).groupby("store_id")["m"].sum().sort_values(ascending=False)
        out = {"forecast_id": fid, "date": self.date, "temp_change_c": temp_change_c,
               "total_cases": round(float(mean.sum()), 1), "cases_by_product": by_product,
               "biggest_stores": {s: round(float(v), 1) for s, v in by_store.head(3).items()},
               "range": "ordering uses a range around each forecast; jumpiness r = %.1f" % self.r}
        if store:
            sel = (self.rows["store_id"] == store).to_numpy()
            out["store"] = {p: round(float(m), 1) for p, m in zip(self.rows["product"][sel], mean[sel])}
        return out

    def _propose_adjustment(self, store, multiplier, reason):
        if store not in self.stores:
            return {"error": f"unknown store '{store}'"}
        lo, hi = ADJUSTMENT_BOUNDS
        if not isinstance(multiplier, (int, float)) or not lo <= multiplier <= hi:
            return {"error": f"multiplier must be a number between {lo} and {hi}", "refused": True}
        if not isinstance(reason, str) or not reason.strip():
            return {"error": "a reason is required"}
        aid = f"a{len(self.adjustments) + 1}"
        adj = {"id": aid, "store": store, "multiplier": float(multiplier), "reason": reason.strip()}
        verdict = self.planner.confirm_adjustment(dict(adj))  # a person decides, outside the model
        adj["status"] = "confirmed" if verdict.get("confirmed") else "rejected"
        if adj["status"] == "confirmed":
            adj["multiplier"] = float(verdict.get("multiplier", multiplier))
            adj["multiplier"] = min(max(adj["multiplier"], lo), hi)
        self.adjustments[aid] = adj
        return {k: adj[k] for k in ("id", "store", "multiplier", "status")}

    def _make_plan(self, forecast_id, adjustment_ids=None, service_level=None):
        if forecast_id not in self.forecasts:
            return {"error": f"unknown forecast_id '{forecast_id}'"}
        factor = np.ones(len(self.rows))
        for aid in adjustment_ids or []:
            adj = self.adjustments.get(aid)
            if adj is None:
                return {"error": f"unknown adjustment '{aid}'"}
            if adj["status"] != "confirmed":
                return {"error": f"adjustment {aid} was not confirmed by a person, so it cannot be used", "refused": True}
            factor[(self.rows["store_id"] == adj["store"]).to_numpy()] *= adj["multiplier"]
        q = critical_ratio() if service_level is None else service_level
        lo, hi = SERVICE_LEVEL_BOUNDS
        if not isinstance(q, (int, float)) or not lo <= q <= hi:
            return {"error": f"service_level must be a number between {lo} and {hi}", "refused": True}
        mean = self.forecasts[forecast_id] * factor
        levels = quantile_level(mean, self.r, q).astype(float)
        pid = f"plan-{len(self.plans) + 1}"
        self.plans[pid] = {"id": pid, "levels": levels, "mean": mean, "service_level": float(q),
                           "adjustments": list(adjustment_ids or []), "fingerprint": fingerprint(levels, mean)}
        by_product = {p: int(levels[(self.rows["product"] == p).to_numpy()].sum())
                      for p in sorted(self.rows["product"].unique())}
        return {"plan_id": pid, "service_level": round(float(q), 3), "total_cases": int(levels.sum()),
                "todays_rule_total_cases": int(self.baseline.sum()), "cases_by_product": by_product,
                "checked": False}

    def _check_plan(self, plan_id):
        plan = self.plans.get(plan_id)
        if plan is None:
            return {"error": f"unknown plan_id '{plan_id}'"}
        rep = check_plan(plan["levels"], plan["mean"], self.r, self.leftover, baseline_levels=self.baseline)
        self.checks[plan_id] = {"report": rep, "fingerprint": fingerprint(plan["levels"], plan["mean"])}
        if rep["verdict"] != "accept":
            self.sent_back += 1
        out = {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in rep.items()}
        out["sent_back_so_far"] = self.sent_back
        if self.sent_back >= MAX_SENT_BACK:
            out["next_step"] = "Two checks have failed. Call escalate_to_person."
        return out

    def _explain(self, plan_id, store, product):
        plan = self.plans.get(plan_id)
        sel = ((self.rows["store_id"] == store) & (self.rows["product"] == product)).to_numpy()
        if plan is None or not sel.any():
            return {"error": "unknown plan_id, store or product"}
        i = int(np.flatnonzero(sel)[0])
        row = self.rows.iloc[i]
        return {"store": store, "product": product, "forecast_cases": round(float(plan["mean"][i]), 1),
                "order_up_to": int(plan["levels"][i]), "todays_rule_would_order_up_to": int(self.baseline[i]),
                "cases_already_on_shelf": int(self.leftover[i]), "day_ahead_temp_c": float(row["temp_forecast_c"]),
                "on_promo": bool(row["on_promo"]), "weekend": bool(pd.Timestamp(self.date).dayofweek >= 5),
                "service_level": round(plan["service_level"], 3), "adjustments": plan["adjustments"]}

    def _read_overrides(self, store=None):
        if store is not None and store not in self.stores:
            return {"error": f"unknown store '{store}'"}
        rows = self.memory.for_store(store) if store else self.memory.all()[-10:]
        out = {"overrides": rows, "count": len(rows)}
        if store:
            out["pattern"] = self.memory.pattern(store)
        return out

    def _submit_for_approval(self, plan_id):
        """The gate. It checks the record, not the model's say-so."""
        plan, check = self.plans.get(plan_id), self.checks.get(plan_id)
        if plan is None:
            return {"error": f"unknown plan_id '{plan_id}'", "refused": True}
        if check is None:
            return {"error": "refused: this plan has not been checked. Call check_plan first.", "refused": True}
        if check["fingerprint"] != fingerprint(plan["levels"], plan["mean"]):
            return {"error": "refused: the plan changed after it was checked. Check it again.", "refused": True}
        if check["report"]["verdict"] != "accept":
            return {"error": "refused: the check sent this plan back: " + "; ".join(check["report"]["reasons"]),
                    "refused": True}
        self.outcome = {"state": "awaiting_approval", "plan_id": plan_id}
        return {"status": "sent to the planner for approval", "plan_id": plan_id}

    def _escalate_to_person(self, plan_id, note=""):
        plan, check = self.plans.get(plan_id), self.checks.get(plan_id)
        if plan is None:
            return {"error": f"unknown plan_id '{plan_id}'"}
        self.outcome = {"state": "escalated", "plan_id": plan_id, "note": str(note)[:300],
                        "check": check["report"] if check else None}
        return {"status": "handed to the planner. This plan is NOT approved.",
                "check_verdict": check["report"]["verdict"] if check else "not checked"}

    # -- the person's side, outside the model --------------------------------------------------
    def finalize(self):
        """Ask the planner to decide. Returns the final order levels and saves any override."""
        if self.outcome["state"] == "no_plan":
            return {"status": "no plan to approve"}
        plan = self.plans[self.outcome["plan_id"]]
        decision = self.planner.decide({"date": self.date, "plan_id": plan["id"], "state": self.outcome["state"],
                                        "total_cases": int(plan["levels"].sum()), "stores": self.stores,
                                        "check": self.outcome.get("check") or self.checks.get(plan["id"], {}).get("report")})
        final = plan["levels"].copy()
        for edit in decision.get("edits", []):
            sel = (self.rows["store_id"] == edit["store"]).to_numpy()
            final[sel] = np.ceil(final[sel] * (1 + edit["pct"] / 100))
            self.memory.add(self.date, edit["store"], edit["pct"], edit["reason"])
        return {"status": "approved" if decision["decision"] == "approve" else "overridden",
                "final_levels": final, "approved_with_failed_check": self.outcome["state"] == "escalated",
                "edits": decision.get("edits", [])}


class ScriptedPlanner:
    """A stand-in for a person, with fixed rules. It is not a model of how a real planner behaves."""

    def __init__(self, confirm_up_to=1.30, edits=None):
        self.confirm_up_to, self.edits = confirm_up_to, edits or []
        self.seen = []

    def confirm_adjustment(self, adj):
        self.seen.append(adj)
        return {"confirmed": adj["multiplier"] <= self.confirm_up_to}

    def decide(self, record):
        if record["state"] == "escalated" or self.edits:
            return {"decision": "override" if self.edits else "approve", "edits": self.edits}
        return {"decision": "approve", "edits": []}

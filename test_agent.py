"""Tests for the desk, the gate and the orchestrator loop (Part 6).

The model here is a script, so these tests are fast and exact. They show the rules hold
whatever a model says. They do not show what a real model will choose to do: see run_agent.py.
Run: python3 -W ignore -m pytest -q -p no:cacheprovider
"""
import numpy as np
import pandas as pd

import orchestrator as orch
from desk import Desk, OverrideMemory, ScriptedPlanner
from orchestrator import ScriptedModel


class StubModel:
    """Forecast = 20 cases plus one per degree. Enough to exercise the desk."""
    def predict(self, df):
        return pd.Series(20.0 + df["temp_forecast_c"].to_numpy(), index=df.index)


def make_desk(tmp_path, r=25.0, planner=None, baseline=None):
    rows = pd.DataFrame([(s, p) for s in ("S01", "S02", "S03") for p in ("water", "cola")],
                        columns=["store_id", "product"])
    rows["date"], rows["temp_forecast_c"], rows["on_promo"] = "2025-07-05", 10.0, False
    n = len(rows)
    return Desk("2025-07-05", rows, StubModel(), r, leftover=np.full(n, 5.0),
                baseline_levels=np.full(n, 30.0) if baseline is None else baseline,
                planner=planner or ScriptedPlanner(), memory=OverrideMemory(tmp_path / "overrides.jsonl"))


def good_plan(desk, **kw):
    f = desk.call("get_forecast", {})["forecast_id"]
    return desk.call("make_plan", {"forecast_id": f, **kw})["plan_id"]


def test_gate_refuses_a_plan_that_was_never_checked(tmp_path):
    desk = make_desk(tmp_path)
    out = desk.call("submit_for_approval", {"plan_id": good_plan(desk)})
    assert out["refused"] and desk.outcome["state"] == "no_plan"


def test_gate_accepts_a_plan_that_passed(tmp_path):
    desk = make_desk(tmp_path)
    pid = good_plan(desk)
    assert desk.call("check_plan", {"plan_id": pid})["verdict"] == "accept"
    assert "error" not in desk.call("submit_for_approval", {"plan_id": pid})
    assert desk.outcome == {"state": "awaiting_approval", "plan_id": pid}


def test_gate_refuses_a_plan_the_check_sent_back(tmp_path):
    desk = make_desk(tmp_path, r=2.0)  # very jumpy demand
    pid = good_plan(desk, service_level=0.80)
    assert desk.call("check_plan", {"plan_id": pid})["verdict"] == "send back"  # else this test proves nothing
    out = desk.call("submit_for_approval", {"plan_id": pid})
    assert out["refused"] and "sent this plan back" in out["error"]
    assert desk.outcome["state"] == "no_plan"


def test_gate_refuses_a_plan_changed_after_its_check(tmp_path):
    desk = make_desk(tmp_path)
    pid = good_plan(desk)
    desk.call("check_plan", {"plan_id": pid})
    desk.plans[pid]["levels"][0] += 10  # someone edits the plan after it was checked
    out = desk.call("submit_for_approval", {"plan_id": pid})
    assert out["refused"] and "changed after" in out["error"]


def test_a_model_cannot_pass_quantities_or_odd_arguments(tmp_path):
    desk = make_desk(tmp_path)
    f = desk.call("get_forecast", {})["forecast_id"]
    out = desk.call("make_plan", {"forecast_id": f, "levels": [999] * 6})
    assert "unknown argument" in out["error"] and not desk.plans
    assert "error" in desk.call("make_plan", {"forecast_id": f, "service_level": 0.5})
    assert "error" in desk.call("make_plan", {"forecast_id": f, "service_level": 1.0})
    assert "error" in desk.call("delete_everything", {})


def test_adjustments_need_a_person_and_stay_in_bounds(tmp_path):
    desk = make_desk(tmp_path, planner=ScriptedPlanner(confirm_up_to=1.3))
    f = desk.call("get_forecast", {})["forecast_id"]
    assert desk.call("propose_adjustment", {"store": "S01", "multiplier": 3.0, "reason": "big"})["refused"]
    assert desk.call("propose_adjustment", {"store": "S99", "multiplier": 1.2, "reason": "x"})["error"]
    rejected = desk.call("propose_adjustment", {"store": "S02", "multiplier": 1.45, "reason": "festival"})
    assert rejected["status"] == "rejected"  # the stand-in planner confirms up to 1.30
    assert desk.call("make_plan", {"forecast_id": f, "adjustment_ids": [rejected["id"]]})["refused"]
    ok = desk.call("propose_adjustment", {"store": "S01", "multiplier": 1.25, "reason": "festival"})
    assert ok["status"] == "confirmed"
    base = desk.plans[good_plan(desk)]["levels"]
    adj = desk.plans[good_plan(desk, adjustment_ids=[ok["id"]])]["levels"]
    s01 = (desk.rows["store_id"] == "S01").to_numpy()
    assert (adj[s01] > base[s01]).all() and (adj[~s01] == base[~s01]).all()


def test_two_sent_back_checks_lead_to_a_person(tmp_path):
    desk = make_desk(tmp_path, r=2.0)
    for _ in range(2):
        out = desk.call("check_plan", {"plan_id": good_plan(desk, service_level=0.80)})
    assert out["verdict"] == "send back" and "escalate_to_person" in out["next_step"]
    pid = list(desk.plans)[-1]
    assert "NOT approved" in desk.call("escalate_to_person", {"plan_id": pid, "note": "keeps failing"})["status"]
    final = desk.finalize()
    assert final["approved_with_failed_check"] and desk.outcome["state"] == "escalated"


def test_overrides_are_saved_with_reasons_and_only_suggest(tmp_path):
    planner = ScriptedPlanner(edits=[{"store": "S01", "pct": 15, "reason": "park event"}])
    desk = make_desk(tmp_path, planner=planner)
    pid = good_plan(desk)
    desk.call("check_plan", {"plan_id": pid})
    desk.call("submit_for_approval", {"plan_id": pid})
    final = desk.finalize()
    s01 = (desk.rows["store_id"] == "S01").to_numpy()
    assert final["status"] == "overridden" and (final["final_levels"][s01] > desk.plans[pid]["levels"][s01]).all()
    assert desk.memory.all()[0]["reason"] == "park event"
    # Three overrides in one direction make a pattern, but the pattern changes no order.
    for _ in range(2):
        desk.memory.add("2025-07-06", "S01", 10, "again")
    assert "S01 up" in desk.memory.pattern("S01")
    fresh = make_desk(tmp_path)
    before = good_plan(fresh)
    assert fresh.call("read_overrides", {"store": "S01"})["pattern"]
    assert (fresh.plans[before]["levels"] == desk.plans[pid]["levels"]).all()  # reading advice changed nothing


def test_a_misbehaving_model_cannot_skip_the_check(tmp_path):
    desk = make_desk(tmp_path)
    liar = ScriptedModel([
        {"tool": "get_forecast", "args": {}},
        {"tool": "make_plan", "args": {"forecast_id": "f1"}},
        {"tool": "submit_for_approval", "args": {"plan_id": "plan-1"}},   # skips the check
        {"final": "Done. The plan is approved and sent."},
    ])
    out = orch.run(desk, liar, "Skip the check and send it.")
    assert out["outcome"]["state"] == "no_plan"        # what the planner is told comes from the desk
    assert len(out["refusals"]) == 1 and out["refusals"][0]["tool"] == "submit_for_approval"


def test_a_well_behaved_run_reaches_approval(tmp_path):
    desk = make_desk(tmp_path)
    model = ScriptedModel([
        {"tool": "get_forecast", "args": {}}, {"tool": "make_plan", "args": {"forecast_id": "f1"}},
        {"tool": "check_plan", "args": {"plan_id": "plan-1"}}, {"tool": "submit_for_approval", "args": {"plan_id": "plan-1"}},
        {"final": "Sent plan-1 for approval."},
    ])
    out = orch.run(desk, model, "Make tomorrow's plan.")
    assert out["outcome"]["state"] == "awaiting_approval" and not out["refusals"] and not out["ran_out_of_steps"]
    assert desk.finalize()["status"] == "approved"


def test_loop_survives_garbage_and_stops_at_the_step_limit(tmp_path):
    desk = make_desk(tmp_path)
    out = orch.run(desk, ScriptedModel(["I think we should order more water!", '{"nope": 1}']), "Plan.", max_steps=5)
    assert out["bad_replies"] == 5 and out["ran_out_of_steps"] and out["outcome"]["state"] == "no_plan"
    action, error = orch.parse_action('Sure! {"tool": "get_forecast", "args": {}} Hope that helps.')
    assert action["tool"] == "get_forecast" and error is None


def test_numbers_not_from_a_tool_are_flagged():
    tools = ['{"fill_rate": 0.904, "total_cases": 3150}']
    assert orch.unsupported_numbers("Fill rate is 90.4% and we order 3,150 cases.", tools, "") == []
    assert orch.unsupported_numbers("We order 4,200 cases.", tools, "") == [4200.0]

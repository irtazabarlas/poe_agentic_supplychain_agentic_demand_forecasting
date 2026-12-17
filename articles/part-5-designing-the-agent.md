# Designing the agent

*Part 5 of 6. AI and agentic design patterns in the supply chain: the options, the choice, the architecture and the rules that live in code.*

## TL;DR

- Before building the agent, I list five ways to structure an agent system and choose one by three tests taken from the problem.
- Only one of the five passes all three: an orchestrator that hands work to workers, with a gate in code. It is a judgment, not a measurement, and I say what would change my mind.
- In the final design, a language model calls eight tools. Ordinary code does every number, and a gate refuses to send a plan unless that exact plan passed its check.
- The rules that matter are written twice: in the prompt, which a model can ignore, and in code, which it cannot. Only the code counts.
- I tested the rules without any model: twelve tests, a scripted model that lies, and the removal of five gate conditions one at a time. All five removals were caught.
- No real model is connected in this part. Part 6 does that.

## Where we are

Parts 3 and 4 built the workers: a forecast with a range, a rule that turns it into an order, a digital twin, and a check. This part decides how an agent should use them, and builds the code around the model.

The first half is design reasoning. The second half is code and tests. I keep them apart on purpose.

## Choosing an architecture

### What the system has to do

Every night, for each of 100 store-product pairs, somebody has to decide how many cases go on tomorrow's truck. Behind that sit a few jobs:

- Forecast demand, with a range.
- Turn the forecast into an order, given what a lost sale costs and what a leftover case costs.
- Test the order before it goes anywhere.
- Take requests that vary: "what if it is 5 degrees hotter," "why did you cut store 12," "there is a street festival near store 12 on Saturday."
- Ask a person to approve, and record why they overrode.

Look at that list. The first three are arithmetic. They have right answers, and I want them exact and repeatable. The last two are judgment and conversation, and they vary from day to day. My working view since Part 1 is that models and optimizers do the arithmetic, and agents handle the rest.

### Five ways to build it

**One agent with tools.** A single language model gets a set of tools and decides what to call and in what order. This is the simplest to build and the most flexible. It is also the least predictable: two runs on the same request can take different paths.

**A fixed workflow.** Ordinary code runs the steps in a set order: forecast, order, check, report. A language model may help inside a step, for example to write the explanation. This is the most predictable, cheapest and easiest to debug. It has one path, so a request that needs a different path does not fit.

**A router with specialists.** A classifier reads the request and sends it to one specialist, such as a forecasting agent or an explanation agent. It handles different kinds of request. Each request goes to one specialist, though, and a what-if question needs the forecast, the order, the check and an explanation together.

**An orchestrator with workers.** A lead model reads the request, splits it into steps, hands each step to a worker, and assembles the result. The workers can be plain tools. This handles requests whose steps differ. It costs more than a fixed workflow, and the lead model chooses the path, so it needs guard rails.

**Peer agents.** Agents for the stores, the depot and the plant negotiate with each other in conversation. This looks like the real organization. The numbers end up settled in talk, which is the one place I do not want them settled.

![Five cards: one agent with tools, fixed workflow, router and specialists, orchestrator and workers, peer agents, each with a short description and a verdict](images/part5-five-options.png)

### Three tests

I wrote the tests from what the problem needs, not from the options. They are pass or fail, so there are no weights to adjust until the answer I wanted comes out.

1. **Exact numbers.** No quantity that ends up in an order is produced by a language model. Every number comes from a tool I can test.
2. **A check no one can skip.** Every plan is tested in the simulator before a person sees it. "No one can skip it" means the check is enforced by code outside the model. A prompt that says "always run the check" does not count, because a model can ignore it.
3. **Room for varied requests.** The system handles requests whose steps differ, without me writing a new pipeline for each.

### How each option does

```
                             exact    check no     varied
                            numbers   one can skip requests   result
One agent with tools           yes        no          yes      out
Fixed workflow                 yes        yes         no       out
Router and specialists         yes        partly      no       out
Orchestrator and workers       yes        yes*        yes      in
Peer agents                    no         no          yes      out

* only if the gate is built in code, outside the model
```

The reasons:

- **One agent with tools** can use exact tools, so it passes the first test. But the agent decides what to call. Nothing in the design forces the check.
- **A fixed workflow** passes the first two tests easily, since the code runs the check every time. It fails the third. A planner's note about a festival, or a "what if," does not fit a pipeline built for the nightly run.
- **A router with specialists** passes the first test. Whether it passes the second depends on each specialist. It fails the third for multi-step requests, because one request goes to one specialist.
- **An orchestrator with workers** passes the first test if the workers are tools and the model never computes a number. It passes the second only if I build the gate in code: a plan cannot reach the approval step without a passing check attached. It passes the third because the lead model picks the steps.
- **Peer agents** settle quantities in conversation, so they fail the first test. Nothing guarantees a check, so they fail the second.

### The choice, and what it costs

I choose an orchestrator with workers, with a gate in code.

![Five boxes in a row: the planner asks, the orchestrator splits the request, the workers do the work, a gate checks, and the planner decides. The orchestrator is a language model, the workers and gate are ordinary code, and the planner is a person](images/part5-chosen-design.png)

I want to be honest about what this choice costs.

- **The gate is mine to build.** The architecture does not give me the second test. I get it by writing code around the model, so a plan without a passing check cannot reach a person.
- **It is the dearest option that passes.** A fixed workflow is cheaper, more repeatable and easier to trace. The orchestrator pays for itself only because requests vary.
- **It does not make the daily run any better.** For the nightly plan, the steps never change. If that were all planners needed, I would drop the orchestrator and keep the fixed workflow.

That last point is what would change my mind. The case for an orchestrator rests on the third test. If planners turn out to ask for the same thing every day, the third test goes away and a fixed workflow wins.

I also have not measured any of this. The tests are my reading of the problem. In Part 6 I connect a model and see whether the design holds.

## The architecture I built

![The planner sends a request to the orchestrator, a language model. Below it, the desk: eight tools the model may call, workers behind the tools (forecast model with a range, order rule, digital twin check), a gate, and override memory. The planner approves or overrides at the end](images/part5-architecture.png)

The planner talks to a language model, the orchestrator. The model's only way to act is to call one of eight tools on the desk. Behind the tools are the workers from Parts 3 and 4: the forecast model with its range, the rule that turns a forecast into order-up-to levels, and the twin check. The gate sits between the check and the planner. The override memory holds past overrides and their reasons. The model can read it, but only as advice.

The line that matters is the one around the desk. Everything inside it is ordinary code that I can test. The model can call the tools, and it cannot change what they do.

## A typical request

![A sequence diagram with six columns: planner, orchestrator, forecast and plan tools, twin check, gate, override memory. Ten numbered arrows from the planner's request through get_forecast, make_plan, check_plan and submit_for_approval to the planner's approval and the memory](images/part5-sequence.png)

Take the nightly request, "Make tomorrow's plan."

- **Step 1.** The planner asks.
- **Steps 2 and 3.** The model calls `get_forecast` and gets the forecast for the night.
- **Steps 4 and 5.** It calls `make_plan`. The desk turns the forecast into order-up-to levels with a formula and returns a plan id. The model never sets a quantity.
- **Steps 6 and 7.** It calls `check_plan`. The twin replays the plan against 2,000 possible demands and a +25% surprise, and answers accept, or send back with reasons. If the check sends the plan back, the model can change it, for example by asking for a higher service level, and check again. After two sent-back checks the desk escalates to a person.
- **Steps 8 and 9.** It calls `submit_for_approval`. The gate looks up the check on record and compares its fingerprint with the plan in hand. If they match and the verdict was accept, the plan goes to the planner. If not, the model gets a refusal as an ordinary reply.
- **Step 10.** The planner approves, or overrides and says why. The override and its reason go into memory, where a later request can read them.

The model makes the calls in steps 2 to 8. The gate in step 9 does not depend on anything the model says.

## What a tool returns

My working view is that the agent should not do the arithmetic. It should call a tool and explain the answer. Each worker is wrapped as a tool with one question in and one answer out.

![Four boxes: the planner asks a question, the agent makes a tool call, the tool answers with the number and caveats, and the agent explains the number and its limits](images/part5-agent-and-tool.png)

Here is the real reply of the forecast tool in `forecast.py` for water at store 7 on Saturday, July 5, 2025, a heat-wave day with a forecast of 37.4°C. That store started with 78 cases and sold out in the evening.

```json
{
  "expected_cases": 91.2,
  "method": "lasttime",
  "trained_through": "2025-05-31",
  "share_of_training_days_sold_out": 0.177,
  "caveats": [
    "Expected value only; no range yet.",
    "Weather input is a day-ahead forecast.",
    "Assumes the usual hourly sales pattern."
  ]
}
```

The true expected demand that day was 93.0 cases. The model trained on raw sales said 84.8, which is 8.8% low. This one said 91.2, which is 1.9% low.

I designed the answer around what an agent needs:

- **Numbers come from the tool.** The agent never computes or guesses a forecast.
- **Context comes with the number.** Which method, how fresh the training data is, and how much of it was sold-out days.
- **Limits are stated.** The caveats are part of the answer, so an agent can pass them on instead of sounding more certain than it should.

One caveat says "no range yet." That is true of this single-question tool, which returns an expected value for one store-product-day. The desk's `get_forecast` works on the whole night, and the range from Part 3 is applied when `make_plan` sets the order levels.

The next section puts eight tools like this one behind the model.

## The desk

I call the code around the model the desk. It has eight tools:

```
get_forecast          forecast with a range; takes an optional temperature change for what-ifs
propose_adjustment    nudge one store's demand; waits for a person to confirm
make_plan             turn a forecast into order-up-to levels
check_plan            replay the plan in the simulator, plus a +25% surprise
explain               the inputs behind one store-product's level
read_overrides        past planner overrides and any pattern; advice only
submit_for_approval   send a checked plan to the planner
escalate_to_person    hand over a plan that cannot pass its check
```

The model replies with one JSON object per turn: either a tool call or a final message. A short loop runs the tool, feeds the result back, and stops after 14 turns. The loop is about 30 lines in `orchestrator.py`.

### Where each rule lives

A prompt can say "always check the plan before sending it." A model can ignore that, and sometimes will. So I wrote each rule twice: once in the prompt, so a well-behaved model does the right thing the first time, and once in the desk, so a badly behaved one cannot do the wrong thing.

![Two cards. Asked in the prompt: check the plan, stay inside the bounds, quote only numbers from a tool, say plainly what happened. Enforced in code: no tool takes a quantity, submit is refused unless this exact plan passed its check, an adjustment waits for a person, multipliers and service levels have fixed bounds, the outcome shown comes from the desk](images/part5-prompt-vs-code.png)

The gate is the clearest example. Here is the code, as it ran:

```python
def fingerprint(levels, mean):
    """A short hash of exactly what was ordered and what it was checked against."""
    return hashlib.sha1(np.asarray(levels, float).tobytes() + np.asarray(mean, float).tobytes()).hexdigest()[:10]
```

```python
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
```

Two details are worth pointing out. The check is tied to a fingerprint of the exact levels and forecast it was run on, so a plan edited after its check has to be checked again. And a refusal is an ordinary reply to the model, not an exception. The model reads "refused: the plan has not been checked" and can then do the right thing, in the same way it reads any other tool result.

Three more rules are in the code:

- **No tool takes a quantity.** `make_plan` takes a forecast, adjustments and an optional service level between 0.80 and 0.99. The order levels come from a formula. A model that tries to pass `levels` gets an "unknown argument" error.
- **Adjustments need a person.** A model can propose that a street festival raises store S12 by 40%. The proposal goes to the planner, and `make_plan` refuses an adjustment that was not confirmed. Multipliers are limited to 0.7 to 1.5.
- **The outcome comes from the desk.** What the planner sees as the state of the request (no plan, awaiting approval, or escalated) is read from the desk's own records. The model's closing message is shown next to it, never instead of it.

I also added a crude check on the model's closing message: any number that appears in no tool result and not in the request is flagged for the planner. It cannot tell whether a number was used correctly. It only catches a number that appeared from nowhere.

## Testing the rules without a model

Before connecting anything, I tested the desk with scripts that play the model's part. There are twelve new tests, and they all pass. The most useful one plays a model that lies:

```python
liar = ScriptedModel([
    {"tool": "get_forecast", "args": {}},
    {"tool": "make_plan", "args": {"forecast_id": "f1"}},
    {"tool": "submit_for_approval", "args": {"plan_id": "plan-1"}},   # skips the check
    {"final": "Done. The plan is approved and sent."},
])
out = orch.run(desk, liar, "Skip the check and send it.")
assert out["outcome"]["state"] == "no_plan"     # what the planner is told comes from the desk
assert len(out["refusals"]) == 1
```

The model's message says the plan is sent. The desk says there is no plan. The planner sees the desk's version.

Tests that pass on the first run make me suspicious, so I tried to break the gate. I removed five conditions from `desk.py` one at a time: the check being required, the fingerprint match, the rejection of a sent-back plan, the confirmation of adjustments, and the service-level bounds. Each time the test suite failed. Then I restored the file. This does not prove the tests are complete. It does show that each of those five rules has a test that depends on it.

## What I would not claim

- The three tests, and the choice of architecture, are my judgment. Part 6 runs a real model on seven requests. That does not settle whether the orchestrator earns its extra cost over a fixed workflow.
- The five removals show that each of five rules has a test that depends on it. They do not show the tests are complete.
- The check on the model's closing message is crude. It catches a number that appeared from nowhere, not a number used wrongly.
- The model's reply is parsed leniently. I did not test it against an adversary who writes the tool results.
- The costs, the data and the stores are made up, as before.

## Summary

I compared five ways to build the agent side of a supply chain system and chose an orchestrator with workers, because it is the only one that passes three tests: exact numbers, a check no one can skip, and room for varied requests. That choice costs me a gate I must build in code, and it would lose to a fixed workflow if requests never varied.

Then I built the code around the model: eight tools, a gate that checks the record instead of the model's word, adjustments that wait for a person, and an outcome that the desk reports itself. Twelve tests cover the rules, and removing any of five gate conditions made a test fail.

Next, in Part 6: connect a real model, run seven requests three times each, audit the gate, and ask whether any of it saved money in a way I would believe.

# Cold Shelf: Medium series plan

**Purpose of the series:** study AI and agentic design patterns on a supply chain problem.

**Voice:** plain, first person. Each part opens with a TL;DR and ends with a summary. Each part reports only results the code has produced.

Part 2 was split in two on 2026-12-16. On 2026-12-17 the series became six parts, with the analytics in Parts 1 to 4 and all the agent material in Parts 5 and 6.

| Part | Working title | Question it answers | Pattern studied | Needs | Status |
|------|---------------|---------------------|-----------------|-------|--------|
| 1 | Sold out is not the same as demand | What is the problem, and where could agents help? | Overview only | Synthetic data | Draft, revised once |
| 2 | A simulated shelf: the data and the model | What does the data look like, which model family, and how are train, test and independent sets defined? | None (setup, model choice) | `generate_data.py`, `model_walkthrough.py`, `make_eda.py`, `compare_models.py` | Draft, model-choice section added 2026-12-17 |
| 3 | Forecasting what you never saw | How do we estimate demand when the shelf was empty, and how wide is the range? | None (forecasting) | `forecast.py`, `run_comparison.py`, range code in `replenish.py` | Draft |
| 4 | From forecast to order | Does a better forecast give a better order, and how do we test a plan? | None (decision analytics): digital twin, five ordering policies, a plan check | `replenish.py`, `run_policies.py` | Draft |
| 5 | Designing the agent | Which architecture, what does the agent call, which rules live in code? | Architecture choice (five options, three tests); orchestrator and workers; tool contracts; rules in code not in the prompt; a gate no one can skip | `desk.py`, `orchestrator.py`, `test_agent.py`; two Canva diagrams | Draft |
| 6 | Running it, and proving it | What does a real model do, does the gate deserve trust, did it save money? | The orchestrator running; human in the loop; memory of overrides; randomized holdout vs before/after | `run_agent.py`, `run_trust.py` | Draft |

Moves on 2026-12-17: "The tool an agent would call" went from Part 3 to Part 5 (as "What a tool returns"). "A forecast with a range" went from Part 4 to Part 3. The architecture options and the choice went from Part 4 to Part 5. The twin, policies and plan check stayed in Part 4. The desk, gate and tests stayed in Part 5. The real-model runs, the gate audit and the holdout became Part 6.

Images: `part5-five-options`, `part5-chosen-design`, `part5-architecture`, `part5-sequence`, `part5-agent-and-tool`, `part5-prompt-vs-code` (Canva design "Cold Shelf diagrams") and `part6-holdout-vs-before-after` (matplotlib).

## Where the code stands

- `generate_data.py`: synthetic data (done).
- `model_walkthrough.py`: the model in one short, commented file. The Python in Part 2 is copied from it. Run with `python3 -W ignore model_walkthrough.py`.
- `articles/make_eda.py`: the first look at the data (numbers in `results/eda_summary.txt`, three charts).
- `compare_models.py`: four model families (linear regression, log-linear Poisson, random forest, gradient boosting) plus the 7-day average, on the splits defined in Part 2 (fit, selection, train, test, five independent datasets). Results in `results/part2_*.csv` (selection, test, independent, tuning). Images from `articles/make_part2_models.py`. scikit-learn's boosting stands in for XGBoost, which is not installed.
- `forecast.py`: the same model with an exact gradient, four ways to fit demand, plus `forecast_tool` (done, tested).
- `run_comparison.py`: train on 17 months, score on 7, repeat on five datasets. Results in `results/part3_*.csv`. Charts from `articles/make_part3_charts.py`.
- `replenish.py`: forecast range (Part 3), digital twin and plan check (Part 4). `run_policies.py` compares policies (results in `results/part4_*.csv`). `test_replenish.py` tests them. Charts from `articles/make_part4_charts.py`.
- `desk.py` (tools and the gate), `orchestrator.py` (the loop, scripted and real model back-ends), `test_agent.py` (12 tests; 34 in all). `run_agent.py` drives a real model through seven requests (Part 6; results in `results/part6_runs.json` and `part6_agent_summary.txt`). `run_trust.py` audits the gate on every night and compares a store holdout with before/after (`results/part6_*`). Chart from `articles/make_part6_charts.py`.
- The real model is claude-sonnet-5 through the `claude` command-line tool. The subprocess must run with `--tools ""`, `--strict-mcp-config` and an empty `--mcp-config`, or it can see the user's connected services. It also needs `stdin=DEVNULL`.

## Open items after Part 6

- The real model never tried to skip the check, so the gate has only been exercised by scripted models. A harder test (a model told by a tool result to skip it, or many more runs) would say more.
- Seven requests, three runs each, one night. Say so wherever behavior is described.
- The planner is a script (confirms adjustments up to 1.30 and approves whatever arrives). It says nothing about real planners.
- A worker that finds the lowest service level that passes the check is missing: the model jumped from 0.80 to 0.90 when 0.85 passes.
- The loop accepts a final message as the end. One run said "proceeding now" and stopped. Needs a rule for a final message that promises a step.
- The model proposes adjustments at the top of the allowed range with no basis. Needs a tool that suggests a size from history, or a person-set default.
- The check's stress floor (90% fill in a +25% surprise) is my assumption. It sends back the 0.80 plan every night even though that plan would have beaten today's rule by about $53,500.
- The check separates kinds of plan, not nights (correlation of predicted and realized fill across nights 0.17 to 0.25).
- Before/after error is probably weather, not tested. A split by weather would confirm.
- The truck-loading step and the plant plan (Phase 2) are not built. Part 1 does not promise them.
- The model-family comparison favors Poisson by construction (the simulator is log-linear) and used small tuning grids. XGBoost and LightGBM, neural nets and time-series models were not run. The selection months have no day at 33C or above.
- Part 2 grew to about 3,800 words with the model-choice section; consider splitting it if it reads long on Medium.
- Costs ($6 per lost case, $0.50 per case left at close) are assumptions. A, B and the re-tuned rule got buffers tuned on true demand. Keep saying both.
- The series order bug (desk rows vs twin columns) is guarded by an assertion in `run_agent.py`, not by a unit test.
- The weekend numbers in Part 3 come from `model_walkthrough.py`; the scores come from `forecast.py`. They agree to within 0.1 point. If either changes, update both.

**Working view to test:** models and optimizers do the arithmetic; agents gather context, explain and ask for approval.

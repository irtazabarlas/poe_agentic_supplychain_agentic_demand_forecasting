# Cold Shelf: Medium series plan

**Purpose of the series:** study AI and agentic design patterns on a supply chain problem.

**Voice:** plain, first person. Each part opens with a TL;DR and ends with a summary. Each part reports only results the code has produced.

The series has seven parts. The analytics are in Parts 1 to 5 and the agent material in Parts 6 and 7. History: Part 2 was split in two on 2026-12-16. On 2026-12-17 the series became six parts. After the model-choice section was added, the old Part 2 was split into "the data" (Part 2) and "choosing and building the model" (Part 3), and the later parts moved up by one.

| Part | Working title | Question it answers | Pattern studied | Needs | Status |
|------|---------------|---------------------|-----------------|-------|--------|
| 1 | Sold out is not the same as demand | What is the problem, and where could agents help? | Overview only | Synthetic data | Draft, revised once, voice revised |
| 2 | A simulated shelf: the data | What does the data look like, and how is it split into fit, selection, test and independent sets? | None (setup) | `generate_data.py`, `make_eda.py`, `make_model_charts.py` (splits chart) | Draft |
| 3 | Choosing and building the model | Which model family, against which criteria, and how is the chosen one built? | None (model choice) | `compare_models.py`, `model_walkthrough.py`, `make_model_charts.py` (model shapes chart) | Draft |
| 4 | Forecasting what you never saw | How do we estimate demand when the shelf was empty, is it the model or the data, and how wide is the range? | None (forecasting) | `forecast.py`, `run_comparison.py`, `compare_models.py` results, range code in `replenish.py` | Draft |
| 5 | From forecast to order | Does a better forecast give a better order, and how do we test a plan? | None (decision analytics): digital twin, five ordering policies, a plan check | `replenish.py`, `run_policies.py` | Draft |
| 6 | Designing the agent | Which architecture, what does the agent call, which rules live in code? | Architecture choice (five options, three tests); orchestrator and workers; tool contracts; rules in code not in the prompt; a gate no one can skip | `desk.py`, `orchestrator.py`, `test_agent.py`; two Canva diagrams | Draft |
| 7 | Running it, and proving it | What does a real model do, does the gate deserve trust, did it save money? | The orchestrator running; human in the loop; memory of overrides; randomized holdout vs before/after | `run_agent.py`, `run_trust.py` | Draft |

Images: `part2-eda-*` and `part2-data-splits` (matplotlib), `part3-model-shapes` and `part3-three-treatments`, `part4-bias` and `part4-two-ways-to-score`, `part5-policy-cost` and `part5-savings-by-step`, `part6-five-options`, `part6-chosen-design`, `part6-architecture`, `part6-sequence`, `part6-agent-and-tool`, `part6-prompt-vs-code` (Canva design "Cold Shelf diagrams"), and `part7-holdout-vs-before-after`. Result files use the same numbering: `results/part3_*` to `part7_*`.

## Where the code stands

- `generate_data.py`: synthetic data (done).
- `model_walkthrough.py`: the model in one short, commented file. The Python in Part 3 is copied from it. Run with `python3 -W ignore model_walkthrough.py`.
- `articles/make_eda.py`: the first look at the data (numbers in `results/eda_summary.txt`, three charts).
- `compare_models.py`: four model families (linear regression, log-linear Poisson, random forest, gradient boosting) plus the 7-day average, on the splits defined in Part 2 (fit, selection, train, test, five independent datasets). Results in `results/part3_*.csv` (selection, test, independent, tuning) and used in Parts 3 and 4. Images from `articles/make_model_charts.py`. scikit-learn's boosting stands in for XGBoost, which is not installed.
- `forecast.py`: the same model with an exact gradient, four ways to fit demand, plus `forecast_tool` (done, tested).
- `run_comparison.py`: train on 17 months, score on 7, repeat on five datasets. Results in `results/part4_*.csv`. Charts from `articles/make_part4_charts.py`.
- `replenish.py`: forecast range (Part 4), digital twin and plan check (Part 5). `run_policies.py` compares policies (results in `results/part5_*.csv`). `test_replenish.py` tests them. Charts from `articles/make_part5_charts.py`.
- `desk.py` (tools and the gate), `orchestrator.py` (the loop, scripted and real model back-ends), `test_agent.py` (12 tests; 34 in all). `run_agent.py` drives a real model through seven requests (Part 7; results in `results/part7_runs.json` and `part7_agent_summary.txt`). `run_trust.py` audits the gate on every night and compares a store holdout with before/after (`results/part7_*`). Chart from `articles/make_part7_charts.py`.
- The real model is claude-sonnet-5 through the `claude` command-line tool. The subprocess must run with `--tools ""`, `--strict-mcp-config` and an empty `--mcp-config`, or it can see the user's connected services. It also needs `stdin=DEVNULL`.

## Open items after Part 7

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
- Costs ($6 per lost case, $0.50 per case left at close) are assumptions. A, B and the re-tuned rule got buffers tuned on true demand. Keep saying both.
- The series order bug (desk rows vs twin columns) is guarded by an assertion in `run_agent.py`, not by a unit test.
- The weekend numbers in Part 4 come from `model_walkthrough.py`; the scores come from `forecast.py`. They agree to within 0.1 point. If either changes, update both.

**Working view to test:** models and optimizers do the arithmetic; agents gather context, explain and ask for approval.

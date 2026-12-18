# Cold Shelf: from forecast to decision

POEx concept, proposed 2026-12-16. Status: not yet agreed, nothing built.

## The question

**Does a better forecast give a better decision?**

A beverage distribution center has a hot week coming, a promotion running and not enough stock for every store. What should it ship, to whom, and how would you know the choice was right?

## Learning goal (added 2026-12-16)

Study AI and agentic design patterns in a supply chain setting. The pattern planned for each article is in [articles/SERIES.md](articles/SERIES.md).

## The story in three turns

1. **Sales are not demand.** A store that sold out at 2 pm records fewer sales than customers wanted. A model trained on sales learns to under-order, then confirms its own mistake.
2. **Accuracy is not value.** The best stock level is usually not the average forecast. It is a quantile set by the cost of running short against the cost of having too much.
3. **A recommendation is not an outcome.** Planners override, trucks fill up and the weather changes. Impact has to be measured with an experiment or a causal method.

## Scope

One distribution center, 20 stores, 5 products, 2 years of daily data. Phase 2 adds one plant. Route optimization and network design are out of scope. All synthetic. No employer or target-company data or branding.

Synthetic data is a design choice: we plant the truth (real demand, real promotion lift, stockout hours), then check whether each method recovers it.

## Modules

| # | Module | Methods | Posting requirement |
|---|--------|---------|---------------------|
| 1 | Demand forecast | Censored demand and quantile forecasting. A log-linear Poisson model, chosen over linear regression, random forest and gradient boosting against written criteria, on fixed fit, selection, test and independent sets | Forecasting, predictive models |
| 2 | Replenishment and allocation | Newsvendor, linear/integer programming under limited supply and truck capacity | Optimization, complexity and trade-offs |
| 3 | Digital twin | Simulate stockouts, waste, service level and cost for each policy | Simulation |
| 4 | Did it work? | A/B or switchback test design, difference-in-differences for promotion lift | Causal methods, experimentation |
| 5 | Planner copilot | LLM agent that reads planner notes, explains each recommendation, takes approve/override | NLP, agentic systems, human oversight |
| 6 | Run it for real | Tests, model registry, drift check for a heat wave, retrain rule, model card | MLOps, governance |
| 7 | Plant plan (Phase 2) | Integer programming: how much of each product to make with limited line time and changeover losses, before the hot week | Manufacturing, optimization |

## Content package

| Audience | Piece |
|----------|-------|
| Executive | 5-slide brief: the decision, the money, the risk |
| General | LinkedIn posts, one per turn of the story |
| Practitioner | Medium article per turn, with an animation of the shelf emptying |
| Builder | Notebooks and repo |
| Me | Concept notes, quizzes, interview questions, learnings log |

## Phase 1 (the smallest thing worth publishing)

Modules 1 to 3, plain versions. Done when one chart compares three policies on total cost and service level:

- A: average forecast trained on raw sales
- B: average forecast corrected for stockouts
- C: cost-based quantile forecast corrected for stockouts

Plus one article: "Sold out is not the same as demand."

**Status (2026-12-16):** modules 1 to 3 are built and compared in `run_policies.py`; results are in Part 5 of the series.

## Phase 2: the plant decision

Starts only after Phase 1 holds up. In Phase 1 the supply limit is simply given. In Phase 2 it comes from a plant with one bottling line: decide what to make, then allocate what was made.

Done when the digital twin compares two plant plans on the same hot week, total cost and service level:

- A: plan from the average forecast
- B: plan from the cost-based quantile forecast

Modules 4 to 6 follow Phase 2.

## Before building

Interview the people who make the decision. With no access to a real bottler, write down the assumed planner, dispatcher and store manager, what each decides, and what each would distrust. Label these as assumptions in anything published.

## Learnings log

| Date | Learning | Quiz result |
|------|----------|-------------|
| 2026-12-16 | Sales are not demand: stock caps what gets recorded (censored demand) | Not yet taken |
| 2026-12-16 | Three ways to treat a sold-out day: as demand, as "at least", or scaled up from the time of the last sale. Checking against recorded sales favors the wrong model | Not yet taken |
| 2026-12-16 | Choosing an agent architecture: tests first (exact numbers, a check no one can skip, varied requests), then options. An orchestrator with workers passes only if the gate is code outside the model | Not yet taken |
| 2026-12-16 | In the twin, most of the saving came from using weather, weekday and promotion (about $69k of $95k). Correcting sold-out days added 1%, the cost-based range 1.3%, and the range matters more when a lost case costs far more than a leftover one | Not yet taken |
| 2026-12-17 | Rules that must always hold go in code, not the prompt. A real model followed the prompt in 21 of 21 runs, so the gate was never tested by it; the tests and a scripted misbehaving model are what show it works | Not yet taken |
| 2026-12-17 | A randomized store holdout recovered the true saving (33.1%); before/after was off by -6 to +9 points depending on the switch date. Always check an impact estimate against a counterfactual you can compute | Not yet taken |
| 2026-12-17 | Choose a model against criteria written first, with the data splits fixed before any scoring: fit and selection sets choose, the test set is scored once, independent datasets check that the result is not luck. Four families trained on sales all ran 4% to 5% low, and all landed near zero when trained on true demand, so the bias comes from the data. The Poisson model won partly because the simulator is built the way it assumes | Not yet taken |
| 2026-12-17 | Two harness bugs gave plausible wrong numbers: rows in a different order from the arrays (totals matched), and a model subprocess that could see connected services. Compare series one by one, and check what a model can see | Not yet taken |

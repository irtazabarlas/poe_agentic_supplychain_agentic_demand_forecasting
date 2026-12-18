# Choosing and building the model

*Part 3 of 7. AI and agentic design patterns in the supply chain: a model family chosen against criteria, and the model built.*

## TL;DR

- Four candidate model families (linear regression, log-linear Poisson, random forest, gradient boosting), judged on six criteria that I wrote before looking at any scores.
- The decisive criterion is whether a family can take the "at least" treatment of a sold-out day. Only the Poisson model can, as it stands.
- On the selection months the Poisson model also had the lowest error, with gradient boosting second.
- The simulator builds demand the way the Poisson model assumes, so the comparison favors it. On real data, boosting could match or beat it.
- The chosen model is simple. Expected cases for a day are a store's usual level, times a weekend boost, a heat boost and a promotion boost. The whole thing is under 100 lines of Python.
- I compare four ways of treating a sold-out day in training. Each one changes a single line. Part 4 scores them.

## Where we are

Part 2 built the data and fixed the splits: fit, selection, test and five independent datasets. This part picks the model and builds it. Then it sets up the four treatments of a sold-out day that the experiment compares.

## Choosing the model

Which model to use is a decision with criteria, not a default. Four candidates cover the usual ground. I settled on one of them first, on the first two criteria below, and then ran the comparison to check the call. The data splits from Part 2 are fixed before any model is scored.

### The candidates

**Linear regression.** Draws a straight line through cases against temperature, with the other inputs added on. Each degree adds the same number of cases. It is fast and easy to read. It assumes effects add, and it can predict a negative number of cases.

**Log-linear Poisson regression.** Models the logarithm of expected cases as a sum of effects, so the effects multiply: each degree multiplies demand by the same percentage, and a weekend multiplies it by a fixed boost. It assumes cases sold follow a Poisson distribution, the standard model for counts. It never predicts a negative number. Every weight reads as a percentage, such as "a weekend adds 20%." It is fit by maximum likelihood, which matters later: the likelihood can be rewritten for a day when the shelf sold out and demand was only "at least" what sold.

**Random forest.** Hundreds of decision trees, each asking yes-or-no questions about the day ("above 26°C? a weekend?") and averaging the cases of similar days. The forest averages the trees. It finds interactions without being told. Its prediction is a staircase, and it cannot go beyond the cases it saw.

**Gradient boosting.** Trees built one after another, each correcting the errors of the ones before. This is the family behind XGBoost and LightGBM, and it is often the strongest choice on tables of data. It can use a Poisson loss. It has more settings to tune. I ran scikit-learn's version, `HistGradientBoostingRegressor`. I did not run XGBoost or LightGBM themselves.

Two other families are common here, and I did not run either. Classical time-series models (ARIMA, exponential smoothing, Prophet) fit one series from its own history, and this problem has 100 series driven by weather and promotions. Neural networks (LSTMs, Temporal Fusion Transformers) usually need more history than the 731 days each series has.

![Four panels with the same water data for one store: a straight line for linear regression, a rising curve for log-linear Poisson, and two staircases for random forest and gradient boosting that go flat after the hottest day used for fitting](images/part3-model-shapes.png)

*Simulated data. One store, water, weekdays, no promotion, temperature as the only input. Each model is fit on days up to 28°C to show what it does past the data. The real runs fit on all training months, where the hottest day is 41°C.*

### The criteria

I wrote these before looking at any scores.

1. **It can take the sold-out treatments.** This is pass or fail. The experiment compares four ways of treating a sold-out day, including "demand was at least this much." A family that cannot express that cannot run the experiment. Replacing the target works in any family. Only the Poisson model takes a censored likelihood as it stands. A boosting model would need a custom loss, which I did not build.
2. **The shape fits the data.** Counts, never negative, effects that multiply.
3. **Error on the selection set.** I measure it two ways: against recorded sales, which is the only score a real team has, and against true demand, which only the simulation has.
4. **Readable effects.** I need to check that the model recovers what I planted, such as the +20% weekend boost for water. That needs weights I can read.
5. **Behavior on hot days.** The selection months cannot judge this, so I report it on the test set and do not use it to choose.
6. **Cost.** Fit time and the number of settings to tune.

### How the candidates did

Each family was fit on the fit set and scored on the selection set. Forest and boosting each tried three settings, and I kept the one with the lowest error against sales. The 7-day average is the forecast behind today's ordering rule, shown for reference. The last column trains on true demand, which only a simulation allows, to show what each family can do when sold-out days do not distort the target.

```
Selection months, March to May 2025
                     error vs sales     error vs true demand      error vs true demand
                     (what a team       trained on sales          trained on true demand
                      can measure)
Linear regression        20.5%              6.5%                      6.4%
Log-linear Poisson       19.4%              5.0%                      3.5%
Random forest            20.7%              7.6%                      7.2%
Gradient boosting        19.8%              5.8%                      4.7%
7-day average            23.3%             15.0%                        -
```

Against recorded sales, the four families sit within about 1.3 points of each other. That spread is small because day-to-day noise is large, about 19% on any forecast. Against true demand the gaps are clearer. The Poisson model has the lowest error, boosting is second, and the forest is behind even the straight line, probably because it chases noise in a target this jumpy. Against true demand, all four beat the 7-day average by a wide margin.

### The choice

I chose the log-linear Poisson model. Criterion 1 decides it, and criteria 2 to 4 agree: it takes the censored treatment as it stands, its shape matches counts that multiply, and its weights are percentages I can compare with what I planted. On criterion 3 it is also the most accurate of the four. On criterion 6 it has nothing to tune and fits in a fraction of a second.

Two caveats belong next to that choice.

- **It has a home advantage.** My simulator builds demand as store size times a weekend boost times a heat boost times a promotion boost, with gamma-Poisson noise. That is the shape the Poisson model assumes. Real demand has interactions that I did not simulate, such as a store that responds to heat more than the others, and on real data gradient boosting could match or beat it.
- **The tuning was light.** Three settings each for forest and boosting is a small grid.

Gradient boosting is the runner-up, and the first model I would try on real data. Part 4 scores all four frozen choices on the test set and the five independent datasets.

## How to model this

A demand model answers one question: how many cases will this store sell of this product tomorrow? The inputs are the things a planner knows the evening before.

That model is simple on purpose. The expected number of cases for a day is built from four pieces:

- **The store.** Each store gets its own base level, since a big store sells more than a small one.
- **The weekend.** Saturday and Sunday get a boost.
- **The heat.** Every degree of forecast temperature above 18°C adds a percentage.
- **The promotion.** A promotion adds a percentage.

The pieces multiply. A weekend with a promotion is the store's base level times the weekend boost times the promotion boost. Effects that multiply are more realistic than effects that add, because a hot weekend in a big store should move more cases than a hot weekend in a small one. Each product gets its own model, because water responds to heat and juice barely does.

Here is that in Python. The weights are the numbers training has to find: one per store, one for the weekend, one for heat and one for promotion.

```python
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammainc

HEAT_BASE_C = 18.0  # the heat effect counts degrees above 18 C


def features(df, stores):
    """One row per store-day: [one flag per store, weekend, degrees above 18, promo]."""
    store_flags = np.stack([(df["store_id"] == s).to_numpy(float) for s in stores], axis=1)
    weekend = (df["date"].dt.dayofweek >= 5).to_numpy(float)[:, None]  # Saturday or Sunday
    heat = (df["temp_forecast_c"].to_numpy(float) - HEAT_BASE_C)[:, None]  # forecast, never actual
    promo = df["on_promo"].to_numpy(float)[:, None]
    return np.hstack([store_flags, weekend, heat, promo])


def expected_cases(X, weights):
    # Each weight is a log-scale effect, so exp() turns the sum into a product:
    # store level x weekend boost x heat boost x promotion boost. It is never negative.
    return np.exp(X @ weights)
```

The `exp()` is what makes the effects multiply, and it keeps the forecast from going negative. The forecast temperature goes in, never the actual temperature, because the actual is only known after the day.

Next, how to find the weights. Training is a search for the numbers that make the history most likely. The history is the cases sold. For a count, such as cases sold, a standard choice is the Poisson distribution. It says that if you expect 40, you will see 40 give or take about six, and it gives a probability to every possible outcome. Training turns the dials until the actual history looks as probable as it can.

```python
def negative_score(weights, X, cases, sold_out):
    eta = np.clip(X @ weights, -20, 20)  # log of the expected cases; clipped to stay finite
    mu = np.exp(eta)  # expected cases for every store-day
    seen_in_full = ~sold_out

    # Days that did not sell out: we saw the demand. Poisson log-likelihood of exactly
    # `cases` when we expected `mu`. (The constant term, log(cases!), is dropped.)
    score = np.sum(cases[seen_in_full] * eta[seen_in_full] - mu[seen_in_full])

    # Days that sold out: all we know is demand >= cases. For a Poisson count,
    # P(demand >= cases) is the regularised incomplete gamma function. Clip so log() stays finite.
    if sold_out.any():
        at_least = gammainc(cases[sold_out], mu[sold_out])
        score += np.sum(np.log(np.clip(at_least, 1e-300, None)))

    return -score  # minimize() looks for the lowest number, so flip the sign


def fit(X, cases, sold_out=None):
    """Find the weights that make the history most likely.

    `sold_out=None` treats every day as seen in full. Pass a True/False array to say
    that those days only tell us "demand was at least this many".
    """
    cases = np.asarray(cases, float)
    sold_out = np.zeros(len(cases), bool) if sold_out is None else np.asarray(sold_out, bool)
    start = np.zeros(X.shape[1])
    start[:-3] = np.log(max(cases.mean(), 1.0))  # every store starts at the average, effects at zero
    return minimize(negative_score, start, args=(X, cases, sold_out), method="L-BFGS-B").x
```

The score has two kinds of day in it. On a day that did not sell out, we saw the demand, and the score asks how likely that exact number was. On a day that sold out, we only know demand was at least the cases sold, and the score asks how likely that was. Which days count as which is the one thing I change between experiments.

## Three ways to treat a sold-out day, and a reference

Four versions of the same model, different only in how training treats a sold-out day. Here is each one.

![Three cards: treat sales as demand, treat a sold-out day as at least that much, and use the time of the last sale. The example shows 44 cases sold out at 2 pm, with about 44 percent of a day's sales by then, giving about 100 cases wanted](images/part3-three-treatments.png)

**Sales as demand.** This is what most reports do. A day that sold 78 is a day with demand of 78. No sold-out days are flagged, so the score treats every day as seen in full.

**Sold out means "at least".** A day that sold 78 cases and ran out is counted as 78 or more, not exactly 78. This is the standard approach for censored data. Days that did not sell out are scored the same as before.

**Time of the last sale.** If a store runs out at 2 pm, and about 44% of a day's sales normally happen by then, I can scale up: 44 cases ÷ 0.44 is about 100. Then I treat that estimate as the demand. This needs the time of the last sale and a usual hourly pattern. Both are assumptions I made in the simulation. Here is the pattern, and the scaling.

```python
HOURS = np.arange(7, 23)  # stores open 07:00 to 22:00

## What I would not claim

- I did not run XGBoost or LightGBM themselves (scikit-learn's gradient boosting stands in), nor neural networks or classical time-series models.
- My simulator builds demand the way the Poisson model assumes, so the comparison favors it. The tuning grids for forest and boosting were small.
- The Poisson assumption says day-to-day noise is milder than it is in my simulation. A model that allowed for spikier days might behave differently.
- The four treatments of a sold-out day are scored in Part 4.

## Summary

I compared four model families on six criteria, with the splits from Part 2, and chose the log-linear Poisson model. It is the only one that takes the "at least" treatment as it stands, it had the lowest error on the selection months, and its weights read as percentages. The comparison favors it, because my simulator is built the way it assumes, and gradient boosting is the first model I would try on real data. The model is a store level multiplied by a weekend boost, a heat boost and a promotion boost, trained by finding the numbers that make the sales history most likely. The only thing I change is how a sold-out day is treated in training: as demand, as "at least", scaled up from the time of the last sale, or replaced by the truth as a reference.

Next, in Part 4: which of the four gets closest to the truth, and by how much.

# A simulated shelf: the data and the model

*Part 2 of 6. AI and agentic design patterns in the supply chain: setting up the experiment.*

## TL;DR

- In Part 1 I said a sold-out shelf hides demand. To measure how much, I need data where I know the hidden part.
- So the data is simulated: 73,100 rows, one per product per store per day. I made up the stores, so I know what shoppers wanted on every day.
- It has patterns I planted. Water sells far more in the heat and juice barely moves. Promotions arrive with summer. Weekend shelves run dry.
- I compare four model families (linear regression, log-linear Poisson, random forest, gradient boosting) on stated criteria, with the train, test and independent validation sets defined up front. The log-linear Poisson model wins, and I say what that comparison favors.
- The chosen model is simple. Expected cases for a day are a store's usual level, times a weekend boost, a heat boost and a promotion boost. The whole thing is under 100 lines of Python.
- I compare four ways of treating a sold-out day in training. Each one changes a single line. Part 3 scores them.

## Where we are

In Part 1, a store sold out of water on a hot Sunday. Shoppers wanted 1,802 cases and the stores sold 1,497. The 305 missing cases are in no report.

The question is how much that distortion costs a forecast. Answering it takes two things: data where the missing cases are known, and a model to test. This part builds both. Part 3 runs the test.

## What the simulated data looks like

I made the data up, so I know the answer. That is the point. Real data never tells you what shoppers wanted on a day the shelf went empty, and this data can.

Each row is one product in one store on one day. There are 20 stores, 5 products (water, cola, sports drink, juice, iced tea) and 731 days, from January 2024 to December 2025. That makes 73,100 rows.

The data comes in two files. The first is what a planner would have: the stock on the shelf in the morning, what sold, whether it sold out, and the hour of the last sale. It also has the day-ahead temperature forecast and whether the product was on promotion. The second file holds what really happened, including how much shoppers wanted. The models never read it. The only exception is the reference model, which I use as a ceiling.

Here are five days for water at store 7, in July 2025:

```
date        temp_fc  promo  stock  sold  sold_out  last_sale | wanted  lost
2025-07-03     36.2     no     70    70      yes     22:00   |     79     9
2025-07-04     35.2     no     76    57       no        -    |     57     0
2025-07-05     37.4     no     78    78      yes     19:24   |     90    12
2025-07-06     40.9     no     82    82      yes     19:06   |    100    18
2025-07-07     39.0    yes     87    87      yes     18:00   |    120    33
```

The columns left of the bar are what a planner sees. The last two are what only the simulation knows.

Look at July 7. A hot Monday with a promotion, 87 cases on the shelf and 87 sold. The books say 87. Shoppers wanted 120. Look at the stock column too. It rises every day because the ordering rule follows recent sales, so the shelf is always a step behind the heat. And Friday's 57 is just noise. Demand in this simulation is jumpy from day to day, as it is in real life.

### A first look

**Stores and products differ a lot.** Cola is the biggest seller, at 51 cases per store per day on average. Water averages 39, sports drink 19, iced tea 17 and juice 14. The largest store sells about four times as much as the smallest.

**Weather moves some products and not others.** Temperatures ran from 0.7°C to 41°C, with a mean of 18°C. The day-ahead forecast is off by about 1.5°C. Over the two years, 29 days were part of a heat wave.

![Line chart of average cases sold by temperature band for five products. Water rises from about 22 cases under 10 degrees to about 80 over 35 degrees. Cola rises from 44 to 69. Juice is nearly flat at 13 to 16](images/part2-eda-temperature.png)

Water sells 3.7 times as much on a day forecast above 35°C as on a day under 10°C. Juice sells 1.2 times as much. Keep in mind this is what sold, not what was wanted. There were only 19 days above 35°C, so that end of the chart is thin.

**Promotions and summer arrive together.** Promotions ran on 16.5% of store-product-days. In summer it was 35.7%, in other months 10.0%. I built that in on purpose. When heat and promotions overlap, it is hard to say which one sold the extra cases. Part 4 is about that question.

**Weekends run dry.** A product sold out in a store on 17.6% of days. On weekdays it was 12% to 14%. On Saturday it was 29% and on Sunday 30%.

![Two charts. Left: share of days a product sold out in a store, 12 to 14 percent Monday to Friday and 29 and 30 percent on Saturday and Sunday. Right: histogram of the time of the last sale on sold-out days, rising from 14:00 to a peak near 19:00 and a spike at 22:00](images/part2-eda-sellouts.png)

The ordering rule I gave the stores ignores the day of the week. It fills the shelf to 1.4 times the average of the last seven days, and the last seven days include five quiet weekdays.

The right chart shows when the shelf ran out. The middle of the distribution is around 19:30, and 82% of sell-outs happened at 18:00 or later. The tall bar at the end is stores that ran out exactly at closing time, 1,849 of the 12,858 sold-out days. They lost 2.4% of what shoppers wanted, against 16.3% on days that ran out earlier. Remember this chart, because the last-sale time is the clue the third method uses.

**How much is missing?** Only the simulation can tell us.

![Bar chart of water wanted versus sold by temperature band. About 2 to 3 percent is missing in most bands, 4.4 percent at 30 to 35 degrees and 11.2 percent above 35 degrees](images/part2-eda-water-gap.png)

For water, 2% to 3% of demand goes missing on ordinary days. Above 35°C it is 11.2%. That is what the models have to see through.

## Choosing the model

Which model to use is a decision with criteria, not a default. Four candidates cover the usual ground. I settled on one of them first, on the first two criteria below, and then ran the comparison to check the call. The data splits are fixed before any model is scored.

### The candidates

**Linear regression.** Draws a straight line through cases against temperature, with the other inputs added on. Each degree adds the same number of cases. It is fast and easy to read. It assumes effects add, and it can predict a negative number of cases.

**Log-linear Poisson regression.** Models the logarithm of expected cases as a sum of effects, so the effects multiply: each degree multiplies demand by the same percentage, and a weekend multiplies it by a fixed boost. It assumes cases sold follow a Poisson distribution, the standard model for counts. It never predicts a negative number. Every weight reads as a percentage, such as "a weekend adds 20%." It is fit by maximum likelihood, which matters later: the likelihood can be rewritten for a day when the shelf sold out and demand was only "at least" what sold.

**Random forest.** Hundreds of decision trees, each asking yes-or-no questions about the day ("above 26°C? a weekend?") and averaging the cases of similar days. The forest averages the trees. It finds interactions without being told. Its prediction is a staircase, and it cannot go beyond the cases it saw.

**Gradient boosting.** Trees built one after another, each correcting the errors of the ones before. This is the family behind XGBoost and LightGBM, and it is often the strongest choice on tables of data. It can use a Poisson loss. It has more settings to tune. I ran scikit-learn's version, `HistGradientBoostingRegressor`. I did not run XGBoost or LightGBM themselves.

Two other families are common here, and I did not run either. Classical time-series models (ARIMA, exponential smoothing, Prophet) fit one series from its own history, and this problem has 100 series driven by weather and promotions. Neural networks (LSTMs, Temporal Fusion Transformers) usually need more history than the 731 days each series has.

![Four panels with the same water data for one store: a straight line for linear regression, a rising curve for log-linear Poisson, and two staircases for random forest and gradient boosting that go flat after the hottest day used for fitting](images/part2-model-shapes.png)

*Simulated data. One store, water, weekdays, no promotion, temperature as the only input. Each model is fit on days up to 28°C to show what it does past the data. The real runs fit on all training months, where the hottest day is 41°C.*

### Defining the data sets

Every split is in time order. Earlier months fit a model and later months score it, because a forecast never sees the future.

![Timeline of the main dataset: a fit period of 14 months, a selection period of 3 months and a test period of 7 months, with the first two together labeled the training set. Below it, five independent datasets, each with 17 months of training and 7 of test](images/part2-data-splits.png)

- **Fit set:** 1 January 2024 to 28 February 2025 (42,500 rows). Candidates learn from it while I choose between them.
- **Selection set:** 1 March to 31 May 2025 (9,200 rows). I choose the family and tune its settings here. It has no other use.
- **Training set:** the fit and selection sets together, 17 months (51,700 rows). The final model is refit on all of it.
- **Test set:** 1 June to 31 December 2025 (21,400 rows). It includes a summer. It is scored after the choice is frozen, and it is never used to choose or tune anything.
- **Independent validation sets:** five newly generated datasets, seeds 1 to 5. Each is a different random world with the same rules. Same code, same frozen choices, trained on the first 17 months and scored on the last 7, once each. Nothing was chosen or tuned on them.

In the code, the whole protocol is three dates:

```python
FIT_END, SELECTION_END = pd.Timestamp("2025-02-28"), pd.Timestamp("2025-05-31")
TEST_START = pd.Timestamp("2025-06-01")
```

Two limits apply. The selection months are spring, with no day at 33°C or above, so they cannot say how a model behaves in a heat wave. And only the simulation lets me score against true demand. A real team has sales and nothing else.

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

Gradient boosting is the runner-up, and the first model I would try on real data. Part 3 scores all four frozen choices on the test set and the five independent datasets.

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

![Three cards: treat sales as demand, treat a sold-out day as at least that much, and use the time of the last sale. The example shows 44 cases sold out at 2 pm, with about 44 percent of a day's sales by then, giving about 100 cases wanted](images/part2-three-treatments.png)

**Sales as demand.** This is what most reports do. A day that sold 78 is a day with demand of 78. No sold-out days are flagged, so the score treats every day as seen in full.

**Sold out means "at least".** A day that sold 78 cases and ran out is counted as 78 or more, not exactly 78. This is the standard approach for censored data. Days that did not sell out are scored the same as before.

**Time of the last sale.** If a store runs out at 2 pm, and about 44% of a day's sales normally happen by then, I can scale up: 44 cases ÷ 0.44 is about 100. Then I treat that estimate as the demand. This needs the time of the last sale and a usual hourly pattern. Both are assumptions I made in the simulation. Here is the pattern, and the scaling.

```python
HOURS = np.arange(7, 23)  # stores open 07:00 to 22:00
# Share of a normal day's demand that has arrived by each hour (44% by 14:00).
SHARE_BY_HOUR = np.array([0.00, 0.03, 0.07, 0.12, 0.18, 0.26, 0.36, 0.44,
                          0.50, 0.56, 0.64, 0.75, 0.85, 0.92, 0.97, 1.00])


def demand_from_last_sale(cases, sold_out, last_sale_hour):
    """Scale up a sold-out day: cases sold / share of the day that had passed."""
    hour = np.nan_to_num(last_sale_hour, nan=22.0)  # days with no sell-out have no hour
    share = np.interp(hour, HOURS, SHARE_BY_HOUR)
    share = np.clip(share, 0.10, 1.0)  # a sell-out in the first hour says little; never divide by less than 10%
    return np.where(sold_out, cases / share, cases)
```

**The reference.** I also train a model on the true demand. In real life nobody has that, but it shows the best any of these could do.

Here are the four side by side. Each is a single call to `fit`.

```python
def fit_all_methods(rows, truth_rows, stores):
    X = features(rows, stores)
    cases = rows["sales"].to_numpy(float)
    sold_out = rows["sold_out"].to_numpy(bool)
    last_sale_hour = rows["sellout_hour"].to_numpy(float)
    return {
        # a) Sales as demand: what most reports do.
        "sales as demand": fit(X, cases),
        # b) Sold out means "at least": the sold-out days only set a floor.
        "sold out = at least": fit(X, cases, sold_out),
        # c) Time of the last sale: scale up the sold-out days, then treat it as demand.
        "time of last sale": fit(X, demand_from_last_sale(cases, sold_out, last_sale_hour)),
        # d) Reference: train on the true demand. Only possible in a simulation.
        "true demand": fit(X, truth_rows["demand"].to_numpy(float)),
    }
```

## What I would not claim

- The data and the stores are simulated.
- I did not run XGBoost or LightGBM themselves (scikit-learn's gradient boosting stands in), nor neural networks or classical time-series models.
- My simulator builds demand the way the Poisson model assumes, so the comparison favors it. The tuning grids for forest and boosting were small.
- The Poisson assumption says day-to-day noise is milder than it is in my simulation. A model that allowed for spikier days might behave differently.
- The four treatments of a sold-out day are scored in Part 3.

## Summary

The data is simulated so that I can see what shoppers wanted on days the shelf was empty. The model is a store level multiplied by a weekend boost, a heat boost and a promotion boost, trained by finding the numbers that make the sales history most likely. The only thing I change is how a sold-out day is treated in training: as demand, as "at least", scaled up from the time of the last sale, or replaced by the truth as a reference.

Next, in Part 3: which of the four gets closest to the truth, and by how much.

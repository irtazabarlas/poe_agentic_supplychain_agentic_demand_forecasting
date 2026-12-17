# A simulated shelf: the data and the model

*Part 2 of 6. AI and agentic design patterns in the supply chain: setting up the experiment.*

## TL;DR

- In Part 1 I said a sold-out shelf hides demand. To measure how much, I need data where I know the hidden part.
- So the data is simulated: 73,100 rows, one per product per store per day. I made up the stores, so I know what shoppers wanted on every day.
- It has patterns I planted. Water sells far more in the heat and juice barely moves. Promotions arrive with summer. Weekend shelves run dry.
- The model is simple. Expected cases for a day are a store's usual level, times a weekend boost, a heat boost and a promotion boost. The whole thing is under 100 lines of Python.
- I try four ways of treating a sold-out day when training it. Each one changes a single line. Part 3 scores them.

## Where we are

In Part 1, a store sold out of water on a hot Sunday. Shoppers wanted 1,802 cases and the stores sold 1,497. The 305 missing cases are in no report.

The question is how much that distortion costs a forecast. Before I can answer it, I need two things: data where the missing cases are known, and a model to test. This part builds both. Part 3 runs the test.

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

## How to model this

A demand model answers one question: how many cases will this store sell of this product tomorrow? The inputs are the things a planner knows the evening before.

I kept the model simple on purpose. The expected number of cases for a day is built from four pieces:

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

## What I would not claim yet

- The data and the stores are simulated.
- The model is simple, and I have not tried the fancier ones.
- The Poisson assumption says day-to-day noise is milder than it is in my simulation. A model that allowed for spikier days might behave differently.
- I have scored nothing yet. That is Part 3.

## Summary

The data is simulated so that I can see what shoppers wanted on days the shelf was empty. The model is a store level multiplied by a weekend boost, a heat boost and a promotion boost, trained by finding the numbers that make the sales history most likely. The only thing I change is how a sold-out day is treated in training: as demand, as "at least", scaled up from the time of the last sale, or replaced by the truth as a reference.

Next, in Part 3: which of the four gets closest to the truth, and by how much.

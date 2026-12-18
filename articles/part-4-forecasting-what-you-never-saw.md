# Forecasting what you never saw

*Part 4 of 7. AI and agentic design patterns in the supply chain: forecasting when the data hides demand.*

## TL;DR

- Part 3 set up four versions of a demand model. They differ only in how a sold-out day is treated in training. This part scores them.
- Treating sales as demand left my forecast about 4% too low overall, and 6.6% too low on weekends.
- The shortfall is not a quirk of the Poisson model. Linear regression, random forest and gradient boosting, trained on sales, all ran 4% to 5% low too.
- Using the time of the last sale brought the error down to the level of a model trained on the true demand. That is a result on simulated data with a clean timestamp, so I would not take it at face value yet.
- Scored against recorded sales, the worst method looked the best. The books cannot see this problem.
- A single number is not enough to decide how much to ship, so I added a range. The cost of a lost sale against the cost of a leftover case sets how much of the range to cover: about 92% of days.

## Where we are

In Parts 2 and 3 I built a simulated set of stores, a simple demand model, and four ways of training it:

1. **Sales as demand.**
2. **Sold out means "at least".**
3. **Time of the last sale.**
4. **True demand,** as a reference that is only possible in a simulation.

Now I score them. At the end I add a range to the forecast, because an order needs more than an average.

## How I scored them

I trained on the training set from Part 2, the first 17 months, January 2024 to May 2025, and scored on the test set, the last 7, June to December 2025, which includes a summer. The test months were not used to choose or tune anything. A product sold out in a store on 17.7% of days in training and 17.3% in testing. The forecasts use the weather forecast, not the actual weather, because that is all a planner has the evening before.

## What the models learned

Before the scores, a check that the models find what I planted. I planted a weekend boost of 20% for water. Here is what each version learned for it, on the training months. (The longer version of the code that I used for the scores below agrees to within 0.1 point.)

```
Weekend effect for water (planted: +20%)
  sales as demand        +16.6%
  sold out = at least    +18.4%
  time of last sale      +20.5%
  true demand            +20.4%
```

The heat effect came back well in every version, 4.4% to 4.5% per degree against a planted 4.6%. The weekend is where the sold-out days did their damage. Weekend shelves run short, so the weekend boost looks smaller than it is.

## What the sold-out days cost

Now the scores. I scored each model against the true expected demand, which I can do because I made the data up.

![Bar chart of forecast versus true demand for each method on weekdays and weekends. Sales as demand is 2.7 percent low on weekdays and 6.6 percent low on weekends; the time-of-last-sale method is within half a percent](images/part4-bias.png)

Trained on raw sales, the forecast ran **4.0% below true demand**. On weekends it was 6.6% low. Treating a sold-out day as "at least" cut the gap roughly in half, to 2.0%. Using the time of the last sale left it at +0.2%.

The damage did not concentrate in heat waves. Forecasts were about as low on heat-wave days (4.3%) as on other days (3.9%), even though stores lost more demand in heat waves, 7.5% against 3.3%. A likely reason is that the model learns the effect of heat from all the ordinary warm days, so one hot week does not distort it much. That is untested.

The weekend result matches the first look at the data in Part 2. Weekend shelves run short, so stores lost 6.3% of weekend demand against 2.2% on weekdays, and that is where raw sales mislead most.

I repeated the whole experiment on the five independent validation sets from Part 2, five newly generated datasets that played no part in any choice. The order never changed. Treating sales as demand always did worst and "at least" came second. The time of last sale was always the best of the three real methods, within 0.1 points of the true-demand model.

## Is it the model, or the data?

A fair objection is that the 4% shortfall is a quirk of the Poisson model. So I took the four candidates from Part 3 with their frozen settings, trained each on sales and on true demand, and scored them on the test months and on the five independent datasets.

```
Bias against true demand, test months
                       trained on sales    trained on true demand
Linear regression           -4.8%                -1.0%
Log-linear Poisson          -4.0%                -0.1%
Random forest               -4.4%                -0.7%
Gradient boosting           -3.9%                +0.1%
7-day average               -2.9%                   -
```

Every family trained on sales ran 3.9% to 4.8% low. Every family trained on true demand landed within one point of zero. The five independent datasets agree: trained on sales, all four ran between 3.9% and 5.6% low, and trained on true demand, between 1.5% low and 0.1% high. The shortfall comes from the data, not from the model.

The families differ in accuracy, and most of all on hot days, where the training data is thinnest. Only 2.3% of training days reach 33°C.

```
                     error vs true demand       bias on days of 33°C and above
                     sales    true demand         sales      true demand
Linear regression     8.8%       8.1%            -13.6%         -9.6%
Log-linear Poisson    5.3%       3.5%             -4.2%         +0.6%
Random forest         9.5%       9.1%            -10.4%         -4.8%
Gradient boosting     6.3%       5.1%             -7.7%         -0.6%
7-day average        17.5%          -            -21.9%            -
```

The straight line cannot follow the curve of heat, and the two tree models have few hot days to learn from. The Poisson model has the lowest error and the smallest hot-day bias, and gradient boosting is second. On the independent datasets the order of average error was the same: 5.4% for Poisson, 6.7% for boosting, 9.4% for the straight line and 10.4% for the forest, all trained on sales.

I would read the gap between Poisson and boosting with care. The simulator builds demand the way the Poisson model assumes, so Poisson has a home advantage that real data would not give it. No test day is hotter than the hottest training day, which is 41°C, so the flat tail of the tree models is not tested here either. The finding that travels is the first one: the bias comes from the sold-out days, so no choice of model removes it.

## The books cannot see it

The usual way to check a forecast is to compare it with what sold. I did that too.

![Two dot plots of the same four methods. Scored against what really happened, error falls from 5.3 percent to 3.5 percent. Scored against recorded sales, error rises slightly from 19.4 percent to 19.8 percent](images/part4-two-ways-to-score.png)

Against the truth, error fell from 5.3% to 3.5% as the methods improved. Against recorded sales, it went the other way, from 19.4% to 19.8%. The model trained on raw sales looked best because it was trained to match raw sales. The gap was small, 0.3 to 0.5 points, but in all five datasets the true-demand model scored worse than the model that treated sales as demand.

That is a trap for any team that checks its forecast only against its own sales history. Day-to-day sales are noisy, about 19% off any forecast, and that noise hides this problem.

## Be careful with the best result

The time-of-last-sale method matched the true-demand model almost exactly. I would not read much into that yet. In my simulation, the last-sale time is recorded cleanly, and every store shares the same hourly pattern, because I designed it that way. In real stores, a restock, a closed door or a counter that was not scanned would blur the signal. The middle method needs fewer assumptions, so I would trust it first until I see real data.

## A forecast with a range

Everything so far gives one number per store-product-day: the expected demand. An order needs more than that, because the right amount to stock is not the average.

The idea is the newsvendor rule from inventory theory. If running short costs $6 a case and a case left over costs $0.50, it is worth covering about 92% of the days: $6 ÷ ($6 + $0.50) = 0.923. I made up both costs, and the article calls them assumptions wherever it uses them. A leftover case here is carried to the next day, not thrown away, so I count only the cost of keeping it for a night.

Covering 92% of days takes a measure of how jumpy demand is around the forecast. I model it as the forecast times a day-to-day wobble. A single number, `r`, sets how large the wobble is. Small `r` means jumpy days. I estimate `r` from the training months only, using the corrected demand from the method above, and then ask for the smallest number of cases that covers a given share of days.

```python
def estimate_dispersion(demand_estimate, mean):
    """How jumpy demand is around the forecast, from planner-visible data only.

    Demand is modeled as negative binomial: variance = mean + mean^2 / r.
    A small r means jumpy days. Solved by matching the observed variance.
    """
    excess = np.sum((demand_estimate - mean) ** 2 - mean)
    r = np.sum(mean ** 2) / excess if excess > 0 else 1000.0
    return float(np.clip(r, 1.0, 1000.0))


def quantile_level(mean, r, q):
    """Smallest number of cases that covers demand on a share q of days."""
    mean = np.asarray(mean, float)
    return nbinom.ppf(q, r, r / (r + mean)).astype(int)
```

The estimate came out at r = 21.6. The simulation uses 25, so the planner-visible estimate is close.

## What I would not claim

- The data and the stores are simulated.
- The family comparison used small tuning grids, and the simulator is built the way the Poisson model assumes, so its lead over gradient boosting is likely larger here than it would be on real data.
- The range assumes one fixed amount of day-to-day wobble for every store and product. Real demand may not behave that way.
- The best method depends on assumptions that real data may not meet.
- Both costs, $6 and $0.50, are made up.

## Summary

Sales are a poor stand-in for demand. Training on them left my forecast about 4% low overall and 6.6% low on weekends. Treating a sold-out day as "at least that much" helped, and using the time of the last sale helped more, though that result rests on assumptions I made. The shortfall comes from the data: four different model families trained on sales all ran low, and all four were close to right when trained on true demand. Checking forecasts against sales history cannot reveal the problem, and slightly favors the wrong model. The forecast also needs a range, and the costs of a lost sale and a leftover case say how much of it to cover.

Next, in Part 5: turn the forecast into an order, replay seven months on a digital twin of the shelf, and see where the saving comes from.

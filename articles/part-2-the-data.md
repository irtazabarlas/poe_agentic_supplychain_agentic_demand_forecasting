# A simulated shelf: the data

*Part 2 of 7. AI and agentic design patterns in the supply chain: the data, and how it is split.*

## TL;DR

- In Part 1 I said a sold-out shelf hides demand. To measure how much, I need data where I know the hidden part.
- So the data is simulated: 73,100 rows, one per product per store per day, for 20 stores, 5 products and 2 years. I made up the stores, so I know what shoppers wanted on every day.
- It has patterns I planted. Water sells far more in the heat and juice barely moves. Promotions arrive with summer. Weekend shelves run dry.
- For water, 2% to 3% of demand goes missing on ordinary days, and 11.2% above 35°C.
- Before any model sees the data, I split it in time order into a fit set, a selection set, a test set and five independent datasets. Each has one job.

## Where we are

In Part 1, a store sold out of water on a hot Sunday. Shoppers wanted 1,802 cases and the stores sold 1,497. The 305 missing cases are in no report.

The question is how much that distortion costs a forecast. Answering it takes two things: data where the missing cases are known, and a model to test. This part builds the first, and fixes the rules for splitting it. Part 3 chooses and builds the model.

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

**Promotions and summer arrive together.** Promotions ran on 16.5% of store-product-days. In summer it was 35.7%, in other months 10.0%. I built that in on purpose. When heat and promotions overlap, it is hard to say which one sold the extra cases. The model in Part 3 gives heat and promotion their own weights, and Part 4 checks what it learns.

**Weekends run dry.** A product sold out in a store on 17.6% of days. On weekdays it was 12% to 14%. On Saturday it was 29% and on Sunday 30%.

![Two charts. Left: share of days a product sold out in a store, 12 to 14 percent Monday to Friday and 29 and 30 percent on Saturday and Sunday. Right: histogram of the time of the last sale on sold-out days, rising from 14:00 to a peak near 19:00 and a spike at 22:00](images/part2-eda-sellouts.png)

The ordering rule I gave the stores ignores the day of the week. It fills the shelf to 1.4 times the average of the last seven days, and the last seven days include five quiet weekdays.

The right chart shows when the shelf ran out. The middle of the distribution is around 19:30, and 82% of sell-outs happened at 18:00 or later. The tall bar at the end is stores that ran out exactly at closing time, 1,849 of the 12,858 sold-out days. They lost 2.4% of what shoppers wanted, against 16.3% on days that ran out earlier. Remember this chart, because the last-sale time is the clue the third method uses.

**How much is missing?** Only the simulation can tell us.

![Bar chart of water wanted versus sold by temperature band. About 2 to 3 percent is missing in most bands, 4.4 percent at 30 to 35 degrees and 11.2 percent above 35 degrees](images/part2-eda-water-gap.png)

For water, 2% to 3% of demand goes missing on ordinary days. Above 35°C it is 11.2%. That is what the models have to see through.

## Splitting the data

Before any model is fit, I fix how the data is divided. Each piece has one job, and no piece has two.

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

## What I would not claim

- The data and the stores are simulated. The patterns are the ones I planted, and real demand has more of them.
- The selection months have no day at 33°C or above, so they cannot say how a model behaves in a heat wave.
- The independent datasets share the rules of the main one. They test whether a result is luck, not whether the rules are right.

## Summary

The data is simulated so that I can see what shoppers wanted on days the shelf was empty. It carries patterns I planted: heat, weekends and promotions, and the missing cases that pile up on hot days. I split it in time order before any model touches it: 14 months to fit, 3 months to choose and tune, 7 months to test, and five independent datasets that are never used to choose anything.

Next, in Part 3: which model, chosen against stated criteria, and how it is built.

# From forecast to order

*Part 4 of 6. AI and agentic design patterns in the supply chain: ordering from a forecast, and testing orders on a digital twin.*

## TL;DR

- Part 3 produced a forecast with a range. This part turns it into an order and asks whether a better forecast leads to a better decision.
- I built a digital twin of the shelf. Under today's ordering rule it reproduces the real stock and sales exactly, on all 21,400 store-product-days of the last seven months, so I trust it as a testing ground.
- I compared five ways to set the order. Ordering from a forecast cut cost by a third, from $287,000 to $192,000.
- Most of the saving came from using weather, weekday and promotion at all. Correcting for sold-out days added about 1%, and ordering from the forecast's range added about 1.3% more, rising to 3.2% when running short costs much more than a leftover case.
- I also built a check for one night's plan: it replays the plan against 2,000 possible demands and a +25% surprise, and sends back a plan that fails, with reasons.
- There is no agent in this part. These are the workers an agent will call in Part 5.

## Where we are

Part 3 ended with a forecast that is closer to the truth when it corrects for sold-out days, and a range around it. This part builds the rest of the analytics: a twin to test orders on, five ways to set the order, and a check on a night's plan.

In Part 5 I design an agent around these pieces, and in Part 6 I connect a real model to it. The agent has to call something exact, so the pieces come first.

## A digital twin of the shelf

The twin replays history with a different ordering policy. It uses the demand that really happened, which only a simulation can know. The rules are the ones from the pretend business. Each night the shelf is topped up to an order-up-to level. Cases left from the day before stay, because I cannot send them back. Sales are whatever is smaller, demand or stock.

```python
def run_twin(plan, demand, leftover0, recent_sales0):
    """Replay days with an ordering policy and the demand that really happened.

    plan            array (days x series) of order-up-to levels, or a function
                    f(day, last 7 days of sales) -> levels, for rules that react to sales
    demand          array (days x series) of what shoppers wanted
    leftover0       cases on the shelf before the first day
    recent_sales0   list of the 7 days of sales before the first day
    """
    days, n = demand.shape
    leftover, recent = leftover0.astype(float).copy(), list(recent_sales0)
    stock, sales = np.zeros((days, n)), np.zeros((days, n))
    for t in range(days):
        level = plan(t, recent) if callable(plan) else plan[t]
        # Order up to the level. We cannot send cases back, so leftover above it stays.
        stock[t] = np.maximum(leftover, np.maximum(level, 1))
        sales[t] = np.minimum(demand[t], stock[t])
        leftover = stock[t] - sales[t]
        recent = recent[1:] + [sales[t]]
    lost = demand - sales
    return {"stock": stock, "sales": sales, "lost": lost, "leftover": stock - sales}
```

Before using it, I checked it against reality. I ran today's ordering rule through the twin over the last seven months, 214 days across 100 store-products. The twin's stock and sales matched the real history on every one of the 21,400 store-product-days. That does not prove the twin is right about policies it has never seen. It does show the plumbing is right.

## Five ways to order, one fair test

I compared five ways to set the order level over those seven months. The costs are the assumed $6 per lost case and $0.50 per case left at close.

- **Today's rule.** Fill to 1.4 times the average of the last 7 days. It ignores weather, weekday and promotion.
- **Today's rule, buffer re-tuned.** The same rule, with its 1.4 replaced by the best single multiplier, which was 1.55.
- **A: average forecast, trained on raw sales,** times a tuned buffer.
- **B: average forecast, corrected for sold-out days,** times a tuned buffer.
- **C: cost-based range.** The corrected forecast, with the order set at the 92.3% point of its range.

I tuned the buffers for the rule, A and B by replaying the training months, which gave them the true demand. A planner could not do that, so this is a generous baseline. C is not tuned. Its quantile comes from the costs, and its range from planner-visible data.

![Stacked bars of total cost by policy, split into lost sales and cases left on the shelf. Today's rule is 287 thousand dollars, the re-tuned rule 265, A 196, B 195 and C 192](images/part4-policy-cost.png)

Today's rule cost $287,000 over the seven months. Plan C cost $192,000, a third less. The fill rate went from 96.4% to 98.9%, and stockout days fell from 14.6% to 6.7%. The shelf did not get fuller: the average leftover at close was 13.0 cases per store-product under today's rule and 13.6 under C. The saving is almost entirely fewer lost sales, from $148,000 to $47,000.

The more interesting question is where the saving came from.

![Horizontal bars of the savings from each step: re-tuning the buffer 21.9 thousand dollars, using weather, weekday and promotion 68.8 thousand, correcting for sold-out days 1.7 thousand, and ordering from the forecast's range 2.6 thousand](images/part4-savings-by-step.png)

- **Re-tuning today's buffer saved $21,900.** That is 8% for changing one number.
- **Using weather, weekday and promotion saved $68,800.** This is the big one. Today's rule ignores them, and the forecast does not.
- **Correcting for sold-out days saved $1,700.** About 1%.
- **Ordering from the range saved $2,600.** About 1.3% more.

This is the answer to the question the project started with, at least in this simulation. A better forecast did give a better decision, but most of the gain came from having a forecast that sees the weather and the weekend. The correction I spent all of Part 3 on moved the cost by about 1%.

Part of the reason is that the tuned buffer hides the bias. The model trained on raw sales runs about 4% low, and the tuned buffer for A is 1.45 against 1.40 for B. It makes up much of the difference. The correction is worth more when you cannot tune a buffer, and when you want to know what demand really is. Its value for the decision is small here.

The same pattern held on five freshly generated datasets. C beat today's rule by 31.7% to 34.8%. B beat A by 0.3% to 1.1%, and C beat B by 1.3% to 1.6%, every time.

The range matters more when running short is more expensive. I re-tuned everything under two other sets of costs:

```
                         $6 short,    $3 short,    $12 short,
total cost               $0.50 left   $1 left      $0.25 left
Today's rule              $287,000     $352,000     $366,000
A: raw sales              $196,000     $248,000     $135,000
B: corrected              $195,000     $247,000     $134,000
C: cost-based range       $192,000     $246,000     $130,000
C better than B by           1.3%         0.2%         3.2%
```

When a lost case costs 48 times a leftover case, the range saves 3.2% over a tuned average. When it costs 3 times as much, it saves 0.2%. The shape of the demand matters in the tail, and the tail matters when running short hurts.

I also checked whether the 92.3% in the formula is about right, by trying other points on the range:

```
quantile     total cost
0.80         $233,600
0.85         $208,200
0.90         $193,700
0.923        $192,100
0.95         $197,900
0.97         $212,700
0.99         $256,100
```

The cost-based point was the cheapest of the seven. The curve is shallow near the bottom, so 0.90 would have cost under 1% more.

## Checking a plan before it ships

The last piece is a check on one night's plan, and in Part 5 it sits behind a gate. It takes the plan, replays it against 2,000 possible demands drawn from the forecast's own range, and then against a stress case in which every demand is 25% larger, as if a heat wave had arrived that the forecast missed. It sends the plan back if the fill rate is below 95%, if the fill rate in the stress case is below 90%, or if the expected cost is higher than today's rule.

I ran it on one hard day, the heat-wave Saturday of July 5, 2025, across all 100 store-products, on three plans.

```
Plan                                    Fill rate   In a +25% surprise   Expected cost   Verdict
Order the average forecast, no buffer       90.4%            77.7%             $3,626      send back
A: tuned buffer on raw-sales forecast       98.7%            93.1%             $1,512      accept
C: cost-based range                         98.9%            93.8%             $1,496      accept
Today's rule, for comparison                                                   $4,969
```

The first plan is the one a keen analyst might send: order exactly what the model expects. It is cheaper than today's rule, and it still gets sent back, with the reasons attached: fill rate of 90.4% is below 95%, and 77.7% in the stress case is below 90%. A and C both pass.

The check has a weakness. It draws its demands from the forecast's own range, so a forecast that is wrong in the same way as the check would pass its own plan. The stress case covers some of that. It does not cover all of it.

## What I would not claim

- The data, the costs and the stores are all made up.
- The tuned buffers saw the true demand on the training months, so A, B and the re-tuned rule are stronger baselines than a real planner would have.
- The twin matches history under today's rule. It has not been checked against anything else.
- The plan check draws from the forecast's own range.
- I have not built the truck-loading step or the plant plan. The supply limit is still given.

## Summary

I built a digital twin of the shelf and checked it against seven months of history: under today's rule it matched every store-product-day. In the twin, ordering from a forecast cut cost by a third. Most of that came from seeing weather, weekday and promotion. Correcting for sold-out days added about 1%, and ordering from the forecast's range another 1.3%, rising to 3.2% when running short costs much more than a leftover case. I also built a check that replays a night's plan against many possible demands and a surprise, and sends back plans that fail.

Next, in Part 5: how to design the agent that sits on top of these pieces, with five architectures, three tests to choose between them, and the rules that must live in code.

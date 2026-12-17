# Sold out is not the same as demand

*Part 1 of 6. AI and agentic design patterns in the supply chain, starting with the problem.*

## TL;DR

- I am using one supply chain problem to study AI and agentic design patterns.
- The problem: how many drinks to send to each store when the weather and promotions keep changing demand.
- Sales data misleads. A sold-out shelf records what was stocked, not what people wanted.
- A better forecast is only half the job. The order also depends on what each mistake costs.
- My data is simulated, and I have not built the agents yet. This series is me working it out.

## Why I am writing this series

I want to learn how AI and agentic design patterns work on a real kind of problem, not a toy chat demo. I picked the supply chain because decisions there have clear consequences. A shelf is empty or it isn't.

By an agentic design pattern, I mean a repeatable way of arranging a language model, software tools and people to get a job done. One model calling a forecasting tool is a simple example. A planner approving what an agent suggests is another.

Before adding agents, I need to understand the job. That is what this first part is about.

## The problem

Picture the first Sunday of a heat wave. By mid-afternoon a neighborhood store has no water left. A shopper shrugs and walks out. Nobody writes that down.

![A neighborhood store on a hot afternoon with an empty drinks shelf where the water should be, while other drinks remain on nearby shelves](images/empty-water-shelf.png)

*Illustration generated with AI.*

That evening the system records what the store sold. It records nothing about what the store could have sold. Next week, a forecast reads that number and treats it as what people wanted.

I built a small simulated beverage business to study this: 20 stores, 5 products and 2 years of daily records. On one hot Sunday, shoppers wanted 1,802 cases of water across the 20 stores. The stores sold 1,497.

![Line chart of water cases wanted and water cases sold across 20 stores over twelve days, with the gap widest on the first day of a heat wave](images/wanted-vs-sold.png)

*Simulated data. I know what shoppers wanted only because I made them up. A real store sees just the lower line.*

Those 305 missing cases are not in any sales report.

## Where the decisions are

Drinks move from a plant to a distribution center, onto trucks, onto a shelf and into someone's hands. At each step, somebody has to decide how much, before they know what will happen.

![Flow from plant to distribution center to truck to store shelf to shopper, with the decision made at each step](images/supply-chain-flow.png)

The order goes in tonight. The truck arrives tomorrow morning. The weather does what it likes.

Both mistakes cost money. If I send too little, I lose sales and maybe a customer. If I send too much, cases sit in the back room, using space and cash that another product needed.

## Why more data does not fix it

My first instinct would be to collect more history and train a better model. That helps less than I would expect, because the history is bent.

The name for this is **censored demand**. When stock runs out, the record shows the stock, not the demand. The busiest days are the ones I most need to learn from, and they are the ones I see least clearly.

![Loop: the shelf sells out, sales record only what was stocked, the forecast learns too low a number, and the next order is too small](images/censored-demand-loop.png)

In my simulation, with a simple ordering rule, a product sold out in a store on 18% of days. During heat waves it was 30%.

## A good forecast is not yet a good decision

Say I fix the data and predict average demand perfectly. Should I stock the average?

Usually not. On many days people will want more than average, and I will run short. Whether I can live with that depends on the costs. If running out hurts much more than a few extra cases, I should carry more than the average. If leftovers are the expensive part, I should carry less.

The forecast feeds the decision. It does not make it.

## How I plan to solve it

I start at the decision and work backwards.

![Five steps: name the decision, price the mistakes, estimate demand, test in a simulator, prove it and keep people in charge](images/solution-steps.png)

**1. Name the decision.** Who orders, how often, and when does the truck arrive? A model that answers some other question will be ignored.

**2. Price the mistakes.** What does a missing case cost, and what does a leftover case cost? I would rather have rough numbers the business agrees with than precise ones nobody believes.

**3. Estimate demand, not sales.** A sold-out day means "at least this much." The time the last case sold hints at how much more was wanted.

**4. Test in a simulator.** Replay hot weeks and promotions with different ordering rules before any store depends on them. Count empty shelves, leftover cases and cost.

**5. Prove it, and keep people in charge.** A planner may know about a street festival that the data does not. Let them override, record why, and compare old and new fairly.

## Where the agents come in

My starting view is that the arithmetic belongs in ordinary models and optimizers. Agents are useful around them: gathering context, reading a planner's note, running a scenario, explaining a recommendation and asking for approval. I want to test that view, not assume it.

- **Part 2:** the simulated data and a simple demand model, and four ways of training it.
- **Part 3:** estimating demand when the shelf was empty, and giving the forecast a range.
- **Part 4:** turning a forecast into an order, and testing it on a digital twin of the shelf.
- **Part 5:** designing the agent: five architectures, how to choose between them, and the rules that must live in code. Patterns: one lead agent handing work to specialist tools, and a check no one can skip.
- **Part 6:** connecting a language model as the lead agent, then proving it worked. Patterns: human approval, guardrails and remembering past overrides.

## Summary

A sold-out shelf hides demand, so a model trained on sales can learn the wrong number. Even a correct forecast does not say how much to send; the costs of running short and running over do. So I will start from the decision, estimate real demand, test in a simulator, and add agents where they help people decide.

One lesson I learned the hard way: talk to the people who make the decision before modeling it. I have not yet spoken to a beverage distributor, so the planner, dispatcher and store manager in this series are my assumptions. If you do one of these jobs, tell me what I got wrong.

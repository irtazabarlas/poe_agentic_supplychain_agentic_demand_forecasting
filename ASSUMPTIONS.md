# Assumptions

No real bottler was interviewed. Everything here is assumed, and anything published must say so.

## Who decides what

| Role | Decides | Sees | Would distrust |
|------|---------|------|----------------|
| Demand planner | Expected cases by store and product | Past sales, promotion calendar, weather forecast | A forecast that ignores a promotion they know about |
| Dispatcher | What goes on the truck | Orders, stock at the distribution center, truck space | A plan that does not fit the truck |
| Store manager | Accepts or changes the order | Shelf and back room | Running out on a weekend, or a back room full of cases |

## Rules of the pretend business

- Stores open 07:00 to 22:00.
- A delivery arrives each morning. Unsold cases carry over (beverages keep).
- **Current ordering rule:** fill each store to 1.4 times its average daily sales of the last 7 days. It ignores weather, weekday and promotions.
- The distribution center never runs short in the history. Supply and truck limits apply later, in the simulator.
- Promotions run for a week, by region and product, and are scheduled more often in summer.
- `temp_c` is known only after the day. A forecast may use `temp_forecast_c` only.

## What the data hides on purpose

| Planted truth | Why | Used by |
|---------------|-----|---------|
| Real demand on sold-out days | Sales are not demand | Module 1 |
| Weather sensitivity by product | Water reacts to heat far more than juice | Module 1 |
| Promotion lift by product | Summer scheduling makes the simple comparison too high | Module 4 |

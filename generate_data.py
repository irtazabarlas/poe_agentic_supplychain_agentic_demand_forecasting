"""Synthetic data for Cold Shelf.

Writes two files:
  data/observed.csv  what a planner would see (safe to train on)
  data/truth.csv     what really happened (only for scoring)

Run: python3 generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START, END = "2024-01-01", "2025-12-31"
N_STORES = 20
ORDER_FACTOR = 1.4  # current rule: stock = 1.4 x average sales of last 7 days

# base: cases per day at an average store on an 18 C weekday
# heat: demand growth per degree C above 18
# lift: extra demand during a promotion
# weekend: Saturday and Sunday multiplier
PRODUCTS = {
    "water":        {"base": 30, "heat": 0.045, "lift": 0.25, "weekend": 1.20},
    "cola":         {"base": 40, "heat": 0.012, "lift": 0.45, "weekend": 1.35},
    "sports_drink": {"base": 15, "heat": 0.035, "lift": 0.35, "weekend": 1.30},
    "juice":        {"base": 12, "heat": 0.004, "lift": 0.30, "weekend": 1.15},
    "iced_tea":     {"base": 14, "heat": 0.025, "lift": 0.40, "weekend": 1.20},
}

# Share of a day's demand in each opening hour, 07:00 to 22:00 (lunch and evening peaks)
HOURLY = np.array([3, 4, 5, 6, 8, 10, 8, 6, 6, 8, 11, 10, 7, 5, 3], dtype=float)
CUMULATIVE = np.concatenate([[0], np.cumsum(HOURLY / HOURLY.sum())])
CLOCK = np.arange(7, 23)


def weather(dates, rng):
    """Daily temperature with a few planted heat waves each summer."""
    doy = dates.dayofyear.to_numpy()
    season = 18 + 11 * np.sin(2 * np.pi * (doy - 105) / 365)
    noise = np.zeros(len(dates))
    for t in range(1, len(dates)):
        noise[t] = 0.6 * noise[t - 1] + rng.normal(0, 2.0)
    heat_wave = np.zeros(len(dates), dtype=bool)
    for year in sorted(set(dates.year)):
        for month in (6, 7, 8):
            first = dates.get_loc(pd.Timestamp(year, month, 1))
            start = first + rng.integers(0, 22)
            heat_wave[start:start + rng.integers(4, 8)] = True
    temp = season + noise + 7 * heat_wave
    forecast = temp + rng.normal(0, 1.5, len(dates))
    return temp.round(1), forecast.round(1), heat_wave


def promotions(dates, rng):
    """One flag per (region, product, day). More likely in summer, on purpose."""
    weeks = np.arange(len(dates)) // 7
    flags = {}
    for region in ("north", "south"):
        for product in PRODUCTS:
            weekly = np.zeros(weeks.max() + 1, dtype=bool)
            for w in range(len(weekly)):
                summer = dates[w * 7].month in (6, 7, 8)
                weekly[w] = rng.random() < (0.35 if summer else 0.10)
            flags[region, product] = weekly[weeks]
    return flags


def sellout_hour(stock, demand, rng):
    """Clock time of the last case sold, with some day-to-day noise."""
    share = np.clip(stock / demand + rng.normal(0, 0.06), 0.02, 1.0)
    return round(float(np.interp(share, CUMULATIVE, CLOCK)), 1)


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END)
    temp, temp_forecast, heat_wave = weather(dates, rng)
    promo = promotions(dates, rng)
    observed, truth = [], []

    for s in range(N_STORES):
        store = f"S{s + 1:02d}"
        region = "north" if s < N_STORES // 2 else "south"
        size = rng.lognormal(0, 0.35)

        for product, p in PRODUCTS.items():
            stock = 0
            recent = [p["base"] * size] * 7
            for t, date in enumerate(dates):
                on_promo = bool(promo[region, product][t])
                weekend = p["weekend"] if date.dayofweek >= 5 else 1.0
                no_promo = p["base"] * size * weekend * np.exp(p["heat"] * (temp[t] - 18))
                mean = no_promo * (1 + p["lift"] * on_promo)
                demand = int(rng.poisson(mean * rng.gamma(25, 1 / 25)))

                # morning delivery tops the shelf up to the current rule's target
                target = int(np.ceil(ORDER_FACTOR * np.mean(recent)))
                stock = max(stock, target, 1)
                sales = min(demand, stock)
                sold_out = sales == stock

                observed.append({
                    "date": date, "store_id": store, "region": region, "product": product,
                    "on_promo": on_promo, "temp_c": temp[t], "temp_forecast_c": temp_forecast[t],
                    "stock_start": stock, "sales": sales, "sold_out": sold_out,
                    "sellout_hour": sellout_hour(stock, demand, rng) if sold_out else np.nan,
                })
                truth.append({
                    "date": date, "store_id": store, "product": product,
                    "demand": demand, "lost_sales": demand - sales,
                    "mean_demand": round(mean, 2), "mean_without_promo": round(no_promo, 2),
                    "heat_wave": bool(heat_wave[t]),
                })

                stock -= sales
                recent = recent[1:] + [sales]

    return pd.DataFrame(observed), pd.DataFrame(truth)


if __name__ == "__main__":
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    observed, truth = generate()
    observed.to_csv(out / "observed.csv", index=False)
    truth.to_csv(out / "truth.csv", index=False)
    print(f"Wrote {len(observed):,} rows to {out}")

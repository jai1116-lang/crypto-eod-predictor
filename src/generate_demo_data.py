"""
generate_demo_data.py
-----------------------
Generates SYNTHETIC hourly + daily price series and sentiment series
(for crypto, single stocks, and the stock screener universe) so all the
pipelines can be run and reviewed with `--demo` and no internet
connection or live API access.

This does NOT hit any live API. For real, live predictions, run the
other scripts without --demo (needs internet).

Usage:
    python src/generate_demo_data.py
"""

import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "cache")


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    rng = np.random.default_rng(7)

    now = pd.Timestamp.now(tz=NY).floor("h")
    start = now - pd.Timedelta(days=90)
    hours = pd.date_range(start, now, freq="h", tz=NY)

    price = np.zeros(len(hours))
    price[0] = 65000.0
    sentiment_by_hour = np.zeros(len(hours))
    for i in range(1, len(hours)):
        sentiment_by_hour[i] = np.clip(
            0.9 * sentiment_by_hour[i - 1] + rng.normal(0, 1.2), -8, 8
        )
        drift = 0.00006 * sentiment_by_hour[i]
        price[i] = price[i - 1] * (1 + drift + rng.normal(0, 0.006))

    price_df = pd.DataFrame({"timestamp": hours.tz_convert("UTC"), "price": price.round(2)})
    price_df.to_csv(os.path.join(CACHE_DIR, "demo_hourly_price.csv"), index=False)

    tone_df = pd.DataFrame({"timestamp_ny": hours, "tone": sentiment_by_hour})
    tone_df["date"] = tone_df["timestamp_ny"].dt.date
    daily_tone = tone_df.groupby("date", as_index=False)["tone"].mean()
    daily_tone.to_csv(os.path.join(CACHE_DIR, "demo_tone_daily.csv"), index=False)

    current_price = float(price[-1])
    current_sentiment = float(sentiment_by_hour[-24:].mean())

    meta = pd.DataFrame(
        [{"current_price": current_price, "current_sentiment": current_sentiment}]
    )
    meta.to_csv(os.path.join(CACHE_DIR, "demo_meta.csv"), index=False)

    headlines = pd.DataFrame(
        [
            {"title": "Bitcoin holds steady as traders eye Fed commentary", "domain": "example-news.com", "tone": 1.2},
            {"title": "Analysts split on near-term crypto direction", "domain": "example-markets.com", "tone": -0.4},
            {"title": "On-chain activity ticks up for major tokens", "domain": "example-chain.com", "tone": 2.1},
        ]
    )
    headlines.to_csv(os.path.join(CACHE_DIR, "demo_headlines.csv"), index=False)

    # --- Longer daily series, for the 3-day / week / month forecasts ---
    daily_dates = pd.date_range(now.date() - pd.Timedelta(days=400), now.date(), freq="D")
    n_days = len(daily_dates)
    daily_price = np.zeros(n_days)
    daily_price[0] = 45000.0
    daily_sentiment = np.zeros(n_days)
    for i in range(1, n_days):
        daily_sentiment[i] = np.clip(0.85 * daily_sentiment[i - 1] + rng.normal(0, 6), -45, 45)
        drift = 0.0003 * (daily_sentiment[i] / 45)
        daily_price[i] = daily_price[i - 1] * (1 + drift + rng.normal(0, 0.028))
    daily_price = daily_price * (current_price / daily_price[-1])

    daily_price_df = pd.DataFrame({"date": daily_dates.date, "price": daily_price.round(2)})
    daily_price_df.to_csv(os.path.join(CACHE_DIR, "demo_daily_price.csv"), index=False)

    daily_sentiment_df = pd.DataFrame({"date": daily_dates.date, "tone": daily_sentiment.round(1)})
    daily_sentiment_df.to_csv(os.path.join(CACHE_DIR, "demo_daily_sentiment.csv"), index=False)

    # --- Stock demo data (trading-day-spaced, VIX-style sentiment) ---
    stock_dates = pd.bdate_range(now.date() - pd.Timedelta(days=260), now.date())
    n_stock = len(stock_dates)
    stock_price = np.zeros(n_stock)
    stock_price[0] = 180.0
    stock_vix_tone = np.zeros(n_stock)
    for i in range(1, n_stock):
        stock_vix_tone[i] = np.clip(0.88 * stock_vix_tone[i - 1] + rng.normal(0, 4), -50, 50)
        drift = 0.00015 * (stock_vix_tone[i] / 50)
        stock_price[i] = stock_price[i - 1] * (1 + drift + rng.normal(0, 0.014))
    stock_current_price = float(stock_price[-1])
    stock_current_sentiment = float(stock_vix_tone[-5:].mean())

    stock_price_df = pd.DataFrame({"date": stock_dates.date, "price": stock_price.round(2)})
    stock_price_df.to_csv(os.path.join(CACHE_DIR, "demo_stock_price.csv"), index=False)

    stock_sentiment_df = pd.DataFrame({"date": stock_dates.date, "tone": stock_vix_tone.round(1)})
    stock_sentiment_df.to_csv(os.path.join(CACHE_DIR, "demo_stock_sentiment.csv"), index=False)

    stock_meta = pd.DataFrame(
        [{"current_price": stock_current_price, "current_sentiment": stock_current_sentiment}]
    )
    stock_meta.to_csv(os.path.join(CACHE_DIR, "demo_stock_meta.csv"), index=False)

    stock_headlines = pd.DataFrame(
        [
            {"title": "Markets steady ahead of earnings season", "domain": "example-markets.com", "tone": 0.8},
            {"title": "Analysts weigh in on sector rotation trends", "domain": "example-finance.com", "tone": -0.2},
            {"title": "Consumer spending data beats expectations", "domain": "example-econ.com", "tone": 1.5},
        ]
    )
    stock_headlines.to_csv(os.path.join(CACHE_DIR, "demo_stock_headlines.csv"), index=False)

    # --- Demo universe (varied per-ticker drift, for the screener demo) ---
    demo_tickers = [
        ("DEMOBULL1", 0.0018), ("DEMOBULL2", 0.0013), ("DEMOBULL3", 0.0009),
        ("DEMOFLAT1", 0.0001), ("DEMOFLAT2", -0.0001), ("DEMOFLAT3", 0.0002),
        ("DEMOBEAR1", -0.0009), ("DEMOBEAR2", -0.0014), ("DEMOBEAR3", -0.0019),
        ("DEMOFLAT4", 0.00005),
    ]
    universe_rows = []
    for ticker, drift in demo_tickers:
        price = np.zeros(n_stock)
        price[0] = 100.0
        for i in range(1, n_stock):
            price[i] = price[i - 1] * (1 + drift + rng.normal(0, 0.012))
        for d, p in zip(stock_dates.date, price):
            universe_rows.append({"ticker": ticker, "date": d, "price": round(float(p), 2)})

    universe_df = pd.DataFrame(universe_rows)
    universe_df.to_csv(os.path.join(CACHE_DIR, "demo_universe_prices.csv"), index=False)

    print(f"Wrote demo data to {CACHE_DIR} (crypto current_price=${current_price:,.2f}, "
          f"stock current_price=${stock_current_price:,.2f}, universe: {len(demo_tickers)} tickers)")


if __name__ == "__main__":
    main()

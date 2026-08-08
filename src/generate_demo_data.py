"""
generate_demo_data.py
-----------------------
Generates a SYNTHETIC hourly price series + daily news-tone series so
the pipeline can be run and reviewed with `--demo` and no internet
connection or live API access.

This does NOT hit CoinGecko or GDELT. For a real, live prediction, run
predict_eod.py without --demo (needs internet).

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
        # sentiment as a mildly autocorrelated series in [-8, 8]
        sentiment_by_hour[i] = np.clip(
            0.9 * sentiment_by_hour[i - 1] + rng.normal(0, 1.2), -8, 8
        )
        drift = 0.00006 * sentiment_by_hour[i]  # sentiment nudges drift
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

    print(f"Wrote demo data to {CACHE_DIR} (current_price=${current_price:,.2f})")


if __name__ == "__main__":
    main()

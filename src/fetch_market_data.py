"""
fetch_market_data.py
---------------------
Pulls LIVE crypto price data from CoinGecko's free public API
(no API key required, rate-limited to ~10-30 calls/min on the free tier).

Two things are fetched:
  - current price (right now)
  - hourly price history for the trailing N days (CoinGecko auto-returns
    hourly granularity for any request between 2 and 90 days)

Docs: https://docs.coingecko.com/reference/coins-id-market-chart
"""

import time
import requests
import pandas as pd

BASE_URL = "https://api.coingecko.com/api/v3"


def get_current_price(coin_id: str, vs_currency: str = "usd") -> float:
    r = requests.get(
        f"{BASE_URL}/simple/price",
        params={"ids": coin_id, "vs_currencies": vs_currency},
        timeout=15,
    )
    r.raise_for_status()
    return r.json()[coin_id][vs_currency]


def get_hourly_history(coin_id: str, days: int = 90, vs_currency: str = "usd") -> pd.DataFrame:
    """Returns a DataFrame with columns [timestamp (UTC, tz-aware), price]."""
    r = requests.get(
        f"{BASE_URL}/coins/{coin_id}/market_chart",
        params={"vs_currency": vs_currency, "days": days},
        timeout=30,
    )
    r.raise_for_status()
    prices = r.json()["prices"]  # [[unix_ms, price], ...]
    df = pd.DataFrame(prices, columns=["timestamp", "price"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def get_coin_list_hint():
    """CoinGecko coin ids are lowercase slugs, e.g. 'bitcoin', 'ethereum',
    'solana', 'dogecoin' -- not ticker symbols. Full list: {BASE_URL}/coins/list
    """
    return f"{BASE_URL}/coins/list"


if __name__ == "__main__":
    price = get_current_price("bitcoin")
    print(f"BTC live price: ${price:,.2f}")
    hist = get_hourly_history("bitcoin", days=7)
    print(hist.tail())

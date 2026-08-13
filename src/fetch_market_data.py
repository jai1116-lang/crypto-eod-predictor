"""
fetch_market_data.py
---------------------
Pulls LIVE crypto price data from CoinGecko's free public API.

Notes on CoinGecko's free tier (learned the hard way):
  - No API key needed for most calls, but longer `days` ranges on
    /market_chart can return 401 Unauthorized without one. Default
    history windows here are kept at 180 days, which works without a
    key. If you sign up for a free CoinGecko "Demo" API key
    (coingecko.com/en/api -> free plan), set it as an environment
    variable and it'll be used automatically:
        export COINGECKO_API_KEY=your_key_here
  - Rate limits are tight (roughly 5-15 calls/min on the free tier) and
    return 429 Too Many Requests. All calls here retry with backoff
    instead of failing immediately.

Docs: https://docs.coingecko.com/reference/coins-id-market-chart
"""

import os
import time
import requests
import pandas as pd

BASE_URL = "https://api.coingecko.com/api/v3"
API_KEY = os.environ.get("COINGECKO_API_KEY")


def _headers():
    return {"x-cg-demo-api-key": API_KEY} if API_KEY else {}


def _get_with_retry(url, params, max_retries=4, base_delay=8):
    last_error = None
    for attempt in range(max_retries):
        r = requests.get(url, params=params, headers=_headers(), timeout=30)
        if r.status_code == 429:
            wait = base_delay * (2 ** attempt)
            print(f"  CoinGecko rate-limited, waiting {wait}s before retry...")
            time.sleep(wait)
            last_error = requests.exceptions.HTTPError("429 rate limited")
            continue
        if r.status_code == 401:
            raise requests.exceptions.HTTPError(
                "401 Unauthorized from CoinGecko -- the requested date range likely needs "
                "a free API key. Try a smaller `days` value, or set COINGECKO_API_KEY "
                "(sign up free at coingecko.com/en/api)."
            )
        r.raise_for_status()
        return r
    raise last_error


def get_current_price(coin_id: str, vs_currency: str = "usd") -> float:
    r = _get_with_retry(
        f"{BASE_URL}/simple/price",
        {"ids": coin_id, "vs_currencies": vs_currency},
    )
    return r.json()[coin_id][vs_currency]


def get_hourly_history(coin_id: str, days: int = 90, vs_currency: str = "usd") -> pd.DataFrame:
    """Returns a DataFrame with columns [timestamp (UTC, tz-aware), price]."""
    r = _get_with_retry(
        f"{BASE_URL}/coins/{coin_id}/market_chart",
        {"vs_currency": vs_currency, "days": days},
    )
    prices = r.json()["prices"]
    df = pd.DataFrame(prices, columns=["timestamp", "price"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def get_daily_history(coin_id: str, days: int = 180, vs_currency: str = "usd") -> pd.DataFrame:
    """Returns a DataFrame with columns [date, price] -- one closing price
    per day for the trailing `days` days. Default of 180 stays within
    what CoinGecko's free tier allows without an API key; pass a larger
    `days` if you've set COINGECKO_API_KEY."""
    r = _get_with_retry(
        f"{BASE_URL}/coins/{coin_id}/market_chart",
        {"vs_currency": vs_currency, "days": days},
    )
    prices = r.json()["prices"]
    df = pd.DataFrame(prices, columns=["timestamp", "price"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["date"] = df["timestamp"].dt.date
    daily = df.groupby("date", as_index=False)["price"].last()
    return daily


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

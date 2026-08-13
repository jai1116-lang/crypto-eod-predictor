"""
fetch_stock_market_data.py
----------------------------
Pulls LIVE stock price data via yfinance (free, no API key, wraps Yahoo
Finance). Requires the `yfinance` package -- see requirements.txt.

Note on trading days: unlike crypto, stock data only has rows for actual
trading days (no weekends/holidays). That's handled naturally here --
"7 days of momentum" ends up meaning 7 TRADING days (~9-10 calendar
days), which is the economically correct way to measure it for equities.
"""

import pandas as pd
import yfinance as yf


def get_current_price(ticker: str) -> float:
    t = yf.Ticker(ticker)
    price = t.fast_info.get("lastPrice") if hasattr(t, "fast_info") else None
    if price:
        return float(price)
    hist = t.history(period="5d")
    if hist.empty:
        raise ValueError(f"No price data returned for {ticker}")
    return float(hist["Close"].iloc[-1])


def get_daily_history(ticker: str, days: int = 180) -> pd.DataFrame:
    """Returns a DataFrame with columns [date, price] -- one closing
    price per TRADING day for roughly the trailing `days` calendar days
    (weekends/holidays are simply absent, as with any stock data)."""
    t = yf.Ticker(ticker)
    period = f"{max(days, 30)}d"
    hist = t.history(period=period, interval="1d")
    if hist.empty:
        raise ValueError(f"No historical data returned for {ticker}")
    hist = hist.reset_index()
    date_col = "Date" if "Date" in hist.columns else hist.columns[0]
    df = pd.DataFrame({
        "date": pd.to_datetime(hist[date_col]).dt.date,
        "price": hist["Close"].astype(float),
    })
    return df


def get_bulk_daily_history(tickers: list, days: int = 180) -> dict:
    """Fetches daily history for MANY tickers in one batched request
    (much faster and far less likely to hit rate limits than calling
    get_daily_history in a loop). Returns {ticker: DataFrame[date, price]}
    -- tickers with no usable data are simply omitted from the result."""
    period = f"{max(days, 30)}d"
    raw = yf.download(
        tickers=" ".join(tickers),
        period=period,
        interval="1d",
        group_by="ticker",
        threads=True,
        progress=False,
    )

    results = {}
    for ticker in tickers:
        try:
            if len(tickers) == 1:
                sub = raw
            else:
                sub = raw[ticker]
            sub = sub.dropna(subset=["Close"]).reset_index()
            if sub.empty:
                continue
            date_col = "Date" if "Date" in sub.columns else sub.columns[0]
            results[ticker] = pd.DataFrame({
                "date": pd.to_datetime(sub[date_col]).dt.date,
                "price": sub["Close"].astype(float),
            })
        except (KeyError, Exception):
            continue
    return results


if __name__ == "__main__":
    price = get_current_price("AAPL")
    print(f"AAPL live price: ${price:,.2f}")
    hist = get_daily_history("AAPL", days=30)
    print(hist.tail())

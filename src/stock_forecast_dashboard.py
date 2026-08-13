"""
stock_forecast_dashboard.py
------------------------------
Single/fixed-list stock lookup tool -- for scanning a whole universe
and ranking gainers/losers, use stock_screener.py instead. This script
is for checking one specific ticker (or a small fixed watchlist) the
same way forecast_dashboard.py does for crypto.

Usage:
    python src/stock_forecast_dashboard.py --ticker AAPL
    python src/stock_forecast_dashboard.py --top5
    python src/stock_forecast_dashboard.py --top5 --demo

IMPORTANT: same disclaimers as the crypto dashboard apply -- this is a
research/portfolio project, not investment advice. See the dashboard's
own legend and "About this model" sections.
"""

import argparse
import os
import time
import webbrowser
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from forecast_core import build_daily_table, train_and_predict, make_forecast_chart, build_dashboard, HORIZONS
from fetch_stock_market_data import get_current_price, get_daily_history
from fetch_stock_sentiment import get_daily_tone_timeline, get_current_sentiment, get_recent_headlines

NY = ZoneInfo("America/New_York")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

TOP5 = [
    "AAPL",  # Apple -- big tech
    "JPM",   # JPMorgan Chase -- financials
    "XOM",   # Exxon Mobil -- energy
    "JNJ",   # Johnson & Johnson -- healthcare
    "WMT",   # Walmart -- consumer staples/retail
]
# Edit the list above anytime you want a different lineup -- any valid
# ticker symbol yfinance recognizes works.


def run_ticker(ticker: str, demo: bool = False, history_days: int = 180):
    print(f"  {ticker.upper():<8s}", end="", flush=True)

    if demo:
        cache = os.path.join(os.path.dirname(__file__), "..", "data", "cache")
        daily_price = pd.read_csv(os.path.join(cache, "demo_stock_price.csv"), parse_dates=["date"])
        daily_price["date"] = daily_price["date"].dt.date
        daily_sentiment = pd.read_csv(os.path.join(cache, "demo_stock_sentiment.csv"), parse_dates=["date"])
        daily_sentiment["date"] = daily_sentiment["date"].dt.date
        meta = pd.read_csv(os.path.join(cache, "demo_stock_meta.csv")).iloc[0]
        current_price = float(meta["current_price"])
        current_sentiment = float(meta["current_sentiment"])
        headlines = pd.read_csv(os.path.join(cache, "demo_stock_headlines.csv")).to_dict("records")
    else:
        current_price = get_current_price(ticker)
        daily_price = get_daily_history(ticker, days=history_days)
        daily_sentiment = get_daily_tone_timeline(ticker, days=history_days)
        current_sentiment = get_current_sentiment(ticker)
        headlines = get_recent_headlines(ticker, max_records=5)

    table = build_daily_table(daily_price, daily_sentiment)
    horizon_results = train_and_predict(table, current_price, current_sentiment)

    moves = []
    for label, _ in HORIZONS:
        r = horizon_results.get(label)
        moves.append(f"{label} {r['pct_move']*100:+.1f}%" if r else f"{label} n/a")
    print(f"${current_price:>10,.2f}   " + "   ".join(moves))

    chart_b64 = make_forecast_chart(ticker, table, current_price, horizon_results)

    return {
        "symbol": ticker,
        "current_price": current_price,
        "sentiment": current_sentiment,
        "horizons": horizon_results,
        "headlines": headlines,
        "chart_b64": chart_b64,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default=None, help="Single stock ticker, e.g. AAPL")
    parser.add_argument("--top5", action="store_true", help="Run the default 5-ticker mix")
    parser.add_argument("--demo", action="store_true", help="Use bundled synthetic data, no internet required")
    args = parser.parse_args()

    if args.top5:
        tickers = TOP5
    elif args.ticker:
        tickers = [args.ticker.upper()]
    else:
        tickers = ["AAPL"]

    mode = "DEMO" if args.demo else "LIVE"
    now_str = datetime.now(NY).strftime("%Y-%m-%d %H:%M %Z")
    print(f"\nStock Forecast Dashboard — {mode} run, {now_str}")
    print(f"{'TICKER':<8s}{'PRICE':>12s}   3-DAY / 1-WEEK / 1-MONTH MOVE")
    print("-" * 64)

    results = []
    for i, ticker in enumerate(tickers):
        try:
            results.append(run_ticker(ticker, demo=args.demo))
        except Exception as e:
            print(f"failed ({e})")
        if i < len(tickers) - 1 and not args.demo:
            time.sleep(8)

    if not results:
        print("\nNo tickers succeeded, no dashboard generated.")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    html = build_dashboard(
        results,
        demo=args.demo,
        title="Stock Forecast Dashboard",
        credit_line="data: Yahoo Finance (yfinance) · sentiment: CBOE VIX · news: Yahoo Finance / MarketWatch",
        legend_sentiment_desc=(
            "the CBOE Volatility Index (VIX), the standard market-wide \"fear gauge\" for equities "
            "(not specific to this stock), rescaled from Extreme Fear to Extreme Greed."
        ),
        about_sentiment_desc="the CBOE VIX (market-wide volatility/fear gauge, not per-stock)",
        now=datetime.now(NY),
    )
    out_path = os.path.join(OUT_DIR, "stock_dashboard.html")
    with open(out_path, "w") as f:
        f.write(html)

    print("-" * 64)
    print(f"Dashboard ready: {out_path}")

    try:
        webbrowser.open("file://" + os.path.abspath(out_path))
        print("Opening in your browser...")
    except Exception:
        print("Open it manually: open outputs/stock_dashboard.html")


if __name__ == "__main__":
    main()

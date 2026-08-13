"""
forecast_dashboard.py
-----------------------
Crypto entry point. Shares all modeling/rendering logic with
stock_forecast_dashboard.py via forecast_core.py -- only the data
sources here are crypto-specific (CoinGecko for price, Crypto Fear &
Greed Index for sentiment, CoinTelegraph/CryptoPanic/CryptoCompare for
headlines).

Usage:
    python src/forecast_dashboard.py --coin bitcoin
    python src/forecast_dashboard.py --top5
    python src/forecast_dashboard.py --top5 --demo

IMPORTANT -- read this before trusting the numbers:
A free, reliable, per-coin "political sentiment" signal does not really
exist. Rather than fabricate one, this pulls real current headlines for
you to read as context, and quantifies sentiment only via the Fear &
Greed Index (market-wide, not political/news-specific). The "Signal"
column is a mechanical readout of the model's own prediction vs its own
uncertainty -- NOT investment advice. See the dashboard's legend and
"About this model" section for the full picture.
"""

import argparse
import os
import time
import webbrowser
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from forecast_core import build_daily_table, train_and_predict, make_forecast_chart, build_dashboard, HORIZONS
from fetch_market_data import get_current_price, get_daily_history
from fetch_news_sentiment import get_daily_tone_timeline, get_current_sentiment, get_recent_headlines

NY = ZoneInfo("America/New_York")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

TOP5 = [
    ("bitcoin", "bitcoin"),
    ("ethereum", "ethereum OR ETH"),
    ("cardano", "cardano OR ADA"),
    ("solana", "solana OR SOL"),
    ("ripple", "XRP OR ripple"),
]
# Edit the list above anytime you want a different lineup -- use CoinGecko's
# lowercase slug (e.g. "dogecoin", "tron", "chainlink") as the first item.


def run_coin(coin_id: str, query: str, demo: bool = False, history_days: int = 180):
    print(f"  {coin_id.upper():<12s}", end="", flush=True)

    if demo:
        cache = os.path.join(os.path.dirname(__file__), "..", "data", "cache")
        daily_price = pd.read_csv(os.path.join(cache, "demo_daily_price.csv"), parse_dates=["date"])
        daily_price["date"] = daily_price["date"].dt.date
        daily_sentiment = pd.read_csv(os.path.join(cache, "demo_daily_sentiment.csv"), parse_dates=["date"])
        daily_sentiment["date"] = daily_sentiment["date"].dt.date
        meta = pd.read_csv(os.path.join(cache, "demo_meta.csv")).iloc[0]
        current_price = float(meta["current_price"])
        current_sentiment = float(meta["current_sentiment"])
        headlines = pd.read_csv(os.path.join(cache, "demo_headlines.csv")).to_dict("records")
    else:
        current_price = get_current_price(coin_id)
        daily_price = get_daily_history(coin_id, days=history_days)
        daily_sentiment = get_daily_tone_timeline(query, days=history_days)
        current_sentiment = get_current_sentiment(query)
        headlines = get_recent_headlines(query, max_records=5)

    table = build_daily_table(daily_price, daily_sentiment)
    horizon_results = train_and_predict(table, current_price, current_sentiment)

    moves = []
    for label, _ in HORIZONS:
        r = horizon_results.get(label)
        moves.append(f"{label} {r['pct_move']*100:+.1f}%" if r else f"{label} n/a")
    print(f"${current_price:>10,.2f}   " + "   ".join(moves))

    chart_b64 = make_forecast_chart(coin_id, table, current_price, horizon_results)

    return {
        "symbol": coin_id,
        "current_price": current_price,
        "sentiment": current_sentiment,
        "horizons": horizon_results,
        "headlines": headlines,
        "chart_b64": chart_b64,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", default=None, help="Single CoinGecko coin id, e.g. bitcoin")
    parser.add_argument("--query", default=None, help="News/sentiment query (defaults to coin id)")
    parser.add_argument("--top5", action="store_true", help="Run all top-5 tokens by market cap")
    parser.add_argument("--demo", action="store_true", help="Use bundled synthetic data, no internet required")
    args = parser.parse_args()

    if args.top5:
        coins = TOP5
    elif args.coin:
        coins = [(args.coin, args.query or args.coin)]
    else:
        coins = [("bitcoin", "bitcoin")]

    mode = "DEMO" if args.demo else "LIVE"
    now_str = datetime.now(NY).strftime("%Y-%m-%d %H:%M %Z")
    print(f"\nCrypto Forecast Dashboard — {mode} run, {now_str}")
    print(f"{'COIN':<12s}{'PRICE':>12s}   3-DAY / 1-WEEK / 1-MONTH MOVE")
    print("-" * 64)

    results = []
    for i, (coin_id, query) in enumerate(coins):
        try:
            results.append(run_coin(coin_id, query, demo=args.demo))
        except Exception as e:
            print(f"failed ({e})")
        if i < len(coins) - 1 and not args.demo:
            time.sleep(12)

    if not results:
        print("\nNo coins succeeded, no dashboard generated.")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    html = build_dashboard(
        results,
        demo=args.demo,
        title="Crypto Forecast Dashboard",
        credit_line="data: CoinGecko · sentiment: Fear & Greed Index · news: CryptoPanic/CoinTelegraph",
        legend_sentiment_desc=(
            "the Crypto Fear &amp; Greed Index, market-wide (not specific to this coin), from "
            "Extreme Fear to Extreme Greed."
        ),
        about_sentiment_desc="the Crypto Fear &amp; Greed Index (market-wide sentiment, not per-coin or political)",
        now=datetime.now(NY),
    )
    out_path = os.path.join(OUT_DIR, "dashboard.html")
    with open(out_path, "w") as f:
        f.write(html)

    print("-" * 64)
    print(f"Dashboard ready: {out_path}")

    try:
        webbrowser.open("file://" + os.path.abspath(out_path))
        print("Opening in your browser...")
    except Exception:
        print("Open it manually: open outputs/dashboard.html")


if __name__ == "__main__":
    main()

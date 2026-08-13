"""
stock_screener.py
--------------------
Scans a curated universe of ~40 stocks (stock_universe.py) and surfaces
the 5 the model is most bullish on and the 5 it's most bearish on,
across four horizons (EOD, 3-day, 1-week, 1-month) each.

Ranking uses a composite score: each stock's predicted move sized
against the model's OWN uncertainty (a z-score), averaged across all
four horizons. That rewards a stock the model is consistently confident
about over one with a single noisy outlier horizon.

Usage:
    python src/stock_screener.py            # live
    python src/stock_screener.py --demo     # offline synthetic demo

Same disclaimers as the other dashboards apply throughout: this ranks
stocks by a simple statistical model's own confidence in its own
predictions -- it is NOT investment advice, and is not a recommendation
to buy, sell, hold, go long, or go short on anything. See the
dashboard's legend and "About this model" sections for the full
picture.
"""

import argparse
import os
import time
import webbrowser
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from forecast_core import build_daily_table, train_and_predict, make_forecast_chart, build_dashboard, composite_score
from fetch_stock_market_data import get_current_price, get_bulk_daily_history
from fetch_stock_sentiment import get_daily_tone_timeline, get_current_sentiment, get_recent_headlines
from stock_universe import UNIVERSE

NY = ZoneInfo("America/New_York")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
TOP_N = 5


def screen_universe(demo: bool = False, history_days: int = 180):
    print(f"Scanning {len(UNIVERSE)} stocks...")

    if demo:
        cache = os.path.join(os.path.dirname(__file__), "..", "data", "cache")
        universe_prices = pd.read_csv(os.path.join(cache, "demo_universe_prices.csv"), parse_dates=["date"])
        universe_prices["date"] = universe_prices["date"].dt.date
        daily_sentiment = pd.read_csv(os.path.join(cache, "demo_stock_sentiment.csv"), parse_dates=["date"])
        daily_sentiment["date"] = daily_sentiment["date"].dt.date
        meta = pd.read_csv(os.path.join(cache, "demo_stock_meta.csv")).iloc[0]
        current_sentiment = float(meta["current_sentiment"])
        price_by_ticker = {t: g[["date", "price"]] for t, g in universe_prices.groupby("ticker")}
        current_price_by_ticker = {t: g["price"].iloc[-1] for t, g in price_by_ticker.items()}
    else:
        print("  Fetching sentiment (VIX)...")
        daily_sentiment = get_daily_tone_timeline("", days=history_days)
        current_sentiment = get_current_sentiment("")
        print("  Fetching bulk price history for the universe (one batched request)...")
        price_by_ticker = get_bulk_daily_history(UNIVERSE, days=history_days)
        current_price_by_ticker = {t: df["price"].iloc[-1] for t, df in price_by_ticker.items()}

    scored = []
    for ticker in (price_by_ticker.keys() if demo else UNIVERSE):
        daily_price = price_by_ticker.get(ticker)
        if daily_price is None or len(daily_price) < 40:
            continue
        current_price = float(current_price_by_ticker[ticker])
        table = build_daily_table(daily_price, daily_sentiment)
        horizon_results = train_and_predict(table, current_price, current_sentiment)
        score = composite_score(horizon_results)
        scored.append({
            "ticker": ticker,
            "current_price": current_price,
            "table": table,
            "horizon_results": horizon_results,
            "score": score,
        })

    if not scored:
        raise RuntimeError("No tickers produced usable predictions this run.")

    scored.sort(key=lambda x: x["score"], reverse=True)
    gainers = scored[:TOP_N]
    losers = list(reversed(scored[-TOP_N:]))

    print(f"\nTop {TOP_N} predicted gainers: " + ", ".join(f"{s['ticker']} ({s['score']:+.2f})" for s in gainers))
    print(f"Top {TOP_N} predicted losers:  " + ", ".join(f"{s['ticker']} ({s['score']:+.2f})" for s in losers))

    finalists = gainers + losers
    print(f"\nFetching headlines + charts for the {len(finalists)} finalists...")
    results = []
    for i, s in enumerate(finalists):
        ticker = s["ticker"]
        if demo:
            headlines = pd.read_csv(
                os.path.join(os.path.dirname(__file__), "..", "data", "cache", "demo_stock_headlines.csv")
            ).to_dict("records")
        else:
            headlines = get_recent_headlines(ticker, max_records=4)
            if i < len(finalists) - 1:
                time.sleep(2)

        chart_b64 = make_forecast_chart(ticker, s["table"], s["current_price"], s["horizon_results"])
        rank = i + 1 if s in gainers else i - len(gainers) + 1
        direction = "Bullish" if s in gainers else "Bearish"
        results.append({
            "symbol": ticker,
            "current_price": s["current_price"],
            "sentiment": current_sentiment,
            "horizons": s["horizon_results"],
            "headlines": headlines,
            "chart_b64": chart_b64,
            "rank_note": f"#{rank} {direction} · composite score {s['score']:+.2f} (avg z-score across horizons)",
            "_is_gainer": s in gainers,
        })

    gainers_results = [r for r in results if r["_is_gainer"]]
    losers_results = [r for r in results if not r["_is_gainer"]]
    return gainers_results, losers_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Use bundled synthetic data, no internet required")
    args = parser.parse_args()

    mode = "DEMO" if args.demo else "LIVE"
    now_str = datetime.now(NY).strftime("%Y-%m-%d %H:%M %Z")
    print(f"Stock Screener — {mode} run, {now_str}")

    gainers_results, losers_results = screen_universe(demo=args.demo)

    os.makedirs(OUT_DIR, exist_ok=True)
    html = build_dashboard(
        sections=[
            (f"Top {TOP_N} Predicted Gainers", "gainers", gainers_results),
            (f"Top {TOP_N} Predicted Losers", "losers", losers_results),
        ],
        demo=args.demo,
        title="Stock Screener — Top Predicted Movers",
        credit_line=(
            f"scanned {len(UNIVERSE)} stocks · data: Yahoo Finance (yfinance) · "
            "sentiment: CBOE VIX · news: Yahoo Finance / MarketWatch"
        ),
        legend_sentiment_desc=(
            "the CBOE Volatility Index (VIX), the standard market-wide \"fear gauge\" for equities "
            "(not specific to any one stock), rescaled from Extreme Fear to Extreme Greed."
        ),
        about_sentiment_desc="the CBOE VIX (market-wide volatility/fear gauge, not per-stock)",
        now=datetime.now(NY),
    )
    out_path = os.path.join(OUT_DIR, "stock_screener.html")
    with open(out_path, "w") as f:
        f.write(html)

    print(f"\nDashboard ready: {out_path}")
    try:
        webbrowser.open("file://" + os.path.abspath(out_path))
        print("Opening in your browser...")
    except Exception:
        print("Open it manually: open outputs/stock_screener.html")


if __name__ == "__main__":
    main()

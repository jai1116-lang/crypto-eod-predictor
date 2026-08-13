"""
combined_dashboard.py
------------------------
Runs the crypto forecast (top 5 tokens) AND the stock screener (top 5
predicted gainers/losers from the 42-stock universe), and merges both
into ONE HTML page instead of two separate files.

Usage:
    python src/combined_dashboard.py            # live
    python src/combined_dashboard.py --demo     # offline synthetic demo
"""

import argparse
import os
import webbrowser
from datetime import datetime
from zoneinfo import ZoneInfo

from forecast_core import build_dashboard
from forecast_dashboard import run_coin, TOP5 as CRYPTO_TOP5
from stock_screener import screen_universe, TOP_N
from stock_universe import UNIVERSE

NY = ZoneInfo("America/New_York")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Use bundled synthetic data, no internet required")
    args = parser.parse_args()

    mode = "DEMO" if args.demo else "LIVE"
    now = datetime.now(NY)
    print(f"Combined Dashboard — {mode} run, {now.strftime('%Y-%m-%d %H:%M %Z')}\n")

    print("--- Crypto (top 5) ---")
    crypto_results = []
    for coin_id, query in CRYPTO_TOP5:
        try:
            crypto_results.append(run_coin(coin_id, query, demo=args.demo))
        except Exception as e:
            print(f"  {coin_id} failed ({e})")

    print("\n--- Stocks (screening universe) ---")
    gainers_results, losers_results = screen_universe(demo=args.demo)

    os.makedirs(OUT_DIR, exist_ok=True)
    html = build_dashboard(
        sections=[
            ("Crypto — Top 5 by Market Cap", "crypto", crypto_results),
            (f"Stocks — Top {TOP_N} Predicted Gainers", "gainers", gainers_results),
            (f"Stocks — Top {TOP_N} Predicted Losers", "losers", losers_results),
        ],
        demo=args.demo,
        title="Combined Forecast Dashboard — Crypto & Stocks",
        credit_line=(
            f"crypto: CoinGecko + Fear & Greed Index · stocks: Yahoo Finance (yfinance) + CBOE VIX, "
            f"scanned {len(UNIVERSE)} stocks"
        ),
        legend_sentiment_desc=(
            "for crypto cards, the Crypto Fear &amp; Greed Index; for stock cards, the CBOE VIX -- both "
            "market-wide sentiment gauges (not per-asset), rescaled to the same Extreme Fear&ndash;Extreme "
            "Greed scale so they read consistently side by side."
        ),
        about_sentiment_desc=(
            "either the Crypto Fear &amp; Greed Index (crypto cards) or the CBOE VIX (stock cards) -- "
            "both market-wide sentiment gauges, not per-asset or political"
        ),
        now=now,
    )
    out_path = os.path.join(OUT_DIR, "combined_dashboard.html")
    with open(out_path, "w") as f:
        f.write(html)

    print(f"\nCombined dashboard ready: {out_path}")
    try:
        webbrowser.open("file://" + os.path.abspath(out_path))
        print("Opening in your browser...")
    except Exception:
        print("Open it manually: open outputs/combined_dashboard.html")


if __name__ == "__main__":
    main()

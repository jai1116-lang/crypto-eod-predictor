"""
run_top5.py
------------
Runs the live EOD prediction pipeline across the top 5 crypto tokens by
market cap (excluding stablecoins, since a stablecoin "prediction" is
meaningless by design -- it's pegged to $1).

Produces per-coin charts/reports (same as predict_eod.py) PLUS a combined
summary table and a comparison chart across all 5.

Usage:
    python src/run_top5.py            # live
    python src/run_top5.py --demo     # offline synthetic demo
"""

import argparse
import os
import time
import pandas as pd
import matplotlib.pyplot as plt

from predict_eod import run, OUT_DIR

TOP5 = [
    ("bitcoin", "bitcoin"),
    ("ethereum", "ethereum OR ETH"),
    ("binancecoin", "\"BNB\" OR \"Binance Coin\""),
    ("solana", "solana OR SOL"),
    ("ripple", "XRP OR ripple"),
]

PAUSE_BETWEEN_COINS = 15  # seconds -- keeps us well under GDELT's rate limit


def main(demo: bool):
    results = []
    for i, (coin_id, query) in enumerate(TOP5):
        print(f"\n{'='*60}\n[{i+1}/{len(TOP5)}] {coin_id.upper()}\n{'='*60}")
        try:
            res = run(coin_id, query, demo=demo)
            results.append(res)
        except Exception as e:
            print(f"  FAILED for {coin_id}: {e}")
        if i < len(TOP5) - 1 and not demo:
            print(f"  (pausing {PAUSE_BETWEEN_COINS}s before next coin to respect rate limits...)")
            time.sleep(PAUSE_BETWEEN_COINS)

    if not results:
        print("\nNo predictions succeeded.")
        return

    summary = pd.DataFrame(results)
    summary["pct_move"] = (summary["pct_move"] * 100).round(2)
    summary["residual_std_pct"] = (summary["residual_std"] * 100).round(2)
    summary_out = summary[
        ["coin_id", "current_price", "predicted_price", "lower", "upper", "pct_move", "sentiment", "residual_std_pct"]
    ]

    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, "top5_summary.csv")
    summary_out.to_csv(csv_path, index=False)

    print(f"\n{'='*60}\nSUMMARY -- Top 5 EOD Predictions\n{'='*60}")
    print(summary_out.to_string(index=False))
    print(f"\nSaved summary to {csv_path}")

    _comparison_chart(summary_out)


def _comparison_chart(summary: pd.DataFrame):
    plt.figure(figsize=(8, 4.5))
    colors = ["#2471a3" if m >= 0 else "#c0392b" for m in summary["pct_move"]]
    plt.bar(summary["coin_id"], summary["pct_move"], color=colors)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("Predicted % move to EOD")
    plt.title("Top 5 Crypto — Predicted EOD Move")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "top5_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved comparison chart to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Run on bundled synthetic data, no internet required")
    args = parser.parse_args()
    main(demo=args.demo)

"""
run_both.py
-------------
Launches the crypto dashboard and the stock screener as separate
processes AT THE SAME TIME (not one after the other) -- they hit
completely unrelated APIs (CoinGecko/Fear&Greed vs Yahoo Finance/VIX),
so there's no reason to make them wait on each other.

Output from both interleaves in the terminal since they run
concurrently -- each line is still readable, just not perfectly
grouped. Each script opens its own dashboard in your browser when done.

Usage:
    python src/run_both.py            # live
    python src/run_both.py --demo     # offline synthetic demo
"""

import argparse
import subprocess
import sys
import os

SRC_DIR = os.path.dirname(__file__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Run both in offline demo mode")
    args = parser.parse_args()

    crypto_cmd = [sys.executable, os.path.join(SRC_DIR, "forecast_dashboard.py"), "--top5"]
    stock_cmd = [sys.executable, os.path.join(SRC_DIR, "stock_screener.py")]
    if args.demo:
        crypto_cmd.append("--demo")
        stock_cmd.append("--demo")

    print("Launching crypto dashboard and stock screener in parallel...\n")

    crypto_proc = subprocess.Popen(crypto_cmd, cwd=SRC_DIR)
    stock_proc = subprocess.Popen(stock_cmd, cwd=SRC_DIR)

    crypto_code = crypto_proc.wait()
    stock_code = stock_proc.wait()

    print("\n" + "=" * 50)
    print(f"Crypto dashboard:  {'done' if crypto_code == 0 else f'exited with code {crypto_code}'}")
    print(f"Stock screener:    {'done' if stock_code == 0 else f'exited with code {stock_code}'}")
    print("Both dashboards should have opened automatically in your browser.")


if __name__ == "__main__":
    main()

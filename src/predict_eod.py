"""
predict_eod.py
----------------
The main entry point. Every time you run this, it:

  1. Pulls LIVE current price + 90 days of hourly price history (CoinGecko)
  2. Pulls LIVE news sentiment -- a 90-day daily tone timeline + today's
     sentiment read + today's top headlines (GDELT)
  3. Builds a training table: for each of the last ~90 days, "what did
     things look like at this same hour, and what happened by EOD?"
  4. Trains a fresh Ridge regression on that table (retrained every run,
     since it's meant to reflect the most current relationship between
     momentum/volatility/sentiment and EOD moves -- not a static model)
  5. Applies it to today's live features to forecast the EOD (23:59:59
     America/New_York) price, with an uncertainty band from the model's
     residuals
  6. Prints a report and saves a chart to outputs/

Usage:
    python src/predict_eod.py --coin bitcoin
    python src/predict_eod.py --coin ethereum --query "ethereum OR ETH"

IMPORTANT: this is a statistical/educational model, not financial
advice. See the README's "What this model can and can't do" section.
"""

import argparse
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from fetch_market_data import get_current_price, get_hourly_history
from fetch_news_sentiment import get_daily_tone_timeline, get_current_sentiment, get_recent_headlines
from build_dataset import build_training_table, build_live_features

NY = ZoneInfo("America/New_York")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
FEATURES = ["pct_change_since_midnight", "volatility_24h", "sentiment_tone"]


def run(coin_id: str, query: str, vs_currency: str = "usd", history_days: int = 90, demo: bool = False):
    now = datetime.now(NY)
    mode_label = "DEMO (synthetic data, no network)" if demo else "LIVE"
    print(f"=== {mode_label} run @ {now.strftime('%Y-%m-%d %H:%M:%S %Z')} ===")

    if demo:
        cache = os.path.join(os.path.dirname(__file__), "..", "data", "cache")
        hourly = pd.read_csv(os.path.join(cache, "demo_hourly_price.csv"), parse_dates=["timestamp"])
        hourly["timestamp"] = hourly["timestamp"].dt.tz_localize("UTC") if hourly["timestamp"].dt.tz is None else hourly["timestamp"]
        tone_daily = pd.read_csv(os.path.join(cache, "demo_tone_daily.csv"), parse_dates=["date"])
        tone_daily["date"] = tone_daily["date"].dt.date
        meta = pd.read_csv(os.path.join(cache, "demo_meta.csv")).iloc[0]
        current_price = float(meta["current_price"])
        current_sentiment = float(meta["current_sentiment"])
        headlines = pd.read_csv(os.path.join(cache, "demo_headlines.csv")).to_dict("records")
    else:
        print(f"Fetching live price data for '{coin_id}'...")
        current_price = get_current_price(coin_id, vs_currency)
        hourly = get_hourly_history(coin_id, days=history_days, vs_currency=vs_currency)

        print(f"Fetching live news sentiment for '{query}'...")
        tone_daily = get_daily_tone_timeline(query, days=history_days)
        current_sentiment = get_current_sentiment(query, hours=24)
        headlines = get_recent_headlines(query, max_records=6)

    print("Building training table from historical price + sentiment...")
    table = build_training_table(hourly, tone_daily, as_of_hour=now.hour)
    if len(table) < 15:
        raise RuntimeError(
            f"Only {len(table)} usable training days -- not enough history to fit a model reliably."
        )

    X = table[FEATURES].values
    y = table["target_pct_change_to_eod"].values

    model = Ridge(alpha=1.0)
    model.fit(X, y)

    n_splits = min(5, max(2, len(table) // 10))
    cv = TimeSeriesSplit(n_splits=n_splits)
    residuals = []
    for train_idx, test_idx in cv.split(X):
        fold_model = Ridge(alpha=1.0).fit(X[train_idx], y[train_idx])
        fold_preds = fold_model.predict(X[test_idx])
        residuals.extend(y[test_idx] - fold_preds)
    residual_std = float(np.std(residuals)) if residuals else float(np.std(y))

    live = build_live_features(hourly, current_price, current_sentiment)
    x_live = np.array([[live[f] for f in FEATURES]])
    pred_pct_change = float(model.predict(x_live)[0])

    predicted_price = current_price * (1 + pred_pct_change)
    lower = current_price * (1 + pred_pct_change - 1.645 * residual_std)
    upper = current_price * (1 + pred_pct_change + 1.645 * residual_std)

    eod_label = now.replace(hour=23, minute=59, second=59).strftime("%Y-%m-%d %H:%M %Z")

    print("\n--- PREDICTION ---")
    print(f"{coin_id.upper()} current price:      ${current_price:,.2f}")
    print(f"Predicted EOD ({eod_label}):  ${predicted_price:,.2f}")
    print(f"90% interval:                 ${lower:,.2f}  -  ${upper:,.2f}")
    print(f"Implied move:                 {pred_pct_change*100:+.2f}%")
    print(f"Live news sentiment (24h avg tone): {current_sentiment:+.2f}")
    print(f"Model trained on {len(table)} historical day-hours, {n_splits}-fold CV residual std = {residual_std*100:.2f}%")

    print("\n--- TOP HEADLINES (last 24h) ---")
    for h in headlines:
        print(f"  [{h['tone']:+.1f}] {h['title']}  ({h['domain']})")

    os.makedirs(OUT_DIR, exist_ok=True)
    _plot(hourly, now, current_price, predicted_price, lower, upper, coin_id)
    _save_report(
        OUT_DIR, coin_id, now, current_price, predicted_price, lower, upper,
        pred_pct_change, current_sentiment, len(table), residual_std, headlines,
    )
    print(f"\nSaved chart + report to {OUT_DIR}/")

    return {
        "coin_id": coin_id,
        "current_price": current_price,
        "predicted_price": predicted_price,
        "lower": lower,
        "upper": upper,
        "pct_move": pred_pct_change,
        "sentiment": current_sentiment,
        "n_train": len(table),
        "residual_std": residual_std,
    }


def _plot(hourly, now, current_price, predicted_price, lower, upper, coin_id):
    df = hourly.copy()
    df["ts_ny"] = df["timestamp"].dt.tz_convert(NY)
    recent = df[df["ts_ny"] > now - pd.Timedelta(hours=48)]

    eod = now.replace(hour=23, minute=59, second=59)

    plt.figure(figsize=(9, 5))
    plt.plot(recent["ts_ny"], recent["price"], color="#2471a3", label="Price (last 48h)")
    plt.scatter([now], [current_price], color="black", zorder=5, label="Now")
    plt.errorbar(
        [eod], [predicted_price],
        yerr=[[predicted_price - lower], [upper - predicted_price]],
        fmt="o", color="#c0392b", capsize=5, label="Predicted EOD (90% band)",
    )
    plt.axvline(eod, linestyle="--", color="gray", linewidth=0.8)
    plt.title(f"{coin_id.upper()} — Live EOD Price Prediction")
    plt.ylabel(f"Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"{coin_id}_eod_prediction.png"), dpi=150)
    plt.close()


def _save_report(out_dir, coin_id, now, current_price, predicted_price, lower, upper,
                  pred_pct_change, sentiment, n_train, residual_std, headlines):
    path = os.path.join(out_dir, f"{coin_id}_report.txt")
    with open(path, "w") as f:
        f.write(f"Run time: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}\n")
        f.write(f"Coin: {coin_id}\n")
        f.write(f"Current price: ${current_price:,.2f}\n")
        f.write(f"Predicted EOD price: ${predicted_price:,.2f}\n")
        f.write(f"90% interval: ${lower:,.2f} - ${upper:,.2f}\n")
        f.write(f"Implied move: {pred_pct_change*100:+.2f}%\n")
        f.write(f"24h news sentiment (GDELT avg tone): {sentiment:+.2f}\n")
        f.write(f"Training examples: {n_train}\n")
        f.write(f"CV residual std: {residual_std*100:.2f}%\n\n")
        f.write("Top headlines:\n")
        for h in headlines:
            f.write(f"  [{h['tone']:+.1f}] {h['title']} ({h['domain']})\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", default="bitcoin", help="CoinGecko coin id, e.g. bitcoin, ethereum, solana")
    parser.add_argument("--query", default=None, help="News search query (defaults to the coin name)")
    parser.add_argument("--currency", default="usd")
    parser.add_argument("--demo", action="store_true", help="Run on bundled synthetic data, no internet required")
    args = parser.parse_args()
    run(args.coin, args.query or args.coin, args.currency, demo=args.demo)

# Live Crypto End-of-Day Price Predictor

Every time you run this, it pulls **live** crypto price data and **live**
news sentiment, retrains a model on the fly, and forecasts what a token's
price will be at end-of-day (23:59:59 America/New_York) — with an
uncertainty band, not just a single number.

```
$ python src/predict_eod.py --coin bitcoin

=== LIVE run @ 2026-08-07 14:32:10 EDT ===
Fetching live price data for 'bitcoin'...
Fetching live news sentiment for 'bitcoin'...
Building training table from historical price + sentiment...

--- PREDICTION ---
BITCOIN current price:      $XX,XXX.XX
Predicted EOD (2026-08-07 23:59 EDT):  $XX,XXX.XX
90% interval:                 $XX,XXX.XX  -  $XX,XXX.XX
Implied move:                 +0.XX%
Live news sentiment (24h avg tone): +X.XX
Model trained on XX historical day-hours, 5-fold CV residual std = X.XX%

--- TOP HEADLINES (last 24h) ---
  [+1.2] ...
```

## Why this is a more interesting project than a static Kaggle notebook

- **It's actually live.** No downloaded CSV — every run hits real APIs for
  current price, 90 days of price history, and current news sentiment.
- **It retrains every run.** The model isn't pickled once and reused; it
  refits a regression on the freshest 90-day window each time, which is
  the honest way to keep a "live" model current without pretending a
  single static fit generalizes forever.
- **It reports uncertainty, not false precision.** The 90% interval comes
  from real out-of-fold residuals (time-series cross-validation), not a
  made-up margin.
- **It combines two very different data types** — numeric market data and
  unstructured news — into one feature set, which is a genuinely useful
  skill to show (most student projects use only one or the other).

## How it works

| Step | File | What it does |
|---|---|---|
| 1 | `src/fetch_market_data.py` | Live current price + 90-day hourly history from **CoinGecko** (free, no API key) |
| 2 | `src/fetch_news_sentiment.py` | Live daily news-tone timeline + today's headlines from **GDELT** (free, no API key, 65-language global news) |
| 3 | `src/build_dataset.py` | Aligns price + sentiment into training rows: *"given what's known at this hour on past days, what happened by EOD?"* |
| 4 | `src/predict_eod.py` | Trains a Ridge regression on that table, applies it to today's live features, plots the result |

**Model features:** % price change since midnight ET, trailing 24h
volatility, and 24h average news sentiment tone.
**Target:** % price change from "now" to end-of-day.
Predicting a *percent change* rather than a raw price keeps the model
well-behaved across wildly different price levels (BTC at $30K vs $90K).

## Running it

```bash
pip install -r requirements.txt

# Live (needs internet, no API keys required for either data source):
python src/predict_eod.py --coin bitcoin
python src/predict_eod.py --coin ethereum --query "ethereum OR ETH"
python src/predict_eod.py --coin solana

# Offline demo (bundled synthetic data, proves the pipeline runs without
# needing live API access):
python src/generate_demo_data.py
python src/predict_eod.py --demo
```

`--coin` takes a CoinGecko coin id (lowercase slug, not ticker symbol —
`bitcoin` not `BTC`). Full list at the `/coins/list` endpoint.

### Demo output (synthetic data, for pipeline verification only)

![demo prediction](outputs/demo_bitcoin_eod_prediction.png)

This chart was generated from `data/cache/demo_*.csv` (fabricated data), not
real market data — it exists to prove the code runs correctly end-to-end.
Run without `--demo` for a real prediction.

## What this model can and can't do

This is a genuine, honestly-evaluated statistical model — and also a fair
demonstration of why crypto price prediction is hard:

- Out-of-fold residual std is typically **~1-3% of price** even for a
  same-day forecast — meaning the 90% interval is often wide. That's not a
  bug to hide; a tool that reported false confidence would be worse than
  one that's honest about the noise.
- The relationship between news sentiment and short-term price moves is
  weak and not stable over time. It's included because it's a real,
  interesting signal to model — not because it reliably works.
- **This is a portfolio/research project, not a trading system.** It is
  not investment advice, has no risk management, and crypto markets are
  driven by far more than the three features used here (liquidity,
  derivatives positioning, macro conditions, exchange flows, etc.).

## What I'd add next

- More features: order-book depth/liquidity, funding rates, on-chain
  transaction volume, BTC dominance as a market-regime signal.
- A proper backtest across many historical (day, hour) pairs rather than
  one live run at a time, to get a real sense of calibration.
- Sentiment from a purpose-built financial NLP model (e.g. FinBERT) instead
  of GDELT's general-purpose tone score.
- A small Streamlit front end so predictions across several coins can be
  compared side by side.

## Data sources

- [CoinGecko API](https://www.coingecko.com/en/api) — price data (free tier, no key)
- [GDELT DOC 2.0 API](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/) — global news volume/tone (free, no key)

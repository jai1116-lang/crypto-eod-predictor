# Market Forecast Dashboard — Crypto & Stocks

A live, multi-asset forecasting tool. Every run pulls fresh price data,
fresh sentiment, and fresh news, retrains its models from scratch, and
produces one dashboard covering:

- **Crypto** — top 5 tokens by market cap, each forecast at 4 horizons
- **Stocks** — a 42-stock universe, screened and ranked into the top 5
  the model is most bullish on and the top 5 it's most bearish on
- **4 horizons per asset**: end-of-day, 3-day, 1-week, 1-month, each
  from its own model with a real 90% confidence interval
- **A transparent, mechanically-derived signal** (Bullish/Bearish/
  Neutral) per horizon — clearly labeled as *not* investment advice

![Combined dashboard preview](outputs/demo_combined_dashboard_preview.png)

## Quick start

```bash
pip install -r requirements.txt

# Everything, one page (recommended starting point):
python src/combined_dashboard.py

# Offline demo first, to see the shape of it without hitting live APIs:
python src/generate_demo_data.py
python src/combined_dashboard.py --demo
```

Opens automatically as `outputs/combined_dashboard.html`.

## What's in here

| Script | What it does |
|---|---|
| `src/combined_dashboard.py` | **Main entry point.** Crypto top-5 + stock screener, merged into one HTML page. |
| `src/run_both.py` | Runs the crypto dashboard and stock screener as two separate concurrent processes/files, if you'd rather have them apart. |
| `src/forecast_dashboard.py` | Crypto only — top 5 tokens by market cap (`--top5`) or one coin (`--coin bitcoin`). |
| `src/stock_screener.py` | Stocks only — scans the 42-stock universe, surfaces top 5 gainers/losers. |
| `src/stock_forecast_dashboard.py` | Stocks only, fixed list — one ticker (`--ticker AAPL`) or a small watchlist (`--top5`), no screening. |

Everything above shares one core (`src/forecast_core.py`) for modeling,
signals, charts, and HTML rendering — the crypto and stock pipelines
only differ in *data source*, not in how predictions are made or shown.

## How the forecasting works

For each asset, at each of 4 horizons (EOD / 3-day / 1-week / 1-month):

1. Pull daily price history (~180 days) and a sentiment series
2. Build features: 7-day and 30-day price momentum, 30-day volatility,
   current sentiment, and sentiment's own 7-day change
3. Train a **separate Ridge regression per horizon** (a 3-day-ahead
   relationship and a 30-day-ahead relationship aren't the same shape,
   so each gets its own fit — trained fresh every run, not loaded from
   a saved file)
4. Get a real 90% confidence interval from **out-of-fold residuals**
   (time-series cross-validation), not a guessed margin
5. Compute a **signal**: the predicted move divided by the model's own
   uncertainty for that horizon (a z-score) — "Strong Bullish," "Bearish,"
   etc. This is a mechanical restatement of numbers already computed
   above, not a separate opinion, and the dashboard says so explicitly.

### Data sources (all free, no API key required)

| | Crypto | Stocks |
|---|---|---|
| Price | CoinGecko | Yahoo Finance (`yfinance`) |
| Sentiment | Crypto Fear & Greed Index | CBOE VIX (rescaled to the same -50..+50 scale) |
| News | CoinTelegraph → CryptoPanic → CryptoCompare (fallback chain) | Yahoo Finance ticker feed → MarketWatch (fallback chain) |

Both sentiment sources are real, market-wide gauges — not a fabricated
per-asset "political sentiment" score, which doesn't exist as a free,
reliable feed. Headlines are shown as context for you to read, not fed
into the model.

## The stock screener

`stock_universe.py` holds a curated list of ~42 liquid, well-known
large-cap US stocks across sectors (tech, financials, energy,
healthcare, consumer, industrials) — not the full market, since
scanning 500+ tickers every run isn't practical on free, no-key data
without heavy rate limiting. Edit that list freely.

Each run: one **bulk** price request for the whole universe (fast, and
far less likely to hit rate limits than looping ticker-by-ticker),
train all 4 horizon models per stock, then rank by a **composite
score** — the average z-score across all 4 horizons, which rewards a
stock the model is *consistently* confident about over one with a
single noisy outlier horizon. Top 5 and bottom 5 become the dashboard's
Gainers/Losers sections; headlines and charts are only fetched for
those 10 finalists (not all 42), to keep the run fast.

## Running it

```bash
# Combined (recommended):
python src/combined_dashboard.py

# Separately:
python src/forecast_dashboard.py --coin bitcoin
python src/forecast_dashboard.py --top5
python src/stock_forecast_dashboard.py --ticker AAPL
python src/stock_screener.py
python src/run_both.py          # crypto + stock screener, two files, run concurrently

# Offline demo (bundled synthetic data, no internet needed) -- add --demo to any of the above:
python src/generate_demo_data.py
python src/combined_dashboard.py --demo
```

CoinGecko's free tier can return `401 Unauthorized` on long history
windows without a key, and both CoinGecko and Yahoo Finance rate-limit
aggressively under repeated calls — the fetch modules here retry with
backoff automatically. If you want a longer history window, sign up
for a free CoinGecko API key and set `COINGECKO_API_KEY` as an
environment variable; it's picked up automatically.

## What this can and can't do — read this before trusting the numbers

This is a genuine, honestly-evaluated statistical model, and also a
fair demonstration of why short-term price prediction is hard:

- Out-of-fold residual std is often a meaningful fraction of price even
  for short horizons — the confidence intervals are frequently wide.
  That's the model being honest about its own uncertainty, not a bug.
- The "Signal" column is **not investment advice**. It's a labeled,
  mechanical readout of the model's predicted move sized against its
  own historical error — not a recommendation to buy, sell, hold, go
  long, or go short on anything. Treat it like a single technical
  indicator, never the sole basis for a real decision.
- Sentiment here is genuinely real (Fear & Greed Index, VIX) but
  market-wide, not per-asset and not political — there's no reliable
  free source for "how does this specific news story move this
  specific asset," so this doesn't pretend to have one.
- The 42-stock universe is a curated sample, not the market. A stock
  outside that list is never considered, however strong its real signal.

## What I'd add next

- A proper backtest across many historical (date, horizon) pairs to
  check real calibration, rather than judging from single live runs
- Gradient-boosted trees or a small ensemble instead of linear Ridge,
  to pick up feature interactions
- Order-book/liquidity and options-derived signals for stocks;
  on-chain metrics and derivatives funding rates for crypto
- Expanding the stock universe (or making it configurable via CLI) and
  adding sector-relative ranking, not just absolute composite score

## Repo structure

```
├── data/
│   ├── raw/                   # (crypto EOD script only) live cache
│   └── cache/                 # synthetic --demo data
├── outputs/                   # generated dashboards + charts
├── src/
│   ├── forecast_core.py           # shared modeling + rendering (asset-agnostic)
│   ├── combined_dashboard.py      # main entry point
│   ├── run_both.py                # concurrent, separate-file alternative
│   ├── forecast_dashboard.py      # crypto
│   ├── fetch_market_data.py       # CoinGecko
│   ├── fetch_news_sentiment.py    # Fear & Greed Index + crypto news
│   ├── stock_screener.py          # stock universe scanner
│   ├── stock_forecast_dashboard.py# stocks, fixed list
│   ├── stock_universe.py          # the curated ~42-ticker list
│   ├── fetch_stock_market_data.py # yfinance
│   ├── fetch_stock_sentiment.py   # VIX + stock news
│   ├── generate_demo_data.py      # synthetic data for --demo
│   └── predict_eod.py, run_top5.py, build_dataset.py  # earlier single-horizon crypto EOD version
├── requirements.txt
└── README.md
```

## Data sources

- [CoinGecko API](https://www.coingecko.com/en/api) — crypto price data
- [Crypto Fear & Greed Index](https://alternative.me/crypto/fear-and-greed-index/) (alternative.me)
- [Yahoo Finance](https://finance.yahoo.com/) via [`yfinance`](https://github.com/ranaroussi/yfinance) — stock price data + VIX
- [CBOE VIX](https://www.cboe.com/tradable_products/vix/) — stock market volatility/sentiment
- CoinTelegraph, CryptoPanic, CryptoCompare, MarketWatch — news headlines

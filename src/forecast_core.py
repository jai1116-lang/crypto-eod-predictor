"""
forecast_core.py
------------------
Asset-agnostic forecasting + dashboard-rendering logic, shared by
forecast_dashboard.py (crypto), stock_forecast_dashboard.py (single
stocks), and stock_screener.py (stock universe scanner).

Nothing in this file knows whether it's looking at Bitcoin or Apple --
it just takes a daily [date, price] series and a daily [date, tone]
sentiment series (whatever "sentiment" means for that asset class) and:

  1. Builds momentum/volatility/sentiment features per day
  2. Trains a separate Ridge regression per horizon (EOD, 3-day,
     1-week, 1-month), each predicting % price change over that horizon
  3. Renders a chart + an HTML "card" for one asset
  4. Assembles a full dashboard page from a list of asset results (or
     grouped sections, for the screener's Gainers/Losers layout)

Keeping this asset-agnostic is deliberate: the crypto and stock
pipelines differ in DATA SOURCE (CoinGecko vs yfinance) and what
"sentiment" even means (Fear & Greed Index vs VIX), but the modeling
and presentation logic is identical -- duplicating it per asset class
would just be two copies of the same bugs waiting to diverge.
"""

import base64
import io
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

HORIZONS = [("EOD", 1), ("3-Day", 3), ("1-Week", 7), ("1-Month", 30)]
FEATURES = ["returns_7d", "returns_30d", "volatility_30d", "sentiment", "sentiment_chg_7d"]

plt.rcParams.update({
    "figure.facecolor": "#12151c",
    "axes.facecolor": "#12151c",
    "axes.edgecolor": "#3a3f4b",
    "axes.labelcolor": "#d8dbe3",
    "xtick.color": "#9aa0ad",
    "ytick.color": "#9aa0ad",
    "text.color": "#d8dbe3",
    "grid.color": "#2a2e38",
    "font.size": 10,
})


def build_daily_table(daily_price: pd.DataFrame, daily_sentiment: pd.DataFrame) -> pd.DataFrame:
    """daily_price: columns [date, price]. daily_sentiment: columns
    [date, tone]. Row spacing matters: for crypto this is every calendar
    day; for stocks it's every TRADING day (yfinance skips weekends/
    holidays automatically), so "7 days" of stock momentum is 7 trading
    days (~9-10 calendar days) -- which is the economically correct way
    to measure it anyway."""
    df = daily_price.merge(daily_sentiment, on="date", how="left").sort_values("date").reset_index(drop=True)
    df["tone"] = df["tone"].ffill()

    df["returns_7d"] = df["price"].pct_change(7)
    df["returns_30d"] = df["price"].pct_change(30)
    df["volatility_30d"] = df["price"].pct_change().rolling(30).std()
    df["sentiment"] = df["tone"]
    df["sentiment_chg_7d"] = df["tone"].diff(7)

    for label, h in HORIZONS:
        df[f"target_{h}d"] = df["price"].shift(-h) / df["price"] - 1

    return df


def train_and_predict(df: pd.DataFrame, current_price: float, current_sentiment: float):
    live_row = df.iloc[-1]
    live_features = np.array([[live_row[f] for f in FEATURES]])

    results = {}
    for label, h in HORIZONS:
        col = f"target_{h}d"
        sub = df.dropna(subset=FEATURES + [col])
        if len(sub) < 20:
            results[label] = None
            continue

        X = sub[FEATURES].values
        y = sub[col].values

        model = Ridge(alpha=1.0).fit(X, y)

        n_splits = min(5, max(2, len(sub) // 20))
        cv = TimeSeriesSplit(n_splits=n_splits)
        residuals = []
        for tr, te in cv.split(X):
            m = Ridge(alpha=1.0).fit(X[tr], y[tr])
            residuals.extend(y[te] - m.predict(X[te]))
        residual_std = float(np.std(residuals)) if residuals else float(np.std(y))

        pred_change = float(model.predict(live_features)[0])
        pred_price = current_price * (1 + pred_change)
        lower = current_price * (1 + pred_change - 1.645 * residual_std)
        upper = current_price * (1 + pred_change + 1.645 * residual_std)

        results[label] = {
            "horizon_days": h,
            "pct_move": pred_change,
            "price": pred_price,
            "lower": lower,
            "upper": upper,
            "residual_std": residual_std,
            "n_train": len(sub),
        }
    return results


def sentiment_label(score: float) -> tuple:
    """score is on a -50..+50 scale (Fear & Greed Index for crypto,
    inverted/rescaled VIX for stocks) -- same scale, same labels,
    deliberately, since both are "market fear/greed" in spirit."""
    v = score + 50
    if v < 25:
        return "Extreme Fear", "#e35d6a"
    if v < 45:
        return "Fear", "#e08a3c"
    if v < 55:
        return "Neutral", "#c9b458"
    if v < 75:
        return "Greed", "#7fbf5f"
    return "Extreme Greed", "#4fa3e3"


def compute_signal(pct_move: float, residual_std: float) -> tuple:
    """A mechanical readout comparing the predicted move to the model's
    OWN historical uncertainty (essentially a z-score) -- NOT investment
    advice, just a labeled restatement of numbers already computed
    elsewhere. A small move relative to a wide uncertainty band reads
    "Neutral" even with a positive/negative sign, because the model
    itself isn't confident in the direction at that point."""
    if residual_std <= 0:
        return "Neutral / No edge", "#8a90a0"
    z = pct_move / residual_std
    if z >= 1.5:
        return "Strong Bullish (Long bias)", "#2ecc71"
    if z >= 0.5:
        return "Bullish (Long bias)", "#7fbf5f"
    if z <= -1.5:
        return "Strong Bearish (Short bias)", "#e74c3c"
    if z <= -0.5:
        return "Bearish (Short bias)", "#e35d6a"
    return "Neutral / No edge", "#8a90a0"


def composite_score(horizon_results: dict) -> float:
    """Averages the per-horizon z-score (pct_move / residual_std) across
    all available horizons into one ranking number -- used to screen a
    universe of assets for the strongest bullish/bearish candidates.
    Averaging across horizons (rather than picking one) avoids ranking
    purely on whichever single horizon happens to be noisiest that day."""
    zs = []
    for _, r in horizon_results.items():
        if r and r["residual_std"] > 0:
            zs.append(r["pct_move"] / r["residual_std"])
    return float(np.mean(zs)) if zs else 0.0


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_forecast_chart(symbol: str, daily_price: pd.DataFrame, current_price: float, horizon_results: dict) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.2))

    recent = daily_price.tail(60)
    dates = pd.to_datetime(recent["date"])
    ax.plot(dates, recent["price"], color="#4fa3e3", linewidth=1.8, label="Price (last 60d)")

    now_date = pd.Timestamp(daily_price["date"].iloc[-1])
    ax.scatter([now_date], [current_price], color="white", zorder=5, s=30, label="Now")

    colors = {"EOD": "#5dd39e", "3-Day": "#f5a623", "1-Week": "#e35d6a", "1-Month": "#9b59d0"}
    for label, h in HORIZONS:
        res = horizon_results.get(label)
        if res is None:
            continue
        target_date = now_date + pd.Timedelta(days=res["horizon_days"])
        ax.errorbar(
            [target_date], [res["price"]],
            yerr=[[res["price"] - res["lower"]], [res["upper"] - res["price"]]],
            fmt="o", color=colors[label], capsize=4, label=f"{label} forecast",
        )

    ax.set_title(f"{symbol.upper()} — Price History & Multi-Horizon Forecast", fontsize=12, color="#eef0f4")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.15, labelcolor="#d8dbe3")
    fig.autofmt_xdate()
    return _fig_to_base64(fig)


def render_asset_card(result: dict) -> str:
    symbol = result["symbol"]
    price = result["current_price"]
    sentiment = result["sentiment"]
    label, color = sentiment_label(sentiment)
    gauge_pct = max(0, min(100, sentiment + 50))

    rows = ""
    for h_label, _ in HORIZONS:
        r = result["horizons"].get(h_label)
        if r is None:
            rows += f"<tr><td>{h_label}</td><td colspan='4' class='muted'>insufficient history</td></tr>"
            continue
        move_color = "#7fbf5f" if r["pct_move"] >= 0 else "#e35d6a"
        signal_label, signal_color = compute_signal(r["pct_move"], r["residual_std"])
        rows += f"""
        <tr>
          <td>{h_label}</td>
          <td>${r['price']:,.2f}</td>
          <td style="color:{move_color}">{r['pct_move']*100:+.2f}%</td>
          <td class="muted">${r['lower']:,.0f} – ${r['upper']:,.0f}</td>
          <td><span class="signal-pill" style="background:{signal_color}22; color:{signal_color}; border:1px solid {signal_color}55;">{signal_label}</span></td>
        </tr>"""

    headline_html = ""
    for h in result["headlines"][:4]:
        title = (h.get("title") or "").replace("<", "&lt;")
        domain = h.get("domain") or ""
        url = h.get("url") or "#"
        headline_html += f'<li><a href="{url}" target="_blank">{title}</a> <span class="muted">— {domain}</span></li>'
    if not headline_html:
        headline_html = "<li class='muted'>No headlines available this run.</li>"

    rank_note_html = ""
    if result.get("rank_note"):
        rank_note_html = f'<div class="rank-note">{result["rank_note"]}</div>'

    return f"""
    <div class="card">
      <div class="card-header">
        <h2>{symbol.upper()}</h2>
        <div class="price">${price:,.2f}</div>
      </div>
      {rank_note_html}

      <div class="sentiment-row">
        <div class="sentiment-bar"><div class="sentiment-fill" style="width:{gauge_pct}%; background:{color}"></div></div>
        <span style="color:{color}">{label}</span>
      </div>

      <img src="data:image/png;base64,{result['chart_b64']}" class="chart" />

      <table>
        <thead><tr><th>Horizon</th><th>Predicted Price</th><th>Move</th><th>90% Interval</th><th>Signal</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>

      <div class="headlines">
        <div class="muted" style="margin-bottom:6px;">Recent headlines</div>
        <ul>{headline_html}</ul>
      </div>
    </div>
    """


DASHBOARD_CSS = """
  body {
    background: #0b0d12;
    color: #d8dbe3;
    font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
    margin: 0;
    padding: 32px;
  }
  h1 { font-size: 22px; font-weight: 600; margin-bottom: 2px; }
  .subtitle { color: #8a90a0; font-size: 13px; margin-bottom: 24px; }
  .banner {
    background: #3a2a12; color: #f5a623; padding: 10px 16px;
    border-radius: 8px; margin-bottom: 20px; font-size: 13px;
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(440px, 1fr));
    gap: 20px;
  }
  .card {
    background: #161922;
    border: 1px solid #262b38;
    border-radius: 14px;
    padding: 20px;
  }
  .card-header { display: flex; justify-content: space-between; align-items: baseline; }
  .card-header h2 { font-size: 16px; letter-spacing: 0.5px; color: #9fb8ff; margin: 0; }
  .price { font-size: 20px; font-weight: 600; color: #eef0f4; }
  .sentiment-row { display: flex; align-items: center; gap: 10px; margin: 12px 0 4px; font-size: 12px; }
  .sentiment-bar { flex: 1; height: 6px; background: #262b38; border-radius: 3px; overflow: hidden; }
  .sentiment-fill { height: 100%; border-radius: 3px; }
  .chart { width: 100%; border-radius: 8px; margin: 10px 0; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
  th { text-align: left; color: #8a90a0; font-weight: 500; padding: 6px 4px; border-bottom: 1px solid #262b38; }
  td { padding: 7px 4px; border-bottom: 1px solid #1c202b; }
  .muted { color: #6b7180; font-size: 12px; }
  .headlines ul { list-style: none; padding: 0; margin: 6px 0 0; font-size: 12.5px; }
  .headlines li { margin-bottom: 6px; }
  .headlines a { color: #9fb8ff; text-decoration: none; }
  .headlines a:hover { text-decoration: underline; }
  .about { margin-top: 30px; padding: 18px 22px; background: #12151c; border: 1px solid #262b38;
            border-radius: 12px; font-size: 12.5px; color: #9aa0ad; line-height: 1.6; }
  .about h3 { color: #d8dbe3; font-size: 13px; margin-top: 0; }
  .signal-pill { padding: 3px 8px; border-radius: 20px; font-size: 11px; font-weight: 600; white-space: nowrap; }
  .legend { margin-bottom: 24px; padding: 16px 22px; background: #12151c; border: 1px solid #262b38;
             border-radius: 12px; font-size: 12.5px; color: #9aa0ad; line-height: 1.7; }
  .legend h3 { color: #d8dbe3; font-size: 13px; margin: 0 0 8px; }
  .legend .warn { color: #f5a623; }
  .rank-note { font-size: 11.5px; color: #8a90a0; margin-top: 4px; }
  .section-header { grid-column: 1 / -1; font-size: 15px; font-weight: 600; margin: 8px 0 -4px;
                     padding-bottom: 6px; border-bottom: 1px solid #262b38; }
  .section-header.gainers { color: #7fbf5f; }
  .section-header.losers { color: #e35d6a; }
  .section-header.crypto { color: #f5a623; }
"""


def build_dashboard(
    results: list = None,
    demo: bool = False,
    title: str = "",
    credit_line: str = "",
    legend_sentiment_desc: str = "",
    about_sentiment_desc: str = "",
    now: datetime = None,
    sections: list = None,
) -> str:
    """Either pass `results` (flat list of asset-result dicts -> one
    ungrouped grid, used by the single-list crypto/stock views) or
    `sections` (list of (header_text, css_class, results_list) tuples
    -> grouped grid with a header row per group, used by the stock
    screener's Gainers/Losers layout)."""
    now = now or datetime.now()
    mode_note = (
        '<div class="banner">DEMO MODE — synthetic data, for pipeline verification only. '
        "Run without --demo for real predictions.</div>" if demo else ""
    )

    if sections:
        parts = []
        for header_text, css_class, group_results in sections:
            parts.append(f'<div class="section-header {css_class}">{header_text}</div>')
            parts.extend(render_asset_card(r) for r in group_results)
        cards = "\n".join(parts)
    else:
        cards = "\n".join(render_asset_card(r) for r in (results or []))

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>{DASHBOARD_CSS}</style>
</head>
<body>
  <h1>{title}</h1>
  <div class="subtitle">Generated {now.strftime('%Y-%m-%d %H:%M:%S %Z')} · retrained fresh on this run · {credit_line}</div>
  {mode_note}

  <div class="legend">
    <h3>How to read this dashboard</h3>
    <b>Chart:</b> blue line = last 60 days of price. White dot = right now. Colored dots = each
    horizon's predicted price, with a vertical bar showing its 90% interval (based on how wrong this exact
    model has been on similar past days — not a guarantee, and it can be wide).<br>
    <b>Sentiment bar:</b> {legend_sentiment_desc}<br>
    <b>Signal:</b> a mechanical comparison of the predicted move to the model's own uncertainty for that
    horizon — nothing more. <span class="warn">This is not investment advice.</span> It is not a
    recommendation to buy, sell, hold, go long, or go short on anything. It's one noisy statistical
    readout from a simple model with a handful of input features, generated for a portfolio project —
    treat it the way you'd treat a single technical indicator, not a verdict, and never trade based on
    it alone.
  </div>

  <div class="grid">
    {cards}
  </div>

  <div class="about">
    <h3>About this model</h3>
    Each horizon (end-of-day, 3-day, 1-week, 1-month) is its own Ridge regression, trained fresh every run on daily
    price history, using price momentum (7-day and 30-day returns), 30-day volatility, and {about_sentiment_desc}
    as features. Intervals shown are 90% bands from real out-of-fold residuals, not a guessed margin.
    <br><br>
    Longer horizons carry much wider uncertainty than the chart alone conveys; treat this as a
    research/portfolio tool, not investment advice.
  </div>
</body>
</html>"""
    return html

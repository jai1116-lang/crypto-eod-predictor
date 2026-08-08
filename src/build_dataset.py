"""
build_dataset.py
------------------
Turns raw hourly price history + daily sentiment tone into a training
table of (features known at time T) -> (what actually happened by EOD).

For every historical day in the price window, "time T" is set to the
SAME hour-of-day as right now (in America/New_York), so the model is
trained on genuinely analogous situations: "given what I know at 2:47pm
ET, what does the price do by midnight?"

Features per historical day:
  pct_change_since_midnight : price now vs. that day's midnight open
  volatility_24h             : std of hourly returns in the trailing 24h
  sentiment_tone              : GDELT average news tone for that day

Target:
  pct_change_to_eod : (EOD price / price-at-time-T) - 1
  where EOD = last available price that day (~23:00 ET, hourly data's
  last bucket -- a very close proxy for 23:59:59 ET close)
"""

from zoneinfo import ZoneInfo
import pandas as pd
import numpy as np

NY = ZoneInfo("America/New_York")


def _to_ny(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ts_ny"] = df["timestamp"].dt.tz_convert(NY)
    df["date_ny"] = df["ts_ny"].dt.date
    return df


def build_training_table(hourly_price: pd.DataFrame, tone_daily: pd.DataFrame, as_of_hour: int) -> pd.DataFrame:
    """
    hourly_price : output of fetch_market_data.get_hourly_history
    tone_daily   : output of fetch_news_sentiment.get_daily_tone_timeline
    as_of_hour   : the NY-local hour (0-23) to treat as "now" for every
                   historical day (pass datetime.now(NY).hour from the caller)
    """
    df = _to_ny(hourly_price).sort_values("ts_ny").reset_index(drop=True)
    tone_map = dict(zip(tone_daily["date"], tone_daily["tone"]))

    rows = []
    for day, group in df.groupby("date_ny"):
        group = group.sort_values("ts_ny")
        if len(group) < 4:
            continue  # not enough hourly points that day to be useful

        midnight_price = group.iloc[0]["price"]
        eod_price = group.iloc[-1]["price"]

        # price at the same hour-of-day as "now"
        at_hour = group[group["ts_ny"].dt.hour <= as_of_hour]
        if at_hour.empty:
            continue
        now_price = at_hour.iloc[-1]["price"]
        now_ts = at_hour.iloc[-1]["ts_ny"]

        # trailing 24h volatility as of that point (use whatever's available)
        window = df[(df["ts_ny"] <= now_ts) & (df["ts_ny"] > now_ts - pd.Timedelta(hours=24))]
        rets = window["price"].pct_change().dropna()
        volatility = rets.std() if len(rets) > 2 else np.nan

        tone = tone_map.get(day, np.nan)

        pct_since_midnight = now_price / midnight_price - 1
        pct_to_eod = eod_price / now_price - 1

        rows.append(
            {
                "date": day,
                "pct_change_since_midnight": pct_since_midnight,
                "volatility_24h": volatility,
                "sentiment_tone": tone,
                "target_pct_change_to_eod": pct_to_eod,
            }
        )

    table = pd.DataFrame(rows).dropna()
    return table


def build_live_features(hourly_price: pd.DataFrame, current_price: float, current_sentiment: float) -> dict:
    """Builds the feature row for TODAY, to feed into the trained model."""
    df = _to_ny(hourly_price).sort_values("ts_ny")
    now = pd.Timestamp.now(tz=NY)
    today = now.date()

    today_rows = df[df["date_ny"] == today]
    if today_rows.empty:
        midnight_price = df.iloc[-1]["price"]
    else:
        midnight_price = today_rows.iloc[0]["price"]

    window = df[(df["ts_ny"] <= now) & (df["ts_ny"] > now - pd.Timedelta(hours=24))]
    rets = window["price"].pct_change().dropna()
    volatility = rets.std() if len(rets) > 2 else df["price"].pct_change().std()

    return {
        "pct_change_since_midnight": current_price / midnight_price - 1,
        "volatility_24h": volatility,
        "sentiment_tone": current_sentiment,
        "midnight_price": midnight_price,
        "as_of": now,
    }

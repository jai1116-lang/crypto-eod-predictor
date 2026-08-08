"""
fetch_news_sentiment.py
------------------------
Pulls LIVE news sentiment from the GDELT DOC 2.0 API (free, no API key,
covers global news coverage in 65 languages, updated every 15 minutes).

Two things are fetched:
  - a daily "average tone" timeline for the trailing N days (used as a
    training feature, matched day-by-day against price history)
  - today's most relevant headlines (for a human-readable news digest
    alongside the numeric prediction)

Tone is GDELT's sentiment score: roughly -100 (extremely negative) to
+100 (extremely positive); real-world news tone is almost always in the
-10 to +10 range.

Docs: https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/
"""

import requests
import pandas as pd

BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


def get_daily_tone_timeline(query: str, days: int = 90) -> pd.DataFrame:
    """Returns a DataFrame with columns [date, tone] -- one average tone
    value per day for the trailing `days` days matching the query."""
    r = requests.get(
        BASE_URL,
        params={
            "query": query,
            "mode": "timelinetone",
            "format": "json",
            "timespan": f"{days}d",
        },
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    points = data["timeline"][0]["data"]  # [{date, value}, ...]
    df = pd.DataFrame(points)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df.rename(columns={"value": "tone"})[["date", "tone"]]
    return df


def get_current_sentiment(query: str, hours: int = 24) -> float:
    """Average tone over the trailing `hours` hours (today's read)."""
    r = requests.get(
        BASE_URL,
        params={
            "query": query,
            "mode": "timelinetone",
            "format": "json",
            "timespan": f"{hours}h",
        },
        timeout=30,
    )
    r.raise_for_status()
    points = r.json()["timeline"][0]["data"]
    return sum(p["value"] for p in points) / len(points) if points else 0.0


def get_recent_headlines(query: str, max_records: int = 8, hours: int = 24) -> list:
    """Returns a list of {title, url, tone, source, seendate} dicts."""
    r = requests.get(
        BASE_URL,
        params={
            "query": query,
            "mode": "artlist",
            "format": "json",
            "timespan": f"{hours}h",
            "maxrecords": max_records,
            "sort": "hybridrel",
        },
        timeout=30,
    )
    r.raise_for_status()
    articles = r.json().get("articles", [])
    return [
        {
            "title": a.get("title"),
            "url": a.get("url"),
            "domain": a.get("domain"),
            "seendate": a.get("seendate"),
            "tone": a.get("tone"),
        }
        for a in articles
    ]


if __name__ == "__main__":
    print("Current sentiment (bitcoin, last 24h):", get_current_sentiment("bitcoin"))
    for h in get_recent_headlines("bitcoin", max_records=5):
        print("-", h["title"], f"({h['domain']})")

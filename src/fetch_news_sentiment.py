"""
fetch_news_sentiment.py
------------------------
Pulls LIVE crypto sentiment data from free, no-key sources:

  - Crypto Fear & Greed Index (alternative.me) -- a purpose-built daily
    crypto market sentiment score (0 = extreme fear, 100 = extreme greed),
    rescaled here to roughly -50..+50 so it behaves like a "tone" score.
    This is market-wide (not per-coin), which is a reasonable simplification
    since overall market mood moves most tokens together.
  - Real headlines pulled fresh every run from a chain of live RSS/news
    feeds (CoinTelegraph -> CryptoPanic -> CryptoCompare), tried in order
    until one returns results. Headlines are supplementary context for
    the dashboard, not a model input -- if ALL sources are down we return
    an empty list rather than failing the whole run.
"""

from datetime import datetime, timezone
from urllib.parse import urlparse
import xml.etree.ElementTree as ET
import requests
import pandas as pd

FNG_URL = "https://api.alternative.me/fng/"
COINTELEGRAPH_RSS_URL = "https://cointelegraph.com/rss"
CRYPTOPANIC_RSS_URL = "https://cryptopanic.com/news/rss/"
CRYPTOCOMPARE_NEWS_URL = "https://min-api.cryptocompare.com/data/v2/news/"

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; crypto-forecast-dashboard/1.0)"}


def get_daily_tone_timeline(query: str, days: int = 90) -> pd.DataFrame:
    """Returns a DataFrame with columns [date, tone] -- one sentiment
    value per day for the trailing `days` days. `query` is accepted for
    interface compatibility but unused (Fear & Greed is market-wide)."""
    r = requests.get(FNG_URL, params={"limit": days, "format": "json"}, timeout=20)
    r.raise_for_status()
    data = r.json()["data"]
    rows = []
    for d in data:
        date = datetime.fromtimestamp(int(d["timestamp"]), tz=timezone.utc).date()
        tone = float(d["value"]) - 50
        rows.append({"date": date, "tone": tone})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def get_current_sentiment(query: str, hours: int = 24) -> float:
    """Latest Fear & Greed reading (index updates once daily)."""
    r = requests.get(FNG_URL, params={"limit": 1, "format": "json"}, timeout=20)
    r.raise_for_status()
    d = r.json()["data"][0]
    return float(d["value"]) - 50


def _parse_rss(xml_bytes: bytes, max_records: int, default_domain: str) -> list:
    root = ET.fromstring(xml_bytes)
    items = root.findall(".//item")[:max_records]
    results = []
    for item in items:
        title_el = item.find("title")
        link_el = item.find("link")
        title = title_el.text.strip() if title_el is not None and title_el.text else None
        link = link_el.text.strip() if link_el is not None and link_el.text else ""
        if not title:
            continue
        domain = urlparse(link).netloc or default_domain
        results.append({"title": title, "url": link, "domain": domain, "seendate": None, "tone": 0.0})
    return results


def _from_cointelegraph(max_records: int) -> list:
    r = requests.get(COINTELEGRAPH_RSS_URL, headers=HEADERS, timeout=15)
    r.raise_for_status()
    return _parse_rss(r.content, max_records, "cointelegraph.com")


def _from_cryptopanic(max_records: int) -> list:
    r = requests.get(CRYPTOPANIC_RSS_URL, headers=HEADERS, timeout=15)
    r.raise_for_status()
    return _parse_rss(r.content, max_records, "cryptopanic.com")


def _from_cryptocompare(max_records: int) -> list:
    r = requests.get(CRYPTOCOMPARE_NEWS_URL, params={"lang": "EN"}, headers=HEADERS, timeout=20)
    r.raise_for_status()
    articles = r.json().get("Data", [])[:max_records]
    return [
        {
            "title": a.get("title"),
            "url": a.get("url"),
            "domain": (a.get("source_info") or {}).get("name") or a.get("source", ""),
            "seendate": a.get("published_on"),
            "tone": 0.0,
        }
        for a in articles
    ]


def get_recent_headlines(query: str, max_records: int = 8, hours: int = 24) -> list:
    """Returns a list of {title, url, tone, domain, seendate} dicts,
    pulled fresh every call. Tries each live source in order until one
    returns results; returns an empty list only if all are unavailable."""
    sources = [
        ("CoinTelegraph", _from_cointelegraph),
        ("CryptoPanic", _from_cryptopanic),
        ("CryptoCompare", _from_cryptocompare),
    ]
    for source_name, fetch_fn in sources:
        try:
            results = fetch_fn(max_records)
            if results:
                return results
        except Exception:
            continue
    print("  (headlines unavailable from any source this run)")
    return []


if __name__ == "__main__":
    print("Current Fear & Greed sentiment:", get_current_sentiment("bitcoin"))
    for h in get_recent_headlines("bitcoin", max_records=5):
        print("-", h["title"], f"({h['domain']})")

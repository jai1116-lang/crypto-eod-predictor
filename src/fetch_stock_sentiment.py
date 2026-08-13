"""
fetch_stock_sentiment.py
--------------------------
Pulls LIVE stock market sentiment data from free, no-key sources:

  - CBOE Volatility Index (VIX) via yfinance -- the standard, real
    market-wide "fear gauge" for equities (this is what VIX is for,
    not a stretch). Rescaled to the same -50..+50 scale used elsewhere:
    low VIX (~10-15, calm/complacent markets) reads as "Greed", high
    VIX (~30+, panic/selling) reads as "Fear" -- inverted from the raw
    VIX number since high volatility = high fear.
  - Real headlines pulled fresh every run from a chain of live sources:
    the ticker's own Yahoo Finance RSS feed first (company-specific),
    falling back to MarketWatch's general top-stories feed. Headlines
    are supplementary context, not a model input -- if both are down we
    return an empty list rather than failing the whole run.
"""

from urllib.parse import urlparse
import xml.etree.ElementTree as ET
import requests
import pandas as pd
import yfinance as yf

MARKETWATCH_RSS_URL = "https://feeds.content.dowjones.io/public/rss/mw_topstories"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; stock-forecast-dashboard/1.0)"}


def _vix_to_tone(vix_value: float) -> float:
    """VIX ~20 is roughly the long-run average (neutral). Below ~15 is
    calm/complacent (greed-ish); above ~30 is elevated fear; above ~40
    is panic. This linear rescale maps that range onto -50..+50."""
    tone = (20.0 - vix_value) * 2.5
    return max(-50.0, min(50.0, tone))


def get_daily_tone_timeline(ticker: str, days: int = 180) -> pd.DataFrame:
    """Returns a DataFrame with columns [date, tone] from VIX history.
    `ticker` is accepted for interface compatibility but unused (VIX is
    market-wide, not per-stock)."""
    vix = yf.Ticker("^VIX")
    hist = vix.history(period=f"{max(days, 30)}d", interval="1d")
    if hist.empty:
        raise ValueError("No VIX data returned")
    hist = hist.reset_index()
    date_col = "Date" if "Date" in hist.columns else hist.columns[0]
    rows = [
        {"date": d.date(), "tone": _vix_to_tone(float(c))}
        for d, c in zip(pd.to_datetime(hist[date_col]), hist["Close"])
    ]
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def get_current_sentiment(ticker: str) -> float:
    """Latest VIX reading, rescaled."""
    vix = yf.Ticker("^VIX")
    hist = vix.history(period="5d")
    if hist.empty:
        raise ValueError("No VIX data returned")
    return _vix_to_tone(float(hist["Close"].iloc[-1]))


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


def _from_yahoo_ticker_rss(ticker: str, max_records: int) -> list:
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
    r = requests.get(url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    return _parse_rss(r.content, max_records, "finance.yahoo.com")


def _from_marketwatch(max_records: int) -> list:
    r = requests.get(MARKETWATCH_RSS_URL, headers=HEADERS, timeout=15)
    r.raise_for_status()
    return _parse_rss(r.content, max_records, "marketwatch.com")


def get_recent_headlines(ticker: str, max_records: int = 8) -> list:
    """Returns a list of {title, url, tone, domain, seendate} dicts,
    pulled fresh every call. Tries the ticker's own Yahoo Finance feed
    first, falls back to MarketWatch's general feed, and returns an
    empty list only if both are unavailable."""
    sources = [
        ("Yahoo Finance", lambda n: _from_yahoo_ticker_rss(ticker, n)),
        ("MarketWatch", _from_marketwatch),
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
    print("Current VIX-based sentiment:", get_current_sentiment("AAPL"))
    for h in get_recent_headlines("AAPL", max_records=5):
        print("-", h["title"], f"({h['domain']})")

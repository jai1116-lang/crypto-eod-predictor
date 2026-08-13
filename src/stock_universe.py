"""
stock_universe.py
-------------------
A curated list of ~40 liquid, well-known large-cap US stocks across
sectors, used by stock_screener.py to scan for the model's strongest
predicted gainers and losers.

This is NOT the full market -- scanning the entire S&P 500 every run
isn't practical on free, no-key data sources without heavy rate
limiting. This list trades completeness for being fast, reliable, and
covering enough sector diversity to be a meaningful scan. Edit freely.
"""

UNIVERSE = [
    # Big tech / communication services
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "NFLX", "CRM", "ORCL",
    "ADBE", "INTC", "AMD", "CSCO", "DIS", "VZ", "T",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS",
    # Energy
    "XOM", "CVX", "COP",
    # Healthcare
    "JNJ", "PFE", "UNH", "ABBV", "MRK",
    # Consumer staples / retail
    "WMT", "COST", "PG", "KO", "PEP", "HD", "MCD",
    # Industrials / materials
    "BA", "CAT", "GE", "UNP", "LIN",
]

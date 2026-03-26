"""
data/news_fetcher.py — Financial news ingestion using FREE RSS feeds
No API key required. Optional NewsAPI integration for higher quality.
"""

import feedparser
import requests
import json
import re
from datetime import datetime, timedelta
from typing import Optional
import logging
import time

logger = logging.getLogger(__name__)


class NewsFetcher:
    """
    Fetches financial news from:
    1. Yahoo Finance RSS (free, no key)
    2. Reuters RSS (free)
    3. CoinTelegraph RSS (crypto)
    4. NewsAPI (optional, free tier 100 req/day)
    5. Alpha Vantage News API (optional, 25 req/day)
    """

    # Free RSS feed templates
    RSS_SOURCES = {
        "yahoo_finance_ticker": "https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US",
        "yahoo_finance_general": "https://finance.yahoo.com/news/rssindex",
        "marketwatch": "https://www.marketwatch.com/rss/topstories",
        "seeking_alpha": "https://seekingalpha.com/market_currents.xml",
        "cointelegraph": "https://cointelegraph.com/rss",
        "coindesk": "https://coindesk.com/arc/outboundfeeds/rss/",
        "reuters_business": "https://feeds.reuters.com/reuters/businessNews",
        "benzinga": "https://www.benzinga.com/feed",
    }

    # Alpha Vantage free news endpoint
    AV_NEWS_URL = "https://www.alphavantage.co/query?function=NEWS_SENTIMENT&tickers={symbol}&apikey={key}&limit=20"

    # NewsAPI endpoint
    NEWSAPI_URL = "https://newsapi.org/v2/everything?q={query}&sortBy=publishedAt&language=en&pageSize=20&apiKey={key}"

    def __init__(self, newsapi_key: str = "", alpha_vantage_key: str = ""):
        self.newsapi_key = newsapi_key
        self.alpha_vantage_key = alpha_vantage_key
        self._cache: dict = {}
        self._cache_expiry: dict = {}
        self.cache_ttl = 300  # 5 minutes
        self.headers = {
            "User-Agent": "Mozilla/5.0 (compatible; FinancialBot/1.0)"
        }

    def _is_cache_valid(self, key: str) -> bool:
        return key in self._cache and datetime.now() < self._cache_expiry.get(key, datetime.min)

    def _set_cache(self, key: str, data):
        self._cache[key] = data
        self._cache_expiry[key] = datetime.now() + timedelta(seconds=self.cache_ttl)

    def fetch_rss(self, url: str, max_items: int = 15) -> list:
        """Parse an RSS feed and return cleaned article list."""
        try:
            feed = feedparser.parse(url)
            articles = []
            cutoff = datetime.now() - timedelta(days=3)

            for entry in feed.entries[:max_items]:
                # Parse publication date
                pub_date = None
                if hasattr(entry, 'published_parsed') and entry.published_parsed:
                    try:
                        pub_date = datetime(*entry.published_parsed[:6])
                    except Exception:
                        pub_date = datetime.now()
                else:
                    pub_date = datetime.now()

                # Skip old news
                if pub_date < cutoff:
                    continue

                title = getattr(entry, 'title', '')
                summary = getattr(entry, 'summary', '') or getattr(entry, 'description', '')

                # Clean HTML tags
                summary = re.sub(r'<[^>]+>', '', summary).strip()
                summary = summary[:500]  # Truncate

                articles.append({
                    "title": title,
                    "summary": summary,
                    "url": getattr(entry, 'link', ''),
                    "published": pub_date.isoformat(),
                    "source": feed.feed.get('title', 'RSS Feed'),
                })

            return articles

        except Exception as e:
            logger.warning(f"RSS fetch failed for {url}: {e}")
            return []

    def fetch_for_symbol(self, symbol: str, max_articles: int = 20) -> list:
        """
        Fetch all available news for a given symbol.
        Combines multiple free sources.
        """
        cache_key = f"news_{symbol}"
        if self._is_cache_valid(cache_key):
            return self._cache[cache_key]

        articles = []
        symbol_clean = symbol.replace("-USD", "").replace("^", "")

        # Source 1: Yahoo Finance ticker-specific RSS (most relevant)
        yf_url = self.RSS_SOURCES["yahoo_finance_ticker"].format(symbol=symbol)
        articles += self.fetch_rss(yf_url, max_items=10)

        # Source 2: CoinTelegraph for crypto
        if symbol.endswith("-USD") or symbol in ["BTC", "ETH", "SOL"]:
            articles += self.fetch_rss(self.RSS_SOURCES["cointelegraph"], max_items=8)
            articles += self.fetch_rss(self.RSS_SOURCES["coindesk"], max_items=5)

        # Source 3: Alpha Vantage News API (if key provided)
        if self.alpha_vantage_key and len(articles) < 5:
            av_articles = self._fetch_alpha_vantage_news(symbol)
            articles += av_articles

        # Source 4: NewsAPI (if key provided)
        if self.newsapi_key and len(articles) < 10:
            newsapi_articles = self._fetch_newsapi(symbol_clean)
            articles += newsapi_articles

        # Fallback: general finance RSS
        if len(articles) < 3:
            articles += self.fetch_rss(self.RSS_SOURCES["yahoo_finance_general"], max_items=5)
            articles += self.fetch_rss(self.RSS_SOURCES["marketwatch"], max_items=5)

        # Deduplicate by title similarity
        articles = self._deduplicate(articles)

        # Sort by date (newest first)
        articles.sort(key=lambda x: x.get("published", ""), reverse=True)
        articles = articles[:max_articles]

        self._set_cache(cache_key, articles)
        logger.info(f"Fetched {len(articles)} articles for {symbol}")
        return articles

    def _fetch_alpha_vantage_news(self, symbol: str) -> list:
        """Alpha Vantage news sentiment API (free: 25 req/day)."""
        try:
            url = self.AV_NEWS_URL.format(symbol=symbol, key=self.alpha_vantage_key)
            resp = requests.get(url, headers=self.headers, timeout=10)
            data = resp.json()

            articles = []
            for item in data.get("feed", []):
                articles.append({
                    "title": item.get("title", ""),
                    "summary": item.get("summary", "")[:500],
                    "url": item.get("url", ""),
                    "published": item.get("time_published", ""),
                    "source": item.get("source", "Alpha Vantage"),
                    "av_sentiment": item.get("overall_sentiment_label", ""),
                    "av_sentiment_score": item.get("overall_sentiment_score", 0),
                })
            return articles

        except Exception as e:
            logger.warning(f"Alpha Vantage news failed: {e}")
            return []

    def _fetch_newsapi(self, query: str) -> list:
        """NewsAPI.org (free: 100 req/day)."""
        try:
            url = self.NEWSAPI_URL.format(query=query, key=self.newsapi_key)
            resp = requests.get(url, headers=self.headers, timeout=10)
            data = resp.json()

            articles = []
            for item in data.get("articles", []):
                articles.append({
                    "title": item.get("title", ""),
                    "summary": (item.get("description") or "")[:500],
                    "url": item.get("url", ""),
                    "published": item.get("publishedAt", ""),
                    "source": item.get("source", {}).get("name", "NewsAPI"),
                })
            return articles

        except Exception as e:
            logger.warning(f"NewsAPI fetch failed: {e}")
            return []

    def _deduplicate(self, articles: list) -> list:
        """Remove duplicate articles based on title similarity."""
        seen_titles = set()
        unique = []
        for a in articles:
            title_key = a["title"].lower()[:60]
            if title_key not in seen_titles and title_key:
                seen_titles.add(title_key)
                unique.append(a)
        return unique

    def extract_key_events(self, articles: list, symbol: str) -> list:
        """
        Detect high-impact events from news headlines.
        Returns list of categorized events.
        """
        symbol_clean = symbol.replace("-USD", "").upper()
        events = []

        # Event detection keywords
        event_patterns = {
            "EARNINGS": ["earnings", "eps", "revenue", "beat", "miss", "quarterly", "profit", "loss"],
            "ANALYST": ["upgrade", "downgrade", "price target", "buy rating", "sell rating", "outperform", "underperform"],
            "ACQUISITION": ["acquire", "merger", "buyout", "takeover", "deal", "acquisition"],
            "REGULATORY": ["sec", "ftc", "doj", "antitrust", "fine", "lawsuit", "regulation", "ban"],
            "PRODUCT": ["launch", "release", "unveil", "announce", "new product", "partnership"],
            "MACRO": ["fed", "interest rate", "inflation", "gdp", "recession", "cpi", "pce"],
            "INSIDER": ["insider", "ceo", "cfo", "executive", "resign", "appoint"],
            "CRYPTO_SPECIFIC": ["etf", "halving", "adoption", "institutional", "wallet", "hack", "defi"],
        }

        for article in articles:
            text = (article["title"] + " " + article.get("summary", "")).lower()

            # Only include if relevant to our symbol
            if symbol_clean.lower() not in text and len(symbol_clean) > 3:
                # Still include macro/market-wide events
                if not any(k in text for k in ["fed", "market", "stock", "crypto", "bitcoin"]):
                    continue

            for event_type, keywords in event_patterns.items():
                if any(kw in text for kw in keywords):
                    events.append({
                        "type": event_type,
                        "headline": article["title"],
                        "published": article["published"],
                        "source": article["source"],
                    })
                    break  # One event type per article

        return events[:10]  # Top 10 most relevant events

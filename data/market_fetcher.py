"""
data/market_fetcher.py — Real-time market data ingestion layer
Uses yfinance (free, no API key) + Alpha Vantage fallback
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class MarketDataFetcher:
    """
    Fetches OHLCV data, company info, and real-time quotes
    for any asset supported by Yahoo Finance (stocks, crypto, ETFs, indices).
    """

    def __init__(self):
        self._cache: dict = {}
        self._cache_expiry: dict = {}
        self.cache_ttl = 60  # seconds

    def is_cache_valid(self, symbol: str) -> bool:
        if symbol not in self._cache_expiry:
            return False
        return datetime.now() < self._cache_expiry[symbol]

    def get_price_data(
        self,
        symbol: str,
        period: str = "3mo",
        interval: str = "1d"
    ) -> Optional[pd.DataFrame]:
        """
        Fetch OHLCV data. Returns DataFrame with columns:
        Open, High, Low, Close, Volume, Dividends, Stock Splits
        """
        cache_key = f"{symbol}_{period}_{interval}"

        if self.is_cache_valid(cache_key):
            logger.debug(f"Cache hit for {symbol}")
            return self._cache[cache_key]

        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)

            if df.empty:
                logger.warning(f"No price data returned for {symbol}")
                return None

            df.index = pd.to_datetime(df.index)
            df = df.sort_index()

            # Store in cache
            self._cache[cache_key] = df
            self._cache_expiry[cache_key] = datetime.now() + timedelta(seconds=self.cache_ttl)

            logger.info(f"Fetched {len(df)} rows for {symbol} ({period}/{interval})")
            return df

        except Exception as e:
            logger.error(f"Error fetching price data for {symbol}: {e}")
            return None

    def get_current_price(self, symbol: str) -> Optional[dict]:
        """Get real-time quote snapshot."""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info

            fast_info = ticker.fast_info
            current_price = getattr(fast_info, 'last_price', None) or info.get('regularMarketPrice')
            prev_close = getattr(fast_info, 'previous_close', None) or info.get('previousClose', current_price)

            if not current_price:
                # Fallback: last row of daily history
                hist = ticker.history(period="2d", interval="1d")
                if not hist.empty:
                    current_price = float(hist['Close'].iloc[-1])
                    prev_close = float(hist['Close'].iloc[-2]) if len(hist) > 1 else current_price

            change = current_price - prev_close if (current_price and prev_close) else 0
            change_pct = (change / prev_close * 100) if prev_close else 0

            return {
                "symbol": symbol,
                "price": round(current_price, 4),
                "prev_close": round(prev_close, 4),
                "change": round(change, 4),
                "change_pct": round(change_pct, 2),
                "timestamp": datetime.now().isoformat(),
            }

        except Exception as e:
            logger.error(f"Error fetching current price for {symbol}: {e}")
            return None

    def get_fundamentals(self, symbol: str) -> dict:
        """
        Fetch fundamental data: P/E, EPS, market cap, revenue growth, etc.
        Returns empty dict for crypto (no fundamentals).
        """
        if symbol.endswith("-USD") or symbol.endswith("USDT"):
            return self._get_crypto_fundamentals(symbol)

        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info

            fundamentals = {
                "name": info.get("longName", symbol),
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "peg_ratio": info.get("pegRatio"),
                "pb_ratio": info.get("priceToBook"),
                "ps_ratio": info.get("priceToSalesTrailing12Months"),
                "ev_ebitda": info.get("enterpriseToEbitda"),
                "eps": info.get("trailingEps"),
                "eps_forward": info.get("forwardEps"),
                "revenue": info.get("totalRevenue"),
                "revenue_growth": info.get("revenueGrowth"),
                "earnings_growth": info.get("earningsGrowth"),
                "profit_margin": info.get("profitMargins"),
                "operating_margin": info.get("operatingMargins"),
                "roe": info.get("returnOnEquity"),
                "roa": info.get("returnOnAssets"),
                "debt_to_equity": info.get("debtToEquity"),
                "current_ratio": info.get("currentRatio"),
                "free_cashflow": info.get("freeCashflow"),
                "dividend_yield": info.get("dividendYield"),
                "beta": info.get("beta"),
                "52w_high": info.get("fiftyTwoWeekHigh"),
                "52w_low": info.get("fiftyTwoWeekLow"),
                "analyst_target": info.get("targetMeanPrice"),
                "analyst_recommendation": info.get("recommendationKey", "none"),
                "num_analysts": info.get("numberOfAnalystOpinions", 0),
                "short_ratio": info.get("shortRatio"),
            }

            # Next earnings date
            try:
                cal = ticker.calendar
                if cal is not None and not cal.empty:
                    if "Earnings Date" in cal.index:
                        fundamentals["next_earnings"] = str(cal.loc["Earnings Date"].iloc[0])
            except Exception:
                pass

            return {k: v for k, v in fundamentals.items() if v is not None}

        except Exception as e:
            logger.error(f"Error fetching fundamentals for {symbol}: {e}")
            return {}

    def _get_crypto_fundamentals(self, symbol: str) -> dict:
        """Crypto-specific data from yfinance."""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            return {
                "name": info.get("name", symbol),
                "market_cap": info.get("marketCap"),
                "circulating_supply": info.get("circulatingSupply"),
                "total_supply": info.get("totalSupply"),
                "volume_24h": info.get("volume24Hr"),
                "asset_type": "crypto",
            }
        except Exception:
            return {"asset_type": "crypto"}

    def get_volume_analysis(self, df: pd.DataFrame) -> dict:
        """Analyze volume patterns."""
        if df is None or df.empty or len(df) < 20:
            return {}

        avg_vol_20 = df["Volume"].rolling(20).mean().iloc[-1]
        current_vol = df["Volume"].iloc[-1]
        vol_ratio = current_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0

        # Volume trend
        vol_5d = df["Volume"].iloc[-5:].mean()
        vol_20d = df["Volume"].iloc[-20:].mean()
        vol_trend = "INCREASING" if vol_5d > vol_20d * 1.1 else (
            "DECREASING" if vol_5d < vol_20d * 0.9 else "STABLE"
        )

        return {
            "current": int(current_vol),
            "avg_20d": int(avg_vol_20),
            "ratio": round(vol_ratio, 2),
            "trend": vol_trend,
            "is_high_volume": vol_ratio > 1.5,
            "is_climax": vol_ratio > 3.0,
        }

    def get_multi_asset_snapshot(self, symbols: list) -> dict:
        """Batch fetch current prices for multiple assets."""
        results = {}
        for symbol in symbols:
            quote = self.get_current_price(symbol)
            if quote:
                results[symbol] = quote
        return results

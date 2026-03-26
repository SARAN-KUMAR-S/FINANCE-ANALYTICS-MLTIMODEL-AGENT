"""
config.py — System configuration for Multi-Agent Financial Intelligence
All free-tier sources used. Add optional API keys to enhance data quality.
"""

# ─────────────────────────────────────────────
# OPTIONAL API KEYS (free tiers)
# ─────────────────────────────────────────────
NEWS_API_KEY = ""           # https://newsapi.org (free: 100 req/day)
ALPHA_VANTAGE_KEY = ""      # https://alphavantage.co (free: 25 req/day)

# ─────────────────────────────────────────────
# HUGGINGFACE MODELS (downloaded automatically, no key needed)
# ─────────────────────────────────────────────
SENTIMENT_MODEL = "ProsusAI/finbert"          # Financial-domain BERT
SUMMARIZER_MODEL = "facebook/bart-large-cnn"  # News summarization (optional, heavy)
USE_LIGHTWEIGHT_MODE = True   # Set False to enable full transformer models
                              # True = fast rule-based fallback (no GPU needed)

# ─────────────────────────────────────────────
# FREE NEWS RSS FEEDS (no API key required)
# ─────────────────────────────────────────────
RSS_FEEDS = {
    "general": [
        "https://feeds.finance.yahoo.com/rss/2.0/headline",
        "https://www.reutersagency.com/feed/?taxonomy=best-topics&post_type=best",
        "https://feeds.bloomberg.com/markets/news.rss",
    ],
    "crypto": [
        "https://cointelegraph.com/rss",
        "https://coindesk.com/arc/outboundfeeds/rss/",
    ],
    "stocks": [
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}",
        "https://www.marketwatch.com/rss/topstories",
        "https://finance.yahoo.com/news/rssindex",
    ]
}

# ─────────────────────────────────────────────
# TECHNICAL ANALYSIS SETTINGS
# ─────────────────────────────────────────────
TA_CONFIG = {
    "rsi_period": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "bb_period": 20,
    "bb_std": 2,
    "ma_short": 20,
    "ma_mid": 50,
    "ma_long": 200,
    "volume_ma": 20,
    "atr_period": 14,
    "stoch_k": 14,
    "stoch_d": 3,
}

# ─────────────────────────────────────────────
# AGENT WEIGHTS FOR DECISION ENGINE
# ─────────────────────────────────────────────
AGENT_WEIGHTS = {
    "technical": 0.55,      # Slightly favor technical in volatile markets
    "fundamental": 0.45,
}

# Adjust based on market conditions
WEIGHT_ADJUSTMENTS = {
    "high_volatility": {"technical": 0.65, "fundamental": 0.35},
    "low_volatility":  {"technical": 0.45, "fundamental": 0.55},
    "crypto":          {"technical": 0.70, "fundamental": 0.30},
    "earnings_week":   {"technical": 0.40, "fundamental": 0.60},
}

# ─────────────────────────────────────────────
# DECISION THRESHOLDS
# ─────────────────────────────────────────────
DECISION_THRESHOLDS = {
    "strong_buy":  75,
    "buy":         55,
    "hold_upper":  54,
    "hold_lower":  46,
    "sell":        45,
    "strong_sell": 25,
}

# ─────────────────────────────────────────────
# RISK LEVELS
# ─────────────────────────────────────────────
RISK_CONFIG = {
    "low_threshold":    35,
    "medium_threshold": 65,
    "high_above":       66,
}

# ─────────────────────────────────────────────
# MEMORY / STORAGE
# ─────────────────────────────────────────────
MEMORY_DB_PATH = "./data/agent_memory.db"
MAX_MEMORY_ENTRIES = 100     # Per asset
MEMORY_LOOKBACK_DAYS = 30

# ─────────────────────────────────────────────
# SCHEDULER
# ─────────────────────────────────────────────
REFRESH_INTERVAL_SECONDS = 60
DATA_LOOKBACK_PERIOD = "3mo"   # yfinance period
DATA_INTERVAL = "1d"           # yfinance interval: 1m, 5m, 1h, 1d

# ─────────────────────────────────────────────
# SUPPORTED ASSETS
# ─────────────────────────────────────────────
DEFAULT_ASSETS = ["AAPL", "MSFT", "TSLA", "BTC-USD", "ETH-USD"]

ASSET_TYPES = {
    "crypto": ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"],
    "tech":   ["AAPL", "MSFT", "GOOGL", "META", "NVDA", "TSLA", "AMZN"],
    "finance":["JPM", "BAC", "GS", "MS"],
    "index":  ["^GSPC", "^DJI", "^IXIC", "^VIX"],
}

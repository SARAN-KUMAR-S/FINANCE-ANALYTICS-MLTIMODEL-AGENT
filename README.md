# 🧠 Multi-Agent Financial Intelligence System

A two-agent AI system where a **Technical Analyst** and **Fundamental Analyst** collaborate, debate, and produce unified trading decisions using real-time market data.

---

## 📁 Project Structure

```
financial_intelligence/
├── main.py                    # Entry point (CLI + scheduler)
├── config.py                  # Configuration & API keys
├── requirements.txt
├── agents/
│   ├── technical_agent.py     # Agent 1: Technical Analysis
│   └── fundamental_agent.py   # Agent 2: Fundamental Analysis
├── data/
│   ├── market_fetcher.py      # Real-time price data (yfinance)
│   └── news_fetcher.py        # Live news (NewsAPI / RSS)
├── engine/
│   ├── debate_engine.py       # Agent debate logic
│   └── decision_engine.py     # Final BUY/SELL/HOLD decision
├── utils/
│   ├── indicators.py          # RSI, MACD, Bollinger, etc.
│   ├── sentiment.py           # HuggingFace sentiment model
│   └── memory.py              # Agent memory (SQLite)
└── dashboard/
    └── app.py                 # Streamlit dashboard
```

---

## ⚙️ Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys (optional - free tiers work)
Edit `config.py`:
```python
NEWS_API_KEY = "your_newsapi_key"      # newsapi.org (free tier)
ALPHA_VANTAGE_KEY = "your_key"         # alphavantage.co (free)
```

### 3. Run CLI Analysis
```bash
# Analyze a single asset
python main.py --asset AAPL

# Analyze multiple assets
python main.py --assets AAPL BTC-USD TSLA MSFT

# Auto-refresh every 60 seconds
python main.py --asset AAPL --watch
```

### 4. Launch Dashboard
```bash
streamlit run dashboard/app.py
```

---

## 🔄 How It Works

```
[Market Data]  [News/Sentiment]
      │               │
      ▼               ▼
[Technical Agent] [Fundamental Agent]
      │               │
      └──────┬─────────┘
             ▼
      [Debate Engine]
    (agents critique each other)
             │
             ▼
     [Decision Engine]
    (weighted scoring)
             │
             ▼
    BUY / SELL / HOLD + Risk
```

---

## 📊 Sample Output

```json
{
  "asset": "AAPL",
  "technical_analysis": {
    "trend": "BULLISH",
    "signals": ["Golden Cross (MA50 > MA200)", "RSI: 62 - Healthy momentum"],
    "confidence": 78
  },
  "fundamental_analysis": {
    "sentiment": "POSITIVE",
    "key_events": ["Strong Q4 earnings beat", "iPhone 16 demand up"],
    "confidence": 72
  },
  "debate_summary": "Technical agent notes bullish breakout; Fundamental agent validates with strong earnings. Minor disagreement on macro headwinds.",
  "final_decision": {
    "action": "BUY",
    "confidence": 75,
    "risk": "MEDIUM",
    "reason": "Aligned bullish signals across both frameworks..."
  }
}
```

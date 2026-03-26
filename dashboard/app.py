"""
dashboard/app.py — Streamlit Dashboard for Multi-Agent Financial Intelligence
Run: streamlit run dashboard/app.py
"""

import streamlit as st
import sys
import os
import json
import time
from datetime import datetime
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

st.set_page_config(
    page_title="FinIntel — Multi-Agent AI Trading System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS Styling ────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    .main { background: #0a0e1a; }
    .block-container { padding-top: 1rem; }

    .metric-card {
        background: linear-gradient(135deg, #111827 0%, #1a2332 100%);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }

    .action-buy { color: #00ff88; font-size: 2rem; font-weight: 700; font-family: 'IBM Plex Mono'; }
    .action-sell { color: #ff4444; font-size: 2rem; font-weight: 700; font-family: 'IBM Plex Mono'; }
    .action-hold { color: #ffb300; font-size: 2rem; font-weight: 700; font-family: 'IBM Plex Mono'; }

    .agent-card {
        background: #111827;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 1.2rem;
        height: 100%;
    }

    .debate-round {
        background: #0d1420;
        border-left: 3px solid #1e88e5;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
    }

    .signal-bull { color: #00ff88; font-size: 0.85rem; }
    .signal-bear { color: #ff4444; font-size: 0.85rem; }
    .signal-neu  { color: #ffb300; font-size: 0.85rem; }

    .tag-buy  { background: rgba(0,255,136,0.15); color: #00ff88; border: 1px solid #00ff88; border-radius: 4px; padding: 2px 8px; font-size: 0.75rem; font-family: monospace; }
    .tag-sell { background: rgba(255,68,68,0.15); color: #ff4444; border: 1px solid #ff4444; border-radius: 4px; padding: 2px 8px; font-size: 0.75rem; font-family: monospace; }
    .tag-hold { background: rgba(255,179,0,0.15); color: #ffb300; border: 1px solid #ffb300; border-radius: 4px; padding: 2px 8px; font-size: 0.75rem; font-family: monospace; }

    .confidence-bar-bg {
        background: #1e3a5f;
        border-radius: 8px;
        height: 8px;
        margin: 4px 0;
    }

    hr { border-color: #1e3a5f; }

    .stSelectbox label, .stMultiSelect label { color: #8ba7c7; }
    .stButton > button {
        background: linear-gradient(135deg, #1e88e5, #0d47a1);
        color: white;
        border: none;
        border-radius: 8px;
        width: 100%;
        font-family: 'IBM Plex Mono';
        font-weight: 600;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)


# ── Lazy import system ─────────────────────────────────────
@st.cache_resource
def get_system():
    from main import FinancialIntelligenceSystem
    return FinancialIntelligenceSystem(use_transformer=False)


# ── Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 FinIntel")
    st.markdown("**Multi-Agent AI Trading System**")
    st.markdown("---")

    asset_input = st.text_input("Asset Symbol", value="AAPL", placeholder="AAPL, BTC-USD, TSLA...")
    quick_assets = st.multiselect(
        "Quick Select",
        ["AAPL", "MSFT", "TSLA", "NVDA", "GOOGL", "BTC-USD", "ETH-USD", "SPY"],
        default=[]
    )

    use_transformer = st.checkbox("Use FinBERT (requires torch)", value=False)
    auto_refresh = st.checkbox("Auto-refresh (60s)", value=False)

    analyze_btn = st.button("🚀 ANALYZE", use_container_width=True)

    st.markdown("---")
    st.markdown("**About**")
    st.markdown("""
    - 📈 **Agent 1**: Technical Analyst
    - 📰 **Agent 2**: Fundamental Analyst
    - ⚔️ Agents debate each other
    - 🎯 Final weighted decision
    - 💾 Memory across sessions
    """)
    st.markdown("---")
    st.caption("Data: Yahoo Finance (free) | News: RSS Feeds | NLP: HuggingFace FinBERT")


# ── Main Title ────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 1rem 0 0.5rem 0;'>
    <h1 style='font-family: IBM Plex Mono; color: #e2eaf4; font-size: 1.8rem; letter-spacing: 0.1em; margin: 0;'>
        🧠 MULTI-AGENT FINANCIAL INTELLIGENCE
    </h1>
    <p style='color: #4a7fa5; font-family: IBM Plex Mono; font-size: 0.85rem; margin: 0.3rem 0;'>
        TWO AI AGENTS · DEBATE · DECIDE
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()


# ── Analysis Session State ─────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = {}
if "last_analyzed" not in st.session_state:
    st.session_state.last_analyzed = None


def run_analysis(symbol):
    """Run analysis and store result."""
    with st.spinner(f"🔍 Analyzing {symbol}..."):
        try:
            system = get_system()
            result = system.analyze(symbol)
            st.session_state.results[symbol] = result
            st.session_state.last_analyzed = symbol
            return result
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            return None


# ── Trigger Analysis ───────────────────────────────────────
if analyze_btn:
    symbols = [asset_input.upper()] + [s for s in quick_assets if s != asset_input.upper()]
    for sym in symbols[:4]:  # Limit to 4
        run_analysis(sym)


# ── Auto refresh ───────────────────────────────────────────
if auto_refresh and st.session_state.last_analyzed:
    time.sleep(60)
    run_analysis(st.session_state.last_analyzed)
    st.rerun()


# ── Display Results ────────────────────────────────────────
if not st.session_state.results:
    # Welcome state
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class='agent-card' style='text-align:center'>
            <div style='font-size: 3rem'>📈</div>
            <h3 style='color: #4fc3f7; margin: 0.5rem 0;'>Technical Analyst</h3>
            <p style='color: #8ba7c7; font-size: 0.9rem;'>
                Analyzes price action, RSI, MACD, Bollinger Bands, volume, support/resistance
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='agent-card' style='text-align:center; border-color: #ff9800'>
            <div style='font-size: 3rem'>⚔️</div>
            <h3 style='color: #ffb74d; margin: 0.5rem 0;'>Debate Engine</h3>
            <p style='color: #8ba7c7; font-size: 0.9rem;'>
                Agents critique each other, adjust stances, resolve conflicts via weighted scoring
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class='agent-card' style='text-align:center; border-color: #4caf50'>
            <div style='font-size: 3rem'>📰</div>
            <h3 style='color: #81c784; margin: 0.5rem 0;'>Fundamental Analyst</h3>
            <p style='color: #8ba7c7; font-size: 0.9rem;'>
                Analyzes news sentiment, valuation, earnings, macro environment via FinBERT NLP
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style='text-align:center; padding: 3rem; color: #4a7fa5;'>
        <p style='font-size: 1.1rem;'>Enter an asset symbol and click <strong style='color:#1e88e5'>ANALYZE</strong> to begin</p>
        <p style='font-family: monospace; font-size: 0.85rem;'>Supports: Stocks (AAPL, TSLA, MSFT) · Crypto (BTC-USD, ETH-USD) · ETFs (SPY, QQQ)</p>
    </div>
    """, unsafe_allow_html=True)

else:
    # Show tabs for each analyzed asset
    symbols_analyzed = list(st.session_state.results.keys())
    tabs = st.tabs([f"{'🟢' if st.session_state.results[s].get('final_decision', {}).get('action', '') in ['BUY', 'STRONG BUY'] else '🔴' if st.session_state.results[s].get('final_decision', {}).get('action', '') in ['SELL', 'STRONG SELL'] else '🟡'} {s}" for s in symbols_analyzed])

    for i, (symbol, tab) in enumerate(zip(symbols_analyzed, tabs)):
        result = st.session_state.results[symbol]

        with tab:
            if "error" in result:
                st.error(f"Analysis failed for {symbol}: {result['error']}")
                continue

            ta = result.get("technical_analysis", {})
            fa = result.get("fundamental_analysis", {})
            fd = result.get("final_decision", {})
            debate = result.get("debate", {})

            # ── HEADER ROW ─────────────────────────────────────
            col_price, col_action, col_conf, col_risk, col_time = st.columns([2, 1.5, 1, 1, 1.5])

            with col_price:
                price = result.get("current_price")
                price_str = f"${price:,.4f}" if price else "N/A"
                st.markdown(f"""
                <div class='metric-card'>
                    <div style='color: #8ba7c7; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.1em;'>CURRENT PRICE</div>
                    <div style='color: #e2eaf4; font-size: 1.8rem; font-family: IBM Plex Mono; font-weight: 600;'>{price_str}</div>
                    <div style='color: #4a7fa5; font-size: 0.8rem;'>{symbol}</div>
                </div>
                """, unsafe_allow_html=True)

            with col_action:
                action = fd.get("action", "HOLD")
                css_class = "action-buy" if "BUY" in action else "action-sell" if "SELL" in action else "action-hold"
                st.markdown(f"""
                <div class='metric-card'>
                    <div style='color: #8ba7c7; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.1em;'>DECISION</div>
                    <div class='{css_class}'>{action}</div>
                </div>
                """, unsafe_allow_html=True)

            with col_conf:
                conf = fd.get("confidence", 50)
                color = "#00ff88" if conf > 65 else "#ffb300" if conf > 45 else "#ff4444"
                st.markdown(f"""
                <div class='metric-card'>
                    <div style='color: #8ba7c7; font-size: 0.75rem; letter-spacing: 0.1em;'>CONFIDENCE</div>
                    <div style='color: {color}; font-size: 1.6rem; font-family: IBM Plex Mono; font-weight: 600;'>{conf:.0f}%</div>
                </div>
                """, unsafe_allow_html=True)

            with col_risk:
                risk = fd.get("risk", "MEDIUM")
                risk_color = {"LOW": "#00ff88", "MEDIUM": "#ffb300", "HIGH": "#ff4444"}.get(risk, "#ffb300")
                st.markdown(f"""
                <div class='metric-card'>
                    <div style='color: #8ba7c7; font-size: 0.75rem; letter-spacing: 0.1em;'>RISK</div>
                    <div style='color: {risk_color}; font-size: 1.6rem; font-family: IBM Plex Mono; font-weight: 600;'>{risk}</div>
                </div>
                """, unsafe_allow_html=True)

            with col_time:
                ts = result.get("timestamp", "")
                ts_str = ts[:19].replace("T", " ") if ts else "N/A"
                conflict_icon = "⚠️" if debate.get("conflict_detected") else "✅"
                st.markdown(f"""
                <div class='metric-card'>
                    <div style='color: #8ba7c7; font-size: 0.75rem; letter-spacing: 0.1em;'>DEBATE</div>
                    <div style='color: #e2eaf4; font-size: 1.4rem;'>{conflict_icon}</div>
                    <div style='color: #4a7fa5; font-size: 0.7rem;'>{debate.get('conflict_severity', 'NONE')}</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("")

            # ── AGENT PANELS ───────────────────────────────────
            col_ta, col_fa = st.columns(2)

            with col_ta:
                ta_action = ta.get("action", "HOLD")
                ta_conf = ta.get("confidence", 50)
                action_color = "#00ff88" if ta_action == "BUY" else "#ff4444" if ta_action == "SELL" else "#ffb300"
                tag_class = "tag-buy" if ta_action == "BUY" else "tag-sell" if ta_action == "SELL" else "tag-hold"

                st.markdown(f"""
                <div class='agent-card'>
                    <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem;'>
                        <h3 style='color: #4fc3f7; margin:0; font-family: IBM Plex Mono; font-size: 1rem;'>📈 TECHNICAL ANALYST</h3>
                        <span class='{tag_class}'>{ta_action} {ta_conf:.0f}%</span>
                    </div>
                """, unsafe_allow_html=True)

                indicators = ta.get("indicators", {})

                # Key metrics table
                metric_rows = [
                    ("Trend", f"{ta.get('trend', 'N/A')} ({ta.get('trend_strength', '')})"),
                    ("RSI", f"{indicators.get('rsi', 'N/A')}"),
                    ("MACD", "Bullish ✓" if indicators.get("macd_bullish") else "Bearish ✗"),
                    ("Above MA200", "Yes ✓" if indicators.get("above_ma200") else "No ✗"),
                    ("Volume Ratio", f"{indicators.get('volume_ratio', 1):.1f}x avg"),
                    ("Volatility", indicators.get("volatility", "N/A")),
                    ("BB Position", indicators.get("bb_position", "N/A")),
                ]

                metrics_html = "".join([
                    f"<div style='display:flex; justify-content:space-between; padding: 3px 0; border-bottom: 1px solid #1a2a3a;'>"
                    f"<span style='color:#8ba7c7; font-size:0.8rem;'>{k}</span>"
                    f"<span style='color:#e2eaf4; font-size:0.8rem; font-family:monospace;'>{v}</span>"
                    f"</div>"
                    for k, v in metric_rows
                ])
                st.markdown(metrics_html, unsafe_allow_html=True)

                # Key signals
                st.markdown("<div style='margin-top:0.8rem;'><span style='color:#8ba7c7; font-size:0.75rem;'>KEY SIGNALS</span></div>", unsafe_allow_html=True)
                for sig in ta.get("signals", [])[:4]:
                    st.markdown(f"<div style='color:#c5d4e8; font-size:0.78rem; padding: 2px 0;'>{sig}</div>", unsafe_allow_html=True)

                # Chart patterns
                patterns = ta.get("chart_patterns", [])
                if patterns:
                    st.markdown("<div style='margin-top:0.5rem;'><span style='color:#8ba7c7; font-size:0.75rem;'>PATTERNS DETECTED</span></div>", unsafe_allow_html=True)
                    for p in patterns[:3]:
                        st.markdown(f"<div style='color:#ffcc80; font-size:0.78rem;'>◆ {p}</div>", unsafe_allow_html=True)

                st.markdown("</div>", unsafe_allow_html=True)

            with col_fa:
                fa_action = fa.get("action", "HOLD")
                fa_conf = fa.get("confidence", 50)
                fa_tag = "tag-buy" if fa_action == "BUY" else "tag-sell" if fa_action == "SELL" else "tag-hold"
                sentiment = fa.get("sentiment", "NEUTRAL")
                sent_color = "#00ff88" if sentiment == "POSITIVE" else "#ff4444" if sentiment == "NEGATIVE" else "#ffb300"

                st.markdown(f"""
                <div class='agent-card' style='border-color: #1a4a2a;'>
                    <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem;'>
                        <h3 style='color: #81c784; margin:0; font-family: IBM Plex Mono; font-size: 1rem;'>📰 FUNDAMENTAL ANALYST</h3>
                        <span class='{fa_tag}'>{fa_action} {fa_conf:.0f}%</span>
                    </div>
                """, unsafe_allow_html=True)

                sent_breakdown = fa.get("sentiment_breakdown", {})
                fa_metrics = [
                    ("Sentiment", f"<span style='color:{sent_color}'>{sentiment}</span>"),
                    ("Articles Analyzed", str(sent_breakdown.get("articles_analyzed", 0))),
                    ("Positive News", f"{sent_breakdown.get('positive_pct', 0):.0f}%"),
                    ("Negative News", f"{sent_breakdown.get('negative_pct', 0):.0f}%"),
                    ("Valuation", fa.get("valuation", "N/A")),
                    ("Analyst Consensus", fa.get("analyst_consensus", "N/A")),
                    ("Macro Environment", fa.get("macro_environment", "N/A")),
                ]

                fa_metrics_html = "".join([
                    f"<div style='display:flex; justify-content:space-between; padding: 3px 0; border-bottom: 1px solid #1a2a3a;'>"
                    f"<span style='color:#8ba7c7; font-size:0.8rem;'>{k}</span>"
                    f"<span style='color:#e2eaf4; font-size:0.8rem; font-family:monospace;'>{v}</span>"
                    f"</div>"
                    for k, v in fa_metrics
                ])
                st.markdown(fa_metrics_html, unsafe_allow_html=True)

                # Key events
                events = fa.get("key_events", [])
                if events:
                    st.markdown("<div style='margin-top:0.8rem;'><span style='color:#8ba7c7; font-size:0.75rem;'>KEY EVENTS</span></div>", unsafe_allow_html=True)
                    for evt in events[:3]:
                        if isinstance(evt, dict):
                            headline = evt.get("headline", "")[:70]
                            etype = evt.get("type", "")
                        else:
                            headline = str(evt)[:70]
                            etype = ""
                        st.markdown(f"<div style='color:#c5d4e8; font-size:0.75rem; padding: 2px 0;'><span style='color:#64b5f6;'>[{etype}]</span> {headline}</div>", unsafe_allow_html=True)

                st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("")

            # ── DEBATE SECTION ──────────────────────────────────
            with st.expander("⚔️ Agent Debate", expanded=True):
                debate_rounds = debate.get("rounds", [])
                if debate_rounds:
                    for round_data in debate_rounds:
                        round_num = round_data.get("round", 0)
                        round_title = round_data.get("title", "")

                        st.markdown(f"**Round {round_num}: {round_title}**")

                        r_col1, r_col2 = st.columns(2)
                        with r_col1:
                            ta_data = round_data.get("technical", {})
                            st.markdown(f"""
                            <div style='background: #0d1420; border-left: 3px solid #4fc3f7; padding: 0.7rem; border-radius: 0 8px 8px 0; margin-bottom: 0.5rem;'>
                                <div style='color: #4fc3f7; font-size: 0.75rem; font-weight: 600; margin-bottom: 0.3rem;'>📈 {ta_data.get('speaker', 'Technical Analyst')}</div>
                                <div style='color: #c5d4e8; font-size: 0.8rem;'>{str(ta_data.get('statement', ''))[:250]}</div>
                                {f"<div style='color: #4fc3f7; font-size: 0.75rem; margin-top: 0.3rem; font-family: monospace;'>→ {ta_data.get('stance', '')} ({ta_data.get('confidence', '')}%)</div>" if 'stance' in ta_data else ""}
                            </div>
                            """, unsafe_allow_html=True)

                        with r_col2:
                            fa_data = round_data.get("fundamental", {})
                            st.markdown(f"""
                            <div style='background: #0d1420; border-left: 3px solid #81c784; padding: 0.7rem; border-radius: 0 8px 8px 0; margin-bottom: 0.5rem;'>
                                <div style='color: #81c784; font-size: 0.75rem; font-weight: 600; margin-bottom: 0.3rem;'>📰 {fa_data.get('speaker', 'Fundamental Analyst')}</div>
                                <div style='color: #c5d4e8; font-size: 0.8rem;'>{str(fa_data.get('statement', ''))[:250]}</div>
                                {f"<div style='color: #81c784; font-size: 0.75rem; margin-top: 0.3rem; font-family: monospace;'>→ {fa_data.get('stance', '')} ({fa_data.get('confidence', '')}%)</div>" if 'stance' in fa_data else ""}
                            </div>
                            """, unsafe_allow_html=True)

                debate_summary = result.get("debate_summary", "")
                if debate_summary:
                    st.markdown(f"""
                    <div style='background: #1a1f2e; border: 1px solid #1e3a5f; border-radius: 8px; padding: 0.8rem; margin-top: 0.5rem;'>
                        <span style='color: #64b5f6; font-size: 0.75rem; font-weight: 600;'>DEBATE SUMMARY</span><br>
                        <span style='color: #c5d4e8; font-size: 0.82rem;'>{debate_summary[:400]}</span>
                    </div>
                    """, unsafe_allow_html=True)

            # ── FINAL DECISION EXPLANATION ─────────────────────
            reason = fd.get("reason", "")
            if reason:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #0d1f0d 0%, #0a1a2a 100%);
                            border: 1px solid #2a5a2a; border-radius: 10px; padding: 1rem; margin-top: 0.5rem;'>
                    <div style='color: #81c784; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.1em; margin-bottom: 0.5rem;'>
                        🎯 DECISION RATIONALE
                    </div>
                    <div style='color: #c5d4e8; font-size: 0.88rem; line-height: 1.6;'>{reason}</div>
                    <div style='display:flex; gap: 1rem; margin-top: 0.8rem; flex-wrap: wrap;'>
                        <span style='color:#8ba7c7; font-size:0.75rem;'>Blended Score: <span style='color:#e2eaf4; font-family:monospace;'>{fd.get('blended_score', 50):.1f}/100</span></span>
                        <span style='color:#8ba7c7; font-size:0.75rem;'>TA Weight: <span style='color:#4fc3f7; font-family:monospace;'>{fd.get('weights_used', {}).get('technical', 0)*100:.0f}%</span></span>
                        <span style='color:#8ba7c7; font-size:0.75rem;'>FA Weight: <span style='color:#81c784; font-family:monospace;'>{fd.get('weights_used', {}).get('fundamental', 0)*100:.0f}%</span></span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # ── JSON Output ────────────────────────────────────
            with st.expander("🔧 Raw JSON Output"):
                st.json(result)

            # ── Re-analyze button ──────────────────────────────
            if st.button(f"🔄 Re-analyze {symbol}", key=f"reanalyze_{symbol}"):
                run_analysis(symbol)
                st.rerun()

# ── Footer ─────────────────────────────────────────────────
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.caption("📡 Data: Yahoo Finance · RSS Feeds")
with col2:
    st.caption("🧠 NLP: HuggingFace FinBERT (ProsusAI)")
with col3:
    st.caption("⚡ No paid APIs required")

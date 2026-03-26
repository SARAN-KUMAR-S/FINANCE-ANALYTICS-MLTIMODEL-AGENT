"""
agents/fundamental_agent.py — Agent 2: Fundamental Analyst
Analyzes news, sentiment, macroeconomic factors, company metrics.
"""

import logging
import math
from datetime import datetime
from typing import Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.sentiment import SentimentAnalyzer
from utils.memory import AgentMemory

logger = logging.getLogger(__name__)


class FundamentalAnalystAgent:
    """
    Agent 2: Fundamental Analyst

    Persona: Narrative-driven, macro-aware, event-focused.
    Believes intrinsic value and information asymmetry drive price.
    Focuses on: earnings, valuation, sentiment, macro environment.

    Output: Structured analysis with BUY/SELL/HOLD signal + confidence score
    """

    AGENT_NAME = "Fundamental Analyst"
    AGENT_ID = "fundamental"
    PERSONA = (
        "I am a fundamental analyst. I believe markets are driven by earnings, "
        "economic conditions, and human sentiment. I distrust pure chart reading "
        "and believe in understanding the business behind the ticker."
    )

    # Valuation benchmarks by sector
    PE_BENCHMARKS = {
        "Technology": 28,
        "Healthcare": 22,
        "Financials": 12,
        "Energy": 10,
        "Consumer Discretionary": 20,
        "Industrials": 18,
        "Communication Services": 22,
        "Consumer Staples": 18,
        "Utilities": 15,
        "Real Estate": 20,
        "Materials": 15,
        "default": 20,
    }

    def __init__(self, memory: AgentMemory = None, use_transformer: bool = False):
        self.sentiment = SentimentAnalyzer(use_transformer=use_transformer)
        self.memory = memory or AgentMemory()

    def analyze(
        self,
        symbol: str,
        news_articles: list,
        fundamentals: dict,
        key_events: list = None,
        current_price: float = None
    ) -> dict:
        """
        Main analysis entry point.

        Args:
            symbol: Asset ticker
            news_articles: List of news article dicts
            fundamentals: Dict of fundamental metrics
            key_events: Detected high-impact events
            current_price: Current market price

        Returns:
            Structured fundamental analysis dict
        """
        logger.info(f"[Fundamental Agent] Analyzing {symbol}...")

        key_events = key_events or []

        # ── Sentiment Analysis ─────────────────────────────────
        sentiment_result = self.sentiment.score_news_articles(news_articles)

        # ── Valuation Analysis ─────────────────────────────────
        valuation = self._analyze_valuation(fundamentals, symbol, current_price)

        # ── Event Analysis ─────────────────────────────────────
        event_impact = self._analyze_events(key_events, news_articles)

        # ── Macro Analysis ─────────────────────────────────────
        macro_signals = self._analyze_macro(news_articles, fundamentals)

        # ── Growth Analysis ────────────────────────────────────
        growth = self._analyze_growth(fundamentals)

        # ── Analyst Consensus ─────────────────────────────────
        analyst_view = self._analyze_consensus(fundamentals)

        # ── Composite Fundamental Score ────────────────────────
        composite_score, score_breakdown = self._compute_composite_score(
            sentiment_result, valuation, event_impact, growth, analyst_view, macro_signals
        )

        # ── Determine Action ───────────────────────────────────
        action = self._determine_action(composite_score, event_impact)

        # ── Compute Confidence ─────────────────────────────────
        confidence = self._compute_confidence(
            composite_score, news_articles, fundamentals, key_events
        )

        # ── Build Key Events List ──────────────────────────────
        formatted_events = self._format_events(key_events, news_articles)

        # ── Risk Assessment ────────────────────────────────────
        risk = self._assess_risk(fundamentals, event_impact, macro_signals)

        # ── Memory Context ─────────────────────────────────────
        memory_context = self.memory.get_context_summary(symbol)

        analysis = {
            "agent": self.AGENT_NAME,
            "symbol": symbol,
            "sentiment": sentiment_result.get("overall_label", "NEUTRAL"),
            "sentiment_score": sentiment_result.get("avg_score", 0),
            "action": action,
            "confidence": confidence,
            "composite_score": round(composite_score, 1),
            "key_events": formatted_events,
            "risk_level": risk,
            "sentiment_breakdown": {
                "positive_pct": sentiment_result.get("positive_pct", 0),
                "negative_pct": sentiment_result.get("negative_pct", 0),
                "neutral_pct": sentiment_result.get("neutral_pct", 0),
                "articles_analyzed": sentiment_result.get("total_analyzed", 0),
            },
            "valuation": valuation,
            "growth_metrics": growth,
            "analyst_consensus": analyst_view,
            "macro_signals": macro_signals,
            "event_impact": event_impact,
            "score_breakdown": score_breakdown,
            "top_bullish_headlines": sentiment_result.get("top_bullish_headlines", [])[:3],
            "top_bearish_headlines": sentiment_result.get("top_bearish_headlines", [])[:3],
            "memory_context": memory_context,
            "summary": self._generate_summary(
                symbol, action, confidence, sentiment_result,
                valuation, growth, formatted_events
            ),
        }

        # Save to memory
        self.memory.save_analysis(symbol, self.AGENT_ID, analysis, confidence, action)

        return analysis

    def _analyze_valuation(self, fundamentals: dict, symbol: str, current_price: float) -> dict:
        """Assess whether asset is over/under/fairly valued."""
        if fundamentals.get("asset_type") == "crypto":
            return {"assessment": "N/A", "reason": "Crypto - no traditional valuation metrics"}

        pe = fundamentals.get("pe_ratio")
        forward_pe = fundamentals.get("forward_pe")
        peg = fundamentals.get("peg_ratio")
        pb = fundamentals.get("pb_ratio")
        ps = fundamentals.get("ps_ratio")
        sector = fundamentals.get("sector", "default")
        analyst_target = fundamentals.get("analyst_target")

        sector_pe = self.PE_BENCHMARKS.get(sector, self.PE_BENCHMARKS["default"])
        assessment_scores = []

        if pe and pe > 0:
            pe_ratio_to_benchmark = pe / sector_pe
            if pe_ratio_to_benchmark < 0.8:
                assessment_scores.append(("bullish", f"P/E {pe:.1f} below sector avg {sector_pe}x - undervalued", 0.8))
            elif pe_ratio_to_benchmark > 1.5:
                assessment_scores.append(("bearish", f"P/E {pe:.1f} well above sector avg {sector_pe}x - overvalued", 0.8))
            else:
                assessment_scores.append(("neutral", f"P/E {pe:.1f} near sector avg {sector_pe}x - fairly valued", 0.5))

        if peg:
            if peg < 1.0:
                assessment_scores.append(("bullish", f"PEG {peg:.2f} < 1.0 - growth underpriced", 0.9))
            elif peg > 2.0:
                assessment_scores.append(("bearish", f"PEG {peg:.2f} > 2.0 - growth overpriced", 0.7))

        if forward_pe and pe:
            if forward_pe < pe * 0.9:
                assessment_scores.append(("bullish", f"Forward P/E {forward_pe:.1f} lower than trailing - earnings acceleration expected", 0.7))

        # Analyst target upside
        if analyst_target and current_price:
            upside = (analyst_target - current_price) / current_price * 100
            if upside > 20:
                assessment_scores.append(("bullish", f"Analyst target ${analyst_target:.0f}: {upside:.0f}% upside", 0.8))
            elif upside < -10:
                assessment_scores.append(("bearish", f"Analyst target ${analyst_target:.0f}: {abs(upside):.0f}% downside", 0.8))

        # Overall valuation assessment
        bull_count = sum(1 for s, _, _ in assessment_scores if s == "bullish")
        bear_count = sum(1 for s, _, _ in assessment_scores if s == "bearish")

        if bull_count > bear_count:
            overall = "UNDERVALUED"
        elif bear_count > bull_count:
            overall = "OVERVALUED"
        else:
            overall = "FAIRLY_VALUED"

        return {
            "assessment": overall,
            "pe_ratio": pe,
            "forward_pe": forward_pe,
            "peg_ratio": peg,
            "sector_avg_pe": sector_pe,
            "analyst_target": analyst_target,
            "details": [d for _, d, _ in assessment_scores],
        }

    def _analyze_growth(self, fundamentals: dict) -> dict:
        """Analyze growth trajectory."""
        if fundamentals.get("asset_type") == "crypto":
            return {}

        rev_growth = fundamentals.get("revenue_growth")
        earn_growth = fundamentals.get("earnings_growth")
        profit_margin = fundamentals.get("profit_margin")
        roe = fundamentals.get("roe")

        score = 0
        signals = []

        if rev_growth is not None:
            if rev_growth > 0.15:
                score += 2
                signals.append(f"🟢 Revenue growth {rev_growth*100:.1f}% YoY - strong")
            elif rev_growth > 0.05:
                score += 1
                signals.append(f"🟡 Revenue growth {rev_growth*100:.1f}% YoY - moderate")
            elif rev_growth < 0:
                score -= 2
                signals.append(f"🔴 Revenue declining {rev_growth*100:.1f}% YoY - concerning")

        if earn_growth is not None:
            if earn_growth > 0.20:
                score += 2
                signals.append(f"🟢 Earnings growth {earn_growth*100:.1f}% YoY - impressive")
            elif earn_growth > 0:
                score += 1
                signals.append(f"🟡 Earnings growth {earn_growth*100:.1f}% YoY - positive")
            elif earn_growth < -0.10:
                score -= 2
                signals.append(f"🔴 Earnings contraction {earn_growth*100:.1f}% - negative")

        if profit_margin is not None:
            if profit_margin > 0.20:
                signals.append(f"🟢 High profit margin {profit_margin*100:.1f}%")
            elif profit_margin < 0:
                signals.append(f"🔴 Negative profit margin {profit_margin*100:.1f}%")
                score -= 1

        return {
            "growth_score": score,
            "revenue_growth": rev_growth,
            "earnings_growth": earn_growth,
            "profit_margin": profit_margin,
            "roe": roe,
            "signals": signals,
        }

    def _analyze_consensus(self, fundamentals: dict) -> dict:
        """Analyze Wall Street analyst consensus."""
        rec = fundamentals.get("analyst_recommendation", "none")
        num_analysts = fundamentals.get("num_analysts", 0)

        rec_map = {
            "strong_buy": ("BUY", 2),
            "buy": ("BUY", 1),
            "hold": ("HOLD", 0),
            "underperform": ("SELL", -1),
            "sell": ("SELL", -2),
            "none": ("HOLD", 0),
        }

        label, score = rec_map.get(rec.lower(), ("HOLD", 0))

        return {
            "recommendation": label,
            "raw_recommendation": rec,
            "num_analysts": num_analysts,
            "score": score,
            "reliable": num_analysts >= 5,
        }

    def _analyze_events(self, key_events: list, articles: list) -> dict:
        """Assess the impact of detected events."""
        if not key_events:
            return {"impact": "NONE", "score": 0, "events": []}

        impact_score = 0
        high_impact = []

        event_weights = {
            "EARNINGS": 3,
            "ANALYST": 2,
            "ACQUISITION": 2,
            "REGULATORY": -2,
            "PRODUCT": 1,
            "MACRO": 1,
            "INSIDER": 1,
            "CRYPTO_SPECIFIC": 1,
        }

        for event in key_events:
            event_type = event.get("type", "UNKNOWN")
            headline = event.get("headline", "")
            weight = event_weights.get(event_type, 1)

            # Determine if positive or negative event
            neg_words = ["miss", "loss", "decline", "ban", "lawsuit", "investigation", "resign", "warning", "crash"]
            pos_words = ["beat", "launch", "upgrade", "record", "partnership", "acquire", "exceed"]

            headline_lower = headline.lower()
            is_negative = any(w in headline_lower for w in neg_words)
            is_positive = any(w in headline_lower for w in pos_words)

            if is_negative:
                impact_score -= weight
                high_impact.append(f"🔴 {event_type}: {headline[:80]}")
            elif is_positive:
                impact_score += weight
                high_impact.append(f"🟢 {event_type}: {headline[:80]}")
            else:
                high_impact.append(f"🟡 {event_type}: {headline[:80]}")

        if impact_score >= 3:
            impact_level = "HIGHLY_POSITIVE"
        elif impact_score >= 1:
            impact_level = "POSITIVE"
        elif impact_score <= -3:
            impact_level = "HIGHLY_NEGATIVE"
        elif impact_score <= -1:
            impact_level = "NEGATIVE"
        else:
            impact_level = "NEUTRAL"

        return {
            "impact": impact_level,
            "score": impact_score,
            "events": high_impact[:5],
        }

    def _analyze_macro(self, articles: list, fundamentals: dict) -> dict:
        """Detect macro environment signals from news."""
        macro_keywords = {
            "bullish": ["rate cut", "stimulus", "gdp growth", "employment growth", "soft landing"],
            "bearish": ["rate hike", "inflation", "recession", "layoffs", "contraction", "debt ceiling"],
        }

        all_text = " ".join([
            (a.get("title", "") + " " + a.get("summary", "")).lower()
            for a in articles
        ])

        bull_count = sum(all_text.count(kw) for kw in macro_keywords["bullish"])
        bear_count = sum(all_text.count(kw) for kw in macro_keywords["bearish"])

        beta = fundamentals.get("beta", 1.0) or 1.0

        if bear_count > bull_count + 2:
            macro_env = "RISK_OFF"
            macro_score = -1 * min(beta, 2.0)
        elif bull_count > bear_count + 2:
            macro_env = "RISK_ON"
            macro_score = 1 * min(beta, 2.0)
        else:
            macro_env = "MIXED"
            macro_score = 0

        return {
            "environment": macro_env,
            "score": round(macro_score, 2),
            "beta": beta,
            "note": f"Beta {beta:.1f} {'amplifies' if beta > 1 else 'dampens'} macro moves"
        }

    def _compute_composite_score(self, sentiment, valuation, event_impact, growth, analyst, macro) -> tuple:
        """
        Combine all sub-scores into one composite fundamental score.
        Score range: -10 (strong sell) to +10 (strong buy)
        """
        scores = {}

        # Sentiment (weight: 25%)
        sent_score = sentiment.get("avg_score", 0) * 5  # -5 to +5
        scores["sentiment"] = round(sent_score * 0.25, 2)

        # Valuation (weight: 20%)
        val_map = {"UNDERVALUED": 2.0, "FAIRLY_VALUED": 0.0, "OVERVALUED": -2.0, "N/A": 0.0}
        val_score = val_map.get(valuation.get("assessment", "FAIRLY_VALUED"), 0)
        scores["valuation"] = round(val_score * 0.20, 2)

        # Events (weight: 25%)
        event_score = min(max(event_impact.get("score", 0), -5), 5)
        scores["events"] = round(event_score * 0.25, 2)

        # Growth (weight: 15%)
        growth_score = min(max(growth.get("growth_score", 0), -3), 3)
        scores["growth"] = round(growth_score * 0.15, 2)

        # Analyst consensus (weight: 10%)
        analyst_score = analyst.get("score", 0)
        scores["analyst"] = round(analyst_score * 0.10, 2)

        # Macro (weight: 5%)
        scores["macro"] = round(macro.get("score", 0) * 0.05, 2)

        composite = sum(scores.values())
        return composite, scores

    def _determine_action(self, composite_score: float, event_impact: dict) -> str:
        """Convert composite score to action."""
        # High-impact events can force action
        if event_impact.get("impact") == "HIGHLY_NEGATIVE":
            if composite_score < 0:
                return "SELL"
        if event_impact.get("impact") == "HIGHLY_POSITIVE":
            if composite_score > 0:
                return "BUY"

        if composite_score >= 1.5:
            return "BUY"
        elif composite_score <= -1.5:
            return "SELL"
        else:
            return "HOLD"

    def _compute_confidence(self, composite_score, articles, fundamentals, events) -> float:
        """Compute confidence score 0-100."""
        base = min(abs(composite_score) / 5 * 60 + 30, 80)

        # More articles = higher confidence
        article_bonus = min(len(articles) * 1.5, 10)

        # Having events = higher confidence
        event_bonus = min(len(events) * 2, 8)

        # Having fundamentals data increases confidence
        fund_bonus = 5 if fundamentals and len(fundamentals) > 5 else 0

        confidence = base + article_bonus + event_bonus + fund_bonus
        return round(min(92, max(20, confidence)), 1)

    def _format_events(self, key_events: list, articles: list) -> list:
        """Format events for output."""
        formatted = []
        for e in key_events[:6]:
            formatted.append({
                "type": e.get("type"),
                "headline": e.get("headline", "")[:100],
                "date": e.get("published", ""),
                "source": e.get("source", ""),
            })
        return formatted

    def _assess_risk(self, fundamentals: dict, event_impact: dict, macro: dict) -> str:
        risk_score = 0

        if event_impact.get("impact") in ["HIGHLY_NEGATIVE", "NEGATIVE"]:
            risk_score += 2
        if macro.get("environment") == "RISK_OFF":
            risk_score += 1

        de = fundamentals.get("debt_to_equity")
        if de and de > 2.0:
            risk_score += 1

        beta = fundamentals.get("beta", 1.0) or 1.0
        if beta > 1.5:
            risk_score += 1

        if risk_score >= 3:
            return "HIGH"
        elif risk_score >= 1:
            return "MEDIUM"
        return "LOW"

    def _generate_summary(self, symbol, action, confidence, sentiment, valuation, growth, events) -> str:
        sent_label = sentiment.get("overall_label", "NEUTRAL")
        val_assess = valuation.get("assessment", "FAIRLY_VALUED")
        articles_count = sentiment.get("total_analyzed", 0)
        events_count = len(events)

        rev_growth = growth.get("revenue_growth")
        grow_str = ""
        if rev_growth is not None:
            grow_str = f"Revenue growing at {rev_growth*100:.1f}% YoY. "

        return (
            f"{symbol} fundamental analysis: Market sentiment is {sent_label} across "
            f"{articles_count} recent news articles. Valuation appears {val_assess}. "
            f"{grow_str}"
            f"Detected {events_count} significant market events. "
            f"Fundamental outlook: {action} with {confidence:.0f}% confidence."
        )

    def critique_technical_analysis(self, technical_analysis: dict) -> dict:
        """
        Critique the Technical Analyst's analysis.
        Returns structured critique with fundamental perspective.
        """
        ta_action = technical_analysis.get("action", "HOLD")
        ta_confidence = technical_analysis.get("confidence", 50)
        fa_action = technical_analysis.get("_my_action", "HOLD")
        trend = technical_analysis.get("trend", "SIDEWAYS")

        critique_points = []
        adjusted_confidence = ta_confidence

        if ta_action != fa_action:
            critique_points.append(
                f"⚠️ DISAGREEMENT: Technical signals {ta_action} but fundamentals suggest {fa_action}. "
                f"The {trend.lower()} technical trend may be a temporary move against the fundamental value direction. "
                "Price action alone doesn't capture business quality or macro headwinds."
            )
            adjusted_confidence = ta_confidence * 0.75

        # Critique over-reliance on short-term indicators
        if "RSI" in str(technical_analysis.get("key_signals", [])):
            critique_points.append(
                "📌 RSI is a short-term momentum tool and provides no information about "
                "intrinsic value. Overbought/oversold conditions can persist in strong fundamental trends."
            )

        # Accept strong technical signals when aligned
        if ta_action == fa_action and ta_confidence > 70:
            critique_points.append(
                f"✓ ALIGNMENT: Technical {trend} trend confirmed by strong fundamentals. "
                "Combined signal increases conviction."
            )
            adjusted_confidence = min(ta_confidence * 1.05, 90)

        # Volume interpretation
        if technical_analysis.get("detailed_indicators", {}).get("volume_ratio", 0) > 2:
            critique_points.append(
                "📌 Elevated volume may indicate institutional activity. "
                "Check if this aligns with recent news catalyst — smart money may be pricing in an event."
            )

        return {
            "critic": self.AGENT_NAME,
            "target": "Technical Analysis",
            "agreement_level": "HIGH" if ta_action == fa_action else "LOW",
            "critique_points": critique_points,
            "adjusted_confidence": round(adjusted_confidence, 1),
            "recommendation": "ACCEPT" if ta_action == fa_action else "CHALLENGE",
        }

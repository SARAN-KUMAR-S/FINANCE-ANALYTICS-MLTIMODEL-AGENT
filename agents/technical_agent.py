"""
agents/technical_agent.py — Agent 1: Technical Analyst
Analyzes price action, indicators, patterns, volume.
Produces structured analysis with confidence score.
"""

import logging
from typing import Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.indicators import TechnicalIndicators
from utils.memory import AgentMemory
from config import TA_CONFIG

logger = logging.getLogger(__name__)


class TechnicalAnalystAgent:
    """
    Agent 1: Technical Analyst

    Persona: Disciplined, data-driven, chart-obsessed.
    Believes price action reflects all known information.
    Focuses on: trends, momentum, support/resistance, volume confirmation.

    Output: Structured analysis with BUY/SELL/HOLD signal + confidence score
    """

    AGENT_NAME = "Technical Analyst"
    AGENT_ID = "technical"
    PERSONA = (
        "I am a quantitative technical analyst. I rely exclusively on price action, "
        "volume, and mathematical indicators. I believe charts tell the complete story. "
        "I am skeptical of narrative-driven analysis without price confirmation."
    )

    def __init__(self, memory: AgentMemory = None, config: dict = None):
        self.indicators = TechnicalIndicators(config or TA_CONFIG)
        self.memory = memory or AgentMemory()

    def analyze(self, symbol: str, price_df, volume_data: dict = None) -> dict:
        """
        Main analysis entry point.

        Args:
            symbol: Asset ticker (e.g., "AAPL", "BTC-USD")
            price_df: DataFrame with OHLCV data
            volume_data: Pre-computed volume metrics (optional)

        Returns:
            Structured analysis dict
        """
        logger.info(f"[Technical Agent] Analyzing {symbol}...")

        if price_df is None or price_df.empty:
            return self._empty_analysis(symbol, "No price data available")

        # Compute all indicators
        ind = self.indicators.compute_all(price_df)
        patterns = self.indicators.detect_chart_patterns(price_df)

        if "error" in ind:
            return self._empty_analysis(symbol, ind["error"])

        # ── Determine trend ────────────────────────────────────
        trend, trend_strength = self._determine_trend(ind)

        # ── Collect signals ────────────────────────────────────
        signals = self._collect_signals(ind, patterns)

        # ── Score signals ──────────────────────────────────────
        bullish_score, bearish_score = self._score_signals(signals)

        # ── Determine action ───────────────────────────────────
        action = self._determine_action(bullish_score, bearish_score, ind)

        # ── Compute confidence ─────────────────────────────────
        confidence = self._compute_confidence(bullish_score, bearish_score, signals, ind)

        # ── Build key signal list ──────────────────────────────
        key_signals = self._build_key_signals(ind, patterns, signals)

        # ── Risk assessment ────────────────────────────────────
        risk = self._assess_risk(ind)

        # ── Memory context ─────────────────────────────────────
        memory_context = self.memory.get_context_summary(symbol)

        # ── Build full output ──────────────────────────────────
        analysis = {
            "agent": self.AGENT_NAME,
            "symbol": symbol,
            "trend": trend,
            "trend_strength": trend_strength,
            "action": action,
            "confidence": confidence,
            "key_signals": key_signals,
            "risk_level": risk,
            "detailed_indicators": {
                "rsi": ind.get("rsi"),
                "rsi_signal": ind.get("rsi_signal"),
                "macd": ind.get("macd"),
                "macd_signal_line": ind.get("macd_signal"),
                "macd_histogram": ind.get("macd_histogram"),
                "macd_crossover": ind.get("macd_crossover_up") or ind.get("macd_crossover_down"),
                "bb_position": ind.get("bb_position"),
                "bb_squeeze": ind.get("bb_squeeze"),
                "stoch_k": ind.get("stoch_k"),
                "stoch_overbought": ind.get("stoch_overbought"),
                "stoch_oversold": ind.get("stoch_oversold"),
                "volatility": ind.get("volatility_level"),
                "atr_pct": ind.get("atr_pct"),
                "volume_ratio": ind.get("vol_ratio"),
                "volume_trend": ind.get("obv_trend"),
                "above_ma50": ind.get("above_ma50"),
                "above_ma200": ind.get("above_ma200"),
                "golden_cross": ind.get("golden_cross"),
                "death_cross": ind.get("death_cross"),
                "support": ind.get("nearest_support"),
                "resistance": ind.get("nearest_resistance"),
                "risk_reward": ind.get("risk_reward_ratio"),
                "current_price": ind.get("current_price"),
                "52w_high": ind.get("52w_high"),
                "52w_low": ind.get("52w_low"),
            },
            "chart_patterns": patterns,
            "bullish_score": round(bullish_score, 2),
            "bearish_score": round(bearish_score, 2),
            "memory_context": memory_context,
            "summary": self._generate_summary(symbol, trend, action, confidence, key_signals, ind),
        }

        # Save to memory
        self.memory.save_analysis(symbol, self.AGENT_ID, analysis, confidence, action)

        return analysis

    def _determine_trend(self, ind: dict) -> tuple:
        """Determine primary trend direction and strength."""
        bullish_factors = 0
        bearish_factors = 0
        total_factors = 0

        checks = [
            (ind.get("above_ma200"), True, 3),     # Weight 3x
            (ind.get("above_ma50"), True, 2),
            (ind.get("above_ma20"), True, 1),
            (ind.get("macd_bullish"), True, 2),
            (ind.get("golden_cross"), True, 3),
            (ind.get("death_cross"), False, 3),
            (ind.get("obv_trend"), "BULLISH", 2),
        ]

        for value, bullish_value, weight in checks:
            if value is None:
                continue
            total_factors += weight
            if value == bullish_value:
                bullish_factors += weight
            else:
                bearish_factors += weight

        rsi = ind.get("rsi", 50)
        if rsi:
            if rsi > 55:
                bullish_factors += 1
                total_factors += 1
            elif rsi < 45:
                bearish_factors += 1
                total_factors += 1
            else:
                total_factors += 1

        if total_factors == 0:
            return "SIDEWAYS", "WEAK"

        ratio = bullish_factors / total_factors

        if ratio >= 0.7:
            trend = "BULLISH"
            strength = "STRONG"
        elif ratio >= 0.55:
            trend = "BULLISH"
            strength = "MODERATE"
        elif ratio <= 0.3:
            trend = "BEARISH"
            strength = "STRONG"
        elif ratio <= 0.45:
            trend = "BEARISH"
            strength = "MODERATE"
        else:
            trend = "SIDEWAYS"
            strength = "WEAK"

        return trend, strength

    def _collect_signals(self, ind: dict, patterns: list) -> list:
        """Collect all trading signals with polarity."""
        signals = []

        # RSI signals
        rsi = ind.get("rsi")
        if rsi is not None:
            if rsi >= 70:
                signals.append(("bearish", f"RSI {rsi:.1f} - Overbought territory", 2))
            elif rsi <= 30:
                signals.append(("bullish", f"RSI {rsi:.1f} - Oversold territory", 2))
            elif 50 < rsi < 70:
                signals.append(("bullish", f"RSI {rsi:.1f} - Bullish momentum zone", 1))
            elif 30 < rsi < 50:
                signals.append(("bearish", f"RSI {rsi:.1f} - Bearish momentum zone", 1))

        # MACD signals
        if ind.get("macd_crossover_up"):
            signals.append(("bullish", "MACD Bullish Crossover ✓", 3))
        if ind.get("macd_crossover_down"):
            signals.append(("bearish", "MACD Bearish Crossover ✗", 3))
        elif ind.get("macd_bullish") is not None:
            if ind["macd_bullish"]:
                signals.append(("bullish", "MACD above signal line", 1))
            else:
                signals.append(("bearish", "MACD below signal line", 1))

        if ind.get("macd_divergence") == "BULLISH":
            signals.append(("bullish", "MACD histogram expanding (bullish momentum)", 1))
        elif ind.get("macd_divergence") == "BEARISH":
            signals.append(("bearish", "MACD histogram shrinking (bearish momentum)", 1))

        # Moving average signals
        if ind.get("golden_cross"):
            signals.append(("bullish", "Golden Cross: MA50 crossed above MA200", 4))
        if ind.get("death_cross"):
            signals.append(("bearish", "Death Cross: MA50 crossed below MA200", 4))
        if ind.get("above_ma200"):
            signals.append(("bullish", "Price above 200-day MA (long-term uptrend)", 2))
        else:
            signals.append(("bearish", "Price below 200-day MA (long-term downtrend)", 2))
        if ind.get("above_ma50") and not ind.get("golden_cross"):
            signals.append(("bullish", "Price above 50-day MA (medium-term uptrend)", 1))
        elif not ind.get("above_ma50") and not ind.get("death_cross"):
            signals.append(("bearish", "Price below 50-day MA (medium-term downtrend)", 1))

        # Bollinger Band signals
        bb_pos = ind.get("bb_position")
        if bb_pos == "ABOVE_UPPER":
            signals.append(("bearish", "Price above Bollinger upper band - overextended", 2))
        elif bb_pos == "BELOW_LOWER":
            signals.append(("bullish", "Price below Bollinger lower band - potential reversal", 2))
        if ind.get("bb_squeeze"):
            signals.append(("neutral", "Bollinger Band squeeze - volatility breakout imminent", 1))

        # Stochastic signals
        if ind.get("stoch_overbought"):
            signals.append(("bearish", f"Stochastic {ind.get('stoch_k', 0):.0f} - Overbought", 1))
        elif ind.get("stoch_oversold"):
            signals.append(("bullish", f"Stochastic {ind.get('stoch_k', 0):.0f} - Oversold", 1))

        # Volume signals
        if ind.get("high_volume"):
            if ind.get("above_ma20"):
                signals.append(("bullish", f"High volume ({ind.get('vol_ratio', 0):.1f}x avg) on up move - institutional buying", 2))
            else:
                signals.append(("bearish", f"High volume ({ind.get('vol_ratio', 0):.1f}x avg) on down move - distribution", 2))
        if ind.get("obv_trend") == "BULLISH":
            signals.append(("bullish", "OBV rising - smart money accumulating", 1))
        elif ind.get("obv_trend") == "BEARISH":
            signals.append(("bearish", "OBV falling - smart money distributing", 1))

        # S/R signals
        dist_r = ind.get("dist_to_resistance_pct", 0)
        dist_s = ind.get("dist_to_support_pct", 0)
        if dist_r and dist_r < 2:
            signals.append(("bearish", f"Approaching resistance ({dist_r:.1f}% away)", 1))
        if dist_s and dist_s < 2:
            signals.append(("bullish", f"Near key support ({dist_s:.1f}% above support)", 1))

        rr = ind.get("risk_reward_ratio", 0)
        if rr and rr > 2:
            signals.append(("bullish", f"Favorable risk/reward ratio: {rr:.1f}:1", 2))
        elif rr and rr < 0.5:
            signals.append(("bearish", f"Poor risk/reward ratio: {rr:.1f}:1", 2))

        # Add chart patterns
        for p in patterns:
            if any(word in p.lower() for word in ["breakout", "uptrend", "hammer"]):
                signals.append(("bullish", f"Pattern: {p}", 2))
            elif any(word in p.lower() for word in ["breakdown", "downtrend"]):
                signals.append(("bearish", f"Pattern: {p}", 2))
            else:
                signals.append(("neutral", f"Pattern: {p}", 1))

        return signals

    def _score_signals(self, signals: list) -> tuple:
        """Score signals and return bullish/bearish weighted scores."""
        bullish = sum(w for polarity, _, w in signals if polarity == "bullish")
        bearish = sum(w for polarity, _, w in signals if polarity == "bearish")
        return bullish, bearish

    def _determine_action(self, bullish: float, bearish: float, ind: dict) -> str:
        total = bullish + bearish
        if total == 0:
            return "HOLD"
        ratio = bullish / total

        # Check for extreme conditions
        rsi = ind.get("rsi", 50)
        if rsi and rsi >= 80 and ratio < 0.6:
            return "SELL"  # Severely overbought
        if rsi and rsi <= 20 and ratio > 0.4:
            return "BUY"   # Severely oversold

        if ratio >= 0.65:
            return "BUY"
        elif ratio <= 0.35:
            return "SELL"
        else:
            return "HOLD"

    def _compute_confidence(self, bullish: float, bearish: float, signals: list, ind: dict) -> float:
        """Compute confidence score 0-100."""
        total = bullish + bearish
        if total == 0:
            return 30.0

        ratio = max(bullish, bearish) / total
        base_confidence = ratio * 100

        # Adjust for signal count (more signals = more reliable)
        signal_count = len(signals)
        count_bonus = min(signal_count * 2, 15)

        # Adjust for trend alignment
        trend_bonus = 0
        if (ind.get("above_ma200") and ind.get("above_ma50") and ind.get("macd_bullish")):
            trend_bonus = 10  # All aligned
        elif (not ind.get("above_ma200") and not ind.get("above_ma50") and not ind.get("macd_bullish")):
            trend_bonus = 10

        # Penalize for high volatility (less predictable)
        vol_penalty = 5 if ind.get("volatility_level") == "HIGH" else 0

        confidence = base_confidence + count_bonus + trend_bonus - vol_penalty
        return round(min(95, max(20, confidence)), 1)

    def _build_key_signals(self, ind: dict, patterns: list, signals: list) -> list:
        """Build a clean list of the most important signals for output."""
        key = []

        # Top 5 highest-weight signals
        sorted_signals = sorted(signals, key=lambda x: x[2], reverse=True)
        for polarity, message, weight in sorted_signals[:6]:
            emoji = "🟢" if polarity == "bullish" else ("🔴" if polarity == "bearish" else "🟡")
            key.append(f"{emoji} {message}")

        # Add key price levels
        if ind.get("current_price") and ind.get("nearest_support") and ind.get("nearest_resistance"):
            key.append(
                f"📊 Price ${ind['current_price']:.2f} | "
                f"Support: ${ind['nearest_support']:.2f} | "
                f"Resistance: ${ind['nearest_resistance']:.2f}"
            )

        return key

    def _assess_risk(self, ind: dict) -> str:
        """Assess overall risk level."""
        risk_score = 0

        if ind.get("volatility_level") == "HIGH":
            risk_score += 3
        elif ind.get("volatility_level") == "MEDIUM":
            risk_score += 1

        rsi = ind.get("rsi", 50)
        if rsi and (rsi > 75 or rsi < 25):
            risk_score += 2

        if ind.get("bb_position") in ["ABOVE_UPPER", "BELOW_LOWER"]:
            risk_score += 1

        if risk_score >= 4:
            return "HIGH"
        elif risk_score >= 2:
            return "MEDIUM"
        else:
            return "LOW"

    def _generate_summary(self, symbol, trend, action, confidence, key_signals, ind) -> str:
        """Generate a concise natural language summary."""
        rsi = ind.get("rsi", "N/A")
        above_200 = "above" if ind.get("above_ma200") else "below"
        vol_ratio = ind.get("vol_ratio", 1.0)

        return (
            f"{symbol} is in a {trend} trend. "
            f"Price is {above_200} the 200-day MA, RSI at {rsi}. "
            f"Volume is {'elevated' if vol_ratio and vol_ratio > 1.5 else 'normal'} at {vol_ratio:.1f}x average. "
            f"Technical analysis signals {action} with {confidence:.0f}% confidence. "
            f"{'MACD bullish crossover detected. ' if ind.get('macd_crossover_up') else ''}"
            f"{'Golden Cross formation. ' if ind.get('golden_cross') else ''}"
            f"{'Death Cross formation. ' if ind.get('death_cross') else ''}"
        )

    def critique_fundamental_analysis(self, fundamental_analysis: dict) -> dict:
        """
        Critique the Fundamental Analyst's analysis.
        Returns structured critique with technical perspective.
        """
        fa_action = fundamental_analysis.get("action", "HOLD")
        fa_confidence = fundamental_analysis.get("confidence", 50)
        ta_action = fundamental_analysis.get("_my_action", "HOLD")

        critique_points = []
        adjusted_confidence = fa_confidence

        # Check if fundamental action aligns with technical
        if fa_action == "BUY" and ta_action == "SELL":
            critique_points.append(
                "⚠️ STRONG DISAGREEMENT: Fundamentals suggest buying but price action is bearish. "
                "The market may already be pricing in negative developments. "
                "Without technical confirmation, a BUY signal is premature."
            )
            adjusted_confidence = fa_confidence * 0.6

        elif fa_action == "SELL" and ta_action == "BUY":
            critique_points.append(
                "⚠️ DISAGREEMENT: Fundamental concerns noted, but technical indicators show "
                "bullish momentum. The market may be looking past short-term headwinds. "
                "Price confirmation would be needed to validate bearish thesis."
            )
            adjusted_confidence = fa_confidence * 0.7

        elif fa_action == ta_action:
            critique_points.append(
                f"✓ ALIGNMENT: Technical indicators confirm the {fa_action} signal. "
                "Price action supports the fundamental thesis."
            )
            adjusted_confidence = min(fa_confidence * 1.1, 90)

        # Critique sentiment reliance
        sentiment = fundamental_analysis.get("sentiment", "NEUTRAL")
        if sentiment in ["POSITIVE", "NEGATIVE"]:
            critique_points.append(
                f"⚠️ News sentiment ({sentiment}) is lagging. Price has likely already "
                "discounted this information. Look at what the chart is doing, not headlines."
            )

        # Critique without price confirmation
        if fa_confidence > 75 and not fundamental_analysis.get("price_confirms", False):
            critique_points.append(
                "⚠️ HIGH CONFIDENCE without price confirmation is dangerous. "
                "Fundamental catalysts must be validated by chart action."
            )

        return {
            "critic": self.AGENT_NAME,
            "target": "Fundamental Analysis",
            "agreement_level": "HIGH" if fa_action == ta_action else "LOW",
            "critique_points": critique_points,
            "adjusted_confidence": round(adjusted_confidence, 1),
            "recommendation": "ACCEPT" if fa_action == ta_action else "CHALLENGE",
        }

    def _empty_analysis(self, symbol: str, reason: str) -> dict:
        return {
            "agent": self.AGENT_NAME,
            "symbol": symbol,
            "trend": "UNKNOWN",
            "action": "HOLD",
            "confidence": 20,
            "key_signals": [f"⚠️ {reason}"],
            "risk_level": "HIGH",
            "summary": f"Technical analysis unavailable for {symbol}: {reason}",
            "error": reason,
        }

"""
engine/decision_engine.py — Final Decision Engine
Combines agent outputs, resolves conflicts, produces final recommendation.
"""

import logging
from datetime import datetime
from config import AGENT_WEIGHTS, WEIGHT_ADJUSTMENTS, DECISION_THRESHOLDS, RISK_CONFIG, ASSET_TYPES

logger = logging.getLogger(__name__)


class DecisionEngine:
    """
    Combines Technical and Fundamental agent outputs after debate.
    Resolves conflicts using weighted scoring.
    Produces: BUY / SELL / HOLD + Risk Level + Explanation.
    """

    ACTION_SCORES = {
        "BUY": 100,
        "HOLD": 50,
        "SELL": 0,
    }

    def __init__(self):
        self.decision_count = 0

    def make_decision(
        self,
        symbol: str,
        debate_result: dict,
        current_price: float = None,
        market_conditions: dict = None
    ) -> dict:
        """
        Final decision-making process.

        Returns complete output JSON matching the specified format.
        """
        logger.info(f"[Decision Engine] Computing final decision for {symbol}...")
        self.decision_count += 1

        ta = debate_result["final_ta"]
        fa = debate_result["final_fa"]

        # ── Determine weights ──────────────────────────────────
        weights = self._get_weights(symbol, market_conditions, debate_result)

        # ── Compute weighted action score ──────────────────────
        ta_action = ta.get("action", "HOLD")
        fa_action = fa.get("action", "HOLD")
        ta_conf = ta.get("confidence", 50) / 100
        fa_conf = fa.get("confidence", 50) / 100

        # Convert actions to scores
        ta_score = self.ACTION_SCORES.get(ta_action, 50) * ta_conf
        fa_score = self.ACTION_SCORES.get(fa_action, 50) * fa_conf

        # Weighted blend
        blended_score = (
            weights["technical"] * ta_score +
            weights["fundamental"] * fa_score
        )

        # ── Apply conflict penalty ─────────────────────────────
        conflict = debate_result.get("conflict_detected", False)
        conflict_severity = debate_result.get("conflict_severity", "NONE")
        if conflict:
            penalty = {"CRITICAL": 0.15, "MODERATE": 0.07, "LOW": 0.03}.get(conflict_severity, 0)
            # Push score toward 50 (HOLD) by conflict_penalty
            blended_score = blended_score + (50 - blended_score) * penalty

        # ── Determine final action ─────────────────────────────
        final_action = self._score_to_action(blended_score)

        # ── Override on extreme conditions ─────────────────────
        final_action = self._apply_overrides(final_action, ta, fa, debate_result)

        # ── Compute final confidence ───────────────────────────
        final_confidence = self._compute_final_confidence(
            ta, fa, weights, conflict, conflict_severity, blended_score
        )

        # ── Determine risk level ───────────────────────────────
        risk = self._determine_risk(ta, fa, debate_result, symbol)

        # ── Build explanation ──────────────────────────────────
        explanation = self._build_explanation(
            symbol, final_action, ta, fa, weights,
            conflict, blended_score, risk
        )

        # ── Build key signals list ─────────────────────────────
        combined_signals = self._combine_signals(ta, fa)

        # ── Build full output ──────────────────────────────────
        result = {
            "asset": symbol,
            "timestamp": datetime.now().isoformat(),
            "current_price": current_price,

            "technical_analysis": {
                "trend": ta.get("trend", "UNKNOWN"),
                "trend_strength": ta.get("trend_strength", ""),
                "signals": ta.get("key_signals", []),
                "confidence": ta.get("confidence", 50),
                "action": ta.get("action", "HOLD"),
                "indicators": {
                    "rsi": ta.get("detailed_indicators", {}).get("rsi"),
                    "macd_bullish": ta.get("detailed_indicators", {}).get("macd_bullish"),
                    "above_ma200": ta.get("detailed_indicators", {}).get("above_ma200"),
                    "volume_ratio": ta.get("detailed_indicators", {}).get("volume_ratio"),
                    "bb_position": ta.get("detailed_indicators", {}).get("bb_position"),
                    "volatility": ta.get("detailed_indicators", {}).get("volatility"),
                    "support": ta.get("detailed_indicators", {}).get("support"),
                    "resistance": ta.get("detailed_indicators", {}).get("resistance"),
                },
                "chart_patterns": ta.get("chart_patterns", []),
                "summary": ta.get("summary", ""),
            },

            "fundamental_analysis": {
                "sentiment": fa.get("sentiment", "NEUTRAL"),
                "sentiment_score": fa.get("sentiment_score", 0),
                "key_events": [
                    e.get("headline", "") if isinstance(e, dict) else str(e)
                    for e in fa.get("key_events", [])
                ],
                "confidence": fa.get("confidence", 50),
                "action": fa.get("action", "HOLD"),
                "valuation": fa.get("valuation", {}).get("assessment", "UNKNOWN"),
                "growth": {
                    "revenue_growth": fa.get("growth_metrics", {}).get("revenue_growth"),
                    "earnings_growth": fa.get("growth_metrics", {}).get("earnings_growth"),
                },
                "analyst_consensus": fa.get("analyst_consensus", {}).get("recommendation", "HOLD"),
                "macro_environment": fa.get("macro_signals", {}).get("environment", "MIXED"),
                "summary": fa.get("summary", ""),
            },

            "debate": {
                "conflict_detected": conflict,
                "conflict_severity": conflict_severity,
                "rounds": debate_result.get("debate_rounds", []),
                "ta_critique": debate_result.get("ta_critique", {}),
                "fa_critique": debate_result.get("fa_critique", {}),
            },

            "debate_summary": debate_result.get("summary", ""),

            "final_decision": {
                "action": final_action,
                "confidence": final_confidence,
                "risk": risk,
                "reason": explanation,
                "blended_score": round(blended_score, 1),
                "weights_used": weights,
                "combined_signals": combined_signals,
            },
        }

        logger.info(
            f"✅ Decision for {symbol}: {final_action} "
            f"(conf: {final_confidence:.0f}%, risk: {risk})"
        )

        return result

    def _get_weights(self, symbol: str, market_conditions: dict, debate_result: dict) -> dict:
        """Dynamically adjust agent weights based on context."""
        # Base weights
        weights = dict(AGENT_WEIGHTS)

        # Crypto: technical dominates
        crypto_assets = ASSET_TYPES.get("crypto", [])
        if symbol in crypto_assets or symbol.endswith("-USD"):
            weights = dict(WEIGHT_ADJUSTMENTS["crypto"])

        # Earnings week: fundamental dominates
        fa = debate_result.get("final_fa", {})
        events = fa.get("key_events", [])
        has_earnings = any(
            "EARNINGS" in (e.get("type", "") if isinstance(e, dict) else "")
            for e in events
        )
        if has_earnings:
            weights = {
                "technical": max(weights["technical"] - 0.1, 0.3),
                "fundamental": min(weights["fundamental"] + 0.1, 0.7),
            }

        # High volatility: technical more important for timing
        ta = debate_result.get("final_ta", {})
        volatility = ta.get("detailed_indicators", {}).get("volatility", "MEDIUM")
        if volatility == "HIGH":
            weights = {
                "technical": min(weights["technical"] + 0.05, 0.75),
                "fundamental": max(weights["fundamental"] - 0.05, 0.25),
            }

        return weights

    def _score_to_action(self, score: float) -> str:
        """Convert blended score to action."""
        thresholds = DECISION_THRESHOLDS
        if score >= thresholds["strong_buy"]:
            return "STRONG BUY"
        elif score >= thresholds["buy"]:
            return "BUY"
        elif score >= thresholds["hold_lower"]:
            return "HOLD"
        elif score >= thresholds["sell"]:
            return "SELL"
        else:
            return "STRONG SELL"

    def _apply_overrides(self, action: str, ta: dict, fa: dict, debate: dict) -> str:
        """Apply overrides for special conditions."""
        # Both agents strongly agree → maintain their joint decision
        if ta.get("action") == fa.get("action"):
            combined_conf = (ta.get("confidence", 50) + fa.get("confidence", 50)) / 2
            if combined_conf > 75:
                return ta.get("action", action)

        # Critical conflict → default to HOLD
        if debate.get("conflict_severity") == "CRITICAL":
            if debate.get("ta_adjusted_confidence", 50) < 50 and debate.get("fa_adjusted_confidence", 50) < 50:
                return "HOLD"

        return action

    def _compute_final_confidence(self, ta, fa, weights, conflict, severity, blended_score) -> float:
        """Compute final confidence score."""
        ta_conf = ta.get("confidence", 50)
        fa_conf = fa.get("confidence", 50)

        # Weighted average of agent confidences
        base = weights["technical"] * ta_conf + weights["fundamental"] * fa_conf

        # Conflict penalty
        conflict_penalty = {
            "CRITICAL": 18,
            "MODERATE": 8,
            "LOW": 3,
            "NONE": 0,
        }.get(severity, 0)

        # Alignment bonus
        alignment_bonus = 8 if ta.get("action") == fa.get("action") else 0

        # Extremity of score (scores near 50 = low confidence)
        extremity_bonus = abs(blended_score - 50) / 50 * 10

        confidence = base - conflict_penalty + alignment_bonus + extremity_bonus
        return round(min(92, max(25, confidence)), 1)

    def _determine_risk(self, ta: dict, fa: dict, debate: dict, symbol: str) -> str:
        """Determine overall risk level."""
        risk_factors = 0

        # Technical risk
        if ta.get("risk_level") == "HIGH":
            risk_factors += 2
        elif ta.get("risk_level") == "MEDIUM":
            risk_factors += 1

        # Fundamental risk
        if fa.get("risk_level") == "HIGH":
            risk_factors += 2
        elif fa.get("risk_level") == "MEDIUM":
            risk_factors += 1

        # Conflict risk
        if debate.get("conflict_detected"):
            risk_factors += 1
        if debate.get("conflict_severity") == "CRITICAL":
            risk_factors += 2

        # Crypto is inherently higher risk
        if symbol.endswith("-USD"):
            risk_factors += 1

        # Low confidence = higher risk
        avg_conf = (ta.get("confidence", 50) + fa.get("confidence", 50)) / 2
        if avg_conf < 50:
            risk_factors += 1

        if risk_factors >= 5:
            return "HIGH"
        elif risk_factors >= 2:
            return "MEDIUM"
        return "LOW"

    def _build_explanation(self, symbol, action, ta, fa, weights, conflict, score, risk) -> str:
        """Build a comprehensive explanation for the decision."""
        ta_action = ta.get("action", "HOLD")
        fa_action = fa.get("action", "HOLD")
        ta_conf = ta.get("confidence", 50)
        fa_conf = fa.get("confidence", 50)
        tw = round(weights["technical"] * 100)
        fw = round(weights["fundamental"] * 100)

        lines = []

        # Decision rationale
        if action in ["BUY", "STRONG BUY"]:
            lines.append(
                f"BUY recommendation for {symbol} based on {'aligned bullish signals across both frameworks' if ta_action == fa_action == 'BUY' else 'weighted signal analysis'}."
            )
        elif action in ["SELL", "STRONG SELL"]:
            lines.append(
                f"SELL recommendation for {symbol} based on {'bearish consensus across technical and fundamental analysis' if ta_action == fa_action == 'SELL' else 'weighted signal analysis'}."
            )
        else:
            lines.append(
                f"HOLD recommendation for {symbol}. Signals are mixed or insufficient conviction for directional trade."
            )

        # Technical contribution
        trend = ta.get("trend", "UNKNOWN")
        rsi = ta.get("detailed_indicators", {}).get("rsi", "N/A")
        lines.append(
            f"Technical ({tw}% weight, {ta_conf:.0f}% conf): {trend} trend, RSI {rsi}. "
            f"Signal: {ta_action}."
        )

        # Fundamental contribution
        sentiment = fa.get("sentiment", "NEUTRAL")
        val = fa.get("valuation", {}).get("assessment", "UNKNOWN")
        lines.append(
            f"Fundamental ({fw}% weight, {fa_conf:.0f}% conf): {sentiment} news sentiment, "
            f"{val} valuation. Signal: {fa_action}."
        )

        # Conflict note
        if conflict:
            lines.append(
                f"⚠️ Agents disagreed. Conflict resolved using {tw}/{fw} weighting. "
                f"Final blended score: {score:.1f}/100. Risk elevated to {risk}."
            )
        else:
            lines.append(f"Both agents align on {action}. Higher conviction signal.")

        return " ".join(lines)

    def _combine_signals(self, ta: dict, fa: dict) -> list:
        """Combine top signals from both agents."""
        signals = []

        # Top technical signals
        ta_signals = ta.get("key_signals", [])[:3]
        for s in ta_signals:
            signals.append(f"[TA] {s}")

        # Top fundamental signals
        fa_sentiment = fa.get("sentiment", "NEUTRAL")
        fa_events = fa.get("key_events", [])
        val = fa.get("valuation", {}).get("assessment", "")

        if fa_sentiment:
            emoji = "🟢" if fa_sentiment == "POSITIVE" else ("🔴" if fa_sentiment == "NEGATIVE" else "🟡")
            signals.append(f"[FA] {emoji} News Sentiment: {fa_sentiment}")

        if val:
            emoji = "🟢" if val == "UNDERVALUED" else ("🔴" if val == "OVERVALUED" else "🟡")
            signals.append(f"[FA] {emoji} Valuation: {val}")

        for e in fa_events[:2]:
            headline = e.get("headline", "") if isinstance(e, dict) else str(e)
            signals.append(f"[FA] 📰 {headline[:80]}")

        return signals

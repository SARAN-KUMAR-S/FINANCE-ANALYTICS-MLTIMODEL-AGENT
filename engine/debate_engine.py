"""
engine/debate_engine.py — Agent Debate Logic
Agents critique each other and potentially adjust their stances.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class DebateEngine:
    """
    Orchestrates the debate between Technical and Fundamental agents.

    Debate Flow:
    1. Both agents produce independent analyses
    2. Technical critiques Fundamental
    3. Fundamental critiques Technical
    4. Each agent adjusts stance if critique is compelling
    5. Debate summary generated
    """

    def __init__(self):
        self.debate_history = []

    def run_debate(
        self,
        technical_analysis: dict,
        fundamental_analysis: dict,
        technical_agent,
        fundamental_agent
    ) -> dict:
        """
        Full debate orchestration.

        Returns:
            debate_result dict with critiques, adjustments, and summary
        """
        logger.info("⚔️ Initiating agent debate...")

        ta = technical_analysis.copy()
        fa = fundamental_analysis.copy()

        # Pass each agent's own action for critique context
        ta["_my_action"] = ta.get("action", "HOLD")
        fa["_my_action"] = fa.get("action", "HOLD")

        # ── Round 1: Technical critiques Fundamental ───────────
        logger.info("Round 1: Technical Agent critiques Fundamental Analysis")
        ta_critique = technical_agent.critique_fundamental_analysis(fa)

        # ── Round 2: Fundamental critiques Technical ───────────
        logger.info("Round 2: Fundamental Agent critiques Technical Analysis")
        fa_critique = fundamental_agent.critique_technical_analysis(ta)

        # ── Stance Adjustment ──────────────────────────────────
        ta_adjusted, fa_adjusted = self._adjust_stances(
            ta, fa, ta_critique, fa_critique
        )

        # ── Conflict Detection ─────────────────────────────────
        conflict = self._detect_conflict(ta_adjusted, fa_adjusted)

        # ── Generate Debate Summary ────────────────────────────
        summary = self._generate_debate_summary(
            ta_adjusted, fa_adjusted, ta_critique, fa_critique, conflict
        )

        # ── Generate Debate Rounds (for display) ──────────────
        rounds = self._build_debate_rounds(
            ta, fa, ta_critique, fa_critique, ta_adjusted, fa_adjusted
        )

        debate_result = {
            "conflict_detected": conflict["has_conflict"],
            "conflict_type": conflict["type"],
            "conflict_severity": conflict["severity"],
            "ta_original_action": ta.get("action"),
            "ta_original_confidence": ta.get("confidence"),
            "fa_original_action": fa.get("action"),
            "fa_original_confidence": fa.get("confidence"),
            "ta_adjusted_action": ta_adjusted.get("action"),
            "ta_adjusted_confidence": ta_adjusted.get("confidence"),
            "fa_adjusted_action": fa_adjusted.get("action"),
            "fa_adjusted_confidence": fa_adjusted.get("confidence"),
            "ta_critique": ta_critique,
            "fa_critique": fa_critique,
            "debate_rounds": rounds,
            "summary": summary,
            "final_ta": ta_adjusted,
            "final_fa": fa_adjusted,
        }

        self.debate_history.append(debate_result)
        return debate_result

    def _adjust_stances(self, ta: dict, fa: dict, ta_critique: dict, fa_critique: dict) -> tuple:
        """
        Allow agents to adjust their stance based on critiques.
        An agent moves toward HOLD if the critique is compelling and
        the disagreement is significant.
        """
        ta_adjusted = ta.copy()
        fa_adjusted = fa.copy()

        # Technical Agent adjusts based on FA critique
        if fa_critique.get("recommendation") == "CHALLENGE":
            ta_conf = ta.get("confidence", 50)
            critique_impact = self._measure_critique_impact(fa_critique)

            if critique_impact > 0.4 and ta.get("action") != fa.get("action"):
                # High-impact critique from opposing agent: reduce confidence, possibly move to HOLD
                new_confidence = ta_conf * (1 - critique_impact * 0.3)
                ta_adjusted["confidence"] = round(new_confidence, 1)

                # If confidence drops below 45, agent moves to HOLD
                if new_confidence < 45 and ta.get("action") in ["BUY", "SELL"]:
                    ta_adjusted["action"] = "HOLD"
                    ta_adjusted["adjustment_reason"] = (
                        "Moved to HOLD after considering fundamental critique. "
                        "Insufficient conviction to maintain directional call."
                    )
                else:
                    ta_adjusted["adjustment_reason"] = (
                        f"Reduced confidence from {ta_conf:.0f}% to {new_confidence:.0f}% "
                        "after fundamental critique raised valid concerns."
                    )

        # Fundamental Agent adjusts based on TA critique
        if ta_critique.get("recommendation") == "CHALLENGE":
            fa_conf = fa.get("confidence", 50)
            critique_impact = self._measure_critique_impact(ta_critique)

            if critique_impact > 0.4 and ta.get("action") != fa.get("action"):
                new_confidence = fa_conf * (1 - critique_impact * 0.25)
                fa_adjusted["confidence"] = round(new_confidence, 1)

                if new_confidence < 40 and fa.get("action") in ["BUY", "SELL"]:
                    fa_adjusted["action"] = "HOLD"
                    fa_adjusted["adjustment_reason"] = (
                        "Moved to HOLD after technical analysis showed price action "
                        "contradicts fundamental thesis. Awaiting confirmation."
                    )
                else:
                    fa_adjusted["adjustment_reason"] = (
                        f"Reduced confidence to {new_confidence:.0f}% after technical critique. "
                        "Price action must confirm fundamental thesis."
                    )

        # If both agents agree, boost each other's confidence slightly
        if ta.get("action") == fa.get("action"):
            ta_adjusted["confidence"] = min(
                round(ta.get("confidence", 50) * 1.05, 1), 90
            )
            fa_adjusted["confidence"] = min(
                round(fa.get("confidence", 50) * 1.05, 1), 90
            )
            ta_adjusted["adjustment_reason"] = "Confidence boosted: both agents agree"
            fa_adjusted["adjustment_reason"] = "Confidence boosted: both agents agree"

        return ta_adjusted, fa_adjusted

    def _measure_critique_impact(self, critique: dict) -> float:
        """Measure how impactful a critique is (0 to 1)."""
        points = critique.get("critique_points", [])
        has_warning = any("⚠️" in p for p in points)
        has_strong_disagreement = critique.get("agreement_level") == "LOW"
        num_points = len(points)

        score = 0.0
        if has_warning:
            score += 0.3
        if has_strong_disagreement:
            score += 0.3
        score += min(num_points * 0.1, 0.3)

        return min(score, 1.0)

    def _detect_conflict(self, ta: dict, fa: dict) -> dict:
        """Detect and classify conflicts between agent signals."""
        ta_action = ta.get("action", "HOLD")
        fa_action = fa.get("action", "HOLD")

        if ta_action == fa_action:
            return {
                "has_conflict": False,
                "type": "NONE",
                "severity": "NONE",
                "description": f"Both agents agree: {ta_action}"
            }

        # BUY vs SELL = critical conflict
        if {ta_action, fa_action} == {"BUY", "SELL"}:
            severity = "CRITICAL"
            conflict_type = "DIRECTIONAL_REVERSAL"
            desc = "Technical signals BUY while Fundamental signals SELL (or vice versa). High uncertainty."

        # HOLD vs direction = moderate conflict
        elif "HOLD" in {ta_action, fa_action}:
            severity = "MODERATE"
            conflict_type = "CONVICTION_MISMATCH"
            direction = ta_action if ta_action != "HOLD" else fa_action
            agent = "Technical" if ta_action != "HOLD" else "Fundamental"
            desc = f"{agent} agent sees {direction} but opposing agent recommends HOLD."

        else:
            severity = "LOW"
            conflict_type = "MINOR"
            desc = "Minor disagreement between agents."

        return {
            "has_conflict": True,
            "type": conflict_type,
            "severity": severity,
            "description": desc,
            "ta_action": ta_action,
            "fa_action": fa_action,
        }

    def _generate_debate_summary(self, ta, fa, ta_critique, fa_critique, conflict) -> str:
        """Generate human-readable debate summary."""
        parts = []

        ta_action = ta.get("action", "HOLD")
        fa_action = fa.get("action", "HOLD")
        ta_conf = ta.get("confidence", 50)
        fa_conf = fa.get("confidence", 50)

        # Opening
        if conflict["has_conflict"]:
            parts.append(
                f"⚔️ DEBATE: The agents disagree. Technical Analyst signals {ta_action} "
                f"({ta_conf:.0f}% confidence) while Fundamental Analyst signals {fa_action} "
                f"({fa_conf:.0f}% confidence). Conflict severity: {conflict['severity']}."
            )
        else:
            parts.append(
                f"🤝 AGREEMENT: Both agents converge on {ta_action}. "
                f"Technical confidence: {ta_conf:.0f}%, Fundamental confidence: {fa_conf:.0f}%."
            )

        # Technical's key argument
        ta_signals = ta.get("key_signals", [])
        if ta_signals:
            parts.append(f"📈 Technical case: {ta_signals[0] if ta_signals else 'No strong signals'}")

        # Fundamental's key argument
        fa_events = fa.get("key_events", [])
        fa_sentiment = fa.get("sentiment", "NEUTRAL")
        parts.append(
            f"📰 Fundamental case: Sentiment {fa_sentiment}, "
            f"{len(fa_events)} key events detected. "
            f"Valuation: {fa.get('valuation', {}).get('assessment', 'N/A')}."
        )

        # Critique highlights
        ta_critique_pts = ta_critique.get("critique_points", [])
        if ta_critique_pts:
            parts.append(f"🔬 Technical challenge to Fundamentals: {ta_critique_pts[0][:120]}")

        fa_critique_pts = fa_critique.get("critique_points", [])
        if fa_critique_pts:
            parts.append(f"🔬 Fundamental challenge to Technicals: {fa_critique_pts[0][:120]}")

        # Resolution
        ta_adj_reason = ta.get("adjustment_reason", "")
        fa_adj_reason = fa.get("adjustment_reason", "")
        if ta_adj_reason or fa_adj_reason:
            parts.append(f"🔄 Post-debate adjustment: {ta_adj_reason or fa_adj_reason}")

        return " | ".join(parts)

    def _build_debate_rounds(self, ta_orig, fa_orig, ta_critique, fa_critique, ta_final, fa_final) -> list:
        """Build structured debate rounds for dashboard display."""
        rounds = []

        # Round 1: Opening statements
        rounds.append({
            "round": 1,
            "title": "Opening Statements",
            "technical": {
                "speaker": "📈 Technical Analyst",
                "statement": ta_orig.get("summary", ""),
                "stance": ta_orig.get("action"),
                "confidence": ta_orig.get("confidence"),
            },
            "fundamental": {
                "speaker": "📰 Fundamental Analyst",
                "statement": fa_orig.get("summary", ""),
                "stance": fa_orig.get("action"),
                "confidence": fa_orig.get("confidence"),
            }
        })

        # Round 2: Cross-examination
        rounds.append({
            "round": 2,
            "title": "Cross-Examination",
            "technical": {
                "speaker": "📈 Technical Analyst",
                "statement": " ".join(ta_critique.get("critique_points", [])),
                "target": "Challenging Fundamental Analysis",
                "agreement": ta_critique.get("agreement_level"),
            },
            "fundamental": {
                "speaker": "📰 Fundamental Analyst",
                "statement": " ".join(fa_critique.get("critique_points", [])),
                "target": "Challenging Technical Analysis",
                "agreement": fa_critique.get("agreement_level"),
            }
        })

        # Round 3: Final stances
        rounds.append({
            "round": 3,
            "title": "Final Stances",
            "technical": {
                "speaker": "📈 Technical Analyst",
                "statement": ta_final.get("adjustment_reason", "Maintaining original position."),
                "stance": ta_final.get("action"),
                "confidence": ta_final.get("confidence"),
            },
            "fundamental": {
                "speaker": "📰 Fundamental Analyst",
                "statement": fa_final.get("adjustment_reason", "Maintaining original position."),
                "stance": fa_final.get("action"),
                "confidence": fa_final.get("confidence"),
            }
        })

        return rounds

"""
utils/sentiment.py — Sentiment analysis using HuggingFace FinBERT
Model: ProsusAI/finbert (financial domain BERT)
Falls back to lightweight rule-based approach if torch not available.
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Lightweight rule-based sentiment (no GPU needed)
# ─────────────────────────────────────────────

BULLISH_WORDS = {
    "strong": 0.4, "beat": 0.5, "exceed": 0.5, "surge": 0.6, "rally": 0.5,
    "bullish": 0.7, "upgrade": 0.6, "buy": 0.5, "growth": 0.4, "profit": 0.4,
    "outperform": 0.6, "record": 0.4, "boost": 0.4, "positive": 0.3,
    "recover": 0.4, "rise": 0.3, "gain": 0.3, "higher": 0.3, "top": 0.3,
    "optimistic": 0.5, "opportunity": 0.3, "breakthrough": 0.5, "launch": 0.3,
    "demand": 0.3, "expansion": 0.4, "momentum": 0.4, "milestone": 0.4,
    "soar": 0.6, "jump": 0.4, "spike": 0.4, "undervalued": 0.5,
}

BEARISH_WORDS = {
    "weak": -0.4, "miss": -0.5, "below": -0.3, "decline": -0.4, "fall": -0.4,
    "bearish": -0.7, "downgrade": -0.6, "sell": -0.5, "loss": -0.5, "risk": -0.3,
    "underperform": -0.6, "concern": -0.3, "negative": -0.3, "drop": -0.4,
    "plunge": -0.6, "crash": -0.7, "recession": -0.6, "inflation": -0.4,
    "disappointing": -0.5, "layoff": -0.5, "warning": -0.4, "trouble": -0.4,
    "lawsuit": -0.4, "investigation": -0.4, "ban": -0.5, "overvalued": -0.5,
    "bubble": -0.5, "default": -0.6, "bankrupt": -0.8, "fraud": -0.7,
}

INTENSIFIERS = {"very": 1.5, "extremely": 2.0, "slightly": 0.5, "somewhat": 0.7}


class SentimentAnalyzer:
    """
    Two-mode sentiment analyzer:
    1. FinBERT (HuggingFace) - high accuracy, requires transformers + torch
    2. Rule-based lexicon - lightweight fallback, no GPU needed
    """

    def __init__(self, use_transformer: bool = True):
        self.use_transformer = use_transformer
        self.model = None
        self.tokenizer = None
        self._loaded = False

        if use_transformer:
            self._try_load_finbert()

    def _try_load_finbert(self):
        """Attempt to load FinBERT from HuggingFace."""
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch

            logger.info("Loading FinBERT model (ProsusAI/finbert)...")
            model_name = "ProsusAI/finbert"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.eval()
            self._loaded = True
            logger.info("FinBERT loaded successfully ✓")

        except ImportError:
            logger.warning("transformers/torch not installed. Using rule-based sentiment.")
            self.use_transformer = False
        except Exception as e:
            logger.warning(f"FinBERT load failed: {e}. Using rule-based fallback.")
            self.use_transformer = False

    def analyze_text(self, text: str) -> dict:
        """
        Analyze sentiment of a single text.
        Returns: {label, score, confidence}
        """
        if not text or len(text.strip()) < 5:
            return {"label": "NEUTRAL", "score": 0.0, "confidence": 0.0}

        if self._loaded and self.use_transformer:
            return self._finbert_analyze(text)
        else:
            return self._rule_based_analyze(text)

    def analyze_batch(self, texts: list) -> list:
        """Analyze a list of texts, return aggregate result."""
        if not texts:
            return []

        results = [self.analyze_text(t) for t in texts if t]
        return results

    def aggregate(self, results: list) -> dict:
        """
        Aggregate multiple sentiment results into a summary.
        Returns: {overall_label, avg_score, positive_pct, negative_pct, neutral_pct}
        """
        if not results:
            return {
                "overall_label": "NEUTRAL",
                "avg_score": 0.0,
                "positive_pct": 0,
                "negative_pct": 0,
                "neutral_pct": 100,
                "total_analyzed": 0,
            }

        scores = [r["score"] for r in results]
        avg_score = sum(scores) / len(scores)

        counts = {"POSITIVE": 0, "NEGATIVE": 0, "NEUTRAL": 0}
        for r in results:
            label = r.get("label", "NEUTRAL")
            counts[label] = counts.get(label, 0) + 1

        total = len(results)
        positive_pct = round(counts["POSITIVE"] / total * 100)
        negative_pct = round(counts["NEGATIVE"] / total * 100)
        neutral_pct = round(counts["NEUTRAL"] / total * 100)

        # Determine overall label
        if avg_score > 0.2:
            overall = "POSITIVE"
        elif avg_score < -0.2:
            overall = "NEGATIVE"
        else:
            overall = "NEUTRAL"

        return {
            "overall_label": overall,
            "avg_score": round(avg_score, 3),
            "positive_pct": positive_pct,
            "negative_pct": negative_pct,
            "neutral_pct": neutral_pct,
            "total_analyzed": total,
        }

    def _finbert_analyze(self, text: str) -> dict:
        """FinBERT inference."""
        try:
            import torch
            import torch.nn.functional as F

            # Truncate to 512 tokens
            inputs = self.tokenizer(
                text[:512],
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            )

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = F.softmax(outputs.logits, dim=-1)

            # FinBERT labels: 0=positive, 1=negative, 2=neutral
            label_map = {0: "POSITIVE", 1: "NEGATIVE", 2: "NEUTRAL"}
            score_map = {0: 1.0, 1: -1.0, 2: 0.0}

            pred_idx = probs.argmax().item()
            confidence = float(probs[0][pred_idx])
            label = label_map[pred_idx]
            score = score_map[pred_idx] * confidence

            return {
                "label": label,
                "score": round(score, 3),
                "confidence": round(confidence, 3),
                "method": "finbert",
            }

        except Exception as e:
            logger.warning(f"FinBERT inference failed: {e}, falling back to rules")
            return self._rule_based_analyze(text)

    def _rule_based_analyze(self, text: str) -> dict:
        """Lexicon-based financial sentiment (fast, no GPU)."""
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)

        score = 0.0
        matched = 0
        prev_word = ""

        for i, word in enumerate(words):
            multiplier = INTENSIFIERS.get(prev_word, 1.0)

            if word in BULLISH_WORDS:
                score += BULLISH_WORDS[word] * multiplier
                matched += 1

            elif word in BEARISH_WORDS:
                score += BEARISH_WORDS[word] * multiplier
                matched += 1

            # Negation handling
            elif word == "not" and i + 1 < len(words):
                next_word = words[i + 1]
                if next_word in BULLISH_WORDS:
                    score -= BULLISH_WORDS[next_word] * 0.8
                    matched += 1
                elif next_word in BEARISH_WORDS:
                    score -= BEARISH_WORDS[next_word] * 0.8
                    matched += 1

            prev_word = word

        # Normalize
        if matched > 0:
            score = max(-1.0, min(1.0, score / max(matched, 3)))

        # Classify
        if score > 0.15:
            label = "POSITIVE"
        elif score < -0.15:
            label = "NEGATIVE"
        else:
            label = "NEUTRAL"

        confidence = min(abs(score) + 0.3, 1.0) if matched > 0 else 0.3

        return {
            "label": label,
            "score": round(score, 3),
            "confidence": round(confidence, 3),
            "method": "rule_based",
        }

    def score_news_articles(self, articles: list) -> dict:
        """
        Score a list of news articles and return aggregated sentiment.
        """
        texts = []
        for a in articles:
            title = a.get("title", "")
            summary = a.get("summary", "")
            combined = f"{title}. {summary}".strip()
            if combined:
                texts.append(combined)

        if not texts:
            return self.aggregate([])

        individual = self.analyze_batch(texts)
        aggregated = self.aggregate(individual)

        # Add top bullish/bearish headlines
        labeled = list(zip(texts, individual))
        top_bullish = [t for t, r in labeled if r["label"] == "POSITIVE"][:3]
        top_bearish = [t for t, r in labeled if r["label"] == "NEGATIVE"][:3]

        aggregated["top_bullish_headlines"] = top_bullish
        aggregated["top_bearish_headlines"] = top_bearish

        return aggregated

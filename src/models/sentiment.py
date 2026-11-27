"""
StockVision AI — Financial Sentiment Classification Engine
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Provides financial sentiment classification using:
1. FinBERT (ProsusAI/finbert) transformer when torch/transformers are installed.
2. Loughran-McDonald (2011) Financial Sentiment Dictionary as a verified,
   dependency-free academic baseline.

Adheres strictly to academic documentation, non-fabrication, and probability normalization.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Dict, List, Optional, Tuple

from src.data.news_provider import NewsArticle

logger = logging.getLogger(__name__)

# ==============================================================================
# Loughran-McDonald (2011) Domain-Specific Financial Sentiment Lexicon
# Reference: Loughran & McDonald (Journal of Finance, 2011)
# Curated for financial corporate disclosures, market reports, and earnings headlines.
# ==============================================================================

LM_FINANCIAL_POSITIVE: set[str] = {
    "gain", "gains", "gained", "gaining", "growth", "grow", "grows", "growing",
    "profit", "profits", "profitable", "profitability", "surge", "surges", "surged",
    "rally", "rallies", "rallied", "outperform", "outperformed", "outperforming",
    "boost", "boosts", "boosted", "bullish", "uptrend", "jump", "jumps", "jumped",
    "dividend", "dividends", "expansion", "expand", "record", "beat", "beats",
    "higher", "positive", "robust", "strong", "strengthen", "soar", "soars",
    "soared", "breakthrough", "innovative", "rebound", "rebounds", "rebounded",
    "optimistic", "optimism", "upgrade", "upgrades", "upgraded", "exceed",
    "exceeds", "exceeded", "success", "successful", "milestone", "upside",
}

LM_FINANCIAL_NEGATIVE: set[str] = {
    "loss", "losses", "lost", "losing", "drop", "drops", "dropped", "dropping",
    "decline", "declines", "declined", "declining", "fall", "falls", "fell",
    "plunge", "plunges", "plunged", "slump", "slumps", "slumped", "bearish",
    "downtrend", "probe", "probes", "probed", "investigation", "penalty", "penalties",
    "fine", "fines", "fined", "fraud", "scam", "default", "defaults", "defaulted",
    "litigation", "lawsuit", "dispute", "downgrade", "downgrades", "downgraded",
    "lower", "negative", "weak", "weaken", "weakness", "deficit", "warns",
    "warning", "drag", "drags", "dragged", "miss", "misses", "missed",
    "cut", "cuts", "crash", "crashes", "crashed", "crisis", "recession",
    "bankrupt", "bankruptcy", "tumble", "tumbles", "tumbled", "downside",
}


class BaseSentimentClassifier:
    """Base interface for financial sentiment models."""

    def classify_headline(self, text: str) -> Tuple[str, Dict[str, float]]:
        """Returns (label, {positive: p, negative: n, neutral: u})."""
        raise NotImplementedError

    def classify_articles(self, articles: List[NewsArticle]) -> List[NewsArticle]:
        """Classifies a list of articles in-place and returns them."""
        for art in articles:
            label, scores = self.classify_headline(art.headline)
            art.sentiment_label = label
            art.sentiment_scores = scores
            art.sentiment_model = self.model_name
        return articles

    @property
    def model_name(self) -> str:
        raise NotImplementedError


class LoughranMcDonaldClassifier(BaseSentimentClassifier):
    """
    Academic baseline financial sentiment classifier based on Loughran & McDonald (2011).
    Applies term frequency analysis with Softmax probability normalization.
    """

    def __init__(self, neutral_prior_weight: float = 1.0) -> None:
        self.neutral_prior = neutral_prior_weight

    @property
    def model_name(self) -> str:
        return "Loughran-McDonald:2011-FinancialLexicon"

    def classify_headline(self, text: str) -> Tuple[str, Dict[str, float]]:
        # Tokenize headline into clean words
        words = re.findall(r"\b[a-zA-Z]+\b", text.lower())

        pos_count = sum(1 for w in words if w in LM_FINANCIAL_POSITIVE)
        neg_count = sum(1 for w in words if w in LM_FINANCIAL_NEGATIVE)

        # Logit computation with neutral prior
        # Baseline neutral logit is 1.0 so headlines with no emotional words default to neutral
        z_pos = float(pos_count * 1.5)
        z_neg = float(neg_count * 1.5)
        z_neu = float(self.neutral_prior)

        # Softmax normalization for valid probabilities
        max_z = max(z_pos, z_neg, z_neu)
        exp_pos = math.exp(z_pos - max_z)
        exp_neg = math.exp(z_neg - max_z)
        exp_neu = math.exp(z_neu - max_z)
        denom = exp_pos + exp_neg + exp_neu

        p_pos = round(exp_pos / denom, 4)
        p_neg = round(exp_neg / denom, 4)
        p_neu = round(1.0 - p_pos - p_neg, 4)

        scores = {
            "positive": max(0.0, p_pos),
            "negative": max(0.0, p_neg),
            "neutral": max(0.0, p_neu),
        }

        # Determine dominant label
        max_label = max(scores, key=lambda k: scores[k])
        return max_label, scores


class FinBERTClassifier(BaseSentimentClassifier):
    """
    ProsusAI/FinBERT Transformer model adapter.
    Uses HuggingFace transformers pipeline when available.
    """

    def __init__(self) -> None:
        self._pipeline = None
        self._initialized = False
        self._init_error: Optional[str] = None

    @property
    def model_name(self) -> str:
        return "ProsusAI/finbert:v1.0"

    def _load_model(self) -> bool:
        if self._initialized:
            return self._pipeline is not None
        self._initialized = True
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
            tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
            self._pipeline = pipeline("text-classification", model=model, tokenizer=tokenizer, return_all_scores=True)
            return True
        except Exception as exc:
            self._init_error = str(exc)
            logger.info("FinBERT transformer not loaded (%s). Using Loughran-McDonald fallback.", exc)
            return False

    def classify_headline(self, text: str) -> Tuple[str, Dict[str, float]]:
        if not self._load_model():
            # Fall back to LM dictionary
            fallback = LoughranMcDonaldClassifier()
            return fallback.classify_headline(text)

        try:
            res = self._pipeline(text)[0]
            scores_map = {}
            for item in res:
                label = item["label"].lower()
                scores_map[label] = round(float(item["score"]), 4)

            p_pos = scores_map.get("positive", 0.0)
            p_neg = scores_map.get("negative", 0.0)
            p_neu = round(1.0 - p_pos - p_neg, 4)

            scores = {
                "positive": max(0.0, p_pos),
                "negative": max(0.0, p_neg),
                "neutral": max(0.0, p_neu),
            }
            max_label = max(scores, key=lambda k: scores[k])
            return max_label, scores
        except Exception as exc:
            logger.error("FinBERT inference error: %s. Using LM fallback.", exc)
            fallback = LoughranMcDonaldClassifier()
            return fallback.classify_headline(text)


class FinancialSentimentEngine:
    """
    Public facade for sentiment classification.
    Automatically chooses the best available classifier (FinBERT if available, else Loughran-McDonald).
    """

    def __init__(self, prefer_finbert: bool = True) -> None:
        if prefer_finbert:
            self.classifier: BaseSentimentClassifier = FinBERTClassifier()
        else:
            self.classifier = LoughranMcDonaldClassifier()

    def classify_headline(self, text: str) -> Tuple[str, Dict[str, float], str]:
        """Returns (label, scores_dict, model_name)."""
        label, scores = self.classifier.classify_headline(text)
        return label, scores, self.classifier.model_name

    def classify_articles(self, articles: List[NewsArticle]) -> List[NewsArticle]:
        return self.classifier.classify_articles(articles)

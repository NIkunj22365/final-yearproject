"""
StockVision AI — Entity Mapping & Headline Deduplication
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Provides transparent entity mapping rules to correlate headlines with target equities,
and deduplicates syndicated wire stories across news publishers.
"""

from __future__ import annotations

import re
import hashlib
from typing import Dict, List, Set
from src.data.news_provider import NewsArticle

# Transparent Entity Alias Rules
ENTITY_ALIASES: Dict[str, List[str]] = {
    "RELIANCE.NS": [
        "reliance",
        "ril",
        "mukesh ambani",
        "reliance industries",
        "jio",
        "reliance retail",
    ],
    "TCS.NS": [
        "tcs",
        "tata consultancy",
        "tata consultancy services",
        "k krithivasan",
    ],
    "INFY.NS": [
        "infosys",
        "infy",
        "salil parekh",
        "nandan nilekani",
        "narayana murthy",
    ],
    "HDFCBANK.NS": [
        "hdfc bank",
        "hdfc",
        "sashidhar jagdishan",
    ],
    "TATAMOTORS.NS": [
        "tata motors",
        "jlr",
        "jaguar land rover",
        "tata passenger electric mobility",
    ],
}

# Common publisher suffixes to strip during normalization
PUBLISHER_SUFFIXES = [
    r"-\s*reuters.*$",
    r"-\s*bloomberg.*$",
    r"-\s*the economic times.*$",
    r"-\s*economic times.*$",
    r"-\s*moneycontrol.*$",
    r"-\s*mint.*$",
    r"\|\s*mint.*$",
    r"-\s*ndtv.*$",
    r"-\s*business standard.*$",
    r"-\s*cnbc.*$",
    r"-\s*financial express.*$",
    r"-\s*times of india.*$",
]


class EntityMapper:
    """Matches headlines against target equities using documented alias rules."""

    @classmethod
    def matches_entity(cls, headline: str, ticker: str) -> bool:
        """
        Determines whether a headline is relevant to the given ticker.
        Case-insensitive keyword matching using whole-word boundaries where appropriate.
        """
        aliases = ENTITY_ALIASES.get(ticker, [])
        if not aliases:
            # Fallback to ticker prefix
            clean_sym = ticker.split(".")[0].lower()
            aliases = [clean_sym]

        text_lower = headline.lower()

        for alias in aliases:
            # Word boundary check for short abbreviations like 'ril' or 'tcs'
            if len(alias) <= 4:
                pattern = rf"\b{re.escape(alias)}\b"
                if re.search(pattern, text_lower):
                    return True
            else:
                if alias in text_lower:
                    return True

        return False


class HeadlineDeduplicator:
    """Normalizes and deduplicates syndicated wire stories."""

    @classmethod
    def normalize_headline(cls, headline: str) -> str:
        """
        Strips publisher wire suffixes, punctuation, and extraneous whitespace.
        """
        text = headline.strip()
        text_lower = text.lower()

        for suffix_pat in PUBLISHER_SUFFIXES:
            text_lower = re.sub(suffix_pat, "", text_lower, flags=re.IGNORECASE).strip()

        # Remove special characters, keep alphanumeric and spaces
        cleaned = re.sub(r"[^\w\s]", " ", text_lower)
        normalized = " ".join(cleaned.split())
        return normalized

    @classmethod
    def compute_fingerprint(cls, headline: str) -> str:
        """Generates a SHA-256 fingerprint from the normalized headline."""
        norm = cls.normalize_headline(headline)
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()

    @classmethod
    def deduplicate(cls, articles: List[NewsArticle]) -> List[NewsArticle]:
        """
        Filters out redundant or syndicated stories, keeping the earliest publication.
        """
        seen_fingerprints: Set[str] = set()
        unique_articles: List[NewsArticle] = []

        # Sort chronologically so earliest report is preserved
        sorted_articles = sorted(articles, key=lambda a: a.published_at)

        for article in sorted_articles:
            fp = cls.compute_fingerprint(article.headline)
            if fp not in seen_fingerprints:
                seen_fingerprints.add(fp)
                unique_articles.append(article)

        return unique_articles

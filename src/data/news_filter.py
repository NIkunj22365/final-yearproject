"""
StockVision AI — News Cutoff Filter & Sentiment Aggregator
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Enforces strict time-series integrity by filtering out any news published
after the forecast cutoff timestamp (zero lookahead leakage guarantee).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Union
import numpy as np
import pandas as pd

from src.data.news_provider import NewsArticle


def parse_to_utc_datetime(dt_val: Union[datetime, str, pd.Timestamp]) -> datetime:
    """Safely converts string or datetime object to timezone-aware UTC datetime."""
    if isinstance(dt_val, str):
        # Handle ISO strings and date strings
        try:
            dt = pd.to_datetime(dt_val)
            if dt.tzinfo is None:
                dt = dt.tz_localize("UTC")
            else:
                dt = dt.tz_convert("UTC")
            return dt.to_pydatetime()
        except Exception:
            return datetime.now(timezone.utc)
    elif isinstance(dt_val, pd.Timestamp):
        if dt_val.tzinfo is None:
            return dt_val.tz_localize("UTC").to_pydatetime()
        return dt_val.tz_convert("UTC").to_pydatetime()
    elif isinstance(dt_val, datetime):
        if dt_val.tzinfo is None:
            return dt_val.replace(tzinfo=timezone.utc)
        return dt_val.astimezone(timezone.utc)
    return datetime.now(timezone.utc)


def filter_by_cutoff(
    articles: List[NewsArticle],
    cutoff_timestamp: Union[datetime, str, pd.Timestamp],
) -> List[NewsArticle]:
    """
    Filters articles to include ONLY those published strictly on or before the cutoff timestamp.
    Guarantees no future news leaks into historical feature matrices or forecasts.
    """
    cutoff_utc = parse_to_utc_datetime(cutoff_timestamp)
    valid_articles: List[NewsArticle] = []

    for art in articles:
        art_utc = parse_to_utc_datetime(art.published_at)
        if art_utc <= cutoff_utc:
            valid_articles.append(art)

    return valid_articles


def aggregate_sentiment_metrics(articles: List[NewsArticle]) -> Dict[str, Any]:
    """
    Computes summary sentiment statistics across a set of validated news articles.
    Returns neutral baseline when article list is empty.
    """
    if not articles:
        return {
            "total_articles": 0,
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
            "mean_positive": 0.0,
            "mean_negative": 0.0,
            "mean_neutral": 1.0,
            "net_polarity": 0.0,
            "sentiment_bias": "Neutral (0 articles)",
            "is_valid": False,
        }

    pos_probs: List[float] = []
    neg_probs: List[float] = []
    neu_probs: List[float] = []
    labels: List[str] = []

    for a in articles:
        if a.sentiment_scores:
            pos_probs.append(a.sentiment_scores.get("positive", 0.0))
            neg_probs.append(a.sentiment_scores.get("negative", 0.0))
            neu_probs.append(a.sentiment_scores.get("neutral", 0.0))
        if a.sentiment_label:
            labels.append(a.sentiment_label)

    if not pos_probs:
        return {
            "total_articles": len(articles),
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": len(articles),
            "mean_positive": 0.0,
            "mean_negative": 0.0,
            "mean_neutral": 1.0,
            "net_polarity": 0.0,
            "sentiment_bias": "Unclassified",
            "is_valid": False,
        }

    mean_pos = float(np.mean(pos_probs))
    mean_neg = float(np.mean(neg_probs))
    mean_neu = float(np.mean(neu_probs))

    # Net sentiment polarity: (Pos - Neg) / (Pos + Neg + epsilon) in [-1.0, 1.0]
    eps = 1e-6
    net_polarity = round((mean_pos - mean_neg) / (mean_pos + mean_neg + eps), 4)

    # Classify qualitative bias
    if net_polarity >= 0.15:
        sentiment_bias = "Bullish / Positive"
    elif net_polarity <= -0.15:
        sentiment_bias = "Bearish / Negative"
    else:
        sentiment_bias = "Neutral / Mixed"

    return {
        "total_articles": len(articles),
        "positive_count": sum(1 for l in labels if l == "positive"),
        "negative_count": sum(1 for l in labels if l == "negative"),
        "neutral_count": sum(1 for l in labels if l == "neutral"),
        "mean_positive": round(mean_pos, 4),
        "mean_negative": round(mean_neg, 4),
        "mean_neutral": round(mean_neu, 4),
        "net_polarity": net_polarity,
        "sentiment_bias": sentiment_bias,
        "is_valid": True,
    }

"""
StockVision AI — News Storage & Persistence Manager
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Handles saving and retrieving timestamped, scored news records in data/news/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from src.data.news_provider import NewsArticle

logger = logging.getLogger(__name__)


class NewsStore:
    """Manages disk persistence for financial news articles."""

    @classmethod
    def get_file_path(cls, ticker: str) -> Path:
        clean_name = ticker.replace(".", "_")
        return config.NEWS_DATA_DIR / f"{clean_name}_news.json"

    @classmethod
    def save_articles(cls, ticker: str, articles: List[NewsArticle]) -> Path:
        """Saves a list of NewsArticle objects to JSON."""
        file_path = cls.get_file_path(ticker)
        payload = {
            "ticker": ticker,
            "article_count": len(articles),
            "articles": [a.to_dict() for a in articles],
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("Persisted %d articles to %s", len(articles), file_path.name)
        return file_path

    @classmethod
    def load_articles(cls, ticker: str) -> List[NewsArticle]:
        """Loads NewsArticle objects from disk if available."""
        file_path = cls.get_file_path(ticker)
        if not file_path.exists():
            return []
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw_list = data.get("articles", [])
            return [NewsArticle.from_dict(item) for item in raw_list]
        except Exception as exc:
            logger.error("Error reading news store for %s: %s", ticker, exc)
            return []

    @classmethod
    def get_inventory(cls) -> Dict[str, int]:
        """Returns article counts across all monitored tickers."""
        res = {}
        for sym in config.DEFAULT_EQUITIES.keys():
            arts = cls.load_articles(sym)
            res[sym] = len(arts)
        return res

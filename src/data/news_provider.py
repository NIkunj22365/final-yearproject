"""
StockVision AI — Financial News Provider Abstraction
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Handles retrieval of real financial news headlines from configured API providers (NewsAPI, Finnhub).
If credentials are not configured, honestly reports unconfigured state without fabricating headlines.
"""

from __future__ import annotations

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import requests

import config

logger = logging.getLogger(__name__)


@dataclass
class NewsArticle:
    """Represents a validated financial news headline record."""
    headline: str
    publisher: str
    url: str
    published_at: str  # ISO 8601 UTC timestamp
    retrieval_timestamp: str  # ISO 8601 UTC timestamp
    ticker: str
    entity_name: str
    sentiment_label: Optional[str] = None  # "positive", "negative", "neutral"
    sentiment_scores: Optional[Dict[str, float]] = None  # {"positive": p, "negative": n, "neutral": u}
    sentiment_model: Optional[str] = None
    article_hash: str = field(default="")

    def __post_init__(self):
        if not self.article_hash:
            normalized = " ".join(self.headline.lower().split())
            self.article_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> NewsArticle:
        return cls(**data)


class BaseNewsProvider(ABC):
    """Abstract interface for external financial news providers."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def is_configured(self) -> bool:
        """Returns True only if valid API credentials exist."""
        pass

    @abstractmethod
    def fetch_headlines(self, ticker: str, limit: int = 20) -> List[NewsArticle]:
        """Fetches real timestamped headlines for a given asset."""
        pass


class FinnhubNewsProvider(BaseNewsProvider):
    """Finnhub API adapter for company-specific financial news."""

    BASE_URL = "https://finnhub.io/api/v1/company-news"

    def __init__(self) -> None:
        super().__init__("Finnhub")
        self.api_key = config.FINNHUB_API_KEY

    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def fetch_headlines(self, ticker: str, limit: int = 20) -> List[NewsArticle]:
        if not self.is_configured():
            logger.warning("Finnhub provider not configured. Cannot fetch headlines.")
            return []

        clean_symbol = ticker.split(".")[0]
        now = datetime.now(timezone.utc)
        start_date = (now - timedelta(days=30)).strftime("%Y-%m-%d")
        end_date = now.strftime("%Y-%m-%d")

        params = {
            "symbol": clean_symbol,
            "from": start_date,
            "to": end_date,
            "token": self.api_key,
        }

        try:
            resp = requests.get(self.BASE_URL, params=params, timeout=10)
            if resp.status_code != 200:
                logger.error("Finnhub API returned status %d: %s", resp.status_code, resp.text)
                return []

            data = resp.json()
            if not isinstance(data, list):
                return []

            articles: List[NewsArticle] = []
            retrieval_utc = datetime.now(timezone.utc).isoformat()
            entity_name = config.DEFAULT_EQUITIES.get(ticker, config.EquityInfo(ticker, ticker, "")).name

            for item in data[:limit]:
                hl = item.get("headline", "").strip()
                if not hl:
                    continue
                pub_ts = item.get("datetime")
                pub_iso = datetime.fromtimestamp(pub_ts, tz=timezone.utc).isoformat() if pub_ts else retrieval_utc
                
                article = NewsArticle(
                    headline=hl,
                    publisher=item.get("source", "Finnhub"),
                    url=item.get("url", "#"),
                    published_at=pub_iso,
                    retrieval_timestamp=retrieval_utc,
                    ticker=ticker,
                    entity_name=entity_name,
                )
                articles.append(article)

            return articles
        except Exception as exc:
            logger.error("Exception fetching Finnhub news for %s: %exc", ticker, exc)
            return []


class NewsAPINewsProvider(BaseNewsProvider):
    """NewsAPI.org adapter for financial news search."""

    BASE_URL = "https://newsapi.org/v2/everything"

    def __init__(self) -> None:
        super().__init__("NewsAPI")
        self.api_key = config.NEWS_API_KEY

    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def fetch_headlines(self, ticker: str, limit: int = 20) -> List[NewsArticle]:
        if not self.is_configured():
            logger.warning("NewsAPI provider not configured. Cannot fetch headlines.")
            return []

        entity_info = config.DEFAULT_EQUITIES.get(ticker)
        entity_name = entity_info.name if entity_info else ticker
        query = f'"{entity_name}" OR "{ticker.split(".")[0]}"'

        params = {
            "q": query,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": min(limit, 50),
            "apiKey": self.api_key,
        }

        try:
            resp = requests.get(self.BASE_URL, params=params, timeout=10)
            if resp.status_code != 200:
                logger.error("NewsAPI returned status %d: %s", resp.status_code, resp.text)
                return []

            payload = resp.json()
            articles_raw = payload.get("articles", [])
            retrieval_utc = datetime.now(timezone.utc).isoformat()

            articles: List[NewsArticle] = []
            for item in articles_raw[:limit]:
                hl = item.get("title", "").strip()
                if not hl or hl == "[Removed]":
                    continue
                pub_iso = item.get("publishedAt", retrieval_utc)
                source_name = item.get("source", {}).get("name", "NewsAPI")

                articles.append(
                    NewsArticle(
                        headline=hl,
                        publisher=source_name,
                        url=item.get("url", "#"),
                        published_at=pub_iso,
                        retrieval_timestamp=retrieval_utc,
                        ticker=ticker,
                        entity_name=entity_name,
                    )
                )
            return articles
        except Exception as exc:
            logger.error("Exception fetching NewsAPI news for %s: %s", ticker, exc)
            return []


class NewsService:
    """
    Central orchestration service for news retrieval.
    Inspects configured providers and aggregates headlines without data fabrication.
    """

    def __init__(self) -> None:
        self.providers: List[BaseNewsProvider] = [
            NewsAPINewsProvider(),
            FinnhubNewsProvider(),
        ]

    def get_active_provider(self) -> Optional[BaseNewsProvider]:
        """Returns the first configured news provider, or None."""
        for prov in self.providers:
            if prov.is_configured():
                return prov
        return None

    def is_any_provider_configured(self) -> bool:
        return self.get_active_provider() is not None

    def fetch_articles(self, ticker: str, limit: int = 20) -> List[NewsArticle]:
        prov = self.get_active_provider()
        if prov is None:
            logger.info("No external news provider configured. Returning 0 articles.")
            return []
        return prov.fetch_headlines(ticker, limit=limit)

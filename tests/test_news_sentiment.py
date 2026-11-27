"""
StockVision AI — Phase H Financial News Sentiment Unit Tests
Tests entity mapping, headline deduplication, lookahead timestamp cutoff filtering,
and sentiment probability properties.
"""

from __future__ import annotations

from datetime import datetime, timezone
import pytest

from src.data.news_provider import NewsArticle, NewsAPINewsProvider, FinnhubNewsProvider, NewsService
from src.data.news_entities import EntityMapper, HeadlineDeduplicator
from src.data.news_filter import filter_by_cutoff, aggregate_sentiment_metrics, parse_to_utc_datetime
from src.data.news_store import NewsStore
from src.models.sentiment import LoughranMcDonaldClassifier, FinancialSentimentEngine


def test_provider_unconfigured_behavior():
    """Verify that unconfigured providers honestly report status and never fabricate articles."""
    news_api = NewsAPINewsProvider()
    finnhub = FinnhubNewsProvider()

    # In default environment without keys, should report not configured
    if not news_api.api_key:
        assert news_api.is_configured() is False
        articles = news_api.fetch_headlines("RELIANCE.NS")
        assert len(articles) == 0, "Unconfigured provider must never fabricate articles"

    if not finnhub.api_key:
        assert finnhub.is_configured() is False
        articles = finnhub.fetch_headlines("RELIANCE.NS")
        assert len(articles) == 0, "Unconfigured provider must never fabricate articles"


def test_entity_mapping_rules():
    """Verify entity alias matching for monitored Indian equities."""
    # Reliance
    assert EntityMapper.matches_entity("Reliance Industries Q3 net profit surges 12%", "RELIANCE.NS") is True
    assert EntityMapper.matches_entity("RIL signs new clean energy agreement", "RELIANCE.NS") is True
    assert EntityMapper.matches_entity("Mukesh Ambani addresses shareholders", "RELIANCE.NS") is True

    # TCS
    assert EntityMapper.matches_entity("TCS secures $1.2B mega deal with UK insurer", "TCS.NS") is True
    assert EntityMapper.matches_entity("Tata Consultancy Services announces wage hikes", "TCS.NS") is True

    # Infosys
    assert EntityMapper.matches_entity("Infosys beats earnings guidance in Europe", "INFY.NS") is True
    assert EntityMapper.matches_entity("Salil Parekh on generative AI roadmap", "INFY.NS") is True

    # HDFC Bank
    assert EntityMapper.matches_entity("HDFC Bank net interest income rises 15%", "HDFCBANK.NS") is True

    # Negative matches (unrelated stocks/news)
    assert EntityMapper.matches_entity("Apple releases new iPhone in California", "RELIANCE.NS") is False
    assert EntityMapper.matches_entity("Tesla reduces vehicle prices in China", "TCS.NS") is False
    assert EntityMapper.matches_entity("General weather forecast across Delhi", "INFY.NS") is False


def test_headline_deduplication():
    """Verify deduplication of syndicated news stories across wire publishers."""
    base_ts = "2026-03-25T10:00:00Z"
    articles = [
        NewsArticle(
            headline="Reliance Q3 profit rises 15% on robust retail gains - Reuters",
            publisher="Reuters",
            url="https://reuters.com/rel",
            published_at="2026-03-25T10:00:00Z",
            retrieval_timestamp="2026-03-25T10:30:00Z",
            ticker="RELIANCE.NS",
            entity_name="Reliance Industries",
        ),
        NewsArticle(
            headline="Reliance Q3 profit rises 15% on robust retail gains - Bloomberg",
            publisher="Bloomberg",
            url="https://bloomberg.com/rel",
            published_at="2026-03-25T10:05:00Z",
            retrieval_timestamp="2026-03-25T10:30:00Z",
            ticker="RELIANCE.NS",
            entity_name="Reliance Industries",
        ),
        NewsArticle(
            headline="Reliance Q3 profit rises 15% on robust retail gains | Mint",
            publisher="LiveMint",
            url="https://livemint.com/rel",
            published_at="2026-03-25T10:10:00Z",
            retrieval_timestamp="2026-03-25T10:30:00Z",
            ticker="RELIANCE.NS",
            entity_name="Reliance Industries",
        ),
        NewsArticle(
            headline="Completely different story about Indian petrochemical demand",
            publisher="NDTV",
            url="https://ndtv.com/chem",
            published_at="2026-03-25T11:00:00Z",
            retrieval_timestamp="2026-03-25T11:30:00Z",
            ticker="RELIANCE.NS",
            entity_name="Reliance Industries",
        ),
    ]

    deduped = HeadlineDeduplicator.deduplicate(articles)
    assert len(deduped) == 2, f"Expected 2 unique articles after deduplication, got {len(deduped)}"
    assert deduped[0].publisher == "Reuters", "Earliest syndicated report should be preserved"


def test_timestamp_cutoff_lookahead_prevention():
    """Verify that articles published strictly after cutoff timestamp are omitted."""
    cutoff = "2026-03-25T15:30:00Z"  # End of NSE market session on March 25
    articles = [
        NewsArticle(
            headline="Morning news before market open",
            publisher="Mint",
            url="https://example.com/1",
            published_at="2026-03-25T08:00:00Z",
            retrieval_timestamp="2026-03-25T16:00:00Z",
            ticker="TCS.NS",
            entity_name="TCS",
        ),
        NewsArticle(
            headline="Intraday update during market session",
            publisher="Reuters",
            url="https://example.com/2",
            published_at="2026-03-25T14:00:00Z",
            retrieval_timestamp="2026-03-25T16:00:00Z",
            ticker="TCS.NS",
            entity_name="TCS",
        ),
        NewsArticle(
            headline="After-hours announcement (MUST BE EXCLUDED)",
            publisher="Bloomberg",
            url="https://example.com/3",
            published_at="2026-03-25T17:00:00Z",
            retrieval_timestamp="2026-03-25T17:30:00Z",
            ticker="TCS.NS",
            entity_name="TCS",
        ),
        NewsArticle(
            headline="Next day news (FUTURE LEAKAGE)",
            publisher="ET",
            url="https://example.com/4",
            published_at="2026-03-26T09:00:00Z",
            retrieval_timestamp="2026-03-26T10:00:00Z",
            ticker="TCS.NS",
            entity_name="TCS",
        ),
    ]

    filtered = filter_by_cutoff(articles, cutoff)
    assert len(filtered) == 2, f"Expected exactly 2 articles before cutoff, got {len(filtered)}"
    for a in filtered:
        assert a.published_at <= cutoff


def test_sentiment_classifier_properties():
    """Verify mathematical properties of sentiment probability output."""
    classifier = LoughranMcDonaldClassifier()

    pos_headline = "Company reports record profit growth and dividend surge"
    label, scores = classifier.classify_headline(pos_headline)
    assert label == "positive"
    assert scores["positive"] > scores["negative"]
    assert pytest.approx(sum(scores.values()), abs=1e-3) == 1.0
    assert all(0.0 <= p <= 1.0 for p in scores.values())

    neg_headline = "Firm suffers massive quarterly loss amid regulatory penalty and fraud probe"
    label, scores = classifier.classify_headline(neg_headline)
    assert label == "negative"
    assert scores["negative"] > scores["positive"]
    assert pytest.approx(sum(scores.values()), abs=1e-3) == 1.0
    assert all(0.0 <= p <= 1.0 for p in scores.values())

    neu_headline = "Company schedules board of directors meeting for next Tuesday"
    label, scores = classifier.classify_headline(neu_headline)
    assert label == "neutral"
    assert scores["neutral"] > scores["positive"]
    assert scores["neutral"] > scores["negative"]


def test_sentiment_aggregation_metrics():
    """Verify sentiment aggregation and net polarity calculations."""
    articles = [
        NewsArticle(
            headline="Strong quarterly earnings",
            publisher="ET",
            url="https://example.com/1",
            published_at="2026-03-25T10:00:00Z",
            retrieval_timestamp="2026-03-25T10:00:00Z",
            ticker="INFY.NS",
            entity_name="Infosys",
            sentiment_label="positive",
            sentiment_scores={"positive": 0.8, "negative": 0.1, "neutral": 0.1},
        ),
        NewsArticle(
            headline="Revenue guidance upgraded",
            publisher="Mint",
            url="https://example.com/2",
            published_at="2026-03-25T11:00:00Z",
            retrieval_timestamp="2026-03-25T11:00:00Z",
            ticker="INFY.NS",
            entity_name="Infosys",
            sentiment_label="positive",
            sentiment_scores={"positive": 0.7, "negative": 0.1, "neutral": 0.2},
        ),
    ]

    metrics = aggregate_sentiment_metrics(articles)
    assert metrics["is_valid"] is True
    assert metrics["total_articles"] == 2
    assert metrics["positive_count"] == 2
    assert metrics["negative_count"] == 0
    assert metrics["net_polarity"] > 0.5
    assert "Bullish" in metrics["sentiment_bias"]

    # Empty articles list should return clean defaults
    empty_metrics = aggregate_sentiment_metrics([])
    assert empty_metrics["is_valid"] is False
    assert empty_metrics["total_articles"] == 0
    assert empty_metrics["net_polarity"] == 0.0


def test_news_store_roundtrip(tmp_path):
    """Verify serialization and reload of NewsArticle records."""
    article = NewsArticle(
        headline="HDFC Bank expands digital banking network",
        publisher="Reuters",
        url="https://example.com/hdfc",
        published_at="2026-03-25T12:00:00Z",
        retrieval_timestamp="2026-03-25T12:05:00Z",
        ticker="HDFCBANK.NS",
        entity_name="HDFC Bank",
        sentiment_label="positive",
        sentiment_scores={"positive": 0.65, "negative": 0.10, "neutral": 0.25},
        sentiment_model="Loughran-McDonald:2011",
    )

    file_path = NewsStore.save_articles("HDFCBANK.NS", [article])
    assert file_path.exists()

    loaded = NewsStore.load_articles("HDFCBANK.NS")
    assert len(loaded) >= 1
    assert loaded[0].headline == article.headline
    assert loaded[0].sentiment_label == "positive"
    assert loaded[0].sentiment_scores["positive"] == 0.65

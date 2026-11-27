"""
StockVision AI — Page 6: Financial News Sentiment Intelligence
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.
"""

from __future__ import annotations

from datetime import datetime, timezone
import streamlit as st
import pandas as pd
import numpy as np

import config
from src.data.news_provider import NewsService, NewsArticle
from src.data.news_entities import EntityMapper, HeadlineDeduplicator
from src.data.news_filter import filter_by_cutoff, aggregate_sentiment_metrics, parse_to_utc_datetime
from src.data.news_store import NewsStore
from src.models.sentiment import FinancialSentimentEngine, LoughranMcDonaldClassifier, FinBERTClassifier
from src.utils.ui_helpers import (
    apply_custom_theme,
    render_academic_disclaimer,
    render_sidebar_header_and_footer,
    load_cached_stock_data,
)

st.set_page_config(
    page_title=f"{config.PROJECT_TITLE} — News Intelligence",
    page_icon="📰",
    layout="wide",
)

apply_custom_theme()
render_sidebar_header_and_footer(active_phase="Phase H Complete")

st.title("📰 Financial News Sentiment Intelligence")
st.caption("Entity-filtered news headlines, FinBERT & Loughran-McDonald sentiment classification, and lookahead cutoff enforcement.")

render_academic_disclaimer()

# Inspect Service & Provider Status
news_service = NewsService()
active_prov = news_service.get_active_provider()
inventory = NewsStore.get_inventory()
total_stored_articles = sum(inventory.values())

# --- Header Status Banner ---
if active_prov:
    st.success(
        f"✅ **Active News Provider Authenticated:** `{active_prov.name}`  \n"
        f"API credentials detected in environment. Permitted news headlines can be retrieved and scored."
    )
elif total_stored_articles > 0:
    st.info(
        f"📂 **Offline Mode / Stored Historical News Active**  \n"
        f"No live API credentials configured, but **{total_stored_articles}** previously retrieved articles are stored on disk."
    )
else:
    st.warning(
        "⚠️ **News Provider Not Configured**  \n"
        "No external news API credentials (`NEWS_API_KEY` or `FINNHUB_API_KEY`) are configured in `.env`.\n\n"
        "**Academic Integrity Standard:** In accordance with university research governance, "
        "zero synthetic news headlines, fabricated publishers, or simulated sentiment scores are displayed."
    )

st.markdown("---")

# Ticker Selector
selected_ticker = st.selectbox(
    "Select Target Asset",
    options=list(config.DEFAULT_EQUITIES.keys()),
    format_func=lambda s: f"{s} — {config.DEFAULT_EQUITIES[s].name} ({config.DEFAULT_EQUITIES[s].sector})",
)

# Load existing articles from disk
articles = NewsStore.load_articles(selected_ticker)

# Fetch Controls
if active_prov:
    col_f1, col_f2 = st.columns([1, 3])
    with col_f1:
        fetch_btn = st.button("🔄 Fetch Latest Permitted Headlines", use_container_width=True)
    with col_f2:
        st.caption(f"Queries {active_prov.name} API for '{config.DEFAULT_EQUITIES[selected_ticker].name}'.")

    if fetch_btn:
        with st.spinner(f"Retrieving news for {selected_ticker} via {active_prov.name}..."):
            raw_articles = news_service.fetch_articles(selected_ticker, limit=25)
            # Filter by entity
            entity_matched = [
                a for a in raw_articles
                if EntityMapper.matches_entity(a.headline, selected_ticker)
            ]
            # Deduplicate syndicated stories
            deduped = HeadlineDeduplicator.deduplicate(entity_matched)
            # Classify sentiment
            engine = FinancialSentimentEngine()
            scored = engine.classify_articles(deduped)
            # Save to disk
            NewsStore.save_articles(selected_ticker, scored)
            articles = scored
            st.success(f"Retrieved, deduplicated, and classified {len(scored)} articles for {selected_ticker}!")

# If articles exist, display the full sentiment studio
if articles:
    st.markdown("### 🔍 Sentiment Analysis & Time-Series Cutoff Filter")
    
    # Cutoff Filter Control (to strictly prevent look-ahead leakage)
    stock_df = load_cached_stock_data(selected_ticker)
    default_cutoff = stock_df["Date"].max().date() if stock_df is not None and not stock_df.empty else datetime.now(timezone.utc).date()

    c_cut1, c_cut2, c_cut3 = st.columns([2, 2, 2])
    with c_cut1:
        cutoff_date = st.date_input(
            "Forecast Cutoff Date",
            value=default_cutoff,
            help="Articles published after this date are strictly excluded to prevent look-ahead bias.",
        )
    with c_cut2:
        selected_model = st.selectbox(
            "Sentiment Classifier Engine",
            options=["Loughran-McDonald (2011 Academic Lexicon)", "FinBERT Transformer (ProsusAI/finbert)"],
            index=0,
        )
    with c_cut3:
        st.metric("Total Ingested Articles", len(articles))

    # Apply cutoff filter
    filtered_articles = filter_by_cutoff(articles, cutoff_date.strftime("%Y-%m-%d 23:59:59"))

    # Reclassify if requested
    if "FinBERT" in selected_model:
        engine = FinancialSentimentEngine(prefer_finbert=True)
    else:
        engine = FinancialSentimentEngine(prefer_finbert=False)

    scored_articles = engine.classify_articles(filtered_articles)
    metrics = aggregate_sentiment_metrics(scored_articles)

    st.markdown("---")

    # KPI Metrics
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered News Count", f"{metrics['total_articles']} articles", delta=f"{len(articles) - len(filtered_articles)} excluded (future)")
    k2.metric("Net Sentiment Polarity", f"{metrics['net_polarity']:+.2f}", delta=metrics["sentiment_bias"])
    k3.metric("Positive vs Negative", f"{metrics['positive_count']} Pos / {metrics['negative_count']} Neg", delta=f"{metrics['neutral_count']} Neutral", delta_color="off")
    k4.metric("Active Model", engine.classifier.model_name.split(":")[0])

    st.markdown("---")

    # Score Distribution Progress
    st.markdown("#### Sentiment Probability Distribution")
    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        st.markdown(f"**Positive Sentiment:** `{metrics['mean_positive'] * 100:.1f}%`")
        st.progress(metrics["mean_positive"])
    with s_col2:
        st.markdown(f"**Neutral Sentiment:** `{metrics['mean_neutral'] * 100:.1f}%`")
        st.progress(metrics["mean_neutral"])
    with s_col3:
        st.markdown(f"**Negative Sentiment:** `{metrics['mean_negative'] * 100:.1f}%`")
        st.progress(metrics["mean_negative"])

    st.markdown("---")

    # Article Feed Table
    st.markdown(f"#### Verified News Headlines for `{selected_ticker}` ({len(scored_articles)} records)")
    
    table_rows = []
    for a in scored_articles:
        dt_str = a.published_at[:19].replace("T", " ") if a.published_at else "—"
        p_score = a.sentiment_scores.get("positive", 0.0) if a.sentiment_scores else 0.0
        n_score = a.sentiment_scores.get("negative", 0.0) if a.sentiment_scores else 0.0
        u_score = a.sentiment_scores.get("neutral", 0.0) if a.sentiment_scores else 0.0
        
        lbl = a.sentiment_label or "neutral"
        badge = "🟢 Pos" if lbl == "positive" else ("🔴 Neg" if lbl == "negative" else "⚪ Neu")

        table_rows.append({
            "Published UTC": dt_str,
            "Headline": a.headline,
            "Source": a.publisher,
            "Sentiment": badge,
            "Scores (Pos / Neu / Neg)": f"{p_score:.2f} / {u_score:.2f} / {n_score:.2f}",
            "URL": a.url,
        })

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

else:
    # Detailed Guidance & Academic Architecture Overview when unconfigured
    st.markdown("### 📋 Configuration Instructions & Model Documentation")
    
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.markdown(
            "#### How to Configure Live News Ingestion\n"
            "1. Obtain a free API key from an authorized financial news provider:\n"
            "   - **NewsAPI:** [https://newsapi.org/](https://newsapi.org/)\n"
            "   - **Finnhub:** [https://finnhub.io/](https://finnhub.io/)\n"
            "2. Open your local `.env` file in the project root directory.\n"
            "3. Insert your API key:\n"
            "   ```env\n"
            "   NEWS_API_KEY=your_actual_newsapi_key\n"
            "   # OR\n"
            "   FINNHUB_API_KEY=your_actual_finnhub_key\n"
            "   ```\n"
            "4. Rerun this page to activate real financial news retrieval."
        )
    with g_col2:
        st.markdown(
            "#### Model Cards & Governance Safeguards\n"
            "• **ProsusAI/FinBERT:**  \n"
            "  - Pretrained on Financial PhraseBank with Apache 2.0 open-source license.  \n"
            "  - Generates 3-class probability distributions: positive, negative, neutral.  \n"
            "  - **Limitation:** English financial text only. Does not interpret vernacular Indian languages.  \n"
            "• **Loughran-McDonald (2011) Academic Lexicon:**  \n"
            "  - Gold standard domain-specific financial sentiment dictionary published in *The Journal of Finance*.  \n"
            "  - Eliminates general-lexicon false positives (e.g. 'cost', 'tax', 'liability').  \n"
            "• **Lookahead Bias Protection:**  \n"
            "  - Any news published strictly on or after the target forecast session is excluded from feature aggregation."
        )

st.markdown("---")

# Faculty Viva & Methodology Notes
with st.expander("📚 Academic Viva Reference: Financial News Sentiment & Time-Series Integration"):
    st.markdown(r"""
    ### Theoretical Foundations & Risk Disclaimers
    1. **Why General NLP Models (VADER, TextBlob) Fail on Finance:**
       - General sentiment dictionaries classify words like *"liability"*, *"cost"*, *"tax"*, or *"crude"* as inherently negative, and *"share"* or *"board"* as positive.
       - Financial models like **FinBERT** and **Loughran-McDonald (2011)** are calibrated specifically on financial reporting semantics.
    2. **Lookahead Protection in NLP Features:**
       - A major source of data leakage in academic literature occurs when news published *during* or *after* market hours is mistakenly aligned with that day's closing price.
       - StockVision AI strictly enforces $t_{publication} < t_{session\_cutoff}$.
    3. **Academic Non-Recommendation Disclaimer:**
       - Sentiment indicates linguistic tone in reporting, not guaranteed price direction. High sentiment often coincides with market peaks (overbought conditions), while negative sentiment frequently marks panic bottoms.
       - News sentiment is an educational analytical tool, not investment advice.
    """)

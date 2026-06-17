"""
News-Driven Entry Signals
==========================
Produces a news_boost multiplier (1.0-1.5) that can amplify
Donchian position sizing when positive news aligns with entry.

Design:
  - Fetches cached news sentiment from data/futu/news/ if available
  - Maps sentiment score (0-100) to a boost factor
  - Returns 1.0 (no boost) by default when no news data exists
  - Integrates with pipeline via _run_donchian_backtest news_boost param

Usage:
    from engine.news_signals import get_news_boost
    boost = get_news_boost("0700.HK")  # returns 1.0-1.5
"""
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NEWS_DIR = PROJECT_ROOT / "data" / "futu" / "news"


def get_news_boost(
    ticker: str,
    lookback_days: int = 7,
    min_score: float = 65.0,
) -> float:
    """
    Calculate news-driven position sizing boost (1.0-1.5).

    Args:
        ticker: Stock ticker e.g. "0700.HK"
        lookback_days: Look back N days for news
        min_score: Minimum sentiment score to activate boost

    Returns:
        float: 1.0 = no boost, up to 1.5 = max boost
    """
    # Find most recent news cache file
    news_files = sorted(NEWS_DIR.glob("news_stream_*.json"))
    if not news_files:
        return 1.0  # no news data available

    latest = news_files[-1]
    cutoff = datetime.now() - timedelta(days=lookback_days)

    try:
        with open(latest) as f:
            raw = json.load(f)
    except (json.JSONDecodeError, IOError):
        return 1.0

    # Extract items — handle both list and dict wrappers
    items = raw if isinstance(raw, list) else raw.get("items", raw.get("data", []))

    # Filter to relevant ticker and recent
    ticker_short = ticker.replace(".HK", "")
    relevant = []
    for item in items:
        ts_str = item.get("time", item.get("timestamp", item.get("date", "")))
        content = (item.get("title", "") + " " + item.get("summary", "")).lower()
        tags = " ".join(item.get("tags", []))
        search_text = content + " " + tags

        # Check if this news item relates to our ticker
        if ticker_short not in search_text and ticker not in search_text:
            continue

        # Parse timestamp
        try:
            ts = pd.to_datetime(ts_str)
            if ts < pd.Timestamp(cutoff):
                continue
        except (ValueError, TypeError):
            continue

        relevant.append(item)

    if not relevant:
        return 1.0

    # Score sentiment from available fields
    total_score = 0.0
    count = 0
    for item in relevant:
        sentiment = item.get("sentiment", item.get("score", None))
        if sentiment is not None:
            try:
                total_score += float(sentiment)
                count += 1
            except (ValueError, TypeError):
                pass

    if count == 0:
        # Fallback: if no explicit sentiment, use positive/negative ratio
        pos = sum(1 for i in relevant if "positive" in str(i.get("sentiment_label", "")).lower())
        neg = sum(1 for i in relevant if "negative" in str(i.get("sentiment_label", "")).lower())
        if pos + neg > 0:
            avg_score = pos / (pos + neg) * 100
        else:
            return 1.0
    else:
        avg_score = total_score / count

    # Map score to boost
    if avg_score >= min_score:
        # 65-100 -> boost 1.2-1.5
        boost = 1.0 + (avg_score - min_score) / (100 - min_score) * 0.5
        return round(min(1.5, boost), 2)

    return 1.0


def get_news_summary(ticker: str, lookback_days: int = 7) -> dict:
    """Get a summary of recent news for a ticker.

    Returns dict with counts, avg sentiment, and boost factor.
    """
    news_files = sorted(NEWS_DIR.glob("news_stream_*.json"))
    if not news_files:
        return {"n_articles": 0, "avg_sentiment": 50.0, "boost": 1.0}

    latest = news_files[-1]
    cutoff = datetime.now() - timedelta(days=lookback_days)
    ticker_short = ticker.replace(".HK", "")

    try:
        with open(latest) as f:
            raw = json.load(f)
    except (json.JSONDecodeError, IOError):
        return {"n_articles": 0, "avg_sentiment": 50.0, "boost": 1.0}

    items = raw if isinstance(raw, list) else raw.get("items", raw.get("data", []))
    relevant = []
    for item in items:
        ts_str = item.get("time", item.get("timestamp", item.get("date", "")))
        content = (item.get("title", "") + " " + item.get("summary", "")).lower()
        tags = " ".join(item.get("tags", []))
        if ticker_short not in content + tags and ticker not in content + tags:
            continue
        try:
            ts = pd.to_datetime(ts_str)
            if ts < pd.Timestamp(cutoff):
                continue
        except (ValueError, TypeError):
            continue
        relevant.append(item)

    if not relevant:
        return {"n_articles": 0, "avg_sentiment": 50.0, "boost": 1.0}

    sentiments = []
    for item in relevant:
        s = item.get("sentiment", item.get("score", None))
        if s is not None:
            try:
                sentiments.append(float(s))
            except (ValueError, TypeError):
                pass

    avg_s = sum(sentiments) / len(sentiments) if sentiments else 50.0
    boost = get_news_boost(ticker, lookback_days)

    return {
        "n_articles": len(relevant),
        "avg_sentiment": round(avg_s, 1),
        "boost": boost,
    }

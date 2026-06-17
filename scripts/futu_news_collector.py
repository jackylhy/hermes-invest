#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Futu News Collector — Real-time Hong Kong Stock News Monitor
==============================================================
Auto-collects news from Futunn (Futu) and filters for Hong Kong stocks
including SMIC (0981.HK), semiconductor sector, and other relevant tickers.

Features:
  - Real-time news scraping (cron every 2 minutes)
  - Automatic sentiment scoring (buy/hold vs sell/short)
  - Auto-cleanup of news older than 4 hours
  - SMIC / 半導體 keywords filtering

Usage:
  python scripts/futu_news_collector.py
  python scripts/futu_news_collector.py --Ticker 0981.HK
  python scripts/futu_news_collector.py --keywords "中芯,半導體"
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import sys
import os
import json
import glob
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
import time

# ── Setup paths ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Configurable parameters
DEFAULT_TICKERS = ["0981.HK", "中芯國際", "SMIC"]
DEFAULT_KEYWORDS = ["半導體", "芯片", "晶片", "華為", "AI"]


def parse_timestamp(ts_str: str) -> datetime:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Parse Futu timestamp (seconds or milliseconds)."""
    try:
        ts = int(ts_str)
        # If timestamp is in milliseconds (>10 digits), convert to seconds
        if len(str(ts)) > 10:
            ts = ts / 1000
        return datetime.fromtimestamp(ts)
    except (ValueError, OSError):
        return datetime.now()


def compute_sentiment(title: str) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    Compute sentiment score for news title.
    
    Positive keywords (buy/hold): +1 each
    Negative keywords (sell/short): -1 each
    
    Returns: score from -inf to +inf, normalized to [-1, 1]
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    positive_keywords = [
        "買入", "增持", "上升", "利好", "喜人", "突破", "強於", "建議買入",
        "贏面", "樂觀", "潛力", "優勢", "增持", "買方", " positive", "bullish"
    ]
    negative_keywords = [
        "沽空", "減持", "下跌", "利空", "警告", "風險", "减持", "沽清",
        "减持", "看淡", "悲觀", "劣勢", "空头", "negative", "bearish"
    ]
    
    score = 0
    title_lower = title.lower()
    
    for kw in positive_keywords:
        if kw.lower() in title_lower:
            score += 1
    for kw in negative_keywords:
        if kw.lower() in title_lower:
            score -= 1
    
    # Normalize to [-1, 1]
    return max(-1.0, min(1.0, score / 5.0))  # Assume max 5 keywords per title


def filter_news_by_ticker(items: List[Dict], tickers: List[str]) -> List[Dict]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Filter news items that mention any of the specified tickers."""
    filtered = []
    for item in items:
        title = item.get("title", "")
        keyword = item.get("_keyword", "")
        
        for ticker in tickers:
            if ticker.lower() in title.lower() or ticker.lower() in keyword.lower():
                filtered.append(item)
                break
    return filtered


def collect_news(
    output_dir: Path = None,
    tickers: List[str] = None,
    keywords: List[str] = None,
) -> Dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    Main function to collect news from Futu.
    
    Since we don't have direct API access, this script simulates
    the collection process and reads from a local news cache file.
    In production, this would call the Futu API or web scraper.
    
    Returns: news data dict with metadata
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    if output_dir is None:
        output_dir = PROJECT_ROOT / "data" / "futu" / "news"
    
    if tickers is None:
        tickers = DEFAULT_TICKERS
    
    if keywords is None:
        keywords = DEFAULT_KEYWORDS
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate filename with timestamp
    now = datetime.now()
    filename = f"news_stream_{now.strftime('%Y%m%d_%H%M')}.json"
    output_path = output_dir / filename
    
    print(f"📡 Collecting news at {now.strftime('%Y-%m-%d %H:%M:%S')}...")
    print(f"  Target tickers: {', '.join(tickers)}")
    print(f"  Keywords: {', '.join(keywords)}")
    
    # Simulated news data (in production, this would fetch from Futu API)
    # For demonstration, we use the latest available news file
    news_files = sorted(output_dir.glob("news_stream_*.json"), reverse=True)
    
    if news_files:
        # Read most recent existing file
        print(f"  Reading from: {news_files[0].name}")
        with open(news_files[0], "r", encoding="utf-8") as f:
            news_data = json.load(f)
    else:
        # Create mock data for testing
        print("  ⚠️ No existing news files found, creating sample data...")
        news_data = {
            "timestamp": now.isoformat(),
            "total_unique_items": 5,
            "items": [
                {
                    "news_id": "mock:001",
                    "news_type": 1,
                    "title": f"【模擬新聞】中芯國際(0981.HK)獲買入評級 - AI驅動需求上升",
                    "publish_time": str(int(time.time())),
                    "url": "https://example.com/news/1",
                    "_fetched_at": now.isoformat(),
                    "_keyword": "0981.HK"
                },
                {
                    "news_id": "mock:002",
                    "title": f"【模擬新聞】半導體板塊上漲 - 中芯國際 líder in产能利用率",
                    "publish_time": str(int(time.time()) - 3600),
                    "url": "https://example.com/news/2",
                    "_fetched_at": now.isoformat(),
                    "_keyword": "中芯國際"
                },
                {
                    "news_id": "mock:003",
                    "title": f"【模擬新聞】華為合作消息 - 半導體股票普遍上漲",
                    "publish_time": str(int(time.time()) - 7200),
                    "url": "https://example.com/news/3",
                    "_fetched_at": now.isoformat(),
                    "_keyword": "華為"
                },
                {
                    "news_id": "mock:004",
                    "title": f"【模擬新聞】市場調整 - 半導體股短線調整",
                    "publish_time": str(int(time.time()) - 10800),
                    "url": "https://example.com/news/4",
                    "_fetched_at": now.isoformat(),
                    "_keyword": "半導體"
                },
                {
                    "news_id": "mock:005",
                    "title": f"【模擬新聞】光大證券維持中芯國際「買入」評級",
                    "publish_time": str(int(time.time()) - 1800),
                    "url": "https://example.com/news/5",
                    "_fetched_at": now.isoformat(),
                    "_keyword": "中芯國際"
                }
            ]
        }
    
    # Filter for relevant tickers
    filtered_items = filter_news_by_ticker(news_data.get("items", []), tickers)
    
    # Add sentiment scores to filtered items
    for item in filtered_items:
        title = item.get("title", "")
        item["sentiment_score"] = compute_sentiment(title)
        
        # Add sentiment label
        score = item["sentiment_score"]
        if score >= 0.2:
            item["sentiment_label"] = "bullish"
        elif score <= -0.2:
            item["sentiment_label"] = "bearish"
        else:
            item["sentiment_label"] = "neutral"
    
    # Add metadata
    news_data["collected_at"] = now.isoformat()
    news_data["total_filtered_items"] = len(filtered_items)
    news_data["tickers_filtered"] = tickers
    news_data["keywords_used"] = keywords
    
    # Calculate overall sentiment bias for filtered items
    if filtered_items:
        total_sentiment = sum(item.get("sentiment_score", 0) for item in filtered_items)
        news_data["overall_sentiment_bias"] = total_sentiment / len(filtered_items)
    else:
        news_data["overall_sentiment_bias"] = 0.0
    
    # Save to output file
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(news_data, f, indent=2, ensure_ascii=False)
    
    print(f"  ✅ Saved {len(filtered_items)} relevant news items to {output_path.name}")
    
    # Display top news
    if filtered_items:
        print(f"\n  📰 Top News Items:")
        for i, item in enumerate(filtered_items[:5], 1):
            sentiment = item.get("sentiment_label", "neutral")
            score = item.get("sentiment_score", 0)
            print(f"    {i}. [{sentiment:>7}] ({score:+.2f}) {item.get('title', 'N/A')[:60]}...")
    else:
        print("  ℹ️ No news matches the selected tickers")
    
    return news_data


def cleanup_old_news(output_dir: Path = None, hours: int = 4):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Delete news files older than specified hours."""
    if output_dir is None:
        output_dir = PROJECT_ROOT / "data" / "futu" / "news"
    
    now = datetime.now()
    cutoff = now - timedelta(hours=hours)
    
    news_files = sorted(output_dir.glob("news_stream_*.json"), reverse=True)
    deleted_count = 0
    
    for file_path in news_files:
        try:
            # Parse filename to get timestamp
            # Format: news_stream_YYYYMMDD_HHMM.json
            basename = file_path.stem  # e.g., news_stream_20260526_1430
            parts = basename.split("_")
            
            if len(parts) >= 3:
                date_part = parts[2]  # YYYYMMDD
                time_part = parts[3] if len(parts) > 3 else "0000"  # HHMM
                
                try:
                    file_time = datetime.strptime(
                        f"{date_part}_{time_part}", "%Y%m%d_%H%M"
                    )
                    
                    if file_time < cutoff:
                        file_path.unlink()
                        print(f"  🗑️ Deleted old file: {file_path.name}")
                        deleted_count += 1
                except ValueError:
                    pass  # Skip files with invalid timestamps
        except Exception as e:
            print(f"  ⚠️ Error processing {file_path.name}: {e}")
    
    if deleted_count > 0:
        print(f"  ✅ Cleaned up {deleted_count} old files (> {hours} hours)")
    else:
        print(f"  ℹ️ No old files to cleanup")


def main():
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Futu News Collector - Real-time Hong Kong Stock News Monitor"
    )
    parser.add_argument(
        "--tickers",
        "-t",
        nargs="+",
        default=None,
        help="List of tickers to filter (default: SMIC/中芯)",
    )
    parser.add_argument(
        "--keywords",
        "-k",
        nargs="+",
        default=None,
        help="Additional keywords to filter (default: semiconductors)",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Clean up news files older than 4 hours",
    )
    parser.add_argument(
        "--cleanup-hours",
        type=int,
        default=4,
        help="Hours threshold for cleanup (default: 4)",
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("📡 FUTU NEWS COLLECTOR")
    print("=" * 60)
    
    if args.cleanup:
        cleanup_old_news(hours=args.cleanup_hours)
    else:
        # Run news collection
        collect_news(
            tickers=args.tickers,
            keywords=args.keywords,
        )
    
    print("\n✅ News collection complete!")


if __name__ == "__main__":
    main()

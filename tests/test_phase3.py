#!/usr/bin/env python3
"""
Phase 3 驗證測試 — LLM client、Cache、Sentiment 整合
執行: python -m pytest tests/test_phase3.py -v
"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest


# ═══════════════════════════════════════════════════════════════
# Test 1: utils/llm_client.py
# ═══════════════════════════════════════════════════════════════

def test_llm_client_import():
    """utils.llm_client 可以正常 import"""
    from utils.llm_client import LLMClient, get_llm_client
    assert LLMClient is not None
    assert get_llm_client is not None


def test_llm_client_init():
    """LLMClient 可以正常初始化"""
    from utils.llm_client import LLMClient
    client = LLMClient(base_url="http://127.0.0.1:1234/v1")
    assert client.base_url == "http://127.0.0.1:1234/v1"
    assert client.timeout == 60
    assert client.max_retries == 3


def test_llm_client_connect_refused():
    """連線失敗回傳 None（唔 crash）"""
    from utils.llm_client import LLMClient
    # 用一個無人 listen 嘅 port
    client = LLMClient(base_url="http://127.0.0.1:19999/v1", timeout=1, max_retries=0)
    result = client.chat(system_prompt="test", user_prompt="hello")
    assert result is None  # 連線失敗應回傳 None


# ═══════════════════════════════════════════════════════════════
# Test 2: utils/cache.py
# ═══════════════════════════════════════════════════════════════

def test_cache_import():
    """utils.cache 可以正常 import"""
    from utils.cache import DataCache
    assert DataCache is not None


def test_cache_set_get():
    """DataCache set/get 正常運作"""
    from utils.cache import DataCache
    cache = DataCache(namespace="test_phase3", ttl_hours=1)
    cache.clear()  # 確保乾淨

    cache.set("key1", {"value": 42})
    assert cache.get("key1") == {"value": 42}

    cache.clear()


def test_cache_get_missing():
    """唔存在嘅 key 回傳 None"""
    from utils.cache import DataCache
    cache = DataCache(namespace="test_phase3", ttl_hours=1)
    assert cache.get("nonexistent") is None


def test_cache_expiry():
    """過期嘅 cache entry 回傳 None"""
    from utils.cache import DataCache
    cache = DataCache(namespace="test_phase3_expiry", ttl_hours=0)  # 0 hours = expired immediately
    cache.set("exp", "data")
    assert cache.get("exp") != "data"  # 應該 expired

    cache.clear()


def test_cache_clear():
    """clear() 清空所有 key"""
    from utils.cache import DataCache
    cache = DataCache(namespace="test_phase3_clear", ttl_hours=1)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.clear()
    assert cache.get("a") is None
    assert cache.get("b") is None


# ═══════════════════════════════════════════════════════════════
# Test 3: backward compatibility
# ═══════════════════════════════════════════════════════════════

def test_causal_extractor_still_importable():
    """causal_extractor.py 仍然可以正常 import（不改動業務邏輯）"""
    from engine.causal_extractor import CausalExtractor
    assert CausalExtractor is not None


def test_sentiment_analysis_still_importable():
    """analysis/sentiment.py 仍然可以正常 import"""
    # Import directly from the module file (analysis/sentiment.py)
    # rather than the package (analysis/sentiment/)
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "analysis.sentiment_mod",
        __file__.rsplit("/", 1)[0] + "/../analysis/sentiment.py"
    )
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    SentimentAnalyzer = _mod.SentimentAnalyzer
    DailySentimentDigest = _mod.DailySentimentDigest
    run_analysis = _mod.run_analysis
    assert SentimentAnalyzer is not None
    assert DailySentimentDigest is not None
    assert run_analysis is not None


def test_old_sentiment_scorer_importable():
    """analysis/sentiment/scorer.py 仍然可以 import（deprecated 但唔刪）"""
    from analysis.sentiment.scorer import SentimentScorer, calculate_sentiment_score
    assert SentimentScorer is not None


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))

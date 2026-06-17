#!/usr/bin/env python3
"""
Phase 1 Quick Wins 驗證測試
執行: python -m pytest tests/test_phase1_quickwins.py -v
"""
import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ═══════════════════════════════════════════════════════════════
# Test 1: __init__.py 匯出測試
# ═══════════════════════════════════════════════════════════════
def test_engine_init_exports():
    """engine/__init__.py 應匯出主要類別"""
    from engine import (
        SignalFusionEngine,
        CausalExtractor,
        DataCollector,
        PredictionTracker,
        StrategyAdjuster,
        FusedSignal,
    )
    assert SignalFusionEngine is not None
    assert CausalExtractor is not None


def test_core_init_exports():
    """core/__init__.py 應匯出核心類別"""
    from core import (
        CombinedBacktester,
        OptionBacktester,
        Backtester,
        RiskManager,
    )
    assert CombinedBacktester is not None


def test_risk_init_exports():
    """risk/__init__.py 應匯出風險類別"""
    from risk import RiskGuard, ValueAtRisk, SlippageEstimator
    assert RiskGuard is not None


def test_portfolio_init_exports():
    """portfolio/__init__.py 應匯出組合類別"""
    from portfolio import PortfolioOptimizer, OptionHedger
    assert PortfolioOptimizer is not None


# ═══════════════════════════════════════════════════════════════
# Test 2: 共用 HTTP Client 測試
# ═══════════════════════════════════════════════════════════════
def test_http_client_import():
    """utils.http_client 可以正常 import"""
    from utils.http_client import HermesHttpClient, get_http_client
    client = get_http_client()
    assert client is not None
    assert client.timeout == 30
    assert client.max_retries == 2


def test_http_client_get_sync():
    """同步 GET 請求正常運作（連接可達的測試 endpoint）"""
    from utils.http_client import get_http_client
    client = get_http_client()
    # 用 jsonplaceholder 做測試（快速、可靠）
    status, data = client.get("https://jsonplaceholder.typicode.com/todos/1")
    assert status == 200
    assert data is not None
    assert data.get("id") == 1


def test_http_client_post_sync():
    """同步 POST 請求正常運作"""
    from utils.http_client import get_http_client
    client = get_http_client()
    status, data = client.post(
        "https://jsonplaceholder.typicode.com/posts",
        json={"title": "test", "body": "test", "userId": 1},
    )
    assert status == 201
    assert data is not None


def test_http_client_timeout():
    """超時會被優雅捕捉而非 crash"""
    from utils.http_client import get_http_client
    client = get_http_client(timeout=0.001, max_retries=0)
    status, data = client.get("https://httpstat.us/200?sleep=1000")
    assert status == -1  # timeout 回傳 -1
    assert "timeout" in (data or "").lower() or "timeout" in str(data or "")


def test_http_client_retry():
    """5xx 錯誤會自動 retry 然後回傳錯誤"""
    from utils.http_client import get_http_client
    client = get_http_client(max_retries=1, timeout=5)
    # 回傳 502 的 endpoint 測試 retry behavior
    # httpstat.us disconnects 而非回傳 5xx, 改用期待 client 優雅處理
    status, data = client.get("https://httpbin.org/status/502")
    # 應該回傳 502 (唔應該係 -1)
    assert status == 502


# ═══════════════════════════════════════════════════════════════
# Test 3: Backward Compatibility（舊 import 路徑仍可用）
# ═══════════════════════════════════════════════════════════════
def test_backward_compat_engine():
    """舊的 import 路徑 engine.causal_extractor 仍可用"""
    from engine.causal_extractor import CausalExtractor as CE1
    from engine import CausalExtractor as CE2
    assert CE1 is CE2  # 應該是同一個類別


def test_backward_compat_core():
    """舊的 import 路徑 core.backtester_combined 仍可用"""
    from core.backtester_combined import CombinedBacktester as CB1
    from core import CombinedBacktester as CB2
    assert CB1 is CB2


def test_backward_compat_risk():
    """舊的 import 路徑 risk.risk_guard 仍可用"""
    from risk.risk_guard import RiskGuard as RG1
    from risk import RiskGuard as RG2
    assert RG1 is RG2


# ═══════════════════════════════════════════════════════════════
# Test 4: .gitignore 測試
# ═══════════════════════════════════════════════════════════════
def test_gitignore_exists():
    """專案應有 .gitignore"""
    gitignore = PROJECT_ROOT / ".gitignore"
    assert gitignore.exists(), ".gitignore 不存在"


def test_gitignore_contains_pycache():
    """.gitignore 應包含 __pycache__"""
    content = (PROJECT_ROOT / ".gitignore").read_text()
    assert "__pycache__" in content


def test_gitignore_contains_data():
    """.gitignore 應包含 data/"""
    content = (PROJECT_ROOT / ".gitignore").read_text()
    assert "data/" in content or "/data" in content


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))

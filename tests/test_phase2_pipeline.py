#!/usr/bin/env python3
"""
Phase 2 Pipeline 驗證測試
執行: python -m pytest tests/test_phase2_pipeline.py -v
"""
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ═══════════════════════════════════════════════════════════════
# Test 1: utils/backtest.py 匯出測試
# ═══════════════════════════════════════════════════════════════
def test_backtest_utils_import():
    """utils.backtest 可以正常 import 所有函數"""
    from utils.backtest import (
        load_data,
        calc_sharpe,
        calc_max_dd,
        calc_volatility,
        black_scholes,
        donchian_signals,
    )
    assert load_data is not None
    assert calc_sharpe is not None
    assert calc_max_dd is not None
    assert calc_volatility is not None
    assert black_scholes is not None
    assert donchian_signals is not None


def test_calc_sharpe():
    """calc_sharpe 正確計算 Sharpe ratio"""
    from utils.backtest import calc_sharpe
    import numpy as np

    # 模擬穩定正回報的 equity curve
    equity = [100000, 101000, 102000, 103000, 104000, 105000]
    sharpe = calc_sharpe(equity)
    assert sharpe > 0
    assert isinstance(sharpe, float)


def test_calc_max_dd():
    """calc_max_dd 正確計算最大回撤"""
    from utils.backtest import calc_max_dd

    # 先升後跌：100→120→80
    equity = [100, 120, 80, 90, 110]
    mdd = calc_max_dd(equity)
    assert mdd > 0  # 有回撤
    assert mdd < 100  # 唔會超過 100%


def test_calc_volatility():
    """calc_volatility 正確計算年化波動率"""
    from utils.backtest import calc_volatility
    import numpy as np

    prices = np.array([100, 102, 101, 103, 105])
    vol = calc_volatility(prices)
    assert vol > 0
    assert isinstance(vol, float)


def test_black_scholes_call():
    """Black-Scholes CALL 定價合理"""
    from utils.backtest import black_scholes

    # ATM call, 30天, 20% vol
    price = black_scholes(S=100, K=100, T=30/365, r=0.05, sigma=0.20, option_type="CALL")
    assert price > 0
    assert price < 100  # 不可能超過標的價


def test_black_scholes_put():
    """Black-Scholes PUT 定價合理"""
    from utils.backtest import black_scholes

    price = black_scholes(S=100, K=100, T=30/365, r=0.05, sigma=0.20, option_type="PUT")
    assert price > 0
    assert price < 100


def test_donchian_signals():
    """donchian_signals 正確生成 entry/exit 信號"""
    from utils.backtest import donchian_signals
    import pandas as pd
    import numpy as np

    df = pd.DataFrame({
        "High": np.random.rand(100) * 10 + 90,
        "Low": np.random.rand(100) * 10 + 80,
        "Close": np.random.rand(100) * 10 + 85,
    })
    entry, exit_sig, _, _ = donchian_signals(df, lookback=20, exit_lookback=10)

    assert len(entry) == len(df)
    assert len(exit_sig) == len(df)
    # 前 N 個值應該係 0（rolling window 未滿）
    assert entry.iloc[:5].sum() == 0


# ═══════════════════════════════════════════════════════════════
# Test 2: config/backtest.yaml 載入測試
# ═══════════════════════════════════════════════════════════════
def test_backtest_config_exists():
    """config/backtest.yaml 存在"""
    config_path = PROJECT_ROOT / "config" / "backtest.yaml"
    assert config_path.exists(), "config/backtest.yaml 不存在"


def test_backtest_config_loads():
    """config/backtest.yaml 可以正常解析"""
    import yaml
    config_path = PROJECT_ROOT / "config" / "backtest.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    assert config is not None
    assert "tickers" in config
    assert "default_donchian" in config
    assert "strategies" in config
    assert len(config["tickers"]) > 0
    assert "0700.HK" in config["strategies"]


# ═══════════════════════════════════════════════════════════════
# Test 3: pipeline.py 匯出測試
# ═══════════════════════════════════════════════════════════════
def test_pipeline_import():
    """pipeline.py 可以正常 import"""
    from pipeline import (
        Pipeline,
        run_pipeline,
    )
    assert Pipeline is not None
    assert run_pipeline is not None


def test_pipeline_init():
    """Pipeline 可以初始化"""
    from pipeline import Pipeline

    p = Pipeline()
    assert p is not None
    assert hasattr(p, "run")
    assert hasattr(p, "steps")


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))

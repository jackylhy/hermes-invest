#!/usr/bin/env python3
"""Test core/backtester_combined.py — CombinedBacktester"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest


def _uptrend_prices(n=120):
    """Generate uptrend prices + volume for testing"""
    np.random.seed(42)
    close = 100 + np.cumsum(np.random.randn(n) * 0.3 + 0.1)
    close = np.maximum(close, 50)
    volumes = np.random.randint(500000, 2000000, n)
    return close, volumes


# ═══════════════════════════════════════════════════════════════
# Import & init
# ═══════════════════════════════════════════════════════════════

def test_combined_backtester_import():
    from core.backtester_combined import CombinedBacktester
    assert CombinedBacktester is not None


def test_combined_backtester_init():
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester(initial_capital=100000)
    assert bt.initial_capital == 100000
    assert bt.commission_rate == 0.0013
    assert bt.min_commission == 2.0


# ═══════════════════════════════════════════════════════════════
# Helper methods
# ═══════════════════════════════════════════════════════════════

def test_calculate_commission():
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester()
    # Commission = amount * 0.0013
    commission = bt.calculate_commission(10000)
    assert round(commission, 2) == 13.0


def test_calculate_commission_min():
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester(min_commission=2.0)
    # amount * 0.0013 = 0.13, less than min → min applies
    commission = bt.calculate_commission(100)
    assert commission == 2.0


def test_calculate_real_price_long():
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester(bid_ask_spread=0.002, slippage=0.003)
    price = bt.calculate_real_price(100.0, "long")
    # 100 * (1 + 0.002 + 0.003) = 100.5
    assert round(price, 2) == 100.50


def test_calculate_real_price_short():
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester(bid_ask_spread=0.002, slippage=0.003)
    price = bt.calculate_real_price(100.0, "short")
    # 100 * (1 - 0.002 - 0.003) = 99.5
    assert round(price, 2) == 99.50


def test_calculate_volatility():
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester()
    prices = np.array([100, 101, 102, 101, 103, 104, 105])
    vol = bt.calculate_volatility(prices)
    assert vol > 0
    assert isinstance(vol, float)


def test_calculate_max_drawdown():
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester()
    # Peaked at 110, dropped to 90
    prices = np.array([100, 105, 110, 105, 95, 90, 100])
    dd = bt.calculate_max_drawdown(prices)
    # Max drawdown = (110 - 90) / 110 * 100 ≈ 18.18%
    assert dd > 15
    assert dd < 20


def test_calculate_trend_strength():
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester()
    # Upward sloping prices
    prices = np.array([100 + i * 0.5 for i in range(50)])
    ts = bt.calculate_trend_strength(prices, days=20)
    assert ts > 0  # positive for uptrend


def test_calculate_volume_ma():
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester()
    volumes = np.array([1000000] * 150)
    ma = bt.calculate_volume_ma(volumes, days=150)
    assert ma == 1000000


# ═══════════════════════════════════════════════════════════════
# Strategy execution
# ═══════════════════════════════════════════════════════════════

def test_run_strategy_basic():
    """run_strategy produces a result dict with expected keys"""
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester(initial_capital=100000)
    prices, volumes = _uptrend_prices()
    result = bt.run_strategy("0700.HK", prices, volumes)
    assert result["ticker"] == "0700.HK"
    assert "final_return" in result
    assert "sharpe_ratio" in result
    assert "max_drawdown" in result
    assert "win_rate" in result
    assert "total_trades" in result
    assert "equity_curve" in result
    assert "trades" in result
    assert len(result["equity_curve"]) == len(prices)


def test_run_strategy_returns_reasonable():
    """Uptrend market should produce positive returns (not guaranteed but likely)"""
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester(initial_capital=100000)
    prices, volumes = _uptrend_prices()
    result = bt.run_strategy("0700.HK", prices, volumes)
    # Equity curve should start at initial_capital
    assert result["equity_curve"][0] == 100000
    # Final equity is positive
    assert result["final_return"] > -0.5  # shouldn't lose more than 50%


# ═══════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════

def test_calculate_metrics():
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester()
    equity = [100000, 101000, 102000, 101500, 103000]
    trades = [
        {"type": "BUY", "price": 100, "commission": 0.13},
        {"type": "SELL", "price": 105, "commission": 0.14},
        {"type": "BUY", "price": 103, "commission": 0.13},
        {"type": "SELL", "price": 108, "commission": 0.14},
    ]
    metrics = bt.calculate_metrics(equity, trades)
    assert "sharpe_ratio" in metrics
    assert "max_drawdown" in metrics
    assert "win_rate" in metrics
    assert "total_trades" in metrics
    assert metrics["total_trades"] == 4


# ═══════════════════════════════════════════════════════════════
# Multi-stock
# ═══════════════════════════════════════════════════════════════

def test_run_multiple_stocks():
    from core.backtester_combined import CombinedBacktester
    bt = CombinedBacktester()
    p1, v1 = _uptrend_prices()
    p2, v2 = _uptrend_prices()
    # Add some noise to p2
    p2 = p2 + np.random.randn(len(p2)) * 0.5
    results = bt.run_multiple_stocks(
        tickers=["0700.HK", "3690.HK"],
        prices_dict={"0700.HK": p1, "3690.HK": p2},
        volumes_dict={"0700.HK": v1, "3690.HK": v2},
    )
    assert "0700.HK" in results
    assert "3690.HK" in results
    assert "portfolio" in results
    assert results["portfolio"]["total_trades"] >= 0


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))

#!/usr/bin/env python3
"""Test utils/backtest.py — edge cases (empty DataFrame, missing columns, single row)"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import pytest


# ═══════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════

@pytest.fixture
def valid_df():
    """Valid DataFrame with required columns"""
    np.random.seed(42)
    n = 100
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    return pd.DataFrame({
        "open": close - 0.5,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
        "volume": np.random.randint(1000000, 5000000, n),
    })


# ═══════════════════════════════════════════════════════════════
# load_data — file not found / return type
# ═══════════════════════════════════════════════════════════════

def test_load_data_nonexistent_ticker():
    """load_data with non-existent ticker raises FileNotFoundError"""
    from utils.backtest import load_data
    with pytest.raises(FileNotFoundError):
        load_data("NONEXISTENT_TICKER")


def test_load_data_valid_ticker():
    """load_data with a valid ticker returns a DataFrame with expected columns"""
    from utils.backtest import load_data
    # This tests the real data path — will work if data exists
    try:
        df = load_data("0700.HK")
    except FileNotFoundError:
        pytest.skip("0700.HK data file not found")
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


# ═══════════════════════════════════════════════════════════════
# donchian_signals
# ═══════════════════════════════════════════════════════════════

def test_donchian_signals_empty_df():
    """donchian_signals with empty DataFrame should handle gracefully"""
    from utils.backtest import donchian_signals
    df = pd.DataFrame({"high": [], "low": [], "close": []})
    entry, exit_sig, upper, lower = donchian_signals(df)
    assert isinstance(entry, pd.Series)
    assert len(entry) == 0


def test_donchian_signals_short_data():
    """donchian_signals with very few rows (< lookback period)"""
    from utils.backtest import donchian_signals
    df = pd.DataFrame({
        "high": [101, 102],
        "low": [99, 98],
        "close": [100, 101],
    })
    entry, exit_sig, upper, lower = donchian_signals(df)
    assert len(entry) == 2
    # All False or NaN since not enough data
    assert not entry.any() or entry.isna().all()


def test_donchian_signals_missing_column():
    """donchian_signals should raise KeyError for missing required columns"""
    from utils.backtest import donchian_signals
    df = pd.DataFrame({"open": [100], "close": [101]})
    with pytest.raises(KeyError):
        donchian_signals(df)


# ═══════════════════════════════════════════════════════════════
# calc_atr
# ═══════════════════════════════════════════════════════════════

def test_calc_atr_empty():
    """calc_atr with empty DataFrame"""
    from utils.backtest import calc_atr
    df = pd.DataFrame({"high": [], "low": [], "close": []})
    atr = calc_atr(df)
    assert isinstance(atr, pd.Series)
    assert len(atr) == 0


def test_calc_atr_known_values():
    """calc_atr with known simple data"""
    from utils.backtest import calc_atr
    df = pd.DataFrame({
        "high": [101, 102, 103],
        "low": [99, 98, 97],
        "close": [100, 101, 102],
        "volume": [1000000] * 3,
    })
    atr = calc_atr(df)
    assert len(atr) == 3
    # ATR should be positive when valid
    last_valid = atr.dropna()
    if len(last_valid) > 0:
        assert (last_valid > 0).all()


# ═══════════════════════════════════════════════════════════════
# calc_sharpe, calc_max_dd, calc_annual_return
# ═══════════════════════════════════════════════════════════════

def test_calc_sharpe_empty():
    """calc_sharpe with empty equity curve"""
    from utils.backtest import calc_sharpe
    result = calc_sharpe([])
    assert result == 0


def test_calc_sharpe_constant():
    """calc_sharpe with constant equity curve (no growth) returns 0"""
    from utils.backtest import calc_sharpe
    result = calc_sharpe([100] * 10)
    assert result == 0.0


def test_calc_max_dd_empty():
    """calc_max_dd with empty equity curve"""
    from utils.backtest import calc_max_dd
    result = calc_max_dd([])
    assert result == 0


def test_calc_max_dd_uptrend():
    """calc_max_dd with uptrend-only equity curve = 0 drawdown"""
    from utils.backtest import calc_max_dd
    result = calc_max_dd([100, 101, 102, 103, 104])
    assert result == 0


def test_calc_annual_return_zero():
    """calc_annual_return with single value"""
    from utils.backtest import calc_annual_return
    result = calc_annual_return([100])
    assert result == 0 or result == 0.0


# ═══════════════════════════════════════════════════════════════
# estimate_volatility
# ═══════════════════════════════════════════════════════════════

def test_estimate_volatility_empty():
    """estimate_volatility with empty DataFrame"""
    from utils.backtest import estimate_volatility
    df = pd.DataFrame({"close": []})
    result = estimate_volatility(df)
    assert isinstance(result, pd.Series)
    assert len(result) == 0


def test_estimate_volatility_single_row():
    """estimate_volatility with single row"""
    from utils.backtest import estimate_volatility
    df = pd.DataFrame({"close": [100]})
    result = estimate_volatility(df)
    assert isinstance(result, pd.Series)
    assert len(result) == 1


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))

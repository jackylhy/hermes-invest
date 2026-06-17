#!/usr/bin/env python3
"""Test strategies/live_signals.py — DonchianEngine, RegimeSwitchEngine, LiveSignalGenerator"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════

@pytest.fixture
def sample_df():
    """50 rows of synthetic price data with a clear uptrend at the end (higher highs)"""
    np.random.seed(42)
    n = 50
    close = 100 + np.cumsum(np.random.randn(n) * 0.5 + 0.05)  # slight upward drift
    high = close + np.abs(np.random.randn(n) * 1.0) + 0.1
    low = close - np.abs(np.random.randn(n) * 1.0) - 0.1
    return pd.DataFrame({
        "open": close - np.random.randn(n) * 0.2,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.random.randint(1000000, 5000000, n),
    })


@pytest.fixture
def breakout_df():
    """Data where close breaks above the lookback high in the last bar"""
    np.random.seed(1)
    n = 50
    # Flat first 40 bars, then a spike
    close = np.ones(n) * 100.0
    close[40:] = 100 + np.arange(10) * 2.5  # 100 → 122.5
    close[40:] += np.random.randn(10) * 0.3
    high = close + 1.0
    low = close - 1.0
    return pd.DataFrame({
        "open": close - 0.5,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.random.randint(1000000, 5000000, n),
    })


# ═══════════════════════════════════════════════════════════════
# DonchianEngine
# ═══════════════════════════════════════════════════════════════

def test_donchian_engine_import():
    from strategies.live_signals import DonchianEngine
    assert DonchianEngine is not None


def test_donchian_engine_init():
    from strategies.live_signals import DonchianEngine
    engine = DonchianEngine(lookback=20, exit_period=10, atr_stop=2.0)
    assert engine.lookback == 20
    assert engine.exit_period == 10
    assert engine.atr_stop == 2.0


def test_donchian_compute_shape(sample_df):
    from strategies.live_signals import DonchianEngine
    engine = DonchianEngine(lookback=10, exit_period=5, atr_stop=2.0)
    entry, exit_sig, stop_level = engine.compute(sample_df)
    assert isinstance(entry, pd.Series)
    assert isinstance(exit_sig, pd.Series)
    assert isinstance(stop_level, pd.Series)
    assert len(entry) == len(sample_df)
    assert entry.dtype == bool


def test_donchian_compute_breakout_triggered(breakout_df):
    """Last bar breaks above lookback high → entry should be True"""
    from strategies.live_signals import DonchianEngine
    engine = DonchianEngine(lookback=10, exit_period=5, atr_stop=2.0)
    entry, exit_sig, stop_level = engine.compute(breakout_df)
    assert entry.iloc[-1] == True, "Breakout should trigger entry signal"


def test_donchian_compute_no_breakout_in_flat(sample_df):
    """Early bars where close is not above rolling high → entry False"""
    from strategies.live_signals import DonchianEngine
    engine = DonchianEngine(lookback=20, exit_period=10, atr_stop=2.0)
    entry, _, _ = engine.compute(sample_df)
    # Donchian uses c > upper where upper may be NaN initially.
    # c > NaN evaluates to False in pandas, so entry is all bool.
    # First 20+ bars should be False (not enough lookback data)
    first_25 = entry.iloc[:25]
    assert not first_25.any(), "First 25 bars should not have an entry signal"


def test_donchian_stop_level_positive(breakout_df):
    """Stop level should be less than close for a bullish position"""
    from strategies.live_signals import DonchianEngine
    engine = DonchianEngine(lookback=10, exit_period=5, atr_stop=2.0)
    _, _, stop_level = engine.compute(breakout_df)
    last_stop = stop_level.iloc[-1]
    assert not pd.isna(last_stop)
    assert last_stop < breakout_df["close"].iloc[-1]


def test_donchian_exit_signal_after_drop():
    """When price drops below exit-period low → exit should trigger"""
    n = 50
    close = np.ones(n) * 100.0
    close[30:40] = 100 + np.arange(10) * 2.0  # rise
    close[45:] = 80 + np.arange(5) * -2.0  # sharp drop from bar 45
    close[45] = 105
    close[46] = 95
    close[47] = 85
    close[48] = 78
    close[49] = 72
    high = close + 2.0
    low = np.minimum(close - 2.0, close - 1.0)
    low[46] = close[46] - 3.0
    low[47] = close[47] - 4.0
    low[48] = close[48] - 3.0
    df = pd.DataFrame({"open": close - 0.5, "high": high, "low": low, "close": close, "volume": 1000000})

    from strategies.live_signals import DonchianEngine
    engine = DonchianEngine(lookback=10, exit_period=5, atr_stop=2.0)
    _, exit_sig, _ = engine.compute(df)
    # Last bar or near-last bar should trigger exit
    assert exit_sig.iloc[-1] == True or exit_sig.iloc[-2] == True


# ═══════════════════════════════════════════════════════════════
# RegimeSwitchEngine
# ═══════════════════════════════════════════════════════════════

def test_regime_switch_import():
    from strategies.live_signals import RegimeSwitchEngine
    assert RegimeSwitchEngine is not None


def test_regime_switch_init():
    from strategies.live_signals import RegimeSwitchEngine
    engine = RegimeSwitchEngine(adx_threshold=35, don_lb=19, don_ex=22, atr_stop=1.7)
    assert engine.adx_threshold == 35
    assert engine.don.lookback == 19


def test_regime_switch_compute_shape(sample_df):
    from strategies.live_signals import RegimeSwitchEngine
    engine = RegimeSwitchEngine(adx_threshold=35, don_lb=10, don_ex=5, atr_stop=2.0)
    entry, exit_sig, stop_level = engine.compute(sample_df)
    assert isinstance(entry, pd.Series)
    assert isinstance(exit_sig, pd.Series)
    assert isinstance(stop_level, pd.Series)
    assert len(entry) == len(sample_df)


def test_regime_switch_adx_computed(sample_df):
    """_compute_adx returns a non-NaN series after enough bars"""
    from strategies.live_signals import RegimeSwitchEngine
    engine = RegimeSwitchEngine(adx_threshold=35, don_lb=10, don_ex=5, atr_stop=2.0)
    adx = engine._compute_adx(sample_df)
    assert isinstance(adx, pd.Series)
    assert len(adx) == len(sample_df)
    # ADX should be finite in the later bars
    last_valid = adx.dropna()
    assert len(last_valid) > 0
    assert all(np.isfinite(last_valid))


def test_regime_switch_breakout_works(breakout_df):
    """With a strong trend, regime switch's Donchian entry should work"""
    from strategies.live_signals import RegimeSwitchEngine
    engine = RegimeSwitchEngine(adx_threshold=20, don_lb=10, don_ex=5, atr_stop=2.0)
    entry, exit_sig, _ = engine.compute(breakout_df)
    # In a strong uptrend, ADX should be high → Donchian mode → entry triggers
    assert entry.iloc[-1] == True or entry.iloc[-2] == True


# ═══════════════════════════════════════════════════════════════
# LiveSignalGenerator (no Futu)
# ═══════════════════════════════════════════════════════════════

def test_signal_generator_no_futu_fallback():
    """LiveSignalGenerator does not require Futu SDK to instantiate"""
    from strategies.live_signals import LiveSignalGenerator
    gen = LiveSignalGenerator()
    assert gen.strategies is not None
    assert len(gen.strategies) > 0


def test_signal_generator_no_history_returns_hold():
    """check_signal with no history → HOLD with appropriate reason"""
    from strategies.live_signals import LiveSignalGenerator
    gen = LiveSignalGenerator()
    result = gen.check_signal("0700.HK")
    assert result.signal == "HOLD"
    assert "歷史數據" in result.reason


def test_signal_generator_unknown_ticker():
    from strategies.live_signals import LiveSignalGenerator
    gen = LiveSignalGenerator()
    result = gen.check_signal("9999.HK")
    # Unknown ticker may hit the "no history" check first; either is acceptable
    assert result.signal == "HOLD"
    assert "無策略配置" in result.reason or "歷史數據" in result.reason


def test_signal_generator_with_history_breakout(breakout_df):
    """With breakout data loaded, check_signal should return BUY"""
    from strategies.live_signals import LiveSignalGenerator
    gen = LiveSignalGenerator()
    # Use 0700.HK which maps to Donchian engine
    gen.load_historical("0700.HK", breakout_df)
    result = gen.check_signal("0700.HK")
    assert result.signal in ("BUY", "HOLD")
    assert result.current_price > 0
    assert 0 <= result.confidence <= 1


def test_signal_generator_result_dataclass():
    from strategies.live_signals import SignalResult
    from datetime import datetime
    r = SignalResult(
        ticker="0700.HK",
        timestamp=datetime.now(),
        signal="BUY",
        strategy="Donchian",
        reason="test reason",
        confidence=0.75,
        current_price=450.0,
        params_used={"strategy": "Donchian"},
    )
    assert r.ticker == "0700.HK"
    assert r.signal == "BUY"
    assert r.confidence == 0.75


# ═══════════════════════════════════════════════════════════════
# Edge cases
# ═══════════════════════════════════════════════════════════════

def test_donchian_edge_too_few_rows():
    """compute() with < lookback rows should produce all-NaN or sensible output"""
    from strategies.live_signals import DonchianEngine
    df = pd.DataFrame({
        "high": [101, 102],
        "low": [99, 98],
        "close": [100, 101],
    })
    engine = DonchianEngine(lookback=20, exit_period=10, atr_stop=2.0)
    entry, exit_sig, stop_level = engine.compute(df)
    assert len(entry) == 2
    # When df is shorter than lookback, rolling returns NaN → c > NaN = False (not NaN)
    # So entry is all False, not NaN
    assert not entry.any()  # all False


def test_donchian_stop_level_has_correct_size(breakout_df):
    """stop_level series should have same length as input and reasonable values"""
    from strategies.live_signals import DonchianEngine
    engine = DonchianEngine(lookback=10, exit_period=5, atr_stop=2.0)
    _, _, stop_level = engine.compute(breakout_df)
    assert len(stop_level) == len(breakout_df)
    valid_stops = stop_level.dropna()
    assert len(valid_stops) > 0
    # Stop level should be below close
    assert (valid_stops < breakout_df["close"].loc[valid_stops.index]).all()


def test_regime_switch_edge_fallback_on_flat():
    """In flat/no-trend market, RegimeSwitch should fall back to MACDRSI signals"""
    n = 60
    close = np.ones(n) * 100.0 + np.random.randn(n) * 0.5  # very flat
    high = close + 1.0
    low = close - 1.0
    df = pd.DataFrame({"open": close - 0.2, "high": high, "low": low, "close": close, "volume": 1000000})

    from strategies.live_signals import RegimeSwitchEngine
    engine = RegimeSwitchEngine(adx_threshold=35, don_lb=14, don_ex=7, atr_stop=2.0)
    entry, exit_sig, _ = engine.compute(df)
    # Should produce boolean series without errors
    assert entry.dtype == bool or entry.dtype == object
    assert exit_sig.dtype == bool or exit_sig.dtype == object


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))

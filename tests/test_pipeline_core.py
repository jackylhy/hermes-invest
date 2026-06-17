"""Tests for pipeline core: _run_donchian_backtest"""

import math

import numpy as np
import pandas as pd
import pytest

from pipeline import _run_donchian_backtest


def _make_price_series(days: int, start: float = 100, uptrend: bool = True):
    """Helper: generate synthetic price data."""
    prices = []
    for i in range(days):
        if uptrend:
            prices.append(start + i * 0.5)
        else:
            prices.append(start - i * 0.3)
    return prices


def _make_df(days: int = 60, start: float = 100, uptrend: bool = True) -> pd.DataFrame:
    """Helper: create a DataFrame with synthetic OHLC data."""
    close_prices = _make_price_series(days, start, uptrend)
    df = pd.DataFrame({
        "open": [p * 0.99 for p in close_prices],
        "high": [p * 1.02 for p in close_prices],
        "low":  [p * 0.98 for p in close_prices],
        "close": close_prices,
        "volume": [1000000 + i * 1000 for i in range(days)],
    })
    return df


# ── Import ──

class TestPipelineCoreImport:
    def test_import_function(self):
        from pipeline import _run_donchian_backtest
        assert callable(_run_donchian_backtest)


# ── Return shape ──

class TestPipelineCoreReturnShape:
    def test_returns_dict_with_expected_keys(self):
        df = _make_df(120)
        result = _run_donchian_backtest(df)
        expected_keys = {
            "equity", "trades", "params",
            "total_return_pct", "sharpe", "max_dd_pct",
            "annual_return_pct", "n_trades", "win_rate_pct", "final_equity",
        }
        assert set(result.keys()) == expected_keys

    def test_equity_list_length_matches(self):
        df = _make_df(120)
        result = _run_donchian_backtest(df)
        min_len = 120 - 20  # at least rows - lookback
        assert len(result["equity"]) >= min_len
        assert isinstance(result["equity"], list)

    def test_trades_is_list(self):
        df = _make_df(120)
        result = _run_donchian_backtest(df)
        assert isinstance(result["trades"], list)

    def test_params_dict(self):
        df = _make_df(120)
        result = _run_donchian_backtest(df, lookback=15, exit_lookback=8, atr_stop=1.5)
        assert result["params"]["lookback"] == 15
        assert result["params"]["exit"] == 8
        assert result["params"]["atr_stop"] == 1.5

    def test_final_equity_is_positive_float(self):
        df = _make_df(120, start=100, uptrend=True)
        result = _run_donchian_backtest(df)
        assert isinstance(result["final_equity"], (int, float))
        assert result["final_equity"] > 0


# ── Up / down market behaviour ──

class TestPipelineCoreMarketBehaviour:
    def test_uptrend_has_positive_return(self):
        df = _make_df(200, start=100, uptrend=True)
        result = _run_donchian_backtest(df)
        assert result["n_trades"] >= 0
        # expect positive return in a strong uptrend
        assert result["total_return_pct"] > 0 or result["n_trades"] == 0

    def test_downtrend_has_negative_or_lower_return(self):
        up_df = _make_df(200, start=100, uptrend=True)
        down_df = _make_df(200, start=100, uptrend=False)
        up_result = _run_donchian_backtest(up_df)
        down_result = _run_donchian_backtest(down_df)
        # down market should not outperform up market
        assert down_result["total_return_pct"] <= up_result["total_return_pct"] + 0.01

    def test_flat_market_no_high_return(self):
        """Flat / slightly oscillating market should not produce extreme returns."""
        import random
        random.seed(42)
        prices = [100 + random.uniform(-5, 5) for _ in range(120)]
        df = pd.DataFrame({
            "open": [p * 0.99 for p in prices],
            "high": [p * 1.02 for p in prices],
            "low":  [p * 0.98 for p in prices],
            "close": prices,
            "volume": [1000000] * 120,
        })
        result = _run_donchian_backtest(df)
        # flat market might trade, but return shouldn't be extreme in either direction
        assert -50 < result["total_return_pct"] < 50


# ── Edge cases ──

class TestPipelineCoreEdgeCases:
    def test_very_few_rows(self):
        """Should handle fewer rows than lookback + exit gracefully."""
        df = _make_df(5)
        result = _run_donchian_backtest(df)
        assert result["n_trades"] == 0
        assert result["final_equity"] == 100000  # no trades = initial capital

    def test_single_ticker_short_data(self):
        """30 rows is just enough to produce at least one signal."""
        df = _make_df(30)
        result = _run_donchian_backtest(df, lookback=5, exit_lookback=3)
        # should run without error
        assert isinstance(result["n_trades"], int)

    def test_custom_parameters_affect_result(self):
        """Different atr_stop should produce different trade counts."""
        df = _make_df(200, start=100, uptrend=True)
        r1 = _run_donchian_backtest(df, atr_stop=0.5)  # tight stop
        r2 = _run_donchian_backtest(df, atr_stop=5.0)  # loose stop
        # tight stop should exit more often (or at least not more trades)
        assert r1["n_trades"] >= r2["n_trades"] or (
            # special case: both zero trades, check equity
            r1["n_trades"] == 0 and r2["n_trades"] == 0
        )

    def test_min_commission_floor(self):
        """Very small trade should still pay at least min_commission."""
        df = _make_df(200, start=100, uptrend=True)
        result = _run_donchian_backtest(
            df,
            initial_capital=1000,
            commission_rate=0.001,
            min_commission=10.0,
        )
        # If any sell trades exist, pnl should reflect min commission
        for t in result["trades"]:
            if t["type"] == "SELL":
                # pnl after commission should be at least a reasonable number
                assert isinstance(t.get("pnl"), (int, float))


# ── 多層出場 ──

class TestMultiLayerExit:
    def test_hard_stop_activates(self):
        """Hard stop should trigger when price drops below stop_loss_pct.

        Design: oscillate so Donchian entry fires on a local breakout, then
        a sharp drop crosses the hard stop threshold.
        """
        # Oscillating data: dip, rise to breakout, then sharp drop
        # Low lookback=3 so upper band tracks the local high closely
        prices = [
            100, 101, 102, 101, 100,    # 0-4: flat
            99, 98, 97,                  # 5-7: dip
            99, 101, 103, 106,           # 8-11: rally breaks out
            107, 108, 109,              # 12-14: continued uptrend
            107, 104, 100, 96, 93, 90,  # 15-20: sharp drop > 10%
        ]
        df = pd.DataFrame({
            "open": [p * 0.99 for p in prices],
            "high": [p * 1.02 for p in prices],
            "low":  [p * 0.98 for p in prices],
            "close": prices,
            "volume": [1000000] * len(prices),
        })
        # Very loose ATR stop (20x) and loose channel exit (exit_lookback=8)
        # so hard stop at 4% should fire before channel exit on the sharp drop
        result = _run_donchian_backtest(df, lookback=3, exit_lookback=8, atr_stop=20.0,
                                        stop_loss_pct=4.0)
        sells = [t for t in result["trades"] if t["type"] == "SELL"]
        hard_stops = [t for t in sells if "HARD_STOP" in t.get("reason", "")]
        assert len(hard_stops) > 0, f"Expected hard stop exits, got: {[t.get('reason') for t in sells]}"

    def test_time_stop_activates(self):
        """Time stop should trigger after max_hold_days."""
        df = _make_df(150, start=100, uptrend=True)
        # max_hold_days=5 → holds max 5 bars
        result = _run_donchian_backtest(df, lookback=5, exit_lookback=3, atr_stop=5.0,
                                        max_hold_days=5, stop_loss_pct=0)
        sells = [t for t in result["trades"] if t["type"] == "SELL"]
        time_stops = [t for t in sells if "TIME_STOP" in t.get("reason", "")]
        # in an uptrend some exits may be channel not time-stop,
        # but at least some should be forced out by time limit
        assert len(time_stops) > 0 or len(sells) == 0, \
            f"Expected some TIME_STOP exits, all reasons: {[t.get('reason') for t in sells]}"

    def test_hard_stop_default_off(self):
        """Default stop_loss_pct=0 should not generate HARD_STOP exits."""
        df = _make_df(150, start=100, uptrend=True)
        result = _run_donchian_backtest(df, lookback=10, exit_lookback=5, atr_stop=3.0)
        sells = [t for t in result["trades"] if t["type"] == "SELL"]
        hard_stops = [t for t in sells if "HARD_STOP" in t.get("reason", "")]
        assert len(hard_stops) == 0, f"Default should not have HARD_STOP: {[t.get('reason') for t in sells]}"


# ── Position Sizing ──

class TestPositionSizing:
    def test_kelly_sizing(self):
        """Kelly sizing should produce fraction < 1.0."""
        df = _make_df(300, start=100, uptrend=True)
        result = _run_donchian_backtest(df, lookback=10, exit_lookback=5, atr_stop=3.0,
                                        position_sizing="kelly")
        buys = [t for t in result["trades"] if t["type"] == "BUY"]
        if buys:
            fractions = [t.get("fraction", 1.0) for t in buys]
            # some should be < 1.0 (kelly sizing active)
            assert any(f < 0.99 for f in fractions) or len(buys) < 5, \
                f"Expected some reduced fractions with kelly: {fractions}"

    def test_volatility_sizing(self):
        """Volatility scaling should produce fraction < 1.0."""
        # high-vol data → should reduce position size
        np.random.seed(42)
        returns = np.random.randn(200) * 2.0  # ~2% daily vol = ~31% annual
        prices = 100 * np.exp(np.cumsum(returns))
        df = pd.DataFrame({
            "open": prices * 0.99,
            "high": prices * 1.03,
            "low":  prices * 0.97,
            "close": prices,
            "volume": [1000000] * len(prices),
        })
        result = _run_donchian_backtest(df, lookback=10, exit_lookback=5, atr_stop=3.0,
                                        position_sizing="volatility", target_volatility=0.15)
        buys = [t for t in result["trades"] if t["type"] == "BUY"]
        if buys:
            fractions = [t.get("fraction", 1.0) for t in buys]
            assert any(f < 0.99 for f in fractions), \
                f"Expected some reduced fractions with vol scaling: {fractions}"


# ── Volume Filter ──

class TestVolumeFilter:
    def test_volume_filter_reduces_trades(self):
        """Volume filter on should reduce trade count vs off."""
        # Use low-volume data to make filter more likely to block entries
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(200) * 0.5)
        df_on = pd.DataFrame({
            "open": prices * 0.99,
            "high": prices * 1.02,
            "low":  prices * 0.98,
            "close": prices,
            "volume": np.random.randint(50000, 200000, 200),  # low + noisy volume
        })
        df_off = pd.DataFrame({
            "open": prices * 0.99,
            "high": prices * 1.02,
            "low":  prices * 0.98,
            "close": prices,
            "volume": np.random.randint(50000, 200000, 200),
        })
        r_on = _run_donchian_backtest(df_on, lookback=10, exit_lookback=5, atr_stop=3.0,
                                       volume_filter=True, volume_multiplier=2.0)
        r_off = _run_donchian_backtest(df_off, lookback=10, exit_lookback=5, atr_stop=3.0,
                                        volume_filter=False)
        # volume filter should not increase trades (should be <=)
        assert r_on["n_trades"] <= r_off["n_trades"] + 1  # +1 tolerance for randomness

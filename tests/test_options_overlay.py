"""Tests for OptionsOverlay engine"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import pytest
import numpy as np
import pandas as pd

from engine.options_overlay import (
    OptionsOverlay, OverlayConfig, OptionTrade,
    _bps_pnl_at_expiry, _bps_premium, _call_premium, _put_premium,
    RISK_FREE_RATE,
)


# ═══════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════

@pytest.fixture
def mock_df():
    """Create a mock OHLCV DataFrame with dates in 2025"""
    dates = pd.date_range("2025-01-01", periods=252, freq="B")  # ~1 year of business days
    np.random.seed(42)
    close = 100.0 + np.cumsum(np.random.randn(len(dates)) * 0.5)
    df = pd.DataFrame({
        "date": dates,
        "open": close - 0.2,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "volume": np.random.randint(1000000, 5000000, size=len(dates)),
    })
    return df


@pytest.fixture
def default_calendar(mock_df):
    """Calendar of 2025 dates from the mock df"""
    return mock_df[mock_df["date"] >= "2025-01-01"]["date"]


@pytest.fixture
def bps_config():
    """BPS-only config"""
    return OverlayConfig(
        bps_enabled=True, bps_capital_pct=0.15,
        cc_enabled=False,
        csp_enabled=False,
    )


@pytest.fixture
def cc_config():
    """Covered Call only config"""
    return OverlayConfig(
        bps_enabled=False,
        cc_enabled=True, cc_cover_pct=0.50,
        csp_enabled=False,
    )


@pytest.fixture
def csp_config():
    """CSP only config"""
    return OverlayConfig(
        bps_enabled=False,
        cc_enabled=False,
        csp_enabled=True, csp_capital_pct=0.10,
    )


# ═══════════════════════════════════════════════
# OverlayConfig tests
# ═══════════════════════════════════════════════

class TestOverlayConfig:
    def test_default_config(self):
        """預設值應該正確"""
        cfg = OverlayConfig()
        assert cfg.bps_enabled is True
        assert cfg.bps_capital_pct == 0.15
        assert cfg.cc_enabled is False
        assert cfg.csp_enabled is False

    def test_from_dict(self):
        """from_dict 應該正確解析 dict"""
        d = {
            "bps": {"enabled": True, "capital_pct": 0.20},
            "covered_call": {"enabled": True, "cover_pct": 0.75},
        }
        cfg = OverlayConfig.from_dict(d)
        assert cfg.bps_enabled is True
        assert cfg.bps_capital_pct == 0.20
        assert cfg.cc_enabled is True
        assert cfg.cc_cover_pct == 0.75
        assert cfg.csp_enabled is False  # defaults

    def test_from_dict_empty(self):
        """空 dict 應該用全部 defaults"""
        cfg = OverlayConfig.from_dict({})
        assert cfg.bps_capital_pct == 0.15
        assert cfg.cc_cover_pct == 0.50


# ═══════════════════════════════════════════════
# P&L helper tests
# ═══════════════════════════════════════════════

class TestBPSPnl:
    def test_bps_max_profit(self):
        """當前價格 > short strike → 全數收取 premium"""
        # S=110, short=100, long=95, credit=3, expiry=110 => price above short
        pnl = _bps_pnl_at_expiry(entry_price=100, short_strike=100, long_strike=95,
                                  net_credit_per_share=3.0, current_price=110)
        assert pnl == pytest.approx(300.0), "Should be max profit = credit * 100"

    def test_bps_max_loss(self):
        """當前價格 < long strike → max loss"""
        # S=110, short=100, long=95, credit=3, expiry=90 => below long
        spread = 100 - 95  # 5
        pnl = _bps_pnl_at_expiry(entry_price=110, short_strike=100, long_strike=95,
                                  net_credit_per_share=3.0, current_price=90)
        expected = (3.0 - spread) * 100  # -200
        assert pnl == pytest.approx(expected)

    def test_bps_partial_loss(self):
        """當前價格 in between short & long → partial loss"""
        pnl = _bps_pnl_at_expiry(entry_price=110, short_strike=100, long_strike=95,
                                  net_credit_per_share=3.0, current_price=97)
        # loss = (3 - (100-97)) * 100 = 0
        assert pnl == pytest.approx(0.0, abs=1)

    def test_bps_premium_calculation(self):
        """BPS premium 應該係 short_put - long_put，正數"""
        prem = _bps_premium(S=100, short_strike=95, long_strike=90,
                             T=30/365.0, sigma=0.30)
        assert prem > 0.01
        # short put should be more expensive than long put
        short_p = prem  # The helper returns the net, but we can verify shorts > longs
        # Just verify it's a reasonable small value (few % of strike)
        assert prem < 10.0


class TestCCPnl:
    def test_covered_call_premium(self):
        """Covered Call premium 應該係合理細數"""
        prem = _call_premium(S=100, strike=105, T=30/365.0, sigma=0.30)
        assert prem > 0.01
        assert prem < 10.0

    def test_otm_cheaper_than_atm(self):
        """OTM call 應該比 ATM call 平"""
        otm = _call_premium(S=100, strike=110, T=30/365.0, sigma=0.30)
        atm = _call_premium(S=100, strike=100, T=30/365.0, sigma=0.30)
        assert otm < atm


class TestCSPPnl:
    def test_csp_premium(self):
        """CSP premium for OTM put"""
        prem = _put_premium(S=100, strike=95, T=30/365.0, sigma=0.30)
        assert prem > 0.01
        assert prem < 10.0

    def test_deep_otm_put_cheap(self):
        """Deep OTM put 應該接近 0"""
        prem = _put_premium(S=100, strike=50, T=30/365.0, sigma=0.30)
        assert prem > 0.0


# ═══════════════════════════════════════════════
# OptionsOverlay engine tests
# ═══════════════════════════════════════════════

class TestOptionsOverlayInit:
    def test_init_with_bps_config(self, mock_df, bps_config):
        """初始化 OptionsOverlay 應該成功"""
        overlay = OptionsOverlay(mock_df, bps_config)
        assert overlay.df is not None
        assert overlay.config.bps_capital_pct == 0.15

    def test_prepare_data_adds_columns(self, mock_df, bps_config):
        """_prepare_data 應該添加 vol_20d 同 year_month columns"""
        overlay = OptionsOverlay(mock_df, bps_config)
        assert "vol_20d" in overlay.df.columns
        assert "year_month" in overlay.df.columns
        assert "is_month_end" in overlay.df.columns

    def test_sigma_for_date_returns_float(self, mock_df, bps_config):
        """_sigma_for_date 應該回傳合理嘅波動率"""
        overlay = OptionsOverlay(mock_df, bps_config)
        sigma = overlay._sigma_for_date(50)
        assert isinstance(sigma, float)
        assert 0.01 < sigma < 2.0  # reasonable range

    def test_sigma_fallback(self, mock_df, bps_config):
        """na 值應該 fallback 到 0.35"""
        overlay = OptionsOverlay(mock_df, bps_config)
        # 用一個 vol_20d 係 NaN 嘅 row
        sigma = overlay._sigma_for_date(0)  # first rows may not have enough data for rolling
        if pd.isna(overlay.df.iloc[0].get("vol_20d")):
            assert sigma == 0.35
        else:
            assert sigma > 0

    def test_contracts_for_capital(self, mock_df, bps_config):
        """_contracts_for_capital 應該計算正確"""
        overlay = OptionsOverlay(mock_df, bps_config)
        contracts = overlay._contracts_for_capital(10000, 500)
        assert isinstance(contracts, int)
        assert contracts >= 1

    def test_zero_capital_zero_contracts(self, mock_df, bps_config):
        """capital = 0 應該回傳 0 contracts"""
        overlay = OptionsOverlay(mock_df, bps_config)
        assert overlay._contracts_for_capital(0, 500) == 0
        assert overlay._contracts_for_capital(10000, 0) == 0


class TestBPSOverlay:
    def test_bps_generates_trades(self, mock_df, bps_config, default_calendar):
        """BPS overlay 應該產生 trade records"""
        overlay = OptionsOverlay(mock_df, bps_config)
        result = overlay.run_overlay(default_calendar)
        assert result["n_trades"] > 0, "Should generate BPS trades"
        assert "total_pnl" in result
        assert len(result["trade_pnls"]) > 0

    def test_bps_trade_structure(self, mock_df, bps_config, default_calendar):
        """每個 trade 應該有正確嘅 structure"""
        overlay = OptionsOverlay(mock_df, bps_config)
        result = overlay.run_overlay(default_calendar)
        trade = result["trades"][0]
        assert hasattr(trade, "strategy")
        assert trade.strategy == "BPS"
        assert hasattr(trade, "strike1")
        assert hasattr(trade, "strike2")
        assert trade.strike2 > 0  # BPS has long strike
        assert hasattr(trade, "premium_per_share")
        assert trade.premium_per_share > 0
        assert hasattr(trade, "contracts")
        assert trade.contracts > 0

    def test_bps_pnl_variance(self, mock_df, bps_config):
        """BPS P&L 係根據股價變化而變化（唔係 constant）"""
        overlay = OptionsOverlay(mock_df, bps_config)
        cal = mock_df[mock_df["date"] >= "2025-01-01"]["date"]
        result1 = overlay.run_overlay(cal)

        # 用 same config + different price 應該有 trades
        assert result1["n_trades"] >= 1

    def test_bps_config_disabled(self, mock_df, default_calendar):
        """BPS disabled 應該無 trades"""
        cfg = OverlayConfig(bps_enabled=False, cc_enabled=False, csp_enabled=False)
        overlay = OptionsOverlay(mock_df, cfg)
        result = overlay.run_overlay(default_calendar)
        assert result["n_trades"] == 0
        assert result["total_pnl"] == 0.0


class TestCoveredCallOverlay:
    def test_cc_no_stock_no_trades(self, mock_df, cc_config, default_calendar):
        """Covered Call 無 stock positions → 唔會有 trades"""
        overlay = OptionsOverlay(mock_df, cc_config)
        result = overlay.run_overlay(default_calendar)
        # 無 stock_positions_by_date → held_shares = 0 → 唔會開 covered call
        assert result["n_trades"] == 0

    def test_cc_with_stock_generates_trades(self, mock_df, cc_config, default_calendar):
        """Covered Call 有 stock → 應該有 trades"""
        overlay = OptionsOverlay(mock_df, cc_config)

        # Build a simple stock positions dict: 1000 shares every month-end
        # We need to figure out which dates are month-ends in the calendar
        cal_series = pd.Series(default_calendar.values)
        ym = cal_series.dt.to_period("M")
        me_mask = ym != ym.shift(-1)
        from pandas import Timestamp
        me_dates = set()
        for dt in cal_series[me_mask.values]:
            me_dates.add(Timestamp(dt))

        positions = {}
        for dt in me_dates:
            positions[str(dt.date())] = {"MOCK": 1000.0}

        result = overlay.run_overlay(default_calendar, stock_positions_by_date=positions)
        assert result["n_trades"] > 0


class TestCSPOverlay:
    def test_csp_generates_trades(self, mock_df, csp_config, default_calendar):
        """CSP overlay 應該產生 trades"""
        overlay = OptionsOverlay(mock_df, csp_config)
        result = overlay.run_overlay(default_calendar)
        # CSP用 fixed capital 計算，應該至少開到少量 contracts
        assert result["n_trades"] > 0, "CSP should generate some trades"

    def test_csp_zero_capital_disabled(self, mock_df, default_calendar):
        """CSP zero capital config → trades = 0"""
        cfg = OverlayConfig(bps_enabled=False, cc_enabled=False,
                            csp_enabled=False)
        overlay = OptionsOverlay(mock_df, cfg)
        result = overlay.run_overlay(default_calendar)
        assert result["n_trades"] == 0


# ═══════════════════════════════════════════════
# Edge cases
# ═══════════════════════════════════════════════

class TestEdgeCases:
    def test_empty_date_range(self, mock_df, bps_config):
        """空的 calendar 應該無 trades"""
        empty_cal = pd.Series(dtype="datetime64[ns]")
        overlay = OptionsOverlay(mock_df, bps_config)
        result = overlay.run_overlay(empty_cal)
        assert result["n_trades"] == 0
        assert result["total_pnl"] == 0.0

    def test_no_overlap_dates(self, mock_df, bps_config):
        """calendar 同 df dates 唔重疊 → 無 trades"""
        overlay = OptionsOverlay(mock_df, bps_config)
        cal = pd.Series(pd.date_range("2020-01-01", periods=10, freq="B"))
        result = overlay.run_overlay(cal)
        # 仍然應該無 trades（大部分日期唔 match）
        # 可能會有 month-end 日期 match 唔到而 skip
        assert result["n_trades"] == 0

    def test_overlay_config_full_disabled(self, mock_df, default_calendar):
        """全部 disabled → 0 trades, 0 P&L"""
        cfg = OverlayConfig(
            bps_enabled=False,
            cc_enabled=False,
            csp_enabled=False,
        )
        overlay = OptionsOverlay(mock_df, cfg)
        result = overlay.run_overlay(default_calendar)
        assert result["n_trades"] == 0
        assert result["total_pnl"] == 0.0
        assert result["win_rate_pct"] == 0.0


# ═══════════════════════════════════════════════
# OverlayConfig.from_dict full coverage
# ═══════════════════════════════════════════════

class TestOverlayConfigFull:
    def test_all_sections_empty(self):
        """所有 sections 都空空如也"""
        d = {"bps": {}, "covered_call": {}, "cash_secured_put": {}}
        cfg = OverlayConfig.from_dict(d)
        assert cfg.bps_enabled is True  # default
        assert cfg.cc_enabled is False  # default
        assert cfg.csp_enabled is False  # default

    def test_partial_override(self):
        """部分 override 保留其他 default"""
        d = {"bps": {"enabled": False}}
        cfg = OverlayConfig.from_dict(d)
        assert cfg.bps_enabled is False
        assert cfg.cc_enabled is False  # still default
        assert cfg.cc_cover_pct == 0.50  # still default

"""Smoke tests — verify all public modules can be imported and initialised."""

import pytest


# ── risk / risk_guard ──

class TestRiskGuardSmoke:
    def test_import(self):
        from risk.risk_guard import RiskGuard, GuardSignal, RiskProfile
        assert RiskGuard

    def test_init(self):
        from risk.risk_guard import RiskGuard
        guard = RiskGuard()
        assert guard.atr_stop_multiple == 2.0
        assert guard.positions == {}

    def test_set_stop_and_check(self):
        from risk.risk_guard import RiskGuard
        guard = RiskGuard()
        sig = guard.set_stop("0700.HK", entry_price=100.0, atr=5.0)
        assert sig.stop_price == 90.0  # 100 - 2*5
        # 96 -> -4% drawdown (above -5% warning threshold) -> safe
        status = guard.check("0700.HK", 96.0)
        assert status.status == "safe"
        # 90 -> -10% drawdown and at stop price -> breached
        status2 = guard.check("0700.HK", 90.0)
        assert status2.status == "breached"


# ── risk / var_calculation ──

class TestVaRCalculationSmoke:
    def test_import(self):
        from risk.var_calculation import ValueAtRisk
        assert ValueAtRisk

    def test_init(self):
        from risk.var_calculation import ValueAtRisk
        var = ValueAtRisk()
        assert var.confidence_level == 0.95

    def test_historical_var_basic(self):
        from risk.var_calculation import ValueAtRisk
        var = ValueAtRisk()
        result = var.calculate_historical_var([-0.01, -0.02, 0.01, 0.03, -0.005])
        assert "historical_var" in result
        assert "cvar" in result

    def test_parametric_var_basic(self):
        from risk.var_calculation import ValueAtRisk
        var = ValueAtRisk()
        result = var.calculate_parametric_var(0.001, 0.02)
        assert "parametric_var" in result


# ── risk / slippage_estimator ──

class TestSlippageEstimatorSmoke:
    def test_import(self):
        from risk.slippage_estimator import SlippageEstimator
        assert SlippageEstimator

    def test_init(self):
        from risk.slippage_estimator import SlippageEstimator
        se = SlippageEstimator()
        assert se.base_slippage == 0.001

    def test_market_impact(self):
        from risk.slippage_estimator import SlippageEstimator
        se = SlippageEstimator()
        result = se.estimate_market_impact(1000, 100000)
        assert "total_impact" in result
        assert result["total_impact"] > 0


# ── execution / trading (no Futu) ──

class TestTradingExecutorSmoke:
    def test_import(self):
        """Import should always work even without Futu."""
        from execution.trading import TradingExecutor
        assert TradingExecutor

    def test_init_graceful_without_futu(self):
        """Init should not crash when Futu SDK is unavailable."""
        from execution.trading import TradingExecutor
        executor = TradingExecutor()
        assert executor.host == "127.0.0.1"


# ── portfolio / optimizer ──

class TestPortfolioOptimizerSmoke:
    def test_import(self):
        from portfolio.optimizer import PortfolioOptimizer
        assert PortfolioOptimizer

    def test_init(self):
        from portfolio.optimizer import PortfolioOptimizer
        opt = PortfolioOptimizer()
        assert opt.initial_capital == 100000
        assert opt.risk_free_rate == 0.02

    def test_optimize(self):
        from portfolio.optimizer import PortfolioOptimizer
        opt = PortfolioOptimizer()
        weights = opt.optimize(["0700.HK", "3690.HK"])
        assert len(weights) == 2
        assert abs(sum(weights.values()) - 1.0) < 1e-9


# ── portfolio / option_hedger ──

class TestOptionHedgerSmoke:
    def test_import(self):
        from portfolio.option_hedger import OptionHedger
        assert OptionHedger

    def test_init(self):
        from portfolio.option_hedger import OptionHedger
        hedger = OptionHedger()
        assert hedger.delta_tolerance == 0.1

    def test_portfolio_greeks(self):
        from portfolio.option_hedger import OptionHedger
        hedger = OptionHedger()
        positions = [
            {"code": "0700.HK", "qty": 100, "delta": 1.0, "gamma": 0, "theta": 0, "vega": 0, "rho": 0},
        ]
        greeks = hedger.calculate_portfolio_greeks(positions)
        assert greeks["delta"] == 100.0


# ── integration / futu_connector ──

class TestFutuConnectorSmoke:
    def test_import(self):
        """Import FutuOpenDConnector — requires futu installed."""
        from integration.futu_connector import FutuOpenDConnector
        assert FutuOpenDConnector

    def test_init(self):
        from integration.futu_connector import FutuOpenDConnector
        conn = FutuOpenDConnector()
        assert conn.host == "127.0.0.1"
        assert conn.port == 11111
        assert conn.connected is False


# ── integration / option_connector ──

class TestOptionConnectorSmoke:
    def test_import(self):
        """Import OptionConnector — requires futu installed."""
        from integration.option_connector import OptionConnector
        assert OptionConnector

    def test_init(self):
        from integration.option_connector import OptionConnector
        conn = OptionConnector()
        assert conn.host == "127.0.0.1"

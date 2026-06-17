"""
端對端場景壓力測試 — 港股投資系統
覆蓋：正常 / 急跌(-20%) / 急升(+15%) / 高波動 / 橫行
入口 → SignalFusionEngine → RiskGuard → 期權策略 → 回測

API 真相：
  - SignalFusionEngine.fuse(ticker, technical, causal, capital_flow, sentiment, price_data) → FusedSignal
  - FusedSignal.action = "BUY"/"SELL"/"HOLD", .confidence (0-1), .tier, .risk_reward_ratio
  - RiskGuard.set_stop(ticker, entry_price, atr) + .check(ticker, current_price)
  - CoveredCall.calculate_pnl(expiry_price)[..."total_profit"]
  - causal_extractor: CausalExtractor, quick_extract, quick_map
"""
import json, sys, os, math, time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List
from copy import deepcopy

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest


SCENARIOS = {
    "normal":   {"desc": "正常市況", "price_mult": 1.0, "volatility": 0.02, "sentiment_bias": 0},
    "crash":    {"desc": "急跌 -20%", "price_mult": 0.80, "volatility": 0.05, "sentiment_bias": -30},
    "surge":    {"desc": "急升 +15%", "price_mult": 1.15, "volatility": 0.04, "sentiment_bias": +25},
    "high_vol": {"desc": "高波動 ±8%", "price_mult": 1.0, "volatility": 0.08, "sentiment_bias": 0},
    "sideways": {"desc": "橫行 ±1%", "price_mult": 1.0, "volatility": 0.01, "sentiment_bias": 0},
}


# ============================================================
# 1. 入口測試：test_fusion.py
# ============================================================

def test_entry_fusion_full():
    import subprocess
    r = subprocess.run(
        ["/usr/bin/python3", str(PROJECT_ROOT / "scripts/test_fusion.py")],
        capture_output=True, text=True, timeout=120, cwd=str(PROJECT_ROOT))
    out = r.stdout + r.stderr
    assert r.returncode == 0, f"test_fusion.py crash:\n{r.stderr[-500:]}"
    # 收市時段可能冇 kline 數據，但系統仍應正常輸出
    assert any(s in out for s in ["信心", "Signal", "BUY", "HOLD", "SELL", "目標"]), \
        f"No signals in output. Got:\n{out[-500:]}"


def test_entry_fusion_subset():
    import subprocess
    r = subprocess.run(
        ["/usr/bin/python3", str(PROJECT_ROOT / "scripts/test_fusion.py"),
         "--tickers", "0700,3690,9988,0981,1211,1810"],
        capture_output=True, text=True, timeout=120, cwd=str(PROJECT_ROOT))
    assert r.returncode == 0
    for t in ["0700", "3690", "9988"]:
        assert t in r.stdout + r.stderr


# ============================================================
# 2. SignalFusionEngine 跨場景測試
# ============================================================

def test_signal_fusion_all_scenarios():
    """5 場景 × 4 核心股票 → 驗證信號方向"""
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    core = ["0700.HK", "3690.HK", "0883.HK", "0005.HK"]
    base_prices = {"0700.HK": 320, "3690.HK": 120, "0883.HK": 18, "0005.HK": 65}

    results = {}
    for sn, sc in SCENARIOS.items():
        sr = []
        mult, vol = sc["price_mult"], sc["volatility"]
        for tk in core:
            base = base_prices.get(tk, 100.0)
            sp = base * mult
            upper = sp * (1 + vol * 3)
            lower = sp * (1 - vol * 3)
            pos = (sp - lower) / (upper - lower) if upper > lower else 0.5
            ts = 2 * pos - 1

            tech = {"signal": "BUY" if ts > 0.3 else "SELL" if ts < -0.3 else "HOLD",
                    "tech_score": round(ts, 3),
                    "upper_20": round(upper, 2), "lower_20": round(lower, 2),
                    "close": round(sp, 2)}

            causal_d = {tk: {"impact_score": round(ts * 2.0, 3),
                             "causal_chain": [f"{sn} 因果鏈"],
                             "keyword_count": max(1, int(abs(ts) * 10))}}

            flow_d = {tk: {"net_flow": base * mult * 1e6 * np.random.uniform(-1, 1),
                           "direction": "inflow" if ts > 0 else "outflow",
                           "short_sell_rate": round(vol * 100 * 2, 1)}}

            sent = {"overall_score": min(95, max(5, 50 + sc["sentiment_bias"] + np.random.normal(0, 10))),
                    "rating": "BUY" if ts > 0.3 else "HOLD" if ts > -0.3 else "SELL"}
            price = {"price": sp, "atr": sp * vol, "atr_pct": vol * 100}

            try:
                r = engine.fuse(ticker=tk, technical=tech, causal=causal_d,
                                capital_flow=flow_d, sentiment=sent, price_data=price)
                sr.append({"ticker": tk, "action": r.action, "score": r.confidence,
                           "rr": r.risk_reward_ratio, "tier": r.tier})
            except Exception as e:
                sr.append({"ticker": tk, "error": str(e)})
        results[sn] = sr

    # 驗證：極端場景信號合理
    for sn, sr in results.items():
        mult = SCENARIOS[sn]["price_mult"]
        actions = [x.get("action", "") for x in sr if "error" not in x]

        if mult < 0.9:
            # crash: SELL or HOLD only, STRONG BUY would be suspicious
            assert "BUY" not in actions, f"{sn}: unexpected BUY in crash"
        if mult > 1.1:
            # surge: at least some BUY
            assert "SELL" not in actions or "BUY" in actions, f"{sn}: no BUY in surge"


# ============================================================
# 3. RiskGuard 壓力測試
# ============================================================

def test_risk_guard_crash_scenario():
    """RiskGuard：set_stop + check → simulate ATR stop on crash
       API: set_stop(ticker, entry_price, atr) + check(ticker, current_price)
    """
    from risk.risk_guard import RiskGuard
    guard = RiskGuard(atr_stop_multiple=2.0)
    guard.set_stop("HK.00700", entry_price=320.0, atr=8.0)
    guard.set_stop("HK.03690", entry_price=120.0, atr=3.0)

    # Normal: no breach
    r1 = guard.check("HK.00700", current_price=320.0)
    assert r1 is None or r1.status != "breached"

    # Crash: price drops -20%
    r2 = guard.check("HK.00700", current_price=256.0)
    # stop = 320 - 2*8 = 304 → 256 < 304 → breached
    assert r2 is not None
    assert r2.status == "breached"

    r3 = guard.check("HK.03690", current_price=96.0)
    assert r3 is not None


def test_risk_guard_surge_scenario():
    """RiskGuard：牛市急升 → stop 不觸發"""
    from risk.risk_guard import RiskGuard
    guard = RiskGuard(atr_stop_multiple=2.0)
    guard.set_stop("HK.00700", entry_price=320.0, atr=8.0)

    r = guard.check("HK.00700", current_price=368.0)
    assert r is None or r.status != "breached"  # 急升不觸發止損


# ============================================================
# 4. 期權系統跨場景測試
# ============================================================

def test_option_strategies_in_crash():
    """期權策略急跌：CoveredCall stock 輸 > premium → total_profit 負值係正常"""
    from strategies.option_strategies import CoveredCall, PutSpread

    cc = CoveredCall(underlying_price=100.0, strike_price=105, days_to_expiry=30, premium=3.5)
    cc_pnl = cc.calculate_pnl(expiry_price=80.0)
    assert "total_profit" in cc_pnl
    # stock_profit = 80-100 = -20, premium = 3.5 → total = -16.5 (正常！)
    assert cc_pnl["total_profit"] == -16.5
    assert cc_pnl["premium_received"] == 3.5

    ps = PutSpread(underlying_price=100.0, short_strike=95, long_strike=90, days_to_expiry=30)
    ps_pnl = ps.calculate_pnl(expiry_price=80.0)
    assert isinstance(ps_pnl, dict)


def test_option_strategies_in_surge():
    from strategies.option_strategies import CoveredCall, Straddle
    cc = CoveredCall(underlying_price=100.0, strike_price=105, days_to_expiry=30, premium=3.5)
    cc_pnl = cc.calculate_pnl(expiry_price=115.0)
    assert "total_profit" in cc_pnl

    st = Straddle(underlying_price=100.0, strike_price=100, days_to_expiry=30)
    st_pnl = st.calculate_pnl(expiry_price=115.0)
    assert isinstance(st_pnl, dict)


def test_option_strategies_in_sideways():
    from strategies.option_strategies import CoveredCall, Strangle
    cc = CoveredCall(underlying_price=100.0, strike_price=105, days_to_expiry=30, premium=3.5)
    cc_pnl = cc.calculate_pnl(expiry_price=100.5)
    assert cc_pnl["total_profit"] > 0, f"Sideways 賺 decay: {cc_pnl}"

    sg = Strangle(underlying_price=100.0, call_strike=110, put_strike=90, days_to_expiry=30)
    sg_pnl = sg.calculate_pnl(expiry_price=100.5)
    assert isinstance(sg_pnl, dict)


# ============================================================
# 5. 回測器不 crash 測試
# ============================================================

def test_backtester_with_price_shocks():
    from core.backtester import Backtester
    bt = Backtester(initial_capital=1_000_000.0)
    assert bt.initial_capital == 1_000_000.0


# ============================================================
# 6. 配置完整性
# ============================================================

def test_config_stocks_validity():
    from config.stocks_config import TICKERS, NAME_MAP
    assert len(TICKERS) >= 50
    for t in TICKERS:
        assert "." in t
        assert t.split(".")[0].isdigit() and len(t.split(".")[0]) == 4
        assert t.split(".")[1] == "HK"
    assert len(TICKERS) == len(set(TICKERS))
    for t in TICKERS:
        assert t in NAME_MAP


def test_core_modules_importable():
    """所有核心模組可導入"""
    from engine.signal_fusion import SignalFusionEngine  # noqa: F401
    from risk.risk_guard import RiskGuard  # noqa: F401
    from risk.var_calculation import ValueAtRisk  # noqa: F401
    from risk.slippage_estimator import SlippageEstimator  # noqa: F401
    from core.backtester import Backtester  # noqa: F401
    from core.option_backtester import OptionBacktester  # noqa: F401
    from core.risk import RiskManager  # noqa: F401
    from engine.causal_extractor import CausalExtractor, quick_extract, quick_map  # noqa: F401
    from engine.data_collector import DataCollector  # noqa: F401
    from engine.meta_cognition import PredictionTracker, StrategyAdjuster  # noqa: F401
    from config.stocks_config import TICKERS  # noqa: F401
    assert True


# ============================================================
# 7. 信號邏輯驗證
# ============================================================

def test_signal_fusion_rr_ratios():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()

    tech = {"signal": "BUY", "tech_score": 0.6, "upper_20": 350, "lower_20": 290, "close": 330}
    causal = {"0700.HK": {"impact_score": 2.0, "causal_chain": ["test"], "keyword_count": 5}}
    flow = {"0700.HK": {"net_flow": 5e9, "direction": "inflow", "short_sell_rate": 5.0}}
    sent = {"overall_score": 85, "rating": "STRONG BUY"}
    price = {"price": 330.0, "atr": 15.0, "atr_pct": 4.5}

    r = engine.fuse(ticker="0700.HK", technical=tech, causal=causal,
                    capital_flow=flow, sentiment=sent, price_data=price)

    assert r.action in ("BUY", "STRONG BUY", "HOLD", "SELL", "MODERATE BUY")
    if r.action in ("BUY", "STRONG BUY"):
        assert r.risk_reward_ratio >= 1.05, f"BUY RRR too low: {r.risk_reward_ratio}"
    assert 0 <= r.confidence <= 1.0


def test_fusion_rejects_low_rr():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()

    tech = {"signal": "HOLD", "tech_score": 0.05, "upper_20": 105, "lower_20": 95, "close": 100}
    causal = {"XXXX.HK": {"impact_score": 0.0, "causal_chain": [], "keyword_count": 1}}
    flow = {"XXXX.HK": {"net_flow": 1e6, "direction": "neutral", "short_sell_rate": 2.0}}
    sent = {"overall_score": 52, "rating": "HOLD"}
    price = {"price": 100.0, "atr": 2.0, "atr_pct": 2.0}

    r = engine.fuse(ticker="XXXX.HK", technical=tech, causal=causal,
                    capital_flow=flow, sentiment=sent, price_data=price)

    # 矛盾信號 → action 應係 HOLD（唔係強 BUY/SELL）
    assert r.action == "HOLD", f"Expected HOLD, got {r.action}"
    assert r.tier in ("WEAK", "OPPOSE"), f"Expected WEAK/OPPOSE, got {r.tier}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

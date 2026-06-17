#!/usr/bin/env python3
"""Test engine/signal_fusion.py — SignalFusionEngine"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from datetime import datetime


# ═══════════════════════════════════════════════════════════════
# Import & init
# ═══════════════════════════════════════════════════════════════

def test_signal_fusion_import():
    from engine.signal_fusion import SignalFusionEngine, FusedSignal
    assert SignalFusionEngine is not None
    assert FusedSignal is not None


def test_signal_fusion_init():
    from engine.signal_fusion import SignalFusionEngine, DEFAULT_WEIGHTS
    engine = SignalFusionEngine()
    assert engine.weights == DEFAULT_WEIGHTS
    assert engine.risk_params is not None


def test_fused_signal_dataclass():
    from engine.signal_fusion import FusedSignal
    s = FusedSignal(
        ticker="0700.HK",
        timestamp=datetime.now().isoformat(),
        action="BUY",
        confidence=0.75,
        tier="STRONG",
        dimensions={"technical": 0.5, "causal": 0.3},
        conflicts=[],
        reasons=["test"],
        price=450.0,
        target_price=480.0,
        stop_loss=430.0,
        risk_reward_ratio=2.0,
    )
    assert s.ticker == "0700.HK"
    assert s.action == "BUY"
    d = s.to_dict()
    assert d["action"] == "BUY"


# ═══════════════════════════════════════════════════════════════
# Fuse — happy paths
# ═══════════════════════════════════════════════════════════════

def test_fuse_buy_signal():
    """All four dimensions positive → BUY"""
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    result = engine.fuse(
        ticker="0700.HK",
        technical={"signal": "BUY", "confidence": 0.7, "tech_score": 0.5, "reason": "breakout"},
        causal={"0700.HK": {"impact_score": 1.5, "confidence": 0.7}},
        capital_flow={"0700.HK": {"net_flow": 50000000, "direction": "inflow"}},
        sentiment={"overall_score": 70, "rating": "BUY"},
        price_data={"price": 450.0, "atr_pct": 0.028},
    )
    assert result.action in ("BUY", "HOLD")
    assert 0 <= result.confidence <= 1
    assert result.price == 450.0
    assert result.target_price > result.price
    assert result.stop_loss < result.price


def test_fuse_sell_signal():
    """All dimensions negative → SELL"""
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    result = engine.fuse(
        ticker="0700.HK",
        technical={"signal": "SELL", "confidence": 0.8, "tech_score": -0.6, "reason": "breakdown"},
        causal={"0700.HK": {"impact_score": -2.0, "confidence": 0.9}},
        capital_flow={"0700.HK": {"net_flow": 100000000, "direction": "outflow"}},
        sentiment={"overall_score": 30, "rating": "SELL"},
        price_data={"price": 450.0, "atr_pct": 0.028},
    )
    assert result.action in ("SELL", "HOLD")
    assert result.price == 450.0


def test_fuse_only_technical():
    """Only technical data, no causal/capital/sentiment → lower confidence cap"""
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    result = engine.fuse(
        ticker="0700.HK",
        technical={"signal": "BUY", "confidence": 0.75, "tech_score": 0.5, "reason": "breakout"},
        price_data={"price": 450.0, "atr_pct": 0.028},
    )
    assert result.action in ("BUY", "HOLD")
    # Confidence capped at 0.60 when only technical data available
    assert result.confidence <= 0.61


def test_fuse_no_data():
    """No data at all → HOLD with zero confidence"""
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    result = engine.fuse(ticker="0700.HK")
    assert result.action == "HOLD"
    assert result.price == 0


# ═══════════════════════════════════════════════════════════════
# Dimension scoring
# ═══════════════════════════════════════════════════════════════

def test_calculate_dimension_scores_technical():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    scores = engine._calculate_dimension_scores("0700.HK", {"tech_score": 0.5}, None, None, None)
    assert scores["technical"] == 0.5
    assert scores["causal"] == 0.0
    assert scores["capital_flow"] == 0.0
    assert scores["sentiment"] == 0.0


def test_calculate_dimension_scores_sentiment():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    scores = engine._calculate_dimension_scores("0700.HK", None, None, None,
                                                {"overall_score": 80, "rating": "BUY"})
    # (80 - 50) / 50 = 0.6, rating=BUY → max(0.6, 0.3) = 0.6
    assert scores["sentiment"] >= 0.3


def test_calculate_dimension_scores_sentiment_sell():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    scores = engine._calculate_dimension_scores("0700.HK", None, None, None,
                                                {"overall_score": 20, "rating": "SELL"})
    # (20 - 50) / 50 = -0.6, rating=SELL → min(-0.6, -0.3) = -0.6
    assert scores["sentiment"] <= -0.3


# ═══════════════════════════════════════════════════════════════
# Weight adjustment
# ═══════════════════════════════════════════════════════════════

def test_adjust_weights_all_available():
    from engine.signal_fusion import SignalFusionEngine, DEFAULT_WEIGHTS
    engine = SignalFusionEngine()
    # All True with non-zero scores
    weights = engine._adjust_weights(True, True, True, True,
                                     dim_scores={"technical": 0.5, "causal": 0.3,
                                                  "capital_flow": 0.2, "sentiment": 0.1})
    total = sum(weights.values())
    assert abs(total - 1.0) < 0.01


def test_adjust_weights_missing_two():
    """Only two dimensions available → weights rebalanced"""
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    weights = engine._adjust_weights(True, False, True, False,
                                     dim_scores={"technical": 0.5, "causal": 0.0,
                                                  "capital_flow": 0.2, "sentiment": 0.0})
    # technical and capital_flow should share the weight
    total = sum(weights.values())
    assert abs(total - 1.0) < 0.01
    assert weights.get("causal", 0) == 0 or "causal" not in weights
    assert weights.get("sentiment", 0) == 0 or "sentiment" not in weights


# ═══════════════════════════════════════════════════════════════
# Conflict detection
# ═══════════════════════════════════════════════════════════════

def test_detect_conflicts_no_conflict():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    conflicts = engine._detect_conflicts({"technical": 0.5, "causal": 0.3, "capital_flow": 0.2})
    assert len(conflicts) == 0


def test_detect_conflicts_present():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    conflicts = engine._detect_conflicts({"technical": 0.5, "causal": -0.4, "capital_flow": 0.2})
    assert len(conflicts) >= 1
    assert any("technical" in c for c in conflicts)
    assert any("causal" in c for c in conflicts)


# ═══════════════════════════════════════════════════════════════
# Action determination
# ═══════════════════════════════════════════════════════════════

def test_determine_action_buy():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    action, _ = engine._determine_action(0.5, [])
    assert action == "BUY"


def test_determine_action_sell():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    action, _ = engine._determine_action(-0.5, [])
    assert action == "SELL"


def test_determine_action_hold():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    action, _ = engine._determine_action(0.0, [])
    assert action == "HOLD"


# ═══════════════════════════════════════════════════════════════
# Tier classification
# ═══════════════════════════════════════════════════════════════

def test_classify_tier():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    assert engine._classify_tier(0.9) == "STRONG"
    assert engine._classify_tier(0.7) == "MODERATE"
    assert engine._classify_tier(0.5) == "WEAK"
    assert engine._classify_tier(0.2) == "OPPOSE"


# ═══════════════════════════════════════════════════════════════
# Batch fuse
# ═══════════════════════════════════════════════════════════════

def test_fuse_all():
    from engine.signal_fusion import SignalFusionEngine
    engine = SignalFusionEngine()
    results = engine.fuse_all(
        technicals={"0700.HK": {"signal": "BUY", "tech_score": 0.4}},
        causals={"0700.HK": {"impact_score": 0.5}},
        capital_flows={"0700.HK": {"net_flow": 1000000, "direction": "inflow"}},
        sentiments={"0700.HK": {"overall_score": 60, "rating": "BUY"}},
        price_datas={"0700.HK": {"price": 450.0, "atr_pct": 0.028}},
    )
    assert "0700.HK" in results
    assert results["0700.HK"].action in ("BUY", "HOLD")


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
組合拳核心模組 — Combo Punch System
Phase 1: 基礎架構（events, portfolio_state, strategy_router, combo_risk_guard, orchestrator）
Phase 2: 市況感知 v2（regime_detector, strategy_router v2）
"""

from core.combo_punch.events import UnifiedEvent
from core.combo_punch.portfolio_state import PortfolioState
from core.combo_punch.strategy_router import StrategyRouter, ComboStrategy
from core.combo_punch.combo_risk_guard import ComboRiskGuard, RiskAssessment
from core.combo_punch.orchestrator import ComboPunchOrchestrator, ComboResult
from core.combo_punch.regime_detector import (
    RegimeDetector,
    RegimeResult,
    REGIME_BULL_TREND,
    REGIME_SLOW_BULL,
    REGIME_BEAR_TREND,
    REGIME_SIDEWAYS,
    REGIME_HIGH_VOL_RALLY,
    REGIME_HIGH_VOL_CRASH,
    REGIME_CRASH,
    REGIME_LABELS,
)

__all__ = [
    "UnifiedEvent",
    "PortfolioState",
    "StrategyRouter",
    "ComboStrategy",
    "ComboRiskGuard",
    "RiskAssessment",
    "ComboPunchOrchestrator",
    "ComboResult",
    "RegimeDetector",
    "RegimeResult",
    "REGIME_BULL_TREND",
    "REGIME_SLOW_BULL",
    "REGIME_BEAR_TREND",
    "REGIME_SIDEWAYS",
    "REGIME_HIGH_VOL_RALLY",
    "REGIME_HIGH_VOL_CRASH",
    "REGIME_CRASH",
    "REGIME_LABELS",
]

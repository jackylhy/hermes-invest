#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regime Detection & Strategy Switching Module
=============================================
Core module for 5-Regime Dynamic Switching investment system.
Based on backtest results: +146.47% total, 25.37% annualized, MaxDD 26.3%, Sharpe 1.11
"""

from .config import (
    INITIAL_CAPITAL,
    COMMISSION_PER_SIDE,
    DEPLOYMENT_RATIO,
    RISK_FREE_RATE,
    SHARES_PER_LOT,
    MAX_POSITIONS,
    TICKERS,
    REGIME_BULL_TRENDING,
    REGIME_BULL_VOLATILE,
    REGIME_BEAR_TRENDING,
    REGIME_BEAR_VOLATILE,
    REGIME_RANGE_BOUND,
    REGIME_STRATEGY_MAP,
    REGIME_LABELS,
)

from .detector import RegimeDetector, detect_regime, detect_regime_2
from .multifactor import compute_mf_scores, get_top_n, compute_mf_scores_detailed
from .strategies import StrategyExecutor

__all__ = [
    "INITIAL_CAPITAL", "COMMISSION_PER_SIDE", "DEPLOYMENT_RATIO",
    "RISK_FREE_RATE", "SHARES_PER_LOT", "MAX_POSITIONS", "TICKERS",
    "REGIME_BULL_TRENDING", "REGIME_BULL_VOLATILE",
    "REGIME_BEAR_TRENDING", "REGIME_BEAR_VOLATILE", "REGIME_RANGE_BOUND",
    "REGIME_STRATEGY_MAP", "REGIME_LABELS",
    "RegimeDetector", "detect_regime", "detect_regime_2",
    "compute_mf_scores", "get_top_n", "compute_mf_scores_detailed",
    "StrategyExecutor",
]

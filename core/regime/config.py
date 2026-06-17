#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
System Configuration — 5-Regime Dynamic Switching
=================================================
All parameters matching the backtest_with_regime_switching.py system
that produced: +146.47% total, 25.37% annualized, MaxDD 26.3%, Sharpe 1.11

Cost model: Commission 0.15% + stamp duty 0.1% per side = 0.25% total
"""

# ═══════════════════════════════════════════════════════
# FINANCIAL PARAMETERS
# ═══════════════════════════════════════════════════════
INITIAL_CAPITAL = 100_000.0       # HKD
COMMISSION_PER_SIDE = 0.0025      # 0.25% per side (0.15% fee + 0.1% stamp)
DEPLOYMENT_RATIO = 0.90           # Deploy 90% of capital
RISK_FREE_RATE = 0.02             # 2% annual
SHARES_PER_LOT = 100              # HK stock lot size
MAX_POSITIONS = 3                 # Maximum concurrent positions

# ═══════════════════════════════════════════════════════
# STOCK UNIVERSE
# ═══════════════════════════════════════════════════════
TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]

TICKER_NAMES = {
    "0700.HK": "Tencent",
    "3690.HK": "Meituan",
    "0388.HK": "HKEX",
    "0005.HK": "HSBC",
}

# Yahoo data file mapping
TICKER_FILES = {
    "0700.HK": "0700_HK_2022_2025.parquet",
    "3690.HK": "3690_HK_2022_2025.parquet",
    "0388.HK": "0388_HK_2022_2025.parquet",
    "0005.HK": "0005_HK_2022_2025.parquet",
}

# ═══════════════════════════════════════════════════════
# REGIME DEFINITIONS
# ═══════════════════════════════════════════════════════
# Based on observable indicators (no lookahead):
#
# BULL_TRENDING:  index > 200MA AND 50MA > 200MA AND vol < 25th pct
# BULL_VOLATILE:  index > 200MA AND vol > 75th pct
# BEAR_TRENDING:  index < 200MA AND 50MA < 200MA
# BEAR_VOLATILE:  index < 200MA AND vol > 75th pct
# RANGE_BOUND:    crossing 200MA, ADX < 20

REGIME_BULL_TRENDING = "BULL_TRENDING"
REGIME_BULL_VOLATILE = "BULL_VOLATILE"
REGIME_BEAR_TRENDING = "BEAR_TRENDING"
REGIME_BEAR_VOLATILE = "BEAR_VOLATILE"
REGIME_RANGE_BOUND = "RANGE_BOUND"

REGIME_ORDER = [
    REGIME_BULL_TRENDING, REGIME_BULL_VOLATILE,
    REGIME_BEAR_TRENDING, REGIME_BEAR_VOLATILE,
    REGIME_RANGE_BOUND,
]

# ═══════════════════════════════════════════════════════
# STRATEGY ASSIGNMENT PER REGIME
# ═══════════════════════════════════════════════════════
REGIME_STRATEGY_MAP = {
    REGIME_BULL_TRENDING:  "multifactor_bps30",    # Maximize returns + 30% BPS
    REGIME_BULL_VOLATILE:  "multifactor_bps10",    # Bullish but reduce options risk
    REGIME_RANGE_BOUND:    "rsi_mr_bps5",          # Mean reversion works in ranges
    REGIME_BEAR_TRENDING:  "cash",                 # Capital preservation
    REGIME_BEAR_VOLATILE:  "ma_crossover_minimal", # Trend-following with strict exits
}

# ═══════════════════════════════════════════════════════
# REGIME LABELS (with emoji)
# ═══════════════════════════════════════════════════════
REGIME_LABELS = {
    REGIME_BULL_TRENDING: "Bull Trending 📈 (low vol)",
    REGIME_BULL_VOLATILE: "Bull Volatile ⚡🟢",
    REGIME_BEAR_TRENDING: "Bear Trending 📉",
    REGIME_BEAR_VOLATILE: "Bear Volatile ⚡🔴",
    REGIME_RANGE_BOUND:   "Range-Bound ↔️",
}

# ═══════════════════════════════════════════════════════
# MULTI-FACTOR WEIGHTS
# ═══════════════════════════════════════════════════════
# momentum 40% + trend 30% + low-vol 30%
MF_MOMENTUM_WEIGHT = 0.40
MF_TREND_WEIGHT = 0.30
MF_LOWVOL_WEIGHT = 0.30

# ═══════════════════════════════════════════════════════
# BPS (Bull Put Spread) PARAMETERS
# ═══════════════════════════════════════════════════════
BPS_OTM_PCT = 0.95        # Short put at 95% of spot
BPS_FAR_OTM_PCT = 0.90    # Long put at 90% of spot
BPS_DTE = 30              # Days to expiration

# ═══════════════════════════════════════════════════════
# REGIME DETECTION THRESHOLDS
# ═══════════════════════════════════════════════════════
MA_FAST = 50               # Fast MA period
MA_SLOW = 200              # Slow MA period (trend reference)
ADX_THRESHOLD = 20         # Below this = range-bound
VOL_LOOKBACK = 252         # Lookback for vol percentile
VOL_HIGH_PCT = 75          # Above this = high volatility
VOL_LOW_PCT = 25           # Below this = low volatility
RSI_PERIOD = 14            # RSI calculation period

# ═══════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "yahoo"
REPORTS_DIR = PROJECT_ROOT / "reports"
REGIME_REPORTS_DIR = REPORTS_DIR / "regime_trader"

# Ensure dirs exist
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
REGIME_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

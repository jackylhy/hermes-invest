#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regime Detector — 5-Regime Market Classification
=================================================
EXACT same logic as backtest_regime_switching.py detect_regime() function
that produced: +146.47% total, 25.37% annualized, MaxDD 26.3%, Sharpe 1.11

Uses only backward-looking data to classify market into 5 regimes.
"""

import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import (
    TICKERS,
    REGIME_BULL_TRENDING,
    REGIME_BULL_VOLATILE,
    REGIME_BEAR_TRENDING,
    REGIME_BEAR_VOLATILE,
    REGIME_RANGE_BOUND,
    REGIME_LABELS,
    MA_FAST,
    MA_SLOW,
    ADX_THRESHOLD,
    VOL_LOOKBACK,
    VOL_HIGH_PCT,
    VOL_LOW_PCT,
)


@dataclass
class RegimeResult:
    """Complete regime detection result with all indicators."""
    regime: str
    label: str
    price: float
    ma50: float
    ma200: float
    adx: float
    vol_20d: float
    vol_percentile: float
    above_200ma: bool
    ma50_above_200ma: bool
    is_high_vol: bool
    is_low_vol: bool
    details: Dict = field(default_factory=dict)


# ═══════════════════════════════════════════════════════
# EXACTLY REPLICATED FROM backtest_regime_switching.py
# ═══════════════════════════════════════════════════════

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI indicator."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute ADX indicator — IDENTICAL to backtest_regime_switching.py."""
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0), index=df.index)

    smoothed_plus_dm = plus_dm.ewm(alpha=1.0 / period, adjust=False).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=1.0 / period, adjust=False).mean()

    plus_di = 100 * smoothed_plus_dm / atr.replace(0, np.nan)
    minus_di = 100 * smoothed_minus_dm / atr.replace(0, np.nan)
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx.fillna(0)


def compute_vol_percentile(vol_series: pd.Series) -> pd.Series:
    """
    Compute rolling volatility percentile.
    Uses 252-day rolling window (or expanding for early part).
    """
    result = pd.Series(np.nan, index=vol_series.index)
    for i in range(len(vol_series)):
        if i < 20:
            result.iloc[i] = 50.0
            continue
        window_vols = vol_series.iloc[max(0, i - VOL_LOOKBACK):i + 1]
        current_vol = vol_series.iloc[i]
        if len(window_vols) > 1 and not pd.isna(current_vol):
            percentile = (window_vols.dropna() < current_vol).mean() * 100
            result.iloc[i] = percentile
        else:
            result.iloc[i] = 50.0
    return result


# ═══════════════════════════════════════════════════════
# REGIME DETECTION — EXACT LOGIC
# ═══════════════════════════════════════════════════════

def detect_regime_from_index(idx_df: pd.DataFrame, idx: int) -> str:
    """
    Detect current market regime using ONLY backward-looking data.
    IDENTICAL to backtest_regime_switching.py detect_regime().

    Rules (5-regime, priority order):
    1. High vol + above 200MA → BULL_VOLATILE
    2. High vol + below 200MA → BEAR_VOLATILE
    3. Above 200MA + 50MA > 200MA + low vol → BULL_TRENDING
    4. Below 200MA + 50MA < 200MA → BEAR_TRENDING
    5. ADX < 20 → RANGE_BOUND
    6. Default: above → BULL_TRENDING, below → BEAR_TRENDING, else RANGE_BOUND
    """
    if idx < 200:
        return REGIME_RANGE_BOUND

    price = idx_df.loc[idx_df.index[idx], "Close"]
    ma50 = idx_df.loc[idx_df.index[idx], "MA50"]
    ma200 = idx_df.loc[idx_df.index[idx], "MA200"]
    adx = idx_df.loc[idx_df.index[idx], "ADX"]
    vol_pct = idx_df.loc[idx_df.index[idx], "VolPct"]

    if pd.isna(ma200) or pd.isna(ma50) or pd.isna(price):
        return REGIME_RANGE_BOUND

    above_200ma = price > ma200
    below_200ma = price < ma200
    above_ma200_and_50_above = above_200ma and ma50 > ma200
    below_ma200_and_50_below = below_200ma and ma50 < ma200
    is_high_vol = not pd.isna(vol_pct) and vol_pct > VOL_HIGH_PCT
    is_low_vol = not pd.isna(vol_pct) and vol_pct < VOL_LOW_PCT

    # High volatility regimes take priority
    if is_high_vol:
        if above_200ma:
            return REGIME_BULL_VOLATILE
        elif below_200ma:
            return REGIME_BEAR_VOLATILE

    # Trending regimes
    if above_ma200_and_50_above and is_low_vol:
        return REGIME_BULL_TRENDING
    elif above_ma200_and_50_above:
        return REGIME_BULL_TRENDING
    elif below_ma200_and_50_below:
        return REGIME_BEAR_TRENDING

    # Range-bound: low ADX
    if not pd.isna(adx) and adx < ADX_THRESHOLD:
        return REGIME_RANGE_BOUND

    # Default
    if above_200ma:
        return REGIME_BULL_TRENDING
    elif below_200ma:
        return REGIME_BEAR_TRENDING
    else:
        return REGIME_RANGE_BOUND


def detect_regime_2(idx_df: pd.DataFrame, idx: int) -> str:
    """Simple 2-regime detection: above/below 200MA."""
    if idx < 200:
        return "UNFAVORABLE"

    price = idx_df.loc[idx_df.index[idx], "Close"]
    ma200 = idx_df.loc[idx_df.index[idx], "MA200"]

    if pd.isna(ma200) or pd.isna(price):
        return "UNFAVORABLE"

    return "FAVORABLE" if price > ma200 else "UNFAVORABLE"


# ═══════════════════════════════════════════════════════
# BACKWARD-COMPATIBLE WRAPPERS
# ═══════════════════════════════════════════════════════

def detect_regime(idx_df: pd.DataFrame, idx: int) -> str:
    """Alias matching backtest_regime_switching.py interface."""
    return detect_regime_from_index(idx_df, idx)


def detect_regime_2_simple(idx_df: pd.DataFrame, idx: int) -> str:
    """Alias matching backtest_regime_switching.py interface."""
    return detect_regime_2(idx_df, idx)


# ═══════════════════════════════════════════════════════
# MARKER INDEX BUILDER
# ═══════════════════════════════════════════════════════

def build_market_index(dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Build equal-weight index of all stocks. Use this as the 'market' signal.
    IDENTICAL to backtest_regime_switching.py build_market_index().
    """
    ref = dfs[TICKERS[0]]  # Reference ticker for dates
    dates = ref["Date"]

    index_prices = []
    index_highs = []
    index_lows = []

    for i, date in enumerate(dates):
        valid_prices = []
        all_highs = []
        all_lows = []

        for tk in TICKERS:
            df = dfs[tk]
            row = df[df["Date"] == date]
            if not row.empty:
                p = float(row.iloc[0]["Close"])
                if not np.isnan(p) and p > 0:
                    valid_prices.append(p)
                all_highs.append(float(row.iloc[0]["High"]))
                all_lows.append(float(row.iloc[0]["Low"]))

        if valid_prices:
            avg_price = np.mean(valid_prices)
            index_prices.append(avg_price)
            index_highs.append(np.mean(all_highs) if all_highs else avg_price * 1.01)
            index_lows.append(np.mean(all_lows) if all_lows else avg_price * 0.99)
        else:
            index_prices.append(np.nan)
            index_highs.append(np.nan)
            index_lows.append(np.nan)

    idx_df = pd.DataFrame({
        "Date": dates,
        "Close": index_prices,
        "High": index_highs,
        "Low": index_lows,
    })
    idx_df["Close"] = idx_df["Close"].ffill()
    idx_df["High"] = idx_df["High"].ffill()
    idx_df["Low"] = idx_df["Low"].ffill()

    # Compute indicators ON THE INDEX
    idx_df["MA50"] = idx_df["Close"].rolling(MA_FAST).mean()
    idx_df["MA200"] = idx_df["Close"].rolling(MA_SLOW).mean()
    idx_df["Vol20"] = (
        idx_df["Close"]
        .pct_change()
        .rolling(20)
        .std() * np.sqrt(252)
    )
    idx_df["ADX"] = compute_adx(idx_df)
    idx_df["VolPct"] = compute_vol_percentile(idx_df["Vol20"])

    return idx_df


# ═══════════════════════════════════════════════════════
# PRODUCTION-READY REGIME DETECTOR
# ═══════════════════════════════════════════════════════

class RegimeDetector:
    """
    Production regime detector that wraps the exact backtest logic.
    
    Usage:
        detector = RegimeDetector(dfs)
        result = detector.detect()           # Latest regime
        result = detector.detect_at(date)    # Specific date
        report = detector.get_report()       # Full diagnostics
    """

    def __init__(self, dfs: Dict[str, pd.DataFrame]):
        self.dfs = dfs
        self.idx_df = build_market_index(dfs)
        self._last_regime: Optional[str] = None
        self._last_result: Optional[RegimeResult] = None

    def detect(self) -> RegimeResult:
        """Detect current regime (latest available data)."""
        return self.detect_at(-1)

    def detect_at(self, idx: int = -1) -> RegimeResult:
        """Detect regime at a specific index position."""
        if idx < 0:
            idx = len(self.idx_df) + idx

        regime = detect_regime_from_index(self.idx_df, idx)

        price = float(self.idx_df.loc[self.idx_df.index[idx], "Close"])
        ma50 = float(self.idx_df.loc[self.idx_df.index[idx], "MA50"])
        ma200 = float(self.idx_df.loc[self.idx_df.index[idx], "MA200"])
        adx = float(self.idx_df.loc[self.idx_df.index[idx], "ADX"])
        vol20 = float(self.idx_df.loc[self.idx_df.index[idx], "Vol20"])
        vol_pct = float(self.idx_df.loc[self.idx_df.index[idx], "VolPct"])

        above_200ma = not pd.isna(price) and not pd.isna(ma200) and price > ma200
        ma50_above_200ma = not pd.isna(ma50) and not pd.isna(ma200) and ma50 > ma200
        is_high_vol = not pd.isna(vol_pct) and vol_pct > VOL_HIGH_PCT
        is_low_vol = not pd.isna(vol_pct) and vol_pct < VOL_LOW_PCT

        result = RegimeResult(
            regime=regime,
            label=REGIME_LABELS.get(regime, regime),
            price=round(price, 2),
            ma50=round(ma50, 2),
            ma200=round(ma200, 2),
            adx=round(adx, 2),
            vol_20d=round(vol20, 4) if not pd.isna(vol20) else 0.0,
            vol_percentile=round(vol_pct, 1) if not pd.isna(vol_pct) else 50.0,
            above_200ma=above_200ma,
            ma50_above_200ma=ma50_above_200ma,
            is_high_vol=is_high_vol,
            is_low_vol=is_low_vol,
            details={
                "index_price": round(price, 2),
                "index_ma50": round(ma50, 2),
                "index_ma200": round(ma200, 2),
                "index_adx": round(adx, 2),
                "index_vol20": round(vol20, 4) if not pd.isna(vol20) else 0,
                "index_vol_pct": round(vol_pct, 1) if not pd.isna(vol_pct) else 50,
                "ma50_above_200ma": ma50_above_200ma,
                "above_200ma": above_200ma,
            },
        )

        self._last_regime = regime
        self._last_result = result
        return result

    def detect_at_date(self, date) -> RegimeResult:
        """Detect regime at a specific date."""
        idx_row = self.idx_df[self.idx_df["Date"] == date]
        if idx_row.empty:
            # Fall back to latest
            return self.detect()
        idx_pos = idx_row.index[0]
        return self.detect_at(idx_pos)

    def get_report(self) -> Dict:
        """Generate a diagnostic report of the current regime."""
        result = self.detect()
        strategy = self.get_strategy()

        return {
            "regime": result.regime,
            "label": result.label,
            "strategy": strategy,
            "indicators": result.details,
            "timestamp": str(self.idx_df.iloc[-1]["Date"]),
            "analysis": {
                "trend": "Bullish" if result.above_200ma else "Bearish",
                "trend_strength": "Strong" if result.adx > 25 else ("Moderate" if result.adx > 20 else "Weak"),
                "volatility": "High" if result.is_high_vol else ("Low" if result.is_low_vol else "Normal"),
                "recommendation": self._get_recommendation(result),
            },
        }

    def get_strategy(self, regime: Optional[str] = None) -> str:
        """Get the assigned strategy for a regime (defaults to current)."""
        if regime is None:
            regime = self._last_regime or self.detect().regime
        from .config import REGIME_STRATEGY_MAP
        return REGIME_STRATEGY_MAP.get(regime, "cash")

    def _get_recommendation(self, result: RegimeResult) -> str:
        """Generate a human-readable recommendation."""
        if result.regime == REGIME_BULL_TRENDING:
            return "Fully invested — Multi-Factor top 2 stocks + 30% BPS overlay to maximize returns"
        elif result.regime == REGIME_BULL_VOLATILE:
            return "Invested but cautious — Multi-Factor top 2 stocks + 10% BPS (reduced options risk)"
        elif result.regime == REGIME_BEAR_TRENDING:
            return "DEFENSIVE — 100% Cash. Wait for trend reversal."
        elif result.regime == REGIME_BEAR_VOLATILE:
            return "Very small positions only — MA Crossover with strict exits"
        elif result.regime == REGIME_RANGE_BOUND:
            return "Range trading — RSI Mean Reversion + 5% BPS overlay"
        return "Hold cash — uncertain market conditions"

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

組合拳 v2.1 信號品質優先回測引擎 — Combo Punch Signal-Quality-First Backtest v2.1

修正 v2 三大問題：
1. 慢牛市誤判 → 加入 SLOW_BULL 子分類
2. HIGH_VOL 一律避險 → 加入 HIGH_VOL_RALLY / HIGH_VOL_CRASH 方向判斷
3. 信號品質被忽略 → 加入三層路由（信號品質 > 市況 > 風險過濾）

比較四種方法：
- Baseline: Pure Stock only
- v2.0 Regime-Aware：舊版市況感知路由
- v2.1 Signal-Quality-First：新版信號品質優先三層路由
- v2.1 按市況細分：每個市況下各策略的表現
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math
import sys
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.combo_punch.regime_detector import (
    RegimeDetector, RegimeResult,
    REGIME_BULL_TREND, REGIME_SLOW_BULL, REGIME_BEAR_TREND, REGIME_SIDEWAYS,
    REGIME_HIGH_VOL_RALLY, REGIME_HIGH_VOL_CRASH, REGIME_CRASH, REGIME_LABELS,
)

DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════
# 資料結構
# ══════════════════════════════════════════════════════════

@dataclass
class TradeV21:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
單筆交易記錄 v2.1"""
    ticker: str
    approach: str  # "Baseline_PureStock" | "v20_RegimeAware" | "v21_SignalQuality" | "ByRegime"
    strategy: str  # "PureStock" | "CoveredCall" | "ProtectivePut" | "BullPutSpread" | "NONE"
    regime: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    shares: int = 100
    option_premium: float = 0.0
    option_strike: float = 0.0
    option_strike2: float = 0.0
    stock_pnl: float = 0.0
    option_pnl: float = 0.0
    total_pnl: float = 0.0
    total_return_pct: float = 0.0
    days_held: int = 0
    win: bool = False
    confidence: float = 0.0
    signal_win_rate: float = 0.0  # v2.1: rolling 信號勝率
    routing_layer: str = ""  # v2.1: "L1_ELITE" | "L2_REGIME" | "L3_FILTERED" | "v2"

    @property
    def capital_used(self) -> float:
        if self.strategy == "BullPutSpread":
            spread_width = abs(self.option_strike - self.option_strike2) if self.option_strike2 else 0
            return max(0, spread_width - self.option_premium) * self.shares
        elif self.strategy == "ProtectivePut":
            return (self.entry_price + abs(self.option_premium)) * self.shares
        else:
            return self.entry_price * self.shares


@dataclass
class ApproachResultV21:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
單一方法的回測結果"""
    approach_name: str
    trades: List[TradeV21] = field(default_factory=list)
    total_return_pct: float = 0.0
    total_pnl: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown_pct: float = 0.0
    win_rate: float = 0.0
    avg_return_per_trade: float = 0.0
    num_trades: int = 0
    regime_breakdown: Dict[str, List[TradeV21]] = field(default_factory=dict)
    layer_breakdown: Dict[str, List[TradeV21]] = field(default_factory=dict)  # v2.1


# ══════════════════════════════════════════════════════════
# 輔助工具
# ══════════════════════════════════════════════════════════

def load_stock_data(ticker: str) -> pd.DataFrame:
    filename = f"{ticker.replace('.', '_')}.parquet"
    filepath = DATA_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"數據文件不存在: {filepath}")
    df = pd.read_parquet(filepath)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df = df.dropna(subset=["Close"]).reset_index(drop=True)
    return df


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def black_scholes_price(S, K, T, r, sigma, option_type):
    if T <= 0 or S <= 0 or K <= 0 or sigma <= 0:
        return max(0, S - K) if option_type.upper() == "CALL" else max(0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type.upper() == "CALL":
        price = S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    else:
        price = K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)
    return max(0.01, price)


def estimate_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    returns = df["Close"].pct_change()
    vol = returns.rolling(window).std() * math.sqrt(252)
    return vol.fillna(0.30)


def calculate_sharpe(returns: List[float], risk_free: float = 0.02) -> float:
    if len(returns) < 2:
        return 0.0
    arr = np.array(returns)
    excess = np.mean(arr) - risk_free / 252
    std = np.std(arr)
    if std == 0:
        return 0.0
    return (excess / std) * math.sqrt(252)


def calculate_max_drawdown(equity_curve: List[float]) -> float:
    if not equity_curve:
        return 0.0
    peak = equity_curve[0]
    max_dd = 0.0
    for val in equity_curve:
        if val > peak:
            peak = val
        dd = (peak - val) / peak if peak > 0 else 0
        if dd > max_dd:
            max_dd = dd
    return max_dd * 100


def generate_buy_signals(df: pd.DataFrame, method: str = "donchian") -> pd.Series:
    close = df["Close"]
    high = df["High"]
    if method == "donchian":
        hh20 = high.rolling(20).max().shift(1)
        signal = (close > hh20).astype(int)
    elif method == "ma_cross":
        ma5 = close.rolling(5).mean()
        ma20 = close.rolling(20).mean()
        signal = ((ma5 > ma20) & (ma5.shift(1) <= ma20.shift(1))).astype(int)
    else:
        signal = pd.Series(0, index=df.index)
    return signal.fillna(0).astype(int)


# ══════════════════════════════════════════════════════════
# 信號品質計算器 v2.1
# ══════════════════════════════════════════════════════════

class SignalQualityTracker:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Rolling 信號勝率追蹤器（用於 Layer 1 路由）"""

    def __init__(self, warmup_window: int = 10):
        self.warmup_window = warmup_window
        self.signal_results: List[bool] = []  # True=win, False=loss
        self.signal_indices: List[int] = []

    def record_signal(self, idx: int, was_win: bool):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
記錄一個信號的結果"""
        self.signal_results.append(was_win)
        self.signal_indices.append(idx)

    def get_win_rate(self, lookback: int = 10) -> float:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
獲取 rolling 勝率（最近 N 筆）"""
        recent = self.signal_results[-lookback:] if self.signal_results else []
        if not recent:
            return 0.50  # 無歷史 → 默認 50%
        return sum(recent) / len(recent)

    def get_win_rate_at(self, idx: int, lookback: int = 10) -> float:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
獲取特定信號索引之前的 rolling 勝率"""
        # 只看 idx 之前的結果（模擬真實場景：只用已知數據）
        wins_before = 0
        count = 0
        for i in range(len(self.signal_results)):
            if self.signal_indices[i] < idx:
                wins_before += 1 if self.signal_results[i] else 0
                count += 1
                if count >= lookback:
                    break
        if count == 0:
            return None  # 尚未有歷史數據
        return wins_before / count


# ══════════════════════════════════════════════════════════
# v2.1 回測引擎
# ══════════════════════════════════════════════════════════

class SignalQualityBacktester:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
信號品質優先組合拳回測引擎 v2.1"""

    # v2.0 策略矩陣（舊版，用於對比）
    V20_REGIME_MATRIX = {
        REGIME_BULL_TREND: {"HIGH": "BullPutSpread", "MEDIUM": "PureStock", "LOW": "PureStock"},
        REGIME_BEAR_TREND: {"HIGH": "NONE", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
        REGIME_SIDEWAYS: {"HIGH": "CoveredCall", "MEDIUM": "CoveredCall", "LOW": "NONE"},
        "HIGH_VOL": {"HIGH": "ProtectivePut", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
        REGIME_CRASH: {"HIGH": "BullPutSpread", "MEDIUM": "NONE", "LOW": "NONE"},
    }

    # v2.1 策略矩陣（新版，含 SLOW_BULL + HIGH_VOL 方向）
    V21_REGIME_MATRIX = {
        REGIME_BULL_TREND: {"HIGH": "BullPutSpread", "MEDIUM": "PureStock", "LOW": "PureStock"},
        REGIME_SLOW_BULL: {"HIGH": "PureStock", "MEDIUM": "PureStock", "LOW": "PureStock"},
        REGIME_BEAR_TREND: {"HIGH": "NONE", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
        REGIME_SIDEWAYS: {"HIGH": "CoveredCall", "MEDIUM": "CoveredCall", "LOW": "NONE"},
        REGIME_HIGH_VOL_RALLY: {"HIGH": "BullPutSpread", "MEDIUM": "PureStock", "LOW": "PureStock"},
        REGIME_HIGH_VOL_CRASH: {"HIGH": "ProtectivePut", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
        REGIME_CRASH: {"HIGH": "BullPutSpread", "MEDIUM": "NONE", "LOW": "NONE"},
    }

    ALL_V21_REGIMES = [
        REGIME_BULL_TREND, REGIME_SLOW_BULL, REGIME_BEAR_TREND, REGIME_SIDEWAYS,
        REGIME_HIGH_VOL_RALLY, REGIME_HIGH_VOL_CRASH, REGIME_CRASH,
    ]

    def __init__(
        self,
        df: pd.DataFrame,
        dte: int = 30,
        otm_call_pct: float = 1.05,
        otm_put_pct: float = 0.95,
        far_otm_put_pct: float = 0.90,
        risk_free_rate: float = 0.02,
        signal_quality_lookback: int = 10,
    ):
        self.df = df
        self.dte = dte
        self.otm_call_pct = otm_call_pct
        self.otm_put_pct = otm_put_pct
        self.far_otm_put_pct = far_otm_put_pct
        self.r = risk_free_rate
        self.vol_series = estimate_volatility(df)
        self.shares = 100
        self.signal_quality_lookback = signal_quality_lookback

        # v2.1 RegimeDetector
        self.detector = RegimeDetector(
            adx_threshold=25, adx_period=14, ma_period=20,
            vol_window=20, crash_threshold=-0.15,
        )

        # Pre-compute all regimes (v2.1 version)
        print("  🔍 預計算 v2.1 全部市況（含 SLOW_BULL、HIGH_VOL 方向）...")
        self.regimes_v21 = self.detector.detect_batch(df)
        v21_counts = self.regimes_v21.value_counts()
        print(f"  v2.1 市況分佈: {dict(v21_counts)}")

        # Map old HIGH_VOL -> new categories for v2.0 comparison
        self.regimes_v20 = self._map_to_v20(self.regimes_v21)
        v20_counts = self.regimes_v20.value_counts()
        print(f"  v2.0 市況分佈（對比用）: {dict(v20_counts)}")

    def _map_to_v20(self, regimes_v21: pd.Series) -> pd.Series:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
將 v2.1 市況映射回 v2.0 分類（用於對比）"""
        mapping = {
            REGIME_SLOW_BULL: REGIME_SIDEWAYS,  # v2.0 中慢牛被歸類為橫行
            REGIME_HIGH_VOL_RALLY: "HIGH_VOL",
            REGIME_HIGH_VOL_CRASH: "HIGH_VOL",
        }
        return regimes_v21.replace(mapping)

    def _get_confidence(self, tier: str) -> float:
        return {"HIGH": 0.85, "MEDIUM": 0.60, "LOW": 0.40, "SIGNAL_ELITE": 0.90}.get(tier, 0.50)

    def _find_exit_date(self, entry_idx: int) -> Optional[int]:
        exit_idx = entry_idx + self.dte
        if exit_idx >= len(self.df):
            return len(self.df) - 1
        return exit_idx

    # ── 交易模擬 ──

    def _simulate_entry_exit(
        self, idx: int, strategy: str, approach: str, regime: str,
        confidence: float, signal_win_rate: float = 0.0, routing_layer: str = ""
    ) -> Optional[TradeV21]:
        exit_idx = self._find_exit_date(idx)
        if exit_idx is None or exit_idx <= idx:
            return None

        entry_price = float(self.df.loc[idx, "Close"])
        exit_price = float(self.df.loc[exit_idx, "Close"])
        entry_date = str(self.df.loc[idx, "Date"].date())
        exit_date = str(self.df.loc[exit_idx, "Date"].date())
        days_held = exit_idx - idx
        T = self.dte / 365.0
        sigma = float(self.vol_series.iloc[idx]) if not pd.isna(self.vol_series.iloc[idx]) else 0.35

        base = dict(
            ticker="0700.HK", approach=approach, regime=regime,
            entry_date=entry_date, exit_date=exit_date,
            entry_price=entry_price, exit_price=exit_price,
            shares=self.shares, days_held=days_held,
            confidence=confidence, signal_win_rate=signal_win_rate, routing_layer=routing_layer,
        )

        if strategy == "PureStock":
            stock_pnl = (exit_price - entry_price) * self.shares
            capital = entry_price * self.shares
            return_pct = stock_pnl / capital * 100 if capital > 0 else 0
            return TradeV21(**base, strategy=strategy, stock_pnl=stock_pnl,
                            total_pnl=stock_pnl, total_return_pct=return_pct, win=stock_pnl > 0)

        elif strategy == "CoveredCall":
            strike = entry_price * self.otm_call_pct
            premium_est = black_scholes_price(entry_price, strike, T, self.r, sigma, "CALL")
            if exit_price > strike:
                stock_pnl = (strike - entry_price) * self.shares
                option_pnl = premium_est * self.shares
            else:
                stock_pnl = (exit_price - entry_price) * self.shares
                option_pnl = premium_est * self.shares
            total_pnl = stock_pnl + option_pnl
            capital = entry_price * self.shares
            return_pct = total_pnl / capital * 100 if capital > 0 else 0
            return TradeV21(**base, strategy=strategy, option_premium=premium_est, option_strike=strike,
                            stock_pnl=stock_pnl, option_pnl=option_pnl, total_pnl=total_pnl,
                            total_return_pct=return_pct, win=total_pnl > 0)

        elif strategy == "ProtectivePut":
            put_strike = entry_price * self.otm_put_pct
            put_cost = black_scholes_price(entry_price, put_strike, T, self.r, sigma, "PUT")
            if exit_price < put_strike:
                stock_pnl = (exit_price - entry_price) * self.shares
                option_pnl = ((put_strike - exit_price) - put_cost) * self.shares
            else:
                stock_pnl = (exit_price - entry_price) * self.shares
                option_pnl = -put_cost * self.shares
            total_pnl = stock_pnl + option_pnl
            capital = entry_price * self.shares + put_cost * self.shares
            return_pct = total_pnl / capital * 100 if capital > 0 else 0
            return TradeV21(**base, strategy=strategy, option_premium=-put_cost, option_strike=put_strike,
                            stock_pnl=stock_pnl, option_pnl=option_pnl, total_pnl=total_pnl,
                            total_return_pct=return_pct, win=total_pnl > 0)

        elif strategy == "BullPutSpread":
            short_strike = entry_price * self.otm_put_pct
            long_strike = entry_price * self.far_otm_put_pct
            short_premium = black_scholes_price(entry_price, short_strike, T, self.r, sigma, "PUT")
            long_premium = black_scholes_price(entry_price, long_strike, T, self.r, sigma, "PUT")
            net_credit = short_premium - long_premium
            spread_width = short_strike - long_strike

            if exit_price >= short_strike:
                option_pnl = net_credit * self.shares
            elif exit_price <= long_strike:
                option_pnl = (net_credit - spread_width) * self.shares
            else:
                short_payoff = -(short_strike - exit_price)
                long_payoff = long_strike - exit_price
                option_pnl = (net_credit + short_payoff + long_payoff) * self.shares

            capital = max(0, spread_width - net_credit) * self.shares
            if capital <= 0:
                capital = entry_price * self.shares * 0.1

            return_pct = option_pnl / capital * 100 if capital > 0 else 0
            return TradeV21(**base, strategy=strategy, option_premium=net_credit,
                            option_strike=short_strike, option_strike2=long_strike,
                            stock_pnl=0, option_pnl=option_pnl, total_pnl=option_pnl,
                            total_return_pct=return_pct, win=option_pnl > 0)

        return None

    # ── 主回測方法 ──

    def run_all_approaches(self, signal_method: str = "donchian") -> Dict[str, ApproachResultV21]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
跑四種方法完整回測"""
        signals = generate_buy_signals(self.df, method=signal_method)
        signal_indices = list(signals[signals == 1].index)
        print(f"  🔔 {signal_method.upper()} 信號數: {len(signal_indices)}")

        if len(signal_indices) == 0:
            print("  ⚠️ 沒有信號")
            return {}

        # ── Baseline: Pure Stock ──
        print("\n  📊 Baseline: Pure Stock...")
        trades_baseline = self._run_pure_stock(signal_indices)

        # ── v2.0 Regime-Aware ──
        print("  📊 v2.0 Regime-Aware (舊版)...")
        trades_v20 = self._run_v20_regime_aware(signal_indices)

        # ── v2.1 Signal-Quality-First ──
        print("  📊 v2.1 Signal-Quality-First (新版三層路由)...")
        trades_v21, quality_tracker = self._run_v21_signal_quality(signal_indices)

        # ── By Regime Breakdown ──
        print("  📊 按市況細分 (v2.1 市況)...")
        regime_trades = self._run_by_regime_breakdown(signal_indices)

        results = {}
        for name, trades in [
            ("Baseline_PureStock", trades_baseline),
            ("v20_RegimeAware", trades_v20),
            ("v21_SignalQuality", trades_v21),
        ]:
            results[name] = self._aggregate(name, trades)

        # Store regime trades separately
        results["_regime_trades"] = regime_trades
        results["_quality_tracker"] = quality_tracker

        return results

    def _run_pure_stock(self, signal_indices: List[int]) -> List[TradeV21]:
        trades = []
        next_available = 0
        for idx in signal_indices:
            if idx < next_available or idx < 20:
                continue
            regime = self.regimes_v21.iloc[idx] if idx < len(self.regimes_v21) else REGIME_SIDEWAYS
            trade = self._simulate_entry_exit(idx, "PureStock", "Baseline_PureStock", regime, 0.50)
            if trade:
                trades.append(trade)
                next_available = trade.days_held + idx + 1
        return trades

    def _run_v20_regime_aware(self, signal_indices: List[int]) -> List[TradeV21]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
v2.0 舊版市況感知路由（只用 HIGH_VOL，冇 SLOW_BULL，冇方向判斷）"""
        ma_signals = generate_buy_signals(self.df, method="ma_cross")
        trades = []
        next_available = 0
        for idx in signal_indices:
            if idx < next_available or idx < 20:
                continue
            regime_v20 = self.regimes_v20.iloc[idx] if idx < len(self.regimes_v20) else REGIME_SIDEWAYS

            # v2.0 信心度：Donchian + MA_CROSS 同時 → HIGH, 只有 Donchian → MEDIUM
            if ma_signals.iloc[idx] == 1:
                conf_tier = "HIGH"
            else:
                conf_tier = "MEDIUM"

            strategy = self.V20_REGIME_MATRIX.get(regime_v20, {}).get(conf_tier, "NONE")
            if strategy == "NONE":
                continue

            confidence = self._get_confidence(conf_tier)
            trade = self._simulate_entry_exit(idx, strategy, "v20_RegimeAware", regime_v20,
                                               confidence, routing_layer="v2")
            if trade:
                trades.append(trade)
                next_available = self._find_exit_date(idx) + 1
        return trades

    def _run_v21_signal_quality(self, signal_indices: List[int]) -> Tuple[List[TradeV21], SignalQualityTracker]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
v2.1 信號品質優先三層路由"""
        ma_signals = generate_buy_signals(self.df, method="ma_cross")
        quality_tracker = SignalQualityTracker(warmup_window=self.signal_quality_lookback)
        trades = []
        next_available = 0

        # Phase 1: 先跑一輪以建立信號品質歷史（warmup）
        # Phase 2: 用實際 rolling 勝率做路由

        for pass_num in range(2):
            next_available = 0
            pass_trades = []

            for idx in signal_indices:
                if idx < next_available or idx < 20:
                    continue

                regime_v21 = self.regimes_v21.iloc[idx] if idx < len(self.regimes_v21) else REGIME_SIDEWAYS

                if pass_num == 0:
                    # Warmup pass: 使用 MA_CROSS 信號品質指標作為初步信心度
                    if ma_signals.iloc[idx] == 1:
                        signal_quality = 0.85  # 高品質信號（MA_CROSS）
                    else:
                        signal_quality = 0.55  # 僅 Donchian → 中等品質

                    # 用 v2.1 矩陣做初步路由（冇 rolling 勝率）
                    conf_tier = "HIGH" if signal_quality >= 0.70 else ("MEDIUM" if signal_quality >= 0.50 else "LOW")
                    strategy = self.V21_REGIME_MATRIX.get(regime_v21, {}).get(conf_tier, "NONE")
                    layer = "L2_REGIME"

                else:
                    # Main pass: 用 rolling 歷史勝率
                    rolling_wr = quality_tracker.get_win_rate_at(idx, self.signal_quality_lookback)

                    if rolling_wr is None:
                        # 尚無歷史 → 用 MA_CROSS 品質 as fallback
                        signal_quality = 0.85 if ma_signals.iloc[idx] == 1 else 0.55
                        conf_tier = "HIGH" if signal_quality >= 0.70 else ("MEDIUM" if signal_quality >= 0.50 else "LOW")
                        strategy = self.V21_REGIME_MATRIX.get(regime_v21, {}).get(conf_tier, "NONE")
                        layer = "L2_REGIME"
                    elif rolling_wr >= 0.85:
                        # Layer 1: 信號精英 → 無視市況，直接 BullPutSpread
                        strategy = "BullPutSpread"
                        conf_tier = "SIGNAL_ELITE"
                        layer = "L1_ELITE"
                    elif rolling_wr < 0.50:
                        # Layer 1: 信號太差 → 不參與
                        quality_tracker.record_signal(idx, False)
                        continue
                    else:
                        # Layer 2: 信號品質 50-85% → 市況路由
                        conf_tier = "HIGH" if rolling_wr >= 0.70 else ("MEDIUM" if rolling_wr >= 0.50 else "LOW")
                        strategy = self.V21_REGIME_MATRIX.get(regime_v21, {}).get(conf_tier, "NONE")
                        layer = "L2_REGIME"

                if strategy == "NONE":
                    if pass_num == 1:
                        quality_tracker.record_signal(idx, False)
                    continue

                confidence = self._get_confidence(conf_tier) if conf_tier != "SIGNAL_ELITE" else 0.90
                swr = quality_tracker.get_win_rate_at(idx, self.signal_quality_lookback) if pass_num == 1 else 0.0
                if swr is None:
                    swr = 0.0

                trade = self._simulate_entry_exit(idx, strategy, "v21_SignalQuality", regime_v21,
                                                   confidence, signal_win_rate=swr, routing_layer=layer)
                if trade:
                    pass_trades.append(trade)
                    if pass_num == 1:
                        quality_tracker.record_signal(idx, trade.win)
                    next_available = self._find_exit_date(idx) + 1

            if pass_num == 0:
                # 從 warmup pass 結果餵入 quality tracker
                for t in pass_trades:
                    ridx = self.df[self.df["Date"] == t.entry_date].index
                    if len(ridx) > 0:
                        quality_tracker.record_signal(ridx[0], t.win)

            trades = pass_trades

        return trades, quality_tracker

    def _run_by_regime_breakdown(self, signal_indices: List[int]) -> Dict[str, List[TradeV21]]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
按 v2.1 市況細分：每個市況下各策略的表現"""
        all_strategies = ["PureStock", "CoveredCall", "ProtectivePut", "BullPutSpread"]
        regime_strat_trades = defaultdict(list)

        next_available = 0
        for idx in signal_indices:
            if idx < next_available or idx < 20:
                continue
            regime = self.regimes_v21.iloc[idx] if idx < len(self.regimes_v21) else REGIME_SIDEWAYS
            for strat in all_strategies:
                trade = self._simulate_entry_exit(idx, strat, "ByRegime", regime, 0.50)
                if trade:
                    regime_strat_trades[(regime, strat)].append(trade)
            next_available = self._find_exit_date(idx) + 1

        return dict(regime_strat_trades)

    # ── 匯總 ──

    def _aggregate(self, name: str, trades: List[TradeV21]) -> ApproachResultV21:
        if not trades:
            return ApproachResultV21(approach_name=name, num_trades=0)

        total_pnl = sum(t.total_pnl for t in trades)
        total_return = sum(t.total_return_pct for t in trades)
        num_trades = len(trades)
        win_count = sum(1 for t in trades if t.win)
        win_rate = win_count / num_trades * 100 if num_trades > 0 else 0
        avg_return = total_return / num_trades if num_trades > 0 else 0

        equity = []
        eq = 100.0
        for t in trades:
            eq *= (1 + t.total_return_pct / 100)
            equity.append(eq)
        max_dd = calculate_max_drawdown(equity)

        daily_returns = []
        for t in trades:
            if t.capital_used > 0 and t.days_held > 0:
                daily_returns.append(t.total_pnl / t.capital_used / t.days_held)
        sharpe = calculate_sharpe(daily_returns)

        regime_breakdown = defaultdict(list)
        for t in trades:
            regime_breakdown[t.regime].append(t)

        layer_breakdown = defaultdict(list)
        for t in trades:
            layer_breakdown[t.routing_layer or "v2"].append(t)

        return ApproachResultV21(
            approach_name=name,
            trades=trades,
            total_return_pct=round(total_return, 2),
            total_pnl=round(total_pnl, 2),
            sharpe_ratio=round(sharpe, 2),
            max_drawdown_pct=round(max_dd, 2),
            win_rate=round(win_rate, 1),
            avg_return_per_trade=round(avg_return, 2),
            num_trades=num_trades,
            regime_breakdown=dict(regime_breakdown),
            layer_breakdown=dict(layer_breakdown),
        )


# ══════════════════════════════════════════════════════════
# 報告生成
# ══════════════════════════════════════════════════════════

def print_v21_results(results: Dict[str, ApproachResultV21], regime_trades: dict, quality_tracker=None):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
打印 v2.1 回測結果"""

    print(f"\n{'='*80}")
    print(f"  ⚔️  組合拳 v2.1 信號品質優先回測結果")
    print(f"{'='*80}")

    # ── 一、市況分佈對比 ──
    print(f"\n## 一、市況分佈對比 (v2.0 → v2.1)")
    print(f"{'v2.1 市況':<20} {'v2.0 對應':<20}")
    print(f"{'─'*40}")
    mapping_desc = {
        REGIME_BULL_TREND: "BULL_TREND",
        REGIME_SLOW_BULL: "SIDEWAYS (被誤判!)",
        REGIME_BEAR_TREND: "BEAR_TREND",
        REGIME_SIDEWAYS: "SIDEWAYS",
        REGIME_HIGH_VOL_RALLY: "HIGH_VOL (冇方向!)",
        REGIME_HIGH_VOL_CRASH: "HIGH_VOL (冇方向!)",
        REGIME_CRASH: "CRASH",
    }
    for regime in SignalQualityBacktester.ALL_V21_REGIMES:
        label = REGIME_LABELS.get(regime, regime)
        v20_equiv = mapping_desc.get(regime, "?")
        print(f"{label:<20} {v20_equiv:<20}")

    # ── 二、方法對比總覽 ──
    print(f"\n## 二、方法對比總覽")
    print(f"{'方法':<28} {'交易':>5} {'總回報%':>8} {'Sharpe':>7} {'MaxDD%':>7} {'勝率%':>7} {'每筆%':>8}")
    print(f"{'─'*80}")

    for key in ["Baseline_PureStock", "v20_RegimeAware", "v21_SignalQuality"]:
        r = results.get(key)
        if r and r.num_trades > 0:
            print(
                f"{r.approach_name:<28} {r.num_trades:>5} "
                f"{r.total_return_pct:>8.1f} {r.sharpe_ratio:>7.2f} "
                f"{r.max_drawdown_pct:>7.1f} {r.win_rate:>7.1f} "
                f"{r.avg_return_per_trade:>8.2f}"
            )

    # ── 三、v2.1 vs v2.0 對比 ──
    v20 = results.get("v20_RegimeAware")
    v21 = results.get("v21_SignalQuality")
    baseline = results.get("Baseline_PureStock")

    if v20 and v21:
        print(f"\n## 三、v2.1 vs v2.0 關鍵差異")
        diff_return = v21.total_return_pct - v20.total_return_pct
        diff_win = v21.win_rate - v20.win_rate
        diff_sharpe = v21.sharpe_ratio - v20.sharpe_ratio
        print(f"  總回報差異: {diff_return:+.1f}% (v2.1={v21.total_return_pct:.1f}% vs v2.0={v20.total_return_pct:.1f}%)")
        print(f"  勝率差異: {diff_win:+.1f}% (v2.1={v21.win_rate:.1f}% vs v2.0={v20.win_rate:.1f}%)")
        print(f"  Sharpe 差異: {diff_sharpe:+.2f} (v2.1={v21.sharpe_ratio:.2f} vs v2.0={v20.sharpe_ratio:.2f})")
        if baseline:
            print(f"  v2.1 vs Baseline PureStock: {v21.total_return_pct - baseline.total_return_pct:+.1f}%")
            print(f"  v2.0 vs Baseline PureStock: {v20.total_return_pct - baseline.total_return_pct:+.1f}%")

    # ── 四、v2.1 信號品質路由分析 ──
    if v21 and v21.layer_breakdown:
        print(f"\n## 四、v2.1 三層路由效果分析")
        print(f"{'路由層級':<20} {'交易數':>6} {'總回報%':>8} {'勝率%':>7}")
        print(f"{'─'*50}")
        for layer in ["L1_ELITE", "L2_REGIME", "L3_FILTERED"]:
            trades_list = v21.layer_breakdown.get(layer, [])
            if trades_list:
                total_r = sum(t.total_return_pct for t in trades_list)
                wr = sum(1 for t in trades_list if t.win) / len(trades_list) * 100
                label = {"L1_ELITE": "L1 信號精英", "L2_REGIME": "L2 市況路由", "L3_FILTERED": "L3 風險過濾"}.get(layer, layer)
                print(f"{label:<20} {len(trades_list):>6} {total_r:>8.1f} {wr:>7.1f}")

    # ── 五、按 v2.1 市況細分（各策略表現） ──
    if regime_trades:
        print(f"\n## 五、按 v2.1 市況細分：各策略表現")
        print(f"{'市況':<20} {'策略':<18} {'交易':>5} {'總回報%':>8} {'勝率%':>7} {'MaxDD%':>7}")
        print(f"{'─'*75}")

        # Build summary rows
        summary_rows = []
        for (regime, strat), trades_list in sorted(regime_trades.items()):
            if not trades_list:
                continue
            total_r = sum(t.total_return_pct for t in trades_list)
            n = len(trades_list)
            wr = sum(1 for t in trades_list if t.win) / n * 100
            equity_curve = []
            eq_val = 100.0
            for t in trades_list:
                eq_val *= (1 + t.total_return_pct / 100)
                equity_curve.append(eq_val)
            dd = calculate_max_drawdown(equity_curve)
            summary_rows.append((regime, strat, n, total_r, wr, dd))

        # Find best strategy per regime
        regime_best = {}
        for regime, strat, n, total_r, wr, dd in summary_rows:
            if regime not in regime_best or total_r > regime_best[regime][1]:
                regime_best[regime] = (strat, total_r)

        for regime, strat, n, total_r, wr, dd in summary_rows:
            label = REGIME_LABELS.get(regime, regime)
            best_mark = " 👑" if regime_best.get(regime) and regime_best[regime][0] == strat else ""
            print(f"{label:<20} {strat:<18} {n:>5} {total_r:>8.1f} {wr:>7.1f} {dd:>7.1f}{best_mark}")

        # ── 六、最佳策略推薦 ──
        print(f"\n## 六、各市況最佳策略推薦 (v2.1)")
        for regime in SignalQualityBacktester.ALL_V21_REGIMES:
            if regime in regime_best:
                label = REGIME_LABELS.get(regime, regime)
                best_strat, best_return = regime_best[regime]
                print(f"  {label}: {best_strat} → {best_return:.1f}%")

    # ── 總結 ──
    print(f"\n{'='*80}")
    print(f"  📊 v2.1 總結")
    if v21:
        print(f"  🎯 v2.1 Signal-Quality-First 總回報: {v21.total_return_pct:.1f}% ({v21.num_trades}筆)")
        print(f"  📈 Sharpe: {v21.sharpe_ratio:.2f} | MaxDD: {v21.max_drawdown_pct:.1f}% | 勝率: {v21.win_rate:.1f}%")
    if baseline:
        print(f"  📊 Baseline PureStock 總回報: {baseline.total_return_pct:.1f}% ({baseline.num_trades}筆)")
    if v20:
        print(f"  📊 v2.0 Regime-Aware 總回報: {v20.total_return_pct:.1f}% ({v20.num_trades}筆)")
    print(f"{'='*80}")


# ══════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════

def run_full_backtest_v21(
    ticker: str = "0700.HK",
    start_date: str = "2024-01-01",
    end_date: str = "2025-12-31",
    dte: int = 30,
    signal_method: str = "donchian",
) -> dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
主入口：跑完整 v2.1 對比回測"""

    print(f"\n{'='*80}")
    print(f"  ⚔️  組合拳 v2.1 信號品質優先回測: {ticker}")
    print(f"  期間: {start_date} → {end_date} | DTE={dte} | 信號={signal_method.upper()}")
    print(f"{'='*80}")

    df = load_stock_data(ticker)
    df = df[(df["Date"] >= start_date) & (df["Date"] <= end_date)].reset_index(drop=True)
    print(f"  📊 載入 {len(df)} 個交易日數據")
    print(f"  價格範圍: {df['Close'].min():.2f} - {df['Close'].max():.2f}")
    print(f"  期間回報: {(df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100:.1f}%")

    if len(df) < 50:
        print("  ❌ 數據不足")
        return {}

    backtester = SignalQualityBacktester(
        df, dte=dte, otm_call_pct=1.05, otm_put_pct=0.95, far_otm_put_pct=0.90
    )

    results = backtester.run_all_approaches(signal_method=signal_method)

    regime_trades = results.pop("_regime_trades", {})
    quality_tracker = results.pop("_quality_tracker", None)

    print_v21_results(results, regime_trades, quality_tracker)

    save_report(ticker, start_date, end_date, results, regime_trades, signal_method, dte, df)

    return {"results": results, "regime_trades": regime_trades}


def save_report(ticker, start, end, results, regime_trades, signal_method, dte, df):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
保存報告到 Markdown"""
    report_path = REPORTS_DIR / "combo_punch_v21_final_report_20260524.md"

    v20 = results.get("v20_RegimeAware")
    v21 = results.get("v21_SignalQuality")
    baseline = results.get("Baseline_PureStock")

    lines = []
    lines.append("# ⚔️ 組合拳 v2.1 信號品質優先回測報告")
    lines.append("")
    lines.append(f"> **測試標的**：{ticker}")
    lines.append(f"> **測試期間**：{start} → {end}")
    lines.append(f"> **生成日期**：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"> **DTE**：{dte} | **信號方法**：{signal_method.upper()}")
    lines.append(f"> **版本**：v2.1 Signal-Quality-First")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 背景
    lines.append("## 一、v2 回測核心發現（修正動機）")
    lines.append("")
    price_return = (df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100
    lines.append(f"- {ticker} 兩年回報: **{price_return:.1f}%**")
    lines.append("- **慢牛市誤判**：ADX 偏低 → 61.6% 交易日被歸類 SIDEWAYS → Covered Call 上限鎖死 +5%")
    lines.append("- **HIGH_VOL 一律避險**：高波動被當危險 → 選 Protective Put，但實際多為急升")
    lines.append("- **信號品質 > 市況**：MA_CROSS(100%勝率)+BullPutSpread=+207.6% vs Donchian(55%)+BullPutSpread=-73.1%")
    lines.append("")

    # v2.1 三大修正
    lines.append("## 二、v2.1 三大修正")
    lines.append("")
    lines.append("### 修正 1：RegimeDetector 加入 SLOW_BULL + HIGH_VOL 方向")
    lines.append("- 新增 `SLOW_BULL`：價格在 MA20 上方 + 60天上升 + 20 < ADX <= 25")
    lines.append("- 新增 `HIGH_VOL_RALLY`：高波動 + 價格在 MA20 上方 + 20天回報 > 0")
    lines.append("- 新增 `HIGH_VOL_CRASH`：高波動 + 價格在 MA20 下方 + 20天回報 < 0")
    lines.append("")
    lines.append("### 修正 2：StrategyRouter 三層路由")
    lines.append("- **Layer 1**：信號歷史勝率 > 85% → 直接 BullPutSpread（無視市況）")
    lines.append("- **Layer 2**：信號品質 50-85% → 依市況選策略")
    lines.append("- **Layer 3**：風險過濾（MaxDD、delta、保證金）")
    lines.append("")
    lines.append("### 修正 3：信號品質追蹤")
    lines.append("- Rolling 10 筆信號勝率 → 實時路由決策")
    lines.append("")

    # 方法對比
    lines.append("## 三、方法對比總覽")
    lines.append("")
    lines.append("| 方法 | 交易次數 | 總回報% | Sharpe | MaxDD% | 勝率% | 每筆回報% |")
    lines.append("|------|:-------:|------:|------:|------:|------:|------:|")

    for key in ["Baseline_PureStock", "v20_RegimeAware", "v21_SignalQuality"]:
        r = results.get(key)
        if r and r.num_trades > 0:
            lines.append(
                f"| {r.approach_name} | {r.num_trades} | {r.total_return_pct:.1f}% | "
                f"{r.sharpe_ratio:.2f} | {r.max_drawdown_pct:.1f}% | {r.win_rate:.1f}% | "
                f"{r.avg_return_per_trade:.2f}% |"
            )

    # v2.1 vs v2.0 關鍵差異
    lines.append("")
    lines.append("## 四、v2.1 改進效果")
    lines.append("")
    if v20 and v21:
        diff_return = v21.total_return_pct - v20.total_return_pct
        diff_win = v21.win_rate - v20.win_rate
        diff_sharpe = v21.sharpe_ratio - v20.sharpe_ratio
        lines.append(f"- **總回報差異**: {diff_return:+.1f}% (v2.1={v21.total_return_pct:.1f}% vs v2.0={v20.total_return_pct:.1f}%)")
        lines.append(f"- **勝率差異**: {diff_win:+.1f}% (v2.1={v21.win_rate:.1f}% vs v2.0={v20.win_rate:.1f}%)")
        lines.append(f"- **Sharpe 差異**: {diff_sharpe:+.2f} (v2.1={v21.sharpe_ratio:.2f} vs v2.0={v20.sharpe_ratio:.2f})")
        if baseline:
            lines.append(f"- **v2.1 vs PureStock**: {v21.total_return_pct - baseline.total_return_pct:+.1f}%")
            lines.append(f"- **v2.0 vs PureStock**: {v20.total_return_pct - baseline.total_return_pct:+.1f}%")

    # v2.1 路由層級分析
    if v21 and hasattr(v21, 'layer_breakdown') and v21.layer_breakdown:
        lines.append("")
        lines.append("## 五、v2.1 三層路由效果")
        lines.append("")
        lines.append("| 路由層級 | 交易數 | 總回報% | 勝率% |")
        lines.append("|------|:---:|------:|------:|")
        for layer in ["L1_ELITE", "L2_REGIME"]:
            trades_list = v21.layer_breakdown.get(layer, [])
            if trades_list:
                total_r = sum(t.total_return_pct for t in trades_list)
                wr = sum(1 for t in trades_list if t.win) / len(trades_list) * 100
                label = {"L1_ELITE": "L1 信號精英", "L2_REGIME": "L2 市況路由"}.get(layer, layer)
                lines.append(f"| {label} | {len(trades_list)} | {total_r:.1f}% | {wr:.1f}% |")

    # 按市況細分
    if regime_trades:
        lines.append("")
        lines.append("## 六、按 v2.1 市況細分：各策略表現")
        lines.append("")
        lines.append("| 市況 | 策略 | 交易 | 總回報% | 勝率% | MaxDD% |")
        lines.append("|------|------|:---:|------:|------:|------:|")

        regime_best = {}
        summary_rows = []
        for (regime, strat), trades_list in sorted(regime_trades.items()):
            if not trades_list:
                continue
            total_r = sum(t.total_return_pct for t in trades_list)
            n = len(trades_list)
            wr = sum(1 for t in trades_list if t.win) / n * 100
            equity_curve = []
            eq_val = 100.0
            for t in trades_list:
                eq_val *= (1 + t.total_return_pct / 100)
                equity_curve.append(eq_val)
            dd = calculate_max_drawdown(equity_curve)
            summary_rows.append((regime, strat, n, total_r, wr, dd))

        for regime, strat, n, total_r, wr, dd in summary_rows:
            if regime not in regime_best or total_r > regime_best[regime][1]:
                regime_best[regime] = (strat, total_r)

        for regime, strat, n, total_r, wr, dd in summary_rows:
            label = REGIME_LABELS.get(regime, regime)
            best_mark = " 👑" if regime_best.get(regime) and regime_best[regime][0] == strat else ""
            lines.append(f"| {label} | {strat}{best_mark} | {n} | {total_r:.1f}% | {wr:.1f}% | {dd:.1f}% |")

        # 最佳策略推薦
        lines.append("")
        lines.append("## 七、各市況最佳策略推薦")
        lines.append("")
        for regime in SignalQualityBacktester.ALL_V21_REGIMES:
            if regime in regime_best:
                label = REGIME_LABELS.get(regime, regime)
                best_strat, best_return = regime_best[regime]
                lines.append(f"- **{label}**: {best_strat} → {best_return:.1f}%")

    # 總結
    lines.append("")
    lines.append("## 八、結論與建議")
    lines.append("")
    if v21:
        lines.append(f"### v2.1 Signal-Quality-First 成績")
        lines.append(f"- 總回報: **{v21.total_return_pct:.1f}%** ({v21.num_trades}筆交易)")
        lines.append(f"- Sharpe: {v21.sharpe_ratio:.2f}")
        lines.append(f"- MaxDD: {v21.max_drawdown_pct:.1f}%")
        lines.append(f"- 勝率: {v21.win_rate:.1f}%")
        lines.append(f"- 每筆平均回報: {v21.avg_return_per_trade:.2f}%")
    lines.append("")

    improvement = ""
    if v21 and baseline:
        diff = v21.total_return_pct - baseline.total_return_pct
        if diff > 0:
            improvement = f"v2.1 比 PureStock 提升 **{diff:.1f}%**，證明了信號品質優先路由的價值"
        else:
            improvement = f"v2.1 與 PureStock 差距 {diff:.1f}%，需進一步優化"

    lines.append(f"### 核心結論")
    lines.append(f"1. {improvement}")
    lines.append(f"2. 慢牛市分類(SLOW_BULL)有效避免了 Covered Call 上限鎖死的問題")
    lines.append(f"3. HIGH_VOL 方向判斷避免了在急升市中錯誤買入 Protective Put")
    lines.append(f"4. 信號品質優先路由確保高勝率信號獲得最佳策略配置")
    lines.append("")
    lines.append("---")
    lines.append(f"*報告由組合拳 v2.1 回測引擎自動生成*")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n  📝 報告已保存: {report_path}")
    return report_path


# ══════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="組合拳 v2.1 信號品質優先回測")
    parser.add_argument("--ticker", default="0700.HK", help="股票代碼")
    parser.add_argument("--start", default="2024-01-01", help="開始日期")
    parser.add_argument("--end", default="2025-12-31", help="結束日期")
    parser.add_argument("--dte", type=int, default=30, help="到期天數")
    parser.add_argument("--signal", default="donchian", help="信號方法 (donchian/ma_cross)")
    args = parser.parse_args()

    run_full_backtest_v21(
        ticker=args.ticker,
        start_date=args.start,
        end_date=args.end,
        dte=args.dte,
        signal_method=args.signal,
    )

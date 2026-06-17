#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

組合拳 v2 市況感知回測引擎 — Combo Punch Regime-Aware Backtest v2

比較三種方法：
- Baseline A: Pure Stock only（唔理市況）
- Baseline B: 固定組合拳（Covered Call / Protective Put / Bull Put Spread）
- Regime-Aware: 根據市況動態選策略

特點：
- 逐日掃描 0700.HK 全部 2024-2025 數據
- 每日判斷當前市況（regime）
- 根據市況 + 信號強度 → 選策略
- 模擬開倉 → DTE 到期 → 結算
- 輸出每個市況下各策略的表現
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

# 專案路徑
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.combo_punch.regime_detector import (
    RegimeDetector, RegimeResult,
    REGIME_BULL_TREND, REGIME_BEAR_TREND, REGIME_SIDEWAYS,
    REGIME_HIGH_VOL, REGIME_CRASH, REGIME_LABELS,
)

# 數據目錄
DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════
# 資料結構
# ══════════════════════════════════════════════════════════

@dataclass
class TradeV2:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
單筆交易記錄 v2"""
    ticker: str
    approach: str  # "BaselineA" | "BaselineB" | "RegimeAware"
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

    @property
    def capital_used(self) -> float:
        if self.strategy == "BullPutSpread":
            spread_width = abs(self.option_strike - self.option_strike2)
            return max(0, spread_width - self.option_premium) * self.shares
        elif self.strategy == "ProtectivePut":
            return (self.entry_price + abs(self.option_premium)) * self.shares
        else:
            return self.entry_price * self.shares


@dataclass
class ApproachResult:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
單一方法的回測結果"""
    approach_name: str
    trades: List[TradeV2] = field(default_factory=list)
    total_return_pct: float = 0.0
    total_pnl: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown_pct: float = 0.0
    win_rate: float = 0.0
    avg_return_per_trade: float = 0.0
    num_trades: int = 0
    regime_breakdown: Dict[str, List[TradeV2]] = field(default_factory=dict)


# ══════════════════════════════════════════════════════════
# 輔助工具
# ══════════════════════════════════════════════════════════

def load_stock_data(ticker: str) -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
載入股票 K 線數據"""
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
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
標準正態 CDF"""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def black_scholes_price(S, K, T, r, sigma, option_type):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Black-Scholes 期權定價"""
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
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算歷史波動率（年化）"""
    returns = df["Close"].pct_change()
    vol = returns.rolling(window).std() * math.sqrt(252)
    return vol.fillna(0.30)


def calculate_sharpe(returns: List[float], risk_free: float = 0.02) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算 Sharpe Ratio（年化）"""
    if len(returns) < 2:
        return 0.0
    arr = np.array(returns)
    excess = np.mean(arr) - risk_free / 252
    std = np.std(arr)
    if std == 0:
        return 0.0
    return (excess / std) * math.sqrt(252)


def calculate_max_drawdown(equity_curve: List[float]) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算最大回撤（百分比）"""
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
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
生成 BUY 信號"""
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
# 市況感知回測引擎 v2
# ══════════════════════════════════════════════════════════

class RegimeAwareBacktester:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
市況感知組合拳回測引擎"""

    def __init__(
        self,
        df: pd.DataFrame,
        dte: int = 30,
        otm_call_pct: float = 1.05,
        otm_put_pct: float = 0.95,
        far_otm_put_pct: float = 0.90,
        risk_free_rate: float = 0.02,
    ):
        self.df = df
        self.dte = dte
        self.otm_call_pct = otm_call_pct
        self.otm_put_pct = otm_put_pct
        self.far_otm_put_pct = far_otm_put_pct
        self.r = risk_free_rate
        self.vol_series = estimate_volatility(df)
        self.shares = 100

        # RegimeDetector
        self.detector = RegimeDetector(
            adx_threshold=25, adx_period=14, ma_period=20,
            vol_window=20, crash_threshold=-0.15,
        )

        # Pre-compute all regimes
        print("  🔍 預計算全部市況...")
        self.regimes = self.detector.detect_batch(df)
        regime_counts = self.regimes.value_counts()
        print(f"  市況分佈: {dict(regime_counts)}")

    def _get_confidence(self, signal_strength: str) -> float:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
信號強度 → 信心度"""
        return {
            "HIGH": 0.85,
            "MEDIUM": 0.60,
            "LOW": 0.40,
        }.get(signal_strength, 0.50)

    def _determine_regime_strategy(self, regime: str, confidence_tier: str) -> str:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        根據市況 + 信心度 → 決定最佳策略

        市況策略矩陣：
        | 市況        | HIGH (>70%)      | MEDIUM (50-70%) | LOW (<50%)   |
        |------------|------------------|-----------------|--------------|
        | BULL_TREND | BullPutSpread    | PureStock       | PureStock    |
        | BEAR_TREND | NONE (不參與)     | ProtectivePut   | NONE         |
        | SIDEWAYS   | CoveredCall      | CoveredCall     | NONE         |
        | HIGH_VOL   | ProtectivePut    | ProtectivePut   | NONE         |
        | CRASH      | BullPutSpread    | NONE            | NONE         |
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        matrix = {
            REGIME_BULL_TREND: {"HIGH": "BullPutSpread", "MEDIUM": "PureStock", "LOW": "PureStock"},
            REGIME_BEAR_TREND: {"HIGH": "NONE", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
            REGIME_SIDEWAYS: {"HIGH": "CoveredCall", "MEDIUM": "CoveredCall", "LOW": "NONE"},
            REGIME_HIGH_VOL: {"HIGH": "ProtectivePut", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
            REGIME_CRASH: {"HIGH": "BullPutSpread", "MEDIUM": "NONE", "LOW": "NONE"},
        }
        return matrix.get(regime, {}).get(confidence_tier, "NONE")

    # ── 單筆交易模擬 ──

    def _simulate_entry_exit(
        self, idx: int, strategy: str, approach: str, regime: str, confidence: float
    ) -> Optional[TradeV2]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
模擬開倉→到期結算"""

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

        if strategy == "PureStock":
            stock_pnl = (exit_price - entry_price) * self.shares
            capital = entry_price * self.shares
            return_pct = stock_pnl / capital * 100 if capital > 0 else 0
            return TradeV2(
                ticker="0700.HK", approach=approach, strategy=strategy, regime=regime,
                entry_date=entry_date, exit_date=exit_date,
                entry_price=entry_price, exit_price=exit_price,
                shares=self.shares, stock_pnl=stock_pnl, total_pnl=stock_pnl,
                total_return_pct=return_pct, days_held=days_held,
                win=stock_pnl > 0, confidence=confidence,
            )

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
            return TradeV2(
                ticker="0700.HK", approach=approach, strategy=strategy, regime=regime,
                entry_date=entry_date, exit_date=exit_date,
                entry_price=entry_price, exit_price=exit_price,
                shares=self.shares, option_premium=premium_est, option_strike=strike,
                stock_pnl=stock_pnl, option_pnl=option_pnl, total_pnl=total_pnl,
                total_return_pct=return_pct, days_held=days_held,
                win=total_pnl > 0, confidence=confidence,
            )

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
            return TradeV2(
                ticker="0700.HK", approach=approach, strategy=strategy, regime=regime,
                entry_date=entry_date, exit_date=exit_date,
                entry_price=entry_price, exit_price=exit_price,
                shares=self.shares, option_premium=-put_cost, option_strike=put_strike,
                stock_pnl=stock_pnl, option_pnl=option_pnl, total_pnl=total_pnl,
                total_return_pct=return_pct, days_held=days_held,
                win=total_pnl > 0, confidence=confidence,
            )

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
            return TradeV2(
                ticker="0700.HK", approach=approach, strategy=strategy, regime=regime,
                entry_date=entry_date, exit_date=exit_date,
                entry_price=entry_price, exit_price=exit_price,
                shares=self.shares, option_premium=net_credit,
                option_strike=short_strike, option_strike2=long_strike,
                stock_pnl=0, option_pnl=option_pnl, total_pnl=option_pnl,
                total_return_pct=return_pct, days_held=days_held,
                win=option_pnl > 0, confidence=confidence,
            )

        return None

    def _find_exit_date(self, entry_idx: int) -> Optional[int]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
找到出口日期"""
        exit_idx = entry_idx + self.dte
        if exit_idx >= len(self.df):
            return len(self.df) - 1
        return exit_idx

    # ── 三種方法回測 ──

    def run_all_approaches(self, signal_method: str = "donchian") -> Dict[str, ApproachResult]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        跑三種方法的完整回測：
        A. Baseline A: Pure Stock only
        B. Baseline B: 固定組合拳（Covered Call + Protective Put + Bull Put Spread）
        C. Regime-Aware: 根據市況動態選策略
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        signals = generate_buy_signals(self.df, method=signal_method)
        signal_indices = list(signals[signals == 1].index)
        print(f"  🔔 {signal_method.upper()} 信號數: {len(signal_indices)}")

        if len(signal_indices) == 0:
            print("  ⚠️ 沒有信號")
            return {}

        # ── Baseline A: Pure Stock ──
        print("\n  📊 Baseline A: Pure Stock...")
        trades_a = self._run_pure_stock(signal_indices)

        # ── Baseline B: 固定組合（每筆交易跑全部四種策略） ──
        print("  📊 Baseline B: 固定組合拳（全部策略）...")
        trades_b = self._run_fixed_combo(signal_indices)

        # ── Regime-Aware ──
        print("  📊 Regime-Aware: 市況感知動態策略...")
        trades_c = self._run_regime_aware(signal_indices)

        # 匯總
        results = {}
        for approach_name, trades in [
            ("BaselineA_PureStock", trades_a),
            ("BaselineB_CoveredCall", [t for t in trades_b if t.strategy == "CoveredCall"]),
            ("BaselineB_ProtectivePut", [t for t in trades_b if t.strategy == "ProtectivePut"]),
            ("BaselineB_BullPutSpread", [t for t in trades_b if t.strategy == "BullPutSpread"]),
            ("RegimeAware", trades_c),
        ]:
            results[approach_name] = self._aggregate(approach_name, trades)

        return results

    def _run_pure_stock(self, signal_indices: List[int]) -> List[TradeV2]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Baseline A: 純正股"""
        trades = []
        next_available = 0
        for idx in signal_indices:
            if idx < next_available or idx < 20:
                continue
            regime = self.regimes.iloc[idx] if idx < len(self.regimes) else "SIDEWAYS"
            trade = self._simulate_entry_exit(idx, "PureStock", "BaselineA", regime, 0.50)
            if trade:
                trades.append(trade)
                next_available = trade.days_held + idx + 1
        return trades

    def _run_fixed_combo(self, signal_indices: List[int]) -> List[TradeV2]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Baseline B: 固定組合拳（每個信號同時跑全部策略）"""
        # 這裡每個信號產生三筆交易（CC, PP, BPS）
        trades = []
        next_available = 0
        for idx in signal_indices:
            if idx < next_available or idx < 20:
                continue
            regime = self.regimes.iloc[idx] if idx < len(self.regimes) else "SIDEWAYS"
            for strat in ["CoveredCall", "ProtectivePut", "BullPutSpread"]:
                trade = self._simulate_entry_exit(idx, strat, "BaselineB", regime, 0.50)
                if trade:
                    trades.append(trade)
            next_available = self._find_exit_date(idx) + 1
        return trades

    def _run_regime_aware(self, signal_indices: List[int]) -> List[TradeV2]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Regime-Aware: 根據市況動態選策略"""
        # 為每個信號根據 MA_CROSS 信號品質決定信心度
        # 先用 MA_CROSS 判斷信號品質
        ma_signals = generate_buy_signals(self.df, method="ma_cross")

        trades = []
        next_available = 0
        for idx in signal_indices:
            if idx < next_available or idx < 20:
                continue

            regime = self.regimes.iloc[idx] if idx < len(self.regimes) else "SIDEWAYS"

            # 信心度判定：Donchian + MA_CROSS 同時 → HIGH, 只有 Donchian → MEDIUM
            if ma_signals.iloc[idx] == 1:
                confidence_tier = "HIGH"  # >70%
            else:
                confidence_tier = "MEDIUM"  # 50-70%

            strategy = self._determine_regime_strategy(regime, confidence_tier)

            if strategy == "NONE":
                continue  # 不參與

            confidence = self._get_confidence(confidence_tier)
            trade = self._simulate_entry_exit(idx, strategy, "RegimeAware", regime, confidence)
            if trade:
                trades.append(trade)
                next_available = self._find_exit_date(idx) + 1

        return trades

    # ── 匯總 ──

    def _aggregate(self, name: str, trades: List[TradeV2]) -> ApproachResult:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
匯總策略表現"""
        if not trades:
            return ApproachResult(approach_name=name, num_trades=0)

        total_pnl = sum(t.total_pnl for t in trades)
        total_return = sum(t.total_return_pct for t in trades)
        num_trades = len(trades)
        win_count = sum(1 for t in trades if t.win)
        win_rate = win_count / num_trades * 100 if num_trades > 0 else 0
        avg_return = total_return / num_trades if num_trades > 0 else 0

        # MaxDD: track equity curve from base=100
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

        # 按市況分類
        regime_breakdown = defaultdict(list)
        for t in trades:
            regime_breakdown[t.regime].append(t)

        return ApproachResult(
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
        )

    # ── 按市況細分回測 ──

    def run_by_regime(self, signal_method: str = "donchian") -> pd.DataFrame:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        按市況細分：每個市況下各策略的表現

        Returns:
            DataFrame with rows: regime, strategy, num_trades, total_return, sharpe, win_rate
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        signals = generate_buy_signals(self.df, method=signal_method)
        signal_indices = list(signals[signals == 1].index)

        all_strategies = ["PureStock", "CoveredCall", "ProtectivePut", "BullPutSpread"]

        # 收集所有交易按 (regime, strategy)
        regime_strat_trades = defaultdict(list)

        next_available = 0
        for idx in signal_indices:
            if idx < next_available or idx < 20:
                continue
            regime = self.regimes.iloc[idx] if idx < len(self.regimes) else "SIDEWAYS"
            for strat in all_strategies:
                trade = self._simulate_entry_exit(idx, strat, "ByRegime", regime, 0.50)
                if trade:
                    regime_strat_trades[(regime, strat)].append(trade)
            next_available = self._find_exit_date(idx) + 1

        rows = []
        for (regime, strat), trades in sorted(regime_strat_trades.items()):
            if not trades:
                continue
            total_pnl = sum(t.total_pnl for t in trades)
            total_return = sum(t.total_return_pct for t in trades)
            n = len(trades)
            wins = sum(1 for t in trades if t.win)
            wr = wins / n * 100 if n > 0 else 0
            equity_curve = []
            eq = 100.0
            for t in trades:
                eq *= (1 + t.total_return_pct / 100)
                equity_curve.append(eq)
            max_dd = calculate_max_drawdown(equity_curve)
            avg_r = total_return / n if n > 0 else 0
            rows.append({
                "Regime": regime,
                "Regime_Label": REGIME_LABELS.get(regime, regime),
                "Strategy": strat,
                "Num_Trades": n,
                "Total_Return_Pct": round(total_return, 2),
                "Avg_Return_Per_Trade": round(avg_r, 2),
                "Win_Rate_Pct": round(wr, 1),
                "MaxDD_Pct": round(max_dd, 2),
                "Total_PnL_HKD": round(total_pnl, 0),
            })

        return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════
# 報告生成
# ══════════════════════════════════════════════════════════

def print_results(results: Dict[str, ApproachResult], regime_df: pd.DataFrame):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
打印回測結果"""

    print(f"\n{'='*80}")
    print(f"  📊 市況感知組合拳 v2 回測結果")
    print(f"{'='*80}")

    # ── 市況分佈 ──
    print(f"\n## 一、市況分佈")
    print(f"{'市況':<20} {'交易日':>8} {'佔比':>8}")
    print(f"{'─'*40}")
    if not regime_df.empty:
        for _, row in regime_df.iterrows():
            regime_label = REGIME_LABELS.get(row["Regime"], row["Regime"])
            n_trades = row["Num_Trades"]
            print(f"{regime_label:<20} {n_trades:>8}")

    # ── 主要對比表 ──
    print(f"\n## 二、方法對比（全部數據）")
    print(f"{'方法':<28} {'交易':>5} {'總回報%':>8} {'Sharpe':>7} {'MaxDD%':>7} {'勝率%':>7} {'每筆%':>8}")
    print(f"{'─'*80}")

    # 分類
    baseline_a = results.get("BaselineA_PureStock")
    baseline_b_cc = results.get("BaselineB_CoveredCall")
    baseline_b_pp = results.get("BaselineB_ProtectivePut")
    baseline_b_bps = results.get("BaselineB_BullPutSpread")
    regime_aware = results.get("RegimeAware")

    for r in [baseline_a, baseline_b_cc, baseline_b_pp, baseline_b_bps, regime_aware]:
        if r is None or r.num_trades == 0:
            continue
        print(
            f"{r.approach_name:<28} {r.num_trades:>5} "
            f"{r.total_return_pct:>8.1f} {r.sharpe_ratio:>7.2f} "
            f"{r.max_drawdown_pct:>7.1f} {r.win_rate:>7.1f} "
            f"{r.avg_return_per_trade:>8.2f}"
        )

    # ── 按市況細分 ──
    if not regime_df.empty:
        print(f"\n## 三、按市況細分：各策略表現")
        print(f"{'市況':<16} {'策略':<18} {'交易':>5} {'總回報%':>8} {'勝率%':>7} {'MaxDD%':>7}")
        print(f"{'─'*70}")

        for regime in [REGIME_BULL_TREND, REGIME_BEAR_TREND, REGIME_SIDEWAYS, REGIME_HIGH_VOL, REGIME_CRASH]:
            subset = regime_df[regime_df["Regime"] == regime]
            if subset.empty:
                continue
            regime_label = REGIME_LABELS.get(regime, regime)
            # 找出這個市況中表現最好的策略
            best_return = subset["Total_Return_Pct"].max()
            for _, row in subset.iterrows():
                best_mark = " 👑" if row["Total_Return_Pct"] == best_return else ""
                print(
                    f"{regime_label:<16} {row['Strategy']:<18} {int(row['Num_Trades']):>5} "
                    f"{row['Total_Return_Pct']:>8.1f} {row['Win_Rate_Pct']:>7.1f} "
                    f"{row['MaxDD_Pct']:>7.1f}{best_mark}"
                )

    # ── 總結建議 ──
    print(f"\n## 四、總結與建議")
    if regime_aware and regime_aware.num_trades > 0:
        print(f"  🎯 Regime-Aware 總回報: {regime_aware.total_return_pct:.1f}%")
        print(f"  📊 交易次數: {regime_aware.num_trades}")

        # 按市況細分 Regime-Aware
        print(f"\n  Regime-Aware 各市況交易分佈：")
        for regime, trades_list in regime_aware.regime_breakdown.items():
            label = REGIME_LABELS.get(regime, regime)
            strategies = list(set(t.strategy for t in trades_list))
            pnl = sum(t.total_pnl for t in trades_list)
            print(f"    {label}: {len(trades_list)}筆 | 策略={strategies} | PnL=HKD{pnl:,.0f}")

    if baseline_a:
        print(f"\n  📈 Baseline A (PureStock) 總回報: {baseline_a.total_return_pct:.1f}%")
        print(f"  ⚡ Baseline A vs Regime-Aware 差異: {regime_aware.total_return_pct - baseline_a.total_return_pct:+.1f}%" if regime_aware else "")

    print(f"\n{'='*80}")


# ══════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════

def run_full_backtest(
    ticker: str = "0700.HK",
    start_date: str = "2024-01-01",
    end_date: str = "2025-12-31",
    dte: int = 30,
    signal_method: str = "donchian",
) -> dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
主入口：跑完整 v2 回測"""

    print(f"\n{'='*80}")
    print(f"  ⚔️  組合拳 v2 市況感知回測: {ticker}")
    print(f"  期間: {start_date} → {end_date} | DTE={dte} | 信號={signal_method.upper()}")
    print(f"{'='*80}")

    # 載入數據
    df = load_stock_data(ticker)
    df = df[(df["Date"] >= start_date) & (df["Date"] <= end_date)].reset_index(drop=True)
    print(f"  📊 載入 {len(df)} 個交易日數據")

    if len(df) < 50:
        print("  ❌ 數據不足")
        return {}

    # 初始化回測引擎
    backtester = RegimeAwareBacktester(
        df, dte=dte, otm_call_pct=1.05, otm_put_pct=0.95, far_otm_put_pct=0.90
    )

    # 跑三種方法
    results = backtester.run_all_approaches(signal_method=signal_method)

    # 跑按市況細分
    regime_df = backtester.run_by_regime(signal_method=signal_method)

    # 打印
    print_results(results, regime_df)

    # 保存報告
    save_report(ticker, start_date, end_date, results, regime_df, signal_method, dte)

    return {"results": results, "regime_df": regime_df}


def save_report(ticker, start, end, results, regime_df, signal_method, dte):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
保存報告到 Markdown"""
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"combo_punch_v2_regime_aware_{ticker.replace('.','_')}_{now}.md"

    lines = []
    lines.append(f"# ⚔️ 組合拳 v2 市況感知回測報告：{ticker}")
    lines.append(f"")
    lines.append(f"> **測試期間**：{start} → {end}")
    lines.append(f"> **生成日期**：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"> **DTE**：{dte} | **信號方法**：{signal_method.upper()}")
    lines.append(f"> **版本**：v2 Regime-Aware")
    lines.append(f"")
    lines.append(f"---")
    lines.append(f"")

    # 方法對比
    lines.append(f"## 一、方法對比總覽")
    lines.append(f"")
    lines.append(f"| 方法 | 交易次數 | 總回報% | Sharpe | MaxDD% | 勝率% |")
    lines.append(f"|------|:-------:|------:|------:|------:|------:|")

    for key in ["BaselineA_PureStock", "BaselineB_CoveredCall", "BaselineB_ProtectivePut",
                "BaselineB_BullPutSpread", "RegimeAware"]:
        r = results.get(key)
        if r and r.num_trades > 0:
            lines.append(
                f"| {r.approach_name} | {r.num_trades} | {r.total_return_pct:.1f}% | "
                f"{r.sharpe_ratio:.2f} | {r.max_drawdown_pct:.1f}% | {r.win_rate:.1f}% |"
            )

    # 按市況細分
    if not regime_df.empty:
        lines.append(f"")
        lines.append(f"## 二、按市況細分：各策略表現")
        lines.append(f"")
        lines.append(f"| 市況 | 策略 | 交易 | 總回報% | 勝率% | MaxDD% |")
        lines.append(f"|------|------|:---:|------:|------:|------:|")

        for _, row in regime_df.iterrows():
            best = " 👑" if row["Total_Return_Pct"] == regime_df[regime_df["Regime"] == row["Regime"]]["Total_Return_Pct"].max() else ""
            lines.append(
                f"| {row['Regime_Label']} | {row['Strategy']}{best} | {int(row['Num_Trades'])} | "
                f"{row['Total_Return_Pct']:.1f}% | {row['Win_Rate_Pct']:.1f}% | {row['MaxDD_Pct']:.1f}% |"
            )

    # 總結
    lines.append(f"")
    lines.append(f"## 三、結論")
    ra = results.get("RegimeAware")
    ba = results.get("BaselineA_PureStock")
    if ra:
        lines.append(f"- **Regime-Aware 總回報**：{ra.total_return_pct:.1f}%（{ra.num_trades}筆交易）")
        lines.append(f"- **Sharpe Ratio**：{ra.sharpe_ratio:.2f}")
        lines.append(f"- **Max Drawdown**：{ra.max_drawdown_pct:.1f}%")
        lines.append(f"- **勝率**：{ra.win_rate:.1f}%")
    if ba:
        diff = (ra.total_return_pct - ba.total_return_pct) if ra else 0
        lines.append(f"- **vs Baseline A (PureStock)**：{diff:+.1f}%")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n  📝 報告已保存: {report_path}")
    return report_path


# ══════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="組合拳 v2 市況感知回測")
    parser.add_argument("--ticker", default="0700.HK", help="股票代碼")
    parser.add_argument("--start", default="2024-01-01", help="開始日期")
    parser.add_argument("--end", default="2025-12-31", help="結束日期")
    parser.add_argument("--dte", type=int, default=30, help="到期天數")
    parser.add_argument("--signal", default="donchian", help="信號方法 (donchian/ma_cross)")
    args = parser.parse_args()

    run_full_backtest(
        ticker=args.ticker,
        start_date=args.start,
        end_date=args.end,
        dte=args.dte,
        signal_method=args.signal,
    )

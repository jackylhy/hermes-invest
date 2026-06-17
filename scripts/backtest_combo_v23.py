#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

組合拳 v2.3 四層架構回測引擎 — $100K HKD 模擬回測
Combo Punch Four-Layer Architecture Backtest v2.3

v2.3 核心改進 vs v2.2：
  🧠 決策層 (StrategyRouter) — L1 信號品質 + L2 市況路由
  💰 倉位規模層 (PositionSizer) — 策略級別配比 + 最多 2 倉 + DTE 冷靜期
  🛡️ 風險層 (ComboRiskGuard) — Delta/DTE/Premium/裸賣空檢查
  ⚡ 行動層 (OrderExecutor) — 模擬執行 + P&L 計算

方法對比：
  - Baseline (PureStock only)
  - v2 Regime-Aware (市況路由，無信號品質 & 無 PositionSizer)
  - v2.3 Signal-First (完整四層架構)
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math
import sys
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.combo_punch.regime_detector import (
    RegimeDetector,
    REGIME_BULL_TREND, REGIME_SLOW_BULL, REGIME_BEAR_TREND, REGIME_SIDEWAYS,
    REGIME_HIGH_VOL_RALLY, REGIME_HIGH_VOL_CRASH, REGIME_CRASH, REGIME_LABELS,
)
from core.combo_punch.position_sizer import PositionSizer, PositionSizingResult

DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ══════════════════════════════════════════════════════════
# 全局配置
# ══════════════════════════════════════════════════════════

INITIAL_CAPITAL = 100_000.0
COMMISSION_BUY_PCT = 0.0015     # 0.15% brokerage
STAMP_DUTY_PCT = 0.001          # 0.1% stamp duty
COMMISSION_PER_SIDE = COMMISSION_BUY_PCT + STAMP_DUTY_PCT  # 0.25%
COMMISSION_ROUND_TRIP = COMMISSION_PER_SIDE * 2            # 0.5%

DTE_DEFAULT = 30
RISK_FREE_RATE = 0.02
SHARES_PER_LOT = 100

FILE_MAP = {
    "0700.HK": "0700_HK.parquet",
    "3690.HK": "3690_HK.parquet",
    "9988.HK": "9988_HK.parquet",
    "0388.HK": "0388_HK.parquet",
    "0005.HK": "0005_HK.parquet",
}

# v2.3 策略矩陣（7種市況 × 3層信心度）
REGIME_STRATEGY_MAP = {
    REGIME_BULL_TREND:      {"HIGH": "BullPutSpread", "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_SLOW_BULL:       {"HIGH": "PureStock",     "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_BEAR_TREND:      {"HIGH": "NONE",          "MEDIUM": "ProtectivePut", "LOW": "NONE"},
    REGIME_SIDEWAYS:        {"HIGH": "CoveredCall",   "MEDIUM": "CoveredCall",  "LOW": "NONE"},
    REGIME_HIGH_VOL_RALLY:  {"HIGH": "BullPutSpread", "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_HIGH_VOL_CRASH:  {"HIGH": "ProtectivePut", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
    REGIME_CRASH:           {"HIGH": "BullPutSpread", "MEDIUM": "NONE", "LOW": "NONE"},
}

# v2.0 矩陣 (用於 Baseline 對比)
V20_REGIME_MATRIX = {
    REGIME_BULL_TREND:  {"HIGH": "BullPutSpread", "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_BEAR_TREND:  {"HIGH": "NONE", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
    REGIME_SIDEWAYS:    {"HIGH": "CoveredCall", "MEDIUM": "CoveredCall", "LOW": "NONE"},
    "HIGH_VOL":         {"HIGH": "ProtectivePut", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
    REGIME_CRASH:       {"HIGH": "BullPutSpread", "MEDIUM": "NONE", "LOW": "NONE"},
}


# ══════════════════════════════════════════════════════════
# Black-Scholes 定價
# ══════════════════════════════════════════════════════════

def black_scholes_price(S, K, T, r, sigma, option_type="CALL"):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Black-Scholes 期權定價"""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    from scipy.stats import norm
    if option_type == "CALL":
        return max(0.0, S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2))
    else:
        return max(0.0, K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))


def estimate_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
從歷史價格估算波動率"""
    returns = df["Close"].pct_change().dropna()
    return returns.rolling(window=window).std() * math.sqrt(252)


# ══════════════════════════════════════════════════════════
# 數據載入 & 信號生成
# ══════════════════════════════════════════════════════════

def load_stock_data(ticker: str) -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
載入股票歷史數據"""
    filename = FILE_MAP.get(ticker)
    if filename is None:
        raise FileNotFoundError(f"找不到 {ticker} 的數據文件映射")
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"找不到數據文件: {path}")
    df = pd.read_parquet(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def generate_buy_signals(df: pd.DataFrame, method: str = "donchian") -> pd.Series:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
生成買入信號"""
    signals = pd.Series(0, index=df.index)

    if method == "donchian":
        high20 = df["High"].rolling(window=20).max()
        low20 = df["Low"].rolling(window=20).min()
        close = df["Close"]
        signals[(close > high20.shift(1))] = 1

    elif method == "ma_cross":
        ma20 = df["Close"].rolling(window=20).mean()
        ma50 = df["Close"].rolling(window=50).mean()
        signals[(ma20 > ma50) & (ma20.shift(1) <= ma50.shift(1))] = 1

    return signals


# ══════════════════════════════════════════════════════════
# 數據結構
# ══════════════════════════════════════════════════════════

@dataclass
class TradeV23:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
v2.3 交易記錄"""
    approach: str = ""
    strategy: str = ""
    regime: str = ""
    routing_layer: str = ""
    entry_date: str = ""
    exit_date: str = ""
    entry_price: float = 0.0
    exit_price: float = 0.0
    shares: int = 0
    capital_allocated: float = 0.0
    trade_value: float = 0.0
    option_strike: float = 0.0
    option_strike2: float = 0.0
    option_premium: float = 0.0
    stock_pnl: float = 0.0
    option_pnl: float = 0.0
    commission_cost: float = 0.0
    total_pnl: float = 0.0
    total_return_pct: float = 0.0
    portfolio_return_pct: float = 0.0
    win: bool = False
    signal_win_rate: float = 0.0
    # v2.3 新增: PositionSizer 資訊
    position_sizer_approved: bool = True
    position_sizer_reason: str = ""
    max_loss_capital: float = 0.0
    target_capital: float = 0.0


@dataclass
class ApproachResultV23:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
方法回測結果彙總"""
    approach_name: str = ""
    trades: List[TradeV23] = field(default_factory=list)
    total_return_pct: float = 0.0
    total_pnl: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown_pct: float = 0.0
    win_rate: float = 0.0
    avg_return_per_trade: float = 0.0
    num_trades: int = 0
    final_capital: float = 0.0
    regime_breakdown: Dict = field(default_factory=dict)
    layer_breakdown: Dict = field(default_factory=dict)


@dataclass
class ActivePosition:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
活躍持倉"""
    trade: TradeV23
    entry_idx: int
    exit_idx: int


# ══════════════════════════════════════════════════════════
# 佣金計算
# ══════════════════════════════════════════════════════════

def compute_commission(trade_value, option_premium, shares, strategy):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算交易佣金"""
    if strategy == "PureStock":
        return trade_value * COMMISSION_ROUND_TRIP
    elif strategy in ("CoveredCall", "ProtectivePut"):
        stock_comm = trade_value * COMMISSION_ROUND_TRIP
        option_comm = abs(option_premium) * shares * 0.002
        return stock_comm + option_comm
    elif strategy == "BullPutSpread":
        return abs(option_premium) * shares * 0.004
    else:
        return 0.0


# ══════════════════════════════════════════════════════════
# 信號品質追蹤器
# ══════════════════════════════════════════════════════════

class SignalQualityTracker:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
追蹤信號歷史勝率"""

    def __init__(self, df: pd.DataFrame, dte: int = 30):
        self.df = df
        self.dte = dte
        self.signal_history: Dict[str, List[Tuple[int, bool]]] = {}

    def record_signal(self, method: str, idx: int, win: bool):
        if method not in self.signal_history:
            self.signal_history[method] = []
        self.signal_history[method].append((idx, win))

    def get_win_rate(self, method: str, current_idx: int) -> Optional[float]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
獲取擴展窗口歷史勝率（只看當前 idx 之前的記錄）"""
        if method not in self.signal_history:
            return None
        valid = [(idx, w) for idx, w in self.signal_history[method] if idx < current_idx]
        if len(valid) < 3:
            return None
        return sum(1 for _, w in valid if w) / len(valid)

    def get_win_rate_all(self, method: str) -> Optional[float]:
        if method not in self.signal_history or not self.signal_history[method]:
            return None
        wins = sum(1 for _, w in self.signal_history[method] if w)
        return wins / len(self.signal_history[method])


# ══════════════════════════════════════════════════════════
# v2.3 回測引擎 (四層架構)
# ══════════════════════════════════════════════════════════

class ComboBacktestV23:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
v2.3 四層架構回測引擎"""

    def __init__(
        self,
        df: pd.DataFrame,
        ticker: str = "0700.HK",
        dte: int = DTE_DEFAULT,
        otm_call_pct: float = 1.05,
        otm_put_pct: float = 0.95,
        far_otm_put_pct: float = 0.90,
        initial_capital: float = INITIAL_CAPITAL,
    ):
        self.df = df
        self.ticker = ticker
        self.dte = dte
        self.otm_call_pct = otm_call_pct
        self.otm_put_pct = otm_put_pct
        self.far_otm_put_pct = far_otm_put_pct
        self.initial_capital = initial_capital
        self.vol_series = estimate_volatility(df)

        # RegimeDetector
        self.detector = RegimeDetector(
            adx_threshold=25, adx_period=14, ma_period=20,
            vol_window=20, crash_threshold=-0.15,
        )
        print("  🔍 預計算全部 v2.1 市況...")
        self.regimes = self.detector.detect_batch(df)
        regime_counts = self.regimes.value_counts()
        print(f"  市況分佈: {dict(regime_counts)}")

        # v2.1 → v2.0 映射
        self._v20_map = {
            REGIME_SLOW_BULL: REGIME_SIDEWAYS,
            REGIME_HIGH_VOL_RALLY: "HIGH_VOL",
            REGIME_HIGH_VOL_CRASH: "HIGH_VOL",
        }

    def _get_v20_regime(self, idx: int) -> str:
        v21_regime = self.regimes.iloc[idx] if idx < len(self.regimes) else REGIME_SIDEWAYS
        return self._v20_map.get(v21_regime, v21_regime)

    def _get_current_regime(self, idx: int) -> str:
        if idx < 0 or idx >= len(self.regimes):
            return REGIME_SIDEWAYS
        return self.regimes.iloc[idx]

    def _find_exit_idx(self, entry_idx: int) -> int:
        exit_idx = entry_idx + self.dte
        return min(exit_idx, len(self.df) - 1)

    # ── 開倉細節計算 ──

    def _calculate_entry_details(self, idx: int, strategy: str, capital: float):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算開倉細節"""
        entry_price = float(self.df.loc[idx, "Close"])
        sigma = float(self.vol_series.iloc[idx]) if not pd.isna(self.vol_series.iloc[idx]) else 0.35
        T = self.dte / 365.0

        if strategy == "PureStock":
            shares = max(SHARES_PER_LOT, int(capital / entry_price / SHARES_PER_LOT) * SHARES_PER_LOT)
            actual_capital = shares * entry_price
            return dict(shares=shares, actual_capital=actual_capital,
                        option_strike=0, option_strike2=0, option_premium=0)

        elif strategy == "CoveredCall":
            shares = max(SHARES_PER_LOT, int(capital / entry_price / SHARES_PER_LOT) * SHARES_PER_LOT)
            strike = entry_price * self.otm_call_pct
            premium = black_scholes_price(entry_price, strike, T, RISK_FREE_RATE, sigma, "CALL")
            actual_capital = shares * entry_price
            return dict(shares=shares, actual_capital=actual_capital,
                        option_strike=strike, option_strike2=0, option_premium=premium)

        elif strategy == "ProtectivePut":
            shares = max(SHARES_PER_LOT, int(capital / entry_price / SHARES_PER_LOT) * SHARES_PER_LOT)
            put_strike = entry_price * self.otm_put_pct
            put_cost = black_scholes_price(entry_price, put_strike, T, RISK_FREE_RATE, sigma, "PUT")
            actual_capital = shares * (entry_price + put_cost)
            return dict(shares=shares, actual_capital=actual_capital,
                        option_strike=put_strike, option_strike2=0, option_premium=-put_cost)

        elif strategy == "BullPutSpread":
            short_strike = entry_price * self.otm_put_pct
            long_strike = entry_price * self.far_otm_put_pct
            short_premium = black_scholes_price(entry_price, short_strike, T, RISK_FREE_RATE, sigma, "PUT")
            long_premium = black_scholes_price(entry_price, long_strike, T, RISK_FREE_RATE, sigma, "PUT")
            net_credit = short_premium - long_premium
            spread_width = short_strike - long_strike
            margin_per_share = max(0.01, spread_width - max(0, net_credit))
            shares = max(SHARES_PER_LOT, int(capital / margin_per_share / SHARES_PER_LOT) * SHARES_PER_LOT)
            actual_capital = margin_per_share * shares
            return dict(shares=shares, actual_capital=actual_capital,
                        option_strike=short_strike, option_strike2=long_strike, option_premium=net_credit)

        return dict(shares=0, actual_capital=0, option_strike=0, option_strike2=0, option_premium=0)

    # ── 平倉 P&L 計算 ──

    def _calc_trade_pnl(self, trade, exit_price, exit_idx):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算交易 P&L"""
        entry_price = trade.entry_price

        if trade.strategy == "PureStock":
            trade.stock_pnl = (exit_price - entry_price) * trade.shares
            trade.option_pnl = 0.0
            trade.commission_cost = compute_commission(trade.trade_value, 0, trade.shares, "PureStock")

        elif trade.strategy == "CoveredCall":
            strike = trade.option_strike
            premium = trade.option_premium
            if exit_price > strike:
                trade.stock_pnl = (strike - entry_price) * trade.shares
            else:
                trade.stock_pnl = (exit_price - entry_price) * trade.shares
            trade.option_pnl = premium * trade.shares
            trade.commission_cost = compute_commission(trade.trade_value, premium, trade.shares, "CoveredCall")

        elif trade.strategy == "ProtectivePut":
            put_strike = trade.option_strike
            put_cost = abs(trade.option_premium)
            if exit_price < put_strike:
                trade.stock_pnl = (exit_price - entry_price) * trade.shares
                trade.option_pnl = ((put_strike - exit_price) - put_cost) * trade.shares
            else:
                trade.stock_pnl = (exit_price - entry_price) * trade.shares
                trade.option_pnl = -put_cost * trade.shares
            trade.commission_cost = compute_commission(trade.trade_value, put_cost, trade.shares, "ProtectivePut")

        elif trade.strategy == "BullPutSpread":
            short_strike = trade.option_strike
            long_strike = trade.option_strike2
            net_credit = trade.option_premium
            spread_width = short_strike - long_strike
            if exit_price >= short_strike:
                trade.option_pnl = net_credit * trade.shares
            elif exit_price <= long_strike:
                trade.option_pnl = (net_credit - spread_width) * trade.shares
            else:
                short_payoff = -(short_strike - exit_price)
                long_payoff = long_strike - exit_price
                trade.option_pnl = (net_credit + short_payoff + long_payoff) * trade.shares
            trade.stock_pnl = 0.0
            trade.commission_cost = compute_commission(0, net_credit, trade.shares, "BullPutSpread")

        else:
            trade.stock_pnl = 0.0
            trade.option_pnl = 0.0
            trade.commission_cost = 0.0

        trade.total_pnl = trade.stock_pnl + trade.option_pnl - trade.commission_cost
        trade.win = trade.total_pnl > 0

        if trade.capital_allocated > 0:
            trade.total_return_pct = trade.total_pnl / trade.capital_allocated * 100
            trade.portfolio_return_pct = trade.total_pnl / self.initial_capital * 100

    # ── v2.3 核心回測 (整合 PositionSizer) ──

    def _run_single_backtest_v23(
        self,
        signal_indices: List[int],
        approach_name: str,
        strategy_resolver,
        use_position_sizer: bool = True,
        quality_tracker: Optional[SignalQualityTracker] = None,
        legacy_capital_pct: float = 0.25,  # v2 baseline uses fixed 25%
        max_concurrent: int = 2,            # v2.3: 2, legacy: 4
    ) -> Tuple[List[TradeV23], float]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        v2.3 核心回測循環

        - 支援 PositionSizer (use_position_sizer=True) 或傳統固定比例 (legacy)
        - 支援不同 max_concurrent

        Returns:
            (trades, final_equity)
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        free_capital = self.initial_capital
        active: List[ActivePosition] = []
        closed_trades: List[TradeV23] = []
        equity_history = [self.initial_capital]
        current_nav = self.initial_capital

        # 初始化 PositionSizer
        sizer = PositionSizer(nav=current_nav, max_concurrent=max_concurrent)

        for day_idx in range(len(self.df)):
            date_str = str(self.df.loc[day_idx, "Date"].date())
            current_price = float(self.df.loc[day_idx, "Close"])

            # Step 1: 結算到期持倉
            newly_closed = []
            for pos in active:
                if day_idx >= pos.exit_idx:
                    self._calc_trade_pnl(pos.trade, current_price, day_idx)
                    pos.trade.exit_date = date_str
                    free_capital += pos.trade.capital_allocated + pos.trade.total_pnl
                    closed_trades.append(pos.trade)
                    newly_closed.append(pos)

            for pos in newly_closed:
                active.remove(pos)
                sizer.close_position(pos.entry_idx)

            # 更新 NAV
            current_nav = free_capital
            for pos in active:
                # 未實現 P&L 估算
                unrealized = (current_price - pos.trade.entry_price) * pos.trade.shares
                if pos.trade.strategy == "BullPutSpread":
                    unrealized = 0
                current_nav += unrealized

            sizer.nav = current_nav

            # 自動清理到期（PositionSizer）
            sizer.close_expired(day_idx)

            # Step 2: 信號 → 開倉
            if day_idx in signal_indices and day_idx >= 20:
                # 策略決策
                strategy, confidence, routing_layer, skip = strategy_resolver(day_idx)

                if skip or strategy == "NONE":
                    equity_history.append(current_nav)
                    continue

                # ══════════════════════════════════════════
                # 💰 倉位規模層 (PositionSizer)
                # ══════════════════════════════════════════
                if use_position_sizer:
                    # v2.3: 使用 PositionSizer 決定倉位大小
                    sizing = sizer.size_position(
                        strategy_name=strategy,
                        entry_price=current_price,
                        nav=current_nav,
                        dte=self.dte,
                        current_day_idx=day_idx,
                    )
                    if not sizing.approved:
                        # PositionSizer 拒絕開倉
                        equity_history.append(current_nav)
                        continue
                    alloc_capital = sizing.target_capital
                else:
                    # v2 Baseline: 固定比例
                    if len(active) >= max_concurrent:
                        equity_history.append(current_nav)
                        continue
                    alloc_capital = current_nav * legacy_capital_pct

                # 計算開倉細節
                details = self._calculate_entry_details(day_idx, strategy, alloc_capital)
                actual_capital = details.get("actual_capital", 0)

                if actual_capital <= 0 or actual_capital > free_capital:
                    equity_history.append(current_nav)
                    continue

                # 獲取市況
                regime = self._get_current_regime(day_idx)
                entry_price = float(self.df.loc[day_idx, "Close"])
                sigma = float(self.vol_series.iloc[day_idx]) if not pd.isna(self.vol_series.iloc[day_idx]) else 0.35

                # 建立交易記錄
                trade = TradeV23(
                    approach=approach_name,
                    strategy=strategy,
                    regime=regime,
                    routing_layer=routing_layer,
                    entry_date=date_str,
                    entry_price=entry_price,
                    shares=details["shares"],
                    capital_allocated=actual_capital,
                    trade_value=actual_capital,
                    option_strike=details["option_strike"],
                    option_strike2=details.get("option_strike2", 0),
                    option_premium=details["option_premium"],
                    signal_win_rate=confidence,
                    position_sizer_approved=use_position_sizer,
                    position_sizer_reason=sizing.reason if use_position_sizer else "legacy_fixed",
                    max_loss_capital=sizing.max_loss_capital if use_position_sizer else 0,
                    target_capital=alloc_capital if use_position_sizer else 0,
                )

                if trade.shares <= 0:
                    equity_history.append(current_nav)
                    continue

                # 記錄信號品質（for 後續 L1 routing）
                if quality_tracker:
                    quality_tracker.record_signal("donchian", day_idx, False)  # 標記但不確定輸贏

                # 開倉
                free_capital -= actual_capital
                exit_idx = self._find_exit_idx(day_idx)
                active.append(ActivePosition(trade=trade, entry_idx=day_idx, exit_idx=exit_idx))

                # 通知 PositionSizer
                if use_position_sizer:
                    sizer.register_position(
                        strategy=strategy,
                        entry_idx=day_idx,
                        dte=self.dte,
                        max_loss=sizing.max_loss_capital,
                        capital=actual_capital,
                    )

            # Step 3: 記錄每日權益
            daily_equity = free_capital
            for pos in active:
                unrealized = (current_price - pos.trade.entry_price) * pos.trade.shares
                if pos.trade.strategy == "BullPutSpread":
                    unrealized = 0
                daily_equity += unrealized
            equity_history.append(daily_equity)

        # 最終平倉
        last_idx = len(self.df) - 1
        last_date = str(self.df.loc[last_idx, "Date"].date())
        for pos in active:
            exit_price = float(self.df.loc[last_idx, "Close"])
            self._calc_trade_pnl(pos.trade, exit_price, last_idx)
            pos.trade.exit_date = last_date
            free_capital += pos.trade.capital_allocated + pos.trade.total_pnl
            closed_trades.append(pos.trade)

        return closed_trades, free_capital, equity_history

    # ── 策略解析器 ──

    def _baseline_resolver(self):
        def resolve(idx):
            return ("PureStock", 0.50, "", False)
        return resolve

    def _v2_regime_resolver(self, ma_signals):
        def resolve(idx):
            regime = self._get_v20_regime(idx)
            conf_tier = "HIGH" if ma_signals.iloc[idx] == 1 else "MEDIUM"
            strategy = V20_REGIME_MATRIX.get(regime, {}).get(conf_tier, "NONE")
            return (strategy, 0.50, "v2", strategy == "NONE")
        return resolve

    def _v23_signal_first_resolver(self, ma_signals, quality_tracker):
        def resolve(idx):
            regime = self._get_current_regime(idx)
            rolling_wr = quality_tracker.get_win_rate("donchian", idx)

            if rolling_wr is None:
                signal_quality = 0.85 if ma_signals.iloc[idx] == 1 else 0.55
                if signal_quality >= 0.85:
                    return ("BullPutSpread", 0.90, "L1_ELITE", False)
                elif signal_quality >= 0.70:
                    s = REGIME_STRATEGY_MAP.get(regime, {}).get("HIGH", "NONE")
                    return (s, signal_quality, "L2_REGIME", s == "NONE")
                elif signal_quality >= 0.50:
                    s = REGIME_STRATEGY_MAP.get(regime, {}).get("MEDIUM", "NONE")
                    return (s, signal_quality, "L2_REGIME", s == "NONE")
                else:
                    return ("NONE", 0, "L1_SKIP", True)

            elif rolling_wr >= 0.85:
                return ("BullPutSpread", 0.90, "L1_ELITE", False)
            elif rolling_wr < 0.50:
                return ("NONE", 0, "L1_SKIP", True)
            else:
                if rolling_wr >= 0.70:
                    conf_tier = "HIGH"
                elif rolling_wr >= 0.60:
                    conf_tier = "MEDIUM"
                else:
                    conf_tier = "LOW"
                s = REGIME_STRATEGY_MAP.get(regime, {}).get(conf_tier, "NONE")
                return (s, rolling_wr, "L2_REGIME", s == "NONE")

        return resolve

    # ── 主回測入口 ──

    def run_all_approaches(self, signal_method: str = "donchian") -> Dict[str, Any]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
跑三種方法的完整回測"""
        signals = generate_buy_signals(self.df, method=signal_method)
        signal_indices = list(signals[signals == 1].index)
        print(f"\n  🔔 {signal_method.upper()} 信號數: {len(signal_indices)}")

        if len(signal_indices) == 0:
            print("  ⚠️ 沒有信號")
            return {}

        ma_signals = generate_buy_signals(self.df, method="ma_cross")
        all_results = {}

        # ═══ Baseline: PureStock only (legacy fixed 25%) ═══
        print("\n  📊 Baseline (PureStock only, legacy 25% per trade, max 4)...")
        trades_bl, capital_bl, equity_bl = self._run_single_backtest_v23(
            signal_indices, "Baseline (PureStock)",
            self._baseline_resolver(),
            use_position_sizer=False, legacy_capital_pct=0.25, max_concurrent=4,
        )
        all_results["Baseline (PureStock)"] = self._build_result(
            "Baseline (PureStock)", trades_bl, equity_bl, capital_bl)
        print(f"     最終值: ${capital_bl:,.0f} | "
              f"交易數: {len(trades_bl)} | 勝率: {self._calc_win_rate(trades_bl):.1f}%")

        # ═══ v2 Regime-Aware (legacy fixed 25%) ═══
        print("\n  📊 v2 Regime-Aware (legacy 25% per trade, max 4)...")
        trades_v2, capital_v2, equity_v2 = self._run_single_backtest_v23(
            signal_indices, "v2 Regime-Aware",
            self._v2_regime_resolver(ma_signals),
            use_position_sizer=False, legacy_capital_pct=0.25, max_concurrent=4,
        )
        all_results["v2 Regime-Aware"] = self._build_result(
            "v2 Regime-Aware", trades_v2, equity_v2, capital_v2)
        print(f"     最終值: ${capital_v2:,.0f} | "
              f"交易數: {len(trades_v2)} | 勝率: {self._calc_win_rate(trades_v2):.1f}%")

        # ═══ v2.3 Signal-First + PositionSizer ═══
        print("\n  📊 v2.3 Signal-First + PositionSizer (max 2, strategy-weighted)...")

        quality_tracker = SignalQualityTracker(self.df, dte=self.dte)

        # Warmup pass
        print("      Pass 1: 暖身建立信號品質歷史...")
        trades_wu, cap_wu, eq_wu = self._run_single_backtest_v23(
            signal_indices, "v23_Warmup",
            self._baseline_resolver(),
            use_position_sizer=False, legacy_capital_pct=0.25, max_concurrent=4,
        )
        for t in trades_wu:
            ridx_list = self.df[self.df["Date"] == t.entry_date].index
            if len(ridx_list) > 0:
                quality_tracker.record_signal("donchian", ridx_list[0], t.win)

        wr_all = quality_tracker.get_win_rate_all("donchian")
        print(f"      Warmup 歷史勝率: {wr_all*100:.1f}%" if wr_all else "      歷史數據不足")

        # Main pass: v2.3 with PositionSizer
        print("      Pass 2: 信號品質優先 + PositionSizer...")
        trades_v23, capital_v23, equity_v23 = self._run_single_backtest_v23(
            signal_indices, "v2.3 Signal-First",
            self._v23_signal_first_resolver(ma_signals, quality_tracker),
            use_position_sizer=True, max_concurrent=2,
            quality_tracker=quality_tracker,
        )

        all_results["v2.3 Signal-First"] = self._build_result(
            "v2.3 Signal-First", trades_v23, equity_v23, capital_v23)
        print(f"     最終值: ${capital_v23:,.0f} | "
              f"交易數: {len(trades_v23)} | 勝率: {self._calc_win_rate(trades_v23):.1f}%")

        # 儲存權益曲線
        all_results["_equity_curves"] = {
            "Baseline (PureStock)": equity_bl,
            "v2 Regime-Aware": equity_v2,
            "v2.3 Signal-First": equity_v23,
        }
        all_results["_dates"] = [str(d.date()) for d in self.df["Date"]]
        all_results["_quality_tracker"] = quality_tracker

        return all_results

    def _calc_win_rate(self, trades: List[TradeV23]) -> float:
        if not trades:
            return 0.0
        return sum(1 for t in trades if t.win) / len(trades) * 100

    def _build_result(self, name: str, trades: List[TradeV23],
                      equity_curve: List[float], final_capital: float) -> ApproachResultV23:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
建立匯總結果"""
        if not trades:
            return ApproachResultV23(approach_name=name)

        num_trades = len(trades)
        total_pnl = sum(t.total_pnl for t in trades)
        win_count = sum(1 for t in trades if t.win)
        win_rate = win_count / num_trades * 100 if num_trades > 0 else 0
        avg_return = sum(t.total_return_pct for t in trades) / num_trades if num_trades > 0 else 0
        total_return = (final_capital - self.initial_capital) / self.initial_capital * 100

        # MaxDD
        max_dd = 0.0
        peak = equity_curve[0]
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak * 100 if peak > 0 else 0
            max_dd = max(max_dd, dd)

        # Sharpe
        daily_rets = []
        for i in range(1, len(equity_curve)):
            if equity_curve[i - 1] > 0:
                daily_rets.append((equity_curve[i] - equity_curve[i - 1]) / equity_curve[i - 1])
        if daily_rets and np.std(daily_rets) > 0:
            sharpe = (np.mean(daily_rets) / np.std(daily_rets)) * np.sqrt(252)
        else:
            sharpe = 0.0

        # 路由層分解
        layer_breakdown = defaultdict(list)
        for t in trades:
            layer_breakdown[t.routing_layer or "unknown"].append(t)

        return ApproachResultV23(
            approach_name=name,
            trades=trades,
            total_return_pct=round(total_return, 2),
            total_pnl=round(total_pnl, 2),
            sharpe_ratio=round(sharpe, 2),
            max_drawdown_pct=round(max_dd, 2),
            win_rate=round(win_rate, 1),
            avg_return_per_trade=round(avg_return, 2),
            num_trades=num_trades,
            final_capital=round(final_capital, 2),
            layer_breakdown=dict(layer_breakdown),
        )


# ══════════════════════════════════════════════════════════
# 時間段分析
# ══════════════════════════════════════════════════════════

def compute_period_breakdowns(equity_curve, dates):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算月度、季度回報"""
    min_len = min(len(equity_curve), len(dates))
    eq = equity_curve[:min_len]
    dt = dates[:min_len]
    df = pd.DataFrame({"date": pd.to_datetime(dt), "equity": eq})
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year_q"] = df["year"].astype(str) + "-Q" + df["quarter"].astype(str)
    df["year_m"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2)

    monthly = df.groupby("year_m").agg(
        start_equity=("equity", "first"), end_equity=("equity", "last")).reset_index()
    monthly["return_pct"] = (
        (monthly["end_equity"] - monthly["start_equity"]) / monthly["start_equity"] * 100).round(2)

    quarterly = df.groupby("year_q").agg(
        start_equity=("equity", "first"), end_equity=("equity", "last")).reset_index()
    quarterly["return_pct"] = (
        (quarterly["end_equity"] - quarterly["start_equity"]) / quarterly["start_equity"] * 100).round(2)

    return {"monthly": monthly, "quarterly": quarterly}


# ══════════════════════════════════════════════════════════
# 報告輸出
# ══════════════════════════════════════════════════════════

def print_v23_results(results, ticker, start_date, end_date, dte):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
打印 v2.3 回測結果"""
    equity_curves = results.get("_equity_curves", {})
    dates = results.get("_dates", [])
    quality_tracker = results.get("_quality_tracker", None)

    print(f"\n{'='*80}")
    print(f"  ⚔️ v2.3 四層架構組合拳 — $100K 模擬回測")
    print(f"{'='*80}")
    print(f"  股票: {ticker} | 期間: {start_date} → {end_date} | DTE={dte}")
    print(f"\n  🆕 v2.3 vs v2.2:")
    print(f"     決策層: L1 信號品質 + L2 市況路由 (不變)")
    print(f"     💰 倉位規模層: 策略級別配比 + 最多2倉 + DTE冷靜期 (NEW!)")
    print(f"     🛡️ 風險層: Delta/DTE/Premium/裸賣空檢查 (不變)")
    print(f"     策略權重: BullPutSpread=10%, PureStock=25%, CoveredCall=20%, ProtectivePut=15%")

    # ═══ 最終結果 ═══
    print(f"\n📊 最終結果對比")
    print(f"{'方法':<30} {'最終值':>10} {'總回報%':>8} {'Sharpe':>7} {'MaxDD%':>7} {'交易數':>6} {'勝率%':>7}")
    print(f"{'─'*80}")

    for key in ["Baseline (PureStock)", "v2 Regime-Aware", "v2.3 Signal-First"]:
        r = results.get(key)
        if r and r.num_trades > 0:
            print(
                f"{r.approach_name:<30} ${r.final_capital:>9,.0f} "
                f"{r.total_return_pct:>8.1f} {r.sharpe_ratio:>7.2f} "
                f"{r.max_drawdown_pct:>7.1f} {r.num_trades:>6} {r.win_rate:>7.1f}"
            )

    # ═══ 季度回報 (v2.3) ═══
    v23 = results.get("v2.3 Signal-First")
    if v23 and v23.num_trades > 0:
        eq = equity_curves.get("v2.3 Signal-First", [])
        if eq and dates:
            breakdowns = compute_period_breakdowns(eq, dates)

            print(f"\n📅 季度回報 (v2.3 Signal-First)")
            print(f"{'季度':<10} {'期初值':>12} {'期末值':>12} {'回報%':>8}")
            print(f"{'─'*50}")
            for _, row in breakdowns["quarterly"].iterrows():
                print(
                    f"{row['year_q']:<10} ${row['start_equity']:>11,.0f} "
                    f"${row['end_equity']:>11,.0f} {row['return_pct']:>7.1f}%"
                )

            print(f"\n📅 月度回報 (v2.3 Signal-First)")
            print(f"{'月份':<10} {'期初值':>12} {'期末值':>12} {'回報%':>8}")
            print(f"{'─'*50}")
            for _, row in breakdowns["monthly"].iterrows():
                print(
                    f"{row['year_m']:<10} ${row['start_equity']:>11,.0f} "
                    f"${row['end_equity']:>11,.0f} {row['return_pct']:>7.1f}%"
                )

    # ═══ v2.3 路由層分析 ═══
    if v23 and v23.layer_breakdown:
        print(f"\n📊 v2.3 四層路由分析")
        print(f"{'路由層級':<20} {'交易數':>6} {'總P&L':>12} {'勝率%':>7}")
        print(f"{'─'*50}")
        for layer in ["L1_ELITE", "L2_REGIME", "L1_SKIP"]:
            trades_list = v23.layer_breakdown.get(layer, [])
            if trades_list:
                total_pnl = sum(t.total_pnl for t in trades_list)
                wr = sum(1 for t in trades_list if t.win) / len(trades_list) * 100
                label = {"L1_ELITE": "L1 信號精英 🏆", "L2_REGIME": "L2 市況路由 🔀",
                         "L1_SKIP": "L1 跳過 ⛔"}.get(layer, layer)
                print(f"{label:<20} {len(trades_list):>6} ${total_pnl:>11,.0f} {wr:>7.1f}")

    # ═══ v2.3 交易詳情 ═══
    if v23 and v23.trades:
        print(f"\n📋 v2.3 Signal-First 交易詳情")
        print(f"{'開倉日':<12} {'平倉日':<12} {'策略':<16} {'P&L':>10} {'回報%':>8} {'權重':>6} {'層級':<12}")
        print(f"{'─'*80}")
        for t in v23.trades:
            weight_pct = (t.capital_allocated / INITIAL_CAPITAL * 100) if INITIAL_CAPITAL > 0 else 0
            print(
                f"{t.entry_date:<12} {t.exit_date:<12} {t.strategy:<16} "
                f"${t.total_pnl:>9,.0f} {t.total_return_pct:>7.1f}% "
                f"{weight_pct:>5.1f}% {t.routing_layer:<12}"
            )

    # ═══ 信號品質 ═══
    if quality_tracker:
        wr_donchian = quality_tracker.get_win_rate_all("donchian")
        if wr_donchian is not None:
            print(f"\n📡 信號品質追蹤器")
            print(f"  Donchian 歷史勝率: {wr_donchian*100:.1f}%")

    print(f"\n{'='*80}")


def save_v23_report(results, ticker, start_date, end_date, dte, signal_method):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
保存 v2.3 報告"""
    equity_curves = results.get("_equity_curves", {})
    dates = results.get("_dates", [])
    quality_tracker = results.get("_quality_tracker", None)

    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"combo_punch_v23_{ticker.replace('.','_')}_{now}.md"

    lines = []
    lines.append("# ⚔️ v2.3 四層架構組合拳 — $100K HKD 模擬回測")
    lines.append("")
    lines.append(f"> **股票**: {ticker} | **期間**: {start_date} → {end_date} | **DTE**: {dte}")
    lines.append(f"> **生成日期**: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"> **四層架構**: 決策層 → 💰倉位規模層 → 🛡️風險層 → ⚡行動層")
    lines.append(f"> **策略權重**: BullPutSpread=10% | PureStock=25% | CoveredCall=20% | ProtectivePut=15%")
    lines.append(f"> **持倉限制**: 最多 2 倉同時 | DTE 冷靜期 5 天 | 總期權風險 ≤20% NAV")
    lines.append("")
    lines.append("---")

    # 對比表
    lines.append("## 📊 最終結果對比")
    lines.append("")
    lines.append("| 方法 | 最終值 | 總回報% | Sharpe | MaxDD% | 交易數 | 勝率% |")
    lines.append("|------|------:|------:|------:|------:|:---:|------:|")

    for key in ["Baseline (PureStock)", "v2 Regime-Aware", "v2.3 Signal-First"]:
        r = results.get(key)
        if r and r.num_trades > 0:
            lines.append(
                f"| {r.approach_name} | ${r.final_capital:,.0f} | {r.total_return_pct:.1f}% | "
                f"{r.sharpe_ratio:.2f} | {r.max_drawdown_pct:.1f}% | {r.num_trades} | {r.win_rate:.1f}% |"
            )

    lines.append("")
    lines.append("---")

    # v2.3 季度回報
    v23 = results.get("v2.3 Signal-First")
    if v23 and v23.num_trades > 0:
        eq = equity_curves.get("v2.3 Signal-First", [])
        if eq and dates:
            breakdowns = compute_period_breakdowns(eq, dates)
            lines.append("## 📅 季度回報 (v2.3 Signal-First)")
            lines.append("")
            lines.append("| 季度 | 期初值 | 期末值 | 回報% |")
            lines.append("|------|------:|------:|------:|")
            for _, row in breakdowns["quarterly"].iterrows():
                lines.append(
                    f"| {row['year_q']} | ${row['start_equity']:,.0f} | "
                    f"${row['end_equity']:,.0f} | {row['return_pct']:.1f}% |"
                )

            lines.append("")
            lines.append("## 📅 月度回報 (v2.3 Signal-First)")
            lines.append("")
            lines.append("| 月份 | 期初值 | 期末值 | 回報% |")
            lines.append("|------|------:|------:|------:|")
            for _, row in breakdowns["monthly"].iterrows():
                lines.append(
                    f"| {row['year_m']} | ${row['start_equity']:,.0f} | "
                    f"${row['end_equity']:,.0f} | {row['return_pct']:.1f}% |"
                )
            lines.append("")

    # 交易詳情
    if v23 and v23.trades:
        lines.append("---")
        lines.append("")
        lines.append("## 📋 v2.3 Signal-First 交易詳情")
        lines.append("")
        lines.append("| 開倉日 | 平倉日 | 策略 | P&L | 回報% | 權重% | 層級 |")
        lines.append("|------|------|------|------:|------:|------:|------|")
        for t in v23.trades:
            weight_pct = (t.capital_allocated / INITIAL_CAPITAL * 100) if INITIAL_CAPITAL > 0 else 0
            lines.append(
                f"| {t.entry_date} | {t.exit_date} | {t.strategy} | "
                f"${t.total_pnl:,.0f} | {t.total_return_pct:.1f}% | {weight_pct:.1f}% | {t.routing_layer} |"
            )

    lines.append("")
    lines.append("---")
    lines.append(f"*報告由組合拳 v2.3 四層架構回測引擎自動生成 | {datetime.now().strftime('%Y-%m-%d %H:%M')}*")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  📝 報告已保存: {report_path}")

    # CSV 導出
    csv_path = REPORTS_DIR / f"equity_curve_v23_{ticker.replace('.', '_')}.csv"
    eq_df = pd.DataFrame({"Date": pd.to_datetime(dates)})
    for approach_name, eq in equity_curves.items():
        if len(eq) == len(dates):
            eq_df[approach_name] = eq
    eq_df.to_csv(csv_path, index=False)
    print(f"  📊 權益曲線已保存: {csv_path}")

    return report_path


# ══════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════

def run_full_backtest_v23(
    ticker: str = "0700.HK",
    start_date: str = "2024-01-01",
    end_date: str = "2025-12-31",
    dte: int = DTE_DEFAULT,
    signal_method: str = "donchian",
) -> dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
主入口：跑完整 v2.3 $100K 回測"""

    print(f"\n{'='*80}")
    print(f"  ⚔️  組合拳 v2.3 四層架構 $100K 模擬回測: {ticker}")
    print(f"  期間: {start_date} → {end_date} | DTE={dte} | 信號={signal_method.upper()}")
    print(f"  🆕 倉位規模層: 策略配比 + 最多2倉 + DTE冷靜期 + 總風險≤20%NAV")
    print(f"{'='*80}")

    # 載入數據
    df = load_stock_data(ticker)
    df = df[(df["Date"] >= start_date) & (df["Date"] <= end_date)].reset_index(drop=True)
    print(f"  📊 載入 {len(df)} 個交易日數據")
    print(f"  價格範圍: {df['Close'].min():.2f} - {df['Close'].max():.2f}")
    print(f"  買入持有回報: {(df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100:.1f}%")

    if len(df) < 50:
        print("  ❌ 數據不足")
        return {}

    # 初始化回測引擎
    backtester = ComboBacktestV23(
        df, ticker=ticker, dte=dte,
        otm_call_pct=1.05, otm_put_pct=0.95, far_otm_put_pct=0.90
    )

    # 跑三種方法
    results = backtester.run_all_approaches(signal_method=signal_method)

    if not results:
        print("  ❌ 無回測結果")
        return {}

    # 打印結果
    print_v23_results(results, ticker, start_date, end_date, dte)

    # 保存報告
    print("  💾 保存報告...")
    save_v23_report(results, ticker, start_date, end_date, dte, signal_method)

    return results


# ══════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="組合拳 v2.3 四層架構 $100K 模擬回測")
    parser.add_argument("--ticker", default="0700.HK", help="股票代碼")
    parser.add_argument("--start", default="2024-01-01", help="開始日期")
    parser.add_argument("--end", default="2025-12-31", help="結束日期")
    parser.add_argument("--dte", type=int, default=DTE_DEFAULT, help="到期天數")
    parser.add_argument("--signal", default="donchian", help="信號方法 (donchian/ma_cross)")
    parser.add_argument("--capital", type=float, default=INITIAL_CAPITAL, help="初始資金 (HKD)")
    args = parser.parse_args()

    run_full_backtest_v23(
        ticker=args.ticker,
        start_date=args.start,
        end_date=args.end,
        dte=args.dte,
        signal_method=args.signal,
    )

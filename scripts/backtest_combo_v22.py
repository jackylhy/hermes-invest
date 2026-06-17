#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

組合拳 v2.2 信號品質優先回測引擎 — $100K HKD 模擬回測
Combo Punch Signal-Quality-First Backtest v2.2

核心改進 vs v2.1：
- $100,000 HKD 初始資金，25% 倉位分配（最多 4 個並行持倉）
- 佣金模型：0.15% 買入 + 0.1% 印花稅 = 0.25% 每邊，來回 0.5%
- 信號品質：擴展窗口歷史勝率（同方法過往信號，30天後股票是否上漲）
- 時間段明細報告：季度和月度回報分解
- 每日權益曲線 CSV 導出

比較三種方法：
- Baseline (PureStock only)：Donchian 信號，始終 PureStock
- v2 Regime-Aware：僅市況檢測路由（無信號品質）
- v2.1 Signal-First：完整 v2.1 路由，含信號品質 Layer 1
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
    RegimeDetector, RegimeResult,
    REGIME_BULL_TREND, REGIME_SLOW_BULL, REGIME_BEAR_TREND, REGIME_SIDEWAYS,
    REGIME_HIGH_VOL_RALLY, REGIME_HIGH_VOL_CRASH, REGIME_CRASH, REGIME_LABELS,
)

DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ══════════════════════════════════════════════════════════
# 全局配置
# ══════════════════════════════════════════════════════════

INITIAL_CAPITAL = 100_000.0     # $100K HKD
POSITION_SIZE_PCT = 0.25        # 25% per trade
MAX_CONCURRENT_POSITIONS = 4
COMMISSION_BUY_PCT = 0.0015     # 0.15% brokerage
STAMP_DUTY_PCT = 0.001          # 0.1% stamp duty
COMMISSION_PER_SIDE = COMMISSION_BUY_PCT + STAMP_DUTY_PCT  # 0.25%
COMMISSION_ROUND_TRIP = COMMISSION_PER_SIDE * 2            # 0.5%

DTE_DEFAULT = 30
RISK_FREE_RATE = 0.02
SHARES_PER_LOT = 100            # HK lot size

FILE_MAP = {
    "0700.HK": "0700_HK.parquet",
    "3690.HK": "3690_HK.parquet",
    "9988.HK": "9988_HK.parquet",
    "0388.HK": "0388_HK.parquet",
    "0005.HK": "0005_HK.parquet",
}

# v2.1 策略矩陣（7種市況 × 3層信心度）
REGIME_STRATEGY_MAP = {
    REGIME_BULL_TREND:      {"HIGH": "BullPutSpread", "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_SLOW_BULL:       {"HIGH": "PureStock",     "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_BEAR_TREND:      {"HIGH": "NONE",          "MEDIUM": "ProtectivePut", "LOW": "NONE"},
    REGIME_SIDEWAYS:        {"HIGH": "CoveredCall",   "MEDIUM": "CoveredCall",  "LOW": "NONE"},
    REGIME_HIGH_VOL_RALLY:  {"HIGH": "BullPutSpread", "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_HIGH_VOL_CRASH:  {"HIGH": "ProtectivePut", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
    REGIME_CRASH:           {"HIGH": "BullPutSpread", "MEDIUM": "NONE", "LOW": "NONE"},
}

ALL_V21_REGIMES = [
    REGIME_BULL_TREND, REGIME_SLOW_BULL, REGIME_BEAR_TREND, REGIME_SIDEWAYS,
    REGIME_HIGH_VOL_RALLY, REGIME_HIGH_VOL_CRASH, REGIME_CRASH,
]


# ══════════════════════════════════════════════════════════
# 資料結構
# ══════════════════════════════════════════════════════════

@dataclass
class TradeV22:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
單筆交易記錄 v2.2"""
    ticker: str
    approach: str          # "Baseline" | "v2_RegimeAware" | "v21_SignalFirst"
    strategy: str          # "PureStock" | "CoveredCall" | "ProtectivePut" | "BullPutSpread"
    regime: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    shares: int = 0
    capital_allocated: float = 0.0      # 分配的資金
    option_premium: float = 0.0
    option_strike: float = 0.0
    option_strike2: float = 0.0
    stock_pnl: float = 0.0
    option_pnl: float = 0.0
    commission_cost: float = 0.0        # 總佣金
    total_pnl: float = 0.0
    total_return_pct: float = 0.0       # 相對於分配資金的回報%
    portfolio_return_pct: float = 0.0   # 相對於總資產的回報%
    days_held: int = 0
    win: bool = False
    confidence: float = 0.0
    signal_win_rate: float = 0.0
    routing_layer: str = ""

    @property
    def trade_value(self) -> float:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
交易金額（股票部分）"""
        return self.entry_price * self.shares


@dataclass
class ActivePosition:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
活躍持倉"""
    trade: TradeV22
    entry_idx: int
    exit_idx: int


@dataclass
class ApproachResultV22:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
單一方法的回測結果"""
    approach_name: str
    trades: List[TradeV22] = field(default_factory=list)
    total_return_pct: float = 0.0
    total_pnl: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown_pct: float = 0.0
    win_rate: float = 0.0
    avg_return_per_trade: float = 0.0
    num_trades: int = 0
    final_capital: float = INITIAL_CAPITAL
    regime_breakdown: Dict[str, List[TradeV22]] = field(default_factory=dict)
    layer_breakdown: Dict[str, List[TradeV22]] = field(default_factory=dict)


# ══════════════════════════════════════════════════════════
# 輔助工具
# ══════════════════════════════════════════════════════════

def load_stock_data(ticker: str) -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
載入股票 K 線數據"""
    filename = FILE_MAP.get(ticker, f"{ticker.replace('.', '_')}.parquet")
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
        return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)


def estimate_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算歷史波動率（年化）"""
    returns = df["Close"].pct_change()
    vol = returns.rolling(window).std() * math.sqrt(252)
    return vol.fillna(0.30)


def calculate_sharpe(daily_returns: List[float], risk_free: float = 0.02) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算 Sharpe Ratio（年化）"""
    if len(daily_returns) < 2:
        return 0.0
    arr = np.array(daily_returns)
    excess = np.mean(arr) - risk_free / 252
    std = np.std(arr, ddof=1)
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


def compute_commission(trade_value: float, option_premium: float, shares: int,
                       strategy: str) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    計算佣金成本

    - 股票部分：買入 0.15% + 0.1% 印花稅，賣出 0.15% + 0.1% 印花稅
    - 期權部分：0.15% 佣金（沒有印花稅）
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    if strategy == "BullPutSpread":
        # 純期權策略：兩邊期權佣金
        return abs(option_premium) * shares * COMMISSION_BUY_PCT * 2
    elif strategy == "ProtectivePut":
        # 股票佣金 + 期權佣金
        stock_comm = trade_value * COMMISSION_PER_SIDE * 2  # 買+賣
        opt_comm = abs(option_premium) * shares * COMMISSION_BUY_PCT * 2
        return stock_comm + opt_comm
    elif strategy == "CoveredCall":
        # 股票佣金 + 期權佣金
        stock_comm = trade_value * COMMISSION_PER_SIDE * 2
        opt_comm = abs(option_premium) * shares * COMMISSION_BUY_PCT * 2
        return stock_comm + opt_comm
    else:
        # PureStock: 股票買賣佣金
        return trade_value * COMMISSION_PER_SIDE * 2


# ══════════════════════════════════════════════════════════
# 信號品質計算器 v2.2（擴展窗口歷史勝率）
# ══════════════════════════════════════════════════════════

class SignalQualityTrackerV22:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    擴展窗口信號品質追蹤器

    對每個信號日期，回溯同方法歷史信號，檢查30天後股票是否上漲。
    需要至少 3 個歷史信號才具備統計意義。

    支援多種信號方法（donchian / ma_cross），每個方法獨立追蹤。
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


    def __init__(self, df: pd.DataFrame, dte: int = 30, min_samples: int = 3):
        self.df = df
        self.dte = dte
        self.min_samples = min_samples
        # 每個方法的信號記錄：[(signal_idx, entry_date_idx, was_win), ...]
        self._records: Dict[str, List[Tuple[int, int, bool]]] = defaultdict(list)

    def record_signal(self, method: str, signal_idx: int, was_win: bool):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
記錄一個信號的結果"""
        self._records[method].append((signal_idx, signal_idx, was_win))

    def get_win_rate(self, method: str, signal_idx: int) -> Optional[float]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        獲取擴展窗口歷史勝率

        只看 signal_idx 之前的同方法信號。
        返回 None 表示歷史數據不足。
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        records = self._records.get(method, [])
        past = [(si, wi) for (si, _, wi) in records if si < signal_idx]

        if len(past) < self.min_samples:
            return None

        wins = sum(1 for _, w in past if w)
        return wins / len(past)

    def get_win_rate_all(self, method: str) -> Optional[float]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
獲取全部歷史勝率"""
        records = self._records.get(method, [])
        if len(records) < self.min_samples:
            return None
        wins = sum(1 for _, _, w in records if w)
        return wins / len(records)

    def precompute_from_signals(self, method: str, signal_indices: List[int]):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        預計算：對每個信號，計算其擴展窗口歷史勝率。
        這模擬了真實場景——只用已知歷史數據。
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        pass  # Will be computed on-the-fly during backtest


# ══════════════════════════════════════════════════════════
# Capital Manager — 資金管理
# ══════════════════════════════════════════════════════════

class CapitalManager:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
管理 $100K HKD 資金池、持倉、佣金"""

    def __init__(self, initial_capital: float = INITIAL_CAPITAL,
                 position_pct: float = POSITION_SIZE_PCT,
                 max_positions: int = MAX_CONCURRENT_POSITIONS):
        self.initial_capital = initial_capital
        self.free_capital = initial_capital
        self.position_pct = position_pct
        self.max_positions = max_positions
        self.active_positions: List[ActivePosition] = []
        self.closed_trades: List[TradeV22] = []
        self.equity_history: List[Tuple[str, float]] = []  # (date, equity)

        # 每日追蹤
        self._daily_equity: Dict[str, float] = {}

    @property
    def total_equity(self) -> float:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
當前總資產 = 可用資金 + 活躍持倉的未實現 P&L"""
        equity = self.free_capital
        for pos in self.active_positions:
            equity += pos.trade.capital_allocated + pos.trade.total_pnl
        return equity

    def can_open_position(self, current_date_idx: int) -> bool:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
檢查是否可以開新倉"""
        # 先清理過期持倉
        self._close_expired(current_date_idx)
        return len(self.active_positions) < self.max_positions

    def allocate_capital(self) -> float:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
分配 25% 的當前可用資金作為新倉位"""
        return self.free_capital * self.position_pct

    def open_position(self, trade: TradeV22, entry_idx: int, exit_idx: int):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
開倉：從可用資金扣除分配金額"""
        if trade.capital_allocated > self.free_capital:
            trade.capital_allocated = self.free_capital
            # 重新計算股數
            if trade.strategy == "BullPutSpread":
                trade.shares = max(1, int(trade.capital_allocated / (trade.entry_price * 0.1) / SHARES_PER_LOT)) * SHARES_PER_LOT
            else:
                trade.shares = max(SHARES_PER_LOT, int(trade.capital_allocated / trade.entry_price / SHARES_PER_LOT) * SHARES_PER_LOT)

        self.free_capital -= trade.capital_allocated
        self.active_positions.append(ActivePosition(trade=trade, entry_idx=entry_idx, exit_idx=exit_idx))

    def close_position(self, pos: ActivePosition, current_date_idx: int,
                       current_price: float, vol: float):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        平倉：計算實際 P&L 並把資金 + P&L 加回可用資金

        這裡重新計算實際 P&L，並套用佣金。
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        trade = pos.trade
        trade.exit_price = current_price

        T = trade.days_held / 365.0
        sigma = vol if vol > 0 else 0.35

        # 根據策略重新計算 P&L
        if trade.strategy == "PureStock":
            gross_pnl = (current_price - trade.entry_price) * trade.shares
            trade.stock_pnl = gross_pnl
            trade.option_pnl = 0.0
            trade.commission_cost = compute_commission(
                trade.trade_value, 0, trade.shares, "PureStock")

        elif trade.strategy == "CoveredCall":
            strike = trade.option_strike
            premium = trade.option_premium
            if current_price > strike:
                stock_pnl = (strike - trade.entry_price) * trade.shares
            else:
                stock_pnl = (current_price - trade.entry_price) * trade.shares
            option_pnl = premium * trade.shares
            trade.stock_pnl = stock_pnl
            trade.option_pnl = option_pnl
            trade.commission_cost = compute_commission(
                trade.trade_value, premium, trade.shares, "CoveredCall")

        elif trade.strategy == "ProtectivePut":
            put_strike = trade.option_strike
            put_cost = abs(trade.option_premium)
            if current_price < put_strike:
                stock_pnl = (current_price - trade.entry_price) * trade.shares
                option_pnl = ((put_strike - current_price) - put_cost) * trade.shares
            else:
                stock_pnl = (current_price - trade.entry_price) * trade.shares
                option_pnl = -put_cost * trade.shares
            trade.stock_pnl = stock_pnl
            trade.option_pnl = option_pnl
            trade.commission_cost = compute_commission(
                trade.trade_value, put_cost, trade.shares, "ProtectivePut")

        elif trade.strategy == "BullPutSpread":
            short_strike = trade.option_strike
            long_strike = trade.option_strike2
            net_credit = trade.option_premium
            spread_width = short_strike - long_strike

            if current_price >= short_strike:
                option_pnl = net_credit * trade.shares
            elif current_price <= long_strike:
                option_pnl = (net_credit - spread_width) * trade.shares
            else:
                short_payoff = -(short_strike - current_price)
                long_payoff = long_strike - current_price
                option_pnl = (net_credit + short_payoff + long_payoff) * trade.shares

            trade.stock_pnl = 0.0
            trade.option_pnl = option_pnl
            trade.commission_cost = compute_commission(
                0, net_credit, trade.shares, "BullPutSpread")

        else:
            trade.stock_pnl = 0.0
            trade.option_pnl = 0.0
            trade.commission_cost = 0.0

        # 淨 P&L（扣除佣金）
        trade.total_pnl = trade.stock_pnl + trade.option_pnl - trade.commission_cost
        trade.win = trade.total_pnl > 0

        if trade.capital_allocated > 0:
            trade.total_return_pct = trade.total_pnl / trade.capital_allocated * 100
            trade.portfolio_return_pct = trade.total_pnl / self.initial_capital * 100
        else:
            trade.total_return_pct = 0.0
            trade.portfolio_return_pct = 0.0

        # 資金回籠
        self.free_capital += trade.capital_allocated + trade.total_pnl
        self.closed_trades.append(trade)

    def _close_expired(self, current_date_idx: int):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
關閉已到期的持倉（需要外部提供價格數據）"""
        # 標記為需要外部 close_position 呼叫
        # 這裡只做標記，實際關倉由 backtester 控制
        pass

    def get_daily_returns(self) -> List[float]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
從權益曲線計算每日回報"""
        if len(self.equity_history) < 2:
            return []
        returns = []
        for i in range(1, len(self.equity_history)):
            prev_eq = self.equity_history[i - 1][1]
            curr_eq = self.equity_history[i][1]
            if prev_eq > 0:
                returns.append((curr_eq - prev_eq) / prev_eq)
            else:
                returns.append(0.0)
        return returns


# ══════════════════════════════════════════════════════════
# v2.2 回測引擎
# ══════════════════════════════════════════════════════════

class ComboBacktestV22:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
v2.2 信號品質優先 + $100K 資本回測引擎"""

    # v2.0 矩陣（用於對比）- 將新市況映射回舊分類
    V20_REGIME_MATRIX = {
        REGIME_BULL_TREND:  {"HIGH": "BullPutSpread", "MEDIUM": "PureStock", "LOW": "PureStock"},
        REGIME_BEAR_TREND:  {"HIGH": "NONE", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
        REGIME_SIDEWAYS:    {"HIGH": "CoveredCall", "MEDIUM": "CoveredCall", "LOW": "NONE"},
        "HIGH_VOL":         {"HIGH": "ProtectivePut", "MEDIUM": "ProtectivePut", "LOW": "NONE"},
        REGIME_CRASH:       {"HIGH": "BullPutSpread", "MEDIUM": "NONE", "LOW": "NONE"},
    }

    def __init__(
        self,
        df: pd.DataFrame,
        ticker: str = "0700.HK",
        dte: int = DTE_DEFAULT,
        otm_call_pct: float = 1.05,
        otm_put_pct: float = 0.95,
        far_otm_put_pct: float = 0.90,
        risk_free_rate: float = RISK_FREE_RATE,
        initial_capital: float = INITIAL_CAPITAL,
    ):
        self.df = df
        self.ticker = ticker
        self.dte = dte
        self.otm_call_pct = otm_call_pct
        self.otm_put_pct = otm_put_pct
        self.far_otm_put_pct = far_otm_put_pct
        self.r = risk_free_rate
        self.initial_capital = initial_capital
        self.vol_series = estimate_volatility(df)

        # RegimeDetector
        self.detector = RegimeDetector(
            adx_threshold=25, adx_period=14, ma_period=20,
            vol_window=20, crash_threshold=-0.15,
        )

        # Pre-compute regimes
        print("  🔍 預計算全部 v2.1 市況...")
        self.regimes = self.detector.detect_batch(df)
        regime_counts = self.regimes.value_counts()
        print(f"  市況分佈: {dict(regime_counts)}")

        # Map v2.1 → v2.0 for comparison
        self._v20_map = {
            REGIME_SLOW_BULL: REGIME_SIDEWAYS,
            REGIME_HIGH_VOL_RALLY: "HIGH_VOL",
            REGIME_HIGH_VOL_CRASH: "HIGH_VOL",
        }

    def _get_v20_regime(self, idx: int) -> str:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
獲取 v2.0 市況分類"""
        v21_regime = self.regimes.iloc[idx] if idx < len(self.regimes) else REGIME_SIDEWAYS
        return self._v20_map.get(v21_regime, v21_regime)

    def _get_current_regime(self, idx: int) -> str:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
獲取當前 v2.1 市況"""
        if idx < 0 or idx >= len(self.regimes):
            return REGIME_SIDEWAYS
        return self.regimes.iloc[idx]

    def _find_exit_idx(self, entry_idx: int) -> int:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
找到平倉日期索引"""
        exit_idx = entry_idx + self.dte
        if exit_idx >= len(self.df):
            return len(self.df) - 1
        return exit_idx

    def _calculate_entry_details(self, idx: int, strategy: str, capital: float):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        計算開倉細節：股數、期權參數

        Returns: dict with shares, option_strike, option_strike2, option_premium, capital_allocated
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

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
            premium = black_scholes_price(entry_price, strike, T, self.r, sigma, "CALL")
            actual_capital = shares * entry_price
            return dict(shares=shares, actual_capital=actual_capital,
                        option_strike=strike, option_strike2=0, option_premium=premium)

        elif strategy == "ProtectivePut":
            shares = max(SHARES_PER_LOT, int(capital / entry_price / SHARES_PER_LOT) * SHARES_PER_LOT)
            put_strike = entry_price * self.otm_put_pct
            put_cost = black_scholes_price(entry_price, put_strike, T, self.r, sigma, "PUT")
            actual_capital = shares * (entry_price + put_cost)
            return dict(shares=shares, actual_capital=actual_capital,
                        option_strike=put_strike, option_strike2=0, option_premium=-put_cost)

        elif strategy == "BullPutSpread":
            short_strike = entry_price * self.otm_put_pct
            long_strike = entry_price * self.far_otm_put_pct
            short_premium = black_scholes_price(entry_price, short_strike, T, self.r, sigma, "PUT")
            long_premium = black_scholes_price(entry_price, long_strike, T, self.r, sigma, "PUT")
            net_credit = short_premium - long_premium
            spread_width = short_strike - long_strike

            # BullPutSpread 的保證金需求 = spread_width - net_credit
            margin_per_share = max(0, spread_width - net_credit)
            if margin_per_share <= 0:
                margin_per_share = entry_price * 0.1
            shares = max(SHARES_PER_LOT, int(capital / margin_per_share / SHARES_PER_LOT) * SHARES_PER_LOT)
            actual_capital = margin_per_share * shares
            return dict(shares=shares, actual_capital=actual_capital,
                        option_strike=short_strike, option_strike2=long_strike, option_premium=net_credit)

        return dict(shares=0, actual_capital=0, option_strike=0, option_strike2=0, option_premium=0)

    # ── 交易模擬（使用預計算的 P&L 計算） ──

    def _simulate_trade_close(self, trade: TradeV22, exit_idx: int) -> TradeV22:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
根據策略計算平倉 P&L"""
        entry_price = trade.entry_price
        exit_price = float(self.df.loc[exit_idx, "Close"])
        trade.exit_price = exit_price
        trade.days_held = exit_idx - self.df[self.df["Date"] == trade.entry_date].index[0]

        if trade.strategy == "PureStock":
            gross_pnl = (exit_price - entry_price) * trade.shares
            trade.stock_pnl = gross_pnl
            trade.option_pnl = 0.0
            trade.commission_cost = compute_commission(
                trade.trade_value, 0, trade.shares, "PureStock")

        elif trade.strategy == "CoveredCall":
            strike = trade.option_strike
            premium = trade.option_premium
            if exit_price > strike:
                stock_pnl = (strike - entry_price) * trade.shares
            else:
                stock_pnl = (exit_price - entry_price) * trade.shares
            option_pnl = premium * trade.shares
            trade.stock_pnl = stock_pnl
            trade.option_pnl = option_pnl
            trade.commission_cost = compute_commission(
                trade.trade_value, premium, trade.shares, "CoveredCall")

        elif trade.strategy == "ProtectivePut":
            put_strike = trade.option_strike
            put_cost = abs(trade.option_premium)
            if exit_price < put_strike:
                stock_pnl = (exit_price - entry_price) * trade.shares
                option_pnl = ((put_strike - exit_price) - put_cost) * trade.shares
            else:
                stock_pnl = (exit_price - entry_price) * trade.shares
                option_pnl = -put_cost * trade.shares
            trade.stock_pnl = stock_pnl
            trade.option_pnl = option_pnl
            trade.commission_cost = compute_commission(
                trade.trade_value, put_cost, trade.shares, "ProtectivePut")

        elif trade.strategy == "BullPutSpread":
            short_strike = trade.option_strike
            long_strike = trade.option_strike2
            net_credit = trade.option_premium
            spread_width = short_strike - long_strike

            if exit_price >= short_strike:
                option_pnl = net_credit * trade.shares
            elif exit_price <= long_strike:
                option_pnl = (net_credit - spread_width) * trade.shares
            else:
                short_payoff = -(short_strike - exit_price)
                long_payoff = long_strike - exit_price
                option_pnl = (net_credit + short_payoff + long_payoff) * trade.shares

            trade.stock_pnl = 0.0
            trade.option_pnl = option_pnl
            trade.commission_cost = compute_commission(
                0, net_credit, trade.shares, "BullPutSpread")

        # 淨 P&L
        trade.total_pnl = trade.stock_pnl + trade.option_pnl - trade.commission_cost
        trade.win = trade.total_pnl > 0

        if trade.capital_allocated > 0:
            trade.total_return_pct = trade.total_pnl / trade.capital_allocated * 100
            trade.portfolio_return_pct = trade.total_pnl / self.initial_capital * 100

        return trade

    def _create_trade_record(self, idx: int, strategy: str, approach: str, regime: str,
                              entry_details: dict, confidence: float = 0.5,
                              signal_win_rate: float = 0.0, routing_layer: str = "") -> TradeV22:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
建立交易記錄"""
        entry_price = float(self.df.loc[idx, "Close"])
        entry_date = str(self.df.loc[idx, "Date"].date())

        return TradeV22(
            ticker=self.ticker,
            approach=approach,
            strategy=strategy,
            regime=regime,
            entry_date=entry_date,
            exit_date="",
            entry_price=entry_price,
            exit_price=0.0,
            shares=entry_details.get("shares", 0),
            capital_allocated=entry_details.get("actual_capital", 0),
            option_premium=entry_details.get("option_premium", 0),
            option_strike=entry_details.get("option_strike", 0),
            option_strike2=entry_details.get("option_strike2", 0),
            confidence=confidence,
            signal_win_rate=signal_win_rate,
            routing_layer=routing_layer,
        )

    # ── 單一方法回測（核心） ──

    def _run_single_backtest(
        self,
        signal_indices: List[int],
        approach_name: str,
        strategy_resolver,       # callable: (idx) -> (strategy, confidence, routing_layer)
        skip_quality_filter: bool = False,
    ) -> Tuple[List[TradeV22], CapitalManager, List[float]]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        執行單一方法的完整回測

        Args:
            signal_indices: 信號日期索引列表
            approach_name: 方法名稱
            strategy_resolver: 策略決策函數
            skip_quality_filter: 是否跳過信號品質過濾

        Returns:
            (trades, capital_manager, daily_equity)
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        cap = CapitalManager(initial_capital=self.initial_capital)
        active: List[ActivePosition] = []  # (trade, exit_idx)
        daily_equity = []

        # 遍歷每一天
        for day_idx in range(len(self.df)):
            date_str = str(self.df.loc[day_idx, "Date"].date())

            # 1. 檢查持倉到期 → 平倉
            closed = []
            for pos in active:
                if day_idx >= pos.exit_idx:
                    self._simulate_trade_close(pos.trade, day_idx)
                    pos.trade.exit_date = date_str
                    cap.free_capital += pos.trade.capital_allocated + pos.trade.total_pnl
                    cap.closed_trades.append(pos.trade)
                    closed.append(pos)

            for pos in closed:
                active.remove(pos)

            # 2. 檢查是否有信號 → 開倉
            if day_idx in signal_indices and day_idx >= 20:
                # Max concurrent position check (L3 Risk Filter)
                if len(active) >= MAX_CONCURRENT_POSITIONS:
                    continue

                # 調用策略決策器
                strategy, confidence, routing_layer, skip = strategy_resolver(day_idx)

                if skip or strategy == "NONE":
                    continue

                # 計算倉位分配
                alloc_capital = cap.allocate_capital()

                # 計算開倉細節
                details = self._calculate_entry_details(day_idx, strategy, alloc_capital)
                actual_capital = details.get("actual_capital", 0)

                if actual_capital <= 0 or actual_capital > cap.free_capital:
                    continue

                # 獲取市況
                regime = self._get_current_regime(day_idx)

                # 建立交易記錄
                trade = self._create_trade_record(
                    day_idx, strategy, approach_name, regime, details,
                    confidence=confidence, routing_layer=routing_layer)

                if trade.shares <= 0:
                    continue

                # 開倉
                cap.free_capital -= actual_capital
                exit_idx = self._find_exit_idx(day_idx)
                active.append(ActivePosition(trade=trade, entry_idx=day_idx, exit_idx=exit_idx))

            # 3. 記錄每日權益
            equity = cap.free_capital
            for pos in active:
                current_price = float(self.df.loc[day_idx, "Close"])
                # 粗略估計未實現 P&L（僅股票部分，用於權益曲線）
                unrealized = (current_price - pos.trade.entry_price) * pos.trade.shares
                if pos.trade.strategy == "BullPutSpread":
                    # 簡化：用 linspace 估算
                    unrealized = 0  # 純期權策略，未實現較難估算
                equity += pos.trade.capital_allocated + unrealized

            daily_equity.append(equity)

        # 最後平倉所有剩餘持倉
        last_idx = len(self.df) - 1
        last_date = str(self.df.loc[last_idx, "Date"].date())
        for pos in active:
            self._simulate_trade_close(pos.trade, last_idx)
            pos.trade.exit_date = last_date
            cap.free_capital += pos.trade.capital_allocated + pos.trade.total_pnl
            cap.closed_trades.append(pos.trade)

        daily_equity[-1] = cap.free_capital  # 最終權益

        return cap.closed_trades, cap, daily_equity

    # ── 策略解析器（closure factories） ──

    def _baseline_resolver(self, quality_tracker=None):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Baseline: PureStock only"""
        def resolve(idx):
            return ("PureStock", 0.50, "", False)
        return resolve

    def _v2_regime_resolver(self, ma_signals):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
v2 Regime-Aware: 市況路由（無信號品質）"""
        def resolve(idx):
            regime = self._get_v20_regime(idx)

            # 信心度：Donchian + MA_CROSS → HIGH, 純 Donchian → MEDIUM
            if ma_signals.iloc[idx] == 1:
                conf_tier = "HIGH"
            else:
                conf_tier = "MEDIUM"

            strategy = self.V20_REGIME_MATRIX.get(regime, {}).get(conf_tier, "NONE")
            confidence = {"HIGH": 0.85, "MEDIUM": 0.60, "LOW": 0.40}.get(conf_tier, 0.50)
            return (strategy, confidence, "v2", strategy == "NONE")

        return resolve

    def _v21_signal_first_resolver(self, ma_signals, quality_tracker):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        v2.1 Signal-First: 三層路由

        L1: 信號品質 >= 85% → BullPutSpread 直接
        L1: 信號品質 < 50% → 跳過
        L2: 信號品質 50-85% → 市況路由
           HIGH: >= 70%
           MEDIUM: 60-70%
           LOW: 50-60%
        L3: 風險過濾 → max 4 positions（由 CapitalManager 控制）
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        def resolve(idx):
            regime = self._get_current_regime(idx)

            # 獲取擴展窗口歷史勝率
            rolling_wr = quality_tracker.get_win_rate("donchian", idx)

            if rolling_wr is None:
                # 尚無足夠歷史 → 用 MA_CROSS 品質作為 fallback
                if ma_signals.iloc[idx] == 1:
                    signal_quality = 0.85
                else:
                    signal_quality = 0.55

                if signal_quality >= 0.85:
                    strategy = "BullPutSpread"
                    layer = "L1_ELITE"
                elif signal_quality >= 0.70:
                    strategy = REGIME_STRATEGY_MAP.get(regime, {}).get("HIGH", "NONE")
                    layer = "L2_REGIME"
                elif signal_quality >= 0.60:
                    strategy = REGIME_STRATEGY_MAP.get(regime, {}).get("MEDIUM", "NONE")
                    layer = "L2_REGIME"
                elif signal_quality >= 0.50:
                    strategy = REGIME_STRATEGY_MAP.get(regime, {}).get("LOW", "NONE")
                    layer = "L2_REGIME"
                else:
                    return ("NONE", 0, "L1_SKIP", True)
                confidence = signal_quality

            elif rolling_wr >= 0.85:
                # L1 Elite: 信號精英 → 無視市況，直接 BullPutSpread
                strategy = "BullPutSpread"
                layer = "L1_ELITE"
                confidence = 0.90
            elif rolling_wr < 0.50:
                # L1 Skip: 信號太差
                quality_tracker.record_signal("donchian", idx, False)
                return ("NONE", 0, "L1_SKIP", True)
            else:
                # L2 Regime Routing
                if rolling_wr >= 0.70:
                    conf_tier = "HIGH"
                elif rolling_wr >= 0.60:
                    conf_tier = "MEDIUM"
                else:
                    conf_tier = "LOW"

                strategy = REGIME_STRATEGY_MAP.get(regime, {}).get(conf_tier, "NONE")
                confidence = {"HIGH": 0.85, "MEDIUM": 0.65, "LOW": 0.50}.get(conf_tier, 0.50)
                layer = "L2_REGIME"

            return (strategy, confidence, layer, strategy == "NONE")

        return resolve

    # ── 主回測方法 ──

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

        # ═══ Baseline: PureStock only ═══
        print("\n  📊 Baseline (PureStock only, $100K 資本)...")
        resolver_baseline = self._baseline_resolver()
        trades_bl, cap_bl, equity_bl = self._run_single_backtest(
            signal_indices, "Baseline (PureStock)", resolver_baseline)
        all_results["Baseline (PureStock)"] = self._build_result(
            "Baseline (PureStock)", trades_bl, equity_bl, cap_bl)
        print(f"     最終值: ${cap_bl.free_capital:,.0f} | "
              f"交易數: {len(trades_bl)} | 勝率: {self._calc_win_rate(trades_bl):.1f}%")

        # ═══ v2 Regime-Aware ═══
        print("\n  📊 v2 Regime-Aware (無信號品質)...")
        resolver_v2 = self._v2_regime_resolver(ma_signals)
        trades_v2, cap_v2, equity_v2 = self._run_single_backtest(
            signal_indices, "v2 Regime-Aware", resolver_v2)
        all_results["v2 Regime-Aware"] = self._build_result(
            "v2 Regime-Aware", trades_v2, equity_v2, cap_v2)
        print(f"     最終值: ${cap_v2.free_capital:,.0f} | "
              f"交易數: {len(trades_v2)} | 勝率: {self._calc_win_rate(trades_v2):.1f}%")

        # ═══ v2.1 Signal-First ═══
        print("\n  📊 v2.1 Signal-First (信號品質優先)...")

        # First, we need to establish signal quality history
        # Two-pass approach: warmup then main
        quality_tracker = SignalQualityTrackerV22(self.df, dte=self.dte)

        # Pass 1: 先用 baseline resolver 建立歷史
        print("      Pass 1: 暖身建立信號品質歷史...")
        resolver_warmup = self._baseline_resolver()
        trades_warmup, cap_warmup, eq_warmup = self._run_single_backtest(
            signal_indices, "v21_Warmup", resolver_warmup)

        # 從 warmup 結果學習
        for t in trades_warmup:
            ridx_list = self.df[self.df["Date"] == t.entry_date].index
            if len(ridx_list) > 0:
                ridx = ridx_list[0]
                quality_tracker.record_signal("donchian", ridx, t.win)

        wr_all = quality_tracker.get_win_rate_all("donchian")
        print(f"      Warmup 歷史勝率: {wr_all*100:.1f}%" if wr_all else "      歷史數據不足")

        # Pass 2: 用真實 v2.1 路由
        print("      Pass 2: 信號品質優先路由...")
        resolver_v21 = self._v21_signal_first_resolver(ma_signals, quality_tracker)
        trades_v21, cap_v21, equity_v21 = self._run_single_backtest(
            signal_indices, "v2.1 Signal-First", resolver_v21)

        # 從 v2.1 結果再次學習（記錄信號品質）
        for t in trades_v21:
            ridx_list = self.df[self.df["Date"] == t.entry_date].index
            if len(ridx_list) > 0:
                ridx = ridx_list[0]
                quality_tracker.record_signal("donchian", ridx, t.win)

        all_results["v2.1 Signal-First"] = self._build_result(
            "v2.1 Signal-First", trades_v21, equity_v21, cap_v21)
        print(f"     最終值: ${cap_v21.free_capital:,.0f} | "
              f"交易數: {len(trades_v21)} | 勝率: {self._calc_win_rate(trades_v21):.1f}%")

        # Store equity curves for CSV export
        all_results["_equity_curves"] = {
            "Baseline (PureStock)": equity_bl,
            "v2 Regime-Aware": equity_v2,
            "v2.1 Signal-First": equity_v21,
        }
        all_results["_dates"] = [str(d.date()) for d in self.df["Date"]]
        all_results["_quality_tracker"] = quality_tracker

        return all_results

    def _calc_win_rate(self, trades: List[TradeV22]) -> float:
        if not trades:
            return 0.0
        return sum(1 for t in trades if t.win) / len(trades) * 100

    def _build_result(self, name: str, trades: List[TradeV22],
                      equity_curve: List[float], cap: CapitalManager) -> ApproachResultV22:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
建立匯總結果"""
        if not trades:
            return ApproachResultV22(approach_name=name)

        num_trades = len(trades)
        total_pnl = sum(t.total_pnl for t in trades)
        win_count = sum(1 for t in trades if t.win)
        win_rate = win_count / num_trades * 100 if num_trades > 0 else 0
        avg_return = sum(t.total_return_pct for t in trades) / num_trades if num_trades > 0 else 0
        total_return = (cap.free_capital - self.initial_capital) / self.initial_capital * 100
        max_dd = calculate_max_drawdown(equity_curve)

        # Daily returns from equity curve
        daily_rets = []
        for i in range(1, len(equity_curve)):
            if equity_curve[i - 1] > 0:
                daily_rets.append((equity_curve[i] - equity_curve[i - 1]) / equity_curve[i - 1])
        sharpe = calculate_sharpe(daily_rets)

        # 市況分解
        regime_breakdown = defaultdict(list)
        for t in trades:
            regime_breakdown[t.regime].append(t)

        # 路由層分解
        layer_breakdown = defaultdict(list)
        for t in trades:
            layer_breakdown[t.routing_layer or "unknown"].append(t)

        return ApproachResultV22(
            approach_name=name,
            trades=trades,
            total_return_pct=round(total_return, 2),
            total_pnl=round(total_pnl, 2),
            sharpe_ratio=round(sharpe, 2),
            max_drawdown_pct=round(max_dd, 2),
            win_rate=round(win_rate, 1),
            avg_return_per_trade=round(avg_return, 2),
            num_trades=num_trades,
            final_capital=round(cap.free_capital, 2),
            regime_breakdown=dict(regime_breakdown),
            layer_breakdown=dict(layer_breakdown),
        )


# ══════════════════════════════════════════════════════════
# 時間段分析
# ══════════════════════════════════════════════════════════

def compute_period_breakdowns(equity_curve: List[float], dates: List[str]) -> Dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    計算月度、季度回報分解

    Returns:
        dict with "monthly" and "quarterly" DataFrames
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    # Ensure equal lengths
    min_len = min(len(equity_curve), len(dates))
    eq = equity_curve[:min_len]
    dt = dates[:min_len]

    df = pd.DataFrame({"date": pd.to_datetime(dt), "equity": eq})
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year_q"] = df["year"].astype(str) + "-Q" + df["quarter"].astype(str)
    df["year_m"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2)

    # 月度回報
    monthly = df.groupby("year_m").agg(
        start_equity=("equity", "first"),
        end_equity=("equity", "last"),
    ).reset_index()
    monthly["return_pct"] = ((monthly["end_equity"] - monthly["start_equity"]) /
                              monthly["start_equity"] * 100).round(2)

    # 季度回報
    quarterly = df.groupby("year_q").agg(
        start_equity=("equity", "first"),
        end_equity=("equity", "last"),
    ).reset_index()
    quarterly["return_pct"] = ((quarterly["end_equity"] - quarterly["start_equity"]) /
                                quarterly["start_equity"] * 100).round(2)

    return {
        "monthly": monthly,
        "quarterly": quarterly,
    }


def get_primary_trades_for_period(trades: List[TradeV22], period_start: str,
                                   period_end: str) -> List[TradeV22]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
獲取指定時間段內的主要交易"""
    result = []
    for t in trades:
        if t.exit_date and period_start <= t.exit_date <= period_end:
            result.append(t)
    return result


# ══════════════════════════════════════════════════════════
# 報告生成
# ══════════════════════════════════════════════════════════

def print_v22_results(results: Dict[str, Any], ticker: str,
                       start_date: str, end_date: str, dte: int):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
打印 v2.2 回測結果"""

    equity_curves = results.get("_equity_curves", {})
    dates = results.get("_dates", [])
    quality_tracker = results.get("_quality_tracker", None)

    print(f"\n{'='*80}")
    print(f"  ⚔️ v2.2 信號品質優先組合拳 — $100K 模擬回測")
    print(f"{'='*80}")
    print(f"  股票: {ticker} | 期間: {start_date} → {end_date} | DTE={dte}")

    # ═══ 最終結果對比 ═══
    print(f"\n📊 最終結果對比")
    print(f"{'方法':<28} {'最終值':>10} {'總回報%':>8} {'Sharpe':>7} {'MaxDD%':>7} {'交易數':>6} {'勝率%':>7}")
    print(f"{'─'*80}")

    baseline = results.get("Baseline (PureStock)")
    v2 = results.get("v2 Regime-Aware")
    v21 = results.get("v2.1 Signal-First")

    for r in [baseline, v2, v21]:
        if r and r.num_trades > 0:
            print(
                f"{r.approach_name:<28} ${r.final_capital:>9,.0f} "
                f"{r.total_return_pct:>8.1f} {r.sharpe_ratio:>7.2f} "
                f"{r.max_drawdown_pct:>7.1f} {r.num_trades:>6} {r.win_rate:>7.1f}"
            )

    # ═══ 季度回報（v2.1 Signal-First） ═══
    if v21 and v21.approach_name in equity_curves:
        eq = equity_curves.get("v2.1 Signal-First", [])
        if eq and dates:
            breakdowns = compute_period_breakdowns(eq, dates)

            print(f"\n📅 季度回報 (v2.1 Signal-First)")
            print(f"{'季度':<10} {'期初值':>12} {'期末值':>12} {'回報%':>8}  {'主要交易'}")
            print(f"{'─'*65}")

            for _, row in breakdowns["quarterly"].iterrows():
                period = row["year_q"]
                period_trades = get_primary_trades_for_period(
                    v21.trades,
                    f"{row['year_q'].split('-')[0]}-{(int(row['year_q'].split('Q')[1])-1)*3+1:02d}-01",
                    f"{row['year_q'].split('-')[0]}-{int(row['year_q'].split('Q')[1])*3:02d}-31",
                )
                trade_summary = ", ".join(
                    [f"{t.strategy} (${t.total_pnl:+,.0f})" for t in period_trades[:3]]
                ) if period_trades else "-"
                print(
                    f"{period:<10} ${row['start_equity']:>11,.0f} ${row['end_equity']:>11,.0f} "
                    f"{row['return_pct']:>7.1f}%  {trade_summary}"
                )

            # 月度回報
            print(f"\n📅 月度回報 (v2.1 Signal-First)")
            print(f"{'月份':<10} {'期初值':>12} {'期末值':>12} {'回報%':>8}")
            print(f"{'─'*50}")
            for _, row in breakdowns["monthly"].iterrows():
                print(
                    f"{row['year_m']:<10} ${row['start_equity']:>11,.0f} "
                    f"${row['end_equity']:>11,.0f} {row['return_pct']:>7.1f}%"
                )

    # ═══ v2.1 路由層分析 ═══
    if v21 and v21.layer_breakdown:
        print(f"\n📊 v2.1 三層路由分析")
        print(f"{'路由層級':<20} {'交易數':>6} {'總P&L':>12} {'勝率%':>7}")
        print(f"{'─'*50}")
        for layer in ["L1_ELITE", "L2_REGIME", "L1_SKIP"]:
            trades_list = v21.layer_breakdown.get(layer, [])
            if trades_list:
                total_pnl = sum(t.total_pnl for t in trades_list)
                wr = sum(1 for t in trades_list if t.win) / len(trades_list) * 100
                label = {"L1_ELITE": "L1 信號精英 🏆", "L2_REGIME": "L2 市況路由 🔀",
                         "L1_SKIP": "L1 跳過 ⛔"}.get(layer, layer)
                print(f"{label:<20} {len(trades_list):>6} ${total_pnl:>11,.0f} {wr:>7.1f}")

    # ═══ 各方法交易詳情 ═══
    if v21 and v21.trades:
        print(f"\n📋 v2.1 Signal-First 交易詳情")
        print(f"{'開倉日':<12} {'平倉日':<12} {'策略':<16} {'市況':<14} {'P&L':>10} {'回報%':>8} {'層級':<12}")
        print(f"{'─'*85}")
        for t in v21.trades:
            regime_label = REGIME_LABELS.get(t.regime, t.regime)[:12]
            print(
                f"{t.entry_date:<12} {t.exit_date:<12} {t.strategy:<16} "
                f"{regime_label:<14} ${t.total_pnl:>9,.0f} {t.total_return_pct:>7.1f}% "
                f"{t.routing_layer:<12}"
            )

    # ═══ 信號品質 ═══
    if quality_tracker:
        wr_donchian = quality_tracker.get_win_rate_all("donchian")
        if wr_donchian is not None:
            print(f"\n📡 信號品質追蹤器")
            print(f"  Donchian 擴展窗口歷史勝率: {wr_donchian*100:.1f}%")

    print(f"\n{'='*80}")


def save_v22_report(results: Dict[str, Any], ticker: str, start_date: str,
                     end_date: str, dte: int, signal_method: str, df: pd.DataFrame):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
保存完整報告到 Markdown 和 CSV"""

    equity_curves = results.get("_equity_curves", {})
    dates = results.get("_dates", [])
    quality_tracker = results.get("_quality_tracker", None)

    baseline = results.get("Baseline (PureStock)")
    v2 = results.get("v2 Regime-Aware")
    v21 = results.get("v2.1 Signal-First")

    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"combo_punch_v22_{ticker.replace('.','_')}_{now}.md"

    lines = []
    lines.append(f"# ⚔️ v2.2 信號品質優先組合拳 — $100K HKD 模擬回測")
    lines.append("")
    lines.append(f"> **股票**: {ticker} | **期間**: {start_date} → {end_date} | **DTE**: {dte}")
    lines.append(f"> **生成日期**: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"> **初始資金**: ${INITIAL_CAPITAL:,.0f} HKD | **倉位**: {POSITION_SIZE_PCT*100:.0f}% 每筆 | **佣金**: {COMMISSION_ROUND_TRIP*100:.2f}% 來回")
    lines.append(f"> **信號方法**: {signal_method.upper()}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 方法對比
    lines.append("## 📊 最終結果對比")
    lines.append("")
    lines.append("| 方法 | 最終值 | 總回報% | Sharpe | MaxDD% | 交易數 | 勝率% |")
    lines.append("|------|------:|------:|------:|------:|:---:|------:|")

    for r in [baseline, v2, v21]:
        if r and r.num_trades > 0:
            lines.append(
                f"| {r.approach_name} | ${r.final_capital:,.0f} | {r.total_return_pct:.1f}% | "
                f"{r.sharpe_ratio:.2f} | {r.max_drawdown_pct:.1f}% | {r.num_trades} | {r.win_rate:.1f}% |"
            )

    lines.append("")
    lines.append("---")
    lines.append("")

    # 季度回報
    if v21 and "v2.1 Signal-First" in equity_curves:
        eq = equity_curves["v2.1 Signal-First"]
        if eq and dates:
            breakdowns = compute_period_breakdowns(eq, dates)

            lines.append("## 📅 季度回報 (v2.1 Signal-First)")
            lines.append("")
            lines.append("| 季度 | 期初值 | 期末值 | 回報% | 主要交易 |")
            lines.append("|------|------:|------:|------:|------|")

            for _, row in breakdowns["quarterly"].iterrows():
                period = row["year_q"]
                q = int(row["year_q"].split("Q")[1])
                yr = row["year_q"].split("-")[0]
                start_m = (q - 1) * 3 + 1
                end_m = q * 3
                period_start = f"{yr}-{start_m:02d}-01"
                period_end = f"{yr}-{end_m:02d}-31"
                period_trades = get_primary_trades_for_period(v21.trades, period_start, period_end)
                trade_summary = ", ".join(
                    [f"{t.strategy} (${t.total_pnl:+,.0f})" for t in period_trades[:3]]
                ) if period_trades else "-"
                lines.append(
                    f"| {period} | ${row['start_equity']:,.0f} | ${row['end_equity']:,.0f} | "
                    f"{row['return_pct']:.1f}% | {trade_summary} |"
                )

            lines.append("")
            lines.append("## 📅 月度回報 (v2.1 Signal-First)")
            lines.append("")
            lines.append("| 月份 | 期初值 | 期末值 | 回報% |")
            lines.append("|------|------:|------:|------:|")

            for _, row in breakdowns["monthly"].iterrows():
                lines.append(
                    f"| {row['year_m']} | ${row['start_equity']:,.0f} | "
                    f"${row['end_equity']:,.0f} | {row['return_pct']:.1f}% |"
                )

    lines.append("")
    lines.append("---")
    lines.append("")

    # v2.1 路由分析
    if v21 and v21.layer_breakdown:
        lines.append("## 📊 v2.1 三層路由分析")
        lines.append("")
        lines.append("| 路由層級 | 交易數 | 總P&L | 勝率% |")
        lines.append("|------|:---:|------:|------:|")

        for layer in ["L1_ELITE", "L2_REGIME", "L1_SKIP"]:
            trades_list = v21.layer_breakdown.get(layer, [])
            if trades_list:
                total_pnl = sum(t.total_pnl for t in trades_list)
                wr = sum(1 for t in trades_list if t.win) / len(trades_list) * 100
                label = {"L1_ELITE": "L1 信號精英", "L2_REGIME": "L2 市況路由",
                         "L1_SKIP": "L1 跳過"}.get(layer, layer)
                lines.append(f"| {label} | {len(trades_list)} | ${total_pnl:,.0f} | {wr:.1f}% |")

    lines.append("")
    lines.append("---")
    lines.append("")

    # 交易詳情
    if v21 and v21.trades:
        lines.append("## 📋 v2.1 Signal-First 交易詳情")
        lines.append("")
        lines.append("| 開倉日 | 平倉日 | 策略 | 市況 | P&L | 回報% | 層級 |")
        lines.append("|------|------|------|------|------:|------:|------|")

        for t in v21.trades:
            regime_label = REGIME_LABELS.get(t.regime, t.regime)
            lines.append(
                f"| {t.entry_date} | {t.exit_date} | {t.strategy} | {regime_label} | "
                f"${t.total_pnl:,.0f} | {t.total_return_pct:.1f}% | {t.routing_layer} |"
            )

    lines.append("")
    lines.append("---")
    lines.append(f"*報告由組合拳 v2.2 回測引擎自動生成 | {datetime.now().strftime('%Y-%m-%d %H:%M')}*")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n  📝 報告已保存: {report_path}")

    # ═══ CSV 導出 ═══
    # 每日權益曲線 CSV — 找出最短長度並對齊
    csv_path = REPORTS_DIR / f"equity_curve_v22_{ticker.replace('.', '_')}.csv"
    min_len = min((len(eq) for eq in equity_curves.values()), default=len(dates))
    min_len = min(min_len, len(dates))
    eq_df = pd.DataFrame({"Date": pd.to_datetime(dates[:min_len])})
    for approach_name, eq in equity_curves.items():
        eq_df[approach_name] = eq[:min_len]
    eq_df.to_csv(csv_path, index=False)
    print(f"  📊 權益曲線已保存: {csv_path}")

    # 交易記錄 CSV
    trades_csv = REPORTS_DIR / f"trades_v22_{ticker.replace('.', '_')}.csv"
    all_trades = []
    for r in [baseline, v2, v21]:
        if r:
            for t in r.trades:
                all_trades.append({
                    "Approach": t.approach,
                    "Strategy": t.strategy,
                    "Regime": t.regime,
                    "EntryDate": t.entry_date,
                    "ExitDate": t.exit_date,
                    "EntryPrice": t.entry_price,
                    "ExitPrice": t.exit_price,
                    "Shares": t.shares,
                    "CapitalAllocated": t.capital_allocated,
                    "StockPnL": t.stock_pnl,
                    "OptionPnL": t.option_pnl,
                    "Commission": t.commission_cost,
                    "TotalPnL": t.total_pnl,
                    "ReturnPct": t.total_return_pct,
                    "Win": t.win,
                    "SignalWR": t.signal_win_rate,
                    "Layer": t.routing_layer,
                })
    if all_trades:
        pd.DataFrame(all_trades).to_csv(trades_csv, index=False)
        print(f"  📋 交易記錄已保存: {trades_csv}")

    return report_path


# ══════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════

def run_full_backtest_v22(
    ticker: str = "0700.HK",
    start_date: str = "2024-01-01",
    end_date: str = "2025-12-31",
    dte: int = DTE_DEFAULT,
    signal_method: str = "donchian",
) -> dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
主入口：跑完整 v2.2 $100K 回測"""

    print(f"\n{'='*80}")
    print(f"  ⚔️  組合拳 v2.2 $100K 模擬回測: {ticker}")
    print(f"  期間: {start_date} → {end_date} | DTE={dte} | 信號={signal_method.upper()}")
    print(f"  初始資金: ${INITIAL_CAPITAL:,.0f} | 倉位: {POSITION_SIZE_PCT*100:.0f}% | 佣金: {COMMISSION_ROUND_TRIP*100:.2f}%")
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
    backtester = ComboBacktestV22(
        df, ticker=ticker, dte=dte,
        otm_call_pct=1.05, otm_put_pct=0.95, far_otm_put_pct=0.90
    )

    # 跑三種方法
    results = backtester.run_all_approaches(signal_method=signal_method)

    if not results:
        print("  ❌ 無回測結果")
        return {}

    # 打印結果
    print_v22_results(results, ticker, start_date, end_date, dte)

    # 保存報告
    print("  💾 保存報告...")
    save_v22_report(results, ticker, start_date, end_date, dte, signal_method, df)

    return results


# ══════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="組合拳 v2.2 $100K 模擬回測")
    parser.add_argument("--ticker", default="0700.HK", help="股票代碼 (0700.HK, 0388.HK, 0005.HK, 3690.HK)")
    parser.add_argument("--start", default="2024-01-01", help="開始日期")
    parser.add_argument("--end", default="2025-12-31", help="結束日期")
    parser.add_argument("--dte", type=int, default=DTE_DEFAULT, help="到期天數")
    parser.add_argument("--signal", default="donchian", help="信號方法 (donchian/ma_cross)")
    parser.add_argument("--capital", type=float, default=INITIAL_CAPITAL, help="初始資金 (HKD)")
    args = parser.parse_args()

    # Override global capital if specified
    if args.capital != INITIAL_CAPITAL:
        INITIAL_CAPITAL = args.capital

    run_full_backtest_v22(
        ticker=args.ticker,
        start_date=args.start,
        end_date=args.end,
        dte=args.dte,
        signal_method=args.signal,
    )

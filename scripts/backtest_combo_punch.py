#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

組合拳回測引擎 — Combo Punch Backtest Engine

比較四種策略：
A. Pure Stock（對照組）：只買正股
B. Covered Call（買股 + Sell OTM Call，DTE=30）
C. Protective Put（買股 + Buy OTM Put，DTE=30）  
D. Bull Put Spread（Sell OTM Put + Buy further OTM Put）

不依賴 Futu API（歷史期權鏈無法獲取），使用 Black-Scholes 定價模型估算期權價格。
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math
import sys
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# 專案路徑
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 數據目錄
DATA_DIR = PROJECT_ROOT / "data" / "historical"


# ══════════════════════════════════════════════════════════
# 資料結構
# ══════════════════════════════════════════════════════════

@dataclass
class Trade:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
單筆交易記錄"""
    ticker: str
    strategy: str  # "PureStock" | "CoveredCall" | "ProtectivePut" | "BullPutSpread"
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    shares: int = 100
    option_premium: float = 0.0  # 已收(+)/已付(-) premium
    option_strike: float = 0.0
    option_strike2: float = 0.0  # For spreads
    stock_pnl: float = 0.0
    option_pnl: float = 0.0
    total_pnl: float = 0.0
    total_return_pct: float = 0.0
    days_held: int = 0
    win: bool = False

    @property
    def capital_used(self) -> float:
        if self.strategy == "BullPutSpread":
            # Capital = max loss (margin requirement)
            spread_width = self.option_strike - self.option_strike2
            return max(0, spread_width - self.option_premium) * self.shares
        elif self.strategy == "ProtectivePut":
            return (self.entry_price - self.option_premium) * self.shares
        else:
            return self.entry_price * self.shares


@dataclass
class StrategyResult:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
單一策略回測結果"""
    strategy_name: str
    trades: List[Trade] = field(default_factory=list)
    total_return_pct: float = 0.0
    total_pnl: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown_pct: float = 0.0
    win_rate: float = 0.0
    avg_return_per_trade: float = 0.0
    avg_rrr: float = 0.0
    avg_days_held: float = 0.0
    num_trades: int = 0
    total_capital_used: float = 0.0


# ══════════════════════════════════════════════════════════
# 輔助工具
# ══════════════════════════════════════════════════════════

def load_stock_data(ticker: str) -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
載入股票 K 線數據"""
    file_map = {
        "0700.HK": "0700_HK.parquet",
        "3690.HK": "3690_HK.parquet",
        "9988.HK": "9988_HK.parquet",
        "0388.HK": "0388_HK.parquet",
        "0005.HK": "0005_HK.parquet",
    }
    filename = file_map.get(ticker, f"{ticker.replace('.', '_')}.parquet")
    filepath = DATA_DIR / filename

    if not filepath.exists():
        raise FileNotFoundError(f"數據文件不存在: {filepath}")

    df = pd.read_parquet(filepath)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Drop rows with NaN Close
    df = df.dropna(subset=["Close"]).reset_index(drop=True)

    return df


def black_scholes_price(S, K, T, r, sigma, option_type):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Black-Scholes 期權定價"""
    if T <= 0 or S <= 0 or K <= 0 or sigma <= 0:
        if option_type.upper() == "CALL":
            return max(0, S - K)
        else:
            return max(0, K - S)

    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    if option_type.upper() == "CALL":
        price = S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    else:
        price = K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)

    return max(0.01, price)  # Minimum 0.01 to avoid zero premium


def norm_cdf(x):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
標準正態 CDF"""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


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
    excess = np.mean(arr) - risk_free / 252  # Daily risk-free
    std = np.std(arr)
    if std == 0:
        return 0.0
    return (excess / std) * math.sqrt(252)  # Annualize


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


# ══════════════════════════════════════════════════════════
# 信號生成
# ══════════════════════════════════════════════════════════

def generate_buy_signals(df: pd.DataFrame, method: str = "donchian") -> pd.Series:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    生成 BUY 信號

    方法：
    - "donchian": Donchian Channel 突破（20天高點突破）
    - "ma_cross": MA5 上穿 MA20
    - "rsi_oversold": RSI < 30 後反彈
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    if method == "donchian":
        # Donchian 20-day high breakout
        hh20 = high.rolling(20).max().shift(1)
        signal = (close > hh20).astype(int)

    elif method == "ma_cross":
        # MA5 crosses above MA20
        ma5 = close.rolling(5).mean()
        ma20 = close.rolling(20).mean()
        signal = ((ma5 > ma20) & (ma5.shift(1) <= ma20.shift(1))).astype(int)

    elif method == "rsi_oversold":
        # RSI < 30 → recovery
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / avg_loss.replace(0, 1e-9)
        rsi = 100 - (100 / (1 + rs))
        signal = ((rsi > 30) & (rsi.shift(1) <= 30)).astype(int)

    else:
        signal = pd.Series(0, index=df.index)

    return signal.fillna(0).astype(int)


# ══════════════════════════════════════════════════════════
# 策略模擬器
# ══════════════════════════════════════════════════════════

class StrategySimulator:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
模擬四種策略表現"""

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

    def run_all_strategies(self, signal_series: pd.Series) -> Dict[str, StrategyResult]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
跑全部四種策略"""
        results = {}

        # A. Pure Stock
        results["PureStock"] = self._simulate_pure_stock(signal_series)

        # B. Covered Call
        results["CoveredCall"] = self._simulate_covered_call(signal_series)

        # C. Protective Put
        results["ProtectivePut"] = self._simulate_protective_put(signal_series)

        # D. Bull Put Spread
        results["BullPutSpread"] = self._simulate_bull_put_spread(signal_series)

        return results

    def _find_exit_date(self, entry_idx: int) -> Optional[int]:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
找到出口日期（dte 天後或最近交易日）"""
        exit_idx = entry_idx + self.dte
        if exit_idx >= len(self.df):
            return len(self.df) - 1  # Use last available day
        return exit_idx

    # ── A. Pure Stock ──

    def _simulate_pure_stock(self, signals: pd.Series) -> StrategyResult:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
純正股買入持有"""
        trades = []
        equity_curve = []
        daily_returns = []

        signal_indices = signals[signals == 1].index
        # 避免重疊交易
        next_available = 0

        for idx in signal_indices:
            if idx < next_available:
                continue
            if idx < 20:  # Need warmup
                continue

            exit_idx = self._find_exit_date(idx)
            if exit_idx is None or exit_idx <= idx:
                continue

            entry_price = float(self.df.loc[idx, "Close"])
            exit_price = float(self.df.loc[exit_idx, "Close"])
            stock_pnl = (exit_price - entry_price) * self.shares
            capital = entry_price * self.shares
            return_pct = (exit_price - entry_price) / entry_price * 100

            trade = Trade(
                ticker="0700.HK",
                strategy="PureStock",
                entry_date=str(self.df.loc[idx, "Date"].date()),
                exit_date=str(self.df.loc[exit_idx, "Date"].date()),
                entry_price=entry_price,
                exit_price=exit_price,
                shares=self.shares,
                stock_pnl=stock_pnl,
                total_pnl=stock_pnl,
                total_return_pct=return_pct,
                days_held=exit_idx - idx,
                win=stock_pnl > 0,
            )
            trades.append(trade)
            
            # For equity curve: use return_pct
            equity_curve.append(return_pct)
            daily_returns.append(return_pct / max(1, trade.days_held))

            next_available = exit_idx + 1

        return self._aggregate("PureStock", trades, equity_curve, daily_returns)

    # ── B. Covered Call ──

    def _simulate_covered_call(self, signals: pd.Series) -> StrategyResult:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
買正股 + Sell OTM Call"""
        trades = []
        equity_curve = []
        daily_returns = []
        signal_indices = signals[signals == 1].index
        next_available = 0

        for idx in signal_indices:
            if idx < next_available:
                continue
            if idx < 20:
                continue

            exit_idx = self._find_exit_date(idx)
            if exit_idx is None or exit_idx <= idx:
                continue

            entry_price = float(self.df.loc[idx, "Close"])
            exit_price = float(self.df.loc[exit_idx, "Close"])
            strike = entry_price * self.otm_call_pct

            # 估算期權 premium (at entry)
            T = self.dte / 365.0
            sigma = float(self.vol_series.iloc[idx]) if not pd.isna(self.vol_series.iloc[idx]) else 0.35
            premium_est = black_scholes_price(entry_price, strike, T, self.r, sigma, "CALL")

            # 到到期日：如果 price > strike → 被行使；否則期權到期作廢
            if exit_price > strike:
                # 被行使：正股以 strike 賣出
                stock_pnl = (strike - entry_price) * self.shares
                option_pnl = premium_est * self.shares  # 收到 premium
            else:
                # 到期作廢：期權作廢，正股按市價
                stock_pnl = (exit_price - entry_price) * self.shares
                option_pnl = premium_est * self.shares

            total_pnl = stock_pnl + option_pnl
            capital = entry_price * self.shares
            return_pct = total_pnl / capital * 100

            trade = Trade(
                ticker="0700.HK",
                strategy="CoveredCall",
                entry_date=str(self.df.loc[idx, "Date"].date()),
                exit_date=str(self.df.loc[exit_idx, "Date"].date()),
                entry_price=entry_price,
                exit_price=exit_price,
                shares=self.shares,
                option_premium=premium_est,
                option_strike=strike,
                stock_pnl=stock_pnl,
                option_pnl=option_pnl,
                total_pnl=total_pnl,
                total_return_pct=return_pct,
                days_held=exit_idx - idx,
                win=total_pnl > 0,
            )
            trades.append(trade)
            equity_curve.append(return_pct)
            daily_returns.append(total_pnl / capital / max(1, trade.days_held))

            next_available = exit_idx + 1

        return self._aggregate("CoveredCall", trades, equity_curve, daily_returns)

    # ── C. Protective Put ──

    def _simulate_protective_put(self, signals: pd.Series) -> StrategyResult:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
買正股 + Buy OTM Put"""
        trades = []
        equity_curve = []
        daily_returns = []
        signal_indices = signals[signals == 1].index
        next_available = 0

        for idx in signal_indices:
            if idx < next_available:
                continue
            if idx < 20:
                continue

            exit_idx = self._find_exit_date(idx)
            if exit_idx is None or exit_idx <= idx:
                continue

            entry_price = float(self.df.loc[idx, "Close"])
            exit_price = float(self.df.loc[exit_idx, "Close"])
            put_strike = entry_price * self.otm_put_pct

            # 估算 Put premium
            T = self.dte / 365.0
            sigma = float(self.vol_series.iloc[idx]) if not pd.isna(self.vol_series.iloc[idx]) else 0.35
            put_cost = black_scholes_price(entry_price, put_strike, T, self.r, sigma, "PUT")

            # 到期：如果 price < strike → put 有價值
            if exit_price < put_strike:
                stock_pnl = (exit_price - entry_price) * self.shares
                option_pnl = ((put_strike - exit_price) - put_cost) * self.shares
            else:
                stock_pnl = (exit_price - entry_price) * self.shares
                option_pnl = -put_cost * self.shares  # Put 到期作廢，損失 premium

            total_pnl = stock_pnl + option_pnl
            capital = entry_price * self.shares + put_cost * self.shares  # 正股成本 + put 成本
            return_pct = total_pnl / capital * 100

            trade = Trade(
                ticker="0700.HK",
                strategy="ProtectivePut",
                entry_date=str(self.df.loc[idx, "Date"].date()),
                exit_date=str(self.df.loc[exit_idx, "Date"].date()),
                entry_price=entry_price,
                exit_price=exit_price,
                shares=self.shares,
                option_premium=-put_cost,  # 付出 premium
                option_strike=put_strike,
                stock_pnl=stock_pnl,
                option_pnl=option_pnl,
                total_pnl=total_pnl,
                total_return_pct=return_pct,
                days_held=exit_idx - idx,
                win=total_pnl > 0,
            )
            trades.append(trade)
            equity_curve.append(return_pct)
            daily_returns.append(total_pnl / capital / max(1, trade.days_held))

            next_available = exit_idx + 1

        return self._aggregate("ProtectivePut", trades, equity_curve, daily_returns)

    # ── D. Bull Put Spread ──

    def _simulate_bull_put_spread(self, signals: pd.Series) -> StrategyResult:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Sell OTM Put + Buy further OTM Put（唔買正股）"""
        trades = []
        equity_curve = []
        daily_returns = []
        signal_indices = signals[signals == 1].index
        next_available = 0

        for idx in signal_indices:
            if idx < next_available:
                continue
            if idx < 20:
                continue

            exit_idx = self._find_exit_date(idx)
            if exit_idx is None or exit_idx <= idx:
                continue

            entry_price = float(self.df.loc[idx, "Close"])
            exit_price = float(self.df.loc[exit_idx, "Close"])
            short_strike = entry_price * self.otm_put_pct
            long_strike = entry_price * self.far_otm_put_pct

            T = self.dte / 365.0
            sigma = float(self.vol_series.iloc[idx]) if not pd.isna(self.vol_series.iloc[idx]) else 0.35
            short_premium = black_scholes_price(entry_price, short_strike, T, self.r, sigma, "PUT")
            long_premium = black_scholes_price(entry_price, long_strike, T, self.r, sigma, "PUT")
            net_credit = short_premium - long_premium  # > 0

            spread_width = short_strike - long_strike

            # 到期結算
            if exit_price >= short_strike:
                # Both expire worthless → 賺 net credit
                option_pnl = net_credit * self.shares
            elif exit_price <= long_strike:
                # Both ITM → max loss
                option_pnl = (net_credit - spread_width) * self.shares
            else:
                # Between strikes
                short_payoff = -(short_strike - exit_price)
                long_payoff = long_strike - exit_price
                option_pnl = (net_credit + short_payoff + long_payoff) * self.shares

            # Capital used = margin (max loss)
            capital = max(0, spread_width - net_credit) * self.shares
            if capital <= 0:
                capital = entry_price * self.shares * 0.1  # Fallback margin

            return_pct = option_pnl / capital * 100

            trade = Trade(
                ticker="0700.HK",
                strategy="BullPutSpread",
                entry_date=str(self.df.loc[idx, "Date"].date()),
                exit_date=str(self.df.loc[exit_idx, "Date"].date()),
                entry_price=entry_price,
                exit_price=exit_price,
                shares=self.shares,
                option_premium=net_credit,
                option_strike=short_strike,
                option_strike2=long_strike,
                stock_pnl=0,
                option_pnl=option_pnl,
                total_pnl=option_pnl,
                total_return_pct=return_pct,
                days_held=exit_idx - idx,
                win=option_pnl > 0,
            )
            trades.append(trade)
            equity_curve.append(return_pct)
            daily_returns.append(option_pnl / capital / max(1, trade.days_held))

            next_available = exit_idx + 1

        return self._aggregate("BullPutSpread", trades, equity_curve, daily_returns)

    # ── 匯總 ──

    def _aggregate(
        self,
        name: str,
        trades: List[Trade],
        equity_curve: List[float],
        daily_returns: List[float],
    ) -> StrategyResult:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
匯總策略表現"""
        if not trades:
            return StrategyResult(strategy_name=name, num_trades=0)

        total_pnl = sum(t.total_pnl for t in trades)
        total_return = sum(t.total_return_pct for t in trades)
        num_trades = len(trades)
        win_count = sum(1 for t in trades if t.win)
        win_rate = win_count / num_trades * 100 if num_trades > 0 else 0
        avg_days = sum(t.days_held for t in trades) / num_trades if num_trades > 0 else 0
        avg_return = total_return / num_trades if num_trades > 0 else 0
        sharpe = calculate_sharpe(daily_returns)
        max_dd = calculate_max_drawdown(equity_curve)
        total_capital = sum(t.capital_used for t in trades)

        # Average RRR (reward / risk)
        rr_ratios = []
        for t in trades:
            if t.strategy == "BullPutSpread" and t.option_strike > t.option_strike2:
                max_loss = (t.option_strike - t.option_strike2 - t.option_premium) * t.shares
                if max_loss > 0:
                    rr_ratios.append(t.total_pnl / max_loss if t.total_pnl > 0 else t.total_pnl / max_loss)
            elif t.capital_used > 0:
                rr_ratios.append(t.total_pnl / t.capital_used)
        avg_rrr = np.mean(rr_ratios) if rr_ratios else 0.0

        return StrategyResult(
            strategy_name=name,
            trades=trades,
            total_return_pct=round(total_return, 2),
            total_pnl=round(total_pnl, 2),
            sharpe_ratio=round(sharpe, 2),
            max_drawdown_pct=round(max_dd, 2),
            win_rate=round(win_rate, 1),
            avg_return_per_trade=round(avg_return, 2),
            avg_rrr=round(avg_rrr, 2),
            avg_days_held=round(avg_days, 1),
            num_trades=num_trades,
            total_capital_used=round(total_capital, 0),
        )


# ══════════════════════════════════════════════════════════
# 主回測函數
# ══════════════════════════════════════════════════════════

def run_combo_backtest(
    ticker: str = "0700.HK",
    start_date: str = "2024-01-01",
    end_date: str = "2025-12-31",
    dte: int = 30,
    otm_call_pct: float = 1.05,
    otm_put_pct: float = 0.95,
    far_otm_put_pct: float = 0.90,
    signal_method: str = "donchian",
) -> Dict[str, StrategyResult]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    主入口：跑完整組合拳回測

    Args:
        ticker: 股票代碼
        start_date: 開始日期
        end_date: 結束日期
        dte: 期權到期天數
        otm_call_pct: Call 履約價比例
        otm_put_pct: Put 履約價比例
        far_otm_put_pct: 遠價 Put 履約價比例
        signal_method: 信號生成方法

    Returns:
        Dict[str, StrategyResult]: 四種策略結果
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    print(f"\n{'='*60}")
    print(f"⚔️  組合拳回測: {ticker}")
    print(f"期間: {start_date} → {end_date} | DTE={dte} | OTM Call={otm_call_pct} | OTM Put={otm_put_pct}")
    print(f"{'='*60}")

    # 載入數據
    df = load_stock_data(ticker)
    df = df[(df["Date"] >= start_date) & (df["Date"] <= end_date)].reset_index(drop=True)
    print(f"📊 載入 {len(df)} 個交易日數據")

    if len(df) < 50:
        print("❌ 數據不足")
        return {}

    # 生成信號
    signals = generate_buy_signals(df, method=signal_method)
    signal_count = signals.sum()
    print(f"🔔 {signal_method.upper()} 信號數: {signal_count}")

    if signal_count == 0:
        print("⚠️ 沒有 BUY 信號，無法回測")
        return {}

    # 跑回測
    simulator = StrategySimulator(
        df, dte=dte, otm_call_pct=otm_call_pct,
        otm_put_pct=otm_put_pct, far_otm_put_pct=far_otm_put_pct
    )
    results = simulator.run_all_strategies(signals)

    # 打印結果
    print(f"\n{'─'*60}")
    print(f"📊 策略比較結果:")
    print(f"{'─'*60}")
    print(f"{'策略':<18} {'交易次數':>6} {'總回報%':>8} {'年均回報%':>9} {'Sharpe':>7} {'MaxDD%':>7} {'勝率%':>7} {'AvgRRR':>7}")
    print(f"{'─'*60}")

    for name, result in results.items():
        # 計算年化回報
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        years = (end_dt - start_dt).days / 365.0
        annual_return = result.total_return_pct / years if years > 0 else 0

        print(
            f"{name:<18} {result.num_trades:>6} "
            f"{result.total_return_pct:>8.1f} {annual_return:>9.1f} "
            f"{result.sharpe_ratio:>7.2f} {result.max_drawdown_pct:>7.1f} "
            f"{result.win_rate:>7.1f} {result.avg_rrr:>7.2f}"
        )

    # 找出最佳
    valid = {k: v for k, v in results.items() if v.num_trades > 0}
    if valid:
        best = max(valid.items(), key=lambda x: x[1].total_return_pct)
        print(f"\n🏆 最佳策略: **{best[0]}** (總回報 {best[1].total_return_pct:.1f}%)")

        # 詳細交易列表
        for trade in best[1].trades[:5]:
            print(f"  📅 {trade.entry_date} → {trade.exit_date} | "
                  f"入={trade.entry_price:.1f} 出={trade.exit_price:.1f} | "
                  f"PNL=HKD{trade.total_pnl:.0f} ({trade.total_return_pct:+.1f}%)")

    print(f"{'─'*60}\n")

    return results


# ══════════════════════════════════════════════════════════
# 參數網格回測
# ══════════════════════════════════════════════════════════

def run_grid_search(
    ticker: str = "0700.HK",
    start_date: str = "2024-01-01",
    end_date: str = "2025-12-31",
) -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    網格搜尋最佳參數組合
    嘗試不同 DTE × Strike × Signal Method
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    dte_options = [14, 30, 45]
    call_strikes = [1.03, 1.05, 1.08]
    put_strikes = [0.97, 0.95, 0.92]
    signal_methods = ["donchian", "ma_cross"]

    grid_results = []
    total = len(dte_options) * len(call_strikes) * len(put_strikes) * len(signal_methods)
    count = 0

    for dte in dte_options:
        for call_pct in call_strikes:
            for put_pct in put_strikes:
                far_put_pct = max(0.85, put_pct - 0.05)
                for sig_method in signal_methods:
                    count += 1
                    print(f"\r🔄 網格搜尋進度: {count}/{total}...", end="", flush=True)

                    try:
                        results = run_combo_backtest(
                            ticker=ticker,
                            start_date=start_date,
                            end_date=end_date,
                            dte=dte,
                            otm_call_pct=call_pct,
                            otm_put_pct=put_pct,
                            far_otm_put_pct=far_put_pct,
                            signal_method=sig_method,
                        )

                        for name, result in results.items():
                            if result.num_trades > 0:
                                grid_results.append({
                                    "DTE": dte,
                                    "Call_Strike_Pct": call_pct,
                                    "Put_Strike_Pct": put_pct,
                                    "Signal_Method": sig_method,
                                    "Strategy": name,
                                    "Num_Trades": result.num_trades,
                                    "Total_Return_Pct": result.total_return_pct,
                                    "Sharpe": result.sharpe_ratio,
                                    "MaxDD_Pct": result.max_drawdown_pct,
                                    "Win_Rate_Pct": result.win_rate,
                                    "Avg_RRR": result.avg_rrr,
                                })
                    except Exception as e:
                        print(f"\n⚠️ 參數組合失敗 (DTE={dte}, Call={call_pct}, Put={put_pct}, Sig={sig_method}): {e}")

    print()  # Newline after progress
    grid_df = pd.DataFrame(grid_results)
    return grid_df


# ══════════════════════════════════════════════════════════
# CLI Entry Point
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="組合拳回測引擎")
    parser.add_argument("--ticker", default="0700.HK", help="股票代碼")
    parser.add_argument("--start", default="2024-01-01", help="開始日期")
    parser.add_argument("--end", default="2025-12-31", help="結束日期")
    parser.add_argument("--dte", type=int, default=30, help="到期天數")
    parser.add_argument("--grid", action="store_true", help="執行網格搜尋")
    args = parser.parse_args()

    if args.grid:
        grid_df = run_grid_search(args.ticker, args.start, args.end)
        print("\n📊 網格搜尋結果 Top 10:")
        grid_df_sorted = grid_df.sort_values("Total_Return_Pct", ascending=False).head(10)
        print(grid_df_sorted.to_string(index=False))
    else:
        run_combo_backtest(args.ticker, args.start, args.end, dte=args.dte)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

策略 🏆 v2.5 終極版: A+C+B 混合策略
- 2023 Sharpe 選股 (C): 選出 Sharpe 最高的 2-3 隻標的
- 200MA 濾網 (B): 只在 Close > 200MA 時交易，跌破 MA 立即強制平倉
- PureStock 優先矩陣 (A): 所有看漲市況用 PureStock，SIDEWAYS/BEAR/CRASH 不交易
- BullPutSpread 僅在 BULL_TREND + HIGH 信心 + Close > 200MA
- 共用資金池 $100K HKD
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math, sys, os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.combo_punch.regime_detector import (
    RegimeDetector, REGIME_BULL_TREND, REGIME_SLOW_BULL, REGIME_BEAR_TREND,
    REGIME_SIDEWAYS, REGIME_HIGH_VOL_RALLY, REGIME_HIGH_VOL_CRASH, REGIME_CRASH, REGIME_LABELS,
)
from core.combo_punch.position_sizer import PositionSizer

# ═══════════════════════════════════════ 配置 ═══════════════════════════════════
INITIAL_CAPITAL = 100_000.0
COMMISSION_PER_SIDE = 0.0025           # 0.25% per side
COMMISSION_ROUND_TRIP = 0.005          # 0.5% round trip
DTE_DEFAULT = 30
RISK_FREE_RATE = 0.02
SHARES_PER_LOT = 100
MAX_PORTFOLIO_POSITIONS = 3
BPS_STOP_LOSS_PCT = 0.50               # BullPutSpread 50% stop loss

# v2.5 專屬: PureStock 40% NAV, BullPutSpread 5% NAV
PURESTOCK_MAX_NAV_PCT = 0.40
BPS_MAX_NAV_PCT = 0.05

DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# All candidate tickers
ALL_TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_FILES = {
    "0700.HK": "0700_HK.parquet", "3690.HK": "3690_HK.parquet",
    "0388.HK": "0388_HK.parquet", "0005.HK": "0005_HK.parquet",
}

# ═══════════════════════════════════════ v2.5 策略矩陣 ═════════════════════════
# BULL_TREND: PureStock (ALL confidence)
# SLOW_BULL: PureStock (ALL)
# HIGH_VOL_RALLY: PureStock (HIGH/MEDIUM), NONE (LOW)
# SIDEWAYS: NONE (no chop trades)
# BEAR_TREND, HIGH_VOL_CRASH, CRASH: NONE
# BullPutSpread ONLY: BULL_TREND + HIGH + Close > 200MA (handled separately)
REGIME_STRATEGY_MAP = {
    REGIME_BULL_TREND:     {"HIGH": "PureStock", "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_SLOW_BULL:      {"HIGH": "PureStock", "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_BEAR_TREND:     {"HIGH": "NONE",       "MEDIUM": "NONE",       "LOW": "NONE"},
    REGIME_SIDEWAYS:       {"HIGH": "NONE",       "MEDIUM": "NONE",       "LOW": "NONE"},
    REGIME_HIGH_VOL_RALLY: {"HIGH": "PureStock", "MEDIUM": "PureStock", "LOW": "NONE"},
    REGIME_HIGH_VOL_CRASH: {"HIGH": "NONE",       "MEDIUM": "NONE",       "LOW": "NONE"},
    REGIME_CRASH:          {"HIGH": "NONE",       "MEDIUM": "NONE",       "LOW": "NONE"},
}

REGIME_FACTOR_MAP = {
    REGIME_BULL_TREND:      1.0,
    REGIME_SLOW_BULL:       1.0,
    REGIME_HIGH_VOL_RALLY:  0.8,
    REGIME_SIDEWAYS:        0.0,
    REGIME_BEAR_TREND:      0.0,
    REGIME_HIGH_VOL_CRASH:  0.0,
    REGIME_CRASH:           0.0,
}

# ═══════════════════════════════════════ Black-Scholes ═════════════════════════
def black_scholes_price(S, K, T, r, sigma, option_type="CALL"):
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "CALL":
        return max(0.0, S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2))
    return max(0.0, K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))

def estimate_volatility(df, window=20):
    return df["Close"].pct_change().dropna().rolling(window=window).std() * math.sqrt(252)

def bull_put_spread_unrealized_pnl(entry_price, current_price, short_strike,
                                   long_strike, net_credit, shares):
    sw = short_strike - long_strike
    if current_price >= short_strike:
        return net_credit * shares
    elif current_price <= long_strike:
        return (net_credit - sw) * shares
    else:
        return (net_credit - (short_strike - current_price)) * shares

def compute_commission(trade_value, option_premium, shares, strategy):
    if strategy == "PureStock":
        return trade_value * COMMISSION_ROUND_TRIP
    elif strategy in ("CoveredCall", "ProtectivePut"):
        return trade_value * COMMISSION_ROUND_TRIP + abs(option_premium) * shares * 0.002
    elif strategy == "BullPutSpread":
        return abs(option_premium) * shares * 0.004
    return 0.0

def get_regime_factor(regime: str, strategy: str) -> float:
    base = REGIME_FACTOR_MAP.get(regime, 1.0)
    if regime in (REGIME_BEAR_TREND, REGIME_HIGH_VOL_CRASH, REGIME_CRASH):
        if strategy == "BullPutSpread":
            return 0.0
        if strategy == "ProtectivePut":
            return 0.4
    return base

# ═══════════════════════════════════════ 數據結構 ══════════════════════════════
@dataclass
class PortfolioTrade:
    ticker: str = ""; strategy: str = ""; regime: str = ""
    entry_date: str = ""; exit_date: str = ""
    entry_price: float = 0.0; exit_price: float = 0.0
    shares: int = 0; capital_allocated: float = 0.0; trade_value: float = 0.0
    option_strike: float = 0.0; option_strike2: float = 0.0; option_premium: float = 0.0
    stock_pnl: float = 0.0; option_pnl: float = 0.0; commission_cost: float = 0.0
    total_pnl: float = 0.0; total_return_pct: float = 0.0
    portfolio_weight_pct: float = 0.0; win: bool = False; signal_score: float = 0.0
    exit_reason: str = "DTE"  # "DTE" or "MA_BREAK" or "BPS_STOP"


@dataclass
class ActivePosition:
    trade: PortfolioTrade; ticker: str; entry_idx: int; exit_idx: int


# ═══════════════════════════════════════ TickerContext (v2.5) ══════════════════
class TickerContext:
    def __init__(self, ticker, df, dte=DTE_DEFAULT):
        self.ticker = ticker; self.df = df; self.dte = dte
        self.vol_series = estimate_volatility(df)
        self.donchian = self._donchian_signals(df)
        self.signal_set = set(self.donchian[self.donchian == 1].index.tolist())
        self.detector = RegimeDetector(
            adx_threshold=25, adx_period=14, ma_period=20,
            vol_window=20, crash_threshold=-0.15,
        )
        self.regimes = self.detector.detect_batch(df)
        self._wr_history: List[Tuple[int, bool]] = []

        # v2.5: 200MA 濾網
        self.ma200 = df["Close"].rolling(window=200).mean()

    def is_above_ma200(self, idx) -> bool:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
檢查 Close > 200MA"""
        if idx < 0 or idx >= len(self.df):
            return False
        ma = self.ma200.iloc[idx]
        if pd.isna(ma):
            return False
        return float(self.df.loc[idx, "Close"]) > float(ma)

    @staticmethod
    def _donchian_signals(df, window=20):
        high20 = df["High"].rolling(window=window).max()
        signals = pd.Series(0, index=df.index)
        signals[(df["Close"] > high20.shift(1))] = 1
        return signals

    def get_regime(self, idx):
        if idx < 0 or idx >= len(self.regimes):
            return REGIME_SIDEWAYS
        return self.regimes.iloc[idx]

    def record_donchian(self, idx, win):
        self._wr_history.append((idx, win))

    def donchian_wr(self, current_idx):
        valid = [(i, w) for i, w in self._wr_history if i < current_idx]
        return sum(1 for _, w in valid if w) / len(valid) if len(valid) >= 3 else None

    def donchian_wr_all(self):
        if not self._wr_history:
            return None
        return sum(1 for _, w in self._wr_history if w) / len(self._wr_history)

    def resolve_strategy(self, idx):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        v2.5 策略決策：
        1. 先檢查 Close > 200MA (濾網)
        2. BullPutSpread 僅在 BULL_TREND + HIGH confidence + Close > 200MA
        3. 使用修改後矩形 (SIDEWAYS → NONE, HIGH_VOL_RALLY LOW → NONE)
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        regime = self.get_regime(idx)
        wr = self.donchian_wr(idx)
        above_ma = self.is_above_ma200(idx)

        # v2.5: 200MA 濾網 — 不在 MA 上方則不開倉
        if not above_ma:
            return ("NONE", 0)

        # L1 信號: 無歷史數據但有 Donchian 信號
        if wr is None:
            if self.donchian.iloc[idx] == 1:
                if regime == REGIME_BULL_TREND:
                    return ("BullPutSpread", 0.90)
                else:
                    return ("PureStock", 0.85)
            else:
                return ("NONE", 0)

        # BullPutSpread ONLY: BULL_TREND + HIGH confidence + Close > 200MA
        if wr >= 0.85 and regime == REGIME_BULL_TREND:
            return ("BullPutSpread", 0.90)

        # 太低勝率
        if wr < 0.50:
            return ("NONE", 0)

        conf = "HIGH" if wr >= 0.70 else ("MEDIUM" if wr >= 0.60 else "LOW")
        s = REGIME_STRATEGY_MAP.get(regime, {}).get(conf, "NONE")
        return (s, wr)

    def calc_entry(self, idx, strategy, capital, nav=None):
        entry_price = float(self.df.loc[idx, "Close"])
        sigma = float(self.vol_series.iloc[idx]) if not pd.isna(self.vol_series.iloc[idx]) else 0.35
        T_years = self.dte / 365.0
        if nav is None:
            nav = capital * 10

        if strategy == "PureStock":
            # v2.5: PureStock 40% NAV
            max_ps = nav * PURESTOCK_MAX_NAV_PCT
            capped_cap = min(capital, max_ps)
            shares = max(SHARES_PER_LOT, int(capped_cap / entry_price / SHARES_PER_LOT) * SHARES_PER_LOT)
            return dict(shares=shares, actual_capital=shares * entry_price,
                        o_strike=0, o_strike2=0, o_premium=0)

        if strategy == "BullPutSpread":
            ss, ls = entry_price * 0.95, entry_price * 0.90
            sp = black_scholes_price(entry_price, ss, T_years, RISK_FREE_RATE, sigma, "PUT")
            lp = black_scholes_price(entry_price, ls, T_years, RISK_FREE_RATE, sigma, "PUT")
            nc = sp - lp; sw = ss - ls
            mps = max(0.01, sw - max(0, nc))
            # v2.5: BullPutSpread 5% NAV
            max_risk = nav * BPS_MAX_NAV_PCT
            shares = max(SHARES_PER_LOT, int(max_risk / mps / SHARES_PER_LOT) * SHARES_PER_LOT)
            actual_capital = mps * shares
            if actual_capital > capital:
                shares = max(SHARES_PER_LOT, int(capital / mps / SHARES_PER_LOT) * SHARES_PER_LOT)
                actual_capital = mps * shares
            return dict(shares=shares, actual_capital=actual_capital,
                        o_strike=ss, o_strike2=ls, o_premium=nc)

        if strategy == "CoveredCall":
            shares = max(SHARES_PER_LOT, int(capital / entry_price / SHARES_PER_LOT) * SHARES_PER_LOT)
            strike = entry_price * 1.05
            premium = black_scholes_price(entry_price, strike, T_years, RISK_FREE_RATE, sigma, "CALL")
            return dict(shares=shares, actual_capital=shares * entry_price,
                        o_strike=strike, o_strike2=0, o_premium=premium)

        if strategy == "ProtectivePut":
            shares = max(SHARES_PER_LOT, int(capital / entry_price / SHARES_PER_LOT) * SHARES_PER_LOT)
            put_strike = entry_price * 0.95
            put_cost = black_scholes_price(entry_price, put_strike, T_years, RISK_FREE_RATE, sigma, "PUT")
            return dict(shares=shares, actual_capital=shares * (entry_price + put_cost),
                        o_strike=put_strike, o_strike2=0, o_premium=-put_cost)

        return dict(shares=0, actual_capital=0, o_strike=0, o_strike2=0, o_premium=0)

    def calc_pnl(self, t: PortfolioTrade, exit_price):
        ep = t.entry_price
        if t.strategy == "PureStock":
            t.stock_pnl = (exit_price - ep) * t.shares; t.option_pnl = 0.0
            t.commission_cost = compute_commission(t.trade_value, 0, t.shares, "PureStock")
        elif t.strategy == "CoveredCall":
            strike = t.option_strike; premium = t.option_premium
            t.stock_pnl = ((strike if exit_price > strike else exit_price) - ep) * t.shares
            t.option_pnl = premium * t.shares
            t.commission_cost = compute_commission(t.trade_value, premium, t.shares, "CoveredCall")
        elif t.strategy == "ProtectivePut":
            ps = t.option_strike; pc = abs(t.option_premium)
            t.stock_pnl = (exit_price - ep) * t.shares
            t.option_pnl = ((ps - exit_price) - pc) * t.shares if exit_price < ps else -pc * t.shares
            t.commission_cost = compute_commission(t.trade_value, pc, t.shares, "ProtectivePut")
        elif t.strategy == "BullPutSpread":
            ss = t.option_strike; ls = t.option_strike2; nc = t.option_premium; sw = ss - ls
            if exit_price >= ss: t.option_pnl = nc * t.shares
            elif exit_price <= ls: t.option_pnl = (nc - sw) * t.shares
            else: t.option_pnl = (nc - (ss - exit_price)) * t.shares
            t.stock_pnl = 0.0
            t.commission_cost = compute_commission(0, nc, t.shares, "BullPutSpread")
        else:
            t.stock_pnl = t.option_pnl = t.commission_cost = 0.0
        t.total_pnl = t.stock_pnl + t.option_pnl - t.commission_cost
        t.win = t.total_pnl > 0
        if t.capital_allocated > 0:
            t.total_return_pct = t.total_pnl / t.capital_allocated * 100


# ═══════════════════════════════════════ v2.5 終極版回測引擎 ══════════════════
class PortfolioBacktestV25:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
v2.5 終極版: A+C+B 混合 — 2023 Sharpe 選股 + 200MA 濾網 + PureStock 優先"""

    def __init__(self, selected_tickers, start="2024-01-02", end="2025-12-31",
                 dte=DTE_DEFAULT, capital=INITIAL_CAPITAL, max_pos=MAX_PORTFOLIO_POSITIONS):
        self.tickers = selected_tickers
        self.dte = dte
        self.initial_capital = capital
        self.max_positions = max_pos
        self.contexts: Dict[str, TickerContext] = {}
        self.start_date = start
        self.end_date = end

        # 載入數據（先載入完整歷史以計算 200MA，再切片到回測區間）
        for tk in selected_tickers:
            path = DATA_DIR / TICKER_FILES[tk]
            df_full = pd.read_parquet(path)
            df_full["Date"] = pd.to_datetime(df_full["Date"])
            df_full = df_full.sort_values("Date").reset_index(drop=True)

            # 用完整數據計算 200MA、volatility、Donchian、Regime
            full_ctx = TickerContext(tk, df_full, dte)

            # 切片到回測區間（保留原始索引用於 cross-reference）
            mask = (df_full["Date"] >= start) & (df_full["Date"] <= end)
            bt_df = df_full[mask].dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)

            # 為 bt_df 重建 TickerContext，但把 ma200 從 full_ctx 對齊過來
            bt_ctx = TickerContext(tk, bt_df, dte)

            # 關鍵修復：從完整數據中對齊 MA200
            # 建立 full_idx → ma200_value 的映射，然後對齊到 bt_df
            full_dates = df_full["Date"].dt.date.tolist()
            bt_dates = bt_df["Date"].dt.date.tolist()
            date_to_ma200 = {}
            for i in range(len(df_full)):
                ma_val = full_ctx.ma200.iloc[i]
                if not pd.isna(ma_val):
                    date_to_ma200[full_dates[i]] = float(ma_val)

            # 在 bt_ctx 中覆蓋 ma200，用完整歷史計算值
            bt_ctx.ma200 = pd.Series([date_to_ma200.get(d, float('nan')) for d in bt_dates], index=bt_df.index)

            # 也對齊 regime (RegimeDetector 需要足夠的歷史數據)
            date_to_regime = {}
            for i in range(len(df_full)):
                date_to_regime[full_dates[i]] = full_ctx.regimes.iloc[i]
            bt_regimes = [date_to_regime.get(d, REGIME_SIDEWAYS) for d in bt_dates]
            bt_ctx.regimes = pd.Series(bt_regimes, index=bt_df.index)

            # 也對齊 Donchian signals (用完整歷史)
            date_to_donchian = {}
            for i in range(len(df_full)):
                date_to_donchian[full_dates[i]] = full_ctx.donchian.iloc[i]
            bt_donchian = [date_to_donchian.get(d, 0) for d in bt_dates]
            bt_ctx.donchian = pd.Series(bt_donchian, index=bt_df.index)
            bt_ctx.signal_set = set(i for i, v in enumerate(bt_donchian) if v == 1)

            self.contexts[tk] = bt_ctx

        ref = self.contexts[selected_tickers[0]]
        self.dates = ref.df["Date"].tolist()
        self.n_days = len(self.dates)

    def _find_exit(self, entry_idx):
        return min(entry_idx + self.dte, self.n_days - 1)

    def run(self):
        free_capital = self.initial_capital
        active: List[ActivePosition] = []
        closed: List[PortfolioTrade] = []
        ma_break_exits: List[dict] = []   # v2.5: MA 跌破平倉記錄
        stop_loss_events: List[dict] = []
        equity_history = [self.initial_capital]
        capital_history: List[Tuple[str, float]] = []

        sizer = PositionSizer(nav=self.initial_capital, max_concurrent=self.max_positions)
        sizer.STRATEGY_WEIGHTS["PureStock"] = PURESTOCK_MAX_NAV_PCT
        sizer.STRATEGY_WEIGHTS["BullPutSpread"] = BPS_MAX_NAV_PCT

        for day_idx in range(self.n_days):
            date_str = str(self.dates[day_idx].date())

            # ═══════════════════════════════════════════
            # v2.5: 200MA 跌破平倉檢查 (最高優先級)
            # ═══════════════════════════════════════════
            for pos in list(active):
                ctx = self.contexts[pos.ticker]
                if day_idx >= len(ctx.df):
                    continue
                if not ctx.is_above_ma200(day_idx):
                    # MA 跌破 → 立即平倉
                    cp = float(ctx.df.loc[day_idx, "Close"])
                    ctx.calc_pnl(pos.trade, cp)
                    pos.trade.exit_date = date_str
                    pos.trade.exit_reason = "MA_BREAK"
                    freed = pos.trade.capital_allocated + pos.trade.total_pnl
                    free_capital += freed
                    closed.append(pos.trade)
                    try:
                        eidx = ctx.df[ctx.df["Date"] == pd.Timestamp(pos.trade.entry_date)].index
                        if len(eidx) > 0:
                            ctx.record_donchian(eidx[0], pos.trade.win)
                    except:
                        pass
                    ma_break_exits.append({
                        "date": date_str, "ticker": pos.ticker,
                        "entry_date": pos.trade.entry_date,
                        "entry_price": pos.trade.entry_price,
                        "exit_price": cp, "pnl": pos.trade.total_pnl,
                        "return_pct": pos.trade.total_return_pct,
                        "strategy": pos.trade.strategy,
                        "capital": pos.trade.capital_allocated,
                    })
                    active.remove(pos)
                    sizer.close_position(pos.entry_idx)

            # ═══════════════════════════════════════════
            # BullPutSpread 50% 止損檢查
            # ═══════════════════════════════════════════
            for pos in list(active):
                if pos.trade.strategy != "BullPutSpread":
                    continue
                ctx = self.contexts[pos.ticker]
                if day_idx >= len(ctx.df):
                    continue
                cp = float(ctx.df.loc[day_idx, "Close"])
                unrealized = bull_put_spread_unrealized_pnl(
                    pos.trade.entry_price, cp,
                    pos.trade.option_strike, pos.trade.option_strike2,
                    pos.trade.option_premium, pos.trade.shares,
                )
                if unrealized < -BPS_STOP_LOSS_PCT * pos.trade.capital_allocated:
                    ctx.calc_pnl(pos.trade, cp)
                    pos.trade.exit_date = date_str
                    pos.trade.exit_reason = "BPS_STOP"
                    freed = pos.trade.capital_allocated + pos.trade.total_pnl
                    free_capital += freed
                    closed.append(pos.trade)
                    try:
                        eidx = ctx.df[ctx.df["Date"] == pd.Timestamp(pos.trade.entry_date)].index
                        if len(eidx) > 0:
                            ctx.record_donchian(eidx[0], pos.trade.win)
                    except:
                        pass
                    stop_loss_events.append({
                        "date": date_str, "ticker": pos.ticker,
                        "entry_date": pos.trade.entry_date,
                        "entry_price": pos.trade.entry_price,
                        "exit_price": cp, "pnl": pos.trade.total_pnl,
                        "return_pct": pos.trade.total_return_pct,
                        "capital": pos.trade.capital_allocated,
                    })
                    active.remove(pos)
                    sizer.close_position(pos.entry_idx)

            # ═══════════════════════════════════════════
            # DTE 到期結算
            # ═══════════════════════════════════════════
            for pos in list(active):
                if day_idx >= pos.exit_idx:
                    ctx = self.contexts[pos.ticker]
                    ep = float(ctx.df.loc[day_idx, "Close"]) if day_idx < len(ctx.df) else pos.trade.entry_price
                    ctx.calc_pnl(pos.trade, ep)
                    pos.trade.exit_date = date_str
                    pos.trade.exit_reason = "DTE"
                    free_capital += pos.trade.capital_allocated + pos.trade.total_pnl
                    closed.append(pos.trade)
                    try:
                        eidx = ctx.df[ctx.df["Date"] == pd.Timestamp(pos.trade.entry_date)].index
                        if len(eidx) > 0:
                            ctx.record_donchian(eidx[0], pos.trade.win)
                    except:
                        pass
                    active.remove(pos)
                    sizer.close_position(pos.entry_idx)
            sizer.close_expired(day_idx)

            # ═══════════════════════════════════════════
            # NAV 更新
            # ═══════════════════════════════════════════
            nav = free_capital
            for pos in active:
                ctx = self.contexts[pos.ticker]
                if day_idx < len(ctx.df):
                    cp = float(ctx.df.loc[day_idx, "Close"])
                    if pos.trade.strategy == "BullPutSpread":
                        nav += bull_put_spread_unrealized_pnl(
                            pos.trade.entry_price, cp,
                            pos.trade.option_strike, pos.trade.option_strike2,
                            pos.trade.option_premium, pos.trade.shares,
                        )
                    else:
                        nav += (cp - pos.trade.entry_price) * pos.trade.shares
            sizer.nav = nav

            deployed = sum(p.trade.capital_allocated for p in active)
            capital_history.append((date_str, deployed))

            # ═══════════════════════════════════════════
            # v2.5: 信號收集 + 全部開倉 (最多 max_positions)
            # ═══════════════════════════════════════════
            signals = []
            for tk in self.tickers:
                ctx = self.contexts[tk]
                if day_idx in ctx.signal_set and day_idx >= 20:
                    strat, score = ctx.resolve_strategy(day_idx)
                    if strat != "NONE":
                        signals.append((tk, strat, score))

            opened_count = 0
            for tk, strat, score in signals:
                if len(active) >= self.max_positions:
                    break
                if free_capital < 5000:
                    break
                ctx = self.contexts[tk]
                cp = float(ctx.df.loc[day_idx, "Close"])
                regime = ctx.get_regime(day_idx)

                regime_factor = get_regime_factor(regime, strat)
                if regime_factor <= 0:
                    continue

                sizing = sizer.size_position(
                    strategy_name=strat, entry_price=cp, nav=nav,
                    dte=self.dte, current_day_idx=day_idx,
                )
                if not sizing.approved:
                    continue
                alloc = sizing.target_capital * regime_factor
                if alloc <= 0 or alloc > free_capital:
                    continue

                d = ctx.calc_entry(day_idx, strat, alloc, nav=nav)
                ac = d.get("actual_capital", 0)
                if ac <= 0 or ac > free_capital or d["shares"] <= 0:
                    continue

                t = PortfolioTrade(
                    ticker=tk, strategy=strat, regime=regime,
                    entry_date=date_str, entry_price=cp, shares=d["shares"],
                    capital_allocated=ac, trade_value=ac,
                    option_strike=d["o_strike"], option_strike2=d.get("o_strike2", 0),
                    option_premium=d["o_premium"], signal_score=score,
                    portfolio_weight_pct=ac / self.initial_capital * 100,
                )
                free_capital -= ac
                exit_idx = self._find_exit(day_idx)
                active.append(ActivePosition(trade=t, ticker=tk, entry_idx=day_idx, exit_idx=exit_idx))
                sizer.register_position(
                    strategy=strat, entry_idx=day_idx, dte=self.dte,
                    max_loss=sizing.max_loss_capital, capital=ac,
                )
                opened_count += 1

            # 每日權益記錄
            de = free_capital
            for pos in active:
                ctx = self.contexts[pos.ticker]
                if day_idx < len(ctx.df):
                    cp2 = float(ctx.df.loc[day_idx, "Close"])
                    if pos.trade.strategy == "BullPutSpread":
                        de += bull_put_spread_unrealized_pnl(
                            pos.trade.entry_price, cp2,
                            pos.trade.option_strike, pos.trade.option_strike2,
                            pos.trade.option_premium, pos.trade.shares,
                        )
                    else:
                        de += (cp2 - pos.trade.entry_price) * pos.trade.shares
            equity_history.append(de)

        # ── 最終平倉 ──
        last = self.n_days - 1; last_date = str(self.dates[last].date())
        for pos in list(active):
            ctx = self.contexts[pos.ticker]
            ep = float(ctx.df.loc[last, "Close"]) if last < len(ctx.df) else pos.trade.entry_price
            ctx.calc_pnl(pos.trade, ep)
            pos.trade.exit_date = last_date
            pos.trade.exit_reason = "FINAL"
            free_capital += pos.trade.capital_allocated + pos.trade.total_pnl
            closed.append(pos.trade)
            active.remove(pos)

        fe = free_capital
        equity_history.append(fe)

        baselines = self._per_ticker_baselines()

        return {
            "trades": closed, "equity_curve": equity_history,
            "dates": [str(d.date()) for d in self.dates],
            "final_equity": fe, "num_trades": len(closed),
            "total_return_pct": (fe - self.initial_capital) / self.initial_capital * 100,
            "total_pnl": fe - self.initial_capital,
            "win_rate": sum(1 for t in closed if t.win) / max(len(closed), 1) * 100,
            "sharpe": self._sharpe(equity_history),
            "max_drawdown": self._max_dd(equity_history),
            "contexts": self.contexts, "baseline_results": baselines,
            "initial_capital": self.initial_capital,
            "stop_loss_events": stop_loss_events,
            "ma_break_exits": ma_break_exits,
            "capital_history": capital_history,
        }

    def _per_ticker_baselines(self):
        baselines = {}
        for tk in self.tickers:
            ctx = self.contexts[tk]; df = ctx.df; cap = self.initial_capital; act = []
            for i in range(len(df)):
                price = float(df.loc[i, "Close"])
                for p in list(act):
                    if i >= p["exit"]:
                        ep = float(df.loc[p["exit"], "Close"]) if p["exit"] < len(df) else price
                        pnl = (ep - p["ep"]) * p["sh"] - p["val"] * COMMISSION_ROUND_TRIP
                        cap += p["val"] + pnl; act.remove(p)
                if i in ctx.signal_set and i >= 20 and len(act) < 4:
                    alloc = cap * 0.25; shares = max(100, int(alloc / price / 100) * 100)
                    val = shares * price
                    if val <= cap and shares > 0:
                        cap -= val
                        act.append({"ep": price, "sh": shares, "val": val, "exit": min(i + self.dte, len(df) - 1)})
            for p in act:
                ep = float(df.loc[len(df) - 1, "Close"])
                pnl = (ep - p["ep"]) * p["sh"] - p["val"] * COMMISSION_ROUND_TRIP
                cap += p["val"] + pnl
            baselines[tk] = {"final_equity": round(cap, 2),
                             "total_return_pct": round((cap - self.initial_capital) / self.initial_capital * 100, 2)}
        return baselines

    @staticmethod
    def _sharpe(eq):
        r = [(eq[i] - eq[i - 1]) / eq[i - 1] for i in range(1, len(eq)) if eq[i - 1] > 0]
        return round((np.mean(r) / np.std(r)) * np.sqrt(252), 2) if r and np.std(r) > 0 else 0.0

    @staticmethod
    def _max_dd(eq):
        peak = eq[0]; dd = 0.0
        for v in eq:
            if v > peak: peak = v
            d = (peak - v) / peak * 100 if peak > 0 else 0; dd = max(dd, d)
        return round(dd, 2)


# ═══════════════════════════════════════ 2023 Sharpe 選股 ══════════════════════
def calc_sharpe(returns, annualize=True):
    if not returns or np.std(returns) == 0:
        return 0.0
    mean_ret = np.mean(returns)
    std_ret = np.std(returns)
    if std_ret == 0:
        return 0.0
    sharpe = mean_ret / std_ret
    if annualize:
        sharpe *= np.sqrt(252)
    return round(sharpe, 4)


def select_tickers_v25() -> List[str]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    v2.5 選股: 用 2023 年 Sharpe ratio 選出最佳 2-3 隻標的
    規則: top 3 if all Sharpe > 0, else top 2
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    print("\n📊 步驟 1: 2023 年 Sharpe ratio 選股 (策略 C)")
    print(f"{'─'*55}")
    sharpe_scores = {}
    for tk in ALL_TICKERS:
        path = DATA_DIR / TICKER_FILES[tk]
        df = pd.read_parquet(path)
        df["Date"] = pd.to_datetime(df["Date"])
        df_2023 = df[(df["Date"] >= "2023-01-01") & (df["Date"] <= "2023-12-31")].copy()
        df_2023 = df_2023.sort_values("Date")
        if len(df_2023) < 2:
            sharpe_scores[tk] = 0.0
            continue
        df_2023["Return"] = df_2023["Close"].pct_change().dropna()
        returns = df_2023["Return"].dropna().tolist()
        excess_returns = [r - RISK_FREE_RATE / 252 for r in returns]
        sharpe = calc_sharpe(excess_returns, annualize=True)
        sharpe_scores[tk] = sharpe
        print(f"  {tk}: Sharpe = {sharpe:.4f} | {len(returns)} 交易日 | "
              f"${df_2023['Close'].iloc[0]:.1f} → ${df_2023['Close'].iloc[-1]:.1f}")

    ranked = sorted(sharpe_scores.items(), key=lambda x: x[1], reverse=True)

    # 決策: top 3 if all have Sharpe > 0 else top 2
    top3 = ranked[:3]
    if all(s > 0 for _, s in top3):
        selected = [t for t, _ in top3]
        n = 3
    else:
        selected = [t for t, _ in ranked[:2]]
        n = 2

    print(f"\n🎯 選定 {n} 標的:")
    for t, s in ranked:
        marker = " ← 選中" if t in selected else ""
        print(f"  🎯 {t}: Sharpe = {s:.2f}{marker}")

    return selected


# ═══════════════════════════════════════ 報告輸出 ══════════════════════════════
def print_results_v25(r, selected_tickers):
    ctxs = r["contexts"]
    trades = r.get("trades", [])
    ma_exits = r.get("ma_break_exits", [])
    ch = r.get("capital_history", [])

    print(f"\n{'='*70}")
    print(f"  🏆 策略 v2.5 終極版: A+C+B 混合回測結果")
    print(f"  ⚙️ 配置: 2023 Sharpe選股 + 200MA濾網 + PureStock優先 | MAX_POS=3")
    print(f"  ⚙️ PureStock 40% NAV | BullPutSpread 5% NAV | DTE=30")
    print(f"{'='*70}")

    print(f"\n🏦 組合摘要")
    print(f"  選定標的: {', '.join(selected_tickers)}")
    print(f"  起始資金: ${r['initial_capital']:,.0f}")
    print(f"  最終權益: ${r['final_equity']:,.0f}")
    print(f"  總回報: {r['total_return_pct']:+.2f}%")
    print(f"  總盈虧: ${r['total_pnl']:+,.0f}")
    print(f"  Sharpe Ratio: {r['sharpe']:.2f}")
    print(f"  最大回撤 (MaxDD): {r['max_drawdown']:.2f}%")
    print(f"  交易數: {r['num_trades']} | 勝率: {r['win_rate']:.1f}%")

    if ch:
        avg_deployed = sum(d for _, d in ch) / len(ch)
        avg_util_pct = avg_deployed / r["initial_capital"] * 100
        print(f"  平均資金利用率: {avg_util_pct:.1f}% (日均已部署 ${avg_deployed:,.0f})")

    # 各標的信號品質
    print(f"\n📡 各標的信號品質 (Donchian 歷史勝率)")
    for tk in selected_tickers:
        ctx = ctxs[tk]; wr = ctx.donchian_wr_all()
        signal_count = len(ctx.signal_set)
        print(f"  {tk}: {'{:.1f}%'.format(wr*100) if wr else '數據不足'} | 信號數: {signal_count}")

    # 200MA 狀態摘要
    print(f"\n📊 200MA 濾網效果")
    for tk in selected_tickers:
        ctx = ctxs[tk]
        n_total = len(ctx.df)
        n_above = sum(1 for i in range(n_total) if ctx.is_above_ma200(i))
        pct = n_above / n_total * 100 if n_total > 0 else 0
        print(f"  {tk}: {n_above}/{n_total} 日高於200MA ({pct:.1f}%)")

    # MA 跌破平倉
    if ma_exits:
        print(f"\n📉 MA 跌破平倉事件 ({len(ma_exits)} 次)")
        print(f"  {'日期':<12} {'標的':<8} {'策略':<16} {'入場日':<12} {'P&L':>10} {'回報%':>8}")
        print(f"  {'─'*70}")
        for e in ma_exits:
            print(f"  {e['date']:<12} {e['ticker']:<8} {e['strategy']:<16} "
                  f"{e['entry_date']:<12} ${e['pnl']:>9,.0f} {e['return_pct']:>7.1f}%")
    else:
        print(f"\n📉 MA 跌破平倉事件: 0 次")

    # 止損事件
    sle = r.get("stop_loss_events", [])
    if sle:
        print(f"\n🔪 BullPutSpread 止損事件 ({len(sle)} 次)")
        for e in sle:
            print(f"  {e['date']} {e['ticker']} | P&L ${e['pnl']:+,.0f} ({e['return_pct']:+.1f}%)")

    # 策略分佈
    strats = {}
    for t in trades:
        strats[t.strategy] = strats.get(t.strategy, 0) + 1
    print(f"\n📊 策略使用分佈: {strats}")

    # 退出原因統計
    exit_reasons = {}
    for t in trades:
        exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1
    print(f"📊 退出原因統計: {exit_reasons}")

    # 交易明細
    if trades:
        print(f"\n📋 交易明細 ({len(trades)} 筆)")
        print(f"  {'開倉日':<12} {'平倉日':<12} {'標的':<8} {'策略':<16} {'P&L':>10} {'回報%':>8} {'權重%':>7} {'原因'}")
        print(f"  {'─'*85}")
        for t in trades:
            print(f"  {t.entry_date:<12} {t.exit_date:<12} {t.ticker:<8} {t.strategy:<16} "
                  f"${t.total_pnl:>9,.0f} {t.total_return_pct:>7.1f}% {t.portfolio_weight_pct:>6.1f}% {t.exit_reason:<8}")

    # 買入持有對比
    print(f"\n📈 買入持有對比")
    for tk in selected_tickers:
        ctx = ctxs[tk]
        bh = (ctx.df["Close"].iloc[-1] / ctx.df["Close"].iloc[0] - 1) * 100
        print(f"  {tk}: 買入持有 {bh:+.1f}%")

    # ═══════════════════════════════════════ 策略比較表 ═══════════════════════
    print(f"\n{'='*70}")
    print(f"  📊 策略比較總表")
    print(f"{'='*70}")
    print(f"  {'策略':<22} {'終值':>10} {'回報%':>8} {'MaxDD%':>8} {'Sharpe':>8} {'資金利用%':>10}")
    print(f"  {'─'*70}")
    print(f"  {'v2.3 原版':<22} {'$107,900':>10} {'+7.9':>8} {'49.1':>8} {'0.32':>8} {'~10':>10}")
    print(f"  {'A: PureStock優先':<22} {'$165,891':>10} {'+65.9':>8} {'52.7':>8} {'0.81':>8} {'31.7':>10}")
    print(f"  {'B: MA每月再平衡':<22} {'$162,660':>10} {'+62.7':>8} {'15.5':>8} {'0.29':>8} {'~100':>10}")
    print(f"  {'C: 集中2標的':<22} {'$139,875':>10} {'+39.9':>8} {'10.1':>8} {'1.73':>8} {'~100':>10}")

    avg_util = sum(d for _, d in ch) / len(ch) / r["initial_capital"] * 100 if ch else 0
    print(f"  {'─'*70}")
    print(f"  {'🏆 v2.5 終極版':<22} ${r['final_equity']:>9,.0f} {r['total_return_pct']:>7.1f}% "
          f"{r['max_drawdown']:>7.1f}% {r['sharpe']:>7.2f} {avg_util:>9.1f}%")

    print(f"  {'─'*70}")

    print(f"\n{'='*70}")


def save_report_v25(r, selected_tickers):
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = REPORTS_DIR / f"equity_curve_v25_{now}.csv"
    eq = r["equity_curve"]
    dt = r["dates"]
    rows = []
    for i in range(len(dt)):
        rows.append({"Date": dt[i], "Portfolio_Equity": eq[i + 1]})
    rows.append({"Date": dt[-1], "Portfolio_Equity": eq[-1]})
    eq_df = pd.DataFrame(rows)
    eq_df.to_csv(csv_path, index=False)
    print(f"\n💾 權益曲線已保存: {csv_path}")
    return csv_path


# ═══════════════════════════════════════ 主程式 ════════════════════════════════
def main():
    print(f"\n{'='*70}")
    print(f"  🏆 策略 v2.5 終極版: A+C+B 混合回測")
    print(f"  設計: 2023 Sharpe 選股 + 200MA 濾網 + PureStock 優先矩陣")
    print(f"  共用資金: $100K HKD | 期間: 2024-01-02 ~ 2025-12-31")
    print(f"  佣金: 0.25%/side | PureStock 40% NAV | BPS 5% NAV | MAX_POS=3")
    print(f"{'='*70}")

    # Step 1: 選股 (from C)
    selected_tickers = select_tickers_v25()

    # Step 2: 回測
    print(f"\n📦 步驟 2: 載入數據 + 計算 200MA 濾網 + 市況分類...")
    bt = PortfolioBacktestV25(
        selected_tickers, dte=DTE_DEFAULT,
        capital=INITIAL_CAPITAL, max_pos=MAX_PORTFOLIO_POSITIONS,
    )
    print("⚡ 執行回測...")
    results = bt.run()

    # Step 3: 輸出
    print_results_v25(results, selected_tickers)

    # Step 4: 保存
    print("💾 保存報告...")
    save_report_v25(results, selected_tickers)

    return results


if __name__ == "__main__":
    main()

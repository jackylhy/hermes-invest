#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

End-to-End Stock+Options Backtest: 100K HKD, 4 Stocks, Full 2025
- Stocks: 0700.HK, 3690.HK, 0388.HK, 0005.HK
- Strategies: PureStock + BullPutSpread
- Filters: 200MA, Regime Detection, Position Sizing
- Costs: Commission 0.15% + Stamp Duty 0.1% = 0.25%/side
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math, sys, os, json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.combo_punch.regime_detector import (
    RegimeDetector, REGIME_BULL_TREND, REGIME_SLOW_BULL, REGIME_BEAR_TREND,
    REGIME_SIDEWAYS, REGIME_HIGH_VOL_RALLY, REGIME_HIGH_VOL_CRASH, REGIME_CRASH, REGIME_LABELS,
)
from core.combo_punch.position_sizer import PositionSizer

# ═══════════════════════════════════════ 配置 ═══════════════════════════════════
INITIAL_CAPITAL = 100_000.0
COMMISSION_PCT = 0.0015          # 0.15% brokerage
STAMP_DUTY_PCT = 0.001           # 0.1% stamp duty  
COMMISSION_PER_SIDE = COMMISSION_PCT + STAMP_DUTY_PCT   # 0.25%
COMMISSION_ROUND_TRIP = COMMISSION_PER_SIDE * 2         # 0.5%
DTE_DEFAULT = 30
RISK_FREE_RATE = 0.02
SHARES_PER_LOT = 100
MAX_PORTFOLIO_POSITIONS = 3

# Position sizing: PureStock up to 35% NAV, BullPutSpread up to 5% NAV
PURESTOCK_MAX_NAV_PCT = 0.35
BPS_MAX_NAV_PCT = 0.05

# Stop loss / Take profit
STOCK_STOP_LOSS_PCT = 0.08       # 8% stop loss on stocks
STOCK_TAKE_PROFIT_PCT = 0.15     # 15% take profit
BPS_STOP_LOSS_PCT = 0.50         # 50% stop loss on BPS capital

DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_FILES = {
    "0700.HK": "0700_HK.parquet",
    "3690.HK": "3690_HK.parquet",
    "0388.HK": "0388_HK.parquet",
    "0005.HK": "0005_HK.parquet",
}

# Strategy matrix by regime
REGIME_STRATEGY_MAP = {
    REGIME_BULL_TREND:     {"HIGH": "BullPutSpread", "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_SLOW_BULL:      {"HIGH": "PureStock",     "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_BEAR_TREND:     {"HIGH": "NONE",          "MEDIUM": "NONE",       "LOW": "NONE"},
    REGIME_SIDEWAYS:       {"HIGH": "NONE",          "MEDIUM": "NONE",       "LOW": "NONE"},
    REGIME_HIGH_VOL_RALLY: {"HIGH": "PureStock",     "MEDIUM": "PureStock",  "LOW": "NONE"},
    REGIME_HIGH_VOL_CRASH: {"HIGH": "NONE",          "MEDIUM": "NONE",       "LOW": "NONE"},
    REGIME_CRASH:          {"HIGH": "NONE",          "MEDIUM": "NONE",       "LOW": "NONE"},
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
    exit_reason: str = "DTE"

@dataclass
class ActivePosition:
    trade: PortfolioTrade; ticker: str; entry_idx: int; exit_idx: int


# ═══════════════════════════════════════ TickerContext ══════════════════════════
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
        self.ma200 = df["Close"].rolling(window=200).mean()

    def is_above_ma200(self, idx) -> bool:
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
        regime = self.get_regime(idx)
        wr = self.donchian_wr(idx)
        above_ma = self.is_above_ma200(idx)

        if not above_ma:
            return ("NONE", 0)

        if wr is None:
            if self.donchian.iloc[idx] == 1:
                if regime == REGIME_BULL_TREND:
                    return ("BullPutSpread", 0.90)
                else:
                    return ("PureStock", 0.85)
            else:
                return ("NONE", 0)

        if wr >= 0.85 and regime == REGIME_BULL_TREND:
            return ("BullPutSpread", 0.90)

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
            max_risk = nav * BPS_MAX_NAV_PCT
            shares = max(SHARES_PER_LOT, int(max_risk / mps / SHARES_PER_LOT) * SHARES_PER_LOT)
            actual_capital = mps * shares
            if actual_capital > capital:
                shares = max(SHARES_PER_LOT, int(capital / mps / SHARES_PER_LOT) * SHARES_PER_LOT)
                actual_capital = mps * shares
            return dict(shares=shares, actual_capital=actual_capital,
                        o_strike=ss, o_strike2=ls, o_premium=nc)

        return dict(shares=0, actual_capital=0, o_strike=0, o_strike2=0, o_premium=0)

    def calc_pnl(self, t: PortfolioTrade, exit_price):
        ep = t.entry_price
        if t.strategy == "PureStock":
            t.stock_pnl = (exit_price - ep) * t.shares; t.option_pnl = 0.0
            t.commission_cost = compute_commission(t.trade_value, 0, t.shares, "PureStock")
        elif t.strategy == "BullPutSpread":
            ss = t.option_strike; ls = t.option_strike2; nc = t.option_premium; sw = ss - ls
            if exit_price >= ss: t.option_pnl = nc * t.shares
            elif exit_price <= ls: t.option_pnl = (nc - sw) * t.shares
            else: t.option_pnl = (nc - (ss - exit_price)) * t.shares
            t.stock_pnl = 0.0
            t.commission_cost = compute_commission(0, nc, t.shares, "BullPutSpread")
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
        else:
            t.stock_pnl = t.option_pnl = t.commission_cost = 0.0
        t.total_pnl = t.stock_pnl + t.option_pnl - t.commission_cost
        t.win = t.total_pnl > 0
        if t.capital_allocated > 0:
            t.total_return_pct = t.total_pnl / t.capital_allocated * 100


# ═══════════════════════════════════════ 回測引擎 ═══════════════════════════════
class FullBacktestEngine:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
End-to-end backtest engine for stock + options"""

    def __init__(self, tickers, start="2025-01-02", end="2025-12-31",
                 dte=DTE_DEFAULT, capital=INITIAL_CAPITAL, max_pos=MAX_PORTFOLIO_POSITIONS):
        self.tickers = tickers
        self.dte = dte
        self.initial_capital = capital
        self.max_positions = max_pos
        self.start_date = start
        self.end_date = end
        self.contexts: Dict[str, TickerContext] = {}

        # Load data with full history for 200MA, then slice
        for tk in tickers:
            path = DATA_DIR / TICKER_FILES[tk]
            df_full = pd.read_parquet(path)
            df_full["Date"] = pd.to_datetime(df_full["Date"])
            df_full = df_full.sort_values("Date").reset_index(drop=True)

            full_ctx = TickerContext(tk, df_full, dte)

            mask = (df_full["Date"] >= start) & (df_full["Date"] <= end)
            bt_df = df_full[mask].dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)

            bt_ctx = TickerContext(tk, bt_df, dte)

            # Align MA200 from full history
            full_dates = df_full["Date"].dt.date.tolist()
            bt_dates = bt_df["Date"].dt.date.tolist()
            date_to_ma200 = {}
            for i in range(len(df_full)):
                ma_val = full_ctx.ma200.iloc[i]
                if not pd.isna(ma_val):
                    date_to_ma200[full_dates[i]] = float(ma_val)
            bt_ctx.ma200 = pd.Series([date_to_ma200.get(d, float('nan')) for d in bt_dates], index=bt_df.index)

            date_to_regime = {}
            for i in range(len(df_full)):
                date_to_regime[full_dates[i]] = full_ctx.regimes.iloc[i]
            bt_regimes = [date_to_regime.get(d, REGIME_SIDEWAYS) for d in bt_dates]
            bt_ctx.regimes = pd.Series(bt_regimes, index=bt_df.index)

            date_to_donchian = {}
            for i in range(len(df_full)):
                date_to_donchian[full_dates[i]] = full_ctx.donchian.iloc[i]
            bt_donchian = [date_to_donchian.get(d, 0) for d in bt_dates]
            bt_ctx.donchian = pd.Series(bt_donchian, index=bt_df.index)
            bt_ctx.signal_set = set(i for i, v in enumerate(bt_donchian) if v == 1)

            self.contexts[tk] = bt_ctx

        ref = self.contexts[tickers[0]]
        self.dates = ref.df["Date"].tolist()
        self.n_days = len(self.dates)

    def _find_exit(self, entry_idx):
        return min(entry_idx + self.dte, self.n_days - 1)

    def run(self):
        free_capital = self.initial_capital
        active: List[ActivePosition] = []
        closed: List[PortfolioTrade] = []
        ma_break_exits: List[dict] = []
        stop_loss_events: List[dict] = []
        stock_stop_events: List[dict] = []
        equity_history = [self.initial_capital]
        daily_equity: List[Tuple[str, float]] = []
        margin_calls: List[str] = []

        sizer = PositionSizer(nav=self.initial_capital, max_concurrent=self.max_positions)
        sizer.STRATEGY_WEIGHTS["PureStock"] = PURESTOCK_MAX_NAV_PCT
        sizer.STRATEGY_WEIGHTS["BullPutSpread"] = BPS_MAX_NAV_PCT

        for day_idx in range(self.n_days):
            date_str = str(self.dates[day_idx].date())

            # ── 200MA Break Check ──
            for pos in list(active):
                ctx = self.contexts[pos.ticker]
                if day_idx >= len(ctx.df):
                    continue
                if not ctx.is_above_ma200(day_idx):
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
                        "pnl": pos.trade.total_pnl,
                        "return_pct": pos.trade.total_return_pct,
                        "strategy": pos.trade.strategy,
                    })
                    active.remove(pos)
                    sizer.close_position(pos.entry_idx)

            # ── Stock Stop Loss / Take Profit ──
            for pos in list(active):
                if pos.trade.strategy != "PureStock":
                    continue
                ctx = self.contexts[pos.ticker]
                if day_idx >= len(ctx.df):
                    continue
                cp = float(ctx.df.loc[day_idx, "Close"])
                pnl_pct = (cp / pos.trade.entry_price - 1)

                exit_reason = None
                if pnl_pct <= -STOCK_STOP_LOSS_PCT:
                    exit_reason = "STOP_LOSS"
                elif pnl_pct >= STOCK_TAKE_PROFIT_PCT:
                    exit_reason = "TAKE_PROFIT"

                if exit_reason:
                    ctx.calc_pnl(pos.trade, cp)
                    pos.trade.exit_date = date_str
                    pos.trade.exit_reason = exit_reason
                    freed = pos.trade.capital_allocated + pos.trade.total_pnl
                    free_capital += freed
                    closed.append(pos.trade)
                    try:
                        eidx = ctx.df[ctx.df["Date"] == pd.Timestamp(pos.trade.entry_date)].index
                        if len(eidx) > 0:
                            ctx.record_donchian(eidx[0], pos.trade.win)
                    except:
                        pass
                    stock_stop_events.append({
                        "date": date_str, "ticker": pos.ticker,
                        "reason": exit_reason,
                        "pnl": pos.trade.total_pnl,
                        "return_pct": pos.trade.total_return_pct,
                    })
                    active.remove(pos)
                    sizer.close_position(pos.entry_idx)

            # ── BPS Stop Loss ──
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
                        "pnl": pos.trade.total_pnl,
                        "return_pct": pos.trade.total_return_pct,
                    })
                    active.remove(pos)
                    sizer.close_position(pos.entry_idx)

            # ── DTE Expiry ──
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

            # ── NAV Update ──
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

            # ── Signal Collection & Opening ──
            signals = []
            for tk in self.tickers:
                ctx = self.contexts[tk]
                if day_idx in ctx.signal_set and day_idx >= 20:
                    strat, score = ctx.resolve_strategy(day_idx)
                    if strat != "NONE":
                        signals.append((tk, strat, score))

            signals.sort(key=lambda x: x[2], reverse=True)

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

            # ── Cash Check ──
            if free_capital < -100:
                margin_calls.append(f"{date_str}: Cash = HKD {free_capital:,.0f} (MARGIN CALL)")

            # ── Daily Equity ──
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
            daily_equity.append((date_str, de))
            equity_history.append(de)

        # ── Final Close ──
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

        return {
            "trades": closed, "equity_curve": equity_history,
            "daily_equity": daily_equity,
            "dates": [str(d.date()) for d in self.dates],
            "final_equity": fe, "num_trades": len(closed),
            "total_return_pct": (fe - self.initial_capital) / self.initial_capital * 100,
            "total_pnl": fe - self.initial_capital,
            "win_rate": sum(1 for t in closed if t.win) / max(len(closed), 1) * 100,
            "sharpe": self._calc_sharpe(equity_history),
            "max_drawdown": self._calc_max_dd(equity_history),
            "contexts": self.contexts,
            "initial_capital": self.initial_capital,
            "stop_loss_events": stop_loss_events,
            "stock_stop_events": stock_stop_events,
            "ma_break_exits": ma_break_exits,
            "margin_calls": margin_calls,
        }

    @staticmethod
    def _calc_sharpe(eq):
        r = [(eq[i] - eq[i - 1]) / eq[i - 1] for i in range(1, len(eq)) if eq[i - 1] > 0]
        return round((np.mean(r) / np.std(r)) * np.sqrt(252), 2) if r and np.std(r) > 0 else 0.0

    @staticmethod
    def _calc_max_dd(eq):
        peak = eq[0]; dd = 0.0
        for v in eq:
            if v > peak: peak = v
            d = (peak - v) / peak * 100 if peak > 0 else 0; dd = max(dd, d)
        return round(dd, 2)


# ═══════════════════════════════════════ 報告 ═══════════════════════════════════
def print_report(r):
    trades = r.get("trades", [])
    daily_eq = r.get("daily_equity", [])
    margin_calls = r.get("margin_calls", [])

    print(f"\n{'='*80}")
    print(f"  🏆 End-to-End Stock+Options Backtest — Full 2025")
    print(f"  ⚙️  Capital: HKD 100,000 | Stocks: 0700/3690/0388/0005.HK")
    print(f"  ⚙️  Cost: 0.15% commission + 0.1% stamp duty = 0.25%/side")
    print(f"  ⚙️  Strategies: PureStock + BullPutSpread | 200MA Filter | 30 DTE")
    print(f"  ⚙️  Stop Loss: Stock -8% | BPS -50% | Take Profit: Stock +15%")
    print(f"{'='*80}")

    # ── Summary ──
    print(f"\n🏦  PORTFOLIO SUMMARY")
    print(f"  {'─'*60}")
    print(f"  Initial NAV:         HKD {r['initial_capital']:>12,.0f}")
    print(f"  Final NAV:           HKD {r['final_equity']:>12,.0f}")
    print(f"  Total P&L:           HKD {r['total_pnl']:>+12,.0f}")
    print(f"  Total Return:        {r['total_return_pct']:>+13.2f}%")
    print(f"  Sharpe Ratio:        {r['sharpe']:>15.2f}")
    print(f"  Max Drawdown:        {r['max_drawdown']:>13.2f}%")
    print(f"  Number of Trades:    {r['num_trades']:>15}")

    # ── Trade Breakdown ──
    stock_buys = [t for t in trades if t.strategy == "PureStock"]
    bps_opens = [t for t in trades if t.strategy == "BullPutSpread"]
    stock_wins = [t for t in stock_buys if t.win]
    bps_wins = [t for t in bps_opens if t.win]

    total_opt_premium = sum(t.option_premium * t.shares for t in bps_opens)
    total_opt_pnl = sum(t.option_pnl for t in bps_opens)

    print(f"\n📊  TRADE BREAKDOWN")
    print(f"  {'─'*60}")
    print(f"  Stock Trades (PureStock):     {len(stock_buys):>5} trades")
    print(f"    Wins: {len(stock_wins)} | Losses: {len(stock_buys) - len(stock_wins)}")
    print(f"    Win Rate: {len(stock_wins)/max(len(stock_buys),1)*100:.1f}%")
    if stock_buys:
        total_stock_pnl = sum(t.total_pnl for t in stock_buys)
        print(f"    Total P&L: HKD {total_stock_pnl:+,.0f}")
        avg_stock_ret = np.mean([t.total_return_pct for t in stock_buys])
        print(f"    Avg Return/Trade: {avg_stock_ret:+.1f}%")

    print(f"\n  Options (BullPutSpread):      {len(bps_opens):>5} trades")
    print(f"    Wins: {len(bps_wins)} | Losses: {len(bps_opens) - len(bps_wins)}")
    print(f"    Win Rate: {len(bps_wins)/max(len(bps_opens),1)*100:.1f}%")
    print(f"    Total Premium Income: HKD {total_opt_premium:,.0f}")
    print(f"    Total Option P&L:     HKD {total_opt_pnl:+,.0f}")
    if bps_opens:
        avg_bps_ret = np.mean([t.total_return_pct for t in bps_opens])
        print(f"    Avg Return/Trade: {avg_bps_ret:+.1f}%")

    # ── Overall Win Rate ──
    overall_win = sum(1 for t in trades if t.win)
    print(f"\n  Overall Win Rate: {overall_win/max(len(trades),1)*100:.1f}% ({overall_win}/{len(trades)})")

    # ── Exit Reasons ──
    exit_reasons = defaultdict(int)
    for t in trades:
        exit_reasons[t.exit_reason] += 1
    print(f"\n📋  EXIT REASONS: {dict(exit_reasons)}")

    # ── MA Break / Stop Events ──
    ma_exits = r.get("ma_break_exits", [])
    stock_stops = r.get("stock_stop_events", [])
    bps_stops = r.get("stop_loss_events", [])
    print(f"\n🛡️  RISK EVENTS")
    print(f"  200MA Break Exits:     {len(ma_exits):>5}")
    print(f"  Stock Stop Loss (-8%): {len([s for s in stock_stops if s['reason']=='STOP_LOSS']):>5}")
    print(f"  Stock Take Profit (+15%): {len([s for s in stock_stops if s['reason']=='TAKE_PROFIT']):>5}")
    print(f"  BPS Stop Loss (-50%):  {len(bps_stops):>5}")

    # ── Margin Calls ──
    if margin_calls:
        print(f"\n⚠️  MARGIN CALLS / CASH ISSUES ({len(margin_calls)}):")
        for mc in margin_calls[:10]:
            print(f"    {mc}")
    else:
        print(f"\n✅  No margin calls or cash issues detected.")

    # ── 200MA Status ──
    print(f"\n📊  200MA FILTER STATUS")
    for tk in TICKERS:
        ctx = r["contexts"][tk]
        n_total = len(ctx.df)
        n_above = sum(1 for i in range(n_total) if ctx.is_above_ma200(i))
        pct = n_above / n_total * 100 if n_total > 0 else 0
        print(f"  {tk}: {n_above}/{n_total} days above 200MA ({pct:.1f}%)")

    # ── Monthly NAV Curve ──
    print(f"\n📈  MONTHLY NAV CURVE (End of Month)")
    print(f"  {'─'*50}")
    print(f"  {'Month':<12} {'NAV':>14} {'Monthly Δ%':>10} {'Cumulative Δ%':>14}")
    print(f"  {'─'*50}")

    monthly_eq = {}
    for date_str, eq in daily_eq:
        ym = date_str[:7]  # YYYY-MM
        monthly_eq[ym] = eq
    # Add start
    monthly_eq["2025-01"] = r["initial_capital"]

    sorted_months = sorted(monthly_eq.keys())
    prev_nav = r["initial_capital"]
    for i, month in enumerate(sorted_months):
        nav_val = monthly_eq[month]
        monthly_delta = (nav_val / prev_nav - 1) * 100 if prev_nav > 0 else 0
        cum_delta = (nav_val / r["initial_capital"] - 1) * 100
        print(f"  {month:<12} HKD {nav_val:>10,.0f} {monthly_delta:>+9.2f}% {cum_delta:>+13.2f}%")
        prev_nav = nav_val

    # ── Trade Details (condensed) ──
    print(f"\n📋  TRADE DETAILS ({len(trades)} trades)")
    print(f"  {'─'*100}")
    print(f"  {'Entry':<12} {'Exit':<12} {'Ticker':<8} {'Strategy':<16} {'P&L':>10} {'Ret%':>7} {'Exit Reason'}")
    print(f"  {'─'*100}")
    for t in trades:
        print(f"  {t.entry_date:<12} {t.exit_date:<12} {t.ticker:<8} {t.strategy:<16} "
              f"HKD {t.total_pnl:>8,.0f} {t.total_return_pct:>6.1f}% {t.exit_reason}")

    # ── Per-Stock Buy & Hold ──
    print(f"\n📈  BUY & HOLD COMPARISON (2025 Full Year)")
    for tk in TICKERS:
        ctx = r["contexts"][tk]
        if len(ctx.df) > 0:
            bh = (ctx.df["Close"].iloc[-1] / ctx.df["Close"].iloc[0] - 1) * 100
            print(f"  {tk}: {bh:+.1f}%")

    # ── Final Verdict ──
    print(f"\n{'='*80}")
    ret = r["total_return_pct"]
    if ret > 10:
        verdict = "🔥 EXCELLENT"
    elif ret > 5:
        verdict = "🟢 GOOD"
    elif ret > 0:
        verdict = "🟡 MODEST"
    elif ret > -5:
        verdict = "🟠 SLIGHT LOSS"
    else:
        verdict = "🔴 POOR"
    print(f"  FINAL VERDICT: {verdict} | Return: {ret:+.2f}% | Sharpe: {r['sharpe']:.2f} | MaxDD: {r['max_drawdown']:.2f}%")
    print(f"{'='*80}")


def save_report(r):
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = REPORTS_DIR / f"e2e_backtest_100k_2025_{now}.csv"
    json_path = REPORTS_DIR / f"e2e_backtest_100k_2025_{now}.json"

    # Save equity curve CSV
    daily_eq = r.get("daily_equity", [])
    eq_rows = [{"Date": d, "NAV": e} for d, e in daily_eq]
    eq_df = pd.DataFrame(eq_rows)
    eq_df.to_csv(csv_path, index=False)
    print(f"\n💾  Equity curve saved: {csv_path}")

    # Save full results JSON
    summary = {
        "config": {
            "initial_capital": r["initial_capital"],
            "start_date": r["dates"][0] if r["dates"] else "N/A",
            "end_date": r["dates"][-1] if r["dates"] else "N/A",
            "tickers": TICKERS,
            "costs": {"commission": "0.15%", "stamp_duty": "0.1%", "per_side": "0.25%"},
            "stop_loss": {"stock": "-8%", "bps": "-50%", "take_profit": "+15%"},
        },
        "results": {
            "final_nav": r["final_equity"],
            "total_return_pct": r["total_return_pct"],
            "total_pnl": r["total_pnl"],
            "sharpe": r["sharpe"],
            "max_drawdown": r["max_drawdown"],
            "num_trades": r["num_trades"],
            "win_rate": r["win_rate"],
            "margin_calls": len(r.get("margin_calls", [])),
            "ma_break_exits": len(r.get("ma_break_exits", [])),
            "bps_stop_events": len(r.get("stop_loss_events", [])),
            "stock_stop_events": len(r.get("stock_stop_events", [])),
        },
        "trades": [
            {
                "ticker": t.ticker, "strategy": t.strategy, "regime": t.regime,
                "entry_date": t.entry_date, "exit_date": t.exit_date,
                "entry_price": t.entry_price, "shares": t.shares,
                "capital": t.capital_allocated, "total_pnl": t.total_pnl,
                "return_pct": t.total_return_pct, "win": t.win,
                "exit_reason": t.exit_reason,
                "stock_pnl": t.stock_pnl, "option_pnl": t.option_pnl,
                "commission": t.commission_cost,
            }
            for t in r.get("trades", [])
        ],
    }
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"💾  Full report saved: {json_path}")
    return csv_path, json_path


# ═══════════════════════════════════════ MAIN ═══════════════════════════════════
def main():
    print(f"\n{'='*80}")
    print(f"  🏆 End-to-End Stock+Options Backtest — HKD 100K — Full 2025")
    print(f"  Stocks: 0700.HK (Tencent), 3690.HK (Meituan), 0388.HK (HKEX), 0005.HK (HSBC)")
    print(f"  Strategies: PureStock + BullPutSpread | 200MA Filter | DTE=30")
    print(f"  Costs: Commission 0.15% + Stamp Duty 0.1% = 0.25%/side")
    print(f"{'='*80}")

    # Load & backtest
    print(f"\n📦  Loading data + computing 200MA filters + regime classification...")
    bt = FullBacktestEngine(
        TICKERS,
        start="2025-01-02",
        end="2025-12-31",
        dte=DTE_DEFAULT,
        capital=INITIAL_CAPITAL,
        max_pos=MAX_PORTFOLIO_POSITIONS,
    )
    print(f"  Trading days: {bt.n_days}")
    print(f"⚡  Running backtest...")
    results = bt.run()

    # Print
    print_report(results)

    # Save
    save_report(results)

    return results


if __name__ == "__main__":
    main()

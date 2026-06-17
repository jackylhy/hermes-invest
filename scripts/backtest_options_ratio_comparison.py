#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Options Allocation Ratio Comparison Backtest
Tests 4 scenarios for 100K HKD starting capital:
  Scenario A: Baseline (35% PureStock / 5% BPS) — current system
  Scenario B: 60% options (20% PureStock / 20% BPS)
  Scenario C: 80% options (10% PureStock / 30% BPS) 
  Scenario D: 100% options (0% PureStock / 40% BPS)

All scenarios: 0700/3690/0388/0005.HK, Full 2025, 30 DTE, same filters & costs.
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math, sys, os, json, time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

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
COMMISSION_PCT = 0.0015
STAMP_DUTY_PCT = 0.001
COMMISSION_PER_SIDE = COMMISSION_PCT + STAMP_DUTY_PCT
COMMISSION_ROUND_TRIP = COMMISSION_PER_SIDE * 2
DTE_DEFAULT = 30
RISK_FREE_RATE = 0.02
SHARES_PER_LOT = 100
MAX_PORTFOLIO_POSITIONS = 3

STOCK_STOP_LOSS_PCT = 0.08
STOCK_TAKE_PROFIT_PCT = 0.15
BPS_STOP_LOSS_PCT = 0.50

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
    elif strategy == "BullPutSpread":
        return abs(option_premium) * shares * 0.004
    return 0.0

def get_regime_factor(regime, strategy):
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

    def resolve_strategy(self, idx):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Resolve which strategy to use for a signal at given idx."""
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

    def calc_entry(self, idx, strategy, capital, nav, ps_pct, bps_pct):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Calculate entry details based on strategy and allocation."""
        entry_price = float(self.df.loc[idx, "Close"])
        sigma = float(self.vol_series.iloc[idx]) if not pd.isna(self.vol_series.iloc[idx]) else 0.35
        T_years = self.dte / 365.0

        if strategy == "PureStock":
            max_ps = nav * ps_pct
            capped_cap = min(capital, max_ps)
            shares = max(SHARES_PER_LOT, int(capped_cap / entry_price / SHARES_PER_LOT) * SHARES_PER_LOT)
            actual_capital = shares * entry_price
            if actual_capital > capital:
                shares = max(SHARES_PER_LOT, int(capital / entry_price / SHARES_PER_LOT) * SHARES_PER_LOT)
                actual_capital = shares * entry_price
            return dict(shares=shares, actual_capital=actual_capital,
                        o_strike=0, o_strike2=0, o_premium=0)

        if strategy == "BullPutSpread":
            ss, ls = entry_price * 0.95, entry_price * 0.90
            sp = black_scholes_price(entry_price, ss, T_years, RISK_FREE_RATE, sigma, "PUT")
            lp = black_scholes_price(entry_price, ls, T_years, RISK_FREE_RATE, sigma, "PUT")
            nc = sp - lp; sw = ss - ls
            mps = max(0.01, sw - max(0, nc))
            max_risk = nav * bps_pct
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
        else:
            t.stock_pnl = t.option_pnl = t.commission_cost = 0.0
        t.total_pnl = t.stock_pnl + t.option_pnl - t.commission_cost
        t.win = t.total_pnl > 0
        if t.capital_allocated > 0:
            t.total_return_pct = t.total_pnl / t.capital_allocated * 100


# ═══════════════════════════════════════ 回測引擎 ═══════════════════════════════
class RatioBacktestEngine:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Backtest engine supporting configurable pure stock vs BPS allocation ratios."""

    def __init__(self, tickers, start="2025-01-02", end="2025-12-31",
                 dte=DTE_DEFAULT, capital=INITIAL_CAPITAL, max_pos=MAX_PORTFOLIO_POSITIONS,
                 purestock_pct=0.35, bps_pct=0.05, force_options=False,
                 max_option_risk_pct=0.20, min_cash_pct=0.10):
        self.tickers = tickers
        self.dte = dte
        self.initial_capital = capital
        self.max_positions = max_pos
        self.start_date = start
        self.end_date = end
        self.purestock_pct = purestock_pct
        self.bps_pct = bps_pct
        self.force_options = force_options
        self.max_option_risk_pct = max_option_risk_pct
        self.min_cash_pct = min_cash_pct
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

    def _resolve_strategy_for_scenario(self, ctx, idx):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        Resolve strategy based on scenario.
        For forced options scenarios, we push more signals toward BPS.
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        regime = ctx.get_regime(idx)
        wr = ctx.donchian_wr(idx)
        above_ma = ctx.is_above_ma200(idx)

        if not above_ma:
            return ("NONE", 0)

        # Determine if we should push toward BPS
        use_bps = False

        if self.force_options:
            # In forced options mode, use BPS as long as we're not in crash regime
            if regime not in (REGIME_BEAR_TREND, REGIME_HIGH_VOL_CRASH, REGIME_CRASH, REGIME_SIDEWAYS):
                if wr is not None and wr >= 0.50:
                    use_bps = True
                elif wr is None and ctx.donchian.iloc[idx] == 1:
                    use_bps = True
            # Fallback to normal logic if BPS not applicable
            if not use_bps:
                return ctx.resolve_strategy(idx)
        else:
            # Use normal logic (baseline)
            return ctx.resolve_strategy(idx)

        # If we can use BPS, return BPS
        if use_bps:
            return ("BullPutSpread", wr if wr else 0.85)

        return ctx.resolve_strategy(idx)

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
        sizer.STRATEGY_WEIGHTS["PureStock"] = self.purestock_pct
        sizer.STRATEGY_WEIGHTS["BullPutSpread"] = self.bps_pct
        sizer.max_option_risk_pct = self.max_option_risk_pct
        sizer.min_cash_pct = self.min_cash_pct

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
                        "pnl": pos.trade.total_pnl,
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
                        "reason": exit_reason, "pnl": pos.trade.total_pnl,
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
                    strat, score = self._resolve_strategy_for_scenario(ctx, day_idx)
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

                d = ctx.calc_entry(day_idx, strat, alloc, nav=nav,
                                   ps_pct=self.purestock_pct, bps_pct=self.bps_pct)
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

        # ── Compute option premium income ──
        total_option_premium = sum(t.option_premium * t.shares for t in closed if t.strategy == "BullPutSpread")
        total_option_pnl = sum(t.option_pnl for t in closed if t.strategy == "BullPutSpread")
        
        return {
            "trades": closed,
            "equity_curve": equity_history,
            "daily_equity": daily_equity,
            "dates": [str(d.date()) for d in self.dates],
            "final_equity": fe,
            "num_trades": len(closed),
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
            "total_option_premium": total_option_premium,
            "total_option_pnl": total_option_pnl,
            "bps_trades": sum(1 for t in closed if t.strategy == "BullPutSpread"),
            "stock_trades": sum(1 for t in closed if t.strategy == "PureStock"),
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


# ═══════════════════════════════════════ SCENARIO DEFINITIONS ══════════════════
SCENARIOS = {
    "A_Baseline_5pct_Options": {
        "name": "Baseline (5% Options / 35% Stocks)",
        "purestock_pct": 0.35,
        "bps_pct": 0.05,
        "force_options": False,
        "max_option_risk_pct": 0.20,
        "min_cash_pct": 0.10,
        "description": "Current system defaults: PureStock ≤35% NAV, BPS ≤5% NAV. Normal strategy resolution."
    },
    "B_60pct_Options": {
        "name": "60% Options (20% BPS / 20% Stocks)",
        "purestock_pct": 0.20,
        "bps_pct": 0.20,
        "force_options": True,
        "max_option_risk_pct": 0.35,
        "min_cash_pct": 0.05,
        "description": "Higher options: BPS pushed to 20% NAV, PureStock 20% NAV. Risk limit relaxed to 35%."
    },
    "C_80pct_Options": {
        "name": "80% Options (30% BPS / 10% Stocks)",
        "purestock_pct": 0.10,
        "bps_pct": 0.30,
        "force_options": True,
        "max_option_risk_pct": 0.50,
        "min_cash_pct": 0.05,
        "description": "Heavy options: BPS up to 30% NAV, PureStock just 10%. Risk limit raised to 50%."
    },
    "D_100pct_Options": {
        "name": "100% Options (40% BPS / 0% Stocks)",
        "purestock_pct": 0.00,
        "bps_pct": 0.40,
        "force_options": True,
        "max_option_risk_pct": 0.60,
        "min_cash_pct": 0.03,
        "description": "Pure options: 0% stock allocation, BPS up to 40% NAV. Risk limit at 60%."
    },
}


# ═══════════════════════════════════════ MAIN ═══════════════════════════════════
def run_all_scenarios():
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Run all 4 scenarios and produce comparison report."""
    print(f"\n{'='*80}")
    print(f"  📊 OPTIONS ALLOCATION RATIO COMPARISON BACKTEST")
    print(f"  Capital: HKD {INITIAL_CAPITAL:,} | Stocks: 0700/3690/0388/0005.HK")
    print(f"  Period: Full 2025 | DTE: {DTE_DEFAULT} | Max Positions: {MAX_PORTFOLIO_POSITIONS}")
    print(f"{'='*80}")

    all_results = {}

    for scenario_key, config in SCENARIOS.items():
        print(f"\n{'─'*80}")
        print(f"  🔄 Running: {config['name']}")
        print(f"  Config: PureStock={config['purestock_pct']:.0%}, BPS={config['bps_pct']:.0%}, "
              f"RiskLimit={config['max_option_risk_pct']:.0%}, "
              f"ForceOptions={config['force_options']}, MinCash={config['min_cash_pct']:.0%}")
        print(f"  {config['description']}")
        print(f"{'─'*80}")

        t_start = time.time()
        bt = RatioBacktestEngine(
            TICKERS,
            start="2025-01-02",
            end="2025-12-31",
            dte=DTE_DEFAULT,
            capital=INITIAL_CAPITAL,
            max_pos=MAX_PORTFOLIO_POSITIONS,
            purestock_pct=config["purestock_pct"],
            bps_pct=config["bps_pct"],
            force_options=config["force_options"],
            max_option_risk_pct=config["max_option_risk_pct"],
            min_cash_pct=config["min_cash_pct"],
        )
        results = bt.run()
        elapsed = time.time() - t_start
        all_results[scenario_key] = results

        # Print individual results
        bps_trades = results["bps_trades"]
        stock_trades = results["stock_trades"]
        total_trades = results["num_trades"]
        actual_opt_pct = bps_trades / max(total_trades, 1) * 100

        print(f"  ✅ Completed in {elapsed:.1f}s")
        print(f"  Final NAV: HKD {results['final_equity']:>12,.0f}  "
              f"Return: {results['total_return_pct']:>+8.2f}%")
        print(f"  Sharpe: {results['sharpe']:>6.2f}  MaxDD: {results['max_drawdown']:>6.2f}%  "
              f"WinRate: {results['win_rate']:>5.1f}%")
        print(f"  Trades: {total_trades} total ({stock_trades} stock, {bps_trades} BPS = {actual_opt_pct:.0f}% options)")
        print(f"  Option Premium Income: HKD {results['total_option_premium']:,.0f}")
        print(f"  Option P&L:            HKD {results['total_option_pnl']:+,.0f}")
        print(f"  Stock P&L:             HKD {sum(t.stock_pnl for t in results['trades']):+,.0f}")
        print(f"  Margin Calls: {len(results['margin_calls'])}  MA Break Exits: {len(results['ma_break_exits'])}")

    # ═══════════════════════════════════════ COMPARISON TABLE ═══════════════════
    print(f"\n\n{'='*80}")
    print(f"  📊 COMPARISON SUMMARY — All Scenarios")
    print(f"{'='*80}")
    
    headers = ["Scenario", "Final NAV", "Return%", "Sharpe", "MaxDD%", "WinRate%",
               "Trades", "BPS%", "OptPrem$", "OptP&L$", "MargCalls"]
    row_format = (
        f"  {'Scenario':<22} {'NAV':>12} {'Return':>9} {'Sharpe':>7} {'MaxDD':>7} "
        f"{'Win%':>7} {'Trd':>5} {'BPS%':>6} {'Prem$':>10} {'OptP&L':>10} {'MC':>4}"
    )
    print(f"\n{row_format}")
    print(f"  {'─'*105}")

    best_return = -float('inf')
    best_sharpe = -float('inf')
    best_winrate = -float('inf')
    best_scenario_return = ""
    best_scenario_sharpe = ""
    best_scenario_winrate = ""

    for scenario_key, config in SCENARIOS.items():
        r = all_results[scenario_key]
        bps_pct_actual = r["bps_trades"] / max(r["num_trades"], 1) * 100
        
        line = (
            f"  {config['name']:<22} "
            f"{r['final_equity']:>12,.0f} "
            f"{r['total_return_pct']:>+8.2f}% "
            f"{r['sharpe']:>7.2f} "
            f"{r['max_drawdown']:>6.2f}% "
            f"{r['win_rate']:>6.1f}% "
            f"{r['num_trades']:>5} "
            f"{bps_pct_actual:>5.0f}% "
            f"{r['total_option_premium']:>10,.0f} "
            f"{r['total_option_pnl']:>+10,.0f} "
            f"{len(r['margin_calls']):>4}"
        )
        print(line)

        if r["total_return_pct"] > best_return:
            best_return = r["total_return_pct"]
            best_scenario_return = config["name"]
        if r["sharpe"] > best_sharpe:
            best_sharpe = r["sharpe"]
            best_scenario_sharpe = config["name"]
        if r["win_rate"] > best_winrate:
            best_winrate = r["win_rate"]
            best_scenario_winrate = config["name"]

    # ═══════════════════════════════════════ RECOMMENDATION ═════════════════════
    print(f"\n\n{'='*80}")
    print(f"  🏆 RECOMMENDATION FOR SMALL CAPITAL (HKD 100K)")
    print(f"{'='*80}")
    
    # Find the overall best scenario (weighted score)
    scores = {}
    for scenario_key, config in SCENARIOS.items():
        r = all_results[scenario_key]
        # Composite score: normalize each metric and weight
        ret_score = r["total_return_pct"]  # higher is better
        sharpe_score = r["sharpe"] * 10  # scale up
        dd_penalty = r["max_drawdown"] * 0.3  # penalize drawdown
        wr_bonus = r["win_rate"] * 0.1  # small bonus for consistency
        mc_penalty = len(r["margin_calls"]) * 5  # strongly penalize margin calls
        
        composite = ret_score + sharpe_score - dd_penalty + wr_bonus - mc_penalty
        scores[scenario_key] = composite

    best_key = max(scores, key=scores.get)
    best_config = SCENARIOS[best_key]
    best_r = all_results[best_key]

    print(f"\n  🥇 Best by Return:       {best_scenario_return} ({best_return:+.2f}%)")
    print(f"  🥇 Best by Sharpe:       {best_scenario_sharpe} ({best_sharpe:.2f})")
    print(f"  🥇 Best by Win Rate:     {best_scenario_winrate} ({best_winrate:.1f}%)")
    print(f"  🥇 Best by Composite:    {best_config['name']}")

    print(f"\n  📋 DETAILED RECOMMENDATION:")
    print(f"  {'─'*60}")
    
    # Analyze trade-off
    baseline_r = all_results["A_Baseline_5pct_Options"]
    delta_return = best_r["total_return_pct"] - baseline_r["total_return_pct"]
    delta_dd = best_r["max_drawdown"] - baseline_r["max_drawdown"]
    
    print(f"  ✓ Optimal Ratio: {best_config['name']}")
    print(f"  ✓ Expected Return: {best_r['total_return_pct']:+.2f}%")
    print(f"  ✓ Expected Max Drawdown: {best_r['max_drawdown']:.2f}%")
    print(f"  ✓ Expected Win Rate: {best_r['win_rate']:.1f}%")
    print(f"  ✓ Annual Premium Income: HKD {best_r['total_option_premium']:,.0f}")
    print(f"  ✓ vs Baseline: {delta_return:+.2f}% return, DD {'+' if delta_dd > 0 else ''}{delta_dd:.2f}%")

    print(f"\n  💡 KEY INSIGHTS FOR SMALL CAPITAL:")

    # Generate insights based on results
    if best_key in ("B_60pct_Options", "C_80pct_Options"):
        print(f"  → Moderate options allocation ({best_config['bps_pct']:.0%} BPS) provides")
        print(f"    the best risk-adjusted returns for 100K HKD capital.")
        print(f"  → Going 100% options increases premium income but also drawdown")
        print(f"    and creates margin risk for small accounts.")
    elif best_key == "D_100pct_Options":
        print(f"  → Pure options strategy maximizes premium income and returns")
        print(f"    but requires careful margin management.")
    else:
        print(f"  → The baseline conservative allocation may be safest for")
        print(f"    small capital, avoiding margin call risks.")

    # Check margin calls
    mc_scenarios = [k for k, r in all_results.items() if len(r["margin_calls"]) > 0]
    if mc_scenarios:
        print(f"  ⚠️  Warning: Margin calls detected in:")
        for k in mc_scenarios:
            print(f"      - {SCENARIOS[k]['name']}: {len(all_results[k]['margin_calls'])} margin calls")

    print(f"\n  🎯 FINAL ANSWER:")
    print(f"  For HKD 100K small capital, the optimal options weight ratio is:")
    print(f"  **{best_config['bps_pct']:.0%} Bull Put Spreads / {best_config['purestock_pct']:.0%} Pure Stocks**")
    print(f"  This achieves {best_r['total_return_pct']:+.1f}% return with {best_r['max_drawdown']:.1f}% max drawdown.")
    print(f"\n{'='*80}\n")

    # Save combined report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORTS_DIR / f"options_ratio_comparison_{timestamp}.json"
    
    report = {
        "test_date": timestamp,
        "config": {
            "initial_capital": INITIAL_CAPITAL,
            "tickers": TICKERS,
            "period": "2025-01-02 to 2025-12-31",
            "dte": DTE_DEFAULT,
            "costs": {"commission": "0.15%", "stamp_duty": "0.1%", "per_side": "0.25%"},
        },
        "scenarios": {},
        "recommendation": {
            "best_scenario": best_config["name"],
            "optimal_bps_pct": best_config["bps_pct"],
            "optimal_purestock_pct": best_config["purestock_pct"],
            "best_return": best_r["total_return_pct"],
            "best_sharpe": best_r["sharpe"],
            "best_max_dd": best_r["max_drawdown"],
            "best_win_rate": best_r["win_rate"],
        },
    }
    
    for sk, config in SCENARIOS.items():
        r = all_results[sk]
        report["scenarios"][sk] = {
            "name": config["name"],
            "config": {
                "purestock_pct": config["purestock_pct"],
                "bps_pct": config["bps_pct"],
                "force_options": config["force_options"],
                "max_option_risk_pct": config["max_option_risk_pct"],
                "min_cash_pct": config["min_cash_pct"],
            },
            "results": {
                "final_nav": r["final_equity"],
                "total_return_pct": r["total_return_pct"],
                "total_pnl": r["total_pnl"],
                "sharpe": r["sharpe"],
                "max_drawdown": r["max_drawdown"],
                "win_rate": r["win_rate"],
                "num_trades": r["num_trades"],
                "bps_trades": r["bps_trades"],
                "stock_trades": r["stock_trades"],
                "total_option_premium": r["total_option_premium"],
                "total_option_pnl": r["total_option_pnl"],
                "margin_calls": len(r["margin_calls"]),
                "ma_break_exits": len(r["ma_break_exits"]),
                "bps_stop_events": len(r["stop_loss_events"]),
                "stock_stop_events": len(r["stock_stop_events"]),
            },
        }

    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"💾  Full comparison report saved: {json_path}")

    return all_results, report


if __name__ == "__main__":
    run_all_scenarios()

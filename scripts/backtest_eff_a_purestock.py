#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

策略 A: PureStock-priority 組合回測
- 修改策略選擇矩陣：所有 HIGH/MEDIUM 優先 PureStock
- BullPutSpread 僅在 L1="HIGH" AND BULL_TREND 時使用
- MAX_PORTFOLIO_POSITIONS = 3
- 同日信號全部開倉 (最多 3 個)
- PureStock 每倉位最高 35% NAV
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math, sys, os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.combo_punch.regime_detector import (
    RegimeDetector, REGIME_BULL_TREND, REGIME_SLOW_BULL, REGIME_BEAR_TREND,
    REGIME_SIDEWAYS, REGIME_HIGH_VOL_RALLY, REGIME_HIGH_VOL_CRASH, REGIME_CRASH, REGIME_LABELS,
)
from core.combo_punch.position_sizer import PositionSizer

# ═══════════════════════════════════════ 配置 ═══════════════════════════════════
INITIAL_CAPITAL = 100_000.0
COMMISSION_ROUND_TRIP = 0.005
DTE_DEFAULT = 30
RISK_FREE_RATE = 0.02
SHARES_PER_LOT = 100
MAX_PORTFOLIO_POSITIONS = 3          # 策略 A: 最多 3 倉
PER_TRADE_RISK_PCT = 0.03
BPS_STOP_LOSS_PCT = 0.50
PURESTOCK_MAX_NAV_PCT = 0.35         # 策略 A: PureStock 佔 35% NAV

DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_FILES = {"0700.HK": "0700_HK.parquet", "3690.HK": "3690_HK.parquet",
                 "0388.HK": "0388_HK.parquet", "0005.HK": "0005_HK.parquet"}

# ═══════════════════════════════════════ 策略 A: 修改後矩陣 ═══════════════════
# ALL HIGH/MEDIUM → PureStock, BEAR_TREND/CRASH → NONE
# BullPutSpread ONLY when L1="HIGH" AND BULL_TREND (handled in resolve_strategy)
REGIME_STRATEGY_MAP = {
    REGIME_BULL_TREND:     {"HIGH": "PureStock", "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_SLOW_BULL:      {"HIGH": "PureStock", "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_BEAR_TREND:     {"HIGH": "NONE",       "MEDIUM": "NONE",       "LOW": "NONE"},
    REGIME_SIDEWAYS:       {"HIGH": "PureStock", "MEDIUM": "PureStock", "LOW": "NONE"},
    REGIME_HIGH_VOL_RALLY: {"HIGH": "PureStock", "MEDIUM": "PureStock", "LOW": "PureStock"},
    REGIME_HIGH_VOL_CRASH: {"HIGH": "NONE",       "MEDIUM": "NONE",       "LOW": "NONE"},
    REGIME_CRASH:          {"HIGH": "NONE",       "MEDIUM": "NONE",       "LOW": "NONE"},
}

REGIME_FACTOR_MAP = {
    REGIME_BULL_TREND:      1.0,
    REGIME_SLOW_BULL:       1.0,
    REGIME_HIGH_VOL_RALLY:  0.8,
    REGIME_SIDEWAYS:        0.6,
    REGIME_BEAR_TREND:      0.0,
    REGIME_HIGH_VOL_CRASH:  0.0,
    REGIME_CRASH:           0.0,
}

def get_regime_factor(regime: str, strategy: str) -> float:
    base = REGIME_FACTOR_MAP.get(regime, 1.0)
    if regime in (REGIME_BEAR_TREND, REGIME_HIGH_VOL_CRASH, REGIME_CRASH):
        if strategy == "BullPutSpread":
            return 0.0
        if strategy == "ProtectivePut":
            return 0.4
    return base


# ═══════════════════════════════════════ Black-Scholes ═════════════════════════
def black_scholes_price(S, K, T, r, sigma, option_type="CALL"):
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    from scipy.stats import norm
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


@dataclass
class ActivePosition:
    trade: PortfolioTrade; ticker: str; entry_idx: int; exit_idx: int


# ═══════════════════════════════════════ TickerContext ═════════════════════════
class TickerContext:
    def __init__(self, ticker, df, dte=DTE_DEFAULT):
        self.ticker = ticker; self.df = df; self.dte = dte
        self.vol_series = estimate_volatility(df)
        self.donchian = self._donchian_signals(df)
        self.signal_set = set(self.donchian[self.donchian == 1].index.tolist())
        self.detector = RegimeDetector(adx_threshold=25, adx_period=14, ma_period=20, vol_window=20, crash_threshold=-0.15)
        self.regimes = self.detector.detect_batch(df)
        self._wr_history: List[Tuple[int, bool]] = []

    @staticmethod
    def _donchian_signals(df, window=20):
        high20 = df["High"].rolling(window=window).max()
        signals = pd.Series(0, index=df.index)
        signals[(df["Close"] > high20.shift(1))] = 1
        return signals

    def get_regime(self, idx):
        if idx < 0 or idx >= len(self.regimes): return REGIME_SIDEWAYS
        return self.regimes.iloc[idx]

    def record_donchian(self, idx, win): self._wr_history.append((idx, win))

    def donchian_wr(self, current_idx):
        valid = [(i, w) for i, w in self._wr_history if i < current_idx]
        return sum(1 for _, w in valid if w) / len(valid) if len(valid) >= 3 else None

    def donchian_wr_all(self):
        if not self._wr_history: return None
        return sum(1 for _, w in self._wr_history if w) / len(self._wr_history)

    def resolve_strategy(self, idx):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        策略 A 修改版:
        - BullPutSpread 僅在 L1 信號 HIGH (wr=None + Donchian=1 或 wr>=0.85) 且 BULL_TREND 時使用
        - 其他情況：HIGH/MEDIUM → PureStock, LOW → PureStock (依矩陣)
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        regime = self.get_regime(idx)
        wr = self.donchian_wr(idx)

        # L1 信號: 無歷史數據但有 Donchian 信號
        if wr is None:
            if self.donchian.iloc[idx] == 1:
                # L1=HIGH 信號: 僅在 BULL_TREND 時用 BullPutSpread 作為安全網
                if regime == REGIME_BULL_TREND:
                    return ("BullPutSpread", 0.90)
                else:
                    # 其他市況用 PureStock
                    return ("PureStock", 0.85)
            else:
                return ("NONE", 0)

        # 有歷史勝率: 高勝率 + BULL_TREND → BullPutSpread
        if wr >= 0.85 and regime == REGIME_BULL_TREND:
            return ("BullPutSpread", 0.90)

        # 勝率太低 → NONE
        if wr < 0.50:
            return ("NONE", 0)

        # 使用修改後矩陣: 依勝率分級查表
        conf = "HIGH" if wr >= 0.70 else ("MEDIUM" if wr >= 0.60 else "LOW")
        s = REGIME_STRATEGY_MAP.get(regime, {}).get(conf, "NONE")
        # 策略 A: 所有 HIGH/MEDIUM 都是 PureStock (矩陣已設定)
        return (s, wr)

    def calc_entry(self, idx, strategy, capital, nav=None):
        entry_price = float(self.df.loc[idx, "Close"])
        sigma = float(self.vol_series.iloc[idx]) if not pd.isna(self.vol_series.iloc[idx]) else 0.35
        T_years = self.dte / 365.0
        if nav is None:
            nav = capital * 10

        if strategy == "PureStock":
            # 策略 A: cap at 35% NAV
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
            max_risk = nav * PER_TRADE_RISK_PCT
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


# ═══════════════════════════════════════ 策略 A 回測引擎 ═══════════════════════
class PortfolioBacktestA:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
策略 A: PureStock-priority — 共用資金池 + 全部開倉"""

    def __init__(self, tickers, start="2024-01-01", end="2025-12-31", dte=DTE_DEFAULT,
                 capital=INITIAL_CAPITAL, max_pos=MAX_PORTFOLIO_POSITIONS):
        self.tickers = tickers; self.dte = dte; self.initial_capital = capital; self.max_positions = max_pos
        self.contexts: Dict[str, TickerContext] = {}
        for tk in tickers:
            path = DATA_DIR / TICKER_FILES[tk]
            df = pd.read_parquet(path)
            df["Date"] = pd.to_datetime(df["Date"])
            df = df[(df["Date"] >= start) & (df["Date"] <= end)].dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)
            self.contexts[tk] = TickerContext(tk, df, dte)
        ref = self.contexts[tickers[0]]
        self.dates = ref.df["Date"].tolist()
        self.n_days = len(self.dates)

    def _find_exit(self, entry_idx):
        return min(entry_idx + self.dte, self.n_days - 1)

    def run(self):
        free_capital = self.initial_capital
        active: List[ActivePosition] = []; closed: List[PortfolioTrade] = []
        stop_loss_events: List[dict] = []
        equity_history = [self.initial_capital]
        capital_history: List[Tuple[str, float]] = []
        sizer = PositionSizer(nav=self.initial_capital, max_concurrent=self.max_positions)
        # 策略 A: 提高 PureStock 權重至 35%
        sizer.STRATEGY_WEIGHTS["PureStock"] = 0.35

        for day_idx in range(self.n_days):
            date_str = str(self.dates[day_idx].date())

            # ── BullPutSpread 50% 止損檢查 ──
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
                    freed = pos.trade.capital_allocated + pos.trade.total_pnl
                    free_capital += freed
                    closed.append(pos.trade)
                    try:
                        eidx = ctx.df[ctx.df["Date"] == pd.Timestamp(pos.trade.entry_date)].index
                        if len(eidx) > 0: ctx.record_donchian(eidx[0], pos.trade.win)
                    except: pass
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

            # 結算到期持倉
            for pos in list(active):
                if day_idx >= pos.exit_idx:
                    ctx = self.contexts[pos.ticker]
                    ep = float(ctx.df.loc[day_idx, "Close"]) if day_idx < len(ctx.df) else pos.trade.entry_price
                    ctx.calc_pnl(pos.trade, ep)
                    pos.trade.exit_date = date_str
                    free_capital += pos.trade.capital_allocated + pos.trade.total_pnl
                    closed.append(pos.trade)
                    try:
                        eidx = ctx.df[ctx.df["Date"] == pd.Timestamp(pos.trade.entry_date)].index
                        if len(eidx) > 0: ctx.record_donchian(eidx[0], pos.trade.win)
                    except: pass
                    active.remove(pos)
                    sizer.close_position(pos.entry_idx)
            sizer.close_expired(day_idx)

            # NAV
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

            # ── 策略 A: 收集所有信號，一次全部開倉 (最多 3 個) ──
            signals = []
            for tk in self.tickers:
                ctx = self.contexts[tk]
                if day_idx in ctx.signal_set and day_idx >= 20:
                    strat, score = ctx.resolve_strategy(day_idx)
                    if strat != "NONE":
                        signals.append((tk, strat, score))

            # 策略 A: 不排序，全部嘗試開倉（最多 max_positions）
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

                sizing = sizer.size_position(strategy_name=strat, entry_price=cp, nav=nav,
                                             dte=self.dte, current_day_idx=day_idx)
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
                sizer.register_position(strategy=strat, entry_idx=day_idx, dte=self.dte,
                                        max_loss=sizing.max_loss_capital, capital=ac)
                opened_count += 1

            # 記錄每日權益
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

        # 最終平倉
        last = self.n_days - 1; last_date = str(self.dates[last].date())
        for pos in list(active):
            ctx = self.contexts[pos.ticker]
            ep = float(ctx.df.loc[last, "Close"]) if last < len(ctx.df) else pos.trade.entry_price
            ctx.calc_pnl(pos.trade, ep); pos.trade.exit_date = last_date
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


# ═══════════════════════════════════════ 報告輸出 ══════════════════════════════
def print_results_a(r):
    ctxs = r["contexts"]
    print(f"\n{'='*70}")
    print(f"  📊 策略 A: PureStock-priority 組合回測結果")
    print(f"  ⚙️ 配置: MAX_POS=3 | PureStock 35% NAV | 同日全部開倉 | BPS僅在BULL_TREND")
    print(f"{'='*70}")
    print(f"\n🏦 組合摘要")
    print(f"  最終權益: ${r['final_equity']:,.0f} | 總回報: {r['total_return_pct']:+.2f}% | P&L: ${r['total_pnl']:+,.0f}")
    print(f"  Sharpe: {r['sharpe']:.2f} | MaxDD: {r['max_drawdown']:.2f}% | 交易數: {r['num_trades']} | 勝率: {r['win_rate']:.1f}%")

    ch = r.get("capital_history", [])
    if ch:
        avg_deployed = sum(d for _, d in ch) / len(ch)
        avg_util_pct = avg_deployed / r["initial_capital"] * 100
        print(f"  平均資金利用率: {avg_util_pct:.1f}% (日均已部署 ${avg_deployed:,.0f})")

    print(f"\n📊 組合 vs 單標 Baseline 對比")
    print(f"{'標的/方法':<20} {'最終值':>10} {'總回報%':>8}")
    print(f"{'─'*40}")
    bl = r.get("baseline_results", {})
    avg_ret = []; avg_val = []
    for tk in TICKERS:
        b = bl.get(tk, {})
        if b:
            print(f"{tk:<20} ${b['final_equity']:>9,.0f} {b['total_return_pct']:>7.1f}%")
            avg_val.append(b['final_equity']); avg_ret.append(b['total_return_pct'])
    if avg_ret:
        print(f"{'─'*40}")
        print(f"{'平均(單標Baseline)':<20} ${sum(avg_val)/len(avg_val):>9,.0f} {sum(avg_ret)/len(avg_ret):>7.1f}%")
    print(f"{'🏦 策略 A (多標的)':<20} ${r['final_equity']:>9,.0f} {r['total_return_pct']:>7.1f}%")

    print(f"\n📡 各標的信號品質 (Donchian 歷史勝率)")
    for tk in TICKERS:
        ctx = ctxs[tk]; wr = ctx.donchian_wr_all()
        print(f"  {tk}: {'{:.1f}%'.format(wr*100) if wr else '數據不足'} | 信號數 {len(ctx.signal_set)}")

    trades = r.get("trades", [])
    if trades:
        print(f"\n📋 策略 A 交易明細 ({len(trades)} 筆)")
        print(f"{'開倉日':<12} {'平倉日':<12} {'標的':<8} {'策略':<16} {'P&L':>10} {'回報%':>8} {'權重%':>7}")
        print(f"{'─'*75}")
        for t in trades:
            print(f"{t.entry_date:<12} {t.exit_date:<12} {t.ticker:<8} {t.strategy:<16} "
                  f"${t.total_pnl:>9,.0f} {t.total_return_pct:>7.1f}% {t.portfolio_weight_pct:>6.1f}%")

    # 策略分佈
    strats = {}
    for t in trades:
        strats[t.strategy] = strats.get(t.strategy, 0) + 1
    print(f"\n📊 策略使用分佈: {strats}")

    print(f"\n📈 買入持有對比")
    for tk in TICKERS:
        ctx = ctxs[tk]; bh = (ctx.df["Close"].iloc[-1] / ctx.df["Close"].iloc[0] - 1) * 100
        print(f"  {tk}: 買入持有 {bh:+.1f}%")

    sle = r.get("stop_loss_events", [])
    if sle:
        print(f"\n🔪 止損事件 ({len(sle)} 次)")
        for e in sle:
            print(f"  {e['date']} {e['ticker']} | P&L ${e['pnl']:+,.0f} ({e['return_pct']:+.1f}%)")

    print(f"\n{'='*70}")


def save_report_a(r):
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = REPORTS_DIR / f"equity_curve_eff_a_{now}.csv"
    eq = r["equity_curve"]
    dt = r["dates"]
    rows = []
    for i in range(len(dt)):
        rows.append({"Date": dt[i], "Portfolio_Equity": eq[i + 1]})
    rows.append({"Date": dt[-1], "Portfolio_Equity": eq[-1]})
    eq_df = pd.DataFrame(rows)
    eq_df.to_csv(csv_path, index=False)
    print(f"\n  📊 權益曲線已保存: {csv_path}")
    return csv_path


def main():
    print(f"\n{'='*70}")
    print(f"  🏦 策略 A: PureStock-priority 組合回測")
    print(f"  資金: $100K HKD | {', '.join(TICKERS)}")
    print(f"  MAX_POS=3 | PureStock 35% NAV | 同日全部開倉")
    print(f"{'='*70}\n📦 載入數據...")

    bt = PortfolioBacktestA(TICKERS, dte=DTE_DEFAULT, capital=INITIAL_CAPITAL, max_pos=MAX_PORTFOLIO_POSITIONS)
    print("\n⚡ 執行回測...")
    results = bt.run()
    print_results_a(results)
    print("\n💾 保存報告...")
    save_report_a(results)
    return results


if __name__ == "__main__":
    main()

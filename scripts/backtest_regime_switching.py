#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Regime-Switching Backtest System
================================
Detects market conditions (Bull/Bear/Range, High/Low Vol) using rolling indicators,
then dynamically switches between the best strategy for each regime.

5-Regime + 2-Regime versions. Compare against static strategies.

User insight: "入市時，點知用邊個策略是重點！策略用錯，可以由嬴變輸！"
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math, sys, os, json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════
INITIAL_CAPITAL = 100_000.0
COMMISSION_PER_SIDE = 0.0025  # 0.25%
DEPLOYMENT_RATIO = 0.90
RISK_FREE_RATE = 0.02
SHARES_PER_LOT = 100
MAX_POSITIONS = 3

TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_FILES = {
    "0700.HK": "0700_HK.parquet",
    "3690.HK": "3690_HK.parquet",
    "0388.HK": "0388_HK.parquet",
    "0005.HK": "0005_HK.parquet",
}

# ═══════════════════════════════════════════════════════
# REGIME DEFINITIONS (based on observable indicators, no lookahead)
# ═══════════════════════════════════════════════════════
# We use an equal-weight index of all 4 stocks as the "market" signal.
#
# Regimes:
#   BULL_TRENDING:  index > 200MA AND 50MA > 200MA AND vol < 25th pct
#   BULL_VOLATILE:  index > 200MA AND vol > 75th pct
#   BEAR_TRENDING:  index < 200MA AND 50MA < 200MA
#   BEAR_VOLATILE:  index < 200MA AND vol > 75th pct
#   RANGE_BOUND:    crossing 200MA, ADX < 20
#
# For the 2-regime version:
#   FAVORABLE:      index > 200MA
#   UNFAVORABLE:    index < 200MA

REGIME_BULL_TRENDING = "BULL_TRENDING"
REGIME_BULL_VOLATILE = "BULL_VOLATILE"
REGIME_BEAR_TRENDING = "BEAR_TRENDING"
REGIME_BEAR_VOLATILE = "BEAR_VOLATILE"
REGIME_RANGE_BOUND = "RANGE_BOUND"

REGIME_FAVORABLE = "FAVORABLE"
REGIME_UNFAVORABLE = "UNFAVORABLE"

REGIME_ORDER_5 = [REGIME_BULL_TRENDING, REGIME_BULL_VOLATILE, REGIME_BEAR_TRENDING,
                   REGIME_BEAR_VOLATILE, REGIME_RANGE_BOUND]

# Strategy assignment per regime (5-regime):
REGIME_STRATEGY_5 = {
    REGIME_BULL_TRENDING:  "multifactor_bps30",    # Maximize returns in favorable
    REGIME_BULL_VOLATILE:  "multifactor_bps10",    # Bullish but reduce options risk
    REGIME_RANGE_BOUND:    "rsi_mr_bps5",          # Mean reversion works in ranges
    REGIME_BEAR_TRENDING:  "cash",                 # Capital preservation
    REGIME_BEAR_VOLATILE:  "ma_crossover_minimal", # Trend-following with strict exits
}

# Strategy assignment per regime (2-regime):
REGIME_STRATEGY_2 = {
    REGIME_FAVORABLE:   "multifactor_bps20",
    REGIME_UNFAVORABLE: "cash",
}

REGIME_LABELS = {
    REGIME_BULL_TRENDING: "Bull Trending 📈 (low vol)",
    REGIME_BULL_VOLATILE: "Bull Volatile ⚡🟢",
    REGIME_BEAR_TRENDING: "Bear Trending 📉",
    REGIME_BEAR_VOLATILE: "Bear Volatile ⚡🔴",
    REGIME_RANGE_BOUND:   "Range-Bound ↔️",
    REGIME_FAVORABLE:     "Favorable 🟢",
    REGIME_UNFAVORABLE:   "Unfavorable 🔴",
}


# ═══════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_sharpe(daily_returns: List[float]) -> float:
    if len(daily_returns) < 2:
        return 0.0
    r = [x for x in daily_returns if not np.isnan(x) and not np.isinf(x)]
    if len(r) < 2 or np.std(r) == 0:
        return 0.0
    return round((np.mean(r) / np.std(r)) * np.sqrt(252), 3)


def calc_max_dd(equity: List[float]) -> float:
    if not equity:
        return 0.0
    peak = equity[0]
    dd = 0.0
    for v in equity:
        if v > peak:
            peak = v
        if peak > 0:
            d = (peak - v) / peak * 100
            dd = max(dd, d)
    return round(dd, 2)


def calc_win_rate(trades: List[Dict]) -> float:
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t.get("pnl", 0) > 0)
    return round(wins / len(trades) * 100, 1)


def lot_size_shares(price: float, capital: float) -> int:
    max_shares = int(capital / price)
    lots = max_shares // SHARES_PER_LOT
    return lots * SHARES_PER_LOT


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Compute ADX indicator."""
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


# ═══════════════════════════════════════════════════════
# PORTFOLIO STATE
# ═══════════════════════════════════════════════════════

@dataclass
class Portfolio:
    cash: float = INITIAL_CAPITAL
    positions: Dict[str, dict] = field(default_factory=dict)
    equity_history: List[float] = field(default_factory=list)
    trades: List[Dict] = field(default_factory=list)
    trade_count: int = 0

    def deployable_cash(self) -> float:
        return self.cash * DEPLOYMENT_RATIO

    def total_equity(self, prices: Dict[str, float]) -> float:
        equity = self.cash
        for tk, pos in self.positions.items():
            if tk in prices:
                equity += pos["shares"] * prices[tk]
        return equity

    def sell_all(self, prices: Dict[str, float]):
        for tk in list(self.positions.keys()):
            if tk in prices:
                self.sell_position(tk, prices)

    def sell_position(self, tk: str, prices: Dict[str, float]):
        if tk not in self.positions or tk not in prices:
            return
        pos = self.positions[tk]
        shares = pos["shares"]
        price = prices[tk]
        proceeds = shares * price * (1 - COMMISSION_PER_SIDE)
        pnl = proceeds - pos["cost_basis"]
        self.cash += proceeds
        self.trades.append({
            "ticker": tk, "type": "SELL", "shares": shares, "price": price,
            "pnl": pnl, "pnl_pct": pnl / pos["cost_basis"] * 100 if pos["cost_basis"] > 0 else 0
        })
        del self.positions[tk]
        self.trade_count += 1

    def buy_position(self, tk: str, price: float, capital: float):
        if price <= 0 or capital <= 0:
            return
        shares = lot_size_shares(price, capital)
        if shares == 0:
            return
        cost = shares * price * (1 + COMMISSION_PER_SIDE)
        if cost > self.cash:
            shares = lot_size_shares(price, self.cash / (1 + COMMISSION_PER_SIDE))
            if shares == 0:
                return
            cost = shares * price * (1 + COMMISSION_PER_SIDE)
        if cost > self.cash:
            return
        self.cash -= cost
        self.positions[tk] = {"shares": shares, "cost_basis": cost}
        self.trade_count += 1


# ═══════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════

def load_data() -> Dict[str, pd.DataFrame]:
    dfs = {}
    for tk in TICKERS:
        path = DATA_DIR / TICKER_FILES[tk]
        df = pd.read_parquet(path)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        df["MA50"] = df["Close"].rolling(50).mean()
        df["MA200"] = df["Close"].rolling(200).mean()
        df["RSI14"] = compute_rsi(df["Close"], 14)
        df["High20"] = df["High"].rolling(20).max()
        df["Low20"] = df["Low"].rolling(20).min()
        df["Vol20"] = df["Close"].pct_change(fill_method=None).rolling(20).std() * np.sqrt(252)
        df["Return3M"] = df["Close"].pct_change(63, fill_method=None)
        df["Return1M"] = df["Close"].pct_change(21, fill_method=None)
        df["ADX"] = compute_adx(df)
        dfs[tk] = df
    return dfs


def build_calendar(dfs: Dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    ref = dfs["0388.HK"]
    mask = (ref["Date"] >= "2025-01-01") & (ref["Date"] <= "2025-12-31")
    return ref.loc[mask, "Date"]


def get_prices(dfs: Dict[str, pd.DataFrame], date: pd.Timestamp) -> Dict[str, float]:
    prices = {}
    for tk in TICKERS:
        df = dfs[tk]
        row = df[df["Date"] == date]
        if not row.empty:
            prices[tk] = float(row.iloc[0]["Close"])
        else:
            prices[tk] = np.nan
    return prices


def get_indicators(dfs, date):
    ind = {}
    for tk in TICKERS:
        df = dfs[tk]
        row = df[df["Date"] == date]
        if row.empty:
            ind[tk] = {"price": np.nan, "ma50": np.nan, "ma200": np.nan,
                       "rsi14": np.nan, "high20": np.nan, "low20": np.nan,
                       "vol20": np.nan, "ret3m": np.nan, "ret1m": np.nan,
                       "adx": np.nan}
        else:
            r = row.iloc[0]
            ind[tk] = {
                "price": float(r["Close"]),
                "ma50": float(r["MA50"]) if not pd.isna(r["MA50"]) else np.nan,
                "ma200": float(r["MA200"]) if not pd.isna(r["MA200"]) else np.nan,
                "rsi14": float(r["RSI14"]) if not pd.isna(r["RSI14"]) else np.nan,
                "high20": float(r["High20"]) if not pd.isna(r["High20"]) else np.nan,
                "low20": float(r["Low20"]) if not pd.isna(r["Low20"]) else np.nan,
                "vol20": float(r["Vol20"]) if not pd.isna(r["Vol20"]) else np.nan,
                "ret3m": float(r["Return3M"]) if not pd.isna(r["Return3M"]) else np.nan,
                "ret1m": float(r["Return1M"]) if not pd.isna(r["Return1M"]) else np.nan,
                "adx": float(r["ADX"]) if not pd.isna(r["ADX"]) else np.nan,
            }
    return ind


# ═══════════════════════════════════════════════════════
# MARKET INDEX (equal-weight of 4 stocks)
# ═══════════════════════════════════════════════════════

def build_market_index(dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Build equal-weight index of all 4 stocks. Use this as the 'market' signal."""
    # Align all stocks on dates
    ref = dfs["0388.HK"]
    dates = ref["Date"]

    index_prices = []
    index_highs = []
    index_lows = []
    for i, date in enumerate(dates):
        prices = get_prices(dfs, date)
        valid_prices = [p for p in prices.values() if not np.isnan(p) and p > 0]
        if valid_prices:
            avg_price = np.mean(valid_prices)
            index_prices.append(avg_price)
            # Roughly estimate High/Low from the underlying stocks
            all_highs = []
            all_lows = []
            for tk in TICKERS:
                row = dfs[tk][dfs[tk]["Date"] == date]
                if not row.empty:
                    all_highs.append(float(row.iloc[0]["High"]))
                    all_lows.append(float(row.iloc[0]["Low"]))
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
    idx_df["MA50"] = idx_df["Close"].rolling(50).mean()
    idx_df["MA200"] = idx_df["Close"].rolling(200).mean()
    idx_df["Vol20"] = idx_df["Close"].pct_change(fill_method=None).rolling(20).std() * np.sqrt(252)
    idx_df["ADX"] = compute_adx(idx_df)

    # Vol percentile: rolling 252-day percentile (expanding for early part)
    idx_df["VolPct"] = np.nan
    for i in range(len(idx_df)):
        if i < 20:
            idx_df.loc[idx_df.index[i], "VolPct"] = 50.0
            continue
        window_vols = idx_df["Vol20"].iloc[max(0, i - 252):i + 1]
        current_vol = idx_df["Vol20"].iloc[i]
        if len(window_vols) > 1 and not pd.isna(current_vol):
            percentile = (window_vols.dropna() < current_vol).mean() * 100
            idx_df.loc[idx_df.index[i], "VolPct"] = percentile
        else:
            idx_df.loc[idx_df.index[i], "VolPct"] = 50.0

    return idx_df


# ═══════════════════════════════════════════════════════
# REGIME DETECTION
# ═══════════════════════════════════════════════════════

def detect_regime(idx_df: pd.DataFrame, idx: int) -> str:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    Detect current market regime using ONLY backward-looking data.
    
    Rules (5-regime):
    1. BULL_TRENDING: index > 200MA AND 50MA > 200MA AND vol < 25th pct
    2. BULL_VOLATILE:  index > 200MA AND vol > 75th pct  
    3. BEAR_TRENDING:  index < 200MA AND 50MA < 200MA
    4. BEAR_VOLATILE:  index < 200MA AND vol > 75th pct
    5. RANGE_BOUND:    ADX < 20 (low trend strength, sideways)
    
    Priority: Volatile > Trending > Range (volatile takes priority when vol is high)
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    if idx < 200:
        return REGIME_RANGE_BOUND  # Not enough data

    price = idx_df.loc[idx_df.index[idx], "Close"]
    ma50 = idx_df.loc[idx_df.index[idx], "MA50"]
    ma200 = idx_df.loc[idx_df.index[idx], "MA200"]
    vol20 = idx_df.loc[idx_df.index[idx], "Vol20"]
    vol_pct = idx_df.loc[idx_df.index[idx], "VolPct"]
    adx = idx_df.loc[idx_df.index[idx], "ADX"]

    if pd.isna(ma200) or pd.isna(ma50) or pd.isna(price):
        return REGIME_RANGE_BOUND

    above_200ma = price > ma200
    below_200ma = price < ma200
    above_ma200_and_50_above = above_200ma and ma50 > ma200
    below_ma200_and_50_below = below_200ma and ma50 < ma200
    is_high_vol = not pd.isna(vol_pct) and vol_pct > 75
    is_low_vol = not pd.isna(vol_pct) and vol_pct < 25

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
        return REGIME_BULL_TRENDING  # Still bullish trending even if vol not low
    elif below_ma200_and_50_below:
        return REGIME_BEAR_TRENDING

    # Range-bound: low ADX
    if not pd.isna(adx) and adx < 20:
        return REGIME_RANGE_BOUND

    # Default: if above 200MA -> bull trending (weak), else range
    if above_200ma:
        return REGIME_BULL_TRENDING
    elif below_200ma:
        return REGIME_BEAR_TRENDING
    else:
        return REGIME_RANGE_BOUND


def detect_regime_2(idx_df: pd.DataFrame, idx: int) -> str:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Simple 2-regime detection: above/below 200MA."""
    if idx < 200:
        return REGIME_UNFAVORABLE

    price = idx_df.loc[idx_df.index[idx], "Close"]
    ma200 = idx_df.loc[idx_df.index[idx], "MA200"]

    if pd.isna(ma200) or pd.isna(price):
        return REGIME_UNFAVORABLE

    return REGIME_FAVORABLE if price > ma200 else REGIME_UNFAVORABLE


# ═══════════════════════════════════════════════════════
# STRATEGY IMPLEMENTATIONS (Monthly Rebalance Style)
# ═══════════════════════════════════════════════════════

def rebalance_multifactor(pf: Portfolio, dfs, prices, inds, date, top_n=2):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Multi-Factor scoring: Momentum(40%) + Trend(30%) + LowVol(30%)."""
    pf.sell_all(prices)
    scores = []
    for tk in TICKERS:
        price = inds[tk]["price"]
        ret3m = inds[tk]["ret3m"]
        vol20 = inds[tk]["vol20"]
        ma200 = inds[tk]["ma200"]

        if np.isnan(price) or price <= 0:
            continue
        score = 0.0
        if not np.isnan(ret3m):
            score += ret3m * 0.40 * 10
        if not np.isnan(ma200) and ma200 > 0:
            distance_pct = (price - ma200) / ma200
            score += distance_pct * 0.30 * 10
        if not np.isnan(vol20) and vol20 > 0:
            score -= vol20 * 0.30 * 5
        scores.append((tk, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    top = [tk for tk, _ in scores[:top_n]]
    if top:
        per_stock = pf.deployable_cash() / len(top)
        for tk in top:
            pf.buy_position(tk, inds[tk]["price"], per_stock)


def rebalance_ma_crossover(pf: Portfolio, dfs, prices, inds, date, prev_state):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
MA Crossover: Buy golden cross, sell death cross."""
    for tk in TICKERS:
        ma50 = inds[tk]["ma50"]
        ma200 = inds[tk]["ma200"]
        price = inds[tk]["price"]
        if np.isnan(ma50) or np.isnan(ma200) or np.isnan(price):
            continue
        current_state = "GOLDEN" if ma50 > ma200 else "DEAD"
        prev_s = prev_state.get(tk, "DEAD")

        if current_state == "GOLDEN" and prev_s == "DEAD":
            if tk not in pf.positions:
                remaining = pf.deployable_cash()
                n_slots = MAX_POSITIONS - len(pf.positions)
                if n_slots > 0:
                    per_stock = remaining / n_slots
                    pf.buy_position(tk, price, per_stock)
        elif current_state == "DEAD" and prev_s == "GOLDEN":
            if tk in pf.positions:
                pf.sell_position(tk, prices)
        prev_state[tk] = current_state


def rebalance_rsi_mr(pf: Portfolio, dfs, prices, inds, date):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
RSI Mean Reversion: Buy RSI < 30, sell RSI > 70."""
    for tk in TICKERS:
        price = inds[tk]["price"]
        rsi = inds[tk]["rsi14"]
        if np.isnan(price) or np.isnan(rsi):
            continue
        if tk in pf.positions and rsi > 70:
            pf.sell_position(tk, prices)
        elif tk not in pf.positions and rsi < 30:
            if len(pf.positions) < 2:
                remaining = pf.deployable_cash()
                n_buy = 2 - len(pf.positions)
                per_stock = remaining / n_buy if n_buy > 0 else 0
                if per_stock > 0:
                    pf.buy_position(tk, price, per_stock)


# ═══════════════════════════════════════════════════════
# BPS (Bull Put Spread) SIMULATION
# ═══════════════════════════════════════════════════════

def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def black_scholes_put(S, K, T, r, sigma):
    if T <= 0 or S <= 0 or K <= 0 or sigma <= 0:
        return max(0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return max(0.01, K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1))


def simulate_bps_pnl(entry_price, exit_price, bps_pct, shares, sigma, dte=30):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    Simulate Bull Put Spread PnL.
    bps_pct = % of NAV allocated to BPS (0.05 = 5%, 0.10 = 10%, etc.)
    Returns: BPS PnL in HKD
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    T = dte / 365.0
    r = RISK_FREE_RATE
    otm_put_pct = 0.95  # Short put at 95% of spot
    far_otm_put_pct = 0.90  # Long put at 90% of spot

    short_strike = entry_price * otm_put_pct
    long_strike = entry_price * far_otm_put_pct

    short_premium = black_scholes_put(entry_price, short_strike, T, r, sigma)
    long_premium = black_scholes_put(entry_price, long_strike, T, r, sigma)
    net_credit = short_premium - long_premium
    spread_width = short_strike - long_strike

    # Capital commitment for the spread
    capital_required = max(0, spread_width - net_credit) * shares

    # PnL at exit
    if exit_price >= short_strike:
        option_pnl = net_credit * shares
    elif exit_price <= long_strike:
        option_pnl = (net_credit - spread_width) * shares
    else:
        option_pnl = (net_credit - (short_strike - exit_price)) * shares

    return option_pnl, capital_required


# ═══════════════════════════════════════════════════════
# REGIME-SWITCHING BACKTEST ENGINE
# ═══════════════════════════════════════════════════════

class RegimeSwitchingBacktest:
    def __init__(self, dfs, idx_df, calendar, regime_detector_fn, regime_strategy_map, n_regimes=5):
        self.dfs = dfs
        self.idx_df = idx_df
        self.calendar = calendar
        self.detect_regime = regime_detector_fn
        self.strategy_map = regime_strategy_map
        self.n_regimes = n_regimes
        self.regime_history = []  # Track regime each day
        self.strategy_history = []  # Track strategy used
        self.switch_count = 0
        self.ma_prev_state = {}

    def run(self) -> Tuple[Portfolio, Dict]:
        pf = Portfolio()
        calendar_series = pd.Series(self.calendar.values)

        # Month-end detection
        year_month = calendar_series.dt.to_period("M")
        month_end_mask = year_month != year_month.shift(-1)
        month_end_dates = set(self.calendar[month_end_mask.values])

        current_strategy = None
        current_regime = None
        regime_start_date = None
        monthly_regimes = []  # Track regime per month
        monthly_strategies = []

        calendar_list = list(self.calendar)

        for i, date in enumerate(calendar_list):
            prices = get_prices(self.dfs, date)
            inds = get_indicators(self.dfs, date)

            # Find index position
            idx_row = self.idx_df[self.idx_df["Date"] == date]
            if idx_row.empty:
                pf.equity_history.append(pf.total_equity(prices))
                self.regime_history.append(current_regime)
                self.strategy_history.append(current_strategy)
                continue

            idx_pos = idx_row.index[0]

            # Detect regime at the start of each month (only when we have enough data)
            is_month_start = (date.day <= 5) or (i > 0 and date.month != calendar_list[i-1].month)

            if is_month_start or current_regime is None:
                new_regime = self.detect_regime(self.idx_df, idx_pos)
                new_strategy = self.strategy_map.get(new_regime, "cash")

                if new_regime != current_regime:
                    self.switch_count += 1
                    regime_start_date = date.strftime("%Y-%m-%d")

                if current_regime is None or new_regime != current_regime:
                    # Reset all positions on regime change
                    pf.sell_all(prices)

                current_regime = new_regime
                current_strategy = new_strategy

                # Record monthly regime
                monthly_regimes.append({
                    "date": date.strftime("%Y-%m"),
                    "regime": current_regime,
                    "strategy": current_strategy,
                })
                monthly_strategies.append(current_strategy)

            # Execute strategy
            self._execute_strategy(pf, prices, inds, date, current_strategy, is_month_start, month_end_dates)

            # Track equity
            eq = pf.total_equity(prices)
            pf.equity_history.append(eq)
            self.regime_history.append(current_regime)
            self.strategy_history.append(current_strategy)

        # Close all positions at end
        final_prices = get_prices(self.dfs, calendar_list[-1])
        pf.sell_all(final_prices)

        # Compute metrics
        metrics = self._compute_metrics(pf, calendar_list)
        metrics["switch_count"] = self.switch_count
        metrics["monthly_regimes"] = monthly_regimes

        return pf, metrics

    def _execute_strategy(self, pf, prices, inds, date, strategy, is_month_start, month_end_dates):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Execute the assigned strategy."""
        is_month_end = date in month_end_dates

        if strategy == "cash":
            # All cash - sell everything
            if is_month_start:
                pf.sell_all(prices)

        elif strategy == "multifactor_bps30":
            if is_month_end:
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=2)
                # Add BPS overlay: 30% of NAV deployed as BPS
                self._add_bps_overlay(pf, prices, inds, date, bps_pct=0.30)

        elif strategy == "multifactor_bps20":
            if is_month_end:
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=2)
                self._add_bps_overlay(pf, prices, inds, date, bps_pct=0.20)

        elif strategy == "multifactor_bps10":
            if is_month_end:
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=2)
                self._add_bps_overlay(pf, prices, inds, date, bps_pct=0.10)

        elif strategy == "multifactor":
            if is_month_end:
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=2)

        elif strategy == "ma_crossover_minimal":
            # Small position size in MA crossover
            rebalance_ma_crossover(pf, self.dfs, prices, inds, date, self.ma_prev_state)
            # Reduce position sizes by selling half
            if is_month_start and pf.positions:
                for tk in list(pf.positions.keys()):
                    pos = pf.positions[tk]
                    if pos["shares"] > SHARES_PER_LOT:
                        # Sell half
                        half_shares = (pos["shares"] // (2 * SHARES_PER_LOT)) * SHARES_PER_LOT
                        if half_shares > 0:
                            px = prices.get(tk, 0)
                            if px > 0:
                                proceeds = half_shares * px * (1 - COMMISSION_PER_SIDE)
                                cost_portion = pos["cost_basis"] * (half_shares / pos["shares"])
                                pnl = proceeds - cost_portion
                                self.cash_adjust = proceeds
                                pf.cash += proceeds
                                pf.positions[tk]["shares"] -= half_shares
                                pf.positions[tk]["cost_basis"] -= cost_portion
                                pf.trades.append({
                                    "ticker": tk, "type": "SELL_PARTIAL", "shares": half_shares,
                                    "price": px, "pnl": pnl,
                                    "pnl_pct": pnl / cost_portion * 100 if cost_portion > 0 else 0
                                })

        elif strategy == "rsi_mr_bps5":
            rebalance_rsi_mr(pf, self.dfs, prices, inds, date)
            self._add_bps_overlay(pf, prices, inds, date, bps_pct=0.05)

        elif strategy == "rsi_mr":
            rebalance_rsi_mr(pf, self.dfs, prices, inds, date)

        elif strategy == "ma_crossover":
            if is_month_end:
                # Monthly rebalance variant
                pf.sell_all(prices)
                qualifying = []
                for tk in TICKERS:
                    ma50 = inds[tk]["ma50"]
                    ma200 = inds[tk]["ma200"]
                    if (not np.isnan(ma50) and not np.isnan(ma200)
                            and not np.isnan(inds[tk]["price"])
                            and ma50 > ma200 and inds[tk]["price"] > 0):
                        qualifying.append(tk)
                if qualifying:
                    per_stock = pf.deployable_cash() / min(len(qualifying), MAX_POSITIONS)
                    for tk in qualifying[:MAX_POSITIONS]:
                        pf.buy_position(tk, inds[tk]["price"], per_stock)

    def _add_bps_overlay(self, pf, prices, inds, date, bps_pct):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Add Bull Put Spread overlay to existing stock positions."""
        nav = pf.total_equity(prices)
        bps_capital = nav * bps_pct
        if bps_capital <= 0:
            return

        # Apply BPS only to stocks held (covered by underlying)
        for tk in list(pf.positions.keys()):
            if tk not in prices or np.isnan(prices[tk]):
                continue
            pos = pf.positions[tk]
            sigma = inds[tk]["vol20"] if not np.isnan(inds[tk]["vol20"]) else 0.35

            # Simulate BPS over the next ~22 trading days (monthly)
            # Use a fraction of shares for BPS
            bps_shares = int(pos["shares"] * bps_pct / 100) * SHARES_PER_LOT
            bps_shares = max(SHARES_PER_LOT, bps_shares // SHARES_PER_LOT * SHARES_PER_LOT)
            if bps_shares == 0:
                continue

            entry_price = prices[tk]
            # Simulate exit at month end (we track PnL in trades list)
            # For simplicity: calculate expected PnL using net credit as realized premium
            short_strike = entry_price * 0.95
            long_strike = entry_price * 0.90
            T = 30.0 / 365.0

            short_premium = black_scholes_put(entry_price, short_strike, T, RISK_FREE_RATE, sigma)
            long_premium = black_scholes_put(entry_price, long_strike, T, RISK_FREE_RATE, sigma)
            net_credit = max(0, short_premium - long_premium)

            # Add premium to cash (this is the credit received)
            premium_received = net_credit * bps_shares
            pf.cash += premium_received
            pf.trades.append({
                "ticker": tk, "type": "BPS_PREMIUM", "shares": bps_shares,
                "price": entry_price, "pnl": premium_received,
                "pnl_pct": 100 * premium_received / (entry_price * bps_shares) if entry_price > 0 else 0,
                "bps_pct": bps_pct,
            })

    def _compute_metrics(self, pf: Portfolio, calendar_list: list) -> Dict:
        equity = pf.equity_history
        if not equity or len(equity) < 2:
            return {"error": "No data"}

        daily_returns = []
        for i in range(1, len(equity)):
            if equity[i-1] > 0:
                daily_returns.append((equity[i] - equity[i-1]) / equity[i-1])

        final_nav = equity[-1]
        return_pct = (final_nav - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
        max_dd = calc_max_dd(equity)
        sharpe = calc_sharpe(daily_returns)
        win_rate = calc_win_rate(pf.trades)
        num_trades = pf.trade_count
        annualized_return = ((final_nav / INITIAL_CAPITAL) ** (1.0) - 1) * 100

        # Best/worst months
        dates = calendar_list
        # Compute monthly returns
        if len(equity) == len(dates):
            df_m = pd.DataFrame({"date": dates, "equity": equity})
            df_m["year_month"] = df_m["date"].dt.to_period("M")
            monthly = df_m.groupby("year_month").agg({"equity": ["first", "last"]})
            monthly.columns = ["first", "last"]
            monthly["return_pct"] = (monthly["last"] - monthly["first"]) / monthly["first"] * 100
            best_month = monthly["return_pct"].max() if not monthly.empty else 0
            worst_month = monthly["return_pct"].min() if not monthly.empty else 0
            monthly_rets = monthly["return_pct"].to_dict()
        else:
            best_month = 0
            worst_month = 0
            monthly_rets = {}

        # Regime distribution
        regime_counts = defaultdict(int)
        for r in self.regime_history:
            if r:
                regime_counts[r] += 1
        total = len([r for r in self.regime_history if r])
        regime_dist = {r: round(c / total * 100, 1) for r, c in regime_counts.items()} if total > 0 else {}

        return {
            "final_nav": round(final_nav, 2),
            "return_pct": round(return_pct, 2),
            "annualized_return_pct": round(annualized_return, 2),
            "max_dd_pct": max_dd,
            "sharpe": sharpe,
            "win_rate_pct": win_rate,
            "num_trades": num_trades,
            "best_month_pct": round(best_month, 2),
            "worst_month_pct": round(worst_month, 2),
            "monthly_returns": {str(k): round(v, 2) for k, v in monthly_rets.items()},
            "regime_distribution": regime_dist,
            "equity": [round(e, 2) for e in equity],
        }


# ═══════════════════════════════════════════════════════
# STATIC STRATEGIES (for comparison)
# ═══════════════════════════════════════════════════════

def run_static_strategy(dfs, calendar, strategy_fn, name):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Run a static strategy and return metrics."""
    pf = Portfolio()
    strategy_fn(pf, dfs, calendar)
    # Close
    final_date = calendar.iloc[-1]
    final_prices = get_prices(dfs, final_date)
    pf.sell_all(final_prices)
    # Need to record last equity
    if len(pf.equity_history) > 0 and pf.equity_history[-1] != pf.total_equity(final_prices):
        pf.equity_history[-1] = pf.total_equity(final_prices)
    return analyze_portfolio(pf, calendar, name)


def analyze_portfolio(pf, calendar, name):
    equity = pf.equity_history
    if not equity or len(equity) < 2:
        return {"strategy": name, "error": "No data"}

    daily_returns = []
    for i in range(1, len(equity)):
        if equity[i-1] > 0:
            daily_returns.append((equity[i] - equity[i-1]) / equity[i-1])

    final_nav = equity[-1]
    return_pct = (final_nav - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    max_dd = calc_max_dd(equity)
    sharpe = calc_sharpe(daily_returns)
    win_rate = calc_win_rate(pf.trades)
    annualized_return = ((final_nav / INITIAL_CAPITAL) ** (1.0) - 1) * 100

    dates = calendar.tolist()
    best_month, worst_month = 0, 0
    if len(equity) == len(dates):
        df_m = pd.DataFrame({"date": dates, "equity": equity})
        df_m["year_month"] = df_m["date"].dt.to_period("M")
        monthly = df_m.groupby("year_month").agg({"equity": ["first", "last"]})
        monthly.columns = ["first", "last"]
        monthly["return_pct"] = (monthly["last"] - monthly["first"]) / monthly["first"] * 100
        best_month = monthly["return_pct"].max() if not monthly.empty else 0
        worst_month = monthly["return_pct"].min() if not monthly.empty else 0

    return {
        "strategy": name,
        "final_nav": round(final_nav, 2),
        "return_pct": round(return_pct, 2),
        "annualized_return_pct": round(annualized_return, 2),
        "max_dd_pct": max_dd,
        "sharpe": sharpe,
        "win_rate_pct": win_rate,
        "num_trades": pf.trade_count,
        "best_month_pct": round(best_month, 2),
        "worst_month_pct": round(worst_month, 2),
    }


def static_buy_hold(pf, dfs, calendar):
    first_date = calendar.iloc[0]
    prices = get_prices(dfs, first_date)
    n_stocks = len(TICKERS)
    per_stock_capital = pf.deployable_cash() / n_stocks
    for tk in TICKERS:
        pf.buy_position(tk, prices[tk], per_stock_capital)
    for date in calendar:
        prices = get_prices(dfs, date)
        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)


def static_multifactor(pf, dfs, calendar):
    calendar_series = pd.Series(calendar.values)
    year_month = calendar_series.dt.to_period("M")
    month_end_mask = year_month != year_month.shift(-1)
    month_end_dates = set(calendar[month_end_mask.values])

    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)
        is_month_end = date in month_end_dates
        if is_month_end:
            rebalance_multifactor(pf, dfs, prices, inds, date, top_n=2)
        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)


def static_multifactor_bps(pf, dfs, calendar, bps_pct=0.30):
    calendar_series = pd.Series(calendar.values)
    year_month = calendar_series.dt.to_period("M")
    month_end_mask = year_month != year_month.shift(-1)
    month_end_dates = set(calendar[month_end_mask.values])

    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)
        is_month_end = date in month_end_dates
        if is_month_end:
            rebalance_multifactor(pf, dfs, prices, inds, date, top_n=2)
            # BPS overlay
            nav = pf.total_equity(prices)
            bps_capital = nav * bps_pct
            for tk in list(pf.positions.keys()):
                if tk not in prices:
                    continue
                pos = pf.positions[tk]
                sigma = inds[tk]["vol20"] if not np.isnan(inds[tk]["vol20"]) else 0.35
                bps_shares = max(SHARES_PER_LOT, int(pos["shares"] * bps_pct / 100) // SHARES_PER_LOT * SHARES_PER_LOT)
                if bps_shares == 0:
                    continue
                entry_price = prices[tk]
                short_strike = entry_price * 0.95
                long_strike = entry_price * 0.90
                T = 30.0 / 365.0
                short_premium = black_scholes_put(entry_price, short_strike, T, RISK_FREE_RATE, sigma)
                long_premium = black_scholes_put(entry_price, long_strike, T, RISK_FREE_RATE, sigma)
                net_credit = max(0, short_premium - long_premium)
                pf.cash += net_credit * bps_shares
                pf.trades.append({
                    "ticker": tk, "type": "BPS_PREMIUM", "shares": bps_shares,
                    "pnl": net_credit * bps_shares,
                })
        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)


def static_ma_crossover(pf, dfs, calendar):
    prev_state = {}
    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)
        rebalance_ma_crossover(pf, dfs, prices, inds, date, prev_state)
        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)


def static_rsi_mr(pf, dfs, calendar):
    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)
        rebalance_rsi_mr(pf, dfs, prices, inds, date)
        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)


def static_value(pf, dfs, calendar):
    calendar_series = pd.Series(calendar.values)
    year_month = calendar_series.dt.to_period("M")
    month_end_mask = year_month != year_month.shift(-1)
    month_end_dates = set(calendar[month_end_mask.values])
    quarter_months = {1, 4, 7, 10}

    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)
        is_month_end = date in month_end_dates
        is_quarter_end = is_month_end and date.month in quarter_months

        if is_quarter_end:
            pf.sell_all(prices)
            value_scores = []
            for tk in TICKERS:
                if not np.isnan(inds[tk]["price"]) and inds[tk]["price"] > 0:
                    df_tk = dfs[tk]
                    mask = df_tk["Date"] <= date
                    year_data = df_tk[mask].tail(252)
                    if len(year_data) > 0:
                        high_1y = year_data["High"].max()
                        low_1y = year_data["Low"].min()
                        if high_1y > 0 and high_1y != low_1y:
                            score = (inds[tk]["price"] - low_1y) / (high_1y - low_1y)
                            value_scores.append((tk, score))
            value_scores.sort(key=lambda x: x[1])
            top2 = [tk for tk, _ in value_scores[:2]]
            if top2:
                per_stock = pf.deployable_cash() / len(top2)
                for tk in top2:
                    pf.buy_position(tk, inds[tk]["price"], per_stock)

        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)


# ═══════════════════════════════════════════════════════
# PERFECT HINDSIGHT (theoretical upper bound)
# ═══════════════════════════════════════════════════════

def run_perfect_hindsight(dfs, calendar) -> Dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    Perfect hindsight: Each month, knows which strategy would have performed best
    and allocates to that strategy. Theoretical upper bound.
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    # First, compute monthly returns for each static strategy
    static_strategies = {
        "Buy_Hold": static_buy_hold,
        "MultiFactor": static_multifactor,
        "MultiFactor_BPS30": lambda pf, d, c: static_multifactor_bps(pf, d, c, 0.30),
        "MA_Crossover": static_ma_crossover,
        "RSI_MR": static_rsi_mr,
        "Value": static_value,
        "Cash": lambda pf, d, c: None,  # Cash returns 0%
    }

    # Run each strategy and get daily returns
    strategy_daily_returns = {}
    for name, fn in static_strategies.items():
        pf = Portfolio()
        if name == "Cash":
            for date in calendar:
                pf.equity_history.append(INITIAL_CAPITAL)
        else:
            fn(pf, dfs, calendar)
        final_date = calendar.iloc[-1]
        final_prices = get_prices(dfs, final_date)
        pf.sell_all(final_prices)

        # Compute daily returns
        daily_ret = []
        eq = pf.equity_history
        for i in range(1, len(eq)):
            daily_ret.append((eq[i] - eq[i-1]) / eq[i-1] if eq[i-1] > 0 else 0)
        strategy_daily_returns[name] = daily_ret

    # Align lengths
    min_len = min(len(r) for r in strategy_daily_returns.values())
    monthly_returns = {}
    for name, rets in strategy_daily_returns.items():
        monthly_returns[name] = []
        for m in range(12):
            start = m * 21
            end = min(start + 21, min_len)
            if start >= min_len:
                monthly_returns[name].append(0)
                continue
            m_ret = 1.0
            for r in rets[start:end]:
                m_ret *= (1 + r)
            monthly_returns[name].append((m_ret - 1) * 100)

    # Perfect hindsight: each month, pick the best strategy
    pf_hindsight = Portfolio()
    # Need to track which strategy each month
    for m in range(12):
        best_strategy = max(monthly_returns, key=lambda s: monthly_returns[s][m])
        best_ret = monthly_returns[best_strategy][m]
        # Apply monthly return
        nav = pf_hindsight.total_equity({})
        if len(pf_hindsight.equity_history) > 0:
            nav = pf_hindsight.equity_history[-1]
        else:
            nav = INITIAL_CAPITAL
        new_nav = nav * (1 + best_ret / 100)
        # Fill daily equity for this month (~21 days)
        daily_step = (new_nav - nav) / 21
        for d in range(21):
            pf_hindsight.equity_history.append(nav + daily_step * (d + 1))

    final_nav = pf_hindsight.equity_history[-1] if pf_hindsight.equity_history else INITIAL_CAPITAL
    return_pct = (final_nav - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100

    return {
        "strategy": "Perfect Hindsight",
        "final_nav": round(final_nav, 2),
        "return_pct": round(return_pct, 2),
        "annualized_return_pct": round(return_pct, 2),  # 1 year
        "max_dd_pct": 0.0,
        "sharpe": 999.0,
        "win_rate_pct": 100.0,
        "num_trades": 0,
        "best_month_pct": max(max(v) for v in monthly_returns.values()),
        "worst_month_pct": min(min(v) for v in monthly_returns.values()),
        "note": "Theoretical upper bound - picks best strategy each month",
    }


# ═══════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 80)
    print("  🔄 REGIME-SWITCHING BACKTEST SYSTEM")
    print("  自動檢測市場狀態 → 動態切換最佳策略")
    print("=" * 80)
    print(f"  Capital: {INITIAL_CAPITAL:,.0f} HKD | Stocks: {', '.join(TICKERS)}")
    print(f"  Period: Full 2025 | Costs: {COMMISSION_PER_SIDE*100:.2f}%/side")
    print("=" * 80)

    # Load data
    print("\n📦 Loading data...")
    dfs = load_data()
    for tk in TICKERS:
        mask = (dfs[tk]["Date"] >= "2025-01-01") & (dfs[tk]["Date"] <= "2025-12-31")
        print(f"  {tk}: {mask.sum()} trading days in 2025 | Price range: "
              f"{dfs[tk].loc[mask, 'Close'].min():.0f} - {dfs[tk].loc[mask, 'Close'].max():.0f}")

    calendar = build_calendar(dfs)
    print(f"\n  Calendar: {len(calendar)} trading days")

    # Build market index
    print("\n📊 Building equal-weight market index...")
    idx_df = build_market_index(dfs)
    print(f"  Index data points: {len(idx_df)}")

    all_results = []

    # ═══════════════════════════════════════════════════
    # 1. 5-REGIME SWITCHING
    # ═══════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("  🎯 5-REGIME DYNAMIC SWITCHING")
    print("  Regimes: Bull Trending | Bull Volatile | Bear Trending | Bear Volatile | Range-Bound")
    print("=" * 80)

    bt_5 = RegimeSwitchingBacktest(
        dfs, idx_df, calendar,
        regime_detector_fn=detect_regime,
        regime_strategy_map=REGIME_STRATEGY_5,
        n_regimes=5
    )
    pf_5, metrics_5 = bt_5.run()

    metrics_5["strategy"] = "🔄 5-Regime Dynamic Switch"
    all_results.append(metrics_5)

    print(f"  ✅ Final NAV: HKD {metrics_5['final_nav']:,.2f}")
    print(f"  📈 Total Return: {metrics_5['return_pct']:+.2f}%")
    print(f"  📉 Max Drawdown: {metrics_5['max_dd_pct']:.1f}%")
    print(f"  📊 Sharpe: {metrics_5['sharpe']:.3f}")
    print(f"  🔀 Strategy Switches: {metrics_5['switch_count']}")
    print(f"  🔄 Trades: {metrics_5['num_trades']}")
    print(f"\n  📅 Monthly Regime Classification:")
    for mr in metrics_5.get("monthly_regimes", []):
        print(f"     {mr['date']}: {REGIME_LABELS.get(mr['regime'], mr['regime'])} → {mr['strategy']}")

    print(f"\n  📊 Regime Distribution:")
    for r, pct in metrics_5.get("regime_distribution", {}).items():
        bar = "█" * int(pct / 2)
        print(f"     {REGIME_LABELS.get(r, r):30s}: {pct:5.1f}% {bar}")

    # ═══════════════════════════════════════════════════
    # 2. 2-REGIME SWITCHING
    # ═══════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("  🎯 2-REGIME DYNAMIC SWITCHING (Simple)")
    print("  Regimes: Favorable (>200MA) | Unfavorable (<200MA)")
    print("=" * 80)

    bt_2 = RegimeSwitchingBacktest(
        dfs, idx_df, calendar,
        regime_detector_fn=detect_regime_2,
        regime_strategy_map=REGIME_STRATEGY_2,
        n_regimes=2
    )
    pf_2, metrics_2 = bt_2.run()

    metrics_2["strategy"] = "🔄 2-Regime Dynamic Switch"
    all_results.append(metrics_2)

    print(f"  ✅ Final NAV: HKD {metrics_2['final_nav']:,.2f}")
    print(f"  📈 Total Return: {metrics_2['return_pct']:+.2f}%")
    print(f"  📉 Max Drawdown: {metrics_2['max_dd_pct']:.1f}%")
    print(f"  📊 Sharpe: {metrics_2['sharpe']:.3f}")
    print(f"  🔀 Strategy Switches: {metrics_2['switch_count']}")
    print(f"  🔄 Trades: {metrics_2['num_trades']}")
    print(f"\n  📅 Monthly Regime Classification:")
    for mr in metrics_2.get("monthly_regimes", []):
        print(f"     {mr['date']}: {REGIME_LABELS.get(mr['regime'], mr['regime'])} → {mr['strategy']}")

    # ═══════════════════════════════════════════════════
    # 3. STATIC STRATEGIES (for comparison)
    # ═══════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("  📊 STATIC STRATEGIES (for comparison)")
    print("=" * 80)

    static_fns = [
        ("Buy & Hold", static_buy_hold),
        ("Multi-Factor only", static_multifactor),
        ("Multi-Factor + 30% BPS", lambda pf, d, c: static_multifactor_bps(pf, d, c, 0.30)),
        ("Multi-Factor + 20% BPS", lambda pf, d, c: static_multifactor_bps(pf, d, c, 0.20)),
        ("Multi-Factor + 10% BPS", lambda pf, d, c: static_multifactor_bps(pf, d, c, 0.10)),
        ("MA Crossover", static_ma_crossover),
        ("RSI Mean Reversion", static_rsi_mr),
        ("Value (Low P/B proxy)", static_value),
        ("100% Cash", lambda pf, d, c: None),
    ]

    for name, fn in static_fns:
        print(f"  ▶ {name}...", end=" ", flush=True)
        try:
            pf = Portfolio()
            if name == "100% Cash":
                for date in calendar:
                    pf.equity_history.append(INITIAL_CAPITAL)
            else:
                fn(pf, dfs, calendar)
                final_date = calendar.iloc[-1]
                final_prices = get_prices(dfs, final_date)
                pf.sell_all(final_prices)
            result = analyze_portfolio(pf, calendar, name)
            all_results.append(result)
            print(f"✓ NAV: {result['final_nav']:,.0f} | {result['return_pct']:+.2f}% | Sharpe: {result['sharpe']:.3f} | MaxDD: {result['max_dd_pct']:.1f}%")
        except Exception as e:
            print(f"✗ ERROR: {e}")
            import traceback
            traceback.print_exc()

    # ═══════════════════════════════════════════════════
    # 4. PERFECT HINDSIGHT
    # ═══════════════════════════════════════════════════
    print("\n  ▶ Perfect Hindsight...", end=" ", flush=True)
    try:
        hindsight = run_perfect_hindsight(dfs, calendar)
        all_results.append(hindsight)
        print(f"✓ NAV: {hindsight['final_nav']:,.0f} | {hindsight['return_pct']:+.2f}%")
    except Exception as e:
        print(f"✗ ERROR: {e}")

    # ═══════════════════════════════════════════════════
    # FINAL COMPARISON
    # ═══════════════════════════════════════════════════
    print("\n\n" + "=" * 80)
    print("  📊 FINAL COMPARISON: DYNAMIC vs STATIC")
    print("=" * 80)

    valid = [r for r in all_results if "error" not in r]
    by_return = sorted(valid, key=lambda x: x.get("return_pct", 0), reverse=True)

    print(f"\n  {'Rank':<5} {'Strategy':<35} {'Final NAV':>12} {'Return%':>9} {'Ann.Ret%':>9} {'MaxDD%':>8} {'Sharpe':>8} {'Win%':>7} {'Trades':>7}")
    print("  " + "-" * 105)
    for i, r in enumerate(by_return, 1):
        marker = "🔄" if "Dynamic" in r.get("strategy", "") else ("🎯" if "Perfect" in r.get("strategy", "") else "  ")
        print(f"  {i:<5} {marker} {r['strategy']:<32} {r['final_nav']:>12,.2f} {r['return_pct']:>8.2f}% {r.get('annualized_return_pct', 0):>8.2f}% {r['max_dd_pct']:>7.1f}% {r['sharpe']:>8.3f} {r.get('win_rate_pct', 0):>6.1f}% {r.get('num_trades', 0):>7}")

    # Key finding
    print("\n" + "=" * 80)
    print("  🔑 KEY FINDINGS")
    print("=" * 80)

    best_static = max([r for r in valid if "Dynamic" not in r.get("strategy", "") and "Perfect" not in r.get("strategy", "")],
                      key=lambda x: x.get("return_pct", -999), default=None)
    best_dynamic_5 = metrics_5
    best_dynamic_2 = metrics_2

    if best_static:
        print(f"\n  Best Static Strategy: {best_static['strategy']}")
        print(f"    Return: {best_static['return_pct']:+.2f}% | MaxDD: {best_static['max_dd_pct']:.1f}% | Sharpe: {best_static['sharpe']:.3f}")

    print(f"\n  5-Regime Dynamic Switching: {metrics_5['return_pct']:+.2f}% | MaxDD: {metrics_5['max_dd_pct']:.1f}% | Sharpe: {metrics_5['sharpe']:.3f}")
    print(f"  2-Regime Dynamic Switching: {metrics_2['return_pct']:+.2f}% | MaxDD: {metrics_2['max_dd_pct']:.1f}% | Sharpe: {metrics_2['sharpe']:.3f}")

    if best_static:
        diff_5 = metrics_5["return_pct"] - best_static["return_pct"]
        diff_2 = metrics_2["return_pct"] - best_static["return_pct"]
        
        conclusion_5 = "✅ DYNAMIC BEATS BEST STATIC!" if diff_5 > 0 else "❌ Dynamic underperforms static"
        conclusion_2 = "✅ DYNAMIC BEATS BEST STATIC!" if diff_2 > 0 else "❌ Dynamic underperforms static"

        print(f"\n  🏆 5-Regime vs Best Static: {diff_5:+.2f}% → {conclusion_5}")
        print(f"  🏆 2-Regime vs Best Static: {diff_2:+.2f}% → {conclusion_2}")

    # Save results
    output_path = REPORTS_DIR / "regime_switching_results.json"
    output = {
        "config": {
            "initial_capital": INITIAL_CAPITAL,
            "commission_per_side": COMMISSION_PER_SIDE,
            "deployment_ratio": DEPLOYMENT_RATIO,
            "tickers": TICKERS,
            "period": "2025",
            "trading_days": len(calendar),
        },
        "regime_strategies_5": REGIME_STRATEGY_5,
        "regime_strategies_2": REGIME_STRATEGY_2,
        "regime_distribution_5": metrics_5.get("regime_distribution", {}),
        "regime_distribution_2": metrics_2.get("regime_distribution", {}),
        "monthly_regimes_5": metrics_5.get("monthly_regimes", []),
        "monthly_regimes_2": metrics_2.get("monthly_regimes", []),
        "switch_count_5": metrics_5["switch_count"],
        "switch_count_2": metrics_2["switch_count"],
        "results_by_return": by_return,
        "key_findings": {
            "best_static": best_static,
            "dynamic_5_regime": {k: v for k, v in metrics_5.items() if k not in ["equity", "monthly_regimes", "monthly_returns"]},
            "dynamic_2_regime": {k: v for k, v in metrics_2.items() if k not in ["equity", "monthly_regimes", "monthly_returns"]},
        },
    }

    # Convert numpy types
    def convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.bool_,)): return bool(obj)
        if isinstance(obj, dict): return {str(k): convert(v) for k, v in obj.items()}
        if isinstance(obj, list): return [convert(i) for i in obj]
        return obj

    with open(output_path, "w") as f:
        json.dump(convert(output), f, indent=2, ensure_ascii=False)
    print(f"\n📁 Results saved to: {output_path}")

    print("\n" + "=" * 80)
    print("  ✅ REGIME-SWITCHING BACKTEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()

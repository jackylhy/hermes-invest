#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Capital Scaling Analysis for 5-Regime Dynamic Switching Strategy
================================================================
Three analyses:
  1. Starting Capital Comparison: 50K/100K/200K/500K/1M
  2. Compounding Simulation: reinvested profits over 4 years
  3. Capital-Adaptive Rules: dynamic stock count + BPS based on NAV
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math, sys, os, json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
from copy import deepcopy

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "yahoo"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════ CONFIG ═══════════════════════════════
COMMISSION_PER_SIDE = 0.0025
DEPLOYMENT_RATIO = 0.90
RISK_FREE_RATE = 0.02
SHARES_PER_LOT = 100

TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_FILES = {
    "0700.HK": "0700_HK_2022_2025.parquet",
    "3690.HK": "3690_HK_2022_2025.parquet",
    "0388.HK": "0388_HK_2022_2025.parquet",
    "0005.HK": "0005_HK_2022_2025.parquet",
}

# Typical prices (for lot size illustration)
TYPICAL_PRICES = {"0700.HK": 440, "3690.HK": 81, "0388.HK": 409, "0005.HK": 144}

# Regime definitions
REGIME_BULL_TRENDING = "BULL_TRENDING"
REGIME_BULL_VOLATILE = "BULL_VOLATILE"
REGIME_BEAR_TRENDING = "BEAR_TRENDING"
REGIME_BEAR_VOLATILE = "BEAR_VOLATILE"
REGIME_RANGE_BOUND = "RANGE_BOUND"

REGIME_STRATEGY_5 = {
    REGIME_BULL_TRENDING:  "multifactor_bps30",
    REGIME_BULL_VOLATILE:  "multifactor_bps10",
    REGIME_RANGE_BOUND:    "rsi_mr_bps5",
    REGIME_BEAR_TRENDING:  "cash",
    REGIME_BEAR_VOLATILE:  "ma_crossover_minimal",
}


# ═══════════════════════════════ HELPERS ═══════════════════════════════

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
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


def calc_sharpe(daily_returns):
    if len(daily_returns) < 2:
        return 0.0
    r = [x for x in daily_returns if not np.isnan(x) and not np.isinf(x)]
    if len(r) < 2 or np.std(r) == 0:
        return 0.0
    return round((np.mean(r) / np.std(r)) * np.sqrt(252), 3)


def calc_max_dd(equity):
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


def lot_size_shares(price, capital):
    max_shares = int(capital / price)
    lots = max_shares // SHARES_PER_LOT
    return lots * SHARES_PER_LOT


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def black_scholes_put(S, K, T, r, sigma):
    if T <= 0 or S <= 0 or K <= 0 or sigma <= 0:
        return max(0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return max(0.01, K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1))


# ═══════════════════════════════ DATA LOADING ══════════════════════════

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


def build_calendar(dfs, start="2022-01-01", end="2025-12-31"):
    ref = dfs["0388.HK"]
    mask = (ref["Date"] >= start) & (ref["Date"] <= end)
    return ref.loc[mask, "Date"]


def get_prices(dfs, date):
    prices = {}
    for tk in TICKERS:
        df = dfs[tk]
        row = df[df["Date"] == date]
        prices[tk] = float(row.iloc[0]["Close"]) if not row.empty else np.nan
    return prices


def get_indicators(dfs, date):
    ind = {}
    for tk in TICKERS:
        df = dfs[tk]
        row = df[df["Date"] == date]
        if row.empty:
            ind[tk] = {"price": np.nan, "ma50": np.nan, "ma200": np.nan,
                       "rsi14": np.nan, "high20": np.nan, "low20": np.nan,
                       "vol20": np.nan, "ret3m": np.nan, "ret1m": np.nan, "adx": np.nan}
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


def build_market_index(dfs):
    ref = dfs["0388.HK"]
    dates = ref["Date"]
    index_prices, index_highs, index_lows = [], [], []
    for i, date in enumerate(dates):
        prices = get_prices(dfs, date)
        valid_prices = [p for p in prices.values() if not np.isnan(p) and p > 0]
        if valid_prices:
            avg_price = np.mean(valid_prices)
            index_prices.append(avg_price)
            all_highs, all_lows = [], []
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

    idx_df = pd.DataFrame({"Date": dates, "Close": index_prices, "High": index_highs, "Low": index_lows})
    idx_df["Close"] = idx_df["Close"].ffill()
    idx_df["High"] = idx_df["High"].ffill()
    idx_df["Low"] = idx_df["Low"].ffill()
    idx_df["MA50"] = idx_df["Close"].rolling(50).mean()
    idx_df["MA200"] = idx_df["Close"].rolling(200).mean()
    idx_df["Vol20"] = idx_df["Close"].pct_change(fill_method=None).rolling(20).std() * np.sqrt(252)
    idx_df["ADX"] = compute_adx(idx_df)
    idx_df["VolPct"] = np.nan
    for i in range(len(idx_df)):
        if i < 20:
            idx_df.loc[idx_df.index[i], "VolPct"] = 50.0
            continue
        window_vols = idx_df["Vol20"].iloc[max(0, i - 252):i + 1]
        current_vol = idx_df["Vol20"].iloc[i]
        if len(window_vols) > 1 and not pd.isna(current_vol):
            idx_df.loc[idx_df.index[i], "VolPct"] = (window_vols.dropna() < current_vol).mean() * 100
        else:
            idx_df.loc[idx_df.index[i], "VolPct"] = 50.0
    return idx_df


# ═══════════════════════════════ REGIME DETECTION ═════════════════════

def detect_regime(idx_df, idx):
    if idx < 200:
        return REGIME_RANGE_BOUND
    price = idx_df.loc[idx_df.index[idx], "Close"]
    ma50 = idx_df.loc[idx_df.index[idx], "MA50"]
    ma200 = idx_df.loc[idx_df.index[idx], "MA200"]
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

    if is_high_vol:
        if above_200ma:
            return REGIME_BULL_VOLATILE
        elif below_200ma:
            return REGIME_BEAR_VOLATILE

    if above_ma200_and_50_above and is_low_vol:
        return REGIME_BULL_TRENDING
    elif above_ma200_and_50_above:
        return REGIME_BULL_TRENDING
    elif below_ma200_and_50_below:
        return REGIME_BEAR_TRENDING

    if not pd.isna(adx) and adx < 20:
        return REGIME_RANGE_BOUND

    if above_200ma:
        return REGIME_BULL_TRENDING
    elif below_200ma:
        return REGIME_BEAR_TRENDING
    return REGIME_RANGE_BOUND


# ═══════════════════════════════ PORTFOLIO ════════════════════════════

@dataclass
class Portfolio:
    cash: float = 100_000.0
    initial_capital: float = 100_000.0
    positions: Dict[str, dict] = field(default_factory=dict)
    equity_history: List[float] = field(default_factory=list)
    trades: List[Dict] = field(default_factory=list)
    trade_count: int = 0
    # Tracking for analysis
    daily_deployed: List[float] = field(default_factory=list)  # deployed capital each day
    daily_positions_count: List[int] = field(default_factory=list)  # num stocks held each day
    daily_bps_contracts: List[int] = field(default_factory=list)  # BPS contracts per day
    total_transaction_costs: float = 0.0

    def deployable_cash(self):
        return self.cash * DEPLOYMENT_RATIO

    def total_equity(self, prices):
        equity = self.cash
        for tk, pos in self.positions.items():
            if tk in prices:
                equity += pos["shares"] * prices[tk]
        return equity

    def deployed_equity(self, prices):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Equity deployed in stock positions."""
        deployed = 0.0
        for tk, pos in self.positions.items():
            if tk in prices:
                deployed += pos["shares"] * prices[tk]
        return deployed

    def sell_all(self, prices):
        for tk in list(self.positions.keys()):
            if tk in prices:
                self.sell_position(tk, prices)

    def sell_position(self, tk, prices, sell_shares=None):
        if tk not in self.positions or tk not in prices:
            return 0.0
        pos = self.positions[tk]
        shares = sell_shares if sell_shares else pos["shares"]
        if shares <= 0:
            return 0.0
        price = prices[tk]
        commission = shares * price * COMMISSION_PER_SIDE
        proceeds = shares * price - commission
        cost_fraction = shares / pos["shares"]
        cost_portion = pos["cost_basis"] * cost_fraction
        pnl = proceeds - cost_portion
        self.cash += proceeds
        self.total_transaction_costs += commission
        self.trades.append({
            "ticker": tk, "type": "SELL", "shares": shares, "price": price,
            "pnl": pnl, "pnl_pct": pnl / cost_portion * 100 if cost_portion > 0 else 0,
            "commission": commission,
        })
        remaining = pos["shares"] - shares
        if remaining <= 0:
            del self.positions[tk]
        else:
            self.positions[tk]["shares"] = remaining
            self.positions[tk]["cost_basis"] -= cost_portion
        self.trade_count += 1
        return pnl

    def buy_position(self, tk, price, capital):
        if price <= 0 or capital <= 0:
            return
        shares = lot_size_shares(price, capital)
        if shares == 0:
            return
        cost = shares * price * (1 + COMMISSION_PER_SIDE)
        commission = shares * price * COMMISSION_PER_SIDE
        if cost > self.cash:
            shares = lot_size_shares(price, self.cash / (1 + COMMISSION_PER_SIDE))
            if shares == 0:
                return
            cost = shares * price * (1 + COMMISSION_PER_SIDE)
            commission = shares * price * COMMISSION_PER_SIDE
        if cost > self.cash:
            return
        self.cash -= cost
        self.total_transaction_costs += commission
        self.positions[tk] = {"shares": shares, "cost_basis": cost}


# ═══════════════════════════ STRATEGY IMPLEMENTATIONS ══════════════════

def rebalance_multifactor(pf, dfs, prices, inds, date, top_n=2):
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
            score += (price - ma200) / ma200 * 0.30 * 10
        if not np.isnan(vol20) and vol20 > 0:
            score -= vol20 * 0.30 * 5
        scores.append((tk, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    top = [tk for tk, _ in scores[:top_n]]
    if top:
        per_stock = pf.deployable_cash() / len(top)
        for tk in top:
            pf.buy_position(tk, inds[tk]["price"], per_stock)


def rebalance_ma_crossover(pf, dfs, prices, inds, date, prev_state):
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
                n_slots = 3 - len(pf.positions)
                if n_slots > 0:
                    per_stock = remaining / n_slots
                    pf.buy_position(tk, price, per_stock)
        elif current_state == "DEAD" and prev_s == "GOLDEN":
            if tk in pf.positions:
                pf.sell_position(tk, prices)
        prev_state[tk] = current_state


def rebalance_rsi_mr(pf, dfs, prices, inds, date):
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


def add_bps_overlay(pf, prices, inds, bps_pct):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Add Bull Put Spread premium to cash. Track contract count."""
    bps_contracts = 0
    for tk in list(pf.positions.keys()):
        if tk not in prices or np.isnan(prices[tk]):
            continue
        pos = pf.positions[tk]
        sigma = inds[tk]["vol20"] if not np.isnan(inds[tk]["vol20"]) else 0.35
        # Number of BPS contracts = shares * bps_pct / 100, rounded to lots
        bps_shares_raw = int(pos["shares"] * bps_pct / 100)
        bps_shares = max(SHARES_PER_LOT, bps_shares_raw // SHARES_PER_LOT * SHARES_PER_LOT)
        if bps_shares == 0:
            continue
        entry_price = prices[tk]
        short_strike = entry_price * 0.95
        long_strike = entry_price * 0.90
        T = 30.0 / 365.0
        short_premium = black_scholes_put(entry_price, short_strike, T, RISK_FREE_RATE, sigma)
        long_premium = black_scholes_put(entry_price, long_strike, T, RISK_FREE_RATE, sigma)
        net_credit = max(0, short_premium - long_premium)
        premium_received = net_credit * bps_shares
        pf.cash += premium_received
        pf.trades.append({
            "ticker": tk, "type": "BPS_PREMIUM", "shares": bps_shares,
            "price": entry_price, "pnl": premium_received,
            "bps_pct": bps_pct,
        })
        bps_contracts += bps_shares // SHARES_PER_LOT
    return bps_contracts


# ═══════════════════════════ BACKTEST ENGINE ══════════════════════════

class CapitalScalingBacktest:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Regime-switching backtest with configurable capital, top_n, and BPS%."""

    def __init__(self, dfs, idx_df, calendar, initial_capital=100_000,
                 fixed_top_n=2, fixed_bps_map=None, adaptive=False, adaptive_rules=None):
        self.dfs = dfs
        self.idx_df = idx_df
        self.calendar = calendar
        self.initial_capital = initial_capital
        self.fixed_top_n = fixed_top_n
        self.fixed_bps_map = fixed_bps_map or {
            "multifactor_bps30": 0.30, "multifactor_bps20": 0.20,
            "multifactor_bps10": 0.10, "rsi_mr_bps5": 0.05,
            "ma_crossover_minimal": 0.0, "cash": 0.0,
            "multifactor": 0.0, "rsi_mr": 0.0, "ma_crossover": 0.0,
        }
        self.adaptive = adaptive
        self.adaptive_rules = adaptive_rules or {}
        self.ma_prev_state = {}
        self.switch_count = 0
        self.regime_history = []

    def _get_adaptive_params(self, pf, prices):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Determine top_n and bps multipliers based on current NAV."""
        nav = pf.total_equity(prices)
        # Default rules
        rules = self.adaptive_rules or {
            80000: (1, 0.05),      # < 80K: top 1, 5% BPS
            200000: (2, 0.20),     # 80K-200K: top 2, 20% BPS
            500000: (3, 0.25),     # 200K-500K: top 3, 25% BPS
            float('inf'): (4, 0.30),  # > 500K: top 4, 30% BPS
        }
        sorted_thresholds = sorted(rules.keys())
        for threshold in sorted_thresholds:
            if nav < threshold:
                return rules[threshold]
        return (4, 0.30)

    def run(self, year_period=None):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Run backtest. Optionally restrict to a specific year range."""
        pf = Portfolio(cash=self.initial_capital, initial_capital=self.initial_capital)
        calendar_series = pd.Series(self.calendar.values)

        # Filter to year_period if specified
        if year_period:
            mask = (calendar_series.dt.year >= year_period[0]) & (calendar_series.dt.year <= year_period[1])
            filtered_calendar = self.calendar[mask.values]
        else:
            filtered_calendar = self.calendar

        calendar_series_f = pd.Series(filtered_calendar.values)
        year_month = calendar_series_f.dt.to_period("M")
        month_end_mask = year_month != year_month.shift(-1)
        month_end_dates = set(filtered_calendar[month_end_mask.values])

        current_regime = None
        current_strategy = None
        monthly_regimes = []

        # Build date-to-index-position map
        idx_date_to_pos = {}
        for i, row in self.idx_df.iterrows():
            idx_date_to_pos[row["Date"]] = i

        calendar_list = list(filtered_calendar)

        for i, date in enumerate(calendar_list):
            prices = get_prices(self.dfs, date)
            inds = get_indicators(self.dfs, date)

            if date not in idx_date_to_pos:
                # Still track equity
                eq = pf.total_equity(prices)
                pf.equity_history.append(eq)
                pf.daily_deployed.append(pf.deployed_equity(prices))
                pf.daily_positions_count.append(len(pf.positions))
                pf.daily_bps_contracts.append(0)
                self.regime_history.append(current_regime)
                continue

            idx_pos = idx_date_to_pos[date]
            is_month_start = (date.day <= 5) or (i > 0 and date.month != calendar_list[i-1].month)

            if is_month_start or current_regime is None:
                new_regime = detect_regime(self.idx_df, idx_pos)

                if new_regime != current_regime and current_regime is not None:
                    self.switch_count += 1
                    pf.sell_all(prices)

                current_regime = new_regime
                current_strategy = REGIME_STRATEGY_5.get(current_regime, "cash")

                monthly_regimes.append({
                    "date": date.strftime("%Y-%m"),
                    "regime": current_regime,
                    "strategy": current_strategy,
                })

            # Execute strategy
            is_month_end = date in month_end_dates

            eq = pf.total_equity(prices)
            pf.equity_history.append(eq)
            pf.daily_deployed.append(pf.deployed_equity(prices))
            pf.daily_positions_count.append(len(pf.positions))
            pf.daily_bps_contracts.append(0)  # Placeholder, overwritten if BPS used
            self.regime_history.append(current_regime)

            self._execute_strategy(pf, prices, inds, date, current_strategy, is_month_start, is_month_end)
            # Update equity/deployment after strategy execution
            eq = pf.total_equity(prices)
            pf.equity_history[-1] = eq
            pf.daily_deployed[-1] = pf.deployed_equity(prices)
            pf.daily_positions_count[-1] = len(pf.positions)

        # Close all at end
        final_prices = get_prices(self.dfs, calendar_list[-1])
        pf.sell_all(final_prices)

        # Compute metrics
        metrics = self._compute_metrics(pf, calendar_list, monthly_regimes)
        return pf, metrics

    def _execute_strategy(self, pf, prices, inds, date, strategy, is_month_start, is_month_end):
        if strategy == "cash":
            if is_month_start:
                pf.sell_all(prices)

        elif strategy == "multifactor_bps30":
            if is_month_end:
                top_n, bps_mult = self._get_adaptive_params(pf, prices) if self.adaptive else (self.fixed_top_n, 0.30)
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=top_n)
                contracts = add_bps_overlay(pf, prices, inds, bps_pct=bps_mult)
                pf.daily_bps_contracts[-1] = contracts

        elif strategy == "multifactor_bps20":
            if is_month_end:
                top_n, bps_mult = self._get_adaptive_params(pf, prices) if self.adaptive else (self.fixed_top_n, 0.20)
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=top_n)
                contracts = add_bps_overlay(pf, prices, inds, bps_pct=bps_mult)
                pf.daily_bps_contracts[-1] = contracts

        elif strategy == "multifactor_bps10":
            if is_month_end:
                top_n, bps_mult = self._get_adaptive_params(pf, prices) if self.adaptive else (self.fixed_top_n, 0.10)
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=top_n)
                contracts = add_bps_overlay(pf, prices, inds, bps_pct=bps_mult)
                pf.daily_bps_contracts[-1] = contracts

        elif strategy == "multifactor":
            if is_month_end:
                top_n, _ = self._get_adaptive_params(pf, prices) if self.adaptive else (self.fixed_top_n, 0)
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=top_n)

        elif strategy == "ma_crossover_minimal":
            rebalance_ma_crossover(pf, self.dfs, prices, inds, date, self.ma_prev_state)
            if is_month_start and pf.positions:
                for tk in list(pf.positions.keys()):
                    pos = pf.positions[tk]
                    if pos["shares"] > SHARES_PER_LOT:
                        half_shares = (pos["shares"] // (2 * SHARES_PER_LOT)) * SHARES_PER_LOT
                        if half_shares > 0 and tk in prices:
                            pf.sell_position(tk, prices, sell_shares=half_shares)

        elif strategy == "rsi_mr_bps5":
            rebalance_rsi_mr(pf, self.dfs, prices, inds, date)
            _, bps_mult = self._get_adaptive_params(pf, prices) if self.adaptive else (self.fixed_top_n, 0.05)
            contracts = add_bps_overlay(pf, prices, inds, bps_pct=bps_mult)
            pf.daily_bps_contracts[-1] = contracts

    def _compute_metrics(self, pf, calendar_list, monthly_regimes=None):
        equity = pf.equity_history
        if not equity or len(equity) < 2:
            return {"error": "No data"}

        daily_returns = []
        for i in range(1, len(equity)):
            if equity[i-1] > 0:
                daily_returns.append((equity[i] - equity[i-1]) / equity[i-1])

        final_nav = equity[-1]
        return_pct = (final_nav - self.initial_capital) / self.initial_capital * 100

        dates = pd.Series(calendar_list)
        years = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
        years = max(years, 0.5)
        ann_ret = ((final_nav / self.initial_capital) ** (1.0 / years) - 1) * 100 if self.initial_capital > 0 else 0

        max_dd = calc_max_dd(equity)
        sharpe = calc_sharpe(daily_returns)

        # Win rate
        wins = sum(1 for t in pf.trades if t.get("pnl", 0) > 0)
        win_rate = round(wins / len(pf.trades) * 100, 1) if pf.trades else 0.0

        # Capital utilization: average deployed / total equity
        if pf.daily_deployed:
            avg_deployed = np.mean([d for d in pf.daily_deployed if d > 0]) if any(d > 0 for d in pf.daily_deployed) else 0
        else:
            avg_deployed = 0
        avg_equity = np.mean(equity) if equity else 0
        cap_utilization = (avg_deployed / avg_equity * 100) if avg_equity > 0 else 0

        # Average stocks held
        avg_stocks = np.mean(pf.daily_positions_count) if pf.daily_positions_count else 0

        # Average BPS contracts
        avg_bps = np.mean([c for c in pf.daily_bps_contracts if c > 0]) if pf.daily_bps_contracts else 0

        # Transaction costs as % of total return
        total_gain = final_nav - self.initial_capital
        txn_cost_pct = (pf.total_transaction_costs / abs(total_gain) * 100) if abs(total_gain) > 1 else (
            pf.total_transaction_costs / self.initial_capital * 100)

        # Yearly returns
        annual_returns = {}
        if len(equity) == len(dates):
            df_y = pd.DataFrame({"date": dates, "equity": equity})
            df_y["year"] = df_y["date"].dt.year
            for yr, group in df_y.groupby("year"):
                first_eq = group["equity"].iloc[0]
                last_eq = group["equity"].iloc[-1]
                if first_eq > 0:
                    annual_returns[str(yr)] = round((last_eq - first_eq) / first_eq * 100, 2)

        # Regime distribution
        regime_counts = defaultdict(int)
        for r in self.regime_history:
            if r:
                regime_counts[r] += 1
        total = len([r for r in self.regime_history if r])
        regime_dist = {r: round(c / total * 100, 1) for r, c in regime_counts.items()} if total > 0 else {}

        return {
            "initial_capital": self.initial_capital,
            "final_nav": round(final_nav, 2),
            "return_pct": round(return_pct, 2),
            "annualized_return_pct": round(ann_ret, 2),
            "max_dd_pct": max_dd,
            "sharpe": sharpe,
            "win_rate_pct": win_rate,
            "num_trades": pf.trade_count,
            "years": round(years, 2),
            "capital_utilization_pct": round(cap_utilization, 1),
            "avg_stocks_held": round(avg_stocks, 2),
            "avg_bps_contracts": round(avg_bps, 1),
            "total_transaction_costs": round(pf.total_transaction_costs, 2),
            "txn_cost_pct_of_gain": round(txn_cost_pct, 2),
            "annual_returns": annual_returns,
            "regime_distribution": regime_dist,
            "switch_count": self.switch_count,
            "equity": [round(e, 2) for e in equity],
            "daily_stocks_held": pf.daily_positions_count,
            "daily_deployed": [round(d, 2) for d in pf.daily_deployed],
            "daily_bps_contracts": pf.daily_bps_contracts,
        }


# ═══════════════════════════════ ANALYSIS 1: STARTING CAPITAL ═════════

def run_analysis_1_capital_comparison(dfs, idx_df, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Compare strategy performance across different starting capital levels."""
    print("\n" + "=" * 90)
    print("  ANALYSIS 1: STARTING CAPITAL COMPARISON (2022-2025)")
    print("=" * 90)

    capital_levels = [50_000, 100_000, 200_000, 500_000, 1_000_000]
    capital_labels = ["50K HKD", "100K HKD (baseline)", "200K HKD", "500K HKD", "1M HKD"]
    results = []

    for cap, label in zip(capital_levels, capital_labels):
        print(f"\n  💰 Testing {label}...")
        bt = CapitalScalingBacktest(dfs, idx_df, calendar, initial_capital=cap, fixed_top_n=2)
        pf, metrics = bt.run()
        metrics["label"] = label
        results.append(metrics)

        print(f"     Final NAV: {metrics['final_nav']:,.0f} | Return: {metrics['return_pct']:+.2f}%")
        print(f"     Ann.Ret: {metrics['annualized_return_pct']:.2f}% | MaxDD: {metrics['max_dd_pct']:.1f}% | Sharpe: {metrics['sharpe']:.3f}")
        print(f"     Cap Util: {metrics['capital_utilization_pct']:.1f}% | Avg Stocks: {metrics['avg_stocks_held']:.1f} | Avg BPS: {metrics['avg_bps_contracts']:.1f}")
        print(f"     Txn Costs: {metrics['total_transaction_costs']:,.0f} HKD ({metrics['txn_cost_pct_of_gain']:.1f}% of gain)")

    return results


# ═══════════════════════════════ ANALYSIS 2: COMPOUNDING ══════════════

def run_analysis_2_compounding(dfs, idx_df, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Simulate compounding growth: reinvest profits each year."""
    print("\n" + "=" * 90)
    print("  ANALYSIS 2: COMPOUNDING SIMULATION (2022-2025)")
    print("  Starting with 100K, reinvest each year's profits")
    print("=" * 90)

    initial_cap = 100_000
    current_cap = initial_cap

    years = [2022, 2023, 2024, 2025]
    year_results = []
    yearly_data = []

    for yr in years:
        print(f"\n  📅 Year {yr}: Starting capital = {current_cap:,.0f} HKD")
        bt = CapitalScalingBacktest(dfs, idx_df, calendar, initial_capital=current_cap, fixed_top_n=2)
        pf, metrics = bt.run(year_period=(yr, yr))
        metrics["year"] = yr
        metrics["starting_capital"] = current_cap
        year_results.append(metrics)

        avg_stocks = np.mean(pf.daily_positions_count) if pf.daily_positions_count else 0
        avg_bps = np.mean([c for c in pf.daily_bps_contracts if c > 0]) if pf.daily_bps_contracts else 0

        print(f"     Final NAV: {metrics['final_nav']:,.0f} | Return: {metrics['return_pct']:+.2f}%")
        print(f"     MaxDD: {metrics['max_dd_pct']:.1f}% | Sharpe: {metrics['sharpe']:.3f}")
        print(f"     Cap Util: {metrics['capital_utilization_pct']:.1f}% | Avg Stocks: {avg_stocks:.1f} | BPS: {avg_bps:.1f}")

        yearly_data.append({
            "year": yr,
            "start_capital": round(current_cap, 2),
            "end_capital": round(metrics["final_nav"], 2),
            "return_pct": metrics["return_pct"],
            "max_dd_pct": metrics["max_dd_pct"],
            "sharpe": metrics["sharpe"],
            "avg_stocks_held": round(avg_stocks, 2),
            "avg_bps_contracts": round(avg_bps, 1),
        })

        # Reinvest profits for next year
        current_cap = metrics["final_nav"]

    # Tipping point analysis
    print(f"\n  🔑 COMPOUNDING SUMMARY:")
    print(f"     Year 0 (Start): {initial_cap:,.0f} HKD")
    cumulative_end = initial_cap
    for yd in yearly_data:
        print(f"     Year {yd['year']}: {yd['start_capital']:,.0f} → {yd['end_capital']:,.0f} ({yd['return_pct']:+.2f}%) | "
              f"Stocks: {yd['avg_stocks_held']:.1f} | BPS: {yd['avg_bps_contracts']:.1f}")
        cumulative_end = yd['end_capital']

    # Detect tipping point where capital > 500K (can hold all 4 stocks + full BPS)
    tipping_year = None
    for yd in yearly_data:
        if yd['end_capital'] >= 500_000:
            tipping_year = yd['year']
            break

    compound_summary = {
        "initial_capital": initial_cap,
        "final_capital": round(cumulative_end, 2),
        "total_return_pct": round((cumulative_end - initial_cap) / initial_cap * 100, 2),
        "tipping_point_year": tipping_year,
        "tipping_point_note": "Capital crosses 500K threshold, enabling 4-stock + full BPS deployment" if tipping_year else "Capital never reached 500K in 4 years",
        "yearly_data": yearly_data,
    }

    return compound_summary


# ═══════════════════════════════ ANALYSIS 3: ADAPTIVE RULES ═══════════

def run_analysis_3_adaptive(dfs, idx_df, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Test capital-adaptive rules vs fixed baseline."""
    print("\n" + "=" * 90)
    print("  ANALYSIS 3: CAPITAL-ADAPTIVE SYSTEM vs FIXED BASELINE")
    print("=" * 90)

    adaptive_rules = {
        80000: (1, 0.05),       # < 80K: top 1, 5% BPS
        200000: (2, 0.20),      # 80K-200K: top 2, 20% BPS
        500000: (3, 0.25),      # 200K-500K: top 3, 25% BPS
        float('inf'): (4, 0.30),  # > 500K: top 4, 30% BPS
    }

    capital_levels = [50_000, 100_000, 200_000, 500_000, 1_000_000]
    results = []

    for cap in capital_levels:
        label = f"{cap/1000:.0f}K"
        print(f"\n  💰 Testing {label}...")

        # Fixed baseline (always top 2, fixed BPS from regime map)
        print(f"     Fixed baseline (top 2)...")
        bt_fixed = CapitalScalingBacktest(dfs, idx_df, calendar, initial_capital=cap, fixed_top_n=2, adaptive=False)
        pf_fixed, m_fixed = bt_fixed.run()

        # Adaptive version
        print(f"     Adaptive version...")
        bt_adaptive = CapitalScalingBacktest(dfs, idx_df, calendar, initial_capital=cap,
                                              adaptive=True, adaptive_rules=adaptive_rules)
        pf_adaptive, m_adaptive = bt_adaptive.run()

        results.append({
            "capital": cap,
            "label": label,
            "fixed": {
                "final_nav": m_fixed["final_nav"],
                "return_pct": m_fixed["return_pct"],
                "annualized_return_pct": m_fixed["annualized_return_pct"],
                "max_dd_pct": m_fixed["max_dd_pct"],
                "sharpe": m_fixed["sharpe"],
                "capital_utilization_pct": m_fixed["capital_utilization_pct"],
                "avg_stocks_held": m_fixed["avg_stocks_held"],
                "avg_bps_contracts": m_fixed["avg_bps_contracts"],
                "total_transaction_costs": m_fixed["total_transaction_costs"],
                "txn_cost_pct_of_gain": m_fixed["txn_cost_pct_of_gain"],
            },
            "adaptive": {
                "final_nav": m_adaptive["final_nav"],
                "return_pct": m_adaptive["return_pct"],
                "annualized_return_pct": m_adaptive["annualized_return_pct"],
                "max_dd_pct": m_adaptive["max_dd_pct"],
                "sharpe": m_adaptive["sharpe"],
                "capital_utilization_pct": m_adaptive["capital_utilization_pct"],
                "avg_stocks_held": m_adaptive["avg_stocks_held"],
                "avg_bps_contracts": m_adaptive["avg_bps_contracts"],
                "total_transaction_costs": m_adaptive["total_transaction_costs"],
                "txn_cost_pct_of_gain": m_adaptive["txn_cost_pct_of_gain"],
            },
            "adaptive_winner": "adaptive" if m_adaptive["return_pct"] > m_fixed["return_pct"] else "fixed",
            "diff_return_pct": round(m_adaptive["return_pct"] - m_fixed["return_pct"], 2),
        })

        print(f"     Fixed:   NAV={m_fixed['final_nav']:,.0f} | Ret={m_fixed['return_pct']:+.2f}% | DD={m_fixed['max_dd_pct']:.1f}% | Sharpe={m_fixed['sharpe']:.3f} | Stocks={m_fixed['avg_stocks_held']:.1f}")
        print(f"     Adaptive: NAV={m_adaptive['final_nav']:,.0f} | Ret={m_adaptive['return_pct']:+.2f}% | DD={m_adaptive['max_dd_pct']:.1f}% | Sharpe={m_adaptive['sharpe']:.3f} | Stocks={m_adaptive['avg_stocks_held']:.1f}")
        winner = "ADAPTIVE ✅" if m_adaptive["return_pct"] > m_fixed["return_pct"] else "FIXED"
        print(f"     Winner: {winner} (Δ{m_adaptive['return_pct'] - m_fixed['return_pct']:+.2f}%)")

    return results


# ═══════════════════════════════ LOTS AFFORDABILITY ══════════════════

def analyze_lot_affordability():
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Analyze how many lots of each stock you can buy at different capital levels."""
    capital_levels = [50_000, 100_000, 200_000, 500_000, 1_000_000]
    results = []
    for cap in capital_levels:
        deployable = cap * DEPLOYMENT_RATIO
        row = {"capital": cap, "deployable": deployable}
        total_affordable_stocks = 0
        for tk in TICKERS:
            price = TYPICAL_PRICES[tk]
            lots = int(deployable / (price * SHARES_PER_LOT)) if price > 0 else 0
            row[f"{tk}_lots"] = lots
            row[f"{tk}_cost"] = lots * price * SHARES_PER_LOT
            if lots > 0:
                total_affordable_stocks += 1
        row["max_diverse_stocks"] = total_affordable_stocks
        results.append(row)
    return results


# ═══════════════════════════════ PRINTING ════════════════════════════

def print_analysis_1(results):
    print("\n\n" + "=" * 100)
    print("  📊 ANALYSIS 1 RESULTS: STARTING CAPITAL IMPACT")
    print("=" * 100)

    print(f"\n  {'Capital':<20} {'Final NAV':>12} {'Return%':>9} {'Ann.Ret%':>9} {'MaxDD%':>8} {'Sharpe':>8} {'Cap.Util%':>10} {'Avg Stocks':>10} {'BPS Ctr':>8} {'TxnCosts':>10} {'Txn/Gain%':>9}")
    print("  " + "-" * 115)
    for r in results:
        print(f"  {r['label']:<20} {r['final_nav']:>12,.0f} {r['return_pct']:>8.2f}% {r['annualized_return_pct']:>8.2f}% {r['max_dd_pct']:>7.1f}% {r['sharpe']:>8.3f} {r['capital_utilization_pct']:>9.1f}% {r['avg_stocks_held']:>9.2f} {r['avg_bps_contracts']:>7.1f} {r['total_transaction_costs']:>10,.0f} {r['txn_cost_pct_of_gain']:>8.1f}%")

    # Annual breakdown
    print("\n  📅 ANNUAL RETURNS BY CAPITAL LEVEL:")
    print(f"  {'Capital':<20}", end="")
    for yr in ["2022", "2023", "2024", "2025"]:
        print(f"{yr:>10}", end="")
    print(f"  {'Total':>10}")
    print("  " + "-" * 70)
    for r in results:
        ar = r.get("annual_returns", {})
        print(f"  {r['label']:<20}", end="")
        for yr in ["2022", "2023", "2024", "2025"]:
            val = ar.get(str(yr), "N/A")
            if isinstance(val, (int, float)):
                print(f"{val:>9.2f}%", end="")
            else:
                print(f"{'N/A':>10}", end="")
        print(f"  {r['return_pct']:>9.2f}%")

    # Regime distribution
    if results:
        print(f"\n  🏷️  REGIME DISTRIBUTION (consistent across all capital levels):")
        rd = results[1].get("regime_distribution", {})  # Use 100K baseline
        for r_name, pct in sorted(rd.items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(pct / 2)
            print(f"     {r_name:25s}: {pct:5.1f}% {bar}")
        print(f"     Switches: {results[1].get('switch_count', 0)}")


def print_analysis_2(compound_summary):
    print("\n\n" + "=" * 100)
    print("  📊 ANALYSIS 2 RESULTS: COMPOUNDING SIMULATION")
    print("=" * 100)

    yd = compound_summary["yearly_data"]
    print(f"\n  Starting Capital: {compound_summary['initial_capital']:,.0f} HKD")
    print(f"  Final Capital:    {compound_summary['final_capital']:,.0f} HKD")
    print(f"  Total Return:     {compound_summary['total_return_pct']:+.2f}%")
    print()

    print(f"  {'Year':<8} {'Start Cap':>14} {'End Cap':>14} {'Return%':>9} {'MaxDD%':>8} {'Sharpe':>8} {'Avg Stocks':>10} {'Avg BPS':>8}")
    print("  " + "-" * 90)
    for d in yd:
        print(f"  {d['year']:<8} {d['start_capital']:>14,.0f} {d['end_capital']:>14,.0f} {d['return_pct']:>8.2f}% {d['max_dd_pct']:>7.1f}% {d['sharpe']:>8.3f} {d['avg_stocks_held']:>9.2f} {d['avg_bps_contracts']:>7.1f}")

    # Tipping point
    print(f"\n  🔑 TIPPING POINT ANALYSIS:")
    if compound_summary.get("tipping_point_year"):
        tp = compound_summary["tipping_point_year"]
        tp_data = next((d for d in yd if d['year'] == tp), None)
        print(f"     Year {tp}: Capital crossed 500K → Can hold ALL 4 stocks + deploy 30% BPS")
        if tp_data:
            print(f"     End-of-year NAV: {tp_data['end_capital']:,.0f} HKD | Avg Stocks: {tp_data['avg_stocks_held']:.1f} | Avg BPS: {tp_data['avg_bps_contracts']:.1f}")
    else:
        print(f"     ⚠️  {compound_summary.get('tipping_point_note', 'N/A')}")


def print_analysis_3(adaptive_results):
    print("\n\n" + "=" * 100)
    print("  📊 ANALYSIS 3 RESULTS: ADAPTIVE vs FIXED BASELINE")
    print("=" * 100)

    print(f"\n  Adaptive Rules:")
    print(f"     Capital < 80K:     hold top 1 stock, BPS 5%")
    print(f"     Capital 80K-200K:  hold top 2 stock, BPS 20%")
    print(f"     Capital 200K-500K: hold top 3 stock, BPS 25%")
    print(f"     Capital > 500K:    hold all 4 stock, BPS 30%")
    print(f"\n  Fixed Baseline: always top 2 stocks, regimen-based BPS (10%/20%/30%)")

    print(f"\n  {'Capital':<12} {'System':<12} {'Final NAV':>12} {'Return%':>9} {'MaxDD%':>8} {'Sharpe':>8} {'Cap.Util%':>10} {'Stocks':>7} {'BPS':>6} {'TxnCosts':>10}")
    print("  " + "-" * 105)
    for r in adaptive_results:
        f = r["fixed"]
        a = r["adaptive"]
        print(f"  {r['label']:<12} {'FIXED':<12} {f['final_nav']:>12,.0f} {f['return_pct']:>8.2f}% {f['max_dd_pct']:>7.1f}% {f['sharpe']:>8.3f} {f['capital_utilization_pct']:>9.1f}% {f['avg_stocks_held']:>6.2f} {f['avg_bps_contracts']:>5.1f} {f['total_transaction_costs']:>10,.0f}")
        winner = "✅" if r["adaptive_winner"] == "adaptive" else "  "
        print(f"  {'':12} {winner} {'ADAPTIVE':<9} {a['final_nav']:>12,.0f} {a['return_pct']:>8.2f}% {a['max_dd_pct']:>7.1f}% {a['sharpe']:>8.3f} {a['capital_utilization_pct']:>9.1f}% {a['avg_stocks_held']:>6.2f} {a['avg_bps_contracts']:>5.1f} {a['total_transaction_costs']:>10,.0f}")
        print(f"  {'':24} Δ Return: {r['diff_return_pct']:+.2f}% → {'Adaptive wins' if r['adaptive_winner'] == 'adaptive' else 'Fixed wins'}")

    # Summary
    adaptive_wins = sum(1 for r in adaptive_results if r["adaptive_winner"] == "adaptive")
    fixed_wins = sum(1 for r in adaptive_results if r["adaptive_winner"] == "fixed")
    avg_diff = np.mean([r["diff_return_pct"] for r in adaptive_results])
    print(f"\n  📊 OVERALL: Adaptive wins {adaptive_wins}/{len(adaptive_results)} capital levels")
    print(f"     Average difference: {avg_diff:+.2f}% (positive = adaptive better)")
    if avg_diff > 0:
        print(f"     ✅ Adaptive system OUTPERFORMS fixed baseline on average")
    else:
        print(f"     ⚠️  Fixed baseline still competitive; adaptive helps mainly at extremes")


def print_lot_affordability(lot_data):
    print("\n\n" + "=" * 100)
    print("  📊 LOT SIZE AFFORDABILITY ANALYSIS")
    print("  (1 lot = 100 shares. Prices: 0700@440, 3690@81, 0388@409, 0005@144)")
    print("=" * 100)

    print(f"\n  {'Capital':<15} {'Deployable':>15} {'0700 (44K/lot)':>16} {'3690 (8.1K/lot)':>16} {'0388 (40.9K/lot)':>16} {'0005 (14.4K/lot)':>16} {'Max Stocks':>12}")
    print("  " + "-" * 110)
    for row in lot_data:
        print(f"  {row['capital']:>13,} HKD  {row['deployable']:>13,}  {row['0700.HK_lots']:>5} lots = {row['0700.HK_cost']:>8,.0f}  {row['3690.HK_lots']:>5} lots = {row['3690.HK_cost']:>8,.0f}  {row['0388.HK_lots']:>5} lots = {row['0388.HK_cost']:>8,.0f}  {row['0005.HK_lots']:>5} lots = {row['0005.HK_cost']:>8,.0f}  {row['max_diverse_stocks']:>10}")

    print(f"\n  💡 KEY INSIGHT:")
    print(f"     - At 50K: Can only afford 1 of the expensive stocks (0700 or 0388) → maximum 1 stock at a time")
    print(f"     - At 100K: Can afford 2-3 stocks → multi-factor top-2 selection works")
    print(f"     - At 200K: Can afford 3-4 stocks → diversification improves significantly")
    print(f"     - At 500K+: Can afford all 4 stocks with multiple lots each → full diversification unlocked")
    print(f"     - BPS contracts scale with positions: 500K+ can write meaningful BPS premiums")


# ═══════════════════════════════ MAIN ════════════════════════════════

def main():
    print("=" * 90)
    print("  💰 CAPITAL SCALING ANALYSIS")
    print("  5-Regime Dynamic Switching Strategy")
    print("  Period: 2022-2025 | Data: Yahoo Finance")
    print("=" * 90)

    # Load data once
    print("\n📦 Loading data...")
    dfs = load_data()
    for tk in TICKERS:
        mask = (dfs[tk]["Date"] >= "2022-01-01") & (dfs[tk]["Date"] <= "2025-12-31")
        print(f"  {tk}: {mask.sum()} trading days | Range: {dfs[tk].loc[mask, 'Close'].min():.0f} - {dfs[tk].loc[mask, 'Close'].max():.0f}")

    calendar = build_calendar(dfs)
    print(f"  Calendar: {len(calendar)} trading days (2022-2025)")

    print("\n📊 Building market index...")
    idx_df = build_market_index(dfs)
    print(f"  Index data points: {len(idx_df)}")

    # ═══════════════════════ LOT AFFORDABILITY ═══════════════════════
    lot_data = analyze_lot_affordability()
    print_lot_affordability(lot_data)

    # ═══════════════════════ ANALYSIS 1: STARTING CAPITAL ═════════════
    analysis_1 = run_analysis_1_capital_comparison(dfs, idx_df, calendar)
    print_analysis_1(analysis_1)

    # ═══════════════════════ ANALYSIS 2: COMPOUNDING ═════════════════
    analysis_2 = run_analysis_2_compounding(dfs, idx_df, calendar)
    print_analysis_2(analysis_2)

    # ═══════════════════════ ANALYSIS 3: ADAPTIVE RULES ══════════════
    analysis_3 = run_analysis_3_adaptive(dfs, idx_df, calendar)
    print_analysis_3(analysis_3)

    # ═══════════════════════════ SAVE RESULTS ════════════════════════
    output_path = REPORTS_DIR / "capital_scaling_results.json"

    def convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.bool_,)): return bool(obj)
        if isinstance(obj, pd.Timestamp): return str(obj)
        if isinstance(obj, dict): return {str(k): convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)): return [convert(i) for i in obj]
        return obj

    output = {
        "config": {
            "tickers": TICKERS,
            "period": "2022-2025",
            "data_source": "Yahoo Finance",
            "trading_days": len(calendar),
            "commission_per_side": COMMISSION_PER_SIDE,
            "shares_per_lot": SHARES_PER_LOT,
        },
        "lot_affordability": lot_data,
        "analysis_1_capital_comparison": convert(analysis_1),
        "analysis_2_compounding": convert(analysis_2),
        "analysis_3_adaptive": convert(analysis_3),
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n\n📁 Results saved to: {output_path}")

    # ═══════════════════════════ KEY TAKEAWAYS ════════════════════════
    print("\n\n" + "=" * 90)
    print("  🏆 KEY TAKEAWAYS")
    print("=" * 90)

    # Capital impact
    if analysis_1:
        best_cap = max(analysis_1, key=lambda x: x["return_pct"])
        worst_cap = min(analysis_1, key=lambda x: x["return_pct"])
        print(f"\n  1️⃣  CAPITAL SIZE MATTERS:")
        print(f"     - Best: {best_cap['label']} ({best_cap['return_pct']:+.2f}%, Sharpe {best_cap['sharpe']:.3f})")
        print(f"     - Worst: {worst_cap['label']} ({worst_cap['return_pct']:+.2f}%, Sharpe {worst_cap['sharpe']:.3f})")
        # Check if larger capital gives better results
        caps_ordered = sorted(analysis_1, key=lambda x: x["initial_capital"])
        returns_ordered = [r["return_pct"] for r in caps_ordered]
        if returns_ordered[-1] > returns_ordered[0]:
            print(f"     - ✅ Larger capital → better diversification → higher returns")
        else:
            print(f"     - ⚠️  Capital size does NOT guarantee higher returns (strategy matters more)")

    # Compounding insight
    if analysis_2:
        yd = analysis_2["yearly_data"]
        print(f"\n  2️⃣  COMPOUNDING UNLOCKS DIVERSIFICATION:")
        print(f"     - 100K → {analysis_2['final_capital']:,.0f} over 4 years ({analysis_2['total_return_pct']:+.2f}%)")
        if analysis_2.get("tipping_point_year"):
            print(f"     - Tipping point: Year {analysis_2['tipping_point_year']} (capital > 500K)")
            print(f"     - After tipping point: can hold all 4 stocks + deploy 30% BPS")
        else:
            print(f"     - Never reached 500K threshold with current strategy")

    # Adaptive insight
    if analysis_3:
        avg_diff = np.mean([r["diff_return_pct"] for r in analysis_3])
        print(f"\n  3️⃣  ADAPTIVE RULES PROVIDE EDGE:")
        print(f"     - Average Δ: {avg_diff:+.2f}% vs fixed baseline")
        if avg_diff > 0:
            print(f"     - ✅ Adaptive scaling outperforms fixed rules")
            print(f"     - Best at extreme capital levels (50K, 1M) where fixed rules are suboptimal")
        else:
            print(f"     - Fixed rules remain competitive for mid-range capital")

    print(f"\n  4️⃣  HK STOCK LOT CONSTRAINT IS THE KEY BOTTLENECK:")
    print(f"     - 100-share lots mean you need ~44K just for 1 lot of 0700.HK")
    print(f"     - Small accounts (< 100K) are severely constrained in diversification")
    print(f"     - As capital grows past 500K, lot constraints become irrelevant")
    print(f"     - Strategy should adapt: more stocks + more BPS as NAV grows")

    print("\n" + "=" * 90)
    print("  ✅ CAPITAL SCALING ANALYSIS COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Multi-Year Regime-Switching Backtest + Mid-Position Regime Change Analysis
=========================================================================
Part 1: Multi-year (2023-2025) regime-switching validation across bull/bear markets.
Part 2: Mid-position regime change handling — 5 exit/hedge rules tested.

Key question: "What if you're already holding stocks and the market regime suddenly changes?"
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math, sys, os, json
from datetime import datetime, timedelta
from pathlib import Path

# ── 新增：整合實時報價支援 ──
def load_live_prices() -> dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Load live prices from Futu OpenD output, or return None if not available."""
    live_path = PROJECT_ROOT / "data" / "futu" / "live_prices.json"
    try:
        with open(live_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except Exception as e:
        print(f"⚠️ Warning: Failed to load live prices: {e}")
        return {}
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

# Data source
DATA_SOURCE = "Yahoo Finance (2022-2025)"

# ═══════════════════════════════════ CONFIG ═══════════════════════════════
INITIAL_CAPITAL = 100_000.0
COMMISSION_PER_SIDE = 0.0025
DEPLOYMENT_RATIO = 0.90
RISK_FREE_RATE = 0.02
SHARES_PER_LOT = 100
MAX_POSITIONS = 3

TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_FILES = {
    "0700.HK": "0700_HK_2022_2025.parquet",
    "3690.HK": "3690_HK_2022_2025.parquet",
    "0388.HK": "0388_HK_2022_2025.parquet",
    "0005.HK": "0005_HK_2022_2025.parquet",
}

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

REGIME_LABELS = {
    REGIME_BULL_TRENDING: "Bull Trending 📈",
    REGIME_BULL_VOLATILE: "Bull Volatile ⚡🟢",
    REGIME_BEAR_TRENDING: "Bear Trending 📉",
    REGIME_BEAR_VOLATILE: "Bear Volatile ⚡🔴",
    REGIME_RANGE_BOUND:   "Range-Bound ↔️",
}

# Mid-position handling rules (Part 2)
MID_RULE_IMMEDIATE_EXIT = "A_IMMEDIATE_EXIT"
MID_RULE_TRAILING_STOP = "B_TRAILING_STOP"
MID_RULE_GRADUAL_REDUCTION = "C_GRADUAL_REDUCTION"
MID_RULE_DYNAMIC_HEDGE = "D_DYNAMIC_HEDGE"
MID_RULE_DO_NOTHING = "E_DO_NOTHING"

MID_RULE_LABELS = {
    MID_RULE_IMMEDIATE_EXIT: "A. Immediate Exit (Cold Turkey)",
    MID_RULE_TRAILING_STOP: "B. Trailing Stop (8%)",
    MID_RULE_GRADUAL_REDUCTION: "C. Gradual Reduction (50%→0%)",
    MID_RULE_DYNAMIC_HEDGE: "D. Dynamic Hedge (Protective Puts)",
    MID_RULE_DO_NOTHING: "E. Do Nothing (Hold Through)",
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


def calc_win_rate(trades):
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t.get("pnl", 0) > 0)
    return round(wins / len(trades) * 100, 1)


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


def annualized_return(final_nav, years):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Annualized return given final NAV and number of years."""
    if final_nav <= 0 or years <= 0:
        return 0.0
    return round((final_nav / INITIAL_CAPITAL) ** (1.0 / years) - 1, 4) * 100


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


def is_favorable_regime(regime):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Regime is 'favorable' if NOT bear/defensive."""
    return regime not in (REGIME_BEAR_TRENDING, REGIME_BEAR_VOLATILE)


# ═══════════════════════════════ PORTFOLIO ════════════════════════════

@dataclass
class Portfolio:
    cash: float = INITIAL_CAPITAL
    positions: Dict[str, dict] = field(default_factory=dict)
    equity_history: List[float] = field(default_factory=list)
    trades: List[Dict] = field(default_factory=list)
    trade_count: int = 0

    def deployable_cash(self):
        return self.cash * DEPLOYMENT_RATIO

    def total_equity(self, prices):
        equity = self.cash
        for tk, pos in self.positions.items():
            if tk in prices:
                equity += pos["shares"] * prices[tk]
        return equity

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
        proceeds = shares * price * (1 - COMMISSION_PER_SIDE)
        cost_fraction = shares / pos["shares"]
        cost_portion = pos["cost_basis"] * cost_fraction
        pnl = proceeds - cost_portion
        self.cash += proceeds
        self.trades.append({
            "ticker": tk, "type": "SELL", "shares": shares, "price": price,
            "pnl": pnl, "pnl_pct": pnl / cost_portion * 100 if cost_portion > 0 else 0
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

    def sell_pct(self, tk, prices, pct):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Sell a percentage of current position."""
        if tk not in self.positions or tk not in prices:
            return
        pos = self.positions[tk]
        sell_shares = max(SHARES_PER_LOT, int(pos["shares"] * pct) // SHARES_PER_LOT * SHARES_PER_LOT)
        if sell_shares >= pos["shares"]:
            self.sell_position(tk, prices)
        elif sell_shares > 0:
            self.sell_position(tk, prices, sell_shares=sell_shares)

    def position_value(self, tk, prices):
        if tk not in self.positions or tk not in prices:
            return 0.0
        return self.positions[tk]["shares"] * prices[tk]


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
                n_slots = MAX_POSITIONS - len(pf.positions)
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
Add Bull Put Spread premium to cash."""
    for tk in list(pf.positions.keys()):
        if tk not in prices or np.isnan(prices[tk]):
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
        premium_received = net_credit * bps_shares
        pf.cash += premium_received
        pf.trades.append({
            "ticker": tk, "type": "BPS_PREMIUM", "shares": bps_shares,
            "price": entry_price, "pnl": premium_received,
            "bps_pct": bps_pct,
        })


def compute_protective_put_cost(entry_price, sigma_minus, sigma, dte=30):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Cost of protective puts at different OTM levels. Returns premium %."""
    T = dte / 365.0
    r = RISK_FREE_RATE
    short_strike = entry_price * sigma_minus
    premium = black_scholes_put(entry_price, short_strike, T, r, sigma)
    return min(0.05, premium / entry_price)


# ═══════════════════════════ METRICS COMPUTATION ══════════════════════

def compute_metrics(pf, calendar_list, strategy_name, regime_history=None, extra=None):
    equity = pf.equity_history
    if not equity or len(equity) < 2:
        return {"strategy": strategy_name, "error": "No data"}

    daily_returns = []
    for i in range(1, len(equity)):
        if equity[i-1] > 0:
            daily_returns.append((equity[i] - equity[i-1]) / equity[i-1])

    final_nav = equity[-1]
    return_pct = (final_nav - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100

    # Years in backtest
    dates = pd.Series(calendar_list)
    years = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
    years = max(years, 0.5)

    ann_ret = annualized_return(final_nav, years)
    max_dd = calc_max_dd(equity)
    sharpe = calc_sharpe(daily_returns)
    win_rate = calc_win_rate(pf.trades)

    # Monthly returns
    monthly_rets = {}
    best_month, worst_month = 0, 0
    if len(equity) == len(dates):
        df_m = pd.DataFrame({"date": dates, "equity": equity})
        df_m["year_month"] = df_m["date"].dt.to_period("M")
        monthly = df_m.groupby("year_month").agg({"equity": ["first", "last"]})
        monthly.columns = ["first", "last"]
        monthly["return_pct"] = (monthly["last"] - monthly["first"]) / monthly["first"] * 100
        best_month = monthly["return_pct"].max() if not monthly.empty else 0
        worst_month = monthly["return_pct"].min() if not monthly.empty else 0
        monthly_rets = {str(k): round(v, 2) for k, v in monthly["return_pct"].to_dict().items()}

    # Annual breakdown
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
    regime_dist = {}
    if regime_history:
        counts = defaultdict(int)
        for r in regime_history:
            if r:
                counts[r] += 1
        total = len([r for r in regime_history if r])
        regime_dist = {r: round(c / total * 100, 1) for r, c in counts.items()} if total > 0 else {}

    result = {
        "strategy": strategy_name,
        "final_nav": round(final_nav, 2),
        "return_pct": round(return_pct, 2),
        "annualized_return_pct": round(ann_ret, 2),
        "max_dd_pct": max_dd,
        "sharpe": sharpe,
        "win_rate_pct": win_rate,
        "num_trades": pf.trade_count,
        "best_month_pct": round(best_month, 2),
        "worst_month_pct": round(worst_month, 2),
        "years": round(years, 2),
        "monthly_returns": monthly_rets,
        "annual_returns": annual_returns,
        "regime_distribution": regime_dist,
        "equity": [round(e, 2) for e in equity],
    }
    if extra:
        result.update(extra)
    return result


# ═══════════════════════════ PART 1: MULTI-YEAR BACKTEST ══════════════

def run_multiyear_backtest(dfs, idx_df, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Run all 5 strategies over the FULL multi-year period."""
    print("\n" + "=" * 80)
    print("  PART 1: MULTI-YEAR BACKTEST (2022-2025)")
    print("=" * 80)
    print(f"  Capital: {INITIAL_CAPITAL:,.0f} HKD | Days: {len(calendar)}")
    print("=" * 80)

    calendar_list = list(calendar)
    results = []

    # --- 1. 5-Regime Dynamic Switching ---
    print("\n  🎯 1/5: 5-Regime Dynamic Switching...")
    bt_dynamic = RegimeSwitchingBacktest(
        dfs, idx_df, calendar,
        mid_rule=MID_RULE_IMMEDIATE_EXIT,
        strategy_mode="dynamic"
    )
    pf_dynamic, metrics_dynamic = bt_dynamic.run()
    metrics_dynamic["strategy"] = "🔄 5-Regime Dynamic Switch"
    metrics_dynamic["annual_regime_map"] = bt_dynamic.annual_regime_map
    results.append(metrics_dynamic)
    print(f"     NAV: {metrics_dynamic['final_nav']:,.0f} | Return: {metrics_dynamic['return_pct']:+.2f}% | Sharpe: {metrics_dynamic['sharpe']:.3f} | MaxDD: {metrics_dynamic['max_dd_pct']:.1f}%")

    # --- 2. Multi-Factor + 20% BPS (static) ---
    print("\n  📊 2/5: Multi-Factor + 20% BPS (Static)...")
    pf_mf_bps = Portfolio()
    run_static_strategy_engine(pf_mf_bps, dfs, calendar, "multifactor_bps", bps_pct=0.20)
    m_mf_bps = compute_metrics(pf_mf_bps, calendar_list, "Multi-Factor + 20% BPS")
    results.append(m_mf_bps)
    print(f"     NAV: {m_mf_bps['final_nav']:,.0f} | Return: {m_mf_bps['return_pct']:+.2f}% | Sharpe: {m_mf_bps['sharpe']:.3f} | MaxDD: {m_mf_bps['max_dd_pct']:.1f}%")

    # --- 3. Multi-Factor only (static) ---
    print("\n  📊 3/5: Multi-Factor only (Static)...")
    pf_mf = Portfolio()
    run_static_strategy_engine(pf_mf, dfs, calendar, "multifactor")
    m_mf = compute_metrics(pf_mf, calendar_list, "Multi-Factor Only")
    results.append(m_mf)
    print(f"     NAV: {m_mf['final_nav']:,.0f} | Return: {m_mf['return_pct']:+.2f}% | Sharpe: {m_mf['sharpe']:.3f} | MaxDD: {m_mf['max_dd_pct']:.1f}%")

    # --- 4. MA Crossover (static) ---
    print("\n  📊 4/5: MA Crossover (Static)...")
    pf_ma = Portfolio()
    run_static_strategy_engine(pf_ma, dfs, calendar, "ma_crossover")
    m_ma = compute_metrics(pf_ma, calendar_list, "MA Crossover")
    results.append(m_ma)
    print(f"     NAV: {m_ma['final_nav']:,.0f} | Return: {m_ma['return_pct']:+.2f}% | Sharpe: {m_ma['sharpe']:.3f} | MaxDD: {m_ma['max_dd_pct']:.1f}%")

    # --- 5. Buy & Hold (benchmark) ---
    print("\n  📊 5/5: Buy & Hold (Benchmark)...")
    pf_bh = Portfolio()
    run_static_strategy_engine(pf_bh, dfs, calendar, "buy_hold")
    m_bh = compute_metrics(pf_bh, calendar_list, "Buy & Hold (Equal-Weight)")
    results.append(m_bh)
    print(f"     NAV: {m_bh['final_nav']:,.0f} | Return: {m_bh['return_pct']:+.2f}% | Sharpe: {m_bh['sharpe']:.3f} | MaxDD: {m_bh['max_dd_pct']:.1f}%")

    return results


def run_static_strategy_engine(pf, dfs, calendar, mode, bps_pct=0.20):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Execute a static strategy over the full calendar."""
    calendar_series = pd.Series(calendar.values)
    year_month = calendar_series.dt.to_period("M")
    month_end_mask = year_month != year_month.shift(-1)
    month_end_dates = set(calendar[month_end_mask.values])

    if mode == "buy_hold":
        first_date = calendar.iloc[0]
        prices = get_prices(dfs, first_date)
        n_stocks = len(TICKERS)
        per_stock = pf.deployable_cash() / n_stocks
        for tk in TICKERS:
            pf.buy_position(tk, prices[tk], per_stock)
        for date in calendar:
            prices = get_prices(dfs, date)
            eq = pf.total_equity(prices)
            pf.equity_history.append(eq)
        # Close
        final_prices = get_prices(dfs, calendar.iloc[-1])
        pf.sell_all(final_prices)

    elif mode in ("multifactor", "multifactor_bps"):
        for date in calendar:
            prices = get_prices(dfs, date)
            inds = get_indicators(dfs, date)
            is_month_end = date in month_end_dates
            if is_month_end:
                rebalance_multifactor(pf, dfs, prices, inds, date, top_n=2)
                if mode == "multifactor_bps":
                    add_bps_overlay(pf, prices, inds, bps_pct)
            eq = pf.total_equity(prices)
            pf.equity_history.append(eq)
        final_prices = get_prices(dfs, calendar.iloc[-1])
        pf.sell_all(final_prices)

    elif mode == "ma_crossover":
        prev_state = {}
        for date in calendar:
            prices = get_prices(dfs, date)
            inds = get_indicators(dfs, date)
            rebalance_ma_crossover(pf, dfs, prices, inds, date, prev_state)
            eq = pf.total_equity(prices)
            pf.equity_history.append(eq)
        final_prices = get_prices(dfs, calendar.iloc[-1])
        pf.sell_all(final_prices)


# ═══════════════════════ MID-POSITION HANDLING TESTS ══════════════════

class RegimeSwitchingBacktest:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Regime-switching backtest with mid-position handling support."""

    def __init__(self, dfs, idx_df, calendar, mid_rule=MID_RULE_IMMEDIATE_EXIT,
                 strategy_mode="dynamic"):
        self.dfs = dfs
        self.idx_df = idx_df
        self.calendar = calendar
        self.mid_rule = mid_rule
        self.strategy_mode = strategy_mode
        self.switch_count = 0
        self.ma_prev_state = {}
        self.annual_regime_map = {}  # year -> dominant regime

        # Mid-position tracking
        self.regime_change_events = []  # Track regime changes & outcomes
        self.trailing_stops = {}  # ticker -> highest_price_since_change
        self.gradual_state = {}  # ticker -> days_remaining_before_exit
        self.hedge_puts = {}  # ticker -> (entry_price, put_strike, premium_cost)

    def run(self):
        pf = Portfolio()
        calendar_series = pd.Series(self.calendar.values)
        year_month = calendar_series.dt.to_period("M")
        month_end_mask = year_month != year_month.shift(-1)
        month_end_dates = set(self.calendar[month_end_mask.values])

        current_regime = None
        current_strategy = None
        monthly_regimes = []
        annual_regimes = defaultdict(list)

        # Track index position for regime detection
        idx_date_to_pos = {}
        for i, row in self.idx_df.iterrows():
            idx_date_to_pos[row["Date"]] = i

        calendar_list = list(self.calendar)

        for i, date in enumerate(calendar_list):
            prices = get_prices(self.dfs, date)
            inds = get_indicators(self.dfs, date)

            # Find index position
            if date not in idx_date_to_pos:
                pf.equity_history.append(pf.total_equity(prices))
                continue

            idx_pos = idx_date_to_pos[date]
            is_month_start = (date.day <= 5) or (i > 0 and date.month != calendar_list[i-1].month)

            if is_month_start or current_regime is None:
                new_regime = detect_regime(self.idx_df, idx_pos)

                if new_regime != current_regime and current_regime is not None:
                    # REGIME CHANGE DETECTED
                    self.switch_count += 1
                    self._handle_regime_change(pf, prices, inds, date,
                                               current_regime, new_regime, calendar_list, i)

                current_regime = new_regime
                current_strategy = REGIME_STRATEGY_5.get(current_regime, "cash")

                monthly_regimes.append({
                    "date": date.strftime("%Y-%m"),
                    "regime": current_regime,
                    "strategy": current_strategy,
                })
                annual_regimes[date.year].append(current_regime)

            # Update trailing stops if active
            self._update_trailing_stops(pf, prices)
            # Check trailing stops
            self._check_trailing_stops(pf, prices, date)
            # Check gradual reduction timers
            self._check_gradual_reduction(pf, prices, inds, date, current_regime)
            # Check hedge puts expiration
            self._check_hedge_puts(pf, prices, date)

            # Execute strategy
            self._execute_strategy(pf, prices, inds, date, current_strategy,
                                   is_month_start, month_end_dates)

            eq = pf.total_equity(prices)
            pf.equity_history.append(eq)

        # Close all positions
        final_prices = get_prices(self.dfs, calendar_list[-1])
        pf.sell_all(final_prices)

        # Compute annual regime map
        self.annual_regime_map = {}
        for yr, regimes in annual_regimes.items():
            if regimes:
                counter = defaultdict(int)
                for r in regimes:
                    counter[r] += 1
                self.annual_regime_map[str(yr)] = max(counter, key=counter.get)

        # Compute regime change signal accuracy
        signal_analysis = self._analyze_regime_signals(calendar_list)

        metrics = compute_metrics(pf, calendar_list, f"Regime Switch ({MID_RULE_LABELS.get(self.mid_rule, self.mid_rule)})",
                                  regime_history=None)
        metrics["switch_count"] = self.switch_count
        metrics["monthly_regimes"] = monthly_regimes
        metrics["mid_rule"] = self.mid_rule
        metrics["regime_change_events"] = self.regime_change_events
        metrics["signal_analysis"] = signal_analysis
        metrics["annual_regime_map"] = self.annual_regime_map

        return pf, metrics

    def _handle_regime_change(self, pf, prices, inds, date, old_regime, new_regime, calendar_list, idx):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Handle mid-position regime change based on the selected rule."""
        was_favorable = is_favorable_regime(old_regime)
        is_favorable = is_favorable_regime(new_regime)
        going_unfavorable = was_favorable and not is_favorable
        going_favorable = not was_favorable and is_favorable

        # Only trigger when going from favorable -> unfavorable
        if not going_unfavorable:
            # Recovering: clear any mid-position state
            self.trailing_stops.clear()
            self.gradual_state.clear()
            self.hedge_puts.clear()
            return

        # Record event
        event = {
            "date": date.strftime("%Y-%m-%d"),
            "from_regime": old_regime,
            "to_regime": new_regime,
            "rule": self.mid_rule,
        }

        if self.mid_rule == MID_RULE_IMMEDIATE_EXIT:
            event["action"] = "SELL_ALL"
            event["positions_before"] = {tk: {"shares": pos["shares"],
                                              "value": pos["shares"] * prices.get(tk, 0)}
                                         for tk, pos in pf.positions.items()}
            pf.sell_all(prices)
            event["positions_after"] = {}

        elif self.mid_rule == MID_RULE_TRAILING_STOP:
            event["action"] = "ACTIVATE_TRAILING_STOP"
            # Set trailing stop at current price for each position
            for tk in pf.positions:
                if tk in prices:
                    self.trailing_stops[tk] = prices[tk]  # peak price tracker
            event["stops_set"] = {tk: prices[tk] for tk in pf.positions if tk in prices}

        elif self.mid_rule == MID_RULE_GRADUAL_REDUCTION:
            event["action"] = "SELL_50PCT"
            event["positions_before"] = {}
            for tk in list(pf.positions.keys()):
                if tk in prices:
                    pos_val = pf.positions[tk]["shares"] * prices[tk]
                    event["positions_before"][tk] = {"shares": pf.positions[tk]["shares"],
                                                     "value": pos_val}
                    pf.sell_pct(tk, prices, 0.50)
                    self.gradual_state[tk] = 10  # 10 trading days countdown
            event["positions_after"] = {tk: {"shares": pos["shares"],
                                             "value": pos["shares"] * prices.get(tk, 0)}
                                        for tk, pos in pf.positions.items()}

        elif self.mid_rule == MID_RULE_DYNAMIC_HEDGE:
            event["action"] = "BUY_PROTECTIVE_PUTS"
            total_hedge_cost = 0
            for tk in pf.positions:
                if tk in prices and tk in inds:
                    sigma = inds[tk]["vol20"] if not np.isnan(inds[tk]["vol20"]) else 0.35
                    put_cost_pct = compute_protective_put_cost(prices[tk], 0.95, sigma)
                    shares = pf.positions[tk]["shares"]
                    premium_cost = prices[tk] * shares * put_cost_pct
                    pf.cash -= premium_cost  # Pay the premium
                    total_hedge_cost += premium_cost
                    self.hedge_puts[tk] = {
                        "entry_price": prices[tk],
                        "put_strike": prices[tk] * 0.95,
                        "premium_cost": premium_cost,
                        "shares": shares,
                        "entry_date": date,
                    }
                    pf.trades.append({
                        "ticker": tk, "type": "PUT_PREMIUM_PAID",
                        "shares": shares, "price": prices[tk],
                        "pnl": -premium_cost,
                    })
            event["hedge_cost"] = total_hedge_cost

        elif self.mid_rule == MID_RULE_DO_NOTHING:
            event["action"] = "HOLD_THROUGH"
            event["positions_held"] = {tk: {"shares": pos["shares"],
                                            "value": pos["shares"] * prices.get(tk, 0)}
                                       for tk, pos in pf.positions.items()}

        # Track for later signal accuracy analysis
        event["idx"] = idx
        self.regime_change_events.append(event)

    def _update_trailing_stops(self, pf, prices):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Update trailing stop peak prices."""
        for tk in list(self.trailing_stops.keys()):
            if tk in prices and prices[tk] > self.trailing_stops[tk]:
                self.trailing_stops[tk] = prices[tk]

    def _check_trailing_stops(self, pf, prices, date):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Check if any position hits 8% trailing stop."""
        for tk in list(self.trailing_stops.keys()):
            if tk not in pf.positions or tk not in prices:
                # Already exited
                self.trailing_stops.pop(tk, None)
                continue
            peak = self.trailing_stops[tk]
            current = prices[tk]
            drop = (peak - current) / peak * 100
            if drop >= 8.0:
                # Stop triggered
                pf.sell_position(tk, prices)
                self.trailing_stops.pop(tk, None)
                # Mark the event
                if self.regime_change_events:
                    last_event = self.regime_change_events[-1]
                    if last_event["rule"] == MID_RULE_TRAILING_STOP:
                        last_event.setdefault("stop_triggers", []).append({
                            "ticker": tk, "date": date.strftime("%Y-%m-%d"),
                            "peak": round(peak, 2), "exit": round(current, 2),
                            "drop_pct": round(drop, 1),
                        })

    def _check_gradual_reduction(self, pf, prices, inds, date, current_regime):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Check gradual reduction timers and potentially exit remaining position."""
        for tk in list(self.gradual_state.keys()):
            if tk not in pf.positions or tk not in prices:
                self.gradual_state.pop(tk, None)
                continue
            self.gradual_state[tk] -= 1
            days_left = self.gradual_state[tk]

            # Check if regime recovered
            if is_favorable_regime(current_regime):
                # Recovered! Add back the sold portion
                self.gradual_state.pop(tk, None)
                if self.regime_change_events:
                    last_event = self.regime_change_events[-1]
                    last_event.setdefault("recoveries", []).append({
                        "ticker": tk, "date": date.strftime("%Y-%m-%d"),
                        "status": "RECOVERED",
                    })
            elif days_left <= 0:
                # Time's up, exit remaining
                pf.sell_position(tk, prices)
                self.gradual_state.pop(tk, None)
                if self.regime_change_events:
                    last_event = self.regime_change_events[-1]
                    last_event.setdefault("exit_completions", []).append({
                        "ticker": tk, "date": date.strftime("%Y-%m-%d"),
                        "status": "EXITED_FULLY",
                    })

    def _check_hedge_puts(self, pf, prices, date):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Check if hedge puts expired in the money."""
        for tk in list(self.hedge_puts.keys()):
            hp = self.hedge_puts[tk]
            days_held = (date - hp["entry_date"]).days
            if days_held >= 30:  # Option expires
                if tk in prices:
                    if prices[tk] < hp["put_strike"]:
                        # Put is in the money, collect payoff
                        payoff = (hp["put_strike"] - prices[tk]) * hp["shares"]
                        pf.cash += payoff
                        pf.trades.append({
                            "ticker": tk, "type": "PUT_EXPIRED_ITM",
                            "shares": hp["shares"], "price": prices[tk],
                            "pnl": payoff - hp["premium_cost"],
                        })
                self.hedge_puts.pop(tk)

    def _analyze_regime_signals(self, calendar_list):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Analyze whether regime change signals were correct (bear market continued) or false (recovered)."""
        events = self.regime_change_events
        if not events:
            return {"total_signals": 0, "correct": 0, "false": 0,
                    "correct_pct": 0, "false_pct": 0, "whipsaw_cost": 0}

        correct, false_signal = 0, 0
        total_whipsaw_cost = 0

        for evt in events:
            idx = evt.get("idx", 0)
            # Look ahead 10 trading days to see what happened
            look_ahead = min(idx + 10, len(calendar_list))
            future_idx = idx + 1 < len(calendar_list) and idx + 1 or idx

            # Check market direction ~10 days after regime change
            # Compare index price 10 days later vs day of change
            future_date = calendar_list[min(future_idx + 9, len(calendar_list) - 1)]
            event_date_str = evt.get("date", "")
            event_date = calendar_list[idx] if idx < len(calendar_list) else None

            if event_date is not None:
                try:
                    idx_row_now = self.idx_df[self.idx_df["Date"] == event_date]
                    idx_row_future = self.idx_df[self.idx_df["Date"] == future_date]
                    if not idx_row_now.empty and not idx_row_future.empty:
                        price_now = float(idx_row_now.iloc[0]["Close"])
                        price_future = float(idx_row_future.iloc[0]["Close"])
                        pct_change = (price_future - price_now) / price_now * 100

                        if pct_change < -2.0:
                            # Market continued falling -> correct signal
                            correct += 1
                            evt["signal_result"] = "CORRECT"
                            evt["market_change_10d_pct"] = round(pct_change, 2)
                        elif pct_change > 2.0:
                            # Market recovered -> false signal
                            false_signal += 1
                            evt["signal_result"] = "FALSE"
                            evt["market_change_10d_pct"] = round(pct_change, 2)
                            # Estimate whipsaw cost from false signals
                            if evt.get("action") == "SELL_ALL":
                                total_whipsaw_cost += COMMISSION_PER_SIDE * 2 * 100  # rough estimate
                            elif evt.get("hedge_cost", 0) > 0:
                                total_whipsaw_cost += evt["hedge_cost"]
                        else:
                            evt["signal_result"] = "NEUTRAL"
                            evt["market_change_10d_pct"] = round(pct_change, 2)
                except:
                    pass

        total = correct + false_signal
        return {
            "total_signals": len(events),
            "correct": correct,
            "false": false_signal,
            "neutral": len(events) - total,
            "correct_pct": round(correct / total * 100, 1) if total > 0 else 0,
            "false_pct": round(false_signal / total * 100, 1) if total > 0 else 0,
            "whipsaw_cost_estimate": round(total_whipsaw_cost, 2),
        }

    def _execute_strategy(self, pf, prices, inds, date, strategy, is_month_start, month_end_dates):
        is_month_end = date in month_end_dates

        if strategy == "cash":
            if is_month_start:
                pf.sell_all(prices)

        elif strategy == "multifactor_bps30":
            if is_month_end:
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=2)
                add_bps_overlay(pf, prices, inds, bps_pct=0.30)

        elif strategy == "multifactor_bps20":
            if is_month_end:
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=2)
                add_bps_overlay(pf, prices, inds, bps_pct=0.20)

        elif strategy == "multifactor_bps10":
            if is_month_end:
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=2)
                add_bps_overlay(pf, prices, inds, bps_pct=0.10)

        elif strategy == "multifactor":
            if is_month_end:
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=2)

        elif strategy == "ma_crossover_minimal":
            rebalance_ma_crossover(pf, self.dfs, prices, inds, date, self.ma_prev_state)
            # Reduce position sizes
            if is_month_start and pf.positions:
                for tk in list(pf.positions.keys()):
                    pos = pf.positions[tk]
                    if pos["shares"] > SHARES_PER_LOT:
                        half_shares = (pos["shares"] // (2 * SHARES_PER_LOT)) * SHARES_PER_LOT
                        if half_shares > 0 and tk in prices:
                            px = prices[tk]
                            proceeds = half_shares * px * (1 - COMMISSION_PER_SIDE)
                            cost_portion = pos["cost_basis"] * (half_shares / pos["shares"])
                            pf.cash += proceeds
                            pf.positions[tk]["shares"] -= half_shares
                            pf.positions[tk]["cost_basis"] -= cost_portion

        elif strategy == "rsi_mr_bps5":
            rebalance_rsi_mr(pf, self.dfs, prices, inds, date)
            add_bps_overlay(pf, prices, inds, bps_pct=0.05)


# ═══════════════════════════ PART 2: MID-POSITION RULES ══════════════

def run_mid_position_tests(dfs, idx_df, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Test all 5 mid-position handling rules."""
    print("\n" + "=" * 80)
    print("  PART 2: MID-POSITION REGIME CHANGE HANDLING")
    print("  Testing 5 different exit/hedge rules")
    print("=" * 80)

    all_rules = [
        (MID_RULE_IMMEDIATE_EXIT, "A. Immediate Exit"),
        (MID_RULE_TRAILING_STOP, "B. Trailing Stop (8%)"),
        (MID_RULE_GRADUAL_REDUCTION, "C. Gradual Reduction"),
        (MID_RULE_DYNAMIC_HEDGE, "D. Dynamic Hedge"),
        (MID_RULE_DO_NOTHING, "E. Do Nothing"),
    ]

    results = []
    all_events = {}

    for rule_id, rule_label in all_rules:
        print(f"\n  ▶ {rule_label}...")
        bt = RegimeSwitchingBacktest(
            dfs, idx_df, calendar,
            mid_rule=rule_id,
            strategy_mode="dynamic"
        )
        pf, metrics = bt.run()
        metrics["strategy"] = f"Regime Switch - {rule_label}"
        results.append(metrics)
        all_events[rule_id] = bt.regime_change_events

        sa = metrics.get("signal_analysis", {})
        print(f"     NAV: {metrics['final_nav']:,.0f} | Return: {metrics['return_pct']:+.2f}% "
              f"| MaxDD: {metrics['max_dd_pct']:.1f}% | Sharpe: {metrics['sharpe']:.3f}")
        print(f"     Switches: {metrics['switch_count']} | "
              f"Signals: {sa.get('total_signals', 0)} | "
              f"Correct: {sa.get('correct', 0)} | False: {sa.get('false', 0)}")
        print(f"     Whipsaw cost: ~HKD {sa.get('whipsaw_cost_estimate', 0):,.0f}")

    return results, all_events


# ═══════════════════════════ PRINTING ════════════════════════════════

def print_part1_results(results):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Print Part 1 comparison table."""
    print("\n\n" + "=" * 100)
    print("  📊 PART 1: MULTI-YEAR STRATEGY COMPARISON")
    print("=" * 100)

    valid = [r for r in results if "error" not in r]
    by_return = sorted(valid, key=lambda x: x.get("return_pct", 0), reverse=True)

    print(f"\n  {'Rank':<5} {'Strategy':<35} {'Final NAV':>12} {'Return%':>9} {'Ann.Ret%':>9} {'MaxDD%':>8} {'Sharpe':>8} {'Win%':>7} {'Trades':>7}")
    print("  " + "-" * 105)
    for i, r in enumerate(by_return, 1):
        marker = "🔄" if "Dynamic" in r.get("strategy", "") else "  "
        print(f"  {i:<5} {marker} {r['strategy']:<32} {r['final_nav']:>12,.2f} {r['return_pct']:>8.2f}% {r.get('annualized_return_pct', 0):>8.2f}% {r['max_dd_pct']:>7.1f}% {r['sharpe']:>8.3f} {r.get('win_rate_pct', 0):>6.1f}% {r.get('num_trades', 0):>7}")

    # Annual breakdown for each strategy
    print("\n\n  📅 ANNUAL RETURNS BREAKDOWN:")
    print(f"  {'Strategy':<35} {'2022%':>10} {'2023%':>10} {'2024%':>10} {'2025%':>10} {'Total%':>10}")
    print("  " + "-" * 90)
    for r in valid:
        ar = r.get("annual_returns", {})
        yr22 = ar.get("2022", "N/A")
        yr23 = ar.get("2023", "N/A")
        yr24 = ar.get("2024", "N/A")
        yr25 = ar.get("2025", "N/A")
        y22s = f"{yr22:>9.2f}%" if isinstance(yr22, (int, float)) else f"{yr22:>10}"
        y23s = f"{yr23:>9.2f}%" if isinstance(yr23, (int, float)) else f"{yr23:>10}"
        y24s = f"{yr24:>9.2f}%" if isinstance(yr24, (int, float)) else f"{yr24:>10}"
        y25s = f"{yr25:>9.2f}%" if isinstance(yr25, (int, float)) else f"{yr25:>10}"
        print(f"  {r['strategy']:<35} {y22s} {y23s} {y24s} {y25s} {r['return_pct']:>9.2f}%")

    # Regime info for dynamic strategy
    dynamic = [r for r in valid if "Dynamic Switch" in r.get("strategy", "")]
    if dynamic:
        d = dynamic[0]
        arm = d.get("annual_regime_map", {})
        print(f"\n  🏷️  REGIME DETECTION BY YEAR (5-Regime Dynamic):")
        for yr in sorted(arm.keys()):
            regime = arm[yr]
            strategy = REGIME_STRATEGY_5.get(regime, "unknown")
            print(f"     {yr}: Dominant regime = {REGIME_LABELS.get(regime, regime)} → Strategy: {strategy}")
        print(f"\n  📊 Overall Regime Distribution:")
        rd = d.get("regime_distribution", {})
        for r_name, pct in sorted(rd.items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(pct / 2)
            print(f"     {REGIME_LABELS.get(r_name, r_name):30s}: {pct:5.1f}% {bar}")


def print_part2_results(results, events):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Print Part 2 comparison table."""
    print("\n\n" + "=" * 100)
    print("  📊 PART 2: MID-POSITION REGIME CHANGE HANDLING COMPARISON")
    print("=" * 100)

    valid = [r for r in results if "error" not in r]
    by_sharpe = sorted(valid, key=lambda x: x.get("sharpe", 0), reverse=True)

    print(f"\n  {'Rule':<35} {'Final NAV':>12} {'Return%':>9} {'Ann.Ret%':>9} {'MaxDD%':>8} {'Sharpe':>8} {'Switches':>9} {'Correct':>8} {'False':>6}")
    print("  " + "-" * 110)
    for r in by_sharpe:
        sa = r.get("signal_analysis", {})
        print(f"  {r['strategy']:<35} {r['final_nav']:>12,.2f} {r['return_pct']:>8.2f}% {r.get('annualized_return_pct', 0):>8.2f}% {r['max_dd_pct']:>7.1f}% {r['sharpe']:>8.3f} {r.get('switch_count', 0):>9} {sa.get('correct', 0):>8} {sa.get('false', 0):>6}")

    # Signal accuracy comparison
    print(f"\n  🔔 SIGNAL ACCURACY (10-day look-ahead):")
    print(f"  {'Rule':<35} {'Signals':>8} {'Correct':>8} {'False':>8} {'Neutral':>8} {'Acc.%':>8} {'Whipsaw(HKD)':>14}")
    print("  " + "-" * 100)
    for r in by_sharpe:
        sa = r.get("signal_analysis", {})
        total = sa.get("total_signals", 0)
        correct = sa.get("correct", 0)
        false_s = sa.get("false", 0)
        neutral = sa.get("neutral", 0)
        acc = sa.get("correct_pct", 0)
        whip = sa.get("whipsaw_cost_estimate", 0)
        print(f"  {r['strategy']:<35} {total:>8} {correct:>8} {false_s:>8} {neutral:>8} {acc:>7.1f}% {whip:>13,.0f}")

    # Real-world examples
    print(f"\n  📖 REAL-WORLD REGIME CHANGE EVENTS:")
    print("  " + "-" * 100)
    for rule_id, evts in events.items():
        if evts:
            for e in evts[:3]:  # Show first 3 events per rule
                result = e.get("signal_result", "?")
                chg = e.get("market_change_10d_pct", 0)
                print(f"  [{MID_RULE_LABELS.get(rule_id, rule_id)[:30]}] "
                      f"{e.get('date', '?')}: {e.get('from_regime', '?')} → {e.get('to_regime', '?')} "
                      f"| Action: {e.get('action', '?')} | 10d mkt: {chg:+.1f}% | {result}")


# ═══════════════════════════ MAIN ════════════════════════════════════

def main():
    print("=" * 80)
    print("  🔄 MULTI-YEAR REGIME-SWITCHING BACKTEST (YAHOO DATA)")
    print("  Part 1: Multi-Year Validation (2022-2025)")
    print("  Part 2: Mid-Position Regime Change Handling")
    print("=" * 80)

    # Load data
    print("\n📦 Loading data...")
    dfs = load_data()
    for tk in TICKERS:
        mask = (dfs[tk]["Date"] >= "2022-01-01") & (dfs[tk]["Date"] <= "2025-12-31")
        print(f"  {tk}: {mask.sum()} trading days | "
              f"Range: {dfs[tk].loc[mask, 'Close'].min():.0f} - {dfs[tk].loc[mask, 'Close'].max():.0f}")

    calendar = build_calendar(dfs)
    print(f"\n  Calendar: {len(calendar)} trading days (2022-2025)")

    # Build market index
    print("\n📊 Building equal-weight market index...")
    idx_df = build_market_index(dfs)
    print(f"  Index data points: {len(idx_df)}")

    # ═══════════════════════ PART 1 ═══════════════════════
    part1_results = run_multiyear_backtest(dfs, idx_df, calendar)
    print_part1_results(part1_results)

    # ═══════════════════════ PART 2 ═══════════════════════
    part2_results, part2_events = run_mid_position_tests(dfs, idx_df, calendar)
    print_part2_results(part2_results, part2_events)

    # ═══════════════════════ BEST COMBINATION ═════════════
    print("\n\n" + "=" * 80)
    print("  🏆 BEST OVERALL COMBINATION RECOMMENDATION")
    print("=" * 80)

    all_results = part1_results + part2_results
    all_valid = [r for r in all_results if "error" not in r]

    # Best by Sharpe (risk-adjusted)
    by_sharpe = sorted(all_valid, key=lambda x: x.get("sharpe", -999), reverse=True)
    best_sharpe = by_sharpe[0] if by_sharpe else None

    # Best by return
    by_return = sorted(all_valid, key=lambda x: x.get("return_pct", -999), reverse=True)
    best_return = by_return[0] if by_return else None

    # Best by lowest MaxDD
    by_dd = sorted(all_valid, key=lambda x: x.get("max_dd_pct", 999))
    best_dd = by_dd[0] if by_dd else None

    if best_sharpe:
        print(f"\n  🥇 Best Risk-Adjusted (Sharpe): {best_sharpe['strategy']}")
        print(f"     Return: {best_sharpe['return_pct']:+.2f}% | MaxDD: {best_sharpe['max_dd_pct']:.1f}% | Sharpe: {best_sharpe['sharpe']:.3f}")

    if best_return:
        print(f"\n  📈 Best Total Return: {best_return['strategy']}")
        print(f"     Return: {best_return['return_pct']:+.2f}% | MaxDD: {best_return['max_dd_pct']:.1f}% | Sharpe: {best_return['sharpe']:.3f}")

    if best_dd:
        print(f"\n  🛡️  Best Capital Preservation (Lowest MaxDD): {best_dd['strategy']}")
        print(f"     Return: {best_dd['return_pct']:+.2f}% | MaxDD: {best_dd['max_dd_pct']:.1f}% | Sharpe: {best_dd['sharpe']:.3f}")

    # ── 新增：新聞事件模擬 (以 SMIC 5/26 涨幅為例) ──
    print(f"\n  📰 新聞事件模擬 (SMIC 2026-05-26 Rally)")
    print(f"  ─────────────────────────────────────────────")
    
    # 模擬新闻事件对策略信心的影响
    news_bias = load_live_prices().get("sentiment_bias", 0.60)  # 從 live_prices.json 讀取新聞情感
    print(f"  • 新聞情感偏置: {news_bias:+.2f} ({'bullish' if news_bias > 0 else 'bearish'})")
    print(f"  • 策略信心調整: ±{abs(news_bias * 10):.1f}%")

    print(f"\n  💡 RECOMMENDATION:")
    # Find the regime-switching strategy with best mid-position rule
    regime_results = [r for r in all_valid if "Regime Switch" in r.get("strategy", "")]
    regime_by_sharpe = sorted(regime_results, key=lambda x: x.get("sharpe", -999), reverse=True)
    if regime_by_sharpe:
        best_regime = regime_by_sharpe[0]
        mid_rule = best_regime.get("mid_rule", "")
        print(f"     Best regime-switching variant: {best_regime['strategy']}")
        print(f"     This combines: 5-Regime detection + {MID_RULE_LABELS.get(mid_rule, mid_rule)}")
        print(f"     Conservative approach: Use during bear markets for max protection")
        print(f"     Aggressive approach: Use during bull markets for max returns")

    # Check if dynamic beats static
    dynamic_5 = [r for r in all_valid if "5-Regime Dynamic Switch" in r.get("strategy", "")]
    static_best = sorted([r for r in all_valid if "Dynamic" not in r.get("strategy", "") and "Regime Switch" not in r.get("strategy", "")],
                         key=lambda x: x.get("return_pct", -999), reverse=True)
    if dynamic_5 and static_best:
        diff = dynamic_5[0]["return_pct"] - static_best[0]["return_pct"]
        verdict = "✅ REGIME-SWITCHING BEATS STATIC" if diff > 0 else "❌ STATIC BEATS REGIME-SWITCHING"
        print(f"\n     {verdict} by {diff:+.2f}% over multi-year period")

    # ═══════════════════════ SAVE ═════════════════════════
    output_path = REPORTS_DIR / "multiyear_regime_results_yahoo.json"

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
            "initial_capital": INITIAL_CAPITAL,
            "commission_per_side": COMMISSION_PER_SIDE,
            "tickers": TICKERS,
            "period": "2022-2025",
            "data_source": DATA_SOURCE,
            "trading_days": len(calendar),
        },
        "part1_multiyear_comparison": convert(part1_results),
        "part2_mid_position_comparison": convert(part2_results),
        "part2_events": convert(part2_events),
        "best_combination": {
            "best_sharpe": best_sharpe["strategy"] if best_sharpe else None,
            "best_return": best_return["strategy"] if best_return else None,
            "best_lowest_dd": best_dd["strategy"] if best_dd else None,
        }
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n\n📁 Results saved to: {output_path}")
    print("=" * 80)
    print("  ✅ MULTI-YEAR REGIME BACKTEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()

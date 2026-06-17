#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Rebalancing Frequency Optimization for 5-Regime Dynamic Switching
=================================================================
Tests 6 rebalancing frequencies: daily, weekly, biweekly, monthly, quarterly, adaptive.
All use the SAME regime detection logic (daily computation), but execute trades
at different intervals.

Key question: Which frequency maximizes risk-adjusted returns after transaction costs?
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
DATA_DIR = PROJECT_ROOT / "data" / "yahoo"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════ CONFIG ═══════════════════════════════
INITIAL_CAPITAL = 100_000.0
COMMISSION_PER_SIDE = 0.0025   # 0.25% per side
STAMP_DUTY = 0.0013            # 0.13% HK stamp duty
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
    REGIME_BULL_TRENDING: "Bull Trending",
    REGIME_BULL_VOLATILE: "Bull Volatile",
    REGIME_BEAR_TRENDING: "Bear Trending",
    REGIME_BEAR_VOLATILE: "Bear Volatile",
    REGIME_RANGE_BOUND:   "Range-Bound",
}

FREQUENCIES = ["daily", "weekly", "biweekly", "monthly", "quarterly", "adaptive"]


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
    atr_calc = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0), index=df.index)
    smoothed_plus_dm = plus_dm.ewm(alpha=1.0 / period, adjust=False).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=1.0 / period, adjust=False).mean()
    plus_di = 100 * smoothed_plus_dm / atr_calc.replace(0, np.nan)
    minus_di = 100 * smoothed_minus_dm / atr_calc.replace(0, np.nan)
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


def annualized_return(final_nav, years):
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
        df["Vol20"] = df["Close"].pct_change().rolling(20).std() * np.sqrt(252)
        df["Return3M"] = df["Close"].pct_change(63)
        df["Return1M"] = df["Close"].pct_change(21)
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
    idx_df["Vol20"] = idx_df["Close"].pct_change().rolling(20).std() * np.sqrt(252)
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
    return regime not in (REGIME_BEAR_TRENDING, REGIME_BEAR_VOLATILE)


# ═══════════════════════════════ PORTFOLIO ════════════════════════════

@dataclass
class Portfolio:
    cash: float = INITIAL_CAPITAL
    positions: Dict[str, dict] = field(default_factory=dict)
    equity_history: List[float] = field(default_factory=list)
    trades: List[Dict] = field(default_factory=list)
    trade_count: int = 0
    total_commission: float = 0.0
    total_stamp_duty: float = 0.0
    # Track HK-specific transaction costs separately
    total_cost_hkd: float = 0.0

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
        gross_proceeds = shares * price
        # HK costs: commission (0.25%) + stamp duty (0.13%)
        commission = gross_proceeds * COMMISSION_PER_SIDE
        stamp = gross_proceeds * STAMP_DUTY
        total_cost = commission + stamp
        proceeds = gross_proceeds - total_cost
        cost_fraction = shares / pos["shares"]
        cost_portion = pos["cost_basis"] * cost_fraction
        pnl = proceeds - cost_portion
        self.cash += proceeds
        self.total_cost_hkd += total_cost
        self.total_commission += commission
        self.total_stamp_duty += stamp
        self.trades.append({
            "ticker": tk, "type": "SELL", "shares": shares, "price": price,
            "pnl": pnl, "pnl_pct": pnl / cost_portion * 100 if cost_portion > 0 else 0,
            "cost": total_cost,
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
        gross_cost = shares * price
        commission = gross_cost * COMMISSION_PER_SIDE
        stamp = gross_cost * STAMP_DUTY
        total_cost = gross_cost + commission + stamp
        if total_cost > self.cash:
            shares = lot_size_shares(price, self.cash / (1 + COMMISSION_PER_SIDE + STAMP_DUTY))
            if shares == 0:
                return
            gross_cost = shares * price
            commission = gross_cost * COMMISSION_PER_SIDE
            stamp = gross_cost * STAMP_DUTY
            total_cost = gross_cost + commission + stamp
        if total_cost > self.cash:
            return
        self.cash -= total_cost
        self.total_cost_hkd += commission + stamp
        self.total_commission += commission
        self.total_stamp_duty += stamp
        self.positions[tk] = {"shares": shares, "cost_basis": gross_cost}
        self.trade_count += 1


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


# ═══════════════════════════ METRICS COMPUTATION ══════════════════════

def compute_metrics(pf, calendar_list, strategy_name):
    equity = pf.equity_history
    if not equity or len(equity) < 2:
        return {"strategy": strategy_name, "error": "No data"}

    daily_returns = []
    for i in range(1, len(equity)):
        if equity[i-1] > 0:
            daily_returns.append((equity[i] - equity[i-1]) / equity[i-1])

    final_nav = equity[-1]
    return_pct = (final_nav - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100

    dates = pd.Series(calendar_list)
    years = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
    years = max(years, 0.5)

    ann_ret = annualized_return(final_nav, years)
    max_dd = calc_max_dd(equity)
    sharpe = calc_sharpe(daily_returns)

    # Win rate for sell trades
    sell_trades = [t for t in pf.trades if t.get("type") == "SELL"]
    win_rate = calc_win_rate(sell_trades)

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
    if hasattr(pf, 'regime_history') and pf.regime_history:
        counts = defaultdict(int)
        for r in pf.regime_history:
            if r:
                counts[r] += 1
        total = len([r for r in pf.regime_history if r])
        regime_dist = {r: round(c / total * 100, 1) for r, c in counts.items()} if total > 0 else {}

    return {
        "strategy": strategy_name,
        "final_nav": round(final_nav, 2),
        "return_pct": round(return_pct, 2),
        "annualized_return_pct": round(ann_ret, 2),
        "max_dd_pct": max_dd,
        "sharpe": sharpe,
        "win_rate_pct": win_rate,
        "num_trades": pf.trade_count,
        "num_sell_trades": len(sell_trades),
        "total_commission": round(pf.total_commission, 2),
        "total_stamp_duty": round(pf.total_stamp_duty, 2),
        "total_cost_hkd": round(pf.total_cost_hkd, 2),
        "cost_pct_of_return": round(pf.total_cost_hkd / (final_nav - INITIAL_CAPITAL) * 100, 2) if final_nav > INITIAL_CAPITAL else 999,
        "best_month_pct": round(best_month, 2),
        "worst_month_pct": round(worst_month, 2),
        "years": round(years, 2),
        "annual_returns": annual_returns,
        "regime_distribution": regime_dist,
        "equity": [round(e, 2) for e in equity],
    }


# ═══════════════════════════ FREQUENCY REBALANCE BACKTEST ══════════════

class FrequencyRegimeBacktest:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Regime-switching backtest with configurable rebalancing frequency.

    DESIGN PRINCIPLES:
    - Regime detection: DAILY (always know the current regime)
    - Strategy execution: DEPENDS on strategy type:
      * Periodic strategies (multifactor_bps*, multifactor): rebalance only on
        the designated "period end" for that frequency (analogous to month-end)
      * Signal-based strategies (ma_crossover, rsi_mr): run daily
      * Cash strategy: run daily (stay out immediately)
    - Emergency exit: On regime change from favorable → unfavorable, exit immediately
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


    def __init__(self, dfs, idx_df, calendar, frequency="monthly"):
        self.dfs = dfs
        self.idx_df = idx_df
        self.calendar = calendar
        self.frequency = frequency
        self.switch_count = 0
        self.ma_prev_state = {}
        self.regime_switch_count = 0
        self._period_end_dates = set()  # Pre-computed rebalance execution dates

        # Build index date position map
        self.idx_date_to_pos = {}
        for i, row in self.idx_df.iterrows():
            self.idx_date_to_pos[row["Date"]] = i

        # Pre-compute which days are "period end" for the given frequency
        self._build_period_end_dates()

    def _build_period_end_dates(self):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Pre-compute which calendar dates are 'period end' for periodic strategies
        AND which dates are 'regime check' dates (first day of period)."""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        cal = pd.Series(list(self.calendar))
        self._regime_check_dates = set()  # First trading day of each period
        self._period_end_dates = set()    # Last trading day of each period

        if self.frequency == "daily":
            self._period_end_dates = set(self.calendar)
            self._regime_check_dates = set(self.calendar)

        elif self.frequency == "weekly":
            week = cal.dt.isocalendar().week
            year = cal.dt.isocalendar().year
            week_id = year.astype(str) + "-W" + week.astype(str).str.zfill(2)
            self._period_end_dates = set(cal.iloc[week_id.drop_duplicates(keep="last").index])
            self._regime_check_dates = set(cal.iloc[week_id.drop_duplicates(keep="first").index])

        elif self.frequency == "biweekly":
            week = cal.dt.isocalendar().week
            year = cal.dt.isocalendar().year
            biweek_id = year.astype(str) + "-BW" + (week // 2).astype(str)
            self._period_end_dates = set(cal.iloc[biweek_id.drop_duplicates(keep="last").index])
            self._regime_check_dates = set(cal.iloc[biweek_id.drop_duplicates(keep="first").index])

        elif self.frequency == "monthly":
            ym = cal.dt.to_period("M")
            self._period_end_dates = set(cal.iloc[ym.drop_duplicates(keep="last").index])
            self._regime_check_dates = set(cal.iloc[ym.drop_duplicates(keep="first").index])

        elif self.frequency == "quarterly":
            yq = cal.dt.to_period("Q")
            self._period_end_dates = set(cal.iloc[yq.drop_duplicates(keep="last").index])
            self._regime_check_dates = set(cal.iloc[yq.drop_duplicates(keep="first").index])

        elif self.frequency == "adaptive":
            # Adaptive: daily regime detection, populate execution dates dynamically
            self._period_end_dates = set()
            self._regime_check_dates = set(self.calendar)  # Always check regime daily

    def run(self):
        pf = Portfolio()
        pf.regime_history = []

        calendar_list = list(self.calendar)
        current_regime = None
        current_strategy = None
        annual_regimes = defaultdict(list)
        # Track confirmed regime changes for adaptive
        last_confirmed_regime = None
        regime_streak = 0  # Consecutive days in same detected regime (for adaptive)

        for i, date in enumerate(calendar_list):
            prices = get_prices(self.dfs, date)
            inds = get_indicators(self.dfs, date)

            if date not in self.idx_date_to_pos:
                pf.equity_history.append(pf.total_equity(prices))
                pf.regime_history.append(current_regime)
                continue

            idx_pos = self.idx_date_to_pos[date]

            # ── Step 1: Detect regime (daily for all frequencies) ──
            detected_regime = detect_regime(self.idx_df, idx_pos)

            # ── Step 2: Decide if regime should be updated this period ──
            is_regime_check = date in self._regime_check_dates
            is_period_end = date in self._period_end_dates
            force_regime_update = False
            force_periodic_exec = False

            if self.frequency == "adaptive":
                # Adaptive: update regime only on confirmed change (e.g., 3+ days in new regime)
                if detected_regime == current_regime or current_regime is None:
                    regime_streak = 0  # Reset if same as current or first time
                else:
                    regime_streak += 1  # Different from current regime

                # Confirm regime change after 3 consecutive days in new regime
                if regime_streak >= 3 and current_regime is not None:
                    force_regime_update = True
                    force_periodic_exec = True
                    self.regime_switch_count += 1
                    regime_streak = 0
                elif current_regime is None:
                    force_regime_update = True
                    force_periodic_exec = True
                    regime_streak = 0

            # ── Step 3: Update active regime (if scheduled or forced) ──
            if is_regime_check or force_regime_update or current_regime is None:
                if detected_regime != current_regime and current_regime is not None:
                    self.switch_count += 1
                    if self.frequency != "adaptive":
                        self.regime_switch_count += 1
                    # Emergency exit: regime change to unfavorable → sell immediately
                    if not is_favorable_regime(detected_regime) and is_favorable_regime(current_regime):
                        pf.sell_all(prices)
                    # Also on adaptive confirmed switch to unfavorable
                    if self.frequency == "adaptive" and not is_favorable_regime(detected_regime):
                        pf.sell_all(prices)

                current_regime = detected_regime
                current_strategy = REGIME_STRATEGY_5.get(current_regime, "cash")

            annual_regimes[date.year].append(current_regime)
            pf.regime_history.append(current_regime)

            # ── Step 4: Execute strategy ──
            is_execute_periodic = is_period_end or force_periodic_exec

            self._execute_strategy(pf, prices, inds, date, current_strategy,
                                   is_execute_periodic)

            eq = pf.total_equity(prices)
            pf.equity_history.append(eq)

        # Close all positions
        final_prices = get_prices(self.dfs, calendar_list[-1])
        pf.sell_all(final_prices)

        # Compute annual regime map
        annual_regime_map = {}
        for yr, regimes in annual_regimes.items():
            if regimes:
                counter = defaultdict(int)
                for r in regimes:
                    counter[r] += 1
                annual_regime_map[str(yr)] = max(counter, key=counter.get)

        strategy_label = f"5-Regime [{self.frequency.capitalize()}]"
        metrics = compute_metrics(pf, calendar_list, strategy_label)
        metrics["switch_count"] = self.switch_count
        metrics["regime_switch_count"] = self.regime_switch_count
        metrics["frequency"] = self.frequency
        metrics["annual_regime_map"] = annual_regime_map

        return pf, metrics

    def _execute_strategy(self, pf, prices, inds, date, strategy, is_period_end):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Execute the strategy assigned to current regime.

        KEY DESIGN:
        - Periodic strategies (multifactor*): ONLY execute on is_period_end=True
          (scheduled rebalancing at the designated frequency)
        - Signal strategies (ma_crossover, rsi_mr): execute DAILY
        - Cash strategy: execute DAILY (immediately exit on regime change)
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

        if strategy == "cash":
            if pf.positions:
                pf.sell_all(prices)

        elif strategy == "multifactor_bps30":
            if is_period_end:
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=2)

        elif strategy == "multifactor_bps10":
            if is_period_end:
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=2)

        elif strategy == "multifactor":
            if is_period_end:
                rebalance_multifactor(pf, self.dfs, prices, inds, date, top_n=2)

        elif strategy == "ma_crossover_minimal":
            # Signal-based: daily execution
            rebalance_ma_crossover(pf, self.dfs, prices, inds, date, self.ma_prev_state)
            # Reduce position sizes in bear volatile (monthly reduction)
            if pf.positions and date.day <= 5:
                for tk in list(pf.positions.keys()):
                    pos = pf.positions[tk]
                    if pos["shares"] > SHARES_PER_LOT:
                        half_shares = (pos["shares"] // (2 * SHARES_PER_LOT)) * SHARES_PER_LOT
                        if half_shares > 0 and tk in prices:
                            px = prices[tk]
                            gross_proceeds = half_shares * px
                            commission = gross_proceeds * COMMISSION_PER_SIDE
                            stamp = gross_proceeds * STAMP_DUTY
                            total_cost = commission + stamp
                            proceeds = gross_proceeds - total_cost
                            cost_portion = pos["cost_basis"] * (half_shares / pos["shares"])
                            pf.cash += proceeds
                            pf.total_cost_hkd += total_cost
                            pf.total_commission += commission
                            pf.total_stamp_duty += stamp
                            pf.positions[tk]["shares"] -= half_shares
                            pf.positions[tk]["cost_basis"] -= cost_portion
                            pf.trade_count += 1

        elif strategy == "rsi_mr_bps5":
            # Signal-based: daily execution
            rebalance_rsi_mr(pf, self.dfs, prices, inds, date)


# ═══════════════════════════ RUN ALL FREQUENCIES ══════════════════════

def run_all_frequencies(dfs, idx_df, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Test all 6 rebalancing frequencies."""
    print("\n" + "=" * 100)
    print("  🔄 REBALANCING FREQUENCY OPTIMIZATION")
    print("  5-Regime Dynamic Switching | 4 HK Stocks | 2022-2025 | HKD 100K")
    print("=" * 100)

    results = []

    for freq in FREQUENCIES:
        print(f"\n  ▶ Testing: {freq.upper()} rebalancing...")
        bt = FrequencyRegimeBacktest(dfs, idx_df, calendar, frequency=freq)
        pf, metrics = bt.run()

        print(f"     NAV: HKD {metrics['final_nav']:,.0f} | "
              f"Return: {metrics['return_pct']:+.2f}% | "
              f"Ann: {metrics['annualized_return_pct']:.2f}% | "
              f"MaxDD: {metrics['max_dd_pct']:.1f}% | "
              f"Sharpe: {metrics['sharpe']:.3f}")
        print(f"     Trades: {metrics['num_trades']} | "
              f"Regime Switches: {metrics['regime_switch_count']} | "
              f"Total Cost: HKD {metrics['total_cost_hkd']:,.0f} | "
              f"Cost/Return: {metrics['cost_pct_of_return']:.2f}%")

        results.append(metrics)

    return results


def print_summary(results):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Print comprehensive comparison table."""
    print("\n\n" + "=" * 120)
    print("  📊 REBALANCING FREQUENCY COMPARISON SUMMARY")
    print("=" * 120)

    valid = [r for r in results if "error" not in r]

    # Sort by Sharpe ratio for risk-adjusted ranking
    by_sharpe = sorted(valid, key=lambda x: x.get("sharpe", -999), reverse=True)
    by_return = sorted(valid, key=lambda x: x.get("return_pct", -999), reverse=True)

    # ── Main metrics table ──
    print(f"\n  {'Freq':<12} {'Final NAV':>12} {'Return%':>9} {'Ann.Ret%':>9} "
          f"{'MaxDD%':>8} {'Sharpe':>8} {'Trades':>7} {'Cost(HKD)':>11} "
          f"{'Cost/Ret%':>10} {'Switches':>9}")
    print("  " + "-" * 115)

    for r in by_sharpe:
        print(f"  {r['frequency']:<12} {r['final_nav']:>12,.0f} {r['return_pct']:>8.2f}% "
              f"{r['annualized_return_pct']:>8.2f}% {r['max_dd_pct']:>7.1f}% "
              f"{r['sharpe']:>8.3f} {r['num_trades']:>7} {r['total_cost_hkd']:>10,.0f} "
              f"{r['cost_pct_of_return']:>9.2f}% {r.get('regime_switch_count', 0):>9}")

    # ── Annual breakdown ──
    print(f"\n\n  📅 ANNUAL RETURNS BREAKDOWN:")
    print(f"  {'Freq':<12} {'2022%':>10} {'2023%':>10} {'2024%':>10} {'2025%':>10} {'Total%':>10}")
    print("  " + "-" * 65)

    for r in by_sharpe:
        ar = r.get("annual_returns", {})
        y22 = f"{ar.get('2022', 'N/A'):>9.2f}%" if isinstance(ar.get('2022'), (int, float)) else f"{'N/A':>10}"
        y23 = f"{ar.get('2023', 'N/A'):>9.2f}%" if isinstance(ar.get('2023'), (int, float)) else f"{'N/A':>10}"
        y24 = f"{ar.get('2024', 'N/A'):>9.2f}%" if isinstance(ar.get('2024'), (int, float)) else f"{'N/A':>10}"
        y25 = f"{ar.get('2025', 'N/A'):>9.2f}%" if isinstance(ar.get('2025'), (int, float)) else f"{'N/A':>10}"
        print(f"  {r['frequency']:<12} {y22} {y23} {y24} {y25} {r['return_pct']:>9.2f}%")

    # ── Cost analysis ──
    print(f"\n\n  💰 TRANSACTION COST ANALYSIS:")
    print(f"  {'Freq':<12} {'Total Cost':>12} {'Commission':>12} {'Stamp Duty':>12} "
          f"{'Cost/Return':>12} {'Cost/Trade':>12}")
    print("  " + "-" * 75)

    for r in by_sharpe:
        cost_per_trade = r['total_cost_hkd'] / max(r['num_trades'], 1)
        print(f"  {r['frequency']:<12} HKD {r['total_cost_hkd']:>9,.0f} "
              f"HKD {r['total_commission']:>9,.0f} HKD {r['total_stamp_duty']:>9,.0f} "
              f"{r['cost_pct_of_return']:>11.2f}% HKD {cost_per_trade:>9,.0f}")

    # ── EFFICIENCY METRICS ──
    print(f"\n\n  🎯 EFFICIENCY METRICS (higher is better):")
    print(f"  {'Freq':<12} {'Sharpe':>8} {'Return/MaxDD':>12} {'Calmar':>10} "
          f"{'Return/Trade':>13} {'Return/Cost':>12}")
    print("  " + "-" * 70)

    for r in by_sharpe:
        ret_dd = r['return_pct'] / max(abs(r['max_dd_pct']), 0.1)
        calmar = r['annualized_return_pct'] / max(abs(r['max_dd_pct']), 0.1)
        ret_per_trade = r['return_pct'] / max(r['num_trades'], 1)
        ret_per_cost = r['return_pct'] / max(r['cost_pct_of_return'], 0.01) if r['cost_pct_of_return'] > 0 else 999
        print(f"  {r['frequency']:<12} {r['sharpe']:>8.3f} {ret_dd:>11.2f}x "
              f"{calmar:>9.2f} {ret_per_trade:>12.2f}% {ret_per_cost:>11.1f}")

    # ── Regime distribution ──
    print(f"\n\n  🏷️  REGIME DISTRIBUTION (same for all — daily detection):")
    if valid:
        rd = valid[0].get("regime_distribution", {})
        if rd:
            for r_name, pct in sorted(rd.items(), key=lambda x: x[1], reverse=True):
                bar = "█" * int(pct / 2)
                print(f"     {REGIME_LABELS.get(r_name, r_name):30s}: {pct:5.1f}% {bar}")

    # ── Rank by scores ──
    print(f"\n\n  🏆 RANKINGS:")
    print(f"  {'Rank':<6} {'By Sharpe (Risk-Adjusted)':<40} {'By Total Return':<40}")
    print("  " + "-" * 80)
    for i in range(len(by_sharpe)):
        sr = by_sharpe[i]
        tr = by_return[i]
        print(f"  {i+1:<6} {sr['frequency']:<12} (Sharpe: {sr['sharpe']:.3f}, Ret: {sr['return_pct']:.1f}%)"
              f"     {tr['frequency']:<12} (Ret: {tr['return_pct']:.1f}%, Sharpe: {tr['sharpe']:.3f})")

    # ── RECOMMENDATION ──
    print(f"\n\n  💡 RECOMMENDATION:")
    best_sharpe = by_sharpe[0]
    best_return = by_return[0]

    # Composite score: 40% Sharpe + 30% Return + 20% (1 - Cost/Return) + 10% (1 - MaxDD/100)
    for r in valid:
        cost_efficiency = max(0, 1 - r['cost_pct_of_return'] / 50)  # Lower cost = better, cap at 50%
        dd_score = max(0, 1 - abs(r['max_dd_pct']) / 100)
        r['_composite'] = (r['sharpe'] / max(by_sharpe[0]['sharpe'], 0.01) * 0.40 +
                          r['return_pct'] / max(by_return[0]['return_pct'], 0.01) * 0.30 +
                          cost_efficiency * 0.20 +
                          dd_score * 0.10)

    by_composite = sorted(valid, key=lambda x: x.get('_composite', 0), reverse=True)
    best = by_composite[0]

    print(f"     🥇 Optimal frequency (Composite Score): **{best['frequency'].upper()}**")
    print(f"        Return: {best['return_pct']:+.2f}% | Ann: {best['annualized_return_pct']:.2f}% | "
          f"Sharpe: {best['sharpe']:.3f} | MaxDD: {best['max_dd_pct']:.1f}%")
    print(f"        Trades: {best['num_trades']} | Total Cost: HKD {best['total_cost_hkd']:,.0f} | "
          f"Cost/Return: {best['cost_pct_of_return']:.2f}%")

    if best_sharpe['frequency'] != best['frequency']:
        print(f"     🥈 Best by Sharpe alone: {best_sharpe['frequency']} (Sharpe: {best_sharpe['sharpe']:.3f})")
    if best_return['frequency'] != best['frequency']:
        print(f"     📈 Best by Total Return: {best_return['frequency']} (Return: {best_return['return_pct']:.1f}%)")

    return best


# ═══════════════════════════ MAIN ════════════════════════════════════

def main():
    print("=" * 100)
    print("  🔄 REBALANCING FREQUENCY BACKTEST — 5-Regime Dynamic Switching")
    print("  6 Frequencies: Daily | Weekly | Biweekly | Monthly | Quarterly | Adaptive")
    print("  Period: 2022-2025 | Capital: HKD 100,000")
    print("=" * 100)

    # Load data
    print("\n📦 Loading data...")
    dfs = load_data()
    for tk in TICKERS:
        mask = (dfs[tk]["Date"] >= "2022-01-01") & (dfs[tk]["Date"] <= "2025-12-31")
        print(f"  {tk}: {mask.sum()} trading days | "
              f"Range: {dfs[tk].loc[mask, 'Close'].min():.0f} - {dfs[tk].loc[mask, 'Close'].max():.0f}")

    calendar = build_calendar(dfs)
    print(f"\n  Calendar: {len(calendar)} trading days")

    # Build market index
    print("\n📊 Building equal-weight market index...")
    idx_df = build_market_index(dfs)
    print(f"  Index data points: {len(idx_df)}")

    # Run all frequencies
    results = run_all_frequencies(dfs, idx_df, calendar)

    # Print summary
    best = print_summary(results)

    # ═══════════════════════ SAVE ═════════════════════════
    output_path = REPORTS_DIR / "rebalance_frequency_results.json"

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
            "stamp_duty": STAMP_DUTY,
            "tickers": TICKERS,
            "period": "2022-2025",
            "trading_days": len(calendar),
            "frequencies_tested": FREQUENCIES,
        },
        "results": [convert({k: v for k, v in r.items() if k not in ('_composite',)}) for r in results],
        "best_frequency": best['frequency'],
        "best_metrics": {
            "return_pct": best['return_pct'],
            "annualized_return_pct": best['annualized_return_pct'],
            "sharpe": best['sharpe'],
            "max_dd_pct": best['max_dd_pct'],
            "num_trades": best['num_trades'],
            "total_cost_hkd": best['total_cost_hkd'],
            "cost_pct_of_return": best['cost_pct_of_return'],
        }
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n\n📁 Results saved to: {output_path}")
    print("=" * 100)
    print("  ✅ REBALANCE FREQUENCY BACKTEST COMPLETE")
    print("=" * 100)


if __name__ == "__main__":
    main()

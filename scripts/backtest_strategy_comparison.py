#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Comprehensive Strategy Comparison Backtest
- 9 strategies tested on 4 HK stocks (0700, 3690, 0388, 0005)
- 100K HKD starting capital, Full 2025 (246 trading days)
- Costs: commission 0.15% + stamp duty 0.1% = 0.25%/side
- 100-share lot size, 90% deployment (10% cash reserve)
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math, sys, os, json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Configuration ──
INITIAL_CAPITAL = 100_000.0  # HKD
COMMISSION_PER_SIDE = 0.0025  # 0.15% broker + 0.1% stamp = 0.25%
COMMISSION_ROUNDTRIP = COMMISSION_PER_SIDE * 2  # 0.5%
SHARES_PER_LOT = 100
DEPLOYMENT_RATIO = 0.90  # 10% cash reserve
RISK_FREE_RATE = 0.02

TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_FILES = {
    "0700.HK": "0700_HK.parquet",
    "3690.HK": "3690_HK.parquet",
    "0388.HK": "0388_HK.parquet",
    "0005.HK": "0005_HK.parquet",
}

# ── Helper functions ──

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calc_sharpe(daily_returns: List[float]) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Annualized Sharpe from daily returns."""
    if len(daily_returns) < 2:
        return 0.0
    r = [x for x in daily_returns if not np.isnan(x) and not np.isinf(x)]
    if len(r) < 2 or np.std(r) == 0:
        return 0.0
    return round((np.mean(r) / np.std(r)) * np.sqrt(252), 3)


def calc_max_dd(equity: List[float]) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Max drawdown in %."""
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
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Win rate of closed trades in %."""
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t.get("pnl", 0) > 0)
    return round(wins / len(trades) * 100, 1)


def lot_size_shares(price: float, capital: float) -> int:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Round down to nearest 100-share lot within capital budget."""
    max_shares = int(capital / price)
    lots = max_shares // SHARES_PER_LOT
    return lots * SHARES_PER_LOT


def monthly_returns(equity: List[float], dates: List[pd.Timestamp]) -> Dict[str, float]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Compute monthly % returns from daily equity curve."""
    if len(equity) != len(dates):
        return {}
    df = pd.DataFrame({"date": dates, "equity": equity})
    df["year_month"] = df["date"].dt.to_period("M")
    monthly = df.groupby("year_month").agg({"equity": ["first", "last"]})
    monthly.columns = ["first", "last"]
    monthly["return_pct"] = (monthly["last"] - monthly["first"]) / monthly["first"] * 100
    return monthly["return_pct"].to_dict()


# ── Portfolio State ──

@dataclass
class Portfolio:
    cash: float = INITIAL_CAPITAL
    positions: Dict[str, dict] = field(default_factory=dict)  # {ticker: {shares, cost_basis}}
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

    def sell_all(self, prices: Dict[str, float], commission: float = COMMISSION_PER_SIDE):
        for tk in list(self.positions.keys()):
            if tk in prices:
                self.sell_position(tk, prices, commission)

    def sell_position(self, tk: str, prices: Dict[str, float], commission: float = COMMISSION_PER_SIDE):
        if tk not in self.positions or tk not in prices:
            return
        pos = self.positions[tk]
        shares = pos["shares"]
        price = prices[tk]
        proceeds = shares * price * (1 - commission)
        pnl = proceeds - pos["cost_basis"]
        self.cash += proceeds
        self.trades.append({
            "ticker": tk, "type": "SELL", "shares": shares, "price": price,
            "pnl": pnl, "pnl_pct": pnl / pos["cost_basis"] * 100 if pos["cost_basis"] > 0 else 0
        })
        del self.positions[tk]
        self.trade_count += 1

    def buy_position(self, tk: str, price: float, capital: float, commission: float = COMMISSION_PER_SIDE):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Buy shares with given capital, respecting lot size."""
        if price <= 0 or capital <= 0:
            return
        shares = lot_size_shares(price, capital)
        if shares == 0:
            return
        cost = shares * price * (1 + commission)
        if cost > self.cash:
            shares = lot_size_shares(price, self.cash / (1 + commission))
            if shares == 0:
                return
            cost = shares * price * (1 + commission)
        if cost > self.cash:
            return
        self.cash -= cost
        self.positions[tk] = {"shares": shares, "cost_basis": cost}
        self.trade_count += 1


# ── Data Loading ──

def load_data() -> Dict[str, pd.DataFrame]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Load and prepare price data for all tickers."""
    dfs = {}
    for tk in TICKERS:
        path = DATA_DIR / TICKER_FILES[tk]
        df = pd.read_parquet(path)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        # Compute indicators
        df["MA50"] = df["Close"].rolling(50).mean()
        df["MA200"] = df["Close"].rolling(200).mean()
        df["RSI14"] = compute_rsi(df["Close"], 14)
        df["High20"] = df["High"].rolling(20).max()
        df["Low20"] = df["Low"].rolling(20).min()
        df["Vol20"] = df["Close"].pct_change().rolling(20).std() * np.sqrt(252)
        df["Return3M"] = df["Close"].pct_change(63)
        dfs[tk] = df
    return dfs


def build_calendar(dfs: Dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Build unified trading calendar for 2025."""
    ref = dfs["0388.HK"]
    mask = (ref["Date"] >= "2025-01-01") & (ref["Date"] <= "2025-12-31")
    return ref.loc[mask, "Date"]


def get_prices(dfs: Dict[str, pd.DataFrame], date: pd.Timestamp) -> Dict[str, float]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Get closing prices for all tickers on given date."""
    prices = {}
    date_str = date.strftime("%Y-%m-%d")
    for tk in TICKERS:
        df = dfs[tk]
        row = df[df["Date"] == date]
        if not row.empty:
            prices[tk] = float(row.iloc[0]["Close"])
        else:
            prices[tk] = np.nan
    return prices


def get_indicators(dfs, date):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Get all indicators for all tickers on given date."""
    ind = {}
    for tk in TICKERS:
        df = dfs[tk]
        row = df[df["Date"] == date]
        if row.empty:
            ind[tk] = {"price": np.nan, "ma50": np.nan, "ma200": np.nan,
                       "rsi14": np.nan, "high20": np.nan, "low20": np.nan,
                       "vol20": np.nan, "ret3m": np.nan}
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
            }
    return ind


# ═══════════════════════════════════════════════════════════════════
# STRATEGIES
# ═══════════════════════════════════════════════════════════════════

def strategy_buy_hold(dfs, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
1. Buy & Hold: Equal weight 25% each, buy once at start, hold entire year."""
    pf = Portfolio()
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

    return pf


def strategy_ma_rebalance(dfs, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
2. 200MA Monthly Rebalance: Buy if price > 200MA, else cash."""
    pf = Portfolio()
    # Compute month-end dates
    calendar_series = pd.Series(calendar.values)
    year_month = calendar_series.dt.to_period("M")
    month_end_mask = year_month != year_month.shift(-1)
    month_end_dates = calendar[month_end_mask.values]

    for i, date in enumerate(calendar):
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)

        # Check if month end → rebalance
        is_month_end = date in month_end_dates.values

        if is_month_end:
            # Sell everything
            pf.sell_all(prices)

            # Find qualifying stocks (price > 200MA)
            qualifying = [tk for tk in TICKERS
                          if not np.isnan(inds[tk]["price"]) and not np.isnan(inds[tk]["ma200"])
                          and inds[tk]["price"] > inds[tk]["ma200"] and inds[tk]["price"] > 0]

            if qualifying:
                per_stock = pf.deployable_cash() / len(qualifying)
                for tk in qualifying:
                    pf.buy_position(tk, inds[tk]["price"], per_stock)

        # Track equity
        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)

    # Close any remaining positions
    final_date = calendar.iloc[-1]
    final_prices = get_prices(dfs, final_date)
    pf.sell_all(final_prices)

    return pf


def strategy_momentum(dfs, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
3. Momentum (3M return): Rank by 3M return, buy top 2, rebalance monthly."""
    pf = Portfolio()
    calendar_series = pd.Series(calendar.values)
    year_month = calendar_series.dt.to_period("M")
    month_end_mask = year_month != year_month.shift(-1)
    month_end_dates = calendar[month_end_mask.values]

    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)
        is_month_end = date in month_end_dates.values

        if is_month_end:
            pf.sell_all(prices)

            # Rank by 3M return
            ranked = []
            for tk in TICKERS:
                ret = inds[tk]["ret3m"]
                if not np.isnan(ret) and not np.isnan(inds[tk]["price"]) and inds[tk]["price"] > 0:
                    ranked.append((tk, ret))
            ranked.sort(key=lambda x: x[1], reverse=True)

            # Buy top 2
            top2 = [tk for tk, _ in ranked[:2]]
            if top2:
                per_stock = pf.deployable_cash() / len(top2)
                for tk in top2:
                    pf.buy_position(tk, inds[tk]["price"], per_stock)

        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)

    final_prices = get_prices(dfs, calendar.iloc[-1])
    pf.sell_all(final_prices)
    return pf


def strategy_momentum_ma(dfs, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
4. Momentum + MA Filter: Top 2 momentum, only if above 200MA."""
    pf = Portfolio()
    calendar_series = pd.Series(calendar.values)
    year_month = calendar_series.dt.to_period("M")
    month_end_mask = year_month != year_month.shift(-1)
    month_end_dates = calendar[month_end_mask.values]

    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)
        is_month_end = date in month_end_dates.values

        if is_month_end:
            pf.sell_all(prices)

            # Filter: above 200MA first, then rank by momentum
            qualified = []
            for tk in TICKERS:
                if (not np.isnan(inds[tk]["price"]) and not np.isnan(inds[tk]["ma200"])
                        and not np.isnan(inds[tk]["ret3m"])
                        and inds[tk]["price"] > inds[tk]["ma200"]):
                    qualified.append((tk, inds[tk]["ret3m"]))
            qualified.sort(key=lambda x: x[1], reverse=True)

            top2 = [tk for tk, _ in qualified[:2]]
            if top2:
                per_stock = pf.deployable_cash() / len(top2)
                for tk in top2:
                    pf.buy_position(tk, inds[tk]["price"], per_stock)

        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)

    final_prices = get_prices(dfs, calendar.iloc[-1])
    pf.sell_all(final_prices)
    return pf


def strategy_rsi_mr(dfs, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
5. RSI Mean Reversion: Buy when RSI(14) < 30 (oversold), sell when RSI > 70."""
    pf = Portfolio()

    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)

        for tk in TICKERS:
            price = inds[tk]["price"]
            rsi = inds[tk]["rsi14"]

            if np.isnan(price) or np.isnan(rsi):
                continue

            # SELL signal: overbought
            if tk in pf.positions and rsi > 70:
                pf.sell_position(tk, prices)

            # BUY signal: oversold
            elif tk not in pf.positions and rsi < 30:
                active_positions = len(pf.positions)
                if active_positions < 2:  # max 2 positions
                    remaining = pf.deployable_cash()
                    n_buy = 2 - active_positions
                    per_stock = remaining / n_buy if n_buy > 0 else 0
                    pf.buy_position(tk, price, per_stock)

        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)

    final_prices = get_prices(dfs, calendar.iloc[-1])
    pf.sell_all(final_prices)
    return pf


def strategy_ma_crossover(dfs, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
6. Trend Following (MA Crossover): Buy on golden cross (50MA > 200MA), sell on death cross."""
    pf = Portfolio()
    prev_cross_state = {tk: "DEAD" for tk in TICKERS}  # "GOLDEN" or "DEAD"

    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)

        for tk in TICKERS:
            ma50 = inds[tk]["ma50"]
            ma200 = inds[tk]["ma200"]
            price = inds[tk]["price"]

            if np.isnan(ma50) or np.isnan(ma200) or np.isnan(price):
                continue

            current_state = "GOLDEN" if ma50 > ma200 else "DEAD"

            # Golden cross: enter long
            if current_state == "GOLDEN" and prev_cross_state[tk] == "DEAD":
                if tk not in pf.positions:
                    remaining = pf.deployable_cash()
                    n_slots = 4 - len(pf.positions)
                    if n_slots > 0:
                        per_stock = remaining / n_slots
                        pf.buy_position(tk, price, per_stock)

            # Death cross: exit
            elif current_state == "DEAD" and prev_cross_state[tk] == "GOLDEN":
                if tk in pf.positions:
                    pf.sell_position(tk, prices)

            prev_cross_state[tk] = current_state

        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)

    final_prices = get_prices(dfs, calendar.iloc[-1])
    pf.sell_all(final_prices)
    return pf


def strategy_value_low_pe(dfs, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
7. Value (low valuation proxy): Buy 2 stocks with lowest price relative to 1Y range, quarterly."""
    pf = Portfolio()
    calendar_series = pd.Series(calendar.values)
    year_month = calendar_series.dt.to_period("M")
    month_end_mask = year_month != year_month.shift(-1)
    month_end_dates = calendar[month_end_mask.values]
    # Quarterly: Jan, Apr, Jul, Oct
    quarter_months = {1, 4, 7, 10}

    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)
        is_month_end = date in month_end_dates.values
        is_quarter_end = is_month_end and date.month in quarter_months

        if is_quarter_end:
            pf.sell_all(prices)

            # Value proxy: price relative to 1-year high (lower = cheaper)
            # Use (current_price / 1y_high) as valuation proxy
            value_scores = []
            for tk in TICKERS:
                if not np.isnan(inds[tk]["price"]) and inds[tk]["price"] > 0:
                    # Get 1-year high (approx 252 days)
                    df_tk = dfs[tk]
                    mask = df_tk["Date"] <= date
                    year_data = df_tk[mask].tail(252)
                    if len(year_data) > 0:
                        high_1y = year_data["High"].max()
                        low_1y = year_data["Low"].min()
                        if high_1y > 0 and high_1y != low_1y:
                            # Lower = more "value" (closer to 52w low)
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

    final_prices = get_prices(dfs, calendar.iloc[-1])
    pf.sell_all(final_prices)
    return pf


def strategy_vol_breakout(dfs, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
8. Volatility Breakout: Buy on 20-day high breakout, sell on 20-day low or trailing stop 10%."""
    pf = Portfolio()
    entry_price = {tk: 0.0 for tk in TICKERS}

    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)

        for tk in TICKERS:
            price = inds[tk]["price"]
            high20 = inds[tk]["high20"]
            low20 = inds[tk]["low20"]

            if np.isnan(price):
                continue

            # Check stop loss on existing position
            if tk in pf.positions:
                current_entry = entry_price.get(tk, 0)
                if current_entry > 0 and (current_entry - price) / current_entry >= 0.10:
                    pf.sell_position(tk, prices)
                    entry_price[tk] = 0.0
                    continue

            # SELL: break below 20-day low
            if tk in pf.positions and not np.isnan(low20) and price < low20:
                pf.sell_position(tk, prices)
                entry_price[tk] = 0.0

            # BUY: break above 20-day high (and not already holding)
            elif tk not in pf.positions and not np.isnan(high20) and price > high20:
                if len(pf.positions) < 3:
                    remaining = pf.deployable_cash()
                    n_slots = 3 - len(pf.positions)
                    per_stock = remaining / n_slots if n_slots > 0 else 0
                    pf.buy_position(tk, price, per_stock)
                    if tk in pf.positions:
                        entry_price[tk] = price

        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)

    final_prices = get_prices(dfs, calendar.iloc[-1])
    pf.sell_all(final_prices)
    return pf


def strategy_multifactor(dfs, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
9. Multi-factor: Momentum + Volatility + MA scoring, top 2, monthly rebalance."""
    pf = Portfolio()
    calendar_series = pd.Series(calendar.values)
    year_month = calendar_series.dt.to_period("M")
    month_end_mask = year_month != year_month.shift(-1)
    month_end_dates = calendar[month_end_mask.values]

    for date in calendar:
        prices = get_prices(dfs, date)
        inds = get_indicators(dfs, date)
        is_month_end = date in month_end_dates.values

        if is_month_end:
            pf.sell_all(prices)

            # Multi-factor scoring
            scores = []
            for tk in TICKERS:
                price = inds[tk]["price"]
                ret3m = inds[tk]["ret3m"]
                vol20 = inds[tk]["vol20"]
                ma200 = inds[tk]["ma200"]

                if np.isnan(price) or price <= 0:
                    continue

                score = 0.0

                # Factor 1: Momentum (40% weight)
                if not np.isnan(ret3m):
                    score += ret3m * 0.40 * 10

                # Factor 2: Trend (30% weight) - above MA200 = positive
                if not np.isnan(ma200) and ma200 > 0:
                    distance_pct = (price - ma200) / ma200
                    score += distance_pct * 0.30 * 10

                # Factor 3: Low volatility (30% weight, inverse)
                if not np.isnan(vol20) and vol20 > 0:
                    score -= vol20 * 0.30 * 5

                scores.append((tk, score))

            scores.sort(key=lambda x: x[1], reverse=True)
            top2 = [tk for tk, _ in scores[:2]]
            if top2:
                per_stock = pf.deployable_cash() / len(top2)
                for tk in top2:
                    pf.buy_position(tk, inds[tk]["price"], per_stock)

        eq = pf.total_equity(prices)
        pf.equity_history.append(eq)

    final_prices = get_prices(dfs, calendar.iloc[-1])
    pf.sell_all(final_prices)
    return pf


# ═══════════════════════════════════════════════════════════════════
# ANALYSIS
# ═══════════════════════════════════════════════════════════════════

def analyze_strategy(name: str, pf: Portfolio, calendar):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Compute all metrics for a strategy."""
    equity = pf.equity_history
    if not equity or len(equity) < 2:
        return {"strategy": name, "final_nav": 0, "return_pct": 0, "max_dd": 0,
                "sharpe": 0, "win_rate": 0, "num_trades": 0, "best_month": 0,
                "worst_month": 0, "error": "No data"}

    # Daily returns
    daily_returns = []
    for i in range(1, len(equity)):
        if equity[i-1] > 0:
            daily_returns.append((equity[i] - equity[i-1]) / equity[i-1])

    # Monthly returns
    dates = calendar.tolist()
    mon_ret = monthly_returns(equity, dates)

    final_nav = equity[-1]
    return_pct = (final_nav - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    max_dd = calc_max_dd(equity)
    sharpe = calc_sharpe(daily_returns)
    win_rate = calc_win_rate(pf.trades)
    num_trades = pf.trade_count
    best_month = max(mon_ret.values()) if mon_ret else 0
    worst_month = min(mon_ret.values()) if mon_ret else 0

    # Annualized return
    n_years = 1.0
    annualized_return = ((final_nav / INITIAL_CAPITAL) ** (1/n_years) - 1) * 100

    return {
        "strategy": name,
        "final_nav": round(final_nav, 2),
        "return_pct": round(return_pct, 2),
        "annualized_return_pct": round(annualized_return, 2),
        "max_dd_pct": max_dd,
        "sharpe": sharpe,
        "win_rate_pct": win_rate,
        "num_trades": num_trades,
        "best_month_pct": round(best_month, 2),
        "worst_month_pct": round(worst_month, 2),
    }


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    print("=" * 80)
    print("  📊 COMPREHENSIVE STRATEGY COMPARISON BACKTEST")
    print("  Capital: 100K HKD | Stocks: 0700, 3690, 0388, 0005")
    print("  Period: Full 2025 | Costs: 0.25%/side | Lot: 100 shares | 90% deployment")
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

    # Define strategies
    strategies = [
        ("1. Buy & Hold", strategy_buy_hold),
        ("2. 200MA Monthly Rebalance", strategy_ma_rebalance),
        ("3. Momentum (3M)", strategy_momentum),
        ("4. Momentum + MA Filter", strategy_momentum_ma),
        ("5. RSI Mean Reversion", strategy_rsi_mr),
        ("6. MA Crossover", strategy_ma_crossover),
        ("7. Value (Low P/B proxy)", strategy_value_low_pe),
        ("8. Volatility Breakout", strategy_vol_breakout),
        ("9. Multi-Factor", strategy_multifactor),
    ]

    results = []

    print("\n" + "=" * 80)
    print("  RUNNING STRATEGIES...")
    print("=" * 80)

    for name, strategy_fn in strategies:
        print(f"\n▶ {name}...", end=" ", flush=True)
        try:
            pf = strategy_fn(dfs, calendar)
            result = analyze_strategy(name, pf, calendar)
            results.append(result)
            status = f"NAV: {result['final_nav']:,.0f} | Return: {result['return_pct']:+.2f}% | MaxDD: {result['max_dd_pct']:.1f}% | Sharpe: {result['sharpe']:.3f} | Trades: {result['num_trades']}"
            print(f"✓")
            print(f"    {status}")
        except Exception as e:
            print(f"✗ ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({"strategy": name, "error": str(e)})

    # ── Summary Tables ──
    print("\n\n" + "=" * 80)
    print("  📊 RESULTS SUMMARY")
    print("=" * 80)

    # Filter valid results
    valid = [r for r in results if "error" not in r]

    # Sort by absolute return
    by_return = sorted(valid, key=lambda x: x["return_pct"], reverse=True)
    # Sort by Sharpe
    by_sharpe = sorted(valid, key=lambda x: x["sharpe"], reverse=True)

    # Table 1: Ranked by Absolute Return
    print("\n─── RANKED BY ABSOLUTE RETURN ───")
    print(f"{'Rank':<5} {'Strategy':<35} {'Final NAV':>12} {'Return%':>8} {'Ann.Ret%':>9} {'MaxDD%':>8} {'Sharpe':>8} {'Win%':>7} {'Trades':>7} {'Best Mo%':>9} {'Worst Mo%':>9}")
    print("-" * 130)
    for i, r in enumerate(by_return, 1):
        beats_10 = "🎯" if r["annualized_return_pct"] > 10 and r["max_dd_pct"] < 25 else ""
        dd_ok = "⚠️" if r["max_dd_pct"] > 25 else "✅"
        print(f"{i:<5} {r['strategy']:<35} {r['final_nav']:>12,.2f} {r['return_pct']:>7.2f}% {r['annualized_return_pct']:>8.2f}% {r['max_dd_pct']:>7.1f}% {dd_ok} {r['sharpe']:>7.3f} {r['win_rate_pct']:>6.1f}% {r['num_trades']:>7} {r['best_month_pct']:>8.1f}% {r['worst_month_pct']:>8.1f}% {beats_10}")

    # Table 2: Ranked by Sharpe
    print("\n─── RANKED BY RISK-ADJUSTED RETURN (SHARPE) ───")
    print(f"{'Rank':<5} {'Strategy':<35} {'Final NAV':>12} {'Return%':>8} {'Ann.Ret%':>9} {'MaxDD%':>8} {'Sharpe':>8} {'Win%':>7} {'Trades':>7} {'Best Mo%':>9} {'Worst Mo%':>9}")
    print("-" * 130)
    for i, r in enumerate(by_sharpe, 1):
        beats_10 = "🎯" if r["annualized_return_pct"] > 10 and r["max_dd_pct"] < 25 else ""
        dd_ok = "⚠️" if r["max_dd_pct"] > 25 else "✅"
        print(f"{i:<5} {r['strategy']:<35} {r['final_nav']:>12,.2f} {r['return_pct']:>7.2f}% {r['annualized_return_pct']:>8.2f}% {r['max_dd_pct']:>7.1f}% {dd_ok} {r['sharpe']:>7.3f} {r['win_rate_pct']:>6.1f}% {r['num_trades']:>7} {r['best_month_pct']:>8.1f}% {r['worst_month_pct']:>8.1f}% {beats_10}")

    # ── Recommendation ──
    print("\n" + "=" * 80)
    print("  🎯 BEAT 10% ANNUALIZED WITH ACCEPTABLE RISK (MaxDD < 25%)")
    print("=" * 80)

    winners = [r for r in valid if r["annualized_return_pct"] > 10 and r["max_dd_pct"] < 25]
    if winners:
        print("\n  STRATEGIES THAT PASS THE TEST:")
        winners.sort(key=lambda x: x["sharpe"], reverse=True)
        for r in winners:
            print(f"    ✅ {r['strategy']}: {r['annualized_return_pct']:.1f}% annualized, "
                  f"MaxDD {r['max_dd_pct']:.1f}%, Sharpe {r['sharpe']:.3f}")
    else:
        print("\n  ⚠️ NO STRATEGY passes both tests (10%+ return AND MaxDD < 25%)")
        # Find closest
        close_return = [r for r in valid if r["max_dd_pct"] < 25]
        close_risk = [r for r in valid if r["annualized_return_pct"] > 10]
        if close_return:
            best = max(close_return, key=lambda x: x["annualized_return_pct"])
            print(f"  Best return with acceptable risk: {best['strategy']}: {best['annualized_return_pct']:.1f}% (MaxDD: {best['max_dd_pct']:.1f}%)")
        if close_risk:
            best = min(close_risk, key=lambda x: x["max_dd_pct"])
            print(f"  Best risk with 10%+ return: {best['strategy']}: {best['annualized_return_pct']:.1f}% (MaxDD: {best['max_dd_pct']:.1f}%)")

    # ── Save results ──
    output = {
        "config": {
            "initial_capital": INITIAL_CAPITAL,
            "commission_per_side": COMMISSION_PER_SIDE,
            "deployment_ratio": DEPLOYMENT_RATIO,
            "tickers": TICKERS,
            "period": "2025",
            "trading_days": len(calendar),
        },
        "results_return_ranked": by_return,
        "results_sharpe_ranked": by_sharpe,
        "winners_10pct_25dd": winners,
    }

    # Convert numpy types
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, dict):
            return {str(k): convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(item) for item in obj]
        return obj

    output_path = REPORTS_DIR / "strategy_comparison_2025.json"
    with open(output_path, "w") as f:
        json.dump(convert(output), f, indent=2, default=str)

    print(f"\n📁 Results saved to: {output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()

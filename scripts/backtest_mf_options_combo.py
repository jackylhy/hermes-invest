#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Comprehensive Multi-Factor + Options Hybrid Backtest
=====================================================
Tests 7 allocation schemes combining the winning Multi-Factor stock strategy
with BPS, Covered Call, and Cash-Secured Put options.

Capital: 100K HKD | Stocks: 0700, 3690, 0388, 0005.HK | Full 2025
"""

import math, sys, os, json, copy
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════ CONFIG ═══════════════════════════════
INITIAL_CAPITAL = 100_000.0  # HKD
COMMISSION_PCT = 0.0015      # broker
STAMP_DUTY_PCT = 0.001       # stamp duty
COMMISSION_PER_SIDE = COMMISSION_PCT + STAMP_DUTY_PCT  # 0.25%
COMMISSION_ROUNDTRIP = COMMISSION_PER_SIDE * 2         # 0.5%
SHARES_PER_LOT = 100
RISK_FREE_RATE = 0.02
DTE_DEFAULT = 30             # options days to expiry

TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_FILES = {
    "0700.HK": "0700_HK.parquet",
    "3690.HK": "3690_HK.parquet",
    "0388.HK": "0388_HK.parquet",
    "0005.HK": "0005_HK.parquet",
}


# ═══════════════════════════════ OPTION PRICING ═══════════════════════
def black_scholes_price(S, K, T, r, sigma, option_type="CALL"):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Black-Scholes option pricing."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "CALL":
        return max(0.0, S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2))
    else:  # PUT
        return max(0.0, K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))


# ═══════════════════════════════ HELPERS ═══════════════════════════════
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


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
    peak = equity[0]; dd = 0.0
    for v in equity:
        if v > peak: peak = v
        if peak > 0:
            d = (peak - v) / peak * 100
            dd = max(dd, d)
    return round(dd, 2)


def lot_size_shares(price, capital):
    max_shares = int(capital / price)
    lots = max_shares // SHARES_PER_LOT
    return lots * SHARES_PER_LOT


def monthly_returns(equity, dates):
    if len(equity) != len(dates): return {}
    df = pd.DataFrame({"date": pd.to_datetime(dates), "equity": equity})
    df["year_month"] = df["date"].dt.to_period("M")
    monthly = df.groupby("year_month").agg({"equity": ["first", "last"]})
    monthly.columns = ["first", "last"]
    monthly["return_pct"] = (monthly["last"] - monthly["first"]) / monthly["first"] * 100
    return monthly["return_pct"].to_dict()


def estimate_volatility(df, window=20):
    return df["Close"].pct_change().dropna().rolling(window=window).std() * math.sqrt(252)


# ═══════════════════════════════ OPTION POSITIONS ═══════════════════════
@dataclass
class OptionPosition:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Represents an open options position."""
    ticker: str
    strategy: str           # "BPS", "COVERED_CALL", "CASH_SECURED_PUT"
    entry_date: str
    expiry_date: str
    entry_day_idx: int
    expiry_day_idx: int
    entry_stock_price: float
    strike1: float          # short strike
    strike2: float = 0.0    # long strike (for BPS)
    premium_received: float = 0.0  # per share
    shares: int = 0         # number of contracts (100 shares each for HK options)
    capital_allocated: float = 0.0
    linked_stock_shares: int = 0  # for covered calls, shares covered
    # P&L tracking
    max_profit: float = 0.0
    max_loss: float = 0.0


def bps_unrealized_pnl(pos: OptionPosition, current_price: float) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Unrealized P&L for Bull Put Spread."""
    ss = pos.strike1; ls = pos.strike2; nc = pos.premium_received
    spread_width = ss - ls
    if current_price >= ss:
        return nc * pos.shares  # max profit
    elif current_price <= ls:
        return (nc - spread_width) * pos.shares  # max loss
    else:
        return (nc - (ss - current_price)) * pos.shares


def cc_unrealized_pnl(pos: OptionPosition, current_price: float) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Unrealized P&L for Covered Call (option leg only)."""
    # Premium received - intrinsic value if ITM
    intrinsic = max(0, current_price - pos.strike1)
    return (pos.premium_received - intrinsic) * pos.shares


def csp_unrealized_pnl(pos: OptionPosition, current_price: float) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Unrealized P&L for Cash-Secured Put (option leg only)."""
    # Premium received - intrinsic value if ITM
    intrinsic = max(0, pos.strike1 - current_price)
    return (pos.premium_received - intrinsic) * pos.shares


# ═══════════════════════════════ DATA LOADING ═══════════════════════════
def load_data():
    dfs = {}
    for tk in TICKERS:
        path = DATA_DIR / TICKER_FILES[tk]
        df = pd.read_parquet(path)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        # Indicators
        df["MA50"] = df["Close"].rolling(50).mean()
        df["MA200"] = df["Close"].rolling(200).mean()
        df["RSI14"] = compute_rsi(df["Close"], 14)
        df["Vol20"] = df["Close"].pct_change().rolling(20).std() * np.sqrt(252)
        df["Return3M"] = df["Close"].pct_change(63)
        dfs[tk] = df
    return dfs


def build_calendar(dfs):
    ref = dfs["0388.HK"]
    mask = (ref["Date"] >= "2025-01-01") & (ref["Date"] <= "2025-12-31")
    return ref.loc[mask, "Date"]


def get_prices(dfs, date):
    prices = {}
    for tk in TICKERS:
        df = dfs[tk]
        row = df[df["Date"] == date]
        if not row.empty:
            prices[tk] = float(row.iloc[0]["Close"])
        else:
            prices[tk] = np.nan
    return prices


def get_vol(dfs, tk, date):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Get 20-day annualized volatility for a ticker on a date."""
    df = dfs[tk]
    vol_series = estimate_volatility(df)
    row = df[df["Date"] == date]
    if row.empty:
        return 0.35
    idx = row.index[0]
    if idx < len(vol_series) and not pd.isna(vol_series.iloc[idx]):
        return float(vol_series.iloc[idx])
    return 0.35


def get_indicators(dfs, date):
    ind = {}
    for tk in TICKERS:
        df = dfs[tk]
        row = df[df["Date"] == date]
        if row.empty:
            ind[tk] = {"price": np.nan, "ma200": np.nan, "ret3m": np.nan, "vol20": np.nan}
        else:
            r = row.iloc[0]
            ind[tk] = {
                "price": float(r["Close"]),
                "ma200": float(r["MA200"]) if not pd.isna(r["MA200"]) else np.nan,
                "ret3m": float(r["Return3M"]) if not pd.isna(r["Return3M"]) else np.nan,
                "vol20": float(r["Vol20"]) if not pd.isna(r["Vol20"]) else np.nan,
            }
    return ind


def compute_mf_scores(inds):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Multi-Factor scoring: momentum(40%) + trend(30%) + low-vol(30%)."""
    scores = []
    for tk in TICKERS:
        price = inds[tk]["price"]
        ret3m = inds[tk]["ret3m"]
        vol20 = inds[tk]["vol20"]
        ma200 = inds[tk]["ma200"]

        if np.isnan(price) or price <= 0:
            continue

        score = 0.0
        # Factor 1: Momentum (40%)
        if not np.isnan(ret3m):
            score += ret3m * 0.40 * 10
        # Factor 2: Trend (30%) - % distance above MA200
        if not np.isnan(ma200) and ma200 > 0:
            distance_pct = (price - ma200) / ma200
            score += distance_pct * 0.30 * 10
        # Factor 3: Low volatility (30%, inverse)
        if not np.isnan(vol20) and vol20 > 0:
            score -= vol20 * 0.30 * 5

        scores.append((tk, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores


# ═══════════════════════════════ BACKTEST ENGINE ═══════════════════════
class HybridBacktestEngine:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Runs a single hybrid backtest scenario."""

    def __init__(self, name, dfs, calendar,
                 stock_deploy_pct=0.90,   # % of NAV to deploy for stocks
                 bps_pct=0.0,             # % of NAV for BPS
                 covered_call_pct=0.0,    # % of stock shares to cover with calls
                 cash_secured_put_pct=0.0): # % of NAV for CSP
        self.name = name
        self.dfs = dfs
        self.calendar = calendar
        self.n_days = len(calendar)
        self.stock_deploy_pct = stock_deploy_pct
        self.bps_pct = bps_pct
        self.cc_pct = covered_call_pct
        self.csp_pct = cash_secured_put_pct

        # State
        self.cash = INITIAL_CAPITAL
        self.stock_positions: Dict[str, dict] = {}  # {ticker: {shares, cost_basis}}
        self.option_positions: List[OptionPosition] = []
        self.equity_history: List[float] = []
        self.trade_log: List[dict] = []
        self.stock_trades = 0
        self.option_trades = 0

        # P&L tracking
        self.stock_pnl_total = 0.0
        self.option_pnl_total = 0.0

        # For capital utilization tracking
        self.daily_deployed_capital: List[float] = []

        # Month-end dates
        calendar_series = pd.Series(calendar.values)
        year_month = calendar_series.dt.to_period("M")
        month_end_mask = year_month != year_month.shift(-1)
        # Convert to pd.Timestamp so set membership works with loop dates from .iloc
        self.month_end_dates = set(pd.to_datetime(list(calendar[month_end_mask.values].values)))

    def total_equity(self, prices):
        eq = self.cash
        # Stocks
        for tk, pos in self.stock_positions.items():
            if tk in prices and not np.isnan(prices[tk]):
                eq += pos["shares"] * prices[tk]
        # Options
        for opt in self.option_positions:
            tk = opt.ticker
            if tk in prices and not np.isnan(prices[tk]):
                cp = prices[tk]
                if opt.strategy == "BPS":
                    eq += bps_unrealized_pnl(opt, cp)
                elif opt.strategy == "COVERED_CALL":
                    eq += cc_unrealized_pnl(opt, cp)
                elif opt.strategy == "CASH_SECURED_PUT":
                    eq += csp_unrealized_pnl(opt, cp)
        return eq

    def deployed_capital(self, prices):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Capital currently deployed in stocks + options margin."""
        deployed = 0.0
        for tk, pos in self.stock_positions.items():
            if tk in prices and not np.isnan(prices[tk]):
                deployed += pos["shares"] * prices[tk]
        for opt in self.option_positions:
            deployed += opt.capital_allocated
        return deployed

    def close_option(self, opt: OptionPosition, current_price: float, exit_reason="EXPIRY", day_date=""):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Close an option position and realize P&L."""
        tk = opt.ticker
        pnl = 0.0
        if opt.strategy == "BPS":
            pnl = bps_unrealized_pnl(opt, current_price)
        elif opt.strategy == "COVERED_CALL":
            pnl = cc_unrealized_pnl(opt, current_price)
        elif opt.strategy == "CASH_SECURED_PUT":
            pnl = csp_unrealized_pnl(opt, current_price)

        self.cash += opt.capital_allocated + pnl
        self.option_pnl_total += pnl
        self.option_trades += 1

        self.trade_log.append({
            "type": f"OPTION_{opt.strategy}",
            "ticker": tk,
            "entry_date": opt.entry_date,
            "exit_date": day_date,
            "strike1": opt.strike1,
            "strike2": opt.strike2,
            "premium": opt.premium_received,
            "shares": opt.shares,
            "pnl": pnl,
            "exit_reason": exit_reason,
        })

        self.option_positions.remove(opt)

    def sell_stock(self, tk, price, exit_reason="REBALANCE", day_date=""):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Sell a stock position."""
        if tk not in self.stock_positions:
            return
        pos = self.stock_positions[tk]
        shares = pos["shares"]
        proceeds = shares * price * (1 - COMMISSION_PER_SIDE)
        pnl = proceeds - pos["cost_basis"]
        self.cash += proceeds
        self.stock_pnl_total += pnl
        self.stock_trades += 1

        self.trade_log.append({
            "type": "STOCK_SELL",
            "ticker": tk,
            "shares": shares,
            "price": price,
            "cost_basis": pos["cost_basis"],
            "pnl": pnl,
            "exit_reason": exit_reason,
            "date": day_date,
        })
        del self.stock_positions[tk]

    def buy_stock(self, tk, price, capital, day_date=""):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Buy stock with given capital, respecting lot size."""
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
        self.stock_positions[tk] = {"shares": shares, "cost_basis": cost}
        self.stock_trades += 1
        self.trade_log.append({
            "type": "STOCK_BUY",
            "ticker": tk,
            "shares": shares,
            "price": price,
            "cost": cost,
            "date": day_date,
        })

    def open_bps(self, tk, price, sigma, capital, day_idx, date_str):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Open a Bull Put Spread."""
        if capital < 5000:
            return
        T = DTE_DEFAULT / 365.0
        short_strike = price * 0.95
        long_strike = price * 0.90
        short_put = black_scholes_price(price, short_strike, T, RISK_FREE_RATE, sigma, "PUT")
        long_put = black_scholes_price(price, long_strike, T, RISK_FREE_RATE, sigma, "PUT")
        net_credit = short_put - long_put
        spread_width = short_strike - long_strike
        max_loss_per_share = max(0.01, spread_width - max(0, net_credit))

        shares = max(SHARES_PER_LOT, int(capital / max_loss_per_share / SHARES_PER_LOT) * SHARES_PER_LOT)
        actual_capital = max_loss_per_share * shares
        if actual_capital > capital:
            shares = max(SHARES_PER_LOT, int(capital / max_loss_per_share / SHARES_PER_LOT) * SHARES_PER_LOT)
            actual_capital = max_loss_per_share * shares
        if actual_capital > self.cash or shares == 0:
            return

        expiry_day = min(day_idx + DTE_DEFAULT, self.n_days - 1)
        opt = OptionPosition(
            ticker=tk, strategy="BPS",
            entry_date=date_str,
            expiry_date=str(self.calendar.iloc[expiry_day].date()),
            entry_day_idx=day_idx, expiry_day_idx=expiry_day,
            entry_stock_price=price,
            strike1=short_strike, strike2=long_strike,
            premium_received=net_credit, shares=shares,
            capital_allocated=actual_capital,
            max_profit=net_credit * shares,
            max_loss=-max_loss_per_share * shares,
        )
        self.cash -= actual_capital
        self.option_positions.append(opt)

    def open_covered_call(self, tk, price, sigma, shares_to_cover, day_idx, date_str):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Sell covered calls on existing stock position."""
        if shares_to_cover <= 0:
            return
        T = DTE_DEFAULT / 365.0
        call_strike = price * 1.05  # 5% OTM
        call_premium = black_scholes_price(price, call_strike, T, RISK_FREE_RATE, sigma, "CALL")
        if call_premium <= 0:
            return

        expiry_day = min(day_idx + DTE_DEFAULT, self.n_days - 1)
        opt = OptionPosition(
            ticker=tk, strategy="COVERED_CALL",
            entry_date=date_str,
            expiry_date=str(self.calendar.iloc[expiry_day].date()),
            entry_day_idx=day_idx, expiry_day_idx=expiry_day,
            entry_stock_price=price,
            strike1=call_strike,
            premium_received=call_premium, shares=shares_to_cover,
            capital_allocated=0.0,  # covered by existing stock
            linked_stock_shares=shares_to_cover,
            max_profit=call_premium * shares_to_cover,
            max_loss=-float('inf'),  # theoretically unlimited but covered
        )
        self.cash += call_premium * shares_to_cover  # receive premium immediately
        self.option_positions.append(opt)

    def open_cash_secured_put(self, tk, price, sigma, capital, day_idx, date_str):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Sell a cash-secured put at 5% below current price."""
        if capital < 5000:
            return
        T = DTE_DEFAULT / 365.0
        put_strike = price * 0.95
        put_premium = black_scholes_price(price, put_strike, T, RISK_FREE_RATE, sigma, "PUT")
        if put_premium <= 0:
            return

        # Capital needed: max assignment = put_strike * shares, minus premium
        # Actually, we need to reserve put_strike * shares
        shares = max(SHARES_PER_LOT, int(capital / put_strike / SHARES_PER_LOT) * SHARES_PER_LOT)
        reserved = put_strike * shares
        if reserved > capital:
            shares = max(SHARES_PER_LOT, int(capital / put_strike / SHARES_PER_LOT) * SHARES_PER_LOT)
            reserved = put_strike * shares
        if reserved > self.cash or shares == 0:
            return

        expiry_day = min(day_idx + DTE_DEFAULT, self.n_days - 1)
        opt = OptionPosition(
            ticker=tk, strategy="CASH_SECURED_PUT",
            entry_date=date_str,
            expiry_date=str(self.calendar.iloc[expiry_day].date()),
            entry_day_idx=day_idx, expiry_day_idx=expiry_day,
            entry_stock_price=price,
            strike1=put_strike,
            premium_received=put_premium, shares=shares,
            capital_allocated=reserved,
            max_profit=put_premium * shares,
            max_loss=(-put_strike + put_premium) * shares,
        )
        self.cash -= reserved
        self.cash += put_premium * shares  # premium received
        self.option_positions.append(opt)

    def run(self):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Execute the backtest."""
        for day_idx in range(self.n_days):
            date = self.calendar.iloc[day_idx]
            date_str = str(date.date())
            prices = get_prices(self.dfs, date)
            inds = get_indicators(self.dfs, date)
            nav = self.total_equity(prices)

            # ── Check option expirations ──
            for opt in list(self.option_positions):
                tk = opt.ticker
                cp = prices.get(tk, np.nan)
                if np.isnan(cp):
                    continue

                if opt.strategy == "COVERED_CALL":
                    # Check if called away (price >= strike) -> sell stock at strike
                    if cp >= opt.strike1:
                        # Sell the covered shares at the strike price
                        call_proceeds = opt.shares * opt.strike1
                        # The premium was already credited. The net is strike - entry price + premium
                        # Close the option with full premium kept
                        self.close_option(opt, cp, exit_reason="ASSIGNED", day_date=date_str)
                        # Also sell the underlying shares if we have them
                        if tk in self.stock_positions:
                            # We only sell up to covered shares
                            pos = self.stock_positions[tk]
                            sell_shares = min(opt.linked_stock_shares, pos["shares"])
                            # Manual partial sell
                            proceeds = sell_shares * opt.strike1 * (1 - COMMISSION_PER_SIDE)
                            avg_cost_per_share = pos["cost_basis"] / pos["shares"]
                            cost_sold = avg_cost_per_share * sell_shares
                            pnl = proceeds - cost_sold
                            self.stock_pnl_total += pnl
                            self.cash += proceeds
                            self.stock_positions[tk]["shares"] -= sell_shares
                            self.stock_positions[tk]["cost_basis"] -= cost_sold
                            if self.stock_positions[tk]["shares"] <= 0:
                                del self.stock_positions[tk]
                        continue

                # Normal expiry
                if day_idx >= opt.expiry_day_idx:
                    self.close_option(opt, cp, exit_reason="EXPIRY", day_date=date_str)

            # ── Check CSP assignment ──
            for opt in list(self.option_positions):
                if opt.strategy != "CASH_SECURED_PUT":
                    continue
                tk = opt.ticker
                cp = prices.get(tk, np.nan)
                if np.isnan(cp):
                    continue
                if cp < opt.strike1:
                    # Assigned: buy shares at strike
                    buy_cost = opt.shares * opt.strike1 * (1 + COMMISSION_PER_SIDE)
                    # The reserved capital was already allocated, so the buy comes from it
                    # We need to make sure we have enough cash (the reserved capital is returned on close)
                    # Actually the reserved capital was deducted from cash. On assignment, we use it to buy.
                    pass  # handled in expiry flow

            # ── Month-end rebalance ──
            is_month_end = date in self.month_end_dates

            if is_month_end:
                # Close all existing stock positions
                for tk in list(self.stock_positions.keys()):
                    if tk in prices and not np.isnan(prices[tk]):
                        self.sell_stock(tk, prices[tk], exit_reason="REBALANCE", day_date=date_str)

                # Close all existing options (fresh start each month)
                for opt in list(self.option_positions):
                    tk = opt.ticker
                    if tk in prices and not np.isnan(prices[tk]):
                        self.close_option(opt, prices[tk], exit_reason="MONTHLY_CLOSE", day_date=date_str)

                # Recompute NAV after closing
                nav = self.total_equity(prices)

                # Multi-Factor stock selection
                scores = compute_mf_scores(inds)
                top2 = [tk for tk, _ in scores[:2]]

                # Stock allocation
                stock_capital = nav * self.stock_deploy_pct
                if top2:
                    per_stock = stock_capital / len(top2)
                    for tk in top2:
                        if tk in prices and not np.isnan(prices[tk]) and prices[tk] > 0:
                            self.buy_stock(tk, prices[tk], min(per_stock, self.cash * 0.6), day_date=date_str)

                # Options: BPS on idle cash
                if self.bps_pct > 0:
                    bps_capital = nav * self.bps_pct
                    # Open BPS on the MF-selected top 2 stocks (highest conviction)
                    for tk in top2:
                        if tk in prices and not np.isnan(prices[tk]) and prices[tk] > 0:
                            sigma = get_vol(self.dfs, tk, date)
                            per_bps = bps_capital / 2
                            self.open_bps(tk, prices[tk], sigma, min(per_bps, self.cash * 0.15), day_idx, date_str)

                # Options: Covered Calls on stock holdings
                if self.cc_pct > 0:
                    for tk in self.stock_positions:
                        if tk in prices and not np.isnan(prices[tk]) and prices[tk] > 0:
                            pos = self.stock_positions[tk]
                            cover_shares = int(pos["shares"] * self.cc_pct / SHARES_PER_LOT) * SHARES_PER_LOT
                            if cover_shares >= SHARES_PER_LOT:
                                sigma = get_vol(self.dfs, tk, date)
                                self.open_covered_call(tk, prices[tk], sigma, cover_shares, day_idx, date_str)

                # Options: Cash-Secured Puts
                if self.csp_pct > 0:
                    csp_capital = nav * self.csp_pct
                    # Sell CSP on MF-selected stocks (we want to own them at discount)
                    for tk in top2:
                        if tk in prices and not np.isnan(prices[tk]) and prices[tk] > 0:
                            sigma = get_vol(self.dfs, tk, date)
                            per_csp = csp_capital / 2
                            available = min(per_csp, self.cash * 0.2)
                            self.open_cash_secured_put(tk, prices[tk], sigma, available, day_idx, date_str)

            # ── Record equity ──
            eq = self.total_equity(prices)
            self.equity_history.append(eq)
            self.daily_deployed_capital.append(self.deployed_capital(prices))

        # ── Final close ──
        final_date = self.calendar.iloc[-1]
        final_prices = get_prices(self.dfs, final_date)
        date_str = str(final_date.date())

        for tk in list(self.stock_positions.keys()):
            if tk in final_prices and not np.isnan(final_prices[tk]):
                self.sell_stock(tk, final_prices[tk], exit_reason="FINAL", day_date=date_str)

        for opt in list(self.option_positions):
            tk = opt.ticker
            if tk in final_prices and not np.isnan(final_prices[tk]):
                self.close_option(opt, final_prices[tk], exit_reason="FINAL", day_date=date_str)

        return self.analyze()

    def analyze(self):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Compute all metrics."""
        equity = self.equity_history
        if not equity or len(equity) < 2:
            return {"name": self.name, "error": "No data"}

        dates = [str(d.date()) for d in self.calendar]

        daily_returns = []
        for i in range(1, len(equity)):
            if equity[i-1] > 0:
                daily_returns.append((equity[i] - equity[i-1]) / equity[i-1])

        mon_ret = monthly_returns(equity, dates)

        final_nav = equity[-1]
        return_pct = (final_nav - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
        max_dd = calc_max_dd(equity)
        sharpe = calc_sharpe(daily_returns)
        win_rate = sum(1 for t in self.trade_log if t.get("pnl", 0) > 0) / max(len(self.trade_log), 1) * 100

        # Stock vs Options P&L breakdown
        stock_trades_list = [t for t in self.trade_log if t["type"] in ("STOCK_BUY", "STOCK_SELL")]
        option_trades_list = [t for t in self.trade_log if t["type"].startswith("OPTION")]

        stock_sells = [t for t in self.trade_log if t["type"] == "STOCK_SELL"]
        option_closes = [t for t in self.trade_log if t["type"].startswith("OPTION")]

        avg_deployed = np.mean(self.daily_deployed_capital) if self.daily_deployed_capital else 0

        # Stock trades - count buy/sell pairs
        stock_sell_count = len(stock_sells)
        option_trade_count = len(option_closes)

        # Monthly NAV
        monthly_nav = {}
        equity_dates = [(pd.Timestamp(d), e) for d, e in zip(dates, equity)]
        for dt, ev in equity_dates:
            ym = dt.to_period("M")
            if ym not in monthly_nav:
                monthly_nav[ym] = ev
        # Get last of each month
        monthly_nav_last = {}
        df_eq = pd.DataFrame({"date": pd.to_datetime(dates), "equity": equity})
        df_eq["ym"] = df_eq["date"].dt.to_period("M")
        for ym, grp in df_eq.groupby("ym"):
            monthly_nav_last[str(ym)] = round(float(grp["equity"].iloc[-1]), 2)

        n_years = 1.0
        annualized_return = ((final_nav / INITIAL_CAPITAL) ** (1/n_years) - 1) * 100

        return {
            "name": self.name,
            "final_nav": round(final_nav, 2),
            "return_pct": round(return_pct, 2),
            "annualized_return_pct": round(annualized_return, 2),
            "max_dd_pct": max_dd,
            "sharpe": sharpe,
            "win_rate_pct": round(win_rate, 1),
            "total_trades": len(self.trade_log),
            "stock_trades": stock_sell_count,
            "option_trades": option_trade_count,
            "stock_pnl": round(self.stock_pnl_total, 2),
            "option_pnl": round(self.option_pnl_total, 2),
            "total_pnl": round(self.stock_pnl_total + self.option_pnl_total, 2),
            "avg_capital_deployed": round(avg_deployed, 2),
            "avg_utilization_pct": round(avg_deployed / INITIAL_CAPITAL * 100, 1),
            "best_month_pct": round(max(mon_ret.values()), 2) if mon_ret else 0,
            "worst_month_pct": round(min(mon_ret.values()), 2) if mon_ret else 0,
            "monthly_nav": monthly_nav_last,
            "monthly_returns": {str(k): round(v, 2) for k, v in mon_ret.items()},
            "equity_curve": [round(e, 2) for e in equity],
            "dates": dates,
        }


# ═══════════════════════════════ SCENARIO DEFINITIONS ═══════════════════

SCENARIOS = [
    {
        "id": "S1_MF_Only",
        "name": "1. Multi-Factor Only (Baseline)",
        "stock_deploy_pct": 0.90,
        "bps_pct": 0.0,
        "cc_pct": 0.0,
        "csp_pct": 0.0,
    },
    {
        "id": "S2_MF_BPS_10",
        "name": "2. Multi-Factor + 10% BPS on Idle Cash",
        "stock_deploy_pct": 0.80,
        "bps_pct": 0.10,
        "cc_pct": 0.0,
        "csp_pct": 0.0,
    },
    {
        "id": "S3_MF_BPS_20",
        "name": "3. Multi-Factor + 20% BPS on Idle Cash",
        "stock_deploy_pct": 0.70,
        "bps_pct": 0.20,
        "cc_pct": 0.0,
        "csp_pct": 0.0,
    },
    {
        "id": "S4_MF_CSP",
        "name": "4. Multi-Factor + Cash-Secured Puts",
        "stock_deploy_pct": 0.70,
        "bps_pct": 0.0,
        "cc_pct": 0.0,
        "csp_pct": 0.20,
    },
    {
        "id": "S5_MF_CC",
        "name": "5. Multi-Factor + Covered Calls",
        "stock_deploy_pct": 0.80,
        "bps_pct": 0.0,
        "cc_pct": 0.50,    # cover 50% of shares
        "csp_pct": 0.0,
    },
    {
        "id": "S6_MF_BPS_CC",
        "name": "6. Multi-Factor + BPS + Covered Calls (Triple)",
        "stock_deploy_pct": 0.70,
        "bps_pct": 0.10,
        "cc_pct": 0.50,    # cover 50% of shares
        "csp_pct": 0.0,
    },
    {
        "id": "S7_MF_BPS_30",
        "name": "7. Multi-Factor + 30% BPS (Aggressive)",
        "stock_deploy_pct": 0.60,
        "bps_pct": 0.30,
        "cc_pct": 0.0,
        "csp_pct": 0.0,
    },
]


# ═══════════════════════════════ MAIN ═══════════════════════════════

def main():
    print("=" * 85)
    print("  📊 MULTI-FACTOR + OPTIONS HYBRID BACKTEST")
    print("  Capital: 100K HKD | Stocks: 0700, 3690, 0388, 0005")
    print("  Period: Full 2025 | Costs: 0.25%/side | Lot: 100 shares")
    print("=" * 85)

    # Load data
    print("\n📦 Loading data...")
    dfs = load_data()
    for tk in TICKERS:
        mask = (dfs[tk]["Date"] >= "2025-01-01") & (dfs[tk]["Date"] <= "2025-12-31")
        print(f"  {tk}: {mask.sum()} trading days | "
              f"Price: {dfs[tk].loc[mask, 'Close'].min():.0f} - {dfs[tk].loc[mask, 'Close'].max():.0f}")

    calendar = build_calendar(dfs)
    print(f"\n  Calendar: {len(calendar)} trading days in 2025")

    # Run all scenarios
    results = []

    print("\n" + "=" * 85)
    print("  RUNNING 7 HYBRID SCENARIOS...")
    print("=" * 85)

    for i, scenario in enumerate(SCENARIOS):
        print(f"\n▶ [{i+1}/7] {scenario['name']}...", end=" ", flush=True)

        try:
            engine = HybridBacktestEngine(
                name=scenario["name"],
                dfs=dfs,
                calendar=calendar,
                stock_deploy_pct=scenario["stock_deploy_pct"],
                bps_pct=scenario["bps_pct"],
                covered_call_pct=scenario["cc_pct"],
                cash_secured_put_pct=scenario["csp_pct"],
            )
            result = engine.run()
            result["scenario_id"] = scenario["id"]
            result["config"] = {
                "stock_deploy_pct": scenario["stock_deploy_pct"],
                "bps_pct": scenario["bps_pct"],
                "cc_pct": scenario["cc_pct"],
                "csp_pct": scenario["csp_pct"],
            }
            results.append(result)

            # Quick summary
            print(f"✓ NAV: {result['final_nav']:,.0f} | "
                  f"Return: {result['return_pct']:+.2f}% | "
                  f"MaxDD: {result['max_dd_pct']:.1f}% | "
                  f"Sharpe: {result['sharpe']:.3f} | "
                  f"Trades: {result['total_trades']}")

        except Exception as e:
            print(f"✗ ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({"name": scenario["name"], "error": str(e)})

    # ═══════════════════════════════ SUMMARY TABLE ═══════════════════════
    valid = [r for r in results if "error" not in r]

    print("\n\n" + "=" * 85)
    print("  📊 RESULTS SUMMARY — All 7 Scenarios")
    print("=" * 85)

    # Sort by return
    by_return = sorted(valid, key=lambda x: x["return_pct"], reverse=True)
    by_sharpe = sorted(valid, key=lambda x: x["sharpe"], reverse=True)

    # Table 1: Ranked by Return
    print("\n─── RANKED BY ABSOLUTE RETURN ───")
    hdr = f"{'Rank':<5} {'Scenario':<45} {'Final NAV':>12} {'Return%':>9} {'MaxDD%':>8} {'Sharpe':>8} {'Win%':>7} {'StkTrd':>7} {'OptTrd':>7} {'Util%':>7}"
    print(hdr)
    print("-" * 120)

    for i, r in enumerate(by_return, 1):
        dd_flag = "" if r["max_dd_pct"] < 25 else " ⚠️>25%"
        print(f"{i:<5} {r['name']:<45} {r['final_nav']:>12,.2f} {r['return_pct']:>8.2f}% {r['max_dd_pct']:>7.1f}%{dd_flag} {r['sharpe']:>7.3f} {r['win_rate_pct']:>6.1f}% {r['stock_trades']:>7} {r['option_trades']:>7} {r['avg_utilization_pct']:>6.1f}%")

    # Table 2: P&L Breakdown
    print("\n─── STOCK P&L vs OPTIONS P&L BREAKDOWN ───")
    print(f"{'Scenario':<45} {'Total P&L':>12} {'Stock P&L':>12} {'Option P&L':>12} {'Stock %':>8} {'Option %':>9}")
    print("-" * 105)
    for r in by_return:
        total = r["stock_pnl"] + r["option_pnl"]
        if total != 0:
            stock_pct = r["stock_pnl"] / total * 100
            opt_pct = r["option_pnl"] / total * 100
        else:
            stock_pct = opt_pct = 0
        print(f"{r['name']:<45} {total:>12,.0f} {r['stock_pnl']:>12,.0f} {r['option_pnl']:>12,.0f} {stock_pct:>7.1f}% {opt_pct:>8.1f}%")

    # Table 3: Monthly NAV Curve
    print("\n─── MONTHLY NAV CURVE ───")
    all_months = set()
    for r in valid:
        all_months.update(r["monthly_nav"].keys())
    sorted_months = sorted(all_months)

    # Header with all scenario names
    print(f"{'Month':<8}", end="")
    for r in by_return:
        print(f" {r['name'][:30]:>30}", end="")
    print()

    for month in sorted_months:
        print(f"{month:<8}", end="")
        for r in by_return:
            nav = r["monthly_nav"].get(month, 0)
            print(f" {nav:>30,.0f}" if nav > 0 else f" {'-':>30}", end="")
        print()

    # ═══════════════════════════════ RECOMMENDATION ═══════════════════════
    print("\n" + "=" * 85)
    print("  🎯 FINDING OPTIMAL STRATEGY (Max Return with MaxDD < 25%)")
    print("=" * 85)

    safe = [r for r in valid if r["max_dd_pct"] < 25]
    if safe:
        best = max(safe, key=lambda x: x["return_pct"])
        print(f"\n  🥇 WINNER: {best['name']}")
        print(f"  Final NAV: HKD {best['final_nav']:,.2f}")
        print(f"  Return: {best['return_pct']:+.2f}%")
        print(f"  MaxDD: {best['max_dd_pct']:.1f}%")
        print(f"  Sharpe: {best['sharpe']:.3f}")
        print(f"  Win Rate: {best['win_rate_pct']:.1f}%")
        print(f"  Stock P&L: HKD {best['stock_pnl']:+,.0f}")
        print(f"  Option P&L: HKD {best['option_pnl']:+,.0f}")
        print(f"  Avg Capital Utilization: {best['avg_utilization_pct']:.1f}%")
        print(f"  Trades: {best['total_trades']} ({best['stock_trades']} stock, {best['option_trades']} options)")
    else:
        print("\n  ⚠️ NO scenario with MaxDD < 25%. Finding best by composite score...")
        # Score: return - 2 * max(0, MaxDD - 25)
        scored = []
        for r in valid:
            penalty = max(0, r["max_dd_pct"] - 25) * 2
            scored.append((r["return_pct"] - penalty, r))
        best = max(scored, key=lambda x: x[0])[1]
        print(f"\n  🥇 Best Risk-Adjusted: {best['name']}")
        print(f"  Return: {best['return_pct']:+.2f}%, MaxDD: {best['max_dd_pct']:.1f}%")

    # All winners under 25% DD
    dd_25 = [r for r in valid if r["max_dd_pct"] < 25]
    print(f"\n  📋 ALL SCENARIOS WITH MaxDD < 25% ({len(dd_25)} of {len(valid)}):")
    for r in sorted(dd_25, key=lambda x: x["return_pct"], reverse=True):
        print(f"    ✅ {r['name']}: {r['return_pct']:+.2f}%, MaxDD {r['max_dd_pct']:.1f}%, Sharpe {r['sharpe']:.3f}")

    # Comparison against baseline
    baseline = next((r for r in valid if r["scenario_id"] == "S1_MF_Only"), None)
    if baseline:
        print(f"\n─── VS BASELINE (Multi-Factor Only: {baseline['return_pct']:+.2f}%) ───")
        for r in by_return:
            if r["scenario_id"] != "S1_MF_Only":
                delta = r["return_pct"] - baseline["return_pct"]
                dd_delta = r["max_dd_pct"] - baseline["max_dd_pct"]
                print(f"  {r['name']}: Return Δ {delta:+.2f}%, MaxDD Δ {dd_delta:+.1f}%")

    # ═══════════════════════════════ SAVE RESULTS ═══════════════════════
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # JSON report
    report = {
        "timestamp": timestamp,
        "config": {
            "initial_capital": INITIAL_CAPITAL,
            "commission_per_side": COMMISSION_PER_SIDE,
            "tickers": TICKERS,
            "period": "2025-01-01 to 2025-12-31",
            "trading_days": len(calendar),
            "dte": DTE_DEFAULT,
        },
        "scenarios": [],
        "recommendation": {},
    }

    for r in valid:
        report["scenarios"].append({
            "scenario_id": r["scenario_id"],
            "name": r["name"],
            "config": r["config"],
            "final_nav": r["final_nav"],
            "return_pct": r["return_pct"],
            "annualized_return_pct": r["annualized_return_pct"],
            "max_dd_pct": r["max_dd_pct"],
            "sharpe": r["sharpe"],
            "win_rate_pct": r["win_rate_pct"],
            "total_trades": r["total_trades"],
            "stock_trades": r["stock_trades"],
            "option_trades": r["option_trades"],
            "stock_pnl": r["stock_pnl"],
            "option_pnl": r["option_pnl"],
            "total_pnl": r["total_pnl"],
            "avg_capital_deployed": r["avg_capital_deployed"],
            "avg_utilization_pct": r["avg_utilization_pct"],
            "best_month_pct": r["best_month_pct"],
            "worst_month_pct": r["worst_month_pct"],
            "monthly_nav": r["monthly_nav"],
            "monthly_returns": r["monthly_returns"],
        })

    if safe:
        best_safe = max(safe, key=lambda x: x["return_pct"])
        report["recommendation"] = {
            "scenario_id": best_safe["scenario_id"],
            "name": best_safe["name"],
            "reason": "Maximum return with MaxDD < 25%",
            "return_pct": best_safe["return_pct"],
            "max_dd_pct": best_safe["max_dd_pct"],
            "sharpe": best_safe["sharpe"],
            "stock_pnl": best_safe["stock_pnl"],
            "option_pnl": best_safe["option_pnl"],
        }

    json_path = REPORTS_DIR / f"mf_options_combo_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str, ensure_ascii=False)
    print(f"\n📁 Full report saved: {json_path}")

    # Summary MD
    md_path = REPORTS_DIR / f"mf_options_combo_{timestamp}.md"
    with open(md_path, "w") as f:
        f.write(f"# Multi-Factor + Options Hybrid Backtest\n\n")
        f.write(f"**Date:** {timestamp}\n")
        f.write(f"**Capital:** HKD {INITIAL_CAPITAL:,.0f}\n")
        f.write(f"**Period:** Full 2025 ({len(calendar)} trading days)\n")
        f.write(f"**Stocks:** 0700.HK, 3690.HK, 0388.HK, 0005.HK\n\n")

        f.write("## Results Ranked by Return\n\n")
        f.write("| # | Scenario | Final NAV | Return% | MaxDD% | Sharpe | Win% | Stk Trades | Opt Trades | Util% |\n")
        f.write("|---|----------|-----------|---------|--------|--------|------|------------|------------|-------|\n")
        for i, r in enumerate(by_return, 1):
            f.write(f"| {i} | {r['name']} | {r['final_nav']:,.0f} | {r['return_pct']:+.2f}% | {r['max_dd_pct']:.1f}% | {r['sharpe']:.3f} | {r['win_rate_pct']:.1f}% | {r['stock_trades']} | {r['option_trades']} | {r['avg_utilization_pct']:.1f}% |\n")

        f.write("\n## P&L Breakdown\n\n")
        f.write("| Scenario | Total P&L | Stock P&L | Option P&L | Stock % | Option % |\n")
        f.write("|----------|-----------|-----------|------------|---------|----------|\n")
        for r in by_return:
            total = r["stock_pnl"] + r["option_pnl"]
            sp = r["stock_pnl"] / total * 100 if total else 0
            op = r["option_pnl"] / total * 100 if total else 0
            f.write(f"| {r['name']} | {total:+,.0f} | {r['stock_pnl']:+,.0f} | {r['option_pnl']:+,.0f} | {sp:.1f}% | {op:.1f}% |\n")

        f.write("\n## Monthly NAV\n\n")
        f.write("| Month |" + "|".join(f" {r['name'][:25]} " for r in by_return) + "|\n")
        f.write("|-------|" + "|".join("--------" for _ in by_return) + "|\n")
        for month in sorted_months:
            f.write(f"| {month} | " + " | ".join(f"{r['monthly_nav'].get(month, 0):,.0f}" for r in by_return) + " |\n")

        if safe:
            best_safe = max(safe, key=lambda x: x["return_pct"])
            f.write(f"\n## 🏆 Recommendation\n\n")
            f.write(f"**{best_safe['name']}**\n\n")
            f.write(f"- Return: {best_safe['return_pct']:+.2f}%\n")
            f.write(f"- MaxDD: {best_safe['max_dd_pct']:.1f}%\n")
            f.write(f"- Sharpe: {best_safe['sharpe']:.3f}\n")
            f.write(f"- Stock P&L: HKD {best_safe['stock_pnl']:+,.0f}\n")
            f.write(f"- Option P&L: HKD {best_safe['option_pnl']:+,.0f}\n")

    print(f"📁 Markdown report saved: {md_path}")

    print("\n" + "=" * 85)
    print("  ✅ BACKTEST COMPLETE")
    print("=" * 85)

    return results, report


if __name__ == "__main__":
    main()

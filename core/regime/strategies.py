#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Strategy Executor — Execute strategy per regime
===============================================
Handles:
  - multi-factor selection with BPS overlay
  - RSI mean reversion with BPS overlay
  - MA crossover (minimal)
  - Cash (sell everything)

Each trade gets an order_id in format: REG-YYYYMMDD-NNN
"""

import math
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    TICKERS,
    INITIAL_CAPITAL,
    COMMISSION_PER_SIDE,
    DEPLOYMENT_RATIO,
    RISK_FREE_RATE,
    SHARES_PER_LOT,
    MAX_POSITIONS,
    BPS_OTM_PCT,
    BPS_FAR_OTM_PCT,
    BPS_DTE,
)
from .multifactor import compute_mf_scores, get_top_n


# ═══════════════════════════════════════════════════════
# BLACK-SCHOLES PRICING (for BPS)
# ═══════════════════════════════════════════════════════

def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def black_scholes_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Black-Scholes put option pricing.
    Returns put premium.
    """
    if T <= 0 or S <= 0 or K <= 0 or sigma <= 0:
        return max(0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return max(0.01, K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1))


# ═══════════════════════════════════════════════════════
# PORTFOLIO STATE (lightweight for production use)
# ═══════════════════════════════════════════════════════

class PortfolioState:
    """Lightweight portfolio for strategy execution."""

    def __init__(self, cash: float = INITIAL_CAPITAL):
        self.cash = cash
        self.positions: Dict[str, dict] = {}  # {ticker: {shares, cost_basis}}
        self.trades: List[Dict] = []
        self.trade_count = 0

    def deployable_cash(self) -> float:
        return self.cash * DEPLOYMENT_RATIO

    def total_equity(self, prices: Dict[str, float]) -> float:
        equity = self.cash
        for tk, pos in self.positions.items():
            if tk in prices and not np.isnan(prices[tk]):
                equity += pos["shares"] * prices[tk]
        return equity

    def lot_size_shares(self, price: float, capital: float) -> int:
        """Calculate number of shares in whole lots."""
        if price <= 0 or capital <= 0:
            return 0
        max_shares = int(capital / price)
        lots = max_shares // SHARES_PER_LOT
        return lots * SHARES_PER_LOT

    def buy_position(self, tk: str, price: float, capital: float,
                     order_id: str = "") -> Optional[Dict]:
        """Buy a position. Returns trade dict or None."""
        if price <= 0 or capital <= 0:
            return None

        shares = self.lot_size_shares(price, capital)
        if shares == 0:
            return None

        cost = shares * price * (1 + COMMISSION_PER_SIDE)
        if cost > self.cash:
            shares = self.lot_size_shares(
                price, self.cash / (1 + COMMISSION_PER_SIDE)
            )
            if shares == 0:
                return None
            cost = shares * price * (1 + COMMISSION_PER_SIDE)

        if cost > self.cash:
            return None

        self.cash -= cost
        self.positions[tk] = {"shares": shares, "cost_basis": cost}
        self.trade_count += 1

        trade = {
            "order_id": order_id,
            "type": "BUY",
            "ticker": tk,
            "shares": shares,
            "price": price,
            "cost": round(cost, 2),
            "commission": round(shares * price * COMMISSION_PER_SIDE, 2),
        }
        self.trades.append(trade)
        return trade

    def sell_position(self, tk: str, prices: Dict[str, float],
                      order_id: str = "") -> Optional[Dict]:
        """Sell a position. Returns trade dict or None."""
        if tk not in self.positions or tk not in prices:
            return None

        pos = self.positions[tk]
        shares = pos["shares"]
        price = prices[tk]
        if np.isnan(price) or price <= 0:
            return None

        proceeds = shares * price * (1 - COMMISSION_PER_SIDE)
        pnl = proceeds - pos["cost_basis"]
        self.cash += proceeds

        trade = {
            "order_id": order_id,
            "type": "SELL",
            "ticker": tk,
            "shares": shares,
            "price": price,
            "proceeds": round(proceeds, 2),
            "pnl": round(pnl, 2),
            "pnl_pct": round(
                pnl / pos["cost_basis"] * 100, 2
            ) if pos["cost_basis"] > 0 else 0,
            "commission": round(shares * price * COMMISSION_PER_SIDE, 2),
        }
        self.trades.append(trade)
        del self.positions[tk]
        self.trade_count += 1
        return trade

    def sell_all(self, prices: Dict[str, float], order_prefix: str = ""):
        """Sell all positions."""
        for tk in list(self.positions.keys()):
            if tk in prices:
                self.sell_position(tk, prices, order_prefix)

    def to_dict(self, prices: Dict[str, float]) -> Dict:
        """Serialize to dict for saving."""
        holdings = {}
        for tk, pos in self.positions.items():
            current_price = prices.get(tk, 0.0)
            holdings[tk] = {
                "shares": pos["shares"],
                "avg_cost": round(pos["cost_basis"] / pos["shares"], 2)
                if pos["shares"] > 0 else 0,
                "cost_basis": round(pos["cost_basis"], 2),
                "current_price": round(current_price, 2),
                "market_value": round(pos["shares"] * current_price, 2),
            }

        return {
            "last_updated": datetime.now().strftime("%Y-%m-%d"),
            "total_invested": INITIAL_CAPITAL,
            "cash": round(self.cash, 2),
            "equity": round(self.total_equity(prices), 2),
            "holdings": holdings,
            "trade_count": self.trade_count,
        }


# ═══════════════════════════════════════════════════════
# STRATEGY EXECUTOR
# ═══════════════════════════════════════════════════════

class StrategyExecutor:
    """
    Executes trading strategies based on regime classification.

    Each strategy execution produces a list of trade orders with order_id
    in format: REG-YYYYMMDD-NNN.
    """

    def __init__(self, dfs: Dict[str, pd.DataFrame]):
        self.dfs = dfs
        self._order_counter = 0
        self._ma_prev_state: Dict[str, str] = {}

    def _next_order_id(self, date_str: str = None) -> str:
        """Generate sequential order ID: REG-YYYYMMDD-NNN."""
        if date_str is None:
            date_str = datetime.now().strftime("%Y%m%d")
        self._order_counter += 1
        return f"REG-{date_str}-{self._order_counter:03d}"

    def get_date_str(self, date=None) -> str:
        """Get date string for order IDs."""
        if date is not None:
            if isinstance(date, str):
                # Try to parse and format
                try:
                    dt = pd.Timestamp(date)
                    return dt.strftime("%Y%m%d")
                except Exception:
                    return date.replace("-", "")
            return date.strftime("%Y%m%d")
        return datetime.now().strftime("%Y%m%d")

    def execute_strategy(
        self,
        pf: PortfolioState,
        prices: Dict[str, float],
        inds: Dict[str, dict],
        strategy: str,
        date=None,
    ) -> List[Dict]:
        """
        Execute the assigned strategy. Returns list of trades.

        Args:
            pf: PortfolioState to modify
            prices: Current prices per ticker
            inds: Current indicators per ticker
            strategy: Strategy name ('multifactor_bps30', 'cash', etc.)
            date: Current date for order IDs
        """
        date_str = self.get_date_str(date)
        trades_before = len(pf.trades)

        if strategy == "cash":
            self._execute_cash(pf, prices, date_str)

        elif strategy == "multifactor_bps30":
            self._execute_multifactor(pf, prices, inds, date_str, top_n=2, bps_pct=0.30)

        elif strategy == "multifactor_bps10":
            self._execute_multifactor(pf, prices, inds, date_str, top_n=2, bps_pct=0.10)

        elif strategy == "multifactor":
            self._execute_multifactor(pf, prices, inds, date_str, top_n=2, bps_pct=0.0)

        elif strategy == "rsi_mr_bps5":
            self._execute_rsi_mr(pf, prices, inds, date_str, bps_pct=0.05)

        elif strategy == "rsi_mr":
            self._execute_rsi_mr(pf, prices, inds, date_str, bps_pct=0.0)

        elif strategy == "ma_crossover_minimal":
            self._execute_ma_crossover(pf, prices, inds, date_str, minimal=True)

        elif strategy == "ma_crossover":
            self._execute_ma_crossover(pf, prices, inds, date_str, minimal=False)

        elif strategy == "multifactor_bps20":
            self._execute_multifactor(pf, prices, inds, date_str, top_n=2, bps_pct=0.20)

        else:
            # Unknown strategy → cash
            self._execute_cash(pf, prices, date_str)

        return pf.trades[trades_before:]

    # ── STRATEGY IMPLEMENTATIONS ──

    def _execute_cash(self, pf: PortfolioState, prices: Dict[str, float],
                      date_str: str):
        """100% Cash — sell all positions."""
        order_id = self._next_order_id(date_str)
        pf.sell_all(prices, order_id)

    def _execute_multifactor(
        self, pf: PortfolioState, prices: Dict[str, float],
        inds: Dict[str, dict], date_str: str,
        top_n: int = 2, bps_pct: float = 0.0,
    ):
        """Multi-Factor strategy: select top N stocks + optional BPS overlay."""
        order_prefix = self._next_order_id(date_str)

        # Sell existing positions that are no longer in top N
        scores = compute_mf_scores(inds)
        top_tickers = set(get_top_n(scores, top_n))

        # Sell positions not in top selection
        for tk in list(pf.positions.keys()):
            if tk not in top_tickers:
                oid = self._next_order_id(date_str)
                pf.sell_position(tk, prices, oid)

        # Buy top N positions
        num_to_buy = top_n - len(pf.positions)
        if num_to_buy > 0:
            current_top = set(pf.positions.keys())
            buy_candidates = [tk for tk, _ in scores if tk in top_tickers and tk not in current_top]
            per_stock = pf.deployable_cash() / num_to_buy

            for tk in buy_candidates[:num_to_buy]:
                oid = self._next_order_id(date_str)
                pf.buy_position(tk, inds[tk]["price"], per_stock, oid)

        # BPS overlay
        if bps_pct > 0:
            self._add_bps_overlay(pf, prices, inds, date_str, bps_pct)

    def _execute_rsi_mr(
        self, pf: PortfolioState, prices: Dict[str, float],
        inds: Dict[str, dict], date_str: str,
        bps_pct: float = 0.0,
    ):
        """RSI Mean Reversion: Buy RSI < 30, sell RSI > 70. Max 2 positions."""
        for tk in TICKERS:
            price = inds[tk]["price"]
            rsi = inds[tk]["rsi14"]
            if np.isnan(price) or np.isnan(rsi):
                continue

            if tk in pf.positions and rsi > 70:
                oid = self._next_order_id(date_str)
                pf.sell_position(tk, prices, oid)

            elif tk not in pf.positions and rsi < 30:
                if len(pf.positions) < 2:
                    remaining = pf.deployable_cash()
                    n_buy = 2 - len(pf.positions)
                    per_stock = remaining / n_buy if n_buy > 0 else 0
                    if per_stock > 0:
                        oid = self._next_order_id(date_str)
                        pf.buy_position(tk, price, per_stock, oid)

        if bps_pct > 0:
            self._add_bps_overlay(pf, prices, inds, date_str, bps_pct)

    def _execute_ma_crossover(
        self, pf: PortfolioState, prices: Dict[str, float],
        inds: Dict[str, dict], date_str: str,
        minimal: bool = False,
    ):
        """MA Crossover: Buy golden cross, sell death cross."""
        for tk in TICKERS:
            ma50 = inds[tk]["ma50"]
            ma200 = inds[tk]["ma200"]
            price = inds[tk]["price"]
            if np.isnan(ma50) or np.isnan(ma200) or np.isnan(price):
                continue

            current_state = "GOLDEN" if ma50 > ma200 else "DEAD"
            prev_s = self._ma_prev_state.get(tk, "DEAD")

            if current_state == "GOLDEN" and prev_s == "DEAD":
                if tk not in pf.positions:
                    remaining = pf.deployable_cash()
                    n_slots = MAX_POSITIONS - len(pf.positions)
                    if n_slots > 0:
                        per_stock = remaining / n_slots
                        oid = self._next_order_id(date_str)
                        pf.buy_position(tk, price, per_stock, oid)

            elif current_state == "DEAD" and prev_s == "GOLDEN":
                if tk in pf.positions:
                    oid = self._next_order_id(date_str)
                    pf.sell_position(tk, prices, oid)

            self._ma_prev_state[tk] = current_state

        # Minimal mode: sell half of positions
        if minimal and pf.positions:
            for tk in list(pf.positions.keys()):
                pos = pf.positions[tk]
                if pos["shares"] > SHARES_PER_LOT:
                    half_shares = (pos["shares"] // (2 * SHARES_PER_LOT)) * SHARES_PER_LOT
                    if half_shares > 0:
                        px = prices.get(tk, 0)
                        if px > 0:
                            proceeds = half_shares * px * (1 - COMMISSION_PER_SIDE)
                            cost_portion = pos["cost_basis"] * (half_shares / pos["shares"])
                            pnl = proceeds - cost_portion
                            pf.cash += proceeds
                            pf.positions[tk]["shares"] -= half_shares
                            pf.positions[tk]["cost_basis"] -= cost_portion
                            oid = self._next_order_id(date_str)
                            pf.trades.append({
                                "order_id": oid,
                                "type": "SELL_PARTIAL",
                                "ticker": tk,
                                "shares": half_shares,
                                "price": px,
                                "pnl": round(pnl, 2),
                                "pnl_pct": round(
                                    pnl / cost_portion * 100, 2
                                ) if cost_portion > 0 else 0,
                            })

    def _add_bps_overlay(
        self, pf: PortfolioState, prices: Dict[str, float],
        inds: Dict[str, dict], date_str: str,
        bps_pct: float,
    ):
        """Add Bull Put Spread overlay to existing stock positions."""
        nav = pf.total_equity(prices)
        if nav <= 0:
            return

        for tk in list(pf.positions.keys()):
            if tk not in prices or np.isnan(prices[tk]):
                continue

            pos = pf.positions[tk]
            sigma = inds[tk]["vol20"] if not np.isnan(inds[tk]["vol20"]) else 0.35

            # Calculate BPS shares based on position
            bps_shares = int(pos["shares"] * bps_pct / 100) * SHARES_PER_LOT
            bps_shares = max(SHARES_PER_LOT, bps_shares // SHARES_PER_LOT * SHARES_PER_LOT)
            if bps_shares == 0:
                continue

            entry_price = prices[tk]
            short_strike = entry_price * BPS_OTM_PCT
            long_strike = entry_price * BPS_FAR_OTM_PCT
            T = BPS_DTE / 365.0

            short_premium = black_scholes_put(entry_price, short_strike, T, RISK_FREE_RATE, sigma)
            long_premium = black_scholes_put(entry_price, long_strike, T, RISK_FREE_RATE, sigma)
            net_credit = max(0, short_premium - long_premium)

            premium_received = net_credit * bps_shares
            pf.cash += premium_received

            oid = self._next_order_id(date_str)
            pf.trades.append({
                "order_id": oid,
                "type": "BPS_PREMIUM",
                "ticker": tk,
                "shares": bps_shares,
                "price": entry_price,
                "short_strike": round(short_strike, 2),
                "long_strike": round(long_strike, 2),
                "net_credit_per_share": round(net_credit, 4),
                "premium": round(premium_received, 2),
                "bps_pct": bps_pct,
            })


# ═══════════════════════════════════════════════════════
# INDICATOR HELPER
# ═══════════════════════════════════════════════════════

def get_indicators(dfs: Dict[str, pd.DataFrame], date) -> Dict[str, dict]:
    """Get all indicators for all tickers at a specific date."""
    ind = {}
    for tk in TICKERS:
        df = dfs[tk]
        row = df[df["Date"] == date]
        if row.empty:
            ind[tk] = {
                "price": np.nan, "ma50": np.nan, "ma200": np.nan,
                "rsi14": np.nan, "high20": np.nan, "low20": np.nan,
                "vol20": np.nan, "ret3m": np.nan, "ret1m": np.nan,
                "adx": np.nan,
            }
        else:
            r = row.iloc[0]
            ind[tk] = {
                "price": float(r["Close"]) if not pd.isna(r["Close"]) else np.nan,
                "ma50": float(r["MA50"]) if "MA50" in r and not pd.isna(r["MA50"]) else np.nan,
                "ma200": float(r["MA200"]) if "MA200" in r and not pd.isna(r["MA200"]) else np.nan,
                "rsi14": float(r["RSI14"]) if "RSI14" in r and not pd.isna(r["RSI14"]) else np.nan,
                "high20": float(r["High20"]) if "High20" in r and not pd.isna(r["High20"]) else np.nan,
                "low20": float(r["Low20"]) if "Low20" in r and not pd.isna(r["Low20"]) else np.nan,
                "vol20": float(r["Vol20"]) if "Vol20" in r and not pd.isna(r["Vol20"]) else np.nan,
                "ret3m": float(r["Return3M"]) if "Return3M" in r and not pd.isna(r["Return3M"]) else np.nan,
                "ret1m": float(r["Return1M"]) if "Return1M" in r and not pd.isna(r["Return1M"]) else np.nan,
                "adx": float(r["ADX"]) if "ADX" in r and not pd.isna(r["ADX"]) else np.nan,
            }
    return ind


def get_prices(dfs: Dict[str, pd.DataFrame], date) -> Dict[str, float]:
    """Get closing prices for all tickers at a date."""
    prices = {}
    for tk in TICKERS:
        df = dfs[tk]
        row = df[df["Date"] == date]
        if not row.empty:
            prices[tk] = float(row.iloc[0]["Close"])
        else:
            prices[tk] = np.nan
    return prices

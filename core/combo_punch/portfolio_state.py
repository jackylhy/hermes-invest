#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PortfolioState — 組合拳持倉狀態追蹤器
提供 Orchestrator 所需的完整持倉視圖，支援正股 + 期權複合持倉。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import pandas as pd


@dataclass
class StockHolding:
    """正股持倉"""
    ticker: str
    qty: int
    avg_cost: float
    current_price: float = 0.0

    @property
    def market_value(self) -> float:
        return self.qty * self.current_price

    @property
    def cost_basis(self) -> float:
        return self.qty * self.avg_cost

    @property
    def unrealized_pnl(self) -> float:
        return self.market_value - self.cost_basis

    @property
    def pnl_pct(self) -> float:
        if self.cost_basis > 0:
            return (self.current_price - self.avg_cost) / self.avg_cost * 100
        return 0.0


@dataclass
class OptionHolding:
    """期權持倉"""
    ticker: str
    option_type: str  # "CALL" | "PUT"
    strategy: str  # "COVERED_CALL" | "PROTECTIVE_PUT" | "BULL_PUT_SPREAD" | ...
    strike: float
    expiry: str  # "YYYY-MM-DD"
    qty: int  # 正=LONG, 負=SHORT
    premium: float  # 每合約 premium (已收/已付)

    @property
    def direction(self) -> str:
        return "LONG" if self.qty > 0 else "SHORT"

    @property
    def is_short(self) -> bool:
        return self.qty < 0

    @property
    def is_long(self) -> bool:
        return self.qty > 0


class PortfolioState:
    """
    組合拳決策所需的完整持倉視圖

    Usage:
        state = PortfolioState()
        state.add_stock("0700.HK", qty=100, avg_cost=450.0)
        state.has_stock("0700.HK")  # → True
        state.has_covered_call("0700.HK")  # → False
    """

    def __init__(self):
        self.stock_positions: Dict[str, StockHolding] = {}
        self.option_positions: Dict[str, List[OptionHolding]] = {}
        self._cash: float = 100000.0

    # ── 正股持倉操作 ──

    def add_stock(self, ticker: str, qty: int, avg_cost: float):
        """新增/更新正股持倉"""
        if ticker in self.stock_positions:
            existing = self.stock_positions[ticker]
            total_qty = existing.qty + qty
            if total_qty > 0:
                total_cost = existing.cost_basis + (qty * avg_cost)
                new_avg = total_cost / total_qty
                existing.qty = total_qty
                existing.avg_cost = new_avg
            else:
                # 全部賣出
                del self.stock_positions[ticker]
        elif qty > 0:
            self.stock_positions[ticker] = StockHolding(
                ticker=ticker, qty=qty, avg_cost=avg_cost
            )

    def remove_stock(self, ticker: str):
        """移除正股持倉"""
        self.stock_positions.pop(ticker, None)

    def has_stock(self, ticker: str) -> bool:
        """是否持有該股正股"""
        return ticker in self.stock_positions and self.stock_positions[ticker].qty > 0

    def get_stock_pnl(self, ticker: str, current_price: float) -> float:
        """計算正股持倉盈虧"""
        if ticker not in self.stock_positions:
            return 0.0
        pos = self.stock_positions[ticker]
        return (current_price - pos.avg_cost) * pos.qty

    def get_stock_qty(self, ticker: str) -> int:
        """獲取正股持倉數量"""
        if ticker in self.stock_positions:
            return self.stock_positions[ticker].qty
        return 0

    # ── 期權持倉操作 ──

    def add_option(self, ticker: str, option: OptionHolding):
        """新增期權持倉"""
        if ticker not in self.option_positions:
            self.option_positions[ticker] = []
        self.option_positions[ticker].append(option)

    def remove_option(self, ticker: str, strategy: Optional[str] = None):
        """移除期權持倉"""
        if ticker not in self.option_positions:
            return
        if strategy:
            self.option_positions[ticker] = [
                o for o in self.option_positions[ticker]
                if o.strategy != strategy
            ]
        else:
            self.option_positions.pop(ticker, None)

    def has_covered_call(self, ticker: str) -> bool:
        """是否有 Covered Call 持倉"""
        return any(
            o.strategy == "COVERED_CALL" and o.is_short
            for o in self.option_positions.get(ticker, [])
        )

    def has_protective_put(self, ticker: str) -> bool:
        """是否有 Protective Put 持倉"""
        return any(
            o.strategy == "PROTECTIVE_PUT" and o.is_long
            for o in self.option_positions.get(ticker, [])
        )

    def has_bull_put_spread(self, ticker: str) -> bool:
        """是否有 Bull Put Spread 持倉"""
        return any(
            o.strategy == "BULL_PUT_SPREAD"
            for o in self.option_positions.get(ticker, [])
        )

    def has_any_option(self, ticker: str) -> bool:
        """是否有任何期權持倉"""
        return ticker in self.option_positions and len(self.option_positions[ticker]) > 0

    def get_option_positions(self, ticker: str) -> List[OptionHolding]:
        """獲取該股所有期權持倉"""
        return self.option_positions.get(ticker, [])

    # ── 現金管理 ──

    @property
    def cash(self) -> float:
        return self._cash

    def use_cash(self, amount: float):
        """使用現金"""
        self._cash -= amount

    def add_cash(self, amount: float):
        """增加現金"""
        self._cash += amount

    # ── DataFrame 更新 ──

    def update_from_positions(self, positions_df: Optional[pd.DataFrame]):
        """
        從 DataFrame 更新持倉狀態

        Args:
            positions_df: DataFrame with columns [code, qty, cost_price, market_val, ...]
        """
        if positions_df is None or positions_df.empty:
            return

        # 清空重建
        self.stock_positions = {}
        for _, row in positions_df.iterrows():
            ticker = row.get("code", "")
            qty = int(row.get("qty", 0))
            cost = float(row.get("cost_price", 0))
            if qty > 0:
                self.stock_positions[ticker] = StockHolding(
                    ticker=ticker, qty=qty, avg_cost=cost
                )

    # ── 摘要 ──

    def summary(self) -> str:
        """文字摘要"""
        lines = []
        lines.append(f"💰 現金: HKD {self._cash:,.0f}")
        lines.append(f"📦 正股持倉: {len(self.stock_positions)} 隻")
        for ticker, pos in self.stock_positions.items():
            lines.append(f"  • {ticker}: {pos.qty} 股 @ {pos.avg_cost:.2f}")
        lines.append(f"📋 期權持倉: {sum(len(v) for v in self.option_positions.values())} 張")
        for ticker, opts in self.option_positions.items():
            for o in opts:
                lines.append(
                    f"  • {ticker} {o.strategy} {o.option_type} "
                    f"Strike={o.strike:.2f} Qty={o.qty}"
                )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

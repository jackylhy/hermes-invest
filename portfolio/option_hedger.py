"""
期權對沖模組
Delta neutral, vega neutral 對沖計算，每日自動下單
"""

from typing import Dict, List, Optional

import numpy as np


class OptionHedger:
    """期權對沖器（Delta/vega neutral 對沖計算）"""

    def __init__(self):
        """初始化對沖器"""
        self.delta_tolerance = 0.1  # Delta tolerance（小於此值視為 neutral）
        self.vega_tolerance = 0.1  # Vega tolerance（小於此值視為 neutral）

    def calculate_portfolio_greeks(
        self, positions: List[Dict]
    ) -> Dict:
        """
        計算 portfolio greeks（從持倉計算）

        Args:
            positions: 持倉列表，包含 code, qty, delta, gamma, theta, vega, rho

        Returns:
            portfolio greeks 字典
        """
        try:
            # 初始化 portfolio greeks
            portfolio_delta = 0
            portfolio_gamma = 0
            portfolio_theta = 0
            portfolio_vega = 0
            portfolio_rho = 0

            # 計算 each position 的 greeks（乘以 qty）
            for pos in positions:
                code = pos["code"]
                qty = pos["qty"]  # 股數（正股=1，期權=100）
                delta = pos.get("delta", 0)
                gamma = pos.get("gamma", 0)
                theta = pos.get("theta", 0)
                vega = pos.get("vega", 0)
                rho = pos.get("rho", 0)

                # 期權 1 張 = 100 股，正股 1 股 = 1
                if "option" in code.lower():
                    qty_multiplier = 100  # 期權 1 張
                else:
                    qty_multiplier = 1  # 正股 1 股

                portfolio_delta += delta * qty * qty_multiplier
                portfolio_gamma += gamma * qty * qty_multiplier
                portfolio_theta += theta * qty * qty_multiplier
                portfolio_vega += vega * qty * qty_multiplier
                portfolio_rho += rho * qty * qty_multiplier

            return {
                "delta": round(portfolio_delta, 4),
                "gamma": round(portfolio_gamma, 6),
                "theta": round(
                    portfolio_theta, 4
                ),  # 每日 Theta（全年 252 交易日）
                "vega": round(
                    portfolio_vega, 4
                ),  # 每 1% 波動率變動
                "rho": round(
                    portfolio_rho, 4
                ),  # 每 1% 利率變動
            }

        except Exception as e:
            print(f"❌ portfolio greeks 計算失敗: {e}")
            return {
                "delta": None,
                "gamma": None,
                "theta": None,
                "vega": None,
                "rho": None,
            }

    def calculate_hedge(
        self, portfolio_greeks: Dict, option_chain: List[Dict]
    ) -> Dict:
        """
        計算 hedge（從 portfolio greeks + option_chain 推斷所需期權）

        Args:
            portfolio_greeks: portfolio greeks 字典
            option_chain: 期權_chain 列表

        Returns:
            hedge 計算結果字典（所需期權代碼 + 數量）
        """
        try:
            # 初始化 hedge 計算
            delta_hedge = None  # Delta neutral 所需期權
            vega_hedge = None  # Vega neutral 所需期權

            # Delta neutral（從 ATM CALL/PUT 選擇）
            at_the_money_call = None
            at_the_money_put = None

            for opt in option_chain:
                if abs(
                    float(opt["strike_price"])
                    - portfolio_greeks.get("current_stock_price", 0)
                ) < 1:
                    if opt["option_type"] == "CALL":
                        at_the_money_call = opt
                    else:
                        at_the_money_put = opt

            # 計算所需 CALL/PUT 數量（Delta neutral）
            if at_the_money_call:
                call_delta = at_the_money_call.get(
                    "delta", 0
                )
                if abs(call_delta) > 1e-6:
                    delta_hedge_qty = -(
                        portfolio_greeks["delta"]
                        / (call_delta * 100)
                    )  # 期權 1 張 = 100 股
                    delta_hedge = {
                        "code": at_the_money_call["code"],
                        "option_type": "CALL",
                        "strike_price": at_the_money_call["strike_price"],
                        "qty": round(
                            delta_hedge_qty, 2
                        ),
                    }

            if at_the_money_put:
                put_delta = at_the_money_put.get(
                    "delta", 0
                )
                if abs(put_delta) > 1e-6:
                    delta_hedge_qty = -(
                        portfolio_greeks["delta"]
                        / (put_delta * 100)
                    )
                    delta_hedge = {
                        "code": at_the_money_put["code"],
                        "option_type": "PUT",
                        "strike_price": at_the_money_put["strike_price"],
                        "qty": round(
                            delta_hedge_qty, 2
                        ),
                    }

            # Vega neutral（從遠期 ATM CALL 選擇）
            farthest_call = None
            for opt in option_chain:
                if (
                    opt["option_type"] == "CALL"
                    and (farthest_call is None)
                    or (
                        opt["expiry_date"]
                        > farthest_call["expiry_date"]
                    )
                ):
                    farthest_call = opt

            if farthest_call:
                vega_call = farthest_call.get(
                    "vega", 0
                )
                if abs(vega_call) > 1e-6:
                    vega_hedge_qty = -(
                        portfolio_greeks["vega"]
                        / (vega_call * 100)
                    )
                    vega_hedge = {
                        "code": farthest_call["code"],
                        "option_type": "CALL",
                        "strike_price": farthest_call["strike_price"],
                        "expiry_date": farthest_call["expiry_date"],
                        "qty": round(
                            vega_hedge_qty, 2
                        ),
                    }

            # 判斷是否 neutral（ tolerance 內）
            is_delta_neutral = (
                abs(portfolio_greeks["delta"])
                < self.delta_tolerance
            )
            is_vega_neutral = (
                abs(portfolio_greeks["vega"])
                < self.vega_tolerance
            )

            return {
                "current_delta": portfolio_greeks["delta"],
                "current_vega": portfolio_greeks["vega"],
                "is_delta_neutral": is_delta_neutral,
                "delta_hedge": delta_hedge,  # None 表示 already neutral
                "is_vega_neutral": is_vega_neutral,
                "vega_hedge": vega_hedge,  # None 表示 already neutral
            }

        except Exception as e:
            print(f"❌ hedge 計算失敗: {e}")
            return {
                "current_delta": portfolio_greeks["delta"],
                "current_vega": portfolio_greeks["vega"],
                "is_delta_neutral": None,
                "delta_hedge": None,
                "is_vega_neutral": None,
                "vega_hedge": None,
            }

    def calculate_stock_replacement(
        self, option_chain: List[Dict], stock_price: float
    ) -> Dict:
        """
        計算 Stock Replacement（期權 vs 正股，比較杠杆效果）

        Args:
            option_chain: 期權_chain 列表
            stock_price: 正股價格

        Returns:
            Stock Replacement 計算結果字典
        """
        try:
            # 取得 ATM CALL + PUT
            at_the_money_call = None
            at_the_money_put = None

            for opt in option_chain:
                if abs(
                    float(opt["strike_price"]) - stock_price
                ) < 1:
                    if opt["option_type"] == "CALL":
                        at_the_money_call = opt
                    else:
                        at_the_money_put = opt

            if not at_the_money_call or not at_the_money_put:
                return {
                    "strategy": "StockReplacement",
                    "stock_price": stock_price,
                    "call_price": None,
                    "put_price": None,
                    "call_leverage": None,
                    "put_leverage": None,
                }

            # Stock Replacement（買入 CALL + 出售 PUT，等效於買入正股）
            # Cost = CALL 價格 - PUT 價格（净_debit/credit）
            net_cost = (
                at_the_money_call["last_price"]
                - at_the_money_put["last_price"]
            )

            # Stock Cost = stock_price（買入 1 股）
            stock_cost = stock_price

            # Leverage（ Stock Cost / Net Cost）
            call_leverage = (
                stock_cost / net_cost
                if net_cost > 0
                else None
            )

            # Put 價格（買入 PUT，等效於「買入正股 + 出售 CALL」）
            put_leverage = (
                stock_cost
                / at_the_money_put["last_price"]
                if at_the_money_put["last_price"] > 0
                else None
            )

            return {
                "strategy": "StockReplacement",
                "stock_price": stock_price,
                "call_price": at_the_money_call["last_price"],
                "put_price": at_the_money_put["last_price"],
                "net_cost_HKD": round(
                    net_cost, 2
                ),  # CALL - PUT（净_debit/credit）
                "call_leverage": round(
                    call_leverage, 2
                ) if call_leverage else None,
                "put_leverage": round(
                    put_leverage, 2
                ) if put_leverage else None,
            }

        except Exception as e:
            print(f"❌ Stock Replacement 計算失敗: {e}")
            return {
                "strategy": "StockReplacement",
                "stock_price": stock_price,
                "call_price": None,
                "put_price": None,
                "net_cost_HKD": None,
                "call_leverage": None,
                "put_leverage": None,
            }


# 初始化單例（供其他模組使用）
option_hedger = OptionHedger()

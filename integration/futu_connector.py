#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Futu OpenD Connector - Live Trading Integration
正股 + 期權雙策略連接 Futu OpenD API

Usage:
    from integration.futu_connector import FutuOpenDConnector
    conn = FutuOpenDConnector()
    conn.connect()

Notes:
    - macOS GUI 版 OpenD 已處理登入，毋須 cert JSON
    - 預設 host=127.0.0.1, port=11111（macOS 本地 OpenD）
    - get_*() 前必須先 subscribe()
"""

from typing import Dict, List, Optional, Set
import futu as ft


class FutuOpenDConnector:
    """Futu OpenD 連接器（正股 + 期權）"""

    def __init__(self, host: str = "127.0.0.1", port: int = 11111):
        self.host = host
        self.port = port
        self.connected = False
        self.quote_ctx: Optional[ft.OpenQuoteContext] = None
        self.order_ctx: Optional[ft.TRTOrderContext] = None
        self._subscribed: Set[str] = set()  # 追蹤已訂閱 ticker

    def connect(self) -> bool:
        """連接到 Futu OpenD（Quote 先行，Order 按需）"""
        try:
            # Quote context — always works with GUI OpenD
            self.quote_ctx = ft.OpenQuoteContext(
                host=self.host, port=self.port
            )
            self.connected = True

            ret, data = self.quote_ctx.get_global_state()
            if ret == 0:
                state = data if isinstance(data, dict) else {}
                print(f"✅ Futu OpenD connected | qot_logined={state.get('qot_logined')} | market_hk={state.get('market_hk')}")
            else:
                print(f"✅ Futu OpenD connected (state check skipped)")

            return True

        except Exception as e:
            print(f"❌ Futu OpenD connection failed: {e}")
            return False

    def connect_trade(self) -> bool:
        """連接交易功能（需 OpenD GUI 已登入賬戶並解鎖交易）"""
        if not self.connected:
            raise RuntimeError("Must call connect() first")
        try:
            self.order_ctx = ft.OpenUSTradeContext(
                host=self.host, port=self.port
            )
            print("✅ Trade context connected (US)")
            return True
        except Exception as e:
            print(f"⚠️ Trade context failed: {e}")
            return False

    def _ensure_subscribed(self, ticker: str) -> bool:
        """確保已訂閱 Basic 數據（get_*() 前必須 subscribe）"""
        if ticker in self._subscribed:
            return True

        ret, data = self.quote_ctx.subscribe([ticker], [ft.SubType.QUOTE])
        if ret != 0:
            print(f"⚠️ subscribe({ticker}) failed: {data}")
            return False

        self._subscribed.add(ticker)
        return True

    def disconnect(self) -> None:
        """斷開 Futu OpenD 連接"""
        if self.quote_ctx:
            self.quote_ctx.close()
        if self.order_ctx:
            self.order_ctx.close()
        self.connected = False
        self._subscribed.clear()

    def get_stock_quote(self, ticker: str) -> Dict:
        """獲取正股即時報價"""
        if not self.connected:
            raise RuntimeError("Not connected to Futu OpenD")

        try:
            # ⚠️ 必須先 subscribe！
            if not self._ensure_subscribed(ticker):
                return {"error": f"subscribe failed for {ticker}"}

            ret, data = self.quote_ctx.get_stock_quote([ticker])
            if ret != 0:
                return {"error": str(data)}

            quote = data.iloc[0].to_dict()
            return {
                "ticker": quote.get("code", ticker),
                "last_price": quote.get("last_price", 0.0),
                "open_price": quote.get("open_price", 0.0),
                "high_price": quote.get("high_price", 0.0),
                "low_price": quote.get("low_price", 0.0),
                "close_price": quote.get("pre_close_price", 0.0),
                "volume": int(quote.get("volume", 0)),
                "turnover": quote.get("turnover", 0.0),
                "amplitude": quote.get("amplitude", 0.0),
                "volume_ratio": quote.get("volume_ratio", 0.0),
            }

        except Exception as e:
            return {"error": str(e)}

    def place_order(
        self,
        ticker: str,
        qty: int,
        price: float,
        side: str,
        order_type: int = 0,
        time_in_force: int = 0
    ) -> Dict:
        """下單（正股 + 期權）"""
        if not self.connected:
            raise RuntimeError("Not connected to Futu OpenD")

        try:
            ret, data = self.order_ctx.place_order(
                qty=qty,
                price=price,
                side=side,
                code=ticker,
                order_type=order_type,
                time_in_force=time_in_force
            )

            if ret != 0:
                return {"error": data}

            return {
                "order_id": data.get("order_id", ""),
                " qty": qty,
                "price": price,
                "side": side,
                "code": ticker
            }

        except Exception as e:
            return {"error": str(e)}

    def cancel_order(self, order_id: str) -> Dict:
        """取消訂單（正股 + 期權）"""
        if not self.connected:
            raise RuntimeError("Not connected to Futu OpenD")

        try:
            ret, data = self.order_ctx.modify_order(
                modify_type=2,
                order_id=order_id
            )

            if ret != 0:
                return {"error": data}

            return {
                "order_id": order_id,
                "status": "cancelled"
            }

        except Exception as e:
            return {"error": str(e)}

    def get_position(self) -> List[Dict]:
        """獲取持倉（正股 + 期權）"""
        if not self.connected:
            raise RuntimeError("Not connected to Futu OpenD")

        try:
            ret, data = self.order_ctx.query_position_list()

            if ret != 0:
                return []

            positions = []
            for _, row in data.iterrows():
                pos = row.to_dict()
                positions.append({
                    "ticker": pos.get("code", ""),
                    "name": pos.get("stock_name", ""),
                    "position_side": pos.get("position_side", ""),
                    "cost_price": pos.get("cost_price", 0.0),
                    "current_price": pos.get("price", 0.0),
                    "position_qty": int(pos.get("quantity", 0)),
                    "floating_pnl": pos.get("floating_pl", 0.0),
                    "realized_pnl": pos.get("realized_pl", 0.0)
                })

            return positions

        except Exception as e:
            return []

    def calculate_pnl(self, ticker: str) -> Dict:
        """計算單一標的盈虧（正股 + 期權）"""
        positions = self.get_position()

        for pos in positions:
            if pos["ticker"] == ticker:
                return {
                    "ticker": ticker,
                    "cost_basis": pos["cost_price"] * pos["position_qty"],
                    "current_value": pos["current_price"] * pos["position_qty"],
                    "unrealized_pnl": pos["floating_pnl"],
                    "realized_pnl": pos["realized_pnl"],
                    "total_pnl": pos["floating_pnl"] + pos["realized_pnl"]
                }

        return {"error": "Ticker not found in positions"}

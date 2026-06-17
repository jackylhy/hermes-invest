#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RiskGuard — 極簡風險防護層
基於 backtest 數據：只加 ATR 固定止蝕（+6% 回報改善），唔加複雜機制

Design principles (data-driven):
  - ATR stop ONLY (追蹤/時間/硬止蝕全部殺回報)
  - Donchian exit 係主要逃生機制
  - RiskGuard 只係安全網（次級防護）
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
import json


@dataclass
class RiskProfile:
    """每隻股票嘅風險參數"""
    ticker: str
    atr_stop_multiple: float = 2.0     # ATR 倍數
    max_position_pct: float = 0.30     # 最大倉位佔比
    alert_threshold_pct: float = 0.05  # 回撤警報線


@dataclass
class GuardSignal:
    """RiskGuard 輸出"""
    ticker: str
    timestamp: str
    entry_price: float
    current_price: float
    stop_price: float
    atr: float
    status: str           # "safe" | "warning" | "breached"
    drawdown_pct: float   # 由入場價計嘅回撤
    distance_to_stop_pct: float  # 距離止蝕仲有幾遠


class RiskGuard:
    """
    極簡風險防護層

    Usage:
        guard = RiskGuard()
        guard.set_stop("0700.HK", entry_price=455.20, atr=12.67)
        status = guard.check("0700.HK", current_price=440.00)
        # → GuardSignal(status="warning", drawdown_pct=-3.3%, distance_to_stop_pct=2.1%)
    """

    def __init__(self, atr_stop_multiple: float = 2.0):
        self.atr_stop_multiple = atr_stop_multiple
        self.positions: Dict[str, GuardSignal] = {}

    def set_stop(self, ticker: str, entry_price: float, atr: float) -> GuardSignal:
        """
        設定 ATR 止蝕位

        stop = entry_price - atr_stop_multiple * atr
        """
        stop_price = entry_price - self.atr_stop_multiple * atr
        signal = GuardSignal(
            ticker=ticker,
            timestamp=datetime.now().isoformat(),
            entry_price=entry_price,
            current_price=entry_price,
            stop_price=round(stop_price, 2),
            atr=round(atr, 2),
            status="safe",
            drawdown_pct=0.0,
            distance_to_stop_pct=round(self.atr_stop_multiple * atr / entry_price * 100, 1),
        )
        self.positions[ticker] = signal
        return signal

    def check(self, ticker: str, current_price: float) -> Optional[GuardSignal]:
        """
        檢查風險狀態

        Returns:
            GuardSignal with status: "safe" / "warning" (回撤>5%) / "breached" (跌穿止蝕)
        """
        if ticker not in self.positions:
            return None

        pos = self.positions[ticker]
        pos.current_price = current_price
        pos.drawdown_pct = round((current_price - pos.entry_price) / pos.entry_price * 100, 1)

        # 計算距離止蝕
        if current_price > pos.stop_price:
            pos.distance_to_stop_pct = round(
                (current_price - pos.stop_price) / pos.entry_price * 100, 1
            )
        else:
            pos.distance_to_stop_pct = 0.0

        # 判斷狀態
        if current_price <= pos.stop_price:
            pos.status = "breached"
        elif pos.drawdown_pct <= -5.0:
            pos.status = "warning"
        else:
            pos.status = "safe"

        pos.timestamp = datetime.now().isoformat()
        return pos

    def remove(self, ticker: str):
        """移除倉位追蹤"""
        self.positions.pop(ticker, None)

    def get_all_positions(self) -> List[GuardSignal]:
        """所有活躍倉位"""
        return list(self.positions.values())

    def get_breached(self) -> List[GuardSignal]:
        """所有已觸發止蝕嘅倉位"""
        return [p for p in self.positions.values() if p.status == "breached"]

    def get_warnings(self) -> List[GuardSignal]:
        """所有警報倉位"""
        return [p for p in self.positions.values() if p.status in ("warning", "breached")]

    # ── 從 FusedSignal 直接建立 ──

    @classmethod
    def from_fused_signal(cls, signal, atr: Optional[float] = None) -> "RiskGuard":
        """
        由 SignalFusionEngine 嘅 FusedSignal 建立 RiskGuard

        signal.stop_loss 已經係計算好嘅止蝕價
        """
        guard = cls()
        if signal.price > 0 and signal.stop_loss > 0:
            used_atr = atr or (signal.price - signal.stop_loss) / cls.atr_stop_multiple
            guard.set_stop(
                ticker=signal.ticker,
                entry_price=signal.price,
                atr=used_atr,
            )
        return guard

    # ── 摘要 ──

    def summary(self) -> str:
        """文字摘要"""
        lines = []
        for ticker, pos in self.positions.items():
            emoji = {"safe": "🟢", "warning": "🟡", "breached": "🔴"}.get(pos.status, "⚪")
            lines.append(
                f"  {emoji} {ticker}: 入場={pos.entry_price:.2f} "
                f"現價={pos.current_price:.2f} "
                f"止蝕={pos.stop_price:.2f} "
                f"({pos.drawdown_pct:+.1f}%, 距止蝕{pos.distance_to_stop_pct:.1f}%)"
            )
        return "\n".join(lines) if lines else "  冇活躍倉位"


# ── 獨立測試 ──

if __name__ == "__main__":
    # 模擬 騰訊入場
    guard = RiskGuard(atr_stop_multiple=2.0)

    # 入場
    sig = guard.set_stop("0700.HK", entry_price=455.20, atr=12.67)
    print(f"入場: {sig.entry_price:.2f}, 止蝕: {sig.stop_price:.2f} "
          f"(距離 {sig.distance_to_stop_pct:.1f}%)")

    # 模擬價格變化
    for price, desc in [
        (460.00, "微升"),
        (445.00, "回調 -2.2%"),
        (435.00, "跌近止蝕"),
        (429.00, "跌穿止蝕!"),
    ]:
        status = guard.check("0700.HK", price)
        print(f"  {desc}: 價={price:.2f} → {status.status} "
              f"(回撤{status.drawdown_pct:+.1f}%, 距止蝕{status.distance_to_stop_pct:.1f}%)")

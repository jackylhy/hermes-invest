#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UnifiedEvent — 統一事件格式
跨系統事件傳遞標準格式，由 SignalFusionEngine 輸出 →
ComboPunchOrchestrator 消費。
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
import uuid
import json


@dataclass
class UnifiedEvent:
    """
    統一的跨系統事件格式

    使用場景：
    - STOCK_SIGNAL: 由 SignalFusionEngine.fuse() 產生，Orchestrator 消費
    - POSITION_CHANGE: 追蹤倉位變化
    - OPTION_EXPIRY: 期權到期提醒
    """

    # ── 事件識別 ──
    event_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    type: str = "STOCK_SIGNAL"  # "STOCK_SIGNAL" | "POSITION_CHANGE" | "OPTION_EXPIRY"

    # ── 信號核心 ──
    ticker: str = ""  # e.g. "0700.HK"
    signal: str = "HOLD"  # "STRONG_BUY" | "BUY" | "SELL" | "HOLD"
    confidence: float = 0.0  # 0-1
    tier: str = "OPPOSE"  # "STRONG" | "MODERATE" | "WEAK" | "OPPOSE"

    # ── 價格資訊 ──
    price: float = 0.0
    target_price: float = 0.0
    stop_loss: float = 0.0
    rrr: float = 0.0  # Risk/Reward Ratio

    # ── 期權市場數據 ──
    iv_rank: Optional[float] = None  # 0-100, 隱波百分位

    # ── 中繼資料 ──
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    source: str = "FusionEngine"  # "FusionEngine" | "SignalMonitor" | "Manual"
    dimensions: Optional[Dict] = None  # 各維度分數明細
    reasons: Optional[List[str]] = None  # 信號理由

    # ── 處理狀態 ──
    processed: bool = False

    @classmethod
    def from_fused_signal(cls, fused_signal, iv_rank: Optional[float] = None) -> "UnifiedEvent":
        """
        由 FusedSignal 建立 UnifiedEvent
        """
        from engine.signal_fusion import FusedSignal
        return cls(
            type="STOCK_SIGNAL",
            ticker=fused_signal.ticker,
            signal=f"{fused_signal.tier}_BUY" if fused_signal.action == "BUY" else fused_signal.action,
            confidence=fused_signal.confidence,
            tier=fused_signal.tier,
            price=fused_signal.price,
            target_price=fused_signal.target_price,
            stop_loss=fused_signal.stop_loss,
            rrr=fused_signal.risk_reward_ratio,
            iv_rank=iv_rank,
            timestamp=fused_signal.timestamp,
            source="FusionEngine",
            dimensions=fused_signal.dimensions,
            reasons=fused_signal.reasons,
        )

    @classmethod
    def from_dict(cls, d: dict) -> "UnifiedEvent":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)

    def __repr__(self) -> str:
        emoji = {"STRONG_BUY": "🟢", "BUY": "🟡", "SELL": "🔴", "HOLD": "⚪"}.get(self.signal, "❓")
        iv_str = f" IV={self.iv_rank:.0f}" if self.iv_rank is not None else ""
        return (
            f"{emoji} {self.ticker} {self.signal} "
            f"信心={self.confidence:.0%}{iv_str} "
            f"價={self.price:.2f} → 目標={self.target_price:.2f}"
        )

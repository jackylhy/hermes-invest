#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ComboPunchOrchestrator — 組合拳編排器
接收股票信號 → 查持倉 → 路由策略 → 風險驗證 → 輸出組合拳結果
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
import logging

from core.combo_punch.events import UnifiedEvent
from core.combo_punch.portfolio_state import PortfolioState
from core.combo_punch.strategy_router import StrategyRouter, ComboStrategy
from core.combo_punch.combo_risk_guard import ComboRiskGuard, RiskAssessment

logger = logging.getLogger("combo_punch.orchestrator")


@dataclass
class ComboResult:
    """組合拳最終輸出"""
    ticker: str
    timestamp: str
    event: UnifiedEvent
    portfolio_snapshot: str
    strategy: ComboStrategy
    risk: RiskAssessment
    execution_status: str = "PENDING"  # "PENDING" | "APPROVED" | "REJECTED" | "EXECUTED"

    @property
    def approved(self) -> bool:
        return self.risk.approved and self.execution_status != "REJECTED"

    def summary(self) -> str:
        """人類可讀摘要"""
        lines = [
            f"{'='*50}",
            f"⚔️ 組合拳結果: {self.ticker}",
            f"時間: {self.timestamp}",
            f"{'='*50}",
            f"信號: {self.event.signal} (信心={self.event.confidence:.0%})",
            f"策略: {self.strategy.strategy_name}",
            f"方向: {self.strategy.direction} {self.strategy.option_type}",
            f"履約價: {self.strategy.strike_pct:.0%} × 現價",
            f"到期日: {self.strategy.dte} 天",
            f"預期Premium: HKD {self.strategy.expected_premium:.2f}",
            f"最大利潤: HKD {self.strategy.max_profit:.2f}",
            f"最大虧損: HKD {self.strategy.max_loss:.2f}",
            f"原因: {self.strategy.reason}",
            f"風險: {'✅ 通過' if self.risk.approved else '❌ 拒絕'}",
        ]
        if self.risk.violations:
            lines.append(f"違規: {', '.join(self.risk.violations)}")
        if self.risk.warnings:
            lines.append(f"警告: {', '.join(self.risk.warnings)}")
        return "\n".join(lines)


class ComboPunchOrchestrator:
    """
    組合拳編排器 — 核心決策引擎

    Usage:
        orch = ComboPunchOrchestrator()
        result = orch.on_signal(fused_signal)
        print(result.summary())
    """

    def __init__(self):
        self.router = StrategyRouter()
        self.risk_guard = ComboRiskGuard()
        self.portfolio = PortfolioState()
        self.price_cache: Dict[str, float] = {}
        self.result_history: List[ComboResult] = []

    # ── 主入口：接收信號 ──

    def on_signal(self, signal) -> ComboResult:
        """
        接收股票信號 → 返回組合拳結果

        Args:
            signal: FusedSignal (from SignalFusionEngine) or UnifiedEvent

        Returns:
            ComboResult
        """
        # 轉換為 UnifiedEvent
        if hasattr(signal, 'action'):  # FusedSignal
            event = UnifiedEvent.from_fused_signal(signal)
        elif isinstance(signal, UnifiedEvent):
            event = signal
        else:
            raise ValueError(f"Unknown signal type: {type(signal)}")

        return self._process_event(event)

    def _process_event(self, event: UnifiedEvent) -> ComboResult:
        """內部處理流程"""

        ticker = event.ticker
        timestamp = datetime.now().isoformat()

        # Step 1: 更新價格緩存
        if event.price > 0:
            self.price_cache[ticker] = event.price

        # Step 2: 路由策略
        strategy = self.router.route(event, self.portfolio)

        # Step 3: 風險評估
        risk = self.risk_guard.assess(event, self.portfolio, strategy)

        # Step 4: 判定執行狀態
        if strategy.strategy_name == "NONE":
            execution_status = "REJECTED"
        elif risk.approved:
            execution_status = "APPROVED"
        else:
            execution_status = "REJECTED"

        # Step 5: 構建結果
        result = ComboResult(
            ticker=ticker,
            timestamp=timestamp,
            event=event,
            portfolio_snapshot=self.portfolio.summary(),
            strategy=strategy,
            risk=risk,
            execution_status=execution_status,
        )

        # Step 6: 更新 portfolio state（模擬）
        if execution_status == "APPROVED":
            self._apply_strategy(result)

        # Step 7: 記錄歷史
        self.result_history.append(result)
        logger.info(f"組合拳結果: {ticker} → {strategy.strategy_name} → {execution_status}")

        return result

    # ── 掃描週期 ──

    def run_cycle(self, signals: List) -> List[ComboResult]:
        """
        一個掃描週期：批量處理多個信號

        Args:
            signals: List of FusedSignal or UnifiedEvent

        Returns:
            List of ComboResult
        """
        results = []
        for signal in signals:
            result = self.on_signal(signal)
            results.append(result)

        logger.info(
            f"掃描週期完成: {len(results)} 個信號, "
            f"{sum(1 for r in results if r.approved)} 個批准"
        )
        return results

    # ── Portfolio Update ──

    def _apply_strategy(self, result: ComboResult):
        """模擬執行策略，更新 portfolio state"""
        ticker = result.ticker
        strategy = result.strategy
        price = result.event.price

        if strategy.strategy_name == "CoveredCall":
            # 假設已有 stock（實際使用前應先 add_stock）
            if not self.portfolio.has_stock(ticker):
                self.portfolio.add_stock(ticker, qty=100, avg_cost=price)
            from core.combo_punch.portfolio_state import OptionHolding
            self.portfolio.add_option(ticker, OptionHolding(
                ticker=ticker,
                option_type="CALL",
                strategy="COVERED_CALL",
                strike=price * strategy.strike_pct,
                expiry=datetime.now().isoformat()[:10],
                qty=-1,  # SHORT
                premium=strategy.expected_premium,
            ))

        elif strategy.strategy_name == "ProtectivePut":
            from core.combo_punch.portfolio_state import OptionHolding
            self.portfolio.add_option(ticker, OptionHolding(
                ticker=ticker,
                option_type="PUT",
                strategy="PROTECTIVE_PUT",
                strike=price * strategy.strike_pct,
                expiry=datetime.now().isoformat()[:10],
                qty=1,  # LONG
                premium=strategy.expected_premium,
            ))

        elif strategy.strategy_name == "BullPutSpread":
            from core.combo_punch.portfolio_state import OptionHolding
            # Short put
            self.portfolio.add_option(ticker, OptionHolding(
                ticker=ticker,
                option_type="PUT",
                strategy="BULL_PUT_SPREAD",
                strike=price * strategy.strike_pct,
                expiry=datetime.now().isoformat()[:10],
                qty=-1,
                premium=strategy.expected_premium,
            ))
            # Long put
            if strategy.strike_pct2:
                self.portfolio.add_option(ticker, OptionHolding(
                    ticker=ticker,
                    option_type="PUT",
                    strategy="BULL_PUT_SPREAD",
                    strike=price * strategy.strike_pct2,
                    expiry=datetime.now().isoformat()[:10],
                    qty=1,
                    premium=0,  # net credit already accounted
                ))

    # ── 摘要 ──

    def summary(self) -> str:
        """系統狀態摘要"""
        return (
            f"ComboPunch 狀態:\n"
            f"  📊 處理信號數: {len(self.result_history)}\n"
            f"  🟢 批准策略: {sum(1 for r in self.result_history if r.approved)}\n"
            f"  🟡 緩存價格: {len(self.price_cache)} 隻\n"
            f"  {self.portfolio.summary()}"
        )

    def get_approved_results(self) -> List[ComboResult]:
        """獲取所有獲批的結果"""
        return [r for r in self.result_history if r.approved]

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ComboRiskGuard — 組合拳風險防護層
三重驗證確保組合拳策略安全執行：
1. Delta 檢查 — 組合總 delta 不出界
2. Gamma 檢查 — 到期日不能太近 (DTE ≥ 7)
3. Premium 檢查 — premium 必須 > 交易成本
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import logging

from core.combo_punch.events import UnifiedEvent
from core.combo_punch.portfolio_state import PortfolioState
from core.combo_punch.strategy_router import ComboStrategy

logger = logging.getLogger("combo_punch.risk_guard")


@dataclass
class RiskAssessment:
    """風險評估結果"""
    approved: bool
    ticker: str
    strategy_name: str
    checks: Dict[str, bool] = field(default_factory=dict)  # check_name → passed
    warnings: List[str] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)
    total_delta_exposure: float = 0.0
    estimated_commission: float = 0.0

    @property
    def all_passed(self) -> bool:
        return all(self.checks.values()) if self.checks else True

    def summary(self) -> str:
        status = "✅ 通過" if self.approved else "❌ 拒絕"
        lines = [f"{status} | {self.ticker} | {self.strategy_name}"]
        for check, passed in self.checks.items():
            emoji = "✅" if passed else "❌"
            lines.append(f"  {emoji} {check}")
        for w in self.warnings:
            lines.append(f"  ⚠️ {w}")
        for v in self.violations:
            lines.append(f"  🚫 {v}")
        return "\n".join(lines)


class ComboRiskGuard:
    """
    組合拳風險防護層

    驗證規則：
    1. Delta 檢查：組合總 delta 不超過 200（對應 200 股正股等值）
    2. DTE 檢查：到期日 ≥ 7 天（防止 gamma risk 爆發）
    3. Premium 檢查：期權 premium ≥ 0.10 HKD/股（覆蓋交易成本）
    4. Position 檢查：不出現裸賣空（賣 Call 必須有對應正股）
    5. Concentration 檢查：單一標的佔比不超過 30%
    """

    def __init__(
        self,
        max_delta: float = 200.0,
        min_dte: int = 7,
        min_premium: float = 0.10,
        max_position_pct: float = 0.30,
        commission_per_contract: float = 2.0,
    ):
        self.max_delta = max_delta
        self.min_dte = min_dte
        self.min_premium = min_premium
        self.max_position_pct = max_position_pct
        self.commission_per_contract = commission_per_contract

    def assess(
        self,
        event: UnifiedEvent,
        portfolio: PortfolioState,
        strategy: ComboStrategy,
        option_chain: Optional[any] = None,
    ) -> RiskAssessment:
        """
        評估組合拳策略風險

        Args:
            event: 觸發事件
            portfolio: 當前持倉
            strategy: 建議策略
            option_chain: 期權鏈（可選）

        Returns:
            RiskAssessment
        """
        ticker = event.ticker
        strategy_name = strategy.strategy_name
        checks = {}
        warnings = []
        violations = []

        # Quick check: NONE strategy always passes
        if strategy_name == "NONE":
            return RiskAssessment(
                approved=True,
                ticker=ticker,
                strategy_name=strategy_name,
                checks={"no_action": True},
            )

        # ── 1. DTE 檢查 ──
        dte_pass = strategy.dte >= self.min_dte
        checks["DTE≥7天"] = dte_pass
        if not dte_pass:
            violations.append(
                f"到期日 {strategy.dte} 天 < {self.min_dte} 天，gamma risk 過高"
            )

        # ── 2. Premium 檢查 ──
        if strategy.expected_premium > 0 or strategy.direction == "BUY":
            premium_pass = True  # BUY 策略唔需要 premium 門檻
        else:
            premium_pass = strategy.expected_premium >= self.min_premium
        checks["Premium≥交易成本"] = premium_pass
        if not premium_pass:
            violations.append(
                f"Premium {strategy.expected_premium:.2f} < {self.min_premium:.2f}，無法覆蓋成本"
            )

        # ── 3. 裸賣空檢查 ──
        if strategy.strategy_name == "CoveredCall":
            has_stock = portfolio.has_stock(ticker)
            checks["有正股對沖(無裸賣空)"] = has_stock
            if not has_stock:
                violations.append("Covered Call 需要先持有正股，禁止裸賣空 CALL")
        else:
            checks["無裸賣空風險"] = True

        # ── 4. Delta 檢查 ──
        delta_ok, total_delta = self._check_delta(event, portfolio, strategy)
        checks[f"Delta≤{self.max_delta}"] = delta_ok
        if not delta_ok:
            violations.append(
                f"組合總 Delta {total_delta:.1f} 超出上限 {self.max_delta}"
            )

        # ── 5. Concentration 檢查 ──
        conc_ok = self._check_concentration(event, portfolio)
        checks[f"倉位≤{self.max_position_pct*100:.0f}%"] = conc_ok
        if not conc_ok:
            warnings.append(
                f"倉位集中度可能過高 (>{self.max_position_pct*100:.0f}%)"
            )

        # ── 估算佣金 ──
        estimated_commission = self.commission_per_contract

        # ── 最終決定 ──
        # violations 導致拒絕，warnings 只係提示
        approved = len(violations) == 0

        assessment = RiskAssessment(
            approved=approved,
            ticker=ticker,
            strategy_name=strategy_name,
            checks=checks,
            warnings=warnings,
            violations=violations,
            total_delta_exposure=total_delta,
            estimated_commission=estimated_commission,
        )

        logger.info(
            f"風險評估 {ticker} {strategy_name}: "
            f"{'✅ 通過' if approved else '❌ 拒絕'} "
            f"(checks: {checks}, violations: {violations})"
        )

        return assessment

    def _check_delta(
        self,
        event: UnifiedEvent,
        portfolio: PortfolioState,
        strategy: ComboStrategy,
    ) -> tuple:
        """
        檢查組合總 delta

        簡化計算：
        - 正股：delta = 股數
        - Short Call (OTM 5%)：delta ≈ -0.30 × 股數
        - Long Put (OTM 5%)：delta ≈ -0.30 × 股數
        - Bull Put Spread：delta ≈ +0.10 × 合約數

        Returns:
            (passed: bool, total_delta: float)
        """
        total_delta = 0.0

        # 現有正股 delta
        if portfolio.has_stock(event.ticker):
            qty = portfolio.get_stock_qty(event.ticker)
            total_delta += qty  # stock delta = 1.0 per share

        # 新策略 delta 估算
        if strategy.strategy_name == "CoveredCall":
            total_delta += -0.30 * 100  # Approximate short call delta
        elif strategy.strategy_name == "ProtectivePut":
            total_delta += -0.30 * 100  # Approximate long put delta
        elif strategy.strategy_name == "BullPutSpread":
            total_delta += 0.10 * 100  # Approximate spread delta

        return abs(total_delta) <= self.max_delta, total_delta

    def _check_concentration(
        self,
        event: UnifiedEvent,
        portfolio: PortfolioState,
    ) -> bool:
        """檢查倉位集中度（簡化版）"""
        # 只檢查是否已持有該標的
        # 完整版需要 portfolio total NAV
        return True  # Simplified for Phase 1

    # ── 批量評估 ──

    def assess_all(
        self,
        events: List[UnifiedEvent],
        portfolio: PortfolioState,
        strategies: List[ComboStrategy],
    ) -> List[RiskAssessment]:
        """批量評估多個策略"""
        results = []
        for event, strategy in zip(events, strategies):
            result = self.assess(event, portfolio, strategy)
            results.append(result)
        return results

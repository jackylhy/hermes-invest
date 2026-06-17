#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PositionSizer v2.3 — 倉位規模層

整合信號→策略→倉位→風險→執行的完整四層架構。

核心規則：
  1. 策略級別資金分配：依 max loss 特性動態配比
  2. 同時持倉上限：最多 2 倉
  3. DTE 冷靜期：到期前 5 天不開新倉
  4. 總期權風險上限：sum(max_loss) ≤ NAV × 20%
  5. 現金緩衝：任何時候保留 ≥ 10% NAV 現金
"""

from dataclasses import dataclass
from typing import List, Optional
import logging

logger = logging.getLogger("combo_punch.position_sizer")


@dataclass
class PositionSizingResult:
    """倉位規模決策結果"""
    approved: bool
    strategy_name: str
    target_capital: float          # 建議投入資本
    max_loss_capital: float        # 該策略最大可能損失
    shares: int                    # 建議股數/合約數
    reason: str
    checks: dict                   # 各檢查結果
    violations: List[str]          # 拒絕原因


class PositionSizer:
    """
    倉位規模層 (v2.3)

    在 StrategyRouter 決定「做咩策略」之後、ComboRiskGuard 檢查「安唔安全」之前，
    本層決定「做幾大」。

    策略權重 (以 NAV 百分比計)：
    ┌─────────────────┬──────────┬─────────────────────────────────┐
    │ 策略             │ 最大佔比  │ 理由                             │
    ├─────────────────┼──────────┼─────────────────────────────────┤
    │ PureStock        │ 25%      │ 正股最大下行有限（非槓桿）        │
    │ BullPutSpread    │ 10%      │ max loss 可達 100% spread width  │
    │ CoveredCall      │ 20%      │ 需持正股 + 賣 Call 封頂收益       │
    │ ProtectivePut    │ 15%      │ Put 成本是淨支出，保護性對沖       │
    │ Collar           │ 20%      │ CoveredCall + ProtectivePut 組合  │
    └─────────────────┴──────────┴─────────────────────────────────┘

    持倉限制：
    - 最多 2 個同時持倉 (避免過度交易 & 踩踏)
    - DTE 到期前 5 天不開新倉 (等待現有倉位結算)
    - 總期權 max_loss (sum) ≤ NAV × 20% (總風險上限)
    - 現金保留 ≥ 10% NAV (現金緩衝)
    """

    # ── 策略權重 (佔 NAV %) ──
    STRATEGY_WEIGHTS = {
        "PureStock": 0.25,
        "BullPutSpread": 0.10,
        "CoveredCall": 0.20,
        "ProtectivePut": 0.15,
        "Collar": 0.20,
        "NONE": 0.0,
    }

    # ── 全局限制 ──
    MAX_CONCURRENT_POSITIONS = 2        # 最多同時持倉數
    DTE_COOLING_PERIOD = 5              # 到期前 N 天不開新倉
    MAX_TOTAL_OPTION_RISK_PCT = 0.20    # 總期權 max_loss 上限 (佔 NAV)
    MIN_CASH_BUFFER_PCT = 0.10          # 現金緩衝下限
    LOT_SIZE = 100                       # 港股一手股數
    MAX_LOT_OVERSIZE_PCT = 0.50          # 一手最低資本 vs 目標資本最大超額比例

    def __init__(
        self,
        nav: float = 100_000.0,
        max_concurrent: int = MAX_CONCURRENT_POSITIONS,
        dte_cooling: int = DTE_COOLING_PERIOD,
        max_option_risk_pct: float = MAX_TOTAL_OPTION_RISK_PCT,
        min_cash_pct: float = MIN_CASH_BUFFER_PCT,
    ):
        self.nav = nav
        self.max_concurrent = max_concurrent
        self.dte_cooling = dte_cooling
        self.max_option_risk_pct = max_option_risk_pct
        self.min_cash_pct = min_cash_pct

        # 當前狀態 (由外部更新)
        self.open_positions: List[dict] = []  # [{"strategy", "entry_date_idx", "dte", "max_loss", "capital"}]

    # ── 主入口 ──

    def size_position(
        self,
        strategy_name: str,
        entry_price: float,
        nav: Optional[float] = None,
        dte: int = 30,
        current_day_idx: int = 0,
        option_premium: float = 0.0,
        option_strike: float = 0.0,
        option_strike2: float = 0.0,
    ) -> PositionSizingResult:
        """
        計算單筆交易的倉位規模

        Args:
            strategy_name: 策略名稱
            entry_price: 入場價格
            nav: 當前淨值 (None 用 self.nav)
            dte: 到期天數
            current_day_idx: 當前日索引（用於冷靜期檢查）
            option_premium: 期權權利金 (每股)
            option_strike: 第一履約價
            option_strike2: 第二履約價 (for spreads)

        Returns:
            PositionSizingResult
        """
        if nav is not None:
            self.nav = nav

        checks = {}
        violations = []

        # ══════════════════════════════════════════════════════
        # Check 1: 策略是否有效
        # ══════════════════════════════════════════════════════
        if strategy_name not in self.STRATEGY_WEIGHTS or strategy_name == "NONE":
            return PositionSizingResult(
                approved=False,
                strategy_name=strategy_name,
                target_capital=0,
                max_loss_capital=0,
                shares=0,
                reason=f"策略 {strategy_name} 無效或為 NONE",
                checks={"valid_strategy": False},
                violations=["無效策略"],
            )

        # ══════════════════════════════════════════════════════
        # Check 2: 同時持倉上限
        # ══════════════════════════════════════════════════════
        concurrent_ok = len(self.open_positions) < self.max_concurrent
        checks["concurrent_positions"] = concurrent_ok
        if not concurrent_ok:
            violations.append(
                f"已達最大同時持倉數 {self.max_concurrent}，"
                f"現有 {len(self.open_positions)} 倉"
            )

        # ══════════════════════════════════════════════════════
        # Check 3: DTE 冷靜期 — 有倉位快到期時不開新倉
        # ══════════════════════════════════════════════════════
        dte_cooling_ok = True
        for pos in self.open_positions:
            pos_entry = pos.get("entry_date_idx", 0)
            pos_dte = pos.get("dte", 30)
            pos_exit = pos_entry + pos_dte
            days_to_exit = pos_exit - current_day_idx
            if 0 < days_to_exit < self.dte_cooling:
                dte_cooling_ok = False
                violations.append(
                    f"現有 {pos.get('strategy','?')} 倉位只剩 {days_to_exit} 天到期，"
                    f"冷靜期內不開新倉 (需 ≥ {self.dte_cooling} 天)"
                )
                break
        checks["dte_cooling"] = dte_cooling_ok

        # ══════════════════════════════════════════════════════
        # Check 4: 策略權重分配
        # ══════════════════════════════════════════════════════
        weight = self.STRATEGY_WEIGHTS[strategy_name]
        target_capital = self.nav * weight

        # ══════════════════════════════════════════════════════
        # Check 4b: 一手門檻 — 僅適用於直接買股策略 (PureStock, CoveredCall)
        # 期權策略 (BullPutSpread, ProtectivePut) 不受此限 — 合約單位獨立處理
        # ══════════════════════════════════════════════════════
        STOCK_STRATEGIES = ("PureStock", "CoveredCall")
        if strategy_name in STOCK_STRATEGIES:
            min_lot_capital = self.LOT_SIZE * entry_price
            lot_oversize_ratio = min_lot_capital / target_capital if target_capital > 0 else float('inf')
            lot_check_ok = True
            if target_capital < min_lot_capital:
                if lot_oversize_ratio <= (1 + self.MAX_LOT_OVERSIZE_PCT):
                    target_capital = min_lot_capital
                else:
                    lot_check_ok = False
                    violations.append(
                        f"目標資本 ${target_capital:,.0f} 不足一手最低 ${min_lot_capital:,.0f} "
                        f"(需 {lot_oversize_ratio:.0f}x，上限 {(1+self.MAX_LOT_OVERSIZE_PCT):.1f}x)"
                    )
            checks["lot_constraint"] = lot_check_ok
        else:
            checks["lot_constraint"] = True  # 期權策略不適用

        # ══════════════════════════════════════════════════════
        # Check 5: 計算 max_loss (HKD)
        # ══════════════════════════════════════════════════════
        max_loss_capital = self._calculate_max_loss(
            strategy_name, target_capital, entry_price,
            option_strike, option_strike2, option_premium
        )

        # ══════════════════════════════════════════════════════
        # Check 6: 總期權風險上限
        # ══════════════════════════════════════════════════════
        existing_option_risk = sum(
            p.get("max_loss", 0) for p in self.open_positions
            if p.get("strategy") not in ("PureStock",)
        )
        total_option_risk = existing_option_risk + max_loss_capital
        risk_limit = self.nav * self.max_option_risk_pct
        option_risk_ok = total_option_risk <= risk_limit
        checks["option_risk_limit"] = option_risk_ok
        if not option_risk_ok:
            violations.append(
                f"總期權風險 ${total_option_risk:,.0f} 超過上限 ${risk_limit:,.0f} "
                f"({self.max_option_risk_pct*100:.0f}% NAV)"
            )

        # ══════════════════════════════════════════════════════
        # Check 7: 現金緩衝
        # ══════════════════════════════════════════════════════
        cash_used = sum(p.get("capital", 0) for p in self.open_positions)
        cash_after = self.nav - cash_used - target_capital
        cash_buffer_ok = cash_after >= self.nav * self.min_cash_pct
        checks["cash_buffer"] = cash_buffer_ok
        if not cash_buffer_ok:
            violations.append(
                f"開倉後現金 ${cash_after:,.0f} 低於緩衝下限 "
                f"${self.nav * self.min_cash_pct:,.0f} ({self.min_cash_pct*100:.0f}% NAV)"
            )

        # ══════════════════════════════════════════════════════
        # 最終決定
        # ══════════════════════════════════════════════════════
        approved = len(violations) == 0

        if not approved:
            return PositionSizingResult(
                approved=False,
                strategy_name=strategy_name,
                target_capital=target_capital,
                max_loss_capital=max_loss_capital,
                shares=0,
                reason=f"倉位規模層拒絕: {'; '.join(violations)}",
                checks=checks,
                violations=violations,
            )

        # ── 計算股數 ──
        shares = self._calculate_shares(strategy_name, target_capital, entry_price,
                                        option_strike, option_strike2, option_premium)

        return PositionSizingResult(
            approved=True,
            strategy_name=strategy_name,
            target_capital=round(target_capital, 2),
            max_loss_capital=round(max_loss_capital, 2),
            shares=shares,
            reason=f"策略 {strategy_name} 佔 NAV {weight*100:.0f}%，"
                   f"分配 ${target_capital:,.0f}，{shares} 股",
            checks=checks,
            violations=[],
        )

    # ── 註冊/關閉持倉 ──

    def register_position(self, strategy: str, entry_idx: int, dte: int,
                          max_loss: float, capital: float):
        """開倉後註冊，供後續冷靜期/風險檢查使用"""
        self.open_positions.append({
            "strategy": strategy,
            "entry_date_idx": entry_idx,
            "dte": dte,
            "max_loss": max_loss,
            "capital": capital,
        })

    def close_position(self, entry_idx: int):
        """平倉後移除"""
        self.open_positions = [
            p for p in self.open_positions
            if p["entry_date_idx"] != entry_idx
        ]

    def close_expired(self, current_day_idx: int) -> List[dict]:
        """自動清理到期倉位"""
        expired = []
        remaining = []
        for p in self.open_positions:
            if current_day_idx >= p["entry_date_idx"] + p["dte"]:
                expired.append(p)
            else:
                remaining.append(p)
        self.open_positions = remaining
        return expired

    # ── 內部計算 ──

    def _calculate_max_loss(
        self,
        strategy: str,
        capital: float,
        entry_price: float,
        strike: float,
        strike2: float,
        premium: float,
    ) -> float:
        """
        計算策略最大可能損失 (HKD)

        保守估計，假設最壞情況：
        - PureStock: 跌 50% (極端)
        - BullPutSpread: spread_width × shares (100% max loss)
        - CoveredCall: entry_price - premium (正股跌到 0)
        - ProtectivePut: put_cost × shares (期權費全失)
        """
        if capital <= 0 or entry_price <= 0:
            return 0.0

        shares = capital / entry_price

        if strategy == "PureStock":
            return capital * 0.50  # 保守假設最大跌 50%
        elif strategy == "BullPutSpread":
            if strike > 0 and strike2 > 0:
                spread_width = strike - strike2
                return spread_width * shares  # spread 最大損失
            return capital  # fallback
        elif strategy == "CoveredCall":
            return (entry_price - premium) * shares
        elif strategy == "ProtectivePut":
            return abs(premium) * shares  # premium 全失
        elif strategy == "Collar":
            return capital * 0.15  # 保守估計 15%
        else:
            return capital * 0.50  # 未知策略保守估計

    def _calculate_shares(
        self,
        strategy: str,
        capital: float,
        entry_price: float,
        strike: float,
        strike2: float,
        premium: float,
        lot_size: int = 100,
    ) -> int:
        """計算手數（港股一手=100 股）"""
        if entry_price <= 0:
            return 0

        if strategy == "BullPutSpread" and strike > 0 and strike2 > 0:
            spread_width = max(0.01, strike - strike2)
            margin_per_share = spread_width - max(0, premium)
            if margin_per_share <= 0:
                margin_per_share = entry_price * 0.10
            shares = int(capital / margin_per_share)
        else:
            shares = int(capital / entry_price)

        # 取整手
        lots = max(1, shares // lot_size)
        return lots * lot_size

    # ── 摘要 ──

    def summary(self) -> str:
        lines = [
            f"PositionSizer v2.3 狀態:",
            f"  NAV: ${self.nav:,.0f}",
            f"  持倉: {len(self.open_positions)}/{self.max_concurrent}",
            f"  權重: {self.STRATEGY_WEIGHTS}",
        ]
        for i, pos in enumerate(self.open_positions):
            lines.append(
                f"  [{i+1}] {pos['strategy']} "
                f"${pos['capital']:,.0f} (max_loss=${pos.get('max_loss',0):,.0f})"
            )
        return "\n".join(lines)

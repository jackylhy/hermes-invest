#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StrategyRouter v2.1 — 信號品質優先三層路由引擎

v2.1 新增：信號品質優先路由（三層決策）
  Layer 1: 信號品質 — 歷史勝率 >85% 直接 BullPutSpread，<50% 不參與
  Layer 2: 市況路由 — 信號品質 50-85% 時依市況選策略
  Layer 3: 風險過濾 — MaxDD、delta、保證金檢查

v2 舊功能（保留）：regime-aware routing
"""

from dataclasses import dataclass
from typing import Optional, List, Dict
import pandas as pd
import logging

from core.combo_punch.events import UnifiedEvent
from core.combo_punch.portfolio_state import PortfolioState

logger = logging.getLogger("combo_punch.router")


@dataclass
class ComboStrategy:
    """組合拳策略建議"""
    strategy_name: str  # "CoveredCall" | "ProtectivePut" | "BullPutSpread" | "Collar" | "PureStock" | "NONE"
    option_type: str  # "CALL" | "PUT" | "SPREAD" | "NONE"
    direction: str  # "SELL" | "BUY" | "HOLD"
    strike_pct: float  # 履約價相對現價百分比 (e.g., 1.05 for 5% OTM call)
    strike_pct2: Optional[float] = None  # 第二 strike (for spreads)
    reason: str = ""
    expected_premium: float = 0.0
    max_profit: float = 0.0
    max_loss: float = 0.0
    dte: int = 30  # 到期日天數
    requires_stock: bool = False  # 是否需要先持有正股


class StrategyRouter:
    """
    根據信號 + PortfolioState + IV Rank + Regime → 返回 ComboStrategy

    v2.1 三層路由架構：
    Layer 1: 信號品質優先
      - 信號歷史勝率 > 85% → 直接 BullPutSpread（無視市況）
      - 信號歷史勝率 < 50% → 不參與
      - 信號歷史勝率 50-85% → 進入 Layer 2

    Layer 2: 市況路由（信號品質 50-85% 時適用）
    | 市況            | HIGH (>70%)       | MEDIUM (50-70%)   | LOW (<50%)    |
    |----------------|-------------------|-------------------|---------------|
    | BULL_TREND     | BullPutSpread     | PureStock         | PureStock     |
    | SLOW_BULL      | PureStock         | PureStock         | PureStock     |
    | BEAR_TREND     | NONE              | ProtectivePut     | NONE          |
    | SIDEWAYS       | CoveredCall       | CoveredCall       | NONE          |
    | HIGH_VOL_RALLY | BullPutSpread     | PureStock         | PureStock     |
    | HIGH_VOL_CRASH | ProtectivePut     | ProtectivePut     | NONE          |
    | CRASH          | BullPutSpread     | NONE              | NONE          |

    Layer 3: 風險過濾（MaxDD、delta、保證金檢查）

    v1 核心決策矩陣（無市況，向後兼容）：
    | 信號           | 持倉        | IV Rank   | 策略              |
    |---------------|------------|-----------|-------------------|
    | STRONG_BUY    | 冇持倉       | > 70      | Bull Put Spread   |
    | STRONG_BUY    | 冇持倉       | ≤ 70      | Pure Stock        |
    | BUY           | 冇持倉       | any       | Bull Put Spread   |
    | BUY           | 已持倉       | any       | Covered Call      |
    | SELL          | 已持倉       | any       | Protective Put    |
    | SELL          | 冇持倉       | any       | NONE              |
    | HOLD          | any         | any       | NONE              |
    """

    # ── 市況感知路由矩陣 ──
    # Key: (regime, confidence_tier)
    # Value: (strategy_name, option_type, reason_template)
    REGIME_STRATEGY_MAP: Dict[str, Dict[str, str]] = {
        "BULL_TREND": {
            "HIGH": "BullPutSpread",      # >70%: 高勝率 + 牛市 = 風險可控 spread
            "MEDIUM": "PureStock",        # 50-70%: 直接買正股
            "LOW": "PureStock",           # <50%: 仍可買股（牛市趨勢）
        },
        "SLOW_BULL": {
            "HIGH": "PureStock",          # >70%: 慢牛用正股跟隨趨勢
            "MEDIUM": "PureStock",        # 50-70%: 正股
            "LOW": "PureStock",           # <50%: 仍可買股（慢牛）
        },
        "BEAR_TREND": {
            "HIGH": "NONE",               # >70%: 熊市唔參（保護本金）
            "MEDIUM": "ProtectivePut",    # 50-70%: 買 put 對沖
            "LOW": "NONE",               # <50%: 唔參
        },
        "SIDEWAYS": {
            "HIGH": "CoveredCall",        # >70%: Covered Call 收 premium
            "MEDIUM": "CoveredCall",      # 50-70%: Covered Call 收 premium
            "LOW": "NONE",               # <50%: 唔參
        },
        "HIGH_VOL_RALLY": {
            "HIGH": "BullPutSpread",      # >70%: 高波急升 → sell put spread 收高 premium
            "MEDIUM": "PureStock",        # 50-70%: 跟升勢
            "LOW": "PureStock",           # <50%: 仍可跟升勢
        },
        "HIGH_VOL_CRASH": {
            "HIGH": "ProtectivePut",      # >70%: 高波下跌 → 買 put 保護
            "MEDIUM": "ProtectivePut",    # 50-70%: 買 put 保護
            "LOW": "NONE",               # <50%: 唔參
        },
        "CRASH": {
            "HIGH": "BullPutSpread",      # >70%: IV 爆升, sell put 收極高 premium
            "MEDIUM": "NONE",            # 50-70%: 觀望
            "LOW": "NONE",               # <50%: 觀望
        },
    }

    def __init__(self):
        # 默認參數
        self.default_dte = 30
        self.otm_call_pct = 1.05  # 5% OTM
        self.otm_put_pct = 0.95  # 5% OTM
        self.far_otm_put_pct = 0.90  # 10% OTM (for spread long leg)
        self.volatility_est = 0.35  # 預估波動率

    def route(
        self,
        event: UnifiedEvent,
        portfolio: PortfolioState,
        option_chain: Optional[pd.DataFrame] = None,
        iv_rank: Optional[float] = None,
    ) -> ComboStrategy:
        """
        路由決策主入口

        Args:
            event: 股票信號事件
            portfolio: 當前持倉狀態
            option_chain: 期權鏈 DataFrame（可選，用於真實數據）
            iv_rank: IV Rank 0-100（可選）

        Returns:
            ComboStrategy 建議
        """
        ticker = event.ticker
        signal = event.signal
        confidence = event.confidence
        has_stock = portfolio.has_stock(ticker)
        has_cc = portfolio.has_covered_call(ticker)
        has_pp = portfolio.has_protective_put(ticker)

        # 使用傳入的 IV Rank 或 event 攜帶的
        if iv_rank is None:
            iv_rank = event.iv_rank if event.iv_rank is not None else 50

        price = event.price if event.price > 0 else 0

        logger.info(
            f"路由 {ticker}: signal={signal}, has_stock={has_stock}, "
            f"iv_rank={iv_rank}, price={price:.2f}"
        )

        # ── BUY 信號 ──
        if signal in ("BUY", "STRONG_BUY"):
            return self._route_buy(event, has_stock, has_cc, iv_rank, price)

        # ── SELL 信號 ──
        elif signal == "SELL":
            return self._route_sell(event, has_stock, has_pp, iv_rank, price)

        # ── HOLD ──
        else:
            return ComboStrategy(
                strategy_name="NONE",
                option_type="NONE",
                direction="HOLD",
                strike_pct=0,
                reason="信號為 HOLD，無需操作",
            )

    # ── v2 市況感知路由 ──

    def route_with_regime(
        self,
        event: UnifiedEvent,
        portfolio: PortfolioState,
        regime: str,
        option_chain: Optional[pd.DataFrame] = None,
        iv_rank: Optional[float] = None,
        signal_win_rate: Optional[float] = None,
    ) -> ComboStrategy:
        """
        v2.1 信號品質優先三層路由

        Args:
            event: 股票信號事件
            portfolio: 當前持倉狀態
            regime: 市況分類 (含 v2.1 新增: SLOW_BULL, HIGH_VOL_RALLY, HIGH_VOL_CRASH)
            option_chain: 期權鏈 DataFrame（可選）
            iv_rank: IV Rank 0-100（可選）
            signal_win_rate: 信號歷史勝率 0-1（v2.1 新增，用於 Layer 1）

        Returns:
            ComboStrategy 建議
        """
        ticker = event.ticker
        signal = event.signal
        confidence = event.confidence
        has_stock = portfolio.has_stock(ticker)

        if iv_rank is None:
            iv_rank = event.iv_rank if event.iv_rank is not None else 50

        price = event.price if event.price > 0 else 0

        # ══════════════════════════════════════════════════════
        # v2.1 Layer 1: 信號品質優先
        # ══════════════════════════════════════════════════════
        if signal_win_rate is not None:
            if signal_win_rate >= 0.85:
                # 信號歷史勝率 > 85% → 無論市況，直接 BullPutSpread
                strategy_name = "BullPutSpread"
                conf_tier = "SIGNAL_ELITE"
                logger.info(
                    f"v2.1 L1 路由 {ticker}: signal_win_rate={signal_win_rate:.0%} >= 85% "
                    f"→ 直接 BullPutSpread (無視市況{regime})"
                )
            elif signal_win_rate < 0.50:
                # 信號歷史勝率 < 50% → 不參與
                logger.info(
                    f"v2.1 L1 路由 {ticker}: signal_win_rate={signal_win_rate:.0%} < 50% "
                    f"→ 不參與"
                )
                return ComboStrategy(
                    strategy_name="NONE",
                    option_type="NONE",
                    direction="HOLD",
                    strike_pct=0,
                    reason=f"L1信號品質過濾: 勝率{signal_win_rate:.0%}<50% → 不參與",
                )
            else:
                # 信號品質 50-85% → 進入 Layer 2 市況路由
                if signal_win_rate >= 0.70:
                    confidence_tier = "HIGH"
                elif signal_win_rate >= 0.50:
                    confidence_tier = "MEDIUM"
                else:
                    confidence_tier = "LOW"
                regime_map = self.REGIME_STRATEGY_MAP.get(regime, {})
                strategy_name = regime_map.get(confidence_tier, "NONE")
                conf_tier = f"L2_{confidence_tier}"
                logger.info(
                    f"v2.1 L2 路由 {ticker}: signal_win_rate={signal_win_rate:.0%} "
                    f"regime={regime} → {strategy_name}"
                )
        else:
            # 無信號品質數據 → 退回 v2 路由邏輯
            if confidence >= 0.70:
                confidence_tier = "HIGH"
            elif confidence >= 0.50:
                confidence_tier = "MEDIUM"
            else:
                confidence_tier = "LOW"
            regime_map = self.REGIME_STRATEGY_MAP.get(regime, {})
            strategy_name = regime_map.get(confidence_tier, "NONE")
            conf_tier = confidence_tier

            logger.info(
                f"v2路由 {ticker}: regime={regime}, conf={confidence:.0%}({conf_tier}) "
                f"→ {strategy_name}"
            )

        # ══════════════════════════════════════════════════════
        # Layer 3: 風險過濾（在策略產生後檢查）
        # ══════════════════════════════════════════════════════
        # (MaxDD/delta/保證金檢查在回測引擎中實作)

        # ── 產生具體策略 ──
        if strategy_name == "NONE":
            return ComboStrategy(
                strategy_name="NONE",
                option_type="NONE",
                direction="HOLD",
                strike_pct=0,
                reason=f"市況{regime} + 信號層級{conf_tier} → 不參與",
            )

        elif strategy_name == "PureStock":
            return ComboStrategy(
                strategy_name="PureStock",
                option_type="NONE",
                direction="BUY",
                strike_pct=0,
                reason=f"市況{regime} + 置信度{conf_tier} → 純正股買入",
                dte=self.default_dte,
                requires_stock=False,
            )

        elif strategy_name == "CoveredCall":
            # 已有正股才可做 Covered Call
            if not has_stock:
                # 冇正股 → 先買正股再睇
                return ComboStrategy(
                    strategy_name="PureStock",
                    option_type="NONE",
                    direction="BUY",
                    strike_pct=0,
                    reason=f"市況{regime}(橫行) 但冇持倉 → 先建倉 PureStock",
                    dte=self.default_dte,
                    requires_stock=False,
                )

            est_premium = self._estimate_option_price(
                price, price * self.otm_call_pct, self.default_dte, "CALL", iv_rank
            )
            return ComboStrategy(
                strategy_name="CoveredCall",
                option_type="CALL",
                direction="SELL",
                strike_pct=self.otm_call_pct,
                reason=f"市況{regime}(橫行) + 已持倉 → Sell OTM Call 增收 (IV={iv_rank:.0f})",
                expected_premium=round(est_premium, 2),
                max_profit=round(price * (self.otm_call_pct - 1) + est_premium, 2),
                max_loss=round(price - est_premium, 2),
                dte=self.default_dte,
                requires_stock=True,
            )

        elif strategy_name == "ProtectivePut":
            if not has_stock:
                return ComboStrategy(
                    strategy_name="NONE",
                    option_type="NONE",
                    direction="HOLD",
                    strike_pct=0,
                    reason=f"市況{regime} 但冇持倉 → 不建議裸買 Put",
                )
            put_premium = self._estimate_option_price(
                price, price * self.otm_put_pct, self.default_dte, "PUT", iv_rank
            )
            return ComboStrategy(
                strategy_name="ProtectivePut",
                option_type="PUT",
                direction="BUY",
                strike_pct=self.otm_put_pct,
                reason=f"市況{regime} + 已持倉 → Buy Protective Put 對沖 (IV={iv_rank:.0f})",
                expected_premium=round(put_premium, 2),
                max_profit=float("inf"),
                max_loss=round(price * (1 - self.otm_put_pct) + put_premium, 2),
                dte=self.default_dte,
                requires_stock=True,
            )

        elif strategy_name == "BullPutSpread":
            short_strike = price * self.otm_put_pct
            long_strike = price * self.far_otm_put_pct
            short_premium = self._estimate_option_price(
                price, short_strike, self.default_dte, "PUT", iv_rank
            )
            long_premium = self._estimate_option_price(
                price, long_strike, self.default_dte, "PUT", iv_rank
            )
            net_credit = max(0, short_premium - long_premium)
            spread_width = short_strike - long_strike
            max_loss = max(0, spread_width - net_credit)

            # CRASH 市況中 IV 極高 → premium 更大
            regime_note = " (IV爆升! 極高premium)" if regime == "CRASH" else ""

            return ComboStrategy(
                strategy_name="BullPutSpread",
                option_type="SPREAD",
                direction="SELL",
                strike_pct=self.otm_put_pct,
                strike_pct2=self.far_otm_put_pct,
                reason=f"市況{regime}{regime_note} + 置信度{conf_tier} → Bull Put Spread (IV={iv_rank:.0f})",
                expected_premium=round(net_credit, 2),
                max_profit=round(net_credit, 2),
                max_loss=round(max_loss, 2),
                dte=self.default_dte,
                requires_stock=False,
            )

        else:
            return ComboStrategy(
                strategy_name="NONE",
                option_type="NONE",
                direction="HOLD",
                strike_pct=0,
                reason=f"未知策略 {strategy_name}",
            )

    # ── v1 路由 (向後兼容) ──

    def _route_buy(
        self,
        event: UnifiedEvent,
        has_stock: bool,
        has_cc: bool,
        iv_rank: float,
        price: float,
    ) -> ComboStrategy:
        """BUY 信號路由"""

        # Case 1: 已持倉 + 冇 Covered Call → 建議開 Covered Call 增收
        if has_stock and not has_cc:
            # 估算 premium using Black-Scholes approximation
            est_premium = self._estimate_option_price(
                price, price * self.otm_call_pct, self.default_dte, "CALL", iv_rank
            )
            return ComboStrategy(
                strategy_name="CoveredCall",
                option_type="CALL",
                direction="SELL",
                strike_pct=self.otm_call_pct,
                reason=f"已持正股 + BUY信號 → Sell OTM Call 增收 (IV={iv_rank:.0f})",
                expected_premium=round(est_premium, 2),
                max_profit=round(price * (self.otm_call_pct - 1) + est_premium, 2),
                max_loss=round(price - est_premium, 2),  # 正股跌到0的極端情況
                dte=self.default_dte,
                requires_stock=True,
            )

        # Case 2: 冇持倉 + 強信號 → Bull Put Spread（有限風險接貨）
        if not has_stock:
            short_strike = price * self.otm_put_pct
            long_strike = price * self.far_otm_put_pct

            # 估算 spread premium
            short_premium = self._estimate_option_price(
                price, short_strike, self.default_dte, "PUT", iv_rank
            )
            long_premium = self._estimate_option_price(
                price, long_strike, self.default_dte, "PUT", iv_rank
            )
            net_credit = max(0, short_premium - long_premium)
            spread_width = short_strike - long_strike
            max_loss = max(0, spread_width - net_credit)

            return ComboStrategy(
                strategy_name="BullPutSpread",
                option_type="SPREAD",
                direction="SELL",
                strike_pct=self.otm_put_pct,
                strike_pct2=self.far_otm_put_pct,
                reason=f"BUY信號 + 冇持倉 → Bull Put Spread 收premium接貨 (IV={iv_rank:.0f})",
                expected_premium=round(net_credit, 2),
                max_profit=round(net_credit, 2),
                max_loss=round(max_loss, 2),
                dte=self.default_dte,
                requires_stock=False,
            )

        # Case 3: 已持倉 + 已有 CC → 唔需要再加
        return ComboStrategy(
            strategy_name="NONE",
            option_type="NONE",
            direction="HOLD",
            strike_pct=0,
            reason="已持正股 + 已有 Covered Call，維持現狀",
        )

    def _route_sell(
        self,
        event: UnifiedEvent,
        has_stock: bool,
        has_pp: bool,
        iv_rank: float,
        price: float,
    ) -> ComboStrategy:
        """SELL 信號路由"""

        # Case 1: 已持倉 + 冇 Protective Put → 建議買 Put 保護
        if has_stock and not has_pp:
            put_premium = self._estimate_option_price(
                price, price * self.otm_put_pct, self.default_dte, "PUT", iv_rank
            )
            return ComboStrategy(
                strategy_name="ProtectivePut",
                option_type="PUT",
                direction="BUY",
                strike_pct=self.otm_put_pct,
                reason=f"SELL信號 + 已持倉 → Buy Protective Put 對沖下行 (IV={iv_rank:.0f})",
                expected_premium=round(put_premium, 2),
                max_profit=float("inf"),
                max_loss=round(price * (1 - self.otm_put_pct) + put_premium, 2),
                dte=self.default_dte,
                requires_stock=True,
            )

        # Case 2: 已持倉 + 有 PP → 維持
        if has_stock and has_pp:
            return ComboStrategy(
                strategy_name="NONE",
                option_type="NONE",
                direction="HOLD",
                strike_pct=0,
                reason="已持 Protective Put，維持對沖",
            )

        # Case 3: 冇持倉 → 冇動作
        return ComboStrategy(
            strategy_name="NONE",
            option_type="NONE",
            direction="HOLD",
            strike_pct=0,
            reason="SELL信號但冇持倉，無需操作",
        )

    # ── Black-Scholes 期權定價（簡化版，不需 Futu API） ──

    def _estimate_option_price(
        self,
        stock_price: float,
        strike_price: float,
        dte: int,
        option_type: str,
        iv_rank: float = 50,
    ) -> float:
        """
        用 Black-Scholes 估算期權價格

        IV Rank → 隱波映射：
        - IV Rank 10 → IV ~15%
        - IV Rank 50 → IV ~30%
        - IV Rank 90 → IV ~50%
        """
        import math

        # IV Rank to implied volatility
        iv = 0.15 + (iv_rank / 100) * 0.40  # Map to 15%-55%

        S = stock_price
        K = strike_price
        T = dte / 365.0
        r = 0.02  # 無風險利率
        sigma = iv

        if T <= 0 or S <= 0 or K <= 0:
            return 0.0

        try:
            d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
            d2 = d1 - sigma * math.sqrt(T)

            if option_type.upper() == "CALL":
                price = S * self._norm_cdf(d1) - K * math.exp(-r * T) * self._norm_cdf(d2)
            else:
                price = K * math.exp(-r * T) * self._norm_cdf(-d2) - S * self._norm_cdf(-d1)

            return max(0, price)
        except (ValueError, ZeroDivisionError):
            # Fallback: rough estimate
            otm_pct = abs(strike_price - stock_price) / stock_price
            return stock_price * otm_pct * 0.3  # rough heuristic

    @staticmethod
    def _norm_cdf(x: float) -> float:
        """標準正態分佈 CDF"""
        import math
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    # ── 批量路由 ──

    def route_all(
        self,
        events: List[UnifiedEvent],
        portfolio: PortfolioState,
    ) -> List[ComboStrategy]:
        """批量路由多個信號"""
        results = []
        for event in events:
            strategy = self.route(event, portfolio)
            results.append(strategy)
        return results

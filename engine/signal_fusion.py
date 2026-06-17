#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多維信號融合引擎 — 技術 40% + 因果 30% + 資金流 20% + 情緒 10%

整合四個維度嘅信號，產生最終交易建議，包含衝突仲裁 + 信心度分級。

Usage:
    from engine.signal_fusion import SignalFusionEngine, FusedSignal
    engine = SignalFusionEngine()
    signal = engine.fuse(ticker, technical=..., causal=..., capital_flow=..., sentiment=...)
"""

import json
import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# 項目根目錄
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# 默認融合權重
DEFAULT_WEIGHTS = {
    "technical": 0.40,
    "causal": 0.30,
    "capital_flow": 0.20,
    "sentiment": 0.10,
}

# 信心度分級
CONFIDENCE_TIERS = {
    "STRONG": (0.80, 1.00),    # 強烈建議
    "MODERATE": (0.60, 0.79),  # 適度建議
    "WEAK": (0.40, 0.59),      # 觀望
    "OPPOSE": (0.00, 0.39),    # 明確反對
}

# 風險參數
RISK_PARAMS = {
    "max_position_pct": 0.30,
    "atr_period": 14,
    "target_atr_multiple": 2.0,
    "stop_atr_multiple": 1.5,
}

logger = logging.getLogger("signal_fusion")


@dataclass
class FusedSignal:
    """融合信號結果"""
    ticker: str
    timestamp: str
    action: str              # "BUY", "SELL", "HOLD"
    confidence: float        # 0-1
    tier: str                # "STRONG", "MODERATE", "WEAK", "OPPOSE"
    dimensions: Dict         # 各維度分數明細
    conflicts: List[str]     # 衝突描述
    reasons: List[str]       # 融合原因
    price: float
    target_price: float      # 建議目標價
    stop_loss: float         # 建議止損價（ATR-based）
    risk_reward_ratio: float # 風險回報比
    guard_status: str = "inactive"  # RiskGuard 狀態: inactive/safe/warning/breached

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)


class SignalFusionEngine:
    """多維信號融合引擎"""

    def __init__(
        self,
        weights: Dict[str, float] = None,
        risk_params: Dict = None,
    ):
        self.weights = weights or DEFAULT_WEIGHTS.copy()
        self.risk_params = risk_params or RISK_PARAMS.copy()
        self.history_dir = DATA_DIR / "fused_signals"
        self.history_dir.mkdir(parents=True, exist_ok=True)

    # ── 核心融合方法 ──

    def fuse(
        self,
        ticker: str,
        technical: Optional[Dict] = None,
        causal: Optional[Dict] = None,
        capital_flow: Optional[Dict] = None,
        sentiment: Optional[Dict] = None,
        price_data: Optional[Dict] = None,
    ) -> FusedSignal:
        """
        融合四個維度嘅信號

        Args:
            technical: 來自 LiveSignalGenerator.check_signal() 嘅結果
                       {"signal": "BUY"/"SELL"/"HOLD", "confidence": 0.7, "strategy": "Donchian", "reason": "..."}
            causal: 來自 CausalExtractor.map_to_portfolio() 嘅結果
                    {"0700.HK": {"impact_score": -1.5, "confidence": 0.8}, ...}
            capital_flow: 來自 DataCollector 嘅資金流數據
                         {"0700.HK": {"net_flow": 5000000, "direction": "inflow"}, ...}
            sentiment: 來自 SentimentScorer 嘅結果
                      {"overall_score": 65, "rating": "BUY", ...}
            price_data: 當前價格 + ATR
                       {"price": 450.0, "atr": 12.5, "atr_pct": 0.028}
        """
        # Step 1: 計算各維度分數
        dim_scores = self._calculate_dimension_scores(
            ticker, technical, causal, capital_flow, sentiment
        )

        # Step 2: 計算有效權重（缺失/零分維度按比例分配）
        effective_weights = self._adjust_weights(
            technical is not None,
            causal is not None,
            capital_flow is not None,
            sentiment is not None,
            dim_scores=dim_scores,  # 用實際分數過濾零分維度
        )

        # Step 3: 加權融合
        fused_score = sum(
            dim_scores[dim] * effective_weights[dim]
            for dim in effective_weights
        )

        # Step 4: 衝突檢測
        conflicts = self._detect_conflicts(dim_scores)

        # Step 5: 衝突調整
        adjusted_score = self._adjust_for_conflicts(fused_score, conflicts)

        # Step 6: 確定行動 + 信心度
        action, confidence = self._determine_action(adjusted_score, conflicts)

        # Step 7: 只有技術信號時信心度上限
        if technical and not causal and not capital_flow and not sentiment:
            confidence = min(confidence, 0.60)

        # Step 8: 計算目標價 + 止損價
        price, target, stop, rr = self._calculate_price_targets(
            ticker, action, confidence, price_data, adjusted_score
        )

        # Step 9: 生成原因
        reasons = self._build_reasons(ticker, dim_scores, conflicts, action)

        # Step 10: 分級
        tier = self._classify_tier(confidence)

        signal = FusedSignal(
            ticker=ticker,
            timestamp=datetime.now().isoformat(),
            action=action,
            confidence=round(confidence, 3),
            tier=tier,
            dimensions=dim_scores,
            conflicts=conflicts,
            reasons=reasons,
            price=price,
            target_price=round(target, 2),
            stop_loss=round(stop, 2),
            risk_reward_ratio=round(rr, 2),
        )

        # 持久化
        self._save_signal(signal)

        logger.info(
            f"{'🟢' if action == 'BUY' else '🔴' if action == 'SELL' else '⚪'} "
            f"{ticker} → {action} ({tier}) 信心={confidence:.0%} "
            f"目標={target:.2f} 止損={stop:.2f} R/R={rr:.2f}"
        )

        return signal

    # ── 各維度評分 ──

    def _calculate_dimension_scores(
        self,
        ticker: str,
        technical: Optional[Dict],
        causal: Optional[Dict],
        capital_flow: Optional[Dict],
        sentiment: Optional[Dict],
    ) -> Dict[str, float]:
        """計算各維度嘅標準化分數 (-1 到 +1)"""
        scores = {}

        # 技術分數
        if technical:
            # 優先用 continuous tech_score，fallback 到 binary signal
            tech_score = technical.get("tech_score")
            if tech_score is not None:
                scores["technical"] = max(-1.0, min(1.0, tech_score))
            else:
                sig = technical.get("signal", "HOLD")
                conf = technical.get("confidence", 0.5)
                if sig == "BUY":
                    scores["technical"] = conf
                elif sig == "SELL":
                    scores["technical"] = -conf
                else:
                    scores["technical"] = 0.0
        else:
            scores["technical"] = 0.0

        # 因果分數
        if causal and ticker in causal:
            impact = causal[ticker].get("impact_score", 0)
            # impact_score 範圍 -3 到 +3，標準化到 -1 到 +1
            scores["causal"] = max(-1.0, min(1.0, impact / 3.0))
        else:
            scores["causal"] = 0.0

        # 資金流分數
        if capital_flow and ticker in capital_flow:
            flow = capital_flow[ticker]
            net = flow.get("net_flow", 0)
            direction = flow.get("direction", "neutral")
            # 用 tanh 做 non-linear scaling：5 億 HKD ≈ 0.10, 50 億 ≈ 0.76, 100 億 ≈ 0.96
            score = float(np.tanh(abs(net) / 5e9))
            if direction == "inflow" or net > 0:
                scores["capital_flow"] = score
            elif direction == "outflow" or net < 0:
                scores["capital_flow"] = -score
            else:
                scores["capital_flow"] = 0.0
        else:
            scores["capital_flow"] = 0.0

        # 情緒分數
        if sentiment:
            overall = sentiment.get("overall_score", 50)
            rating = sentiment.get("rating", "HOLD")
            # 0-100 標準化到 -1 到 +1
            scores["sentiment"] = (overall - 50) / 50.0
            if rating == "SELL":
                scores["sentiment"] = min(scores["sentiment"], -0.3)
            elif rating == "BUY":
                scores["sentiment"] = max(scores["sentiment"], 0.3)
        else:
            scores["sentiment"] = 0.0

        return scores

    # ── 權重調整 ──

    def _adjust_weights(
        self,
        has_technical: bool,
        has_causal: bool,
        has_capital_flow: bool,
        has_sentiment: bool,
        dim_scores: Dict[str, float] = None,
    ) -> Dict[str, float]:
        """
        缺失維度或零分維度時按比例重新分配權重
        確保總權重 = 1.0

        Fix: 如果 dim_scores 提供，只計算 |score| > 0.1 嘅維度
             避免零分維度（有數據但冇訊號）稀釋權重
        """
        available = {}

        # 用 dim_scores 判斷邊啲維度有實質訊號
        if dim_scores:
            for dim_name in ["technical", "causal", "capital_flow", "sentiment"]:
                if abs(dim_scores.get(dim_name, 0)) > 0.1:
                    available[dim_name] = self.weights[dim_name]
        else:
            # Fallback: 用 boolean（向後兼容）
            if has_technical:
                available["technical"] = self.weights["technical"]
            if has_causal:
                available["causal"] = self.weights["causal"]
            if has_capital_flow:
                available["capital_flow"] = self.weights["capital_flow"]
            if has_sentiment:
                available["sentiment"] = self.weights["sentiment"]

        if not available:
            # 全部冇數據，均分
            return {k: 0.25 for k in self.weights}

        total = sum(available.values())
        return {k: v / total for k, v in available.items()}

    # ── 衝突檢測 ──

    def _detect_conflicts(self, scores: Dict[str, float]) -> List[str]:
        """
        檢測維度之間嘅衝突
        例如：技術買入但因果負面
        """
        conflicts = []
        dims = [(k, v) for k, v in scores.items() if abs(v) > 0.2]

        for i in range(len(dims)):
            for j in range(i + 1, len(dims)):
                name_a, score_a = dims[i]
                name_b, score_b = dims[j]

                # 方向相反
                if score_a * score_b < 0:
                    direction_a = "買入" if score_a > 0 else "賣出"
                    direction_b = "買入" if score_b > 0 else "賣出"
                    conflicts.append(
                        f"⚠️ {name_a}({direction_a}) vs {name_b}({direction_b})"
                    )

        return conflicts

    # ── 衝突調整 ──

    def _adjust_for_conflicts(self, score: float, conflicts: List[str]) -> float:
        """
        有衝突時降低分數絕對值（降低信心）
        每個衝突扣減 15%
        """
        if not conflicts:
            return score

        penalty = 0.85 ** len(conflicts)
        return score * penalty

    # ── 行動決定 ──

    def _determine_action(
        self, score: float, conflicts: List[str]
    ) -> Tuple[str, float]:
        """
        由融合分數決定行動 + 信心度

        score > 0.3 → BUY
        score < -0.3 → SELL
        else → HOLD
        """
        threshold = 0.30

        if score >= threshold:
            action = "BUY"
            confidence = min(1.0, 0.5 + score * 0.5)
        elif score < -threshold:
            action = "SELL"
            confidence = min(1.0, 0.5 + abs(score) * 0.5)
        else:
            action = "HOLD"
            confidence = max(0.2, 0.5 - abs(score))

        return action, confidence

    # ── 價格目標 ──

    def _calculate_price_targets(
        self,
        ticker: str,
        action: str,
        confidence: float,
        price_data: Optional[Dict],
        adjusted_score: float = 0.0,
    ) -> Tuple[float, float, float, float]:
        """
        計算目標價 + 止損價

        target = price * (1 + confidence * atr_pct * target_multiple)
        stop = price * (1 - atr_pct * stop_multiple)
        risk_reward = (target - price) / (price - stop)
        """
        if price_data:
            price = price_data.get("price", 0)
            atr_pct = price_data.get("atr_pct", 0.03)  # 默認 3% ATR
        else:
            price = 0
            atr_pct = 0.03

        if price <= 0:
            return 0, 0, 0, 0

        if action == "BUY":
            target = price * (1 + confidence * atr_pct * self.risk_params["target_atr_multiple"])
            stop = price * (1 - atr_pct * self.risk_params["stop_atr_multiple"])
        elif action == "SELL":
            target = price * (1 - confidence * atr_pct * self.risk_params["target_atr_multiple"])
            stop = price * (1 + atr_pct * self.risk_params["stop_atr_multiple"])
        else:  # HOLD: use adjusted_score direction & magnitude for targets
            target_mult = self.risk_params["target_atr_multiple"]
            stop_mult = self.risk_params["stop_atr_multiple"]
            target = price * (1 + adjusted_score * atr_pct * target_mult)
            if adjusted_score > 0:
                stop = price * (1 - atr_pct * stop_mult)
            elif adjusted_score < 0:
                stop = price * (1 + atr_pct * stop_mult)
            else:
                stop = price * (1 - atr_pct * stop_mult)  # default to downside protection

        # 風險回報比
        if action == "BUY":
            rr = (target - price) / (price - stop) if (price - stop) > 0 else 0
        elif action == "SELL":
            rr = (price - target) / (stop - price) if (stop - price) > 0 else 0
        else:
            if adjusted_score > 0 and (price - stop) > 0:
                rr = (target - price) / (price - stop)
            elif adjusted_score < 0 and (stop - price) > 0:
                rr = (price - target) / (stop - price)
            else:
                rr = 0

        return price, target, stop, rr

    # ── 信心度分級 ──

    def _classify_tier(self, confidence: float) -> str:
        """信心度分級"""
        for tier, (low, high) in CONFIDENCE_TIERS.items():
            if low <= confidence <= high:
                return tier
        return "OPPOSE"

    # ── 原因生成 ──

    def _build_reasons(
        self,
        ticker: str,
        scores: Dict[str, float],
        conflicts: List[str],
        action: str,
    ) -> List[str]:
        """生成人類可讀嘅原因"""
        reasons = []

        # 各維度
        dim_names = {
            "technical": "技術",
            "causal": "因果",
            "capital_flow": "資金流",
            "sentiment": "情緒",
        }

        for dim, score in scores.items():
            if abs(score) < 0.1:
                continue
            name = dim_names.get(dim, dim)
            if score > 0.3:
                reasons.append(f"📈 {name}利好（+{score:.2f}）")
            elif score < -0.3:
                reasons.append(f"📉 {name}利空（{score:.2f}）")
            elif score > 0:
                reasons.append(f"➡️ {name}輕微利好（+{score:.2f}）")
            else:
                reasons.append(f"➡️ {name}輕微利空（{score:.2f}）")

        # 衝突
        if conflicts:
            reasons.append(f"⚡ 偵測到 {len(conflicts)} 個維度衝突，已調整信心度")

        return reasons

    # ── 持久化 ──

    def _save_signal(self, signal: FusedSignal):
        """儲存信號到歷史記錄"""
        date_str = datetime.now().strftime("%Y-%m-%d")
        path = self.history_dir / f"fused_{signal.ticker.replace('.', '_')}_{date_str}.json"

        # 如果已有當日記錄，追加
        existing = []
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                existing = json.load(f)

        existing.append(signal.to_dict())

        with open(path, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2, default=str)

    # ── 批量融合 ──

    def fuse_all(
        self,
        technicals: Dict[str, Dict],
        causals: Dict[str, Dict],
        capital_flows: Dict[str, Dict],
        sentiments: Dict[str, Dict],
        price_datas: Dict[str, Dict],
    ) -> Dict[str, FusedSignal]:
        """批量融合所有股票"""
        results = {}
        tickers = set(technicals.keys()) | set(causals.keys())

        for ticker in tickers:
            results[ticker] = self.fuse(
                ticker=ticker,
                technical=technicals.get(ticker),
                causal=causals,              # pass full dict — fuse() uses ticker as key
                capital_flow=capital_flows,  # pass full dict — fuse() uses ticker as key
                sentiment=sentiments.get(ticker),
                price_data=price_datas.get(ticker),
            )

        return results


# ═══ 獨立測試 ═══

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))

    engine = SignalFusionEngine()

    # 模擬數據測試
    test_signal = engine.fuse(
        ticker="0700.HK",
        technical={"signal": "BUY", "confidence": 0.75, "strategy": "Donchian", "reason": "突破上軌"},
        causal={"0700.HK": {"impact_score": -1.2, "confidence": 0.7}},
        capital_flow={"0700.HK": {"net_flow": 50000000, "direction": "inflow"}},
        sentiment={"overall_score": 68, "rating": "BUY"},
        price_data={"price": 450.0, "atr_pct": 0.028},
    )

    print(test_signal.to_json())

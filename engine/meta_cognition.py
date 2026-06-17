#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
後設認知迴路 — 信號追蹤 + 每日回顧 + 歸因分析

追蹤每個 prediction 嘅命中率，自動歸因，觸發策略調整。

Usage:
    from engine.meta_cognition import PredictionTracker, DailyReviewer
    tracker = PredictionTracker()
    tracker.record(signal)
    reviewer = DailyReviewer()
    report = reviewer.review()
"""

import json
import logging
import os
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# 項目根目錄
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

logger = logging.getLogger("meta_cognition")


# ═══ 信號追蹤器 ═══

@dataclass
class PredictionRecord:
    """預測記錄"""
    id: str                          # 唯一 ID
    ticker: str                      # 股票
    timestamp: str                   # 發出時間
    action: str                      # BUY / SELL / HOLD
    confidence: float                # 信心度
    tier: str                        # STRONG / MODERATE / WEAK / OPPOSE
    price_at_signal: float           # 發出時價格
    target_price: float              # 目標價
    stop_loss: float                 # 止損價
    dimensions: Dict                 # 各維度分數
    conflicts: List[str]             # 衝突
    reasons: List[str]               # 原因
    # 以下為回顧時填入
    resolved: bool = False           # 是否已回顧
    actual_result: Optional[str] = None   # "hit" / "miss" / "partial"
    price_at_resolve: Optional[float] = None
    pnl_pct: Optional[float] = None       # 實際盈虧 %
    resolve_timestamp: Optional[str] = None
    attribution: Optional[Dict] = None    # 歸因結果

    def to_dict(self) -> Dict:
        return asdict(self)


class PredictionTracker:
    """信號追蹤器 — 記錄 + 回顧每個預測"""

    TRACK_FILE = DATA_DIR / "meta" / "predictions.jsonl"

    def __init__(self):
        self.TRACK_FILE.parent.mkdir(parents=True, exist_ok=True)

    def record(self, fused_signal) -> str:
        """
        記錄一個新預測

        Args:
            fused_signal: FusedSignal 物件或 dict
        """
        if hasattr(fused_signal, 'to_dict'):
            sig = fused_signal.to_dict()
        else:
            sig = fused_signal

        # 只追蹤 BUY / SELL
        if sig.get("action") == "HOLD":
            return ""

        record_id = f"{sig['ticker']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        record = PredictionRecord(
            id=record_id,
            ticker=sig["ticker"],
            timestamp=sig["timestamp"],
            action=sig["action"],
            confidence=sig["confidence"],
            tier=sig["tier"],
            price_at_signal=sig["price"],
            target_price=sig["target_price"],
            stop_loss=sig["stop_loss"],
            dimensions=sig.get("dimensions", {}),
            conflicts=sig.get("conflicts", []),
            reasons=sig.get("reasons", []),
        )

        # 追加寫入 JSONL
        with open(self.TRACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False, default=str) + "\n")

        logger.info(f"📝 記錄預測: {record_id} → {sig['action']} @ {sig['price']}")
        return record_id

    def resolve(self, record_id: str, current_price: float, attribution: Dict = None):
        """回顧一個預測"""
        records = self._load_all()

        for record in records:
            if record["id"] == record_id:
                action = record["action"]
                entry = record["price_at_signal"]
                target = record["target_price"]
                stop = record["stop_loss"]

                # 計算盈虧
                if action == "BUY":
                    pnl_pct = (current_price - entry) / entry * 100
                    if current_price >= target:
                        result = "hit"
                    elif current_price <= stop:
                        result = "miss"
                    else:
                        result = "partial"
                elif action == "SELL":
                    pnl_pct = (entry - current_price) / entry * 100
                    if current_price <= target:
                        result = "hit"
                    elif current_price >= stop:
                        result = "miss"
                    else:
                        result = "partial"
                else:
                    pnl_pct = 0
                    result = "partial"

                record["resolved"] = True
                record["actual_result"] = result
                record["price_at_resolve"] = current_price
                record["pnl_pct"] = round(pnl_pct, 2)
                record["resolve_timestamp"] = datetime.now().isoformat()
                record["attribution"] = attribution

                # 重寫整個檔案
                self._write_all(records)
                logger.info(f"✅ 回顧完成: {record_id} → {result} (PnL: {pnl_pct:+.2f}%)")
                return

        logger.warning(f"❌ 找不到預測: {record_id}")

    def get_unresolved(self) -> List[Dict]:
        """獲取未回顧嘅預測"""
        records = self._load_all()
        return [r for r in records if not r["resolved"]]

    def get_stats(self, days: int = 30) -> Dict:
        """
        統計命中率

        Args:
            days: 統計最近幾日
        """
        records = self._load_all()
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()

        recent = [r for r in records if r["timestamp"] >= cutoff and r["resolved"]]

        if not recent:
            return {"total": 0, "hit_rate": 0, "avg_pnl": 0}

        hits = sum(1 for r in recent if r["actual_result"] == "hit")
        partials = sum(1 for r in recent if r["actual_result"] == "partial")
        pnls = [r["pnl_pct"] for r in recent if r["pnl_pct"] is not None]

        # 按維度歸因
        dim_stats = {}
        for r in recent:
            for dim, score in r.get("dimensions", {}).items():
                if dim not in dim_stats:
                    dim_stats[dim] = {"correct": 0, "wrong": 0, "total": 0}
                dim_stats[dim]["total"] += 1
                # 如果呢個維度方向正確（同結果一致）
                if r["actual_result"] in ("hit", "partial"):
                    if (r["action"] == "BUY" and score > 0) or (r["action"] == "SELL" and score < 0):
                        dim_stats[dim]["correct"] += 1
                    else:
                        dim_stats[dim]["wrong"] += 1

        return {
            "period_days": days,
            "total": len(recent),
            "hits": hits,
            "partials": partials,
            "misses": len(recent) - hits - partials,
            "hit_rate": round(hits / len(recent), 3) if recent else 0,
            "avg_pnl": round(np.mean(pnls), 2) if pnls else 0,
            "cumulative_pnl": round(sum(pnls), 2) if pnls else 0,
            "dimension_attribution": dim_stats,
        }

    # ── 內部方法 ──

    def _load_all(self) -> List[Dict]:
        if not self.TRACK_FILE.exists():
            return []
        records = []
        with open(self.TRACK_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return records

    def _write_all(self, records: List[Dict]):
        with open(self.TRACK_FILE, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


# ═══ 每日回顧器 ═══

class DailyReviewer:
    """每日回顧器 — 自動歸因 + 策略建議"""

    REVIEW_DIR = DATA_DIR / "meta" / "reviews"

    def __init__(self, tracker: PredictionTracker = None):
        self.tracker = tracker or PredictionTracker()
        self.REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    def review(self, current_prices: Dict[str, float] = None) -> Dict:
        """
        每日回顧

        Args:
            current_prices: {ticker: price} 當前價格
        """
        date_str = datetime.now().strftime("%Y-%m-%d")

        # Step 1: 解決未回顧嘅預測
        unresolved = self.tracker.get_unresolved()
        resolved_count = 0

        for pred in unresolved:
            ticker = pred["ticker"]
            if current_prices and ticker in current_prices:
                # 歸因分析
                attribution = self._attribute(pred)
                self.tracker.resolve(pred["id"], current_prices[ticker], attribution)
                resolved_count += 1

        # Step 2: 統計
        stats_7d = self.tracker.get_stats(7)
        stats_30d = self.tracker.get_stats(30)
        stats_90d = self.tracker.get_stats(90)

        # Step 3: 歸因分析
        attribution_summary = self._summarize_attribution(stats_30d)

        # Step 4: 策略建議
        recommendations = self._generate_recommendations(stats_7d, stats_30d, attribution_summary)

        # Step 5: 生成報告
        report = {
            "date": date_str,
            "timestamp": datetime.now().isoformat(),
            "resolved_today": resolved_count,
            "stats_7d": stats_7d,
            "stats_30d": stats_30d,
            "stats_90d": stats_90d,
            "attribution_summary": attribution_summary,
            "recommendations": recommendations,
        }

        # 儲存報告
        report_path = self.REVIEW_DIR / f"review_{date_str}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)

        logger.info(f"📊 每日回顧完成: 解決 {resolved_count} 個預測 | 7日命中率 {stats_7d.get('hit_rate', 0):.0%}")

        return report

    def _attribute(self, prediction: Dict) -> Dict:
        """
        歸因分析：邊個維度最影響結果
        """
        dims = prediction.get("dimensions", {})
        action = prediction["action"]

        attribution = {}
        for dim, score in dims.items():
            if abs(score) < 0.1:
                attribution[dim] = "neutral"
            elif (action == "BUY" and score > 0) or (action == "SELL" and score < 0):
                attribution[dim] = "supporting"
            else:
                attribution[dim] = "opposing"

        return attribution

    def _summarize_attribution(self, stats: Dict) -> Dict:
        """總結歸因"""
        dim_attr = stats.get("dimension_attribution", {})
        summary = {}

        for dim, data in dim_attr.items():
            total = data.get("total", 0)
            correct = data.get("correct", 0)
            if total > 0:
                accuracy = correct / total
                if accuracy > 0.6:
                    summary[dim] = f"可靠（{accuracy:.0%}）"
                elif accuracy > 0.4:
                    summary[dim] = f"中性（{accuracy:.0%}）"
                else:
                    summary[dim] = f"不可靠（{accuracy:.0%}）"
            else:
                summary[dim] = "數據不足"

        return summary

    def _generate_recommendations(
        self,
        stats_7d: Dict,
        stats_30d: Dict,
        attribution_summary: Dict,
    ) -> List[str]:
        """
        生成策略建議

        - 連續 5 次 false signal → 該策略降權
        - 連續 10 次 false signal → 觸發 re-GA
        - 某維度持續貢獻正面 → 增加權重
        """
        recs = []

        # 命中率檢查
        hit_rate_7d = stats_7d.get("hit_rate", 0)
        hit_rate_30d = stats_30d.get("hit_rate", 0)
        total_7d = stats_7d.get("total", 0)

        if total_7d >= 5 and hit_rate_7d < 0.3:
            recs.append("🔴 7日命中率低於 30%，建議檢查策略參數")

        if total_7d >= 5 and hit_rate_7d < 0.2:
            recs.append("🚨 7日命中率極低，建議觸發 re-GA 重新進化策略")

        if hit_rate_30d > 0.7 and stats_30d.get("total", 0) >= 10:
            recs.append("🟢 30日命中率超過 70%，策略表現良好")

        # 維度歸因建議
        for dim, assessment in attribution_summary.items():
            if "不可靠" in assessment:
                recs.append(f"⚠️ {dim} 維度不可靠，建議降低權重")
            elif "可靠" in assessment:
                recs.append(f"✅ {dim} 維度可靠，可考慮增加權重")

        # 盈虧建議
        avg_pnl = stats_30d.get("avg_pnl", 0)
        if avg_pnl < -2:
            recs.append(f"📉 30日平均虧損 {avg_pnl:.1f}%，建議縮細倉位")
        elif avg_pnl > 2:
            recs.append(f"📈 30日平均盈利 {avg_pnl:.1f}%，可考慮適度加倉")

        if not recs:
            recs.append("➡️ 系統運作正常，無需調整")

        return recs


# ═══ 策略自動調整器 ═══

class StrategyAdjuster:
    """
    根據回顧結果自動調整信號融合權重
    
    調整邏輯：
    - 連續 5+ 次 miss 且某維度 opposing → 該維度降權 20%
    - 連續 10+ 次 miss → 觸發 re-GA 標記
    - 某維度 30 日準確率 > 65% → 增權 10%
    - 權重下限 5%，上限 50%
    - 自動歸一化至總和 1.0
    """
    
    WEIGHTS_FILE = DATA_DIR / "meta" / "adaptive_weights.json"
    MIN_WEIGHT = 0.05
    MAX_WEIGHT = 0.50
    
    # 觸發 re-GA 嘅閾值
    RE_GA_THRESHOLD = 10  # 連續 miss 次數
    DEMOTE_THRESHOLD = 5  # 連續 miss 次數（降權）
    PROMOTE_ACCURACY = 0.65  # 準確率閾值（增權）
    
    def __init__(self):
        self.WEIGHTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        self.weights = self._load_weights()
    
    def _load_weights(self) -> Dict[str, float]:
        """載入自適應權重"""
        if self.WEIGHTS_FILE.exists():
            try:
                with open(self.WEIGHTS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return data.get("weights", {
                        "technical": 0.40, "causal": 0.30,
                        "capital_flow": 0.20, "sentiment": 0.10,
                    })
            except Exception:
                pass
        return {"technical": 0.40, "causal": 0.30, "capital_flow": 0.20, "sentiment": 0.10}
    
    def _save_weights(self, reason: str = ""):
        """儲存權重"""
        data = {
            "weights": self.weights,
            "last_updated": datetime.now().isoformat(),
            "reason": reason,
            "history": self._load_history() + [{
                "timestamp": datetime.now().isoformat(),
                "weights": self.weights.copy(),
                "reason": reason,
            }],
        }
        # 只保留最近 30 條歷史
        if len(data["history"]) > 30:
            data["history"] = data["history"][-30:]
        
        with open(self.WEIGHTS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    
    def _load_history(self) -> list:
        """載入調整歷史"""
        if self.WEIGHTS_FILE.exists():
            try:
                with open(self.WEIGHTS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return data.get("history", [])
            except Exception:
                pass
        return []
    
    def _normalize(self):
        """歸一化權重至總和 1.0"""
        total = sum(self.weights.values())
        if total > 0:
            for k in self.weights:
                self.weights[k] = round(self.weights[k] / total, 4)
    
    def _clamp(self):
        """限制權重範圍"""
        for k in self.weights:
            self.weights[k] = max(self.MIN_WEIGHT, min(self.MAX_WEIGHT, self.weights[k]))
    
    def evaluate(self, review_report: Dict) -> Dict:
        """
        根據回顧報告決定是否調整
        
        Args:
            review_report: DailyReviewer.review() 嘅輸出
            
        Returns:
            調整結果：{adjusted: bool, actions: [...], re_ga: bool}
        """
        result = {"adjusted": False, "actions": [], "re_ga": False}
        stats_30d = review_report.get("stats_30d", {})
        attribution = review_report.get("attribution_summary", {})
        recommendations = review_report.get("recommendations", [])
        
        # 檢查是否需要 re-GA
        hit_rate_7d = review_report.get("stats_7d", {}).get("hit_rate", 1.0)
        total_7d = review_report.get("stats_7d", {}).get("total", 0)
        
        if total_7d >= self.RE_GA_THRESHOLD and hit_rate_7d < 0.2:
            result["re_ga"] = True
            result["actions"].append(
                f"🚨 7日命中率={hit_rate_7d:.0%} (共{total_7d}次)，觸發 re-GA"
            )
        
        # 維度歸因調整
        dim_attr = stats_30d.get("dimension_attribution", {})
        for dim, data in dim_attr.items():
            if dim not in self.weights:
                continue
            
            total = data.get("total", 0)
            correct = data.get("correct", 0)
            accuracy = correct / total if total > 0 else 0.5
            
            old_weight = self.weights[dim]
            
            # 降權：連續 miss 且準確率低
            if total >= self.DEMOTE_THRESHOLD and accuracy < 0.35:
                new_weight = old_weight * 0.8  # 降 20%
                self.weights[dim] = max(self.MIN_WEIGHT, new_weight)
                self._normalize()
                self._clamp()
                result["adjusted"] = True
                result["actions"].append(
                    f"⬇️ {dim} 準確率={accuracy:.0%}，降權 {old_weight:.0%}→{self.weights[dim]:.0%}"
                )
            
            # 增權：準確率高
            elif total >= 10 and accuracy > self.PROMOTE_ACCURACY:
                new_weight = old_weight * 1.1  # 增 10%
                self.weights[dim] = min(self.MAX_WEIGHT, new_weight)
                self._normalize()
                self._clamp()
                result["adjusted"] = True
                result["actions"].append(
                    f"⬆️ {dim} 準確率={accuracy:.0%}，增權 {old_weight:.0%}→{self.weights[dim]:.0%}"
                )
        
        if result["adjusted"]:
            self._save_weights(reason="; ".join(result["actions"]))
            logger.info(f"🔧 權重調整: {self.weights}")
        
        return result
    
    def get_weights(self) -> Dict[str, float]:
        """取得當前權重"""
        return self.weights.copy()
    
    def get_fusion_engine(self) -> 'SignalFusionEngine':
        """取得使用自適應權重嘅 SignalFusionEngine"""
        from engine.signal_fusion import SignalFusionEngine
        return SignalFusionEngine(weights=self.weights.copy())


# ═══ 獨立運行 ═══

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))

    # 測試 PredictionTracker
    tracker = PredictionTracker()
    print(f"未回顧預測: {len(tracker.get_unresolved())}")
    print(f"30日統計: {json.dumps(tracker.get_stats(30), indent=2, ensure_ascii=False)}")

    # 測試 DailyReviewer
    reviewer = DailyReviewer(tracker)
    report = reviewer.review(current_prices={
        "0700.HK": 460.0,
        "3690.HK": 145.0,
        "9988.HK": 95.0,
    })
    print(f"\n每日回顧:")
    print(json.dumps(report, indent=2, ensure_ascii=False))

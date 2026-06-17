#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CausalExtractor — 新聞因果抽取引擎
用 DeepSeek 雲端模型從新聞中提取因果鏈並映射到持倉

核心功能：
1. extract() — 從新聞列表提取因果鏈
2. map_to_portfolio() — 將因果事件映射到持倉影響分
3. 持久化每日因果圖到 data/news/
4. DeepSeek 雲端為主，本地 LM Studio 為 fallback

目標股票: 0700.HK (騰訊), 3690.HK (美團), 9988.HK (阿里巴巴)

Usage:
    from engine.causal_extractor import CausalExtractor

    extractor = CausalExtractor()
    events = extractor.extract(news_items)
    impacts = extractor.map_to_portfolio(events, ['0700.HK', '3690.HK', '9988.HK'])
"""

import json
import os
import re
import sys
import time
from datetime import datetime, date
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# 專案路徑設置 — 確保 from utils.logger 可以運作
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logger import setup_logger  # noqa: E402
from utils.llm_client import LLMClient  # noqa: E402

logger = setup_logger("causal_extractor")

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
DEFAULT_LOCAL_URL = "http://127.0.0.1:1234/v1"
DEEPSEEK_URL = "https://api.deepseek.com"
DEEPSEEK_PRO_MODEL = "deepseek-v4-pro"      # 重要分析思考
DEEPSEEK_FLASH_MODEL = "deepseek-v4-flash"  # 一般快速對話
DATA_DIR = _PROJECT_ROOT / "data" / "news"
API_TIMEOUT = 60  # Pro 模型思考需時較長
MAX_RETRIES = 2

# 目標股票默認列表
DEFAULT_TICKERS = ["0700.HK", "3690.HK", "9988.HK"]
TICKER_NAMES = {
    "0700.HK": "騰訊",
    "3690.HK": "美團",
    "9988.HK": "阿里巴巴",
}

# ---------------------------------------------------------------------------
# Prompt 模板
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
你是一位資深宏觀分析師，專注香港股票市場。你的核心能力是從新聞事件中推導出因果鏈（causal chain），而非僅僅做情緒分析。

你的分析必須考慮以下港股特有機制：
1. **聯繫匯率**：港元與美元掛鉤（7.75-7.85），美國貨幣政策直接影響香港流動性
2. **港股通 / 南向資金**：內地資金通過滬港通/深港通流入港股，是重要增量資金來源
3. **北向資金**：外資通過港股通進入 A 股，反向流動亦影響港股
4. **中美關係**：地緣政治風險對科技股（騰訊、美團、阿里巴巴）影響顯著
5. **人民幣匯率**：影響內地企業盈利的港元換算
6. **恒指成份股權重**：騰訊等大權重股的波動對整體市場有放大效應
7. **A股情緒傳導**：A 股走勢對港股有明顯情緒傳導作用
8. **行業監管**：內地互聯網監管政策對科技股影響直接

你必須嚴格按照指定的 JSON 格式輸出，不要輸出任何其他文字。
"""

EXTRACT_PROMPT_TEMPLATE = """\
請分析以下新聞，提取因果關係鏈並判斷對港股目標股票的影響。

**目標股票**：
- 0700.HK (騰訊) — 互聯網科技、遊戲、社交
- 3690.HK (美團) — 本地生活、外賣、到店
- 9988.HK (阿里巴巴) — 電商、雲計算、螞蟻關聯

**新聞標題**: {title}
**新聞內容**: {content}
**新聞來源**: {source}
**時間**: {timestamp}

請按以下 JSON 格式輸出（不要有任何其他文字）：
```json
{{
  "event": "新聞核心事件的一句話摘要",
  "causal_chain": ["原因1", "中間環節1", "中間環節2", "最終影響"],
  "affected": [
    {{"ticker": "0700.HK", "name": "騰訊", "direction": "positive/negative/neutral", "confidence": 0.0-1.0}},
    {{"ticker": "3690.HK", "name": "美團", "direction": "positive/negative/neutral", "confidence": 0.0-1.0}},
    {{"ticker": "9988.HK", "name": "阿里巴巴", "direction": "positive/negative/neutral", "confidence": 0.0-1.0}}
  ],
  "confidence": 0.0-1.0,
  "source": "{source}",
  "timestamp": "{timestamp}"
}}
```

要求：
1. causal_chain 必須包含至少 3 個環節，展示從原因到結果的邏輯推導
2. affected 列出所有目標股票，如果某股票不受影響，direction 設為 "neutral"，confidence 設為較低值
3. confidence 反映你對整條因果鏈的信心度
4. direction 只能是 "positive"、"negative" 或 "neutral"
5. 必須輸出合法 JSON，不要有註釋
"""

# 當 JSON parse 失敗時使用的更嚴格 prompt
STRICT_RETRY_PROMPT_TEMPLATE = """\
上次的輸出無法解析為合法 JSON。請重新分析以下新聞，這次必須輸出純 JSON，不要有任何 markdown 標記、註釋或多餘文字。

**新聞標題**: {title}
**新聞內容**: {content}

直接輸出以下格式的 JSON（不要 ```json ``` 標記）：
{{"event": "...", "causal_chain": ["...", "...", "..."], "affected": [{{"ticker": "0700.HK", "name": "騰訊", "direction": "positive/negative/neutral", "confidence": 0.0-1.0}}, {{"ticker": "3690.HK", "name": "美團", "direction": "positive/negative/neutral", "confidence": 0.0-1.0}}, {{"ticker": "9988.HK", "name": "阿里巴巴", "direction": "positive/negative/neutral", "confidence": 0.0-1.0}}], "confidence": 0.0-1.0, "source": "{source}", "timestamp": "{timestamp}"}}
"""


class CausalExtractor:
    """新聞因果抽取引擎

    用本地 LLM（LM Studio / Ollama 等 OpenAI-compatible API）
    從新聞中提取因果鏈，並映射到持倉影響。

    Args:
        base_url: 本地 LLM API base URL，默認 http://127.0.0.1:1234/v1
        api_key: 可選 API key；若本地模型不需要可留空。
                 DeepSeek fallback 會從環境變數 DEEPSEEK_API_KEY 讀取。
    """

    def __init__(
        self,
        base_url: str = DEEPSEEK_URL,
        api_key: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

        # 載入 .env 環境變數（支援 cron 執行環境）
        self._load_env()

        self.deepseek_api_key = os.environ.get("DEEPSEEK_API_KEY")

        # 如果冇傳 api_key 但有 DeepSeek key，用 DeepSeek
        if not self.api_key and self.deepseek_api_key:
            self.api_key = self.deepseek_api_key
            self.base_url = DEEPSEEK_URL

        # 本地 LM Studio 作 fallback
        self.local_url = DEFAULT_LOCAL_URL

        # 確保 data/news/ 目錄存在
        DATA_DIR.mkdir(parents=True, exist_ok=True)

        logger.info(
            "CausalExtractor 初始化 | primary=%s | local_fallback=%s | deepseek_key=%s",
            self.base_url,
            self.local_url,
            "✓" if self.deepseek_api_key else "✗",
        )

    @staticmethod
    def _load_env():
        """載入 .env 檔案

        優先使用專案目錄嘅 .env（獨立運作時用），
        備援載入 ~/.hermes/.env（Hermès 管家環境下共用憑證）。
        兩者都唔存在時仍可透過 shell 環境變數提供。
        """
        try:
            from dotenv import load_dotenv
            # 優先：專案自有 .env（獨立運作）
            env_path = _PROJECT_ROOT / ".env"
            if env_path.exists():
                load_dotenv(env_path, override=False)
            # 備援：Hermès 管家環境
            hermes_env = Path.home() / ".hermes" / ".env"
            if hermes_env.exists():
                load_dotenv(hermes_env, override=False)
        except ImportError:
            pass

    # ------------------------------------------------------------------
    # 公開方法
    # ------------------------------------------------------------------

    def extract(self, news_items: list[dict]) -> list[dict]:
        """從新聞列表提取因果鏈

        Args:
            news_items: 新聞字典列表，每個字典需包含：
                - title: 新聞標題
                - content: 新聞正文（可選，缺省等同 title）
                - source: 來源（如 "reuters"）
                - timestamp: ISO 格式時間戳（可選，默認 now）

        Returns:
            因果事件列表，每個元素格式見模組文檔
        """
        results: list[dict] = []

        for item in news_items:
            title = item.get("title", "")
            content = item.get("content", title)
            source = item.get("source", "unknown")
            timestamp = item.get("timestamp", datetime.now().isoformat())

            if not title:
                logger.warning("跳過缺少標題的新聞項目")
                continue

            logger.info("處理新聞: %s", title[:60])

            event = self._extract_single(
                title=title,
                content=content,
                source=source,
                timestamp=timestamp,
            )

            if event is not None:
                results.append(event)

        # 持久化今日因果圖
        if results:
            self._save_causal_graph(results)

        logger.info("因果抽取完成 | 輸入=%d | 輸出=%d", len(news_items), len(results))
        return results

    def map_to_portfolio(
        self,
        events: list[dict],
        tickers: list[str] = DEFAULT_TICKERS,
    ) -> list[dict]:
        """將因果事件映射到持倉影響分

        影響分計算邏輯：
        - 每個 affected 條目的 direction → 分數:
            positive → +1, negative → -1, neutral → 0
        - 乘以 confidence（0-1）再乘以整體因果鏈 confidence
        - 最後乘以 3，使得單一事件最大影響為 ±3
        - 同一 ticker 多個事件影響分累加

        Args:
            events: extract() 返回的因果事件列表
            tickers: 需要計算影響的股票代碼列表

        Returns:
            每個 ticker 的總影響分列表:
            [
                {
                    "ticker": "0700.HK",
                    "name": "騰訊",
                    "total_impact": 1.2,
                    "event_count": 3,
                    "breakdown": [
                        {"event": "...", "direction": "negative", "impact": -0.8},
                        ...
                    ]
                },
                ...
            ]
        """
        # 初始化每個 ticker 的累積數據
        portfolio: dict[str, dict] = {}
        for ticker in tickers:
            portfolio[ticker] = {
                "ticker": ticker,
                "name": TICKER_NAMES.get(ticker, ticker),
                "total_impact": 0.0,
                "event_count": 0,
                "breakdown": [],
            }

        for event in events:
            event_confidence = event.get("confidence", 0.5)
            affected_list = event.get("affected", [])
            event_summary = event.get("event", "未知事件")

            for affected in affected_list:
                ticker = affected.get("ticker", "")
                if ticker not in portfolio:
                    continue

                direction = affected.get("direction", "neutral")
                stock_confidence = affected.get("confidence", 0.5)

                # direction → 基礎分
                direction_score = {"positive": 1, "negative": -1, "neutral": 0}.get(
                    direction, 0
                )

                # 加權影響分 = direction × stock_confidence × event_confidence × 3
                impact = round(
                    direction_score * stock_confidence * event_confidence * 3, 3
                )

                portfolio[ticker]["total_impact"] = round(
                    portfolio[ticker]["total_impact"] + impact, 3
                )
                portfolio[ticker]["event_count"] += 1
                portfolio[ticker]["breakdown"].append(
                    {
                        "event": event_summary,
                        "direction": direction,
                        "impact": impact,
                    }
                )

        # Clamp total_impact 到 [-3, +3]
        for ticker_data in portfolio.values():
            ticker_data["total_impact"] = round(
                max(-3.0, min(3.0, ticker_data["total_impact"])), 3
            )

        result = list(portfolio.values())
        logger.info("持倉映射完成 | tickers=%d", len(result))
        return result

    # ------------------------------------------------------------------
    # 內部方法 — LLM 調用
    # ------------------------------------------------------------------

    def _extract_single(
        self,
        title: str,
        content: str,
        source: str,
        timestamp: str,
    ) -> Optional[dict]:
        """提取單條新聞的因果鏈，含 retry + fallback 邏輯"""
        user_prompt = EXTRACT_PROMPT_TEMPLATE.format(
            title=title,
            content=content[:2000],  # 截斷避免超出 context window
            source=source,
            timestamp=timestamp,
        )

        # 第一次嘗試：DeepSeek 雲端（主力）
        if self.deepseek_api_key:
            for attempt in range(MAX_RETRIES + 1):
                result = self._call_llm(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    base_url=DEEPSEEK_URL,
                    api_key=self.deepseek_api_key,
                )
                if result is not None:
                    parsed = self._parse_json_response(result)
                    if parsed is not None:
                        return self._validate_and_fill(parsed, source, timestamp)

                if attempt < MAX_RETRIES:
                    logger.warning(
                        "DeepSeek 重試 (%d/%d) | title=%s",
                        attempt + 1,
                        MAX_RETRIES,
                        title[:40],
                    )
                    user_prompt = STRICT_RETRY_PROMPT_TEMPLATE.format(
                        title=title,
                        content=content[:2000],
                        source=source,
                        timestamp=timestamp,
                    )
                    time.sleep(1)

        # DeepSeek 失敗 → fallback 到本地 LM Studio
        logger.info("DeepSeek 失敗，fallback 到本地 LM Studio | title=%s", title[:40])
        user_prompt = EXTRACT_PROMPT_TEMPLATE.format(
            title=title,
            content=content[:2000],
            source=source,
            timestamp=timestamp,
        )
        for attempt in range(MAX_RETRIES + 1):
            result = self._call_llm(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                base_url=self.local_url,
                api_key=None,
            )
            if result is not None:
                parsed = self._parse_json_response(result)
                if parsed is not None:
                    return self._validate_and_fill(parsed, source, timestamp)

            if attempt < MAX_RETRIES:
                logger.warning(
                    "本地模型重試 (%d/%d) | title=%s",
                    attempt + 1,
                    MAX_RETRIES,
                    title[:40],
                )
                user_prompt = STRICT_RETRY_PROMPT_TEMPLATE.format(
                    title=title,
                    content=content[:2000],
                    source=source,
                    timestamp=timestamp,
                )
                time.sleep(1)

        logger.error("所有 LLM 調用失敗 | title=%s", title[:40])
        return None

    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        base_url: str,
        api_key: Optional[str] = None,
    ) -> Optional[str]:
        """調用 LLM（透過共用 LLMClient）

        Args:
            system_prompt: 系統提示詞
            user_prompt: 用戶提示詞
            base_url: API base URL
            api_key: API key（可選）

        Returns:
            LLM 回應文字，失敗返回 None
        """
        client = LLMClient(
            base_url=base_url,
            api_key=api_key,
            timeout=API_TIMEOUT,
            max_retries=0,  # retry 由 caller 管理
        )
        return client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

    # ------------------------------------------------------------------
    # 內部方法 — JSON 解析與驗證
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_json_response(text: str) -> Optional[dict]:
        """從 LLM 回應中提取 JSON

        支援以下格式：
        1. 純 JSON
        2. 包裹在 ```json ... ``` 中
        3. 前後有額外文字
        """
        # 嘗試 1: 直接解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 嘗試 2: 提取 ```json ... ``` 區塊
        pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                pass

        # 嘗試 3: 找到第一個 { 和最後一個 } 之間的內容
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            try:
                return json.loads(text[first_brace : last_brace + 1])
            except json.JSONDecodeError:
                pass

        logger.warning("JSON 解析失敗 | text=%s", text[:200])
        return None

    @staticmethod
    def _validate_and_fill(
        parsed: dict, source: str, timestamp: str
    ) -> Optional[dict]:
        """驗證並補全因果事件字典"""
        # 必填欄位
        event = parsed.get("event", "").strip()
        if not event:
            logger.warning("缺少 event 欄位")
            return None

        causal_chain = parsed.get("causal_chain", [])
        if not isinstance(causal_chain, list) or len(causal_chain) < 2:
            logger.warning("causal_chain 太短或格式錯誤")
            causal_chain = [event]

        # 驗證 affected 列表
        affected_raw = parsed.get("affected", [])
        affected: list[dict] = []
        for a in affected_raw:
            ticker = a.get("ticker", "")
            direction = a.get("direction", "neutral")
            confidence = float(a.get("confidence", 0.5))

            # 規範化 direction
            if direction not in ("positive", "negative", "neutral"):
                direction = "neutral"

            # Clamp confidence
            confidence = max(0.0, min(1.0, confidence))

            affected.append(
                {
                    "ticker": ticker,
                    "name": a.get("name", TICKER_NAMES.get(ticker, ticker)),
                    "direction": direction,
                    "confidence": round(confidence, 2),
                }
            )

        # 如果 affected 為空，為默認 ticker 生成 neutral 條目
        if not affected:
            for ticker in DEFAULT_TICKERS:
                affected.append(
                    {
                        "ticker": ticker,
                        "name": TICKER_NAMES.get(ticker, ticker),
                        "direction": "neutral",
                        "confidence": 0.3,
                    }
                )

        overall_confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))

        return {
            "event": event,
            "causal_chain": causal_chain,
            "affected": affected,
            "confidence": round(overall_confidence, 2),
            "source": parsed.get("source", source),
            "timestamp": parsed.get("timestamp", timestamp),
        }

    # ------------------------------------------------------------------
    # 內部方法 — 持久化
    # ------------------------------------------------------------------

    def _save_causal_graph(self, events: list[dict]) -> Path:
        """將每日因果圖存入 data/news/ 目錄

        檔名格式: causal_graph_YYYY-MM-DD.json
        如果當日已有檔案，則追加而非覆蓋（累積歷史做回測用）
        """
        today = date.today().isoformat()
        filepath = DATA_DIR / f"causal_graph_{today}.json"

        # 讀取已有數據（追加模式）
        existing: list[dict] = []
        if filepath.exists():
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                if not isinstance(existing, list):
                    existing = []
            except (json.JSONDecodeError, IOError):
                existing = []

        # 去重：以 event + timestamp 作為唯一鍵
        existing_keys = {
            (e.get("event", ""), e.get("timestamp", "")) for e in existing
        }
        for event in events:
            key = (event.get("event", ""), event.get("timestamp", ""))
            if key not in existing_keys:
                existing.append(event)
                existing_keys.add(key)

        # 寫入
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(existing, f, ensure_ascii=False, indent=2)
            logger.info("因果圖已保存 | path=%s | 事件數=%d", filepath, len(existing))
        except IOError as exc:
            logger.error("因果圖保存失敗 | %s", exc)

        return filepath

    def load_causal_graph(self, target_date: Optional[str] = None) -> list[dict]:
        """載入指定日期的因果圖

        Args:
            target_date: ISO 格式日期字串，默認今日

        Returns:
            因果事件列表
        """
        if target_date is None:
            target_date = date.today().isoformat()

        filepath = DATA_DIR / f"causal_graph_{target_date}.json"
        if not filepath.exists():
            logger.warning("因果圖不存在 | path=%s", filepath)
            return []

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            logger.info("載入因果圖 | path=%s | 事件數=%d", filepath, len(data))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, IOError) as exc:
            logger.error("載入因果圖失敗 | %s", exc)
            return []

    def list_available_graphs(self) -> list[str]:
        """列出所有可用的因果圖日期

        Returns:
            可用日期字串列表，如 ["2026-05-19", "2026-05-18"]
        """
        dates = []
        for f in sorted(DATA_DIR.glob("causal_graph_*.json"), reverse=True):
            # 從檔名提取日期
            match = re.search(r"causal_graph_(\d{4}-\d{2}-\d{2})", f.name)
            if match:
                dates.append(match.group(1))
        return dates


# ---------------------------------------------------------------------------
# 便捷函數
# ---------------------------------------------------------------------------

def quick_extract(news_items: list[dict]) -> list[dict]:
    """快速抽取因果鏈的便捷函數"""
    extractor = CausalExtractor()
    return extractor.extract(news_items)


def quick_map(events: list[dict], tickers: list[str] = DEFAULT_TICKERS) -> list[dict]:
    """快速映射到持倉的便捷函數"""
    extractor = CausalExtractor()
    return extractor.map_to_portfolio(events, tickers)

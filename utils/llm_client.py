#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
共用 LLM Client — 標準化 OpenAI-compatible Chat Completion 呼叫

支援：
- 自訂 base_url、api_key、model
- 自動 retry（指數 backoff）
- 自動 model 偵測（LM Studio / Ollama）
- 與 HermesHttpClient 共用 httpx

Usage:
    from utils.llm_client import LLMClient, get_llm_client

    client = LLMClient(base_url="https://api.deepseek.com", api_key="sk-...")
    result = client.chat(
        system_prompt="你是一位分析師",
        user_prompt="分析這條新聞...",
    )
    if result:
        print(result)
"""
import json
import logging
import os
import time
from typing import Optional

import httpx

logger = logging.getLogger("llm_client")

DEFAULT_TIMEOUT = 60
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF = 1.0
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS = 2048


class LLMClient:
    """標準 LLM Client（OpenAI-compatible Chat Completion API）

    Args:
        base_url: API base URL（如 https://api.deepseek.com 或 http://127.0.0.1:1234/v1）
        api_key: API key（可選；亦會從環境變數讀取）
        model: 模型名稱（可選；留空則自動偵測）
        timeout: 請求超時秒數（預設 60）
        max_retries: 最多重試次數（預設 3）
        temperature: 生成溫度（預設 0.3）
        max_tokens: 最大輸出 tokens（預設 2048）
    """

    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff: float = DEFAULT_BACKOFF,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.temperature = temperature
        self.max_tokens = max_tokens

        # 如果冇指定 model，自動偵測
        if not self.model:
            self.model = self._detect_model()

    def _detect_model(self) -> str:
        """自動偵測可用模型

        根據 base_url 決定預設模型名：
        - deepseek.com → deepseek-v4-pro（因果分析）
        - z.ai / glm → glm-4-flash
        - 其他（LM Studio）→ 查詢 /api/models 端點
        """
        url_lower = self.base_url.lower()

        if "deepseek" in url_lower:
            return "deepseek-v4-pro"
        elif "z.ai" in url_lower or "glm" in url_lower:
            return "glm-4-flash"

        # LM Studio / Ollama — 自動偵測可用模型
        try:
            models_resp = httpx.get(f"{self.base_url}/models", timeout=5)
            if models_resp.status_code == 200:
                models_data = models_resp.json().get("data", [])
                for m in models_data:
                    mid = m.get("id", "")
                    if "embed" not in mid.lower():
                        return mid
        except Exception:
            pass

        return ""

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        **kwargs,
    ) -> Optional[str]:
        """執行 Chat Completion

        Args:
            system_prompt: 系統提示詞
            user_prompt: 用戶提示詞

        Returns:
            LLM 回應文字，失敗回傳 None
        """
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }
        if self.model:
            payload["model"] = self.model

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, json=payload, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    logger.debug("LLM 回應長度=%d", len(content))
                    return content

            except httpx.TimeoutException:
                logger.warning("API 超時 (%ds) | attempt %d/%d | url=%s",
                               self.timeout, attempt + 1, self.max_retries + 1, self.base_url)
                last_error = "timeout"

            except httpx.HTTPStatusError as exc:
                logger.warning("API HTTP 錯誤 %d | attempt %d/%d | url=%s",
                               exc.response.status_code, attempt + 1, self.max_retries + 1, self.base_url)
                last_error = f"http_{exc.response.status_code}"

            except httpx.ConnectError:
                logger.warning("API 連線失敗 | attempt %d/%d | url=%s",
                               attempt + 1, self.max_retries + 1, self.base_url)
                last_error = "connect"

            except (KeyError, IndexError, json.JSONDecodeError) as exc:
                logger.warning("API 回應格式錯誤 | attempt %d/%d | %s",
                               attempt + 1, self.max_retries + 1, exc)
                return None  # 格式錯誤無需重試

            except Exception as exc:
                logger.error("API 未知錯誤 | attempt %d/%d | %s",
                             attempt + 1, self.max_retries + 1, exc)
                last_error = "unknown"

            if attempt < self.max_retries and last_error not in ("connect", "timeout"):
                pass  # 只對 timeout/連線錯誤重試
            elif attempt < self.max_retries:
                time.sleep(self.backoff * (attempt + 1))
            else:
                logger.error("所有 LLM 調用失敗 | url=%s | last_error=%s", self.base_url, last_error)
                return None

        return None


# ── Factory ──

def get_llm_client(
    base_url: str = "https://api.deepseek.com",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    **kwargs,
) -> LLMClient:
    """便捷 factory — 建立 LLMClient

    Args:
        base_url: API base URL
        api_key: API key（預設從環境變數 DEEPSEEK_API_KEY 讀取）
        model: 模型名稱
        **kwargs: 其他 LLMClient 參數

    Returns:
        LLMClient instance
    """
    return LLMClient(
        base_url=base_url,
        api_key=api_key or os.environ.get("DEEPSEEK_API_KEY"),
        model=model,
        **kwargs,
    )

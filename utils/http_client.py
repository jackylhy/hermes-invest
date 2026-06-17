#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
共用 HTTP Client — 統一 timeout、retry、logging

取代專案內散落各處的 httpx / requests / urllib 用法。

Usage:
    from utils.http_client import get_http_client

    client = get_http_client(timeout=30, max_retries=2)
    status, data = client.get("https://api.example.com/data")
    status, data = client.post("https://api.example.com/submit", json={"key": "val"})
"""
import logging
import time
from typing import Any, Dict, Optional, Tuple, Union

import httpx

logger = logging.getLogger("http_client")

DEFAULT_TIMEOUT = 30
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF = 1.0  # seconds


class HermesHttpClient:
    """共用 HTTP Client

    封裝 httpx，提供統一嘅 timeout / retry / logging。
    所有對外 HTTP 請求建議經由呢個 class。

    Args:
        timeout: 請求超時秒數（預設 30）
        max_retries: 失敗時最多重試次數（預設 2，0=唔重試）
        backoff: retry 之間嘅等待秒數（預設 1.0）
        headers: 自訂預設 headers
    """

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff: float = DEFAULT_BACKOFF,
        headers: Optional[Dict[str, str]] = None,
    ):
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.default_headers = {
            "User-Agent": "HermesInvest/1.0",
            "Accept": "application/json",
            **(headers or {}),
        }

    @property
    def _client(self) -> httpx.Client:
        """建立一次性的 httpx.Client（thread-safe 考慮）"""
        return httpx.Client(
            timeout=self.timeout,
            follow_redirects=True,
        )

    def get(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Any]:
        """同步 GET 請求

        Returns:
            (status_code, data): status_code=-1 表示網絡錯誤／timeout
        """
        merged_headers = {**self.default_headers, **(headers or {})}
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                client = self._client
                resp = client.get(url, params=params, headers=merged_headers)
                client.close()

                logger.debug(
                    "GET %s → %s (attempt %d/%d)",
                    url, resp.status_code, attempt + 1, self.max_retries + 1,
                )

                if resp.status_code < 500:
                    return _parse_response(resp)

                # Server error → retry
                last_error = resp.status_code

            except httpx.TimeoutException:
                logger.warning(
                    "GET %s timeout (attempt %d/%d)",
                    url, attempt + 1, self.max_retries + 1,
                )
                last_error = -1

            except httpx.RequestError as e:
                logger.warning(
                    "GET %s error: %s (attempt %d/%d)",
                    url, e, attempt + 1, self.max_retries + 1,
                )
                last_error = -1

            if attempt < self.max_retries:
                time.sleep(self.backoff * (attempt + 1))

        if last_error == -1:
            return -1, "Request failed after retries (timeout or connection error)"
        return last_error, f"Server error after retries (status={last_error})"

    def post(
        self,
        url: str,
        json: Optional[Dict] = None,
        data: Optional[Any] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Any]:
        """同步 POST 請求

        Returns:
            (status_code, data): status_code=-1 表示網絡錯誤／timeout
        """
        merged_headers = {
            **self.default_headers,
            "Content-Type": "application/json",
            **(headers or {}),
        }
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                client = self._client
                resp = client.post(url, json=json, data=data, headers=merged_headers)
                client.close()

                logger.debug(
                    "POST %s → %s (attempt %d/%d)",
                    url, resp.status_code, attempt + 1, self.max_retries + 1,
                )

                if resp.status_code < 500:
                    return _parse_response(resp)

                last_error = resp.status_code

            except httpx.TimeoutException:
                logger.warning(
                    "POST %s timeout (attempt %d/%d)",
                    url, attempt + 1, self.max_retries + 1,
                )
                last_error = -1

            except httpx.RequestError as e:
                logger.warning(
                    "POST %s error: %s (attempt %d/%d)",
                    url, e, attempt + 1, self.max_retries + 1,
                )
                last_error = -1

            if attempt < self.max_retries:
                time.sleep(self.backoff * (attempt + 1))

        if last_error == -1:
            return -1, "Request failed after retries (timeout or connection error)"
        return last_error, f"Server error after retries (status={last_error})"


# ── 便利函數 ──

_default_client: Optional[HermesHttpClient] = None


def get_http_client(
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    **kwargs,
) -> HermesHttpClient:
    """取得共用 HTTP client instance

    不帶參數時回傳預設 instance（singleton pattern），
    帶參數時建立專用 instance（唔影響預設 instance）。
    """
    global _default_client
    if timeout == DEFAULT_TIMEOUT and max_retries == DEFAULT_MAX_RETRIES and not kwargs:
        if _default_client is None:
            _default_client = HermesHttpClient()
        return _default_client
    return HermesHttpClient(timeout=timeout, max_retries=max_retries, **kwargs)


def _parse_response(resp: httpx.Response) -> Tuple[int, Any]:
    """解析 HTTP response，自動處理 JSON／text"""
    content_type = resp.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            return resp.status_code, resp.json()
        except Exception:
            return resp.status_code, resp.text
    return resp.status_code, resp.text

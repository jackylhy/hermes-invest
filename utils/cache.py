#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
數據快取層 — 基於 JSON 檔案嘅 TTL 快取

提供 namespace 隔離、TTL 過期、clear() 清空。
預設用 data/cache/ 目錄，自動建立。

Usage:
    from utils.cache import DataCache

    cache = DataCache(namespace="north_flow", ttl_hours=1)
    data = cache.get("0700.HK")
    if data is None:
        data = fetch_from_api()
        cache.set("0700.HK", data)
"""
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("cache")

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
DEFAULT_TTL_HOURS = 1


class DataCache:
    """檔案基 DataCache

    Args:
        namespace: 快取命名空間（對應一個子目錄）
        ttl_hours: 快取有效期（小時），過期自動失效
        cache_dir: 快取根目錄（預設 data/cache/）
    """

    def __init__(
        self,
        namespace: str,
        ttl_hours: float = DEFAULT_TTL_HOURS,
        cache_dir: Optional[Path] = None,
    ):
        self.namespace = namespace
        self.ttl_seconds = ttl_hours * 3600
        self.cache_dir = (cache_dir or DEFAULT_CACHE_DIR) / namespace
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        """快取檔案路徑"""
        # Sanitize key for filesystem
        safe_key = key.replace("/", "_").replace("\\", "_").replace(".", "_")
        return self.cache_dir / f"{safe_key}.json"

    def get(self, key: str) -> Optional[Any]:
        """讀取快取

        Args:
            key: 快取 key

        Returns:
            快取數據，唔存在或過期回傳 None
        """
        path = self._path(key)
        if not path.exists():
            return None

        try:
            with open(path, "r") as f:
                entry = json.load(f)

            timestamp = entry.get("_timestamp", 0)
            age = time.time() - timestamp

            if age > self.ttl_seconds:
                logger.debug("Cache expired: %s/%s (age=%.1fs)", self.namespace, key, age)
                path.unlink(missing_ok=True)
                return None

            logger.debug("Cache hit: %s/%s (age=%.1fs)", self.namespace, key, age)
            return entry.get("data")

        except (json.JSONDecodeError, IOError, KeyError) as e:
            logger.warning("Cache read error: %s/%s: %s", self.namespace, key, e)
            return None

    def set(self, key: str, data: Any) -> None:
        """寫入快取

        Args:
            key: 快取 key
            data: 要快取的數據（需 JSON serializable）
        """
        path = self._path(key)
        entry = {
            "_timestamp": time.time(),
            "_namespace": self.namespace,
            "data": data,
        }

        try:
            with open(path, "w") as f:
                json.dump(entry, f, ensure_ascii=False, default=str, indent=2)
            logger.debug("Cache set: %s/%s", self.namespace, key)
        except (IOError, TypeError) as e:
            logger.warning("Cache write error: %s/%s: %s", self.namespace, key, e)

    def clear(self, key: Optional[str] = None) -> None:
        """清空快取

        Args:
            key: 指定 key，唔指定就清空成個 namespace
        """
        if key:
            path = self._path(key)
            if path.exists():
                path.unlink(missing_ok=True)
                logger.debug("Cache cleared: %s/%s", self.namespace, key)
        else:
            for f in self.cache_dir.glob("*.json"):
                f.unlink(missing_ok=True)
            logger.debug("Cache cleared: %s/ (all)", self.namespace)

    @property
    def stats(self) -> dict:
        """快取統計

        Returns:
            {"file_count": int, "oldest": float, "newest": float, "total_size_kb": float}
        """
        files = list(self.cache_dir.glob("*.json"))
        if not files:
            return {"file_count": 0, "oldest": 0, "newest": 0, "total_size_kb": 0}

        mtimes = [f.stat().st_mtime for f in files]
        total_size = sum(f.stat().st_size for f in files)

        return {
            "file_count": len(files),
            "oldest": min(mtimes),
            "newest": max(mtimes),
            "total_size_kb": round(total_size / 1024, 1),
        }

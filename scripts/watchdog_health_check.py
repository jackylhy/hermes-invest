#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
看門狗健康檢查腳本 — 定期監控系統狀態
"""

import json
import logging
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"

logger = logging.getLogger("watchdog")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

TICKERS = ["0700.HK", "3690.HK", "9988.HK", "9618.HK", "9888.HK"]


def is_market_holiday():
    """判斷當日係唔係港股休市日（週末或公眾假期）"""
    today = datetime.now()
    weekday = today.weekday()  # Monday=0, Sunday=6
    if weekday >= 5:  # Saturday or Sunday
        return True
    # 其他港股公眾假期可在此擴展（暫未實現）
    return False


def check_market_data():
    """檢查市場數據完整性"""
    # 若係休市日，唔檢查數據（預期為空）
    if is_market_holiday():
        return []  # 無數據係正常

    missing = []

    for ticker in TICKERS:
        # 檢查 north_flow 數據
        path = DATA_DIR / "north_flow" / f"north_flow_{datetime.now().strftime('%Y-%m-%d')}.json"
        if not path.exists():
            missing.append(ticker)
        else:
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if ticker not in data:
                        missing.append(ticker)
            except Exception:
                missing.append(ticker)

    return missing


def main():
    """主函數"""
    logger.info("🛡️ 看門狗警報 | " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("=" * 50)

    missing = check_market_data()

    if not missing:
        logger.info("✅ 系統正常 — 所有數據完整")
        return 0
    else:
        logger.error(f"🔴 CRITICAL [數據] 缺少數據: {len(missing)} 隻 ({', '.join(missing)})")
        return 1

if __name__ == "__main__":
    exit(main())

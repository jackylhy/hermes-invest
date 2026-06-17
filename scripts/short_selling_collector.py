#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

港股沽空數據收集器
使用 Futu OpenD SDK 獲取每隻股票嘅實時沽空比率 + 可沽空量

輸出格式兼容 SignalFusionEngine（作為 capital_flow 輔助維度）

Usage:
    python short_selling_collector.py                 # 收集全部監察股票
    python short_selling_collector.py --ticker 0700.HK # 單一股票
    python short_selling_collector.py --top 10         # 沽空比率最高嘅 10 隻

數據來源: Futu OpenD get_market_snapshot()
儲存路徑: ~/hermes-invest/data/short_selling/
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import argparse
import json
import logging
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

# 項目根目錄
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "short_selling"
DATA_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))
from config.stocks_config import TICKERS, NAME_MAP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("short_selling")

# Futu OpenD 連接參數
FUTU_HOST = os.environ.get("FUTU_HOST", "127.0.0.1")
FUTU_PORT = int(os.environ.get("FUTU_PORT", "11111"))

# 沽空警報閾值
SHORT_SELL_ALERT_HIGH = 0.30   # 沽空比率 > 30% → 高度警戒
SHORT_SELL_ALERT_MEDIUM = 0.20  # 沽空比率 > 20% → 中度警戒
SHORT_SELL_SPIKE = 0.05         # 單日變化 > 5% → 異動


def _to_futu_code(ticker: str) -> str:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
將 '0700.HK' 轉成 Futu 格式 'HK.00700'"""
    parts = ticker.split(".")
    if len(parts) == 2:
        return f"{parts[1]}.{int(parts[0]):05d}"
    return ticker


def get_futu_snapshot(tickers: List[str]) -> Dict[str, Dict]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    用 Futu SDK 獲取多隻股票嘅市場快照（含沽空數據）
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    try:
        from futu import OpenQuoteContext, RET_OK
    except ImportError:
        logger.error("futu-api 未安裝。請執行: pip install futu-api")
        return {}

    futu_codes = [_to_futu_code(t) for t in tickers]
    code_map = dict(zip(futu_codes, tickers))  # futu_code -> our_ticker

    results = {}
    quote_ctx = None

    try:
        quote_ctx = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)
        logger.info(f"已連接 Futu OpenD ({FUTU_HOST}:{FUTU_PORT})")

        # 分批查詢（39 隻一炮過）
        ret, data = quote_ctx.get_market_snapshot(futu_codes)

        if ret != RET_OK:
            logger.error(f"獲取市場快照失敗: {data}")
            return results

        for _, row in data.iterrows():
            futu_code = row["code"]
            our_code = code_map.get(futu_code, futu_code)
            short_rate = float(row.get("short_sell_rate", 0)) if not (isinstance(row.get("short_sell_rate"), float) and math.isnan(row.get("short_sell_rate"))) else 0.0
            enable_short = bool(row.get("enable_short_sell", False))
            short_avail_val = row.get("short_available_volume")
            short_avail = int(short_avail_val) if not (isinstance(short_avail_val, float) and math.isnan(short_avail_val)) else 0
            last_price = float(row.get("last_price", 0))
            turnover = float(row.get("turnover", 0))
            volume = int(row.get("volume", 0))

            results[our_code] = {
                "short_sell_rate": round(short_rate, 4),
                "short_sell_rate_pct": round(short_rate * 100, 1),
                "enable_short_sell": enable_short,
                "short_available_volume": short_avail,
                "last_price": last_price,
                "turnover": turnover,
                "volume": volume,
                "update_time": row.get("update_time", ""),
            }

            # 如果沽空比率好高，標記警報
            if short_rate >= SHORT_SELL_ALERT_HIGH:
                results[our_code]["alert"] = "HIGH"
            elif short_rate >= SHORT_SELL_ALERT_MEDIUM:
                results[our_code]["alert"] = "MEDIUM"
            else:
                results[our_code]["alert"] = "NORMAL"

        logger.info(f"成功獲取 {len(results)} 隻股票沽空數據")

    except Exception as e:
        logger.error(f"Futu 連接失敗: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if quote_ctx:
            quote_ctx.close()

    return results


def detect_changes(
    current: Dict[str, Dict],
    previous_file: Optional[Path] = None
) -> Dict[str, Dict]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    對比今次同上次數據，檢測沽空比率異動

    Returns:
        {
            "0700.HK": {
                "short_sell_rate_change": +0.08,  # 沽空比率上升 8%
                "is_spike": True,
            }
        }
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    changes = {}

    if not previous_file or not previous_file.exists():
        return changes

    try:
        with open(previous_file, "r", encoding="utf-8") as f:
            prev_data = json.load(f)
        prev_stocks = prev_data.get("stocks", {})
    except (json.JSONDecodeError, KeyError):
        return changes

    for code, curr in current.items():
        if code not in prev_stocks:
            continue

        prev_rate = prev_stocks[code].get("short_sell_rate", 0)
        curr_rate = curr.get("short_sell_rate", 0)
        diff = curr_rate - prev_rate
        abs_diff = abs(diff)

        if abs_diff >= SHORT_SELL_SPIKE:
            changes[code] = {
                "short_sell_rate_change": round(diff, 4),
                "short_sell_rate_change_pct": round(diff * 100, 1),
                "previous_rate": round(prev_rate, 4),
                "current_rate": curr_rate,
                "is_spike": True,
                "direction": "up" if diff > 0 else "down",
            }

    return changes


def short_selling_to_signal_format(
    stock_data: Dict[str, Dict],
    changes: Dict[str, Dict]
) -> Dict[str, Dict]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    將沽空數據轉成 SignalFusionEngine 兼容格式

    沽空比率可以作為「反向資金流」訊號：
    - 沽空比率高 → 市場睇淡 → 負面訊號
    - 沽空比率急升 → 異動 → 需要關注

    Returns:
        {
            "0700.HK": {
                "short_sell_rate": 0.25,
                "short_sell_alert": "HIGH",
                "short_available_volume": 500000,
                "short_signal": "bearish",
            }
        }
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    result = {}

    for code, data in stock_data.items():
        short_rate = data.get("short_sell_rate", 0)

        entry = {
            "short_sell_rate": short_rate,
            "short_sell_rate_pct": data.get("short_sell_rate_pct", 0),
            "short_sell_alert": data.get("alert", "NORMAL"),
            "short_available_volume": data.get("short_available_volume", 0),
            "last_price": data.get("last_price", 0),
            "volume": data.get("volume", 0),
            "update_time": data.get("update_time", ""),
        }

        # 判斷沽空訊號方向
        if short_rate >= SHORT_SELL_ALERT_HIGH:
            entry["short_signal"] = "bearish_strong"
        elif short_rate >= SHORT_SELL_ALERT_MEDIUM:
            entry["short_signal"] = "bearish"
        elif short_rate >= 0.10:
            entry["short_signal"] = "bearish_mild"
        else:
            entry["short_signal"] = "neutral"

        # 加入異動資訊
        if code in changes:
            entry["change"] = changes[code]

        result[code] = entry

    return result


def save_data(stock_data: Dict, changes: Dict, signal_data: Dict):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
儲存數據到 JSON"""
    date_str = datetime.now().strftime("%Y-%m-%d")
    timestamp = datetime.now().strftime("%H%M")

    output = {
        "date": date_str,
        "timestamp": timestamp,
        "source": "Futu OpenD get_market_snapshot",
        "stocks": stock_data,
        "changes": changes,
        "signal_format": signal_data,
        "summary": {
            "total_stocks": len(stock_data),
            "high_alert_count": sum(
                1 for d in stock_data.values() if d.get("alert") == "HIGH"
            ),
            "medium_alert_count": sum(
                1 for d in stock_data.values() if d.get("alert") == "MEDIUM"
            ),
            "spike_count": len(changes),
        },
    }

    filename = DATA_DIR / f"short_selling_{date_str}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)

    logger.info(f"已儲存: {filename}")

    return filename


def print_summary(stock_data: Dict, changes: Dict):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
打印摘要"""
    print(f"\n{'='*60}")
    print(f"📊 港股沽空數據摘要 — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")

    # 高警戒股票
    high_alerts = {
        code: d for code, d in stock_data.items()
        if d.get("alert") == "HIGH"
    }
    if high_alerts:
        print(f"\n🔴 高沽空警戒 (>{SHORT_SELL_ALERT_HIGH:.0%}):")
        for code, d in sorted(high_alerts.items(), key=lambda x: x[1]["short_sell_rate"], reverse=True):
            name = NAME_MAP.get(code, code)
            print(f"  {name} ({code}): {d['short_sell_rate_pct']:.1f}%")

    # 中警戒
    medium_alerts = {
        code: d for code, d in stock_data.items()
        if d.get("alert") == "MEDIUM"
    }
    if medium_alerts:
        print(f"\n🟡 中度沽空警戒 (>{SHORT_SELL_ALERT_MEDIUM:.0%}):")
        for code, d in sorted(medium_alerts.items(), key=lambda x: x[1]["short_sell_rate"], reverse=True):
            name = NAME_MAP.get(code, code)
            print(f"  {name} ({code}): {d['short_sell_rate_pct']:.1f}%")

    # 異動
    if changes:
        print(f"\n⚡ 沽空比率異動 (變化 >{SHORT_SELL_SPIKE:.0%}):")
        for code, ch in sorted(changes.items(), key=lambda x: abs(x[1]["short_sell_rate_change"]), reverse=True):
            name = NAME_MAP.get(code, code)
            direction = "↑" if ch["direction"] == "up" else "↓"
            print(
                f"  {name} ({code}): {ch['previous_rate']:.1%} → "
                f"{ch['current_rate']:.1%} ({direction}{abs(ch['short_sell_rate_change_pct']):.1f}%)"
            )

    # 總覽
    print(f"\n📈 總覽:")
    print(f"  監察股票: {len(stock_data)} 隻")
    print(f"  高警戒: {len(high_alerts)} 隻")
    print(f"  中警戒: {len(medium_alerts)} 隻")
    print(f"  異動: {len(changes)} 隻")

    # Top 5 沽空比率
    sorted_stocks = sorted(
        [(code, d) for code, d in stock_data.items()],
        key=lambda x: x[1]["short_sell_rate"],
        reverse=True,
    )
    print(f"\n🏆 沽空比率 Top 5:")
    for code, d in sorted_stocks[:5]:
        name = NAME_MAP.get(code, code)
        alert_emoji = {"HIGH": "🔴", "MEDIUM": "🟡", "NORMAL": "⚪"}.get(d.get("alert"), "")
        print(f"  {alert_emoji} {name}: {d['short_sell_rate_pct']:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="港股沽空數據收集器")
    parser.add_argument("--ticker", type=str, help="指定股票代碼 (例如 0700.HK)")
    parser.add_argument("--top", type=int, help="只顯示沽空比率最高嘅 N 隻")
    parser.add_argument("--quiet", action="store_true", help="唔打印摘要")
    args = parser.parse_args()

    # 決定要查邊啲股票
    if args.ticker:
        tickers = [args.ticker]
    else:
        tickers = TICKERS

    # 獲取數據
    stock_data = get_futu_snapshot(tickers)

    if not stock_data:
        print("❌ 冇獲取到數據。請確認 Futu OpenD 已啟動。")
        sys.exit(1)

    # 檢測異動（對比上次數據）
    date_str = datetime.now().strftime("%Y-%m-%d")
    prev_file = DATA_DIR / f"short_selling_{date_str}.json"
    changes = detect_changes(stock_data, prev_file if prev_file.exists() else None)

    # 轉成 signal format
    signal_data = short_selling_to_signal_format(stock_data, changes)

    # 儲存
    save_data(stock_data, changes, signal_data)

    # 打印摘要
    if not args.quiet:
        if args.top:
            sorted_stocks = sorted(
                stock_data.items(),
                key=lambda x: x[1]["short_sell_rate"],
                reverse=True,
            )[:args.top]
            stock_data_filtered = dict(sorted_stocks)
        else:
            stock_data_filtered = stock_data

        print_summary(stock_data_filtered, changes)

    return stock_data


if __name__ == "__main__":
    main()

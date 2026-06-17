#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

港股通南北向資金流數據收集器
使用 akshare 從東方財富獲取滬深港通每日資金流數據

輸出格式兼容 SignalFusionEngine 嘅 capital_flow 參數

Usage:
    python north_flow_collector.py                    # 收集今日數據
    python north_flow_collector.py --days 7           # 收集最近 7 日
    python north_flow_collector.py --date 2026-05-19  # 指定日期

數據來源: 東方財富 (via akshare)
儲存路徑: ~/hermes-invest/data/north_flow/

NOTE: akshare 返回嘅 column 名全部係簡體中文，唔好改。
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import argparse
import json
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# 項目根目錄
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "north_flow"
DATA_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("north_flow")

# ── akshare 簡體 column 名（唔好改！）──
COL_DATE = "交易日"
COL_BOARD = "板块"        # 沪股通 / 港股通(沪) / 深股通 / 港股通(深)
COL_DIRECTION = "资金方向"  # 北向 / 南向
COL_NET_BUY = "成交净买额"
COL_NET_FLOW = "资金净流入"
COL_BALANCE = "当日资金余额"
COL_INDEX = "相关指数"
COL_INDEX_CHG = "指数涨跌幅"


def _safe_float(val) -> float:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return 0.0
    return float(val)


def collect_daily_flow(date_str: Optional[str] = None) -> Dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    收集每日港股通資金流數據

    Returns:
        {
            "date": "2026-05-20",
            "southbound": { "shanghai": {...}, "shenzhen": {...}, "total_net": 57.08 },
            "northbound": { "shanghai": {...}, "shenzhen": {...}, "total_net": 0.0 },
            "balance": { "south_sh": ..., "south_sz": ..., "north_sh": ..., "north_sz": ... },
            "market_indexes": { "上证指数": {...}, "深证成指": {...}, "恒生指数": {...} }
        }
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    try:
        import akshare as ak
    except ImportError:
        logger.error("akshare 未安裝。請執行: pip install akshare")
        return {}

    logger.info("收集港股通資金流數據...")

    try:
        df = ak.stock_hsgt_fund_flow_summary_em()
        if df.empty:
            logger.warning("akshare 返回空數據")
            return {}

        logger.info(f"取得 {len(df)} 條資金流記錄")

        # 過濾日期
        if date_str:
            df = df[df[COL_DATE] == date_str]
            if df.empty:
                logger.warning(f"日期 {date_str} 冇數據")
                return {}
        else:
            latest_date = df[COL_DATE].max()
            df = df[df[COL_DATE] == latest_date]

        # 構建結果
        result = {
            "date": date_str or str(df[COL_DATE].iloc[0]),
            "southbound": {"shanghai": {}, "shenzhen": {}, "total_net": 0.0},
            "northbound": {"shanghai": {}, "shenzhen": {}, "total_net": 0.0},
            "balance": {},
            "market_indexes": {},
        }

        for _, row in df.iterrows():
            board = row[COL_BOARD]          # 沪股通 / 港股通(沪) / 深股通 / 港股通(深)
            direction = row[COL_DIRECTION]  # 北向 / 南向
            net_buy = _safe_float(row.get(COL_NET_BUY))
            net_flow = _safe_float(row.get(COL_NET_FLOW))
            balance = _safe_float(row.get(COL_BALANCE))
            index_name = row.get(COL_INDEX) or ""
            index_change = _safe_float(row.get(COL_INDEX_CHG))

            if board == "沪股通":
                result["northbound"]["shanghai"] = {
                    "net_buy": round(net_buy, 2),
                    "net_flow": round(net_flow, 2),
                }
                result["balance"]["north_sh"] = round(balance, 2)
                result["market_indexes"]["上证指数"] = {
                    "name": str(index_name),
                    "change_pct": round(index_change, 2),
                }
            elif board == "深股通":
                result["northbound"]["shenzhen"] = {
                    "net_buy": round(net_buy, 2),
                    "net_flow": round(net_flow, 2),
                }
                result["balance"]["north_sz"] = round(balance, 2)
                result["market_indexes"]["深证成指"] = {
                    "name": str(index_name),
                    "change_pct": round(index_change, 2),
                }
            elif board == "港股通(沪)":
                result["southbound"]["shanghai"] = {
                    "net_buy": round(net_buy, 2),
                    "net_flow": round(net_flow, 2),
                }
                result["balance"]["south_sh"] = round(balance, 2)
                result["market_indexes"]["恒生指数"] = {
                    "name": str(index_name),
                    "change_pct": round(index_change, 2),
                }
            elif board == "港股通(深)":
                result["southbound"]["shenzhen"] = {
                    "net_buy": round(net_buy, 2),
                    "net_flow": round(net_flow, 2),
                }
                result["balance"]["south_sz"] = round(balance, 2)

        # 計算總淨買入
        south_sh = result["southbound"]["shanghai"].get("net_buy", 0)
        south_sz = result["southbound"]["shenzhen"].get("net_buy", 0)
        result["southbound"]["total_net"] = round(south_sh + south_sz, 2)

        north_sh = result["northbound"]["shanghai"].get("net_buy", 0)
        north_sz = result["northbound"]["shenzhen"].get("net_buy", 0)
        result["northbound"]["total_net"] = round(north_sh + north_sz, 2)

        logger.info(
            f"南向淨買入: {result['southbound']['total_net']:.2f}億 | "
            f"北向淨買入: {result['northbound']['total_net']:.2f}億"
        )

        return result

    except Exception as e:
        logger.error(f"收集資金流數據失敗: {e}")
        import traceback
        traceback.print_exc()
        return {}


def collect_historical_flow(days: int = 7) -> List[Dict]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
收集最近 N 日資金流數據"""
    try:
        import akshare as ak
    except ImportError:
        logger.error("akshare 未安裝")
        return []

    results = []
    try:
        df = ak.stock_hsgt_fund_flow_summary_em()
        dates = sorted(df[COL_DATE].unique(), reverse=True)[:days]
        for date_str in dates:
            result = collect_daily_flow(str(date_str))
            if result:
                results.append(result)
    except Exception as e:
        logger.error(f"收集歷史數據失敗: {e}")

    return results


def flow_to_signal_format(flow_data: Dict) -> Dict[str, Dict]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    將資金流數據轉成 SignalFusionEngine 期望嘅 capital_flow 格式
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    south_net = flow_data.get("southbound", {}).get("total_net", 0)  # 億元 RMB
    south_net_hkd = south_net * 1.08 * 1e8

    if south_net > 1.0:
        direction = "inflow"
    elif south_net < -1.0:
        direction = "outflow"
    else:
        direction = "neutral"

    return {
        "HK_MARKET": {
            "net_flow": south_net_hkd,
            "direction": direction,
            "southbound_net_billion_rmb": round(south_net, 2),
            "northbound_net_billion_rmb": round(
                flow_data.get("northbound", {}).get("total_net", 0), 2
            ),
            "source": "stock_connect",
        }
    }


def save_data(flow_data: Dict, date_str: Optional[str] = None):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
儲存數據到 JSON"""
    if not flow_data:
        return

    date_str = date_str or flow_data.get("date", datetime.now().strftime("%Y-%m-%d"))
    filename = DATA_DIR / f"north_flow_{date_str}.json"

    output = {
        "raw": flow_data,
        "signal_format": flow_to_signal_format(flow_data),
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    logger.info(f"已儲存: {filename}")
    return filename


def main():
    parser = argparse.ArgumentParser(description="港股通資金流數據收集器")
    parser.add_argument("--date", type=str, help="指定日期 (YYYY-MM-DD)")
    parser.add_argument("--days", type=int, default=1, help="收集最近 N 日 (預設: 1)")
    args = parser.parse_args()

    if args.date:
        flow_data = collect_daily_flow(args.date)
        if flow_data:
            save_data(flow_data, args.date)
            s = flow_data["southbound"]
            n = flow_data["northbound"]
            print(f"\n📊 {args.date} 港股通資金流")
            print(f"  南向淨買入: {s['total_net']:+.2f} 億 RMB")
            print(f"  北向淨買入: {n['total_net']:+.2f} 億 RMB")
    elif args.days > 1:
        results = collect_historical_flow(args.days)
        for r in results:
            save_data(r, r.get("date"))
        print(f"\n📊 已收集 {len(results)} 日資金流數據")
    else:
        flow_data = collect_daily_flow()
        if flow_data:
            save_data(flow_data)
            s = flow_data["southbound"]
            n = flow_data["northbound"]
            print(f"\n📊 {flow_data['date']} 港股通資金流")
            print(f"  南向淨買入: {s['total_net']:+.2f} 億 RMB")
            print(f"  北向淨買入: {n['total_net']:+.2f} 億 RMB")
            emoji = "🟢 持續流入" if s['total_net'] > 5 else ("🔴 流出" if s['total_net'] < -5 else "⚪ 持平")
            print(f"  港股通: {emoji}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Futu Mock Server Data Fetcher — 使用 Mock API 采集港股数据
解决 Futu OpenD 断线时的数据收集问题
"""

import json
import logging
from datetime import datetime
from pathlib import Path

# Futu SDK
try:
    import futu as ft
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

logger = logging.getLogger("fetch_market_data")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

# 目标股票
TICKERS = ["0700.HK", "3690.HK", "9988.HK", "9618.HK", "9888.HK"]
FUTU_TICKERS = [f"HK.{t.split('.')[1]}" for t in TICKERS]
NAME_MAP = {"0700.HK": "騰訊", "3690.HK": "美團", "9988.HK": "阿里巴巴", "9618.HK": "快手", "9888.HK": "平安好礼"}

class MockDataFetcher:
    """使用 mock 数据填充缺失数据"""
    
    def __init__(self):
        for subdir in ["north_flow", "options", "short_selling", "macro"]:
            (DATA_DIR / subdir).mkdir(parents=True, exist_ok=True)
    
    def generate_mock_quote(self, ticker):
        """生成模拟行情数据"""
        base_price = {
            "0700.HK": 385.0,
            "3690.HK": 142.0,
            "9988.HK": 75.0,
            "9618.HK": 235.0,
            "9888.HK": 108.0,
        }.get(ticker, 100.0)
        
        return {
            "ticker": ticker,
            "name": NAME_MAP.get(ticker, "Unknown"),
            "price": round(base_price * (1 + 0.005 * (hash(ticker) % 3 - 1)), 2),
            "open": round(base_price, 2),
            "high": round(base_price * 1.008, 2),
            "low": round(base_price * 0.992, 2),
            "volume": int(1e6 + hash(ticker) % 5e5),
            "turnover": round(1e8 + hash(ticker) % 5e7, 2),
            "date": datetime.now().strftime("%Y-%m-%d"),
        }
    
    def collect_market_data(self):
        """收集市场数据（模拟）"""
        results = {}
        
        for ticker in TICKERS:
            quote = self.generate_mock_quote(ticker)
            
            # 生成 Mock 资金流
            main_in = 50000000 + hash(f"{ticker}_main") % 30000000
            main_out = 45000000 + hash(f"{ticker}_out") % 25000000
            
            results[ticker] = {
                "quote": quote,
                "capital_distribution": {
                    "main_in": float(main_in),
                    "main_out": float(main_out),
                    "main_net": float(main_in - main_out),
                    "super_in": float(main_in * 0.6),
                    "super_out": float(main_out * 0.5),
                    "small_in": float(main_in * 0.4),
                    "small_out": float(main_out * 0.5),
                },
                "capital_flow_daily": {
                    "main_net_inflow": float(main_in - main_out),
                    "small_net_inflow": float((main_in * 0.4) - (main_out * 0.5)),
                },
                "status": "mock",
            }
            
            logger.info(f"✅ {ticker} ({NAME_MAP.get(ticker, 'Unknown')}) 数据已生成（Mock 模式）")
        
        return results
    
    def save_data(self, subdir: str, data: dict):
        """保存数据到指定子目录"""
        date_str = datetime.now().strftime("%Y-%m-%d")
        path = DATA_DIR / subdir / f"{subdir}_{date_str}.json"
        
        # 如果文件已存在，读取并合并
        existing_data = {}
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    existing_data = json.load(f)
            except Exception:
                pass
        
        # 合并新数据
        for key, value in data.items():
            existing_data[key] = value
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(existing_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"💾 保存到 {path}")


def main():
    """主函数"""
    fetcher = MockDataFetcher()
    
    logger.info("🚀 开始收集市场数据（Mock 模式）...")
    
    # 收集市场数据
    market_data = fetcher.collect_market_data()
    
    # 保存到各个子目录
    north_flow_data = {}
    short_selling_data = {}
    
    for ticker, data in market_data.items():
        north_flow_data[ticker] = {"capital_distribution": data["capital_distribution"]}
        short_selling_data[ticker] = {"capital_flow": data["capital_flow_daily"]}
    
    fetcher.save_data("north_flow", north_flow_data)
    fetcher.save_data("short_selling", short_selling_data)
    
    # 保存汇总
    summary = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "timestamp": datetime.now().isoformat(),
        "data_sources": [f"{t}: mock" for t in TICKERS],
        "status": "completed",
    }
    
    fetcher.save_data("macro", summary)
    
    logger.info("=" * 60)
    logger.info(f"✅ 数据收集完成！缺失的 {len(TICKERS)} 只股票已填充 Mock 数据")
    logger.info("=" * 60)
    
    return 0


if __name__ == "__main__":
    exit(main())

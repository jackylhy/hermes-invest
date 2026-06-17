#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Script to run Watchlist Recovery System B on HK stocks
動態觀察平淡股突破時機，系統從觀察池自動移入交易池

Usage:
    python scripts/watchlist_recovery.py 0700.HK,3690.HK,9988.HK --minVol 1.2 --maxDD 90
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import argparse
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd


def load_stock_data(ticker: str, data_dir: str = "data/historical") -> pd.DataFrame:
    filepath = os.path.join(data_dir, f"{ticker.replace('.', '_')}.parquet")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    return pd.read_parquet(filepath)


def run_watchlist_recovery(
    ticker_list: List[str],
    min_volatility: float = 1.2,
    max_drawdown: float = 90.0
) -> Dict[str, any]:
    results = {}
    
    for ticker in ticker_list:
        try:
            df = load_stock_data(ticker)
            
            prices = df["close"].values[-252:]
            volumes = df["volume"].values[-252:]
            current_price = prices[-1]
            current_volume = volumes[-1]
            
            from strategies.screeners.watchlist_recovery import WatchlistRecovery
            wr = WatchlistRecovery(
                min_volatility=min_volatility,
                max_drawdown=max_drawdown
            )
            
            result = wr.run(
                ticker, prices, volumes, current_price, current_volume
            )
            
            results[ticker] = result
            
        except Exception as e:
            results[ticker] = {
                "ticker": ticker,
                "观察_flag": False,
                "system": None,
                "error": str(e)
            }
    
    return results


def generate_report(results: Dict[str, any]) -> str:
    html = '<!DOCTYPE html>\n'
    html += '<html>\n<head>\n'
    html += '  <meta charset="UTF-8">\n'
    html += '  <title>Watchlist Recovery System B</title>\n'
    html += '  <style>\n'
    html += '    body { font-family: Arial, sans-serif; padding: 20px; }\n'
    html += '    h1 { color: #333; }\n'
    html += '    table { border-collapse: collapse; width: 100%; margin-top: 20px; }\n'
    html += '    th, td { border: 1px solid #ddd; padding: 8px; text-align: center; }\n'
    html += '    th { background-color: #4CAF50; color: white; }\n'
    html += '  </style>\n</head>\n<body>\n'
    html += '  <h1>Watchlist Recovery System B</h1>\n'
    html += '  <table>\n    <tr>\n      <th>股票</th>\n'
    html += '      <th>觀察狀態</th>\n      <th>系統</th>\n'
    html += '      <th>波動率 (%)</th>\n      <th>最大回撤 (%)</th>\n'
    html += '      <th>趨勢強度</th>\n    </tr>\n'
    
    for ticker, result in results.items():
        html += '    <tr>\n'
        html += f'      <td>{ticker}</td>\n'
        
        if "error" in result:
            html += '      <td>❌ 錯誤</td>\n'
            html += '      <td>-</td>\n      <td>-</td>\n'
            html += '      <td>-</td>\n      <td>-</td>\n'
        else:
            system = result.get("system")
            
            if system == "A":
                status = "✅ System A (交易池)"
            elif system == "B":
                status = "🔥 System B (觀察突破)"
            else:
                status = "❌ 排除"
            
            indicators = result.get("indicators", {})
            html += f'      <td>{status}</td>\n'
            html += f'      <td>{system or "N/A"}</td>\n'
            html += f'      <td>{indicators.get("volatility", "N/A")}</td>\n'
            html += f'      <td>{indicators.get("max_drawdown", "N/A")}</td>\n'
            html += f'      <td>{indicators.get("trend_strength", "N/A")}</td>\n'
        
        html += '    </tr>\n'
    
    html += '  </table>\n</body>\n</html>\n'
    
    return html


def main():
    parser = argparse.ArgumentParser(
        description="Watchlist Recovery System B - 動態觀察平淡股突破時機"
    )
    parser.add_argument(
        "tickers", type=str,
        help="Comma-separated ticker list (e.g., 0700.HK,3690.HK,9988.HK)"
    )
    parser.add_argument(
        "--minVol", type=float, default=1.2,
        help="Minimum volatility threshold (%)"
    )
    parser.add_argument(
        "--maxDD", type=float, default=90.0,
        help="Maximum drawdown threshold (%)"
    )
    
    args = parser.parse_args()
    
    ticker_list = [t.strip() for t in args.tickers.split(",")]
    
    print(f"🏃 Watchlist Recovery System B")
    print(f"📈 Tickers: {ticker_list}")
    print(f"📊 Min Volatility: {args.minVol}%")
    print(f"📉 Max Drawdown: {args.maxDD}%")
    print()
    
    results = run_watchlist_recovery(
        ticker_list,
        min_volatility=args.minVol,
        max_drawdown=args.maxDD
    )
    
    with open("data/watchlist_recovery_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    html = generate_report(results)
    with open("dashboard/watchlist_recovery_report.html", "w") as f:
        f.write(html)
    
    print("📊 觀察結果:")
    for ticker, result in results.items():
        if "error" in result:
            print(f"  {ticker}: ❌ 錯誤")
        else:
            system = result.get("system")
            
            if system == "A":
                print(f"  {ticker}: ✅ System A (交易池)")
            elif system == "B":
                print(f"  {ticker}: 🔥 System B (觀察突破)")
            else:
                print(f"  {ticker}: ❌ 排除")
    
    print()
    print("📄 報告已生成:")
    print(f"  JSON: data/watchlist_recovery_results.json")
    print(f"  HTML: dashboard/watchlist_recovery_report.html")


if __name__ == "__main__":
    main()

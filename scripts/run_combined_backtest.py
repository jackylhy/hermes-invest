#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Combined System A + System B Watchlist Recovery Backtest Runner
動態觀察平淡股突破時機，系統從觀察池自動移入交易池

Usage:
    python scripts/run_combined_backtest.py 0700.HK,3690.HK,9988.HK

Output:
    System A vs System B vs Combined 對比報告
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import argparse
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd


def load_stock_data(ticker: str, data_dir: str = "data/historical") -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
從 Parquet 文件加載股票數據"""
    filepath = os.path.join(data_dir, f"{ticker.replace('.', '_')}.parquet")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    return pd.read_parquet(filepath)


def run_backtest(
    ticker_list: List[str],
    initial_capital: float = 100000
) -> Dict[str, any]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
運行 Combined System A + System B 回測"""
    
    results = {}
    
    # 初始化回測器（支援多路徑）
    import sys
    sys.path.insert(0, '/Users/jackyleung/hermes-invest')
    from core.backtester_combined import CombinedBacktester
    backtester = CombinedBacktester(
        initial_capital=initial_capital,
        # System A 參數
        a_min_volatility=1.2,     # 波動率 > 1.2%
        a_max_drawdown=20.0,      # 最大回撤 < 20%
        a_min_trend_strength=0.3, # 趨勢強度 > 0.3
        # System B 參數
        b_min_volatility=1.2,     # 波動率 > 1.2%
        b_max_drawdown=90.0,      # 最大回撤 < 90%
        b_min_trend_strength=-0.1,# 趨勢強度 > -0.1
        b_breakout_period=20,     # 突破觀察期 20 日
        b_breakout_multiplier=1.5,# 波動率放大 1.5 倍
        b_volume_multiplier=2.0,  # 成交量放大 2 倍
    )
    
    prices_dict = {}
    volumes_dict = {}
    
    for ticker in ticker_list:
        try:
            df = load_stock_data(ticker)
            
            prices = df["close"].values[-252:]
            volumes = df["volume"].values[-252:]
            
            prices_dict[ticker] = prices
            volumes_dict[ticker] = volumes
            
        except Exception as e:
            results[ticker] = {
                "ticker": ticker,
                "error": str(e)
            }
    
    # 運行回測
    results = backtester.run_multiple_stocks(
        ticker_list, prices_dict, volumes_dict
    )
    
    return results


def generate_report(results: Dict[str, any]) -> str:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
生成 HTML 報告"""
    
    html = '<!DOCTYPE html>\n'
    html += '<html>\n<head>\n'
    html += '  <meta charset="UTF-8">\n'
    html += '  <title>Combined System A + B Backtest Report</title>\n'
    html += '  <style>\n'
    html += '    body { font-family: Arial, sans-serif; padding: 20px; }\n'
    html += '    h1 { color: #333; }\n'
    html += '    table { border-collapse: collapse; width: 100%; margin-top: 20px; }\n'
    html += '    th, td { border: 1px solid #ddd; padding: 8px; text-align: center; }\n'
    html += '    th { background-color: #4CAF50; color: white; }\n'
    html += '  </style>\n</head>\n<body>\n'
    html += '  <h1>Combined System A + B Backtest Report</h1>\n'
    html += '  <table>\n    <tr>\n      <th>股票</th>\n'
    html += '      <th>系統</th>\n      <th>交易次數</th>\n'
    html += '      <th>勝率 (%)</th>\n      <th>夏普比率</th>\n'
    html += '      <th>最大回撤 (%)</th>\n      <th>最終回報 (%)</th>\n    </tr>\n'
    
    for ticker, result in results.items():
        html += '    <tr>\n'
        
        if "error" in result:
            html += f'      <td>{ticker}</td>\n'
            html += '      <td>❌ 錯誤</td>\n'
            html += '      <td>-</td>\n      <td>-</td>\n'
            html += '      <td>-</td>\n      <td>-</td>\n'
            html += '      <td>-</td>\n    </tr>\n'
        else:
            html += f'      <td>{ticker}</td>\n'
            
            # System A
            html += '    <tr>\n'
            html += f'      <td>{ticker}</td>\n'
            html += '      <td>✅ System A</td>\n'
            
            # System B
            html += '    <tr>\n'
            html += f'      <td>{ticker}</td>\n'
            html += '      <td>🔥 System B</td>\n'
            
            # Combined
            html += '    <tr>\n'
            html += f'      <td>{ticker}</td>\n'
            html += '      <td>⚔️ Combined</td>\n'
        
        html += '    </tr>\n'
    
    html += '  </table>\n</body>\n</html>\n'
    
    return html


def main():
    parser = argparse.ArgumentParser(
        description="Combined System A + B Backtest - 動態觀察平淡股突破時機"
    )
    parser.add_argument(
        "tickers", type=str,
        help="Comma-separated ticker list (e.g., 0700.HK,3690.HK,9988.HK)"
    )
    parser.add_argument(
        "--capital", type=float, default=100000,
        help="Initial capital (default: 100000)"
    )
    
    args = parser.parse_args()
    
    ticker_list = [t.strip() for t in args.tickers.split(",")]
    
    print(f"⚔️ Combined System A + B Backtest")
    print(f"📈 Tickers: {ticker_list}")
    print(f"💰 Initial Capital: HKD {args.capital}")
    print()
    
    results = run_backtest(
        ticker_list,
        initial_capital=args.capital
    )
    
    # 保存 JSON
    with open("data/combined_backtest_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 生成 HTML 報告
    html = generate_report(results)
    with open("dashboard/combined_backtest_report.html", "w") as f:
        f.write(html)
    
    print("📊 回測結果:")
    for ticker, result in results.items():
        if "error" in result:
            print(f"  {ticker}: ❌ 錯誤")
        else:
            print(f"  {ticker}: ✅ System A + B 回測完成")
    
    print()
    print("📄 報告已生成:")
    print(f"  JSON: data/combined_backtest_results.json")
    print(f"  HTML: dashboard/combined_backtest_report.html")


if __name__ == "__main__":
    main()

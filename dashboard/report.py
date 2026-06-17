#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dashboard HTML Report Generator
正股 + 期權雙策略回測報告生成器

Usage:
    python dashboard/report.py
"""

import json
from datetime import datetime
from typing import Dict


def generate_backtest_report(results: Dict) -> str:
    """生成 HTML 回測報告（正股 + 期權）

    Args:
        results: Backtest results Dict

    Returns:
        HTML string
    """
    html = '<!DOCTYPE html>\n'
    html += '<html>\n<head>\n'
    html += '  <meta charset="UTF-8">\n'
    html += '  <title>正股 + 期權雙策略 Backtest Report</title>\n'
    html += '  <style>\n'
    html += '    body { font-family: Arial, sans-serif; padding: 20px; }\n'
    html += '    h1 { color: #333; }\n'
    html += '    table { border-collapse: collapse; width: 100%; margin-top: 20px; }\n'
    html += '    th, td { border: 1px solid #ddd; padding: 8px; text-align: center; }\n'
    html += '    th { background-color: #4CAF50; color: white; }\n'
    html += '  </style>\n</head>\n<body>\n'
    html += '  <h1>正股 + 期權雙策略 Backtest Report</h1>\n'
    html += f'  <p>Generated at: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>\n'
    html += '  <table>\n'
    html += '    <tr>\n'
    html += '      <th>股票</th>\n'
    html += '      <th>正股收益 (%)</th>\n'
    html += '      <th>期權收益 (%)</th>\n'
    html += '      <th>Combined收益 (%)</th>\n'
    html += '      <th>夏普比率</th>\n'
    html += '      <th>最大回撤 (%)</th>\n'
    html += '    </tr>\n'

    for ticker, data in results.items():
        if "error" not in data:
            html += '    <tr>\n'
            html += f'      <td>{ticker}</td>\n'
            html += f'      <td>{data.get("stock_return", 0.0):.2f}%</td>\n'
            html += f'      <td>{data.get("option_return", 0.0):.2f}%</td>\n'
            html += f'      <td>{data.get("combined_return", 0.0):.2f}%</td>\n'
            html += f'      <td>{data.get("sharpe_ratio", 0.0):.2f}</td>\n'
            html += f'      <td>{data.get("max_drawdown", 0.0):.2f}%</td>\n'
            html += '    </tr>\n'

    html += '  </table>\n</body>\n</html>\n'

    return html


if __name__ == "__main__":
    print("⚔️正股 + 期權雙策略 Dashboard Report Generator")
    print()

    # Mock results
    mock_results = {
        "0700.HK": {
            "stock_return": 12.34,
            "option_return": 8.76,
            "combined_return": 15.23,
            "sharpe_ratio": 0.89,
            "max_drawdown": -3.45
        },
        "3690.HK": {
            "stock_return": -2.15,
            "option_return": 4.32,
            "combined_return": -0.87,
            "sharpe_ratio": 0.23,
            "max_drawdown": -1.23
        },
        "9988.HK": {
            "stock_return": 7.65,
            "option_return": 3.21,
            "combined_return": 9.87,
            "sharpe_ratio": 0.65,
            "max_drawdown": -2.34
        }
    }

    # Generate HTML report
    html = generate_backtest_report(mock_results)

    # Save to file
    with open("dashboard/backtest_report.html", "w") as f:
        f.write(html)

    print("📄 HTML Report saved to dashboard/backtest_report.html")
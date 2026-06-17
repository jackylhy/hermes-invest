"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Hermes Invest: 崩潰復盤模板
用法: python crash_report.py --date 2026-05-16 --loss 1.5
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

import argparse
import json
from datetime import datetime
from pathlib import Path

REPORT_DIR = Path("reports/crash")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def generate_crash_report(date: str, loss_pct: float):
    report = {
        "crash_date": date,
        "max_loss_pct": loss_pct,
        "market_status": {
            "volatility": "待填寫 (VIX/恒指波幅)",
            "liquidity": "待填寫 (港股通淨流入/流出)",
            "us_yield_change_bps": "待填寫"
        },
        "self_checklist": [
            "是否忽略流動性風險？(成交量 < 100萬股？)",
            "是否單一標的持倉過重？(>5%?)",
            "是否遇上港股通標的調整？",
            "期權買賣差價是否異常擴大？"
        ],
        "action_plan": "若虧損 > 1%，次日自動降倉至 50%",
        "generated_at": datetime.now().isoformat()
    }
    
    file_path = REPORT_DIR / f"crash_{date}.json"
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 崩潰報告已生成: {file_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True, help="崩潰日期 YYYY-MM-DD")
    parser.add_argument("--loss", type=float, required=True, help="虧損百分比")
    args = parser.parse_args()
    generate_crash_report(args.date, args.loss)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Self-Driver Lite — 簡化版自主決策引擎 (No Heavy Analysis)
=========================================================
快速版本：跳過 RegimeDetector 初始化，直接用輕量分析

Usage:
  python scripts/self_driver_lite.py --dry-run
  python scripts/self_driver_lite.py --interval 300

Author: Alma (Hermes Butler)
Version: 1.0
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import sys, os, json, argparse, time, numpy as np
from datetime import datetime
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Load data (simple) ──
def load_data():
    import pandas as pd
    DATA_DIR = PROJECT_ROOT / "data" / "yahoo"
    
    dfs = {}
    for tk in ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]:
        try:
            file_path = DATA_DIR / f"{tk.replace('.', '_')}_2022_2025.parquet"
            dfs[tk] = pd.read_parquet(file_path)
        except Exception as e:
            print(f"⚠️ Error loading {tk}: {e}")
    
    if not dfs:
        raise RuntimeError("No data loaded")
    
    # Build market index (simple equal-weight)
    ref = dfs["0700.HK"]
    dates = ref["Date"].values
    prices = []
    
    for dt in dates:
        valid_prices = []
        for tk in dfs.keys():
            row = dfs[tk][dfs[tk]["Date"] == dt]
            if not row.empty:
                p = float(row.iloc[0]["Close"])
                if p > 0:
                    valid_prices.append(p)
        
        prices.append(sum(valid_prices) / len(valid_prices) if valid_prices else float('nan'))
    
    import numpy as np
    prices = np.array(prices)
    ma50_arr = pd.Series(prices).rolling(50).mean().values
    ma200_arr = pd.Series(prices).rolling(200).mean().values

    idx_df = {"Date": dates, "Close": prices, "MA50": ma50_arr, "MA200": ma200_arr}
    
    return dfs, idx_df

# ── Light regime detection ──
def detect_light_regime(idx_df):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Light regime detection without RegimeDetector."""
    n = len(idx_df["Close"])
    
    if n < 200:
        return "RANGE_BOUND"
    
    price = float(idx_df["Close"][-1])
    ma50 = float(idx_df["MA50"][-1]) if not np.isnan(idx_df["MA50"][-1]) else price
    ma200 = float(idx_df["MA200"][-1]) if not np.isnan(idx_df["MA200"][-1]) else price
    
    above_200 = price > ma200
    ma50_above_200 = ma50 > ma200
    
    if above_200 and ma50_above_200:
        return "BULL_TRENDING"
    elif above_200 and not ma50_above_200:
        return "BULL_VOLATILE"
    elif not above_200 and ma50_above_200:
        return "BEAR_VOLATILE"
    else:
        return "BEAR_TRENDING"

# ── Main logic ──
class SelfDriverLite:
    def __init__(self):
        self.dfs, self.idx_df = load_data()
        self.last_cycle = None
        
    def run_cycle(self):
        # Load live data
        try:
            with open(PROJECT_ROOT / "data" / "futu" / "live_prices.json", 'r') as f:
                live = json.load(f)
        except FileNotFoundError:
            live = {"sentiment_bias": 0.5, "quotes": []}
        
        # Load news
        try:
            status_dir = PROJECT_ROOT / "data" / "futu" / "news"
            files = sorted(status_dir.glob("status_*.json"))
            news = json.load(open(files[-1], 'r')) if files else {"sentiment_bias": 0.5}
        except Exception as e:
            news = {"sentiment_bias": 0.5}
        
        # Detect regime
        current_regime = detect_light_regime(self.idx_df)
        
        # Compute decision
        news_bias = news.get("sentiment_bias", 0.5)
        
        # Decision table
        if current_regime == "BULL_TRENDING":
            recommendation = f"INCREASE: Bull Trending + News bias {news_bias:+.2f}"
        elif current_regime == "BEAR_TRENDING":
            recommendation = f"HOLD: Bear Trending (avoid new positions)"
        elif current_regime == "BULL_VOLATILE":
            recommendation = f"NEUTRAL: Bull Volatile (caution)"
        else:
            recommendation = f"REDUCE: Bear Volatile + News bias {news_bias:+.2f}"
        
        print(f"\n{'='*60}")
        print(f"🤖 Self-Driver Lite: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"{'='*60}")
        print(f"\n📊 Current Regime: {current_regime}")
        print(f"📚 News Sentiment Bias: {news_bias:+.2f}")
        print(f"\n💡 Final Recommendation: {recommendation}")
        print(f"✅ Cycle Complete")

# ── CLI ──
def main():
    parser = argparse.ArgumentParser(description="Self-Driver Lite — Fast autonomous engine")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--interval", type=int, default=300)
    
    args = parser.parse_args()
    
    engine = SelfDriverLite()
    
    if args.interval > 0 and not args.dry_run:
        try:
            while True:
                engine.run_cycle()
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\\n🛑 Stopped")
    else:
        engine.run_cycle()

if __name__ == "__main__":
    main()

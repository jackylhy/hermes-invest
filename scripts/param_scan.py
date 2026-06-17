#!/usr/bin/env python3
"""
Donchian 參數掃描 — grid search 找出最佳組合

掃描 lookback, exit_lookback, atr_stop 三個維度，
用綜合得分 (Sharpe * 0.4 + 年化回報 * 0.3 - 回撤 * 0.2 + 勝率 * 0.1) 評估。
"""

import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import _run_donchian_backtest

# ── 配置 ──

TICKERS = {
    "0700.HK": {"label": "騰訊", "file": "0700_HK.parquet"},
    "3690.HK": {"label": "美團", "file": "3690_HK.parquet"},
    "9988.HK": {"label": "阿里巴巴", "file": "9988_HK.parquet"},
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "historical"

# 掃描範圍
LOOKBACK_RANGE = [10, 15, 20, 25, 30, 35, 40, 45, 50]
EXIT_RANGE = [5, 10, 15, 20, 25]
ATR_RANGE = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

# 現有 config 參數（對比 baseline）
BASELINE = {
    "0700.HK": {"lookback": 45, "exit_lookback": 10, "atr_stop": 2.0},
    "3690.HK": {"lookback": 20, "exit_lookback": 10, "atr_stop": 2.0},
    "9988.HK": {"lookback": 39, "exit_lookback": 11, "atr_stop": 2.8},
}


def load_ticker_data(ticker: str) -> pd.DataFrame:
    """載入單一 ticker 數據"""
    info = TICKERS[ticker]
    path = DATA_DIR / info["file"]
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    # 標準化 column 名
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("close", "open", "high", "low", "volume", "date"):
            col_map[c] = cl
    df = df.rename(columns=col_map)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    return df


def score_result(result: Dict) -> float:
    """綜合得分 — 越高越好"""
    s = result["sharpe"]
    r = result["annual_return_pct"]
    dd = result["max_dd_pct"]
    wr = result["win_rate_pct"]
    # Sharpe 主導 (0.4), 年化回報 (0.3), 回撤懲罰 (0.2), 勝率 (0.1)
    # normalise: Sharpe capped at 3, return capped at 60%, dd capped at 40%
    s_norm = min(s, 3.0) / 3.0
    r_norm = min(r, 60.0) / 60.0
    dd_penalty = min(dd, 40.0) / 40.0
    wr_norm = wr / 100.0
    return s_norm * 0.4 + r_norm * 0.3 - dd_penalty * 0.2 + wr_norm * 0.1


def scan_ticker(df: pd.DataFrame, ticker: str, label: str) -> List[Dict]:
    """對一個 ticker 做全參數掃描"""
    results = []

    total = len(LOOKBACK_RANGE) * len(EXIT_RANGE) * len(ATR_RANGE)
    count = 0

    for lookback, exit_lk, atr_stop in itertools.product(LOOKBACK_RANGE, EXIT_RANGE, ATR_RANGE):
        # 跳過不合理組合
        if exit_lk >= lookback:
            continue

        try:
            r = _run_donchian_backtest(
                df, lookback=lookback, exit_lookback=exit_lk, atr_stop=atr_stop,
            )
        except Exception as e:
            continue

        score = score_result(r)
        results.append({
            "ticker": ticker,
            "label": label,
            "lookback": lookback,
            "exit": exit_lk,
            "atr_stop": atr_stop,
            "total_return_pct": r["total_return_pct"],
            "annual_return_pct": r["annual_return_pct"],
            "sharpe": r["sharpe"],
            "max_dd_pct": r["max_dd_pct"],
            "n_trades": r["n_trades"],
            "win_rate_pct": r["win_rate_pct"],
            "final_equity": r["final_equity"],
            "score": round(score, 4),
        })
        count += 1

    # 排序 — 最高 score 排第一
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def main():
    print("=" * 70)
    print("Donchian 參數 Grid Search")
    print("=" * 70)

    all_results = {}
    all_baselines = {}

    for ticker in TICKERS:
        df = load_ticker_data(ticker)
        if df is None:
            print(f"\n⚠️ {ticker} ({TICKERS[ticker]['label']}): 數據文件不存在，跳過")
            continue

        print(f"\n📊 {ticker} ({TICKERS[ticker]['label']}) — {len(df)} 行數據")
        print(f"   日期範圍: {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}")
        print()

        # Baseline
        bl = BASELINE.get(ticker, {"lookback": 20, "exit_lookback": 10, "atr_stop": 2.0})
        baseline_result = _run_donchian_backtest(df, **bl)
        all_baselines[ticker] = baseline_result

        # Grid scan
        scan_results = scan_ticker(df, ticker, TICKERS[ticker]["label"])
        all_results[ticker] = scan_results

        # Top 5
        print(f"  Top 5 最佳參數組合:")
        print(f"  {'排名':<4} {'lookback':<9} {'exit':<5} {'ATR stop':<9} {'回報%':<9} {'年化%':<9} {'Sharpe':<8} {'回撤%':<8} {'交易':<5} {'勝率%':<7} {'得分':<7}")
        print(f"  {'-'*75}")
        for i, r in enumerate(scan_results[:5]):
            print(f"  {i+1:<4} {r['lookback']:<9} {r['exit']:<5} {r['atr_stop']:<9.1f} {r['total_return_pct']:<+9.2f} {r['annual_return_pct']:<+9.2f} {r['sharpe']:<8.3f} {r['max_dd_pct']:<8.2f} {r['n_trades']:<5} {r['win_rate_pct']:<7.1f} {r['score']:<7.4f}")

        # Baseline comparison
        bl_score = score_result(baseline_result)
        print(f"\n  Baseline (config 當前參數):")
        print(f"    lookback={bl['lookback']}, exit={bl['exit_lookback']}, atr_stop={bl['atr_stop']}")
        print(f"    回報={baseline_result['total_return_pct']:+.2f}%, 年化={baseline_result['annual_return_pct']:+.2f}%, Sharpe={baseline_result['sharpe']:.3f}, 回撤={baseline_result['max_dd_pct']:.2f}%, 得分={bl_score:.4f}")

        best = scan_results[0]
        improvement = (best["score"] - bl_score) / abs(bl_score) * 100 if bl_score != 0 else float("inf")
        print(f"  → Top 1 改善: {improvement:+.1f}%")

    # ── 跨 ticker 綜合建議 ──
    print("\n" + "=" * 70)
    print("📋 綜合分析與建議")
    print("=" * 70)

    for ticker in all_results:
        top3 = all_results[ticker][:3]
        best = top3[0]
        bl = BASELINE.get(ticker, {"lookback": 20, "exit_lookback": 10, "atr_stop": 2.0})
        bl_r = all_baselines[ticker]
        bl_score = score_result(bl_r)
        print(f"\n  {ticker} ({TICKERS[ticker]['label']}):")
        print(f"    當前:  L={bl['lookback']} E={bl['exit_lookback']} A={bl['atr_stop']} → Sharpe={bl_r['sharpe']:.3f} 回報={bl_r['total_return_pct']:+.2f}%")
        print(f"    最佳:  L={best['lookback']} E={best['exit']} A={best['atr_stop']} → Sharpe={best['sharpe']:.3f} 回報={best['total_return_pct']:+.2f}% 回撤={best['max_dd_pct']:.2f}%")

    # ── 風險層配合建議 ──
    print("\n" + "=" * 70)
    print("🔒 風險層配合分析")
    print("=" * 70)

    # 收集所有 ticks 的 top 參數，分析風險指標
    risk_summary = []
    for ticker in all_results:
        best = all_results[ticker][0]
        risk_summary.append({
            "ticker": ticker,
            "label": TICKERS[ticker]["label"],
            "best_sharpe": best["sharpe"],
            "best_max_dd": best["max_dd_pct"],
            "best_n_trades": best["n_trades"],
            "best_atr_stop": best["atr_stop"],
        })

    print(f"\n  {'Ticker':<12} {'最佳 Sharpe':<12} {'對應回撤%':<12} {'交易次數':<10} {'建議 ATR Stop':<15}")
    print(f"  {'-'*55}")
    for rs in risk_summary:
        print(f"  {rs['ticker']:<12} {rs['best_sharpe']:<12.3f} {rs['best_max_dd']:<12.2f} {rs['best_n_trades']:<10} {rs['best_atr_stop']:<15.1f}")

    # Avg atr_stop across best results
    avg_atr = np.mean([rs["best_atr_stop"] for rs in risk_summary])
    print(f"\n  => 風險層建議: RiskGuard atr_stop_multiple ≈ {avg_atr:.1f}（基於回測最佳參數中位數）")


if __name__ == "__main__":
    main()

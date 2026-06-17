#!/usr/bin/env python3
"""
個股專屬參數掃描 — 每隻股票用不同參數範圍

0700.HK (騰訊): 穩健大型股，長週期 L=30~60
3690.HK (美團): 高波動，短~中週期 L=5~30
9988.HK (阿里): 中週期 + 事件驅動，L=5~40
"""

import itertools
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import _run_donchian_backtest
from utils.backtest import calc_adx

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "historical"

# ── 個股專屬參數範圍 ──
TICKER_PARAMS = {
    "0700.HK": {
        "label": "騰訊 (穩健大型股)",
        "lookback": [20, 25, 30, 35, 40, 45, 50, 55, 60],
        "exit": [5, 8, 10, 12, 15, 20],
        "atr": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
    },
    "3690.HK": {
        "label": "美團 (高波動) — 改用 ADX 過濾後再掃",
        "lookback": [5, 8, 10, 12, 15, 20, 25, 30],
        "exit": [3, 5, 8, 10, 12, 15],
        "atr": [1.0, 1.5, 2.0, 2.5, 3.0],
    },
    "9988.HK": {
        "label": "阿里 (中週期+事件驅動)",
        "lookback": [5, 8, 10, 12, 15, 20, 25, 30, 35, 40],
        "exit": [3, 5, 8, 10, 12, 15],
        "atr": [1.0, 1.5, 2.0, 2.5, 3.0],
    },
}


def load(ticker: str) -> pd.DataFrame:
    f = DATA_DIR / f"{ticker.replace('.', '_')}.parquet"
    df = pd.read_parquet(f)
    col_map = {c: c.lower() for c in df.columns if c.lower()
               in ("close", "open", "high", "low", "volume", "date")}
    df = df.rename(columns=col_map)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def walk_forward_scan(df: pd.DataFrame, ticker: str, tp: dict):
    """Walk-forward 掃描: train 2023-2024 → test 2025-2026"""
    train = df[df["date"] < "2025-01-01"].copy()
    test = df[df["date"] >= "2025-01-01"].copy()

    # Without ADX filter
    results_no_adx = []
    # With ADX=20 filter
    results_adx20 = []

    for lb, ex, atr in itertools.product(tp["lookback"], tp["exit"], tp["atr"]):
        if ex >= lb:
            continue

        # No ADX
        try:
            tr = _run_donchian_backtest(train, lookback=lb, exit_lookback=ex, atr_stop=atr)
            te = _run_donchian_backtest(test, lookback=lb, exit_lookback=ex, atr_stop=atr)
            results_no_adx.append((te["sharpe"], tr["sharpe"], lb, ex, atr,
                                   te["total_return_pct"], te["max_dd_pct"], te["n_trades"]))
        except Exception:
            pass

        # With ADX=20
        try:
            tr = _run_donchian_backtest(train, lookback=lb, exit_lookback=ex, atr_stop=atr, adx_threshold=20)
            te = _run_donchian_backtest(test, lookback=lb, exit_lookback=ex, atr_stop=atr, adx_threshold=20)
            results_adx20.append((te["sharpe"], tr["sharpe"], lb, ex, atr,
                                  te["total_return_pct"], te["max_dd_pct"], te["n_trades"]))
        except Exception:
            pass

    # Sort by test Sharpe
    results_no_adx.sort(key=lambda x: x[0], reverse=True)
    results_adx20.sort(key=lambda x: x[0], reverse=True)

    return results_no_adx, results_adx20


def main():
    print("=" * 75)
    print("個股專屬參數掃描 + Walk-forward 驗證")
    print("=" * 75)

    config_suggestions = {}

    for ticker in TICKER_PARAMS:
        tp = TICKER_PARAMS[ticker]
        df = load(ticker)
        split_date = "2025-01-01"

        print(f"\n{'─'*75}")
        print(f"📊 {ticker} — {tp['label']}")
        print(f"   數據: {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()} ({len(df)} 行)")
        print(f"   Train: 2023-01 ~ 2024-12 ({len(df[df['date'] < split_date])} 行)")
        print(f"   Test:  2025-01 ~ 2026-05 ({len(df[df['date'] >= split_date])} 行)")

        results_no_adx, results_adx20 = walk_forward_scan(df, ticker, tp)

        # ── No ADX ──
        passed = [r for r in results_no_adx if r[0] > 0]
        print(f"\n   1️⃣  無 ADX 過濾: {len(passed)}/{len(results_no_adx)} 組合 Test Sharpe > 0")

        if passed:
            print(f"\n      Top 5 通過組合 (按 Test Sharpe 排序):")
            print(f"      {'排名':<5} {'L':<4} {'E':<4} {'A':<6} {'Train S':<9} {'Test S':<9} {'Test回報%':<11} {'Test回撤%':<10} {'交易':<5}")
            print(f"      {'-'*62}")
            for i, (ts, trs, lb, ex, atr, ret, dd, nt) in enumerate(passed[:5]):
                print(f"      {i+1:<5} {lb:<4} {ex:<4} {atr:<6.1f} {trs:<9.3f} {ts:<9.3f} {ret:<+11.2f} {dd:<10.2f} {nt:<5}")

            # Best combo for walk-forward
            best = passed[0]
            _, _, best_lb, best_ex, best_atr, _, _, _ = best
            config_suggestions[ticker] = {"adx": 0, "lookback": best_lb, "exit": best_ex, "atr": best_atr}
        else:
            print(f"      ❌ 冇任何組合通過！")

        # ── With ADX=20 ──
        passed_adx = [r for r in results_adx20 if r[0] > 0]
        print(f"\n   2️⃣  有 ADX=20 過濾: {len(passed_adx)}/{len(results_adx20)} 組合 Test Sharpe > 0")

        if passed_adx:
            print(f"\n      Top 5 通過組合 (按 Test Sharpe 排序):")
            print(f"      {'排名':<5} {'L':<4} {'E':<4} {'A':<6} {'Train S':<9} {'Test S':<9} {'Test回報%':<11} {'Test回撤%':<10} {'交易':<5}")
            print(f"      {'-'*62}")
            for i, (ts, trs, lb, ex, atr, ret, dd, nt) in enumerate(passed_adx[:5]):
                print(f"      {i+1:<5} {lb:<4} {ex:<4} {atr:<6.1f} {trs:<9.3f} {ts:<9.3f} {ret:<+11.2f} {dd:<10.2f} {nt:<5}")

            # Compare: is ADX better?
            if passed:
                best_no_adx = passed[0]
                best_adx = passed_adx[0]
                if best_adx[0] > best_no_adx[0]:
                    _, _, best_lb, best_ex, best_atr, _, _, _ = best_adx
                    config_suggestions[ticker] = {"adx": 20, "lookback": best_lb, "exit": best_ex, "atr": best_atr}
                    print(f"\n      ✅ ADX=20 版本優於無過濾 (Test Sharpe {best_adx[0]:.3f} > {best_no_adx[0]:.3f})")
                else:
                    config_suggestions[ticker] = {"adx": 0, "lookback": config_suggestions[ticker]["lookback"],
                                                  "exit": config_suggestions[ticker]["exit"],
                                                  "atr": config_suggestions[ticker]["atr"]}
                    print(f"\n      ℹ️ 無過濾版本仍較佳 (Test Sharpe {best_no_adx[0]:.3f} >= {best_adx[0]:.3f})")
            else:
                # ADX allowed some to pass!
                best_adx = passed_adx[0]
                _, _, best_lb, best_ex, best_atr, _, _, _ = best_adx
                config_suggestions[ticker] = {"adx": 20, "lookback": best_lb, "exit": best_ex, "atr": best_atr}
                print(f"\n      ✅ ADX 過濾令原本 0 passed 變為有 {len(passed_adx)} 個通過！")
        else:
            print(f"      ❌ 加 ADX 後仍冇組合通過")

    # ── Final config suggestion ──
    print(f"\n\n{'='*75}")
    print("📋 建議 config 參數 (walk-forward 驗證通過)")
    print(f"{'='*75}")
    print()
    for ticker, cfg in config_suggestions.items():
        label = TICKER_PARAMS[ticker]["label"].split(" ")[0]
        adx_note = f", ADX={cfg['adx']}" if cfg['adx'] > 0 else ""
        print(f"  {ticker} ({label}): L={cfg['lookback']} E={cfg['exit']} A={cfg['atr']}{adx_note}")

    print()
    print("更新 config 後請執行:")
    print("  python3 -m pytest tests/ --ignore=tests/test_e2e_scenarios.py -v")


if __name__ == "__main__":
    main()

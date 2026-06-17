#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

策略 C: Concentrated 2-ticker
- 基於 2023 年 Sharpe ratio 選出最佳 2 隻股票
- 每隻分配 $50K
- PureStock: Donchian 信號觸發 → 全額買入
- 每標的最多 1 倉
- DTE 出場: 持倉 30 個交易日後賣出
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math, sys, os
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INITIAL_CAPITAL_PER_TICKER = 50_000.0
TOTAL_CAPITAL = 100_000.0
COMMISSION = 0.0025  # 0.25% per side
DTE = 30  # 持倉交易日數
RISK_FREE_RATE = 0.02

DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_FILES = {"0700.HK": "0700_HK.parquet", "3690.HK": "3690_HK.parquet",
                 "0388.HK": "0388_HK.parquet", "0005.HK": "0005_HK.parquet"}


def calc_sharpe(returns: List[float], annualize: bool = True) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算 Sharpe ratio"""
    if not returns or np.std(returns) == 0:
        return 0.0
    mean_ret = np.mean(returns)
    std_ret = np.std(returns)
    if std_ret == 0:
        return 0.0
    sharpe = mean_ret / std_ret
    if annualize:
        sharpe *= np.sqrt(252)
    return round(sharpe, 4)


def calc_max_dd(equity: List[float]) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算最大回撤 %"""
    peak = equity[0]; dd = 0.0
    for v in equity:
        if v > peak: peak = v
        d = (peak - v) / peak * 100 if peak > 0 else 0
        dd = max(dd, d)
    return round(dd, 2)


def compute_donchian(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Donchian Channel 突破信號"""
    high20 = df["High"].rolling(window=window).max()
    signals = pd.Series(0, index=df.index)
    signals[(df["Close"] > high20.shift(1))] = 1
    return signals


def select_best_tickers() -> List[str]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    根據 2023 年每日回報的 Sharpe ratio 選出最佳 2 隻股票
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    print("\n📊 計算 2023 年 Sharpe ratio (用於標的篩選)...")
    sharpe_scores = {}
    for tk in TICKERS:
        path = DATA_DIR / TICKER_FILES[tk]
        df = pd.read_parquet(path)
        df["Date"] = pd.to_datetime(df["Date"])
        df_2023 = df[(df["Date"] >= "2023-01-01") & (df["Date"] <= "2023-12-31")].copy()
        df_2023 = df_2023.sort_values("Date")
        if len(df_2023) < 2:
            sharpe_scores[tk] = 0.0
            continue

        # 每日回報
        df_2023["Return"] = df_2023["Close"].pct_change().dropna()
        returns = df_2023["Return"].dropna().tolist()

        # 超額回報 (vs risk-free)
        excess_returns = [r - RISK_FREE_RATE / 252 for r in returns]
        sharpe = calc_sharpe(excess_returns, annualize=True)
        sharpe_scores[tk] = sharpe
        print(f"  {tk}: Sharpe = {sharpe:.4f} | {len(returns)} 交易日 | "
              f"價格 {df_2023['Close'].iloc[0]:.1f} → {df_2023['Close'].iloc[-1]:.1f}")

    # 排序選前 2
    ranked = sorted(sharpe_scores.items(), key=lambda x: x[1], reverse=True)
    selected = [t for t, _ in ranked[:2]]
    print(f"\n  ✅ 選出最佳 2 標的: {', '.join(selected)}")
    for t, s in ranked:
        marker = " ← 選中" if t in selected else ""
        print(f"     {t}: Sharpe = {s:.4f}{marker}")

    return selected


def run_backtest_for_ticker(ticker: str, capital: float, start: str, end: str) -> dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    對單一標的執行 PureStock + Donchian + DTE 回測
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    path = DATA_DIR / TICKER_FILES[ticker]
    df = pd.read_parquet(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[(df["Date"] >= start) & (df["Date"] <= end)].dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)

    donchian = compute_donchian(df)
    signal_indices = set(donchian[donchian == 1].index.tolist())

    free_capital = capital
    active_positions: List[dict] = []  # [{entry_idx, entry_price, shares, cost}]
    closed_trades: List[dict] = []
    equity_history = []

    for day_idx in range(len(df)):
        price = float(df.loc[day_idx, "Close"])

        # 檢查到期持倉
        for pos in list(active_positions):
            if day_idx >= pos["exit_idx"]:
                # DTE 到期賣出
                exit_price = price
                pnl = (exit_price - pos["entry_price"]) * pos["shares"]
                commission = pos["cost"] * COMMISSION + pos["shares"] * exit_price * COMMISSION
                net_pnl = pnl - commission
                free_capital += pos["cost"] + net_pnl
                closed_trades.append({
                    "entry_date": str(df.loc[pos["entry_idx"], "Date"].date()),
                    "exit_date": str(df.loc[day_idx, "Date"].date()),
                    "entry_price": pos["entry_price"],
                    "exit_price": exit_price,
                    "shares": pos["shares"],
                    "cost": pos["cost"],
                    "pnl": net_pnl,
                    "return_pct": net_pnl / pos["cost"] * 100 if pos["cost"] > 0 else 0,
                    "win": net_pnl > 0,
                    "hold_days": day_idx - pos["entry_idx"],
                })
                active_positions.remove(pos)

        # 檢查信號 (Donchian 突破)
        if day_idx in signal_indices and day_idx >= 20:
            # 每個標的最多 1 倉
            if len(active_positions) == 0 and free_capital >= 5000:
                # PureStock: 全額買入 (最多 $50K)
                alloc = min(free_capital, capital)
                shares = int(alloc / price / 100) * 100
                if shares >= 100:
                    cost = shares * price * (1 + COMMISSION)
                    if cost <= free_capital:
                        free_capital -= cost
                        exit_idx = min(day_idx + DTE, len(df) - 1)
                        active_positions.append({
                            "entry_idx": day_idx,
                            "entry_price": price,
                            "shares": shares,
                            "cost": cost,
                            "exit_idx": exit_idx,
                        })

        # 計算當日權益
        pos_value = sum(
            p["shares"] * price for p in active_positions
        )
        equity_history.append(free_capital + pos_value)

    # 最終平倉
    last_price = float(df.loc[len(df) - 1, "Close"])
    for pos in list(active_positions):
        exit_price = last_price
        pnl = (exit_price - pos["entry_price"]) * pos["shares"]
        commission = pos["cost"] * COMMISSION + pos["shares"] * exit_price * COMMISSION
        net_pnl = pnl - commission
        free_capital += pos["cost"] + net_pnl
        closed_trades.append({
            "entry_date": str(df.loc[pos["entry_idx"], "Date"].date()),
            "exit_date": str(df.loc[len(df) - 1, "Date"].date()),
            "entry_price": pos["entry_price"],
            "exit_price": exit_price,
            "shares": pos["shares"],
            "cost": pos["cost"],
            "pnl": net_pnl,
            "return_pct": net_pnl / pos["cost"] * 100 if pos["cost"] > 0 else 0,
            "win": net_pnl > 0,
            "hold_days": len(df) - 1 - pos["entry_idx"],
        })
        active_positions.remove(pos)

    final_equity = free_capital

    return {
        "ticker": ticker,
        "final_equity": final_equity,
        "total_return_pct": (final_equity - capital) / capital * 100,
        "total_pnl": final_equity - capital,
        "num_trades": len(closed_trades),
        "win_rate": sum(1 for t in closed_trades if t["win"]) / max(len(closed_trades), 1) * 100,
        "trades": closed_trades,
        "equity_history": equity_history,
        "dates": [str(d.date()) for d in df["Date"]],
        "signal_count": len(signal_indices),
    }


def main():
    print(f"\n{'='*70}")
    print(f"  📊 策略 C: Concentrated 2-ticker")
    print(f"  方法: 2023 Sharpe 選股 → PureStock + Donchian 信號 + DTE 30 日出場")
    print(f"  資金: $100K ($50K x 2)")
    print(f"{'='*70}")

    # Step 1: 選股
    selected = select_best_tickers()

    # Step 2: 各標的獨立回測
    print(f"\n⚡ 執行回測 (2024-01-02 ~ 2025-12-31)...")
    all_results = {}
    combined_equity = {}  # date → sum of equity across tickers

    for tk in selected:
        print(f"\n  ── {tk} ──")
        r = run_backtest_for_ticker(tk, INITIAL_CAPITAL_PER_TICKER, "2024-01-02", "2025-12-31")
        all_results[tk] = r
        print(f"  交易數: {r['num_trades']} | 勝率: {r['win_rate']:.1f}% | "
              f"信號數: {r['signal_count']} | P&L: ${r['total_pnl']:+,.0f} ({r['total_return_pct']:+.1f}%)")

        # 合併權益曲線
        for i, date_str in enumerate(r["dates"]):
            eq = r["equity_history"][i]
            if date_str not in combined_equity:
                combined_equity[date_str] = 0.0
            combined_equity[date_str] += eq

    # 排序合併權益曲線
    sorted_dates = sorted(combined_equity.keys())
    total_equity_curve = [combined_equity[d] for d in sorted_dates]

    # ── 計算總體指標 ──
    total_final = sum(r["final_equity"] for r in all_results.values())
    total_return_pct = (total_final - TOTAL_CAPITAL) / TOTAL_CAPITAL * 100
    total_pnl = total_final - TOTAL_CAPITAL

    # Sharpe (日回報年化)
    daily_returns = []
    for i in range(1, len(total_equity_curve)):
        if total_equity_curve[i - 1] > 0:
            daily_returns.append(
                (total_equity_curve[i] - total_equity_curve[i - 1]) / total_equity_curve[i - 1]
            )
    sharpe = 0.0
    if daily_returns and np.std(daily_returns) > 0:
        sharpe = round((np.mean(daily_returns) / np.std(daily_returns)) * np.sqrt(252), 2)

    max_dd = calc_max_dd(total_equity_curve)

    # ── 買入持有基準 ──
    bh_results = {}
    for tk in selected:
        path = DATA_DIR / TICKER_FILES[tk]
        df = pd.read_parquet(path)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df[(df["Date"] >= "2024-01-02") & (df["Date"] <= "2025-12-31")].sort_values("Date")
        if len(df) >= 2:
            bh = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100
        else:
            bh = 0
        bh_results[tk] = bh

    # ── 輸出結果 ──
    print(f"\n{'='*70}")
    print(f"  📊 策略 C: Concentrated 2-ticker 最終結果")
    print(f"{'='*70}")
    print(f"\n🏦 組合摘要")
    print(f"  選中標的: {', '.join(selected)}")
    print(f"  起始資金: ${TOTAL_CAPITAL:,.0f}")
    print(f"  最終權益: ${total_final:,.0f}")
    print(f"  總回報: {total_return_pct:+.2f}%")
    print(f"  總盈虧: ${total_pnl:+,.0f}")
    print(f"  Sharpe Ratio: {sharpe:.2f}")
    print(f"  最大回撤 (MaxDD): {max_dd:.2f}%")

    total_trades = sum(r["num_trades"] for r in all_results.values())
    print(f"  總交易數: {total_trades}")

    print(f"\n📊 各標的詳細結果")
    print(f"{'標的':<8} {'最終值':>10} {'回報%':>8} {'交易數':>6} {'勝率%':>7} {'信號數':>6}")
    print(f"{'─'*55}")
    for tk in selected:
        r = all_results[tk]
        print(f"{tk:<8} ${r['final_equity']:>9,.0f} {r['total_return_pct']:>7.1f}% "
              f"{r['num_trades']:>5} {r['win_rate']:>6.1f}% {r['signal_count']:>5}")

    print(f"\n📈 買入持有對比")
    for tk in selected:
        print(f"  {tk}: 買入持有 {bh_results[tk]:+.1f}%")
    avg_bh = sum(bh_results.values()) / len(bh_results)
    print(f"  平均買入持有: {avg_bh:+.1f}%")

    # 交易明細
    print(f"\n📋 交易明細")
    for tk in selected:
        r = all_results[tk]
        trades = r["trades"]
        if trades:
            print(f"\n  ── {tk} ({len(trades)} 筆) ──")
            print(f"  {'開倉日':<12} {'平倉日':<12} {'入場價':>8} {'出場價':>8} {'股數':>6} {'天數':>5} {'P&L':>10} {'回報%':>8}")
            print(f"  {'─'*75}")
            for t in trades:
                print(f"  {t['entry_date']:<12} {t['exit_date']:<12} "
                      f"${t['entry_price']:>7.1f} ${t['exit_price']:>7.1f} "
                      f"{t['shares']:>5} {t['hold_days']:>4} "
                      f"${t['pnl']:>9,.0f} {t['return_pct']:>7.1f}%")

    print(f"\n{'='*70}")

    # ── 保存權益曲線 CSV ──
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = REPORTS_DIR / f"equity_curve_eff_c_{now}.csv"
    eq_df = pd.DataFrame({
        "Date": sorted_dates,
        "Portfolio_Equity": total_equity_curve,
    })
    eq_df.to_csv(csv_path, index=False)
    print(f"\n  📊 權益曲線已保存: {csv_path}")

    return {
        "selected": selected,
        "final_equity": total_final,
        "total_return_pct": total_return_pct,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "equity_curve_csv": str(csv_path),
    }


if __name__ == "__main__":
    main()

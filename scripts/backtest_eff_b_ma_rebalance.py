#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

策略 B: MA-filtered Monthly Rebalance
- 4 隻股票 (0700, 3690, 0388, 0005)
- 每月月底再平衡：等分資金
- FILTER: 只有價格 > 200MA 才持有，否則該股票配置轉為現金
- 起始 $100K HKD
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import math, sys, os
from datetime import datetime
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INITIAL_CAPITAL = 100_000.0
COMMISSION = 0.0025  # per trade (買賣佣金 0.25%)
DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_FILES = {"0700.HK": "0700_HK.parquet", "3690.HK": "3690_HK.parquet",
                 "0388.HK": "0388_HK.parquet", "0005.HK": "0005_HK.parquet"}


def compute_200ma(df: pd.DataFrame) -> pd.Series:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算 200 日移動平均線"""
    return df["Close"].rolling(window=200).mean()


def get_month_end_dates(df: pd.DataFrame, start: str, end: str) -> List[int]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
獲取每月最後一個交易日的索引列表"""
    df_sub = df[(df["Date"] >= start) & (df["Date"] <= end)].copy()
    df_sub["YearMonth"] = df_sub["Date"].dt.to_period("M")
    # 每月最後一個交易日
    month_ends = df_sub.groupby("YearMonth").tail(1)
    return month_ends.index.tolist()


def calc_sharpe(equity: List[float]) -> float:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算年化 Sharpe ratio"""
    r = [(equity[i] - equity[i - 1]) / equity[i - 1] for i in range(1, len(equity)) if equity[i - 1] > 0]
    if not r or np.std(r) == 0:
        return 0.0
    return round((np.mean(r) / np.std(r)) * np.sqrt(12), 2)  # monthly → annualized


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


def main():
    print(f"\n{'='*70}")
    print(f"  📊 策略 B: MA-filtered Monthly Rebalance")
    print(f"  資金: $100K HKD | {', '.join(TICKERS)}")
    print(f"  規則: 每月月底等分資金，僅持有價格 > 200MA 的標的")
    print(f"{'='*70}")

    # ── 載入數據 ──
    print("\n📦 載入數據...")
    dfs: Dict[str, pd.DataFrame] = {}
    for tk in TICKERS:
        path = DATA_DIR / TICKER_FILES[tk]
        df = pd.read_parquet(path)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        df["MA200"] = compute_200ma(df)
        dfs[tk] = df
        print(f"  {tk}: {len(df)} 日 | {df['Date'].min().date()} ~ {df['Date'].max().date()}")

    # ── 確認回測區間 ──
    start_date = "2024-01-02"
    end_date = "2025-12-31"

    # ── 獲取每月月底日期 (使用 0388 作為參考日曆) ──
    ref_df = dfs["0388.HK"]
    month_end_indices = get_month_end_dates(ref_df, start_date, end_date)

    # ── 建立日期到全局索引的映射 ──
    date_map = {}
    for tk in TICKERS:
        date_map[tk] = {}
        for i, row in dfs[tk].iterrows():
            date_map[tk][str(row["Date"].date())] = i

    # ── 每日估值追蹤 (用於計算權益曲線) ──
    # 使用 0388 交易日曆
    calendar_df = ref_df[(ref_df["Date"] >= start_date) & (ref_df["Date"] <= end_date)].copy()
    calendar = calendar_df["Date"].tolist()

    # ── 回測 ──
    cash = INITIAL_CAPITAL
    positions: Dict[str, dict] = {}  # {ticker: {shares, cost_basis}}
    equity_history = []
    monthly_records = []
    months_in_market = 0
    total_months = 0

    print(f"\n⚡ 執行月度再平衡...")
    print(f"  再平衡日期數: {len(month_end_indices)}")

    current_month_end_ptr = 0
    for day_idx, current_date in enumerate(calendar):
        date_str = str(current_date.date())

        # ── 檢查是否為月底再平衡日 ──
        is_rebalance = False
        if current_month_end_ptr < len(month_end_indices):
            me_date = ref_df.loc[month_end_indices[current_month_end_ptr], "Date"]
            if current_date.date() == me_date.date():
                is_rebalance = True
                current_month_end_ptr += 1

        if is_rebalance:
            total_months += 1

            # 1. 賣出所有現有持倉
            for tk, pos in list(positions.items()):
                # 獲取當日價格
                if date_str in date_map[tk]:
                    idx = date_map[tk][date_str]
                    price = float(dfs[tk].loc[idx, "Close"])
                else:
                    price = pos["cost_basis"]
                proceeds = pos["shares"] * price * (1 - COMMISSION)
                cash += proceeds
                del positions[tk]

            # 2. 檢查哪些標的價格 > 200MA
            qualifying = []
            monthly_detail = []
            for tk in TICKERS:
                if date_str in date_map[tk]:
                    idx = date_map[tk][date_str]
                    price = float(dfs[tk].loc[idx, "Close"])
                    ma200 = float(dfs[tk].loc[idx, "MA200"])
                else:
                    price = 0; ma200 = 999999  # 無數據，跳過

                above_ma = not pd.isna(ma200) and price > ma200
                monthly_detail.append({
                    "Ticker": tk, "Price": price, "MA200": ma200,
                    "Above_MA": above_ma
                })
                if above_ma:
                    qualifying.append(tk)

            # 3. 等分資金買入合格標的
            n_qualify = len(qualifying)
            in_market = n_qualify > 0
            if in_market:
                months_in_market += 1
                alloc_per_ticker = cash / n_qualify
                for tk in qualifying:
                    idx = date_map[tk][date_str]
                    price = float(dfs[tk].loc[idx, "Close"])
                    # 港股一手 100 股
                    shares = int(alloc_per_ticker / price / 100) * 100
                    if shares >= 100:
                        cost = shares * price * (1 + COMMISSION)
                        if cost <= cash:
                            cash -= cost
                            positions[tk] = {"shares": shares, "cost_basis": price}
                        else:
                            # 資金不足買一手，買盡可能多
                            max_shares = int(cash / (price * (1 + COMMISSION)) / 100) * 100
                            if max_shares >= 100:
                                cost = max_shares * price * (1 + COMMISSION)
                                cash -= cost
                                positions[tk] = {"shares": max_shares, "cost_basis": price}

            # 紀錄月度狀態
            pos_value = sum(
                positions[tk]["shares"] * positions[tk]["cost_basis"]
                for tk in positions
            )
            monthly_records.append({
                "Date": date_str,
                "Cash": round(cash, 2),
                "Positions_Value": round(pos_value, 2),
                "Total_Equity": round(cash + pos_value, 2),
                "Qualifying": ",".join(qualifying) if qualifying else "NONE",
                "N_Qualifying": n_qualify,
                "Held": ",".join(positions.keys()) if positions else "NONE",
            })

        # 計算當日權益
        pos_market_value = 0.0
        for tk, pos in positions.items():
            if date_str in date_map[tk]:
                idx = date_map[tk][date_str]
                price = float(dfs[tk].loc[idx, "Close"])
            else:
                price = pos["cost_basis"]
            pos_market_value += pos["shares"] * price

        total_equity = cash + pos_market_value
        equity_history.append(total_equity)

    # ── 最終平倉 ──
    final_date_str = str(calendar[-1].date())
    for tk, pos in list(positions.items()):
        if final_date_str in date_map[tk]:
            idx = date_map[tk][final_date_str]
            price = float(dfs[tk].loc[idx, "Close"])
        else:
            price = pos["cost_basis"]
        proceeds = pos["shares"] * price * (1 - COMMISSION)
        cash += proceeds
        del positions[tk]

    final_equity = cash
    total_return_pct = (final_equity - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    sharpe = calc_sharpe(equity_history)
    max_dd = calc_max_dd(equity_history)
    months_market_pct = months_in_market / total_months * 100 if total_months > 0 else 0

    # ── 計算買入持有基準 ──
    print(f"\n📊 計算買入持有基準...")
    bh_returns = {}
    for tk in TICKERS:
        df_tk = dfs[tk]
        df_sub = df_tk[(df_tk["Date"] >= start_date) & (df_tk["Date"] <= end_date)]
        if len(df_sub) >= 2:
            bh = (df_sub["Close"].iloc[-1] / df_sub["Close"].iloc[0] - 1) * 100
        else:
            bh = 0
        bh_returns[tk] = bh

    # ── 輸出結果 ──
    print(f"\n{'='*70}")
    print(f"  📊 策略 B: MA-filtered Monthly Rebalance 結果")
    print(f"{'='*70}")
    print(f"\n🏦 組合摘要")
    print(f"  起始資金: ${INITIAL_CAPITAL:,.0f}")
    print(f"  最終權益: ${final_equity:,.0f}")
    print(f"  總回報: {total_return_pct:+.2f}%")
    print(f"  總盈虧: ${final_equity - INITIAL_CAPITAL:+,.0f}")
    print(f"  Sharpe Ratio (月化年化): {sharpe:.2f}")
    print(f"  最大回撤 (MaxDD): {max_dd:.2f}%")
    print(f"  在市場月份: {months_in_market}/{total_months} ({months_market_pct:.1f}%)")
    print(f"  每月再平衡次數: {total_months}")

    print(f"\n📈 買入持有對比")
    for tk in TICKERS:
        print(f"  {tk}: 買入持有 {bh_returns[tk]:+.1f}%")
    avg_bh = sum(bh_returns.values()) / len(bh_returns)
    print(f"  平均買入持有: {avg_bh:+.1f}%")

    # ── 月度詳細記錄 ──
    print(f"\n📋 每月再平衡明細 (最近 12 個月)")
    print(f"{'日期':<12} {'現金':>10} {'持倉值':>10} {'總權益':>10} {'合格':>20} {'持有':>20}")
    print(f"{'─'*90}")
    for rec in monthly_records[-12:]:
        print(f"{rec['Date']:<12} ${rec['Cash']:>9,.0f} ${rec['Positions_Value']:>9,.0f} "
              f"${rec['Total_Equity']:>9,.0f} {rec['Qualifying']:<20} {rec['Held']:<20}")

    print(f"\n{'='*70}")

    # ── 保存權益曲線 CSV ──
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = REPORTS_DIR / f"equity_curve_eff_b_{now}.csv"
    eq_df = pd.DataFrame({
        "Date": [str(d.date()) for d in calendar],
        "Portfolio_Equity": equity_history,
    })
    eq_df.to_csv(csv_path, index=False)
    print(f"\n  📊 權益曲線已保存: {csv_path}")

    # ── 保存月度記錄 ──
    monthly_path = REPORTS_DIR / f"monthly_rebalance_eff_b_{now}.csv"
    pd.DataFrame(monthly_records).to_csv(monthly_path, index=False)
    print(f"  📊 月度記錄已保存: {monthly_path}")

    return {
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "months_in_market_pct": months_market_pct,
        "equity_curve_csv": str(csv_path),
    }


if __name__ == "__main__":
    main()

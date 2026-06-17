#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

📊 策略 B — 200MA 每月再平衡系統 (生產版)
Monthly Rebalance with 200-day MA Filter

規則：
  1. 每月尾檢查 4 隻標的嘅收市價 vs 200日均線
  2. Close > 200MA → 買入（均分分配）
  3. Close < 200MA → 沽出（持現金）
  4. 港股一手 = 100 股
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import argparse
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"
STATE_FILE = REPORTS_DIR / "portfolio_state.json"
REBALANCE_DIR = REPORTS_DIR / "monthly_rebalance"
REBALANCE_DIR.mkdir(parents=True, exist_ok=True)

TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_FILES = {
    "0700.HK": "0700_HK.parquet",
    "3690.HK": "3690_HK.parquet",
    "0388.HK": "0388_HK.parquet",
    "0005.HK": "0005_HK.parquet",
}
SHARES_PER_LOT = 100
MA_PERIOD = 200
DATA_STALE_DAYS = 3  # 數據超過 3 日視為過期


# ═══════════════════════════════════════════
# 數據載入
# ═══════════════════════════════════════════

def load_ticker_data(ticker: str) -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
載入標的數據並計算 200MA"""
    fpath = DATA_DIR / TICKER_FILES[ticker]
    if not fpath.exists():
        print(f"  ⚠️ {ticker}: 數據檔案不存在 ({fpath})")
        return pd.DataFrame()
    df = pd.read_parquet(fpath)
    # 相容大細寫欄位
    col_map = {c: c.capitalize() for c in df.columns if c.lower() in ("date", "close", "open", "high", "low", "volume")}
    df.rename(columns=col_map, inplace=True)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)
    df["MA_200"] = df["Close"].rolling(MA_PERIOD, min_periods=MA_PERIOD).mean()
    return df


def check_data_staleness(ticker: str) -> Tuple[bool, str]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
檢查數據是否過期，回傳 (is_stale, last_date_str)"""
    df = load_ticker_data(ticker)
    if df.empty:
        return True, "無數據"
    last_date = df["Date"].iloc[-1]
    last_str = str(last_date.date()) if pd.notna(last_date) else "未知"
    # 只比較日期部分
    last_day = last_date.date() if hasattr(last_date, 'date') else last_date
    today = datetime.now().date()
    stale = (today - last_day).days > DATA_STALE_DAYS
    return stale, last_str


def fetch_futu_kline(ticker: str, days: int = 300) -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
用 Futu OpenD 補取最近 N 日 K 線，更新 parquet"""
    try:
        from futu import OpenQuoteContext, KLType, AuType
        # 0700.HK → HK.00700
        code = ticker.replace(".HK", "")
        futu_code = f"HK.{code}"
        ctx = OpenQuoteContext(host="127.0.0.1", port=11111)
        ret, df_futu, _ = ctx.get_history_kline(
            futu_code, start=None, end=None,
            ktype=KLType.K_DAY, autype=AuType.QFQ,
            max_count=days
        )
        ctx.close()
        if ret != 0 or df_futu is None or df_futu.empty:
            print(f"  ⚠️ {ticker}: Futu 取數失敗 (ret={ret})")
            return pd.DataFrame()
        # 統一欄位名
        df_futu = df_futu.rename(columns={
            "time_key": "Date", "open": "Open", "close": "Close",
            "high": "High", "low": "Low", "volume": "Volume",
        })
        df_futu["Date"] = pd.to_datetime(df_futu["Date"])
        df_futu = df_futu.dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)
        # 寫回 parquet
        fpath = DATA_DIR / TICKER_FILES[ticker]
        df_futu.to_parquet(fpath, index=False)
        print(f"  ✅ {ticker}: Futu 補數成功，{len(df_futu)} 條 → {fpath.name}")
        return df_futu
    except ImportError:
        print(f"  ❌ {ticker}: futu-api 未安裝，無法補數")
        return pd.DataFrame()
    except Exception as e:
        print(f"  ❌ {ticker}: Futu 補數失敗 — {e}")
        return pd.DataFrame()


def get_latest_price_and_ma(ticker: str) -> Tuple[float, float, str, bool]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
取得最新收市價、200MA、日期、是否在均線之上"""
    df = load_ticker_data(ticker)
    if df.empty or len(df) < MA_PERIOD:
        return 0.0, 0.0, "", False
    latest = df.iloc[-1]
    price = float(latest["Close"])
    ma = float(latest["MA_200"])
    date_str = str(latest["Date"].date()) if pd.notna(latest["Date"]) else ""
    above = price > ma if not pd.isna(ma) else False
    return price, ma, date_str, above


# ═══════════════════════════════════════════
# Portfolio State 管理
# ═══════════════════════════════════════════

def load_portfolio_state() -> dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
讀取現有持倉狀態"""
    if STATE_FILE.exists():
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    # 初始狀態：$100K 全現金
    return {
        "last_updated": "",
        "total_invested": 100000.0,
        "cash": 100000.0,
        "holdings": {},
    }


def save_portfolio_state(state: dict):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
儲存持倉狀態"""
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


# ═══════════════════════════════════════════
# 再平衡核心邏輯
# ═══════════════════════════════════════════

def compute_rebalance(
    state: dict,
    prices: Dict[str, float],
    above_ma: Dict[str, bool],
) -> dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    計算再平衡指令

    Returns: {
        "buy_orders": [{"ticker", "shares", "est_cost"}],
        "sell_orders": [{"ticker", "shares", "est_proceeds"}],
        "new_allocation": {"ticker": {"shares", "value", "weight%"}},
        "cash_remaining": float,
        "total_value": float,
    }
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    # 計算當前組合總值
    current_holdings = state.get("holdings", {})
    current_cash = state.get("cash", 100000.0)

    portfolio_value = current_cash
    for ticker, info in current_holdings.items():
        shares = info.get("shares", 0)
        if ticker in prices and prices[ticker] > 0:
            portfolio_value += shares * prices[ticker]

    # 決定目標持倉
    qualified = [t for t in TICKERS if above_ma.get(t, False)]
    target_allocation = {}

    if not qualified:
        # 全部低於 200MA → 100% 現金
        target_allocation = {t: 0 for t in TICKERS}
    else:
        per_ticker_weight = 1.0 / len(qualified)
        for t in TICKERS:
            if t in qualified:
                target_allocation[t] = per_ticker_weight
            else:
                target_allocation[t] = 0.0

    # 計算需要嘅操作
    sell_orders = []
    buy_orders = []

    # Step 1: 沽出低於 MA 或超配嘅持倉
    sell_proceeds = 0.0
    for ticker in TICKERS:
        current_shares = current_holdings.get(ticker, {}).get("shares", 0)
        if current_shares <= 0:
            continue
        target_weight = target_allocation.get(ticker, 0)
        if target_weight == 0:
            # 全部沽出
            est_proceeds = current_shares * prices.get(ticker, 0)
            sell_orders.append({
                "ticker": ticker,
                "shares": current_shares,
                "est_proceeds": est_proceeds,
            })
            sell_proceeds += est_proceeds

    # Step 2: 計算買入
    available_cash = current_cash + sell_proceeds
    for ticker in TICKERS:
        target_weight = target_allocation.get(ticker, 0)
        if target_weight <= 0:
            continue
        target_value = portfolio_value * target_weight
        price = prices.get(ticker, 0)
        if price <= 0:
            continue
        # 計算目標股數（取整到手）
        target_shares = int(target_value / price / SHARES_PER_LOT) * SHARES_PER_LOT
        # 扣除已持有
        current_shares = current_holdings.get(ticker, {}).get("shares", 0)
        # 如果有沽出指令，當前持倉歸零
        if any(o["ticker"] == ticker for o in sell_orders):
            current_shares = 0
        buy_shares = max(0, target_shares - current_shares)
        if buy_shares > 0:
            est_cost = buy_shares * price
            if est_cost > available_cash:
                # 資金不足，減少股數
                buy_shares = int(available_cash / price / SHARES_PER_LOT) * SHARES_PER_LOT
                est_cost = buy_shares * price
            if buy_shares > 0:
                buy_orders.append({
                    "ticker": ticker,
                    "shares": buy_shares,
                    "est_cost": est_cost,
                })
                available_cash -= est_cost

    # 計算再平衡後嘅持倉
    new_holdings = {}
    for ticker in TICKERS:
        shares = current_holdings.get(ticker, {}).get("shares", 0)
        # 扣除沽出
        if any(o["ticker"] == ticker for o in sell_orders):
            shares = 0
        # 加上買入
        for o in buy_orders:
            if o["ticker"] == ticker:
                shares += o["shares"]
        if shares > 0:
            price = prices.get(ticker, 0)
            new_holdings[ticker] = {
                "shares": shares,
                "avg_cost": price,  # 簡化：用當前價作為成本
            }

    # 計算再平衡後總值
    new_total = available_cash
    for ticker, info in new_holdings.items():
        new_total += info["shares"] * prices.get(ticker, 0)

    new_allocation = {}
    for ticker, info in new_holdings.items():
        val = info["shares"] * prices.get(ticker, 0)
        new_allocation[ticker] = {
            "shares": info["shares"],
            "value": val,
            "weight%": val / new_total * 100 if new_total > 0 else 0,
        }

    return {
        "buy_orders": buy_orders,
        "sell_orders": sell_orders,
        "new_allocation": new_allocation,
        "cash_remaining": available_cash,
        "total_value": new_total,
    }


# ═══════════════════════════════════════════
# 報告輸出
# ═══════════════════════════════════════════

def print_rebalance_report(
    state: dict,
    prices: Dict[str, float],
    mas: Dict[str, float],
    above_ma: Dict[str, bool],
    dates: Dict[str, str],
    result: dict,
):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
印出再平衡指令報告"""
    print("=" * 65)
    print("  📋 每月再平衡指令 — 策略 B (200MA 過濾)")
    print("=" * 65)

    # 組合概覽
    current_holdings = state.get("holdings", {})
    current_cash = state.get("cash", 100000.0)
    current_value = current_cash
    for t, info in current_holdings.items():
        current_value += info.get("shares", 0) * prices.get(t, 0)

    print(f"\n🏦 組合概覽")
    print(f"  現金:   ${current_cash:>10,.0f}")
    for t in TICKERS:
        s = current_holdings.get(t, {}).get("shares", 0)
        v = s * prices.get(t, 0)
        print(f"  {t}: {s:>5} 股  ${v:>10,.0f}")
    print(f"  {'─'*40}")
    print(f"  總值:   ${current_value:>10,.0f}")

    # 200MA 狀態
    print(f"\n📊 200MA 狀態")
    qualified = [t for t in TICKERS if above_ma.get(t, False)]
    for t in TICKERS:
        status = "✅ 在均線上" if above_ma.get(t, False) else "❌ 在均線下"
        print(f"  {t}: ${prices.get(t,0):.1f} vs MA${mas.get(t,0):.1f}  {status}")
    print(f"  合格標的: {len(qualified)}/{len(TICKERS)}")

    # 沽出指令
    if result["sell_orders"]:
        print(f"\n🔴 沽出指令")
        for o in result["sell_orders"]:
            print(f"  沽出 {o['ticker']}: {o['shares']} 股 ≈ ${o['est_proceeds']:,.0f}")
    else:
        print(f"\n🔴 沽出指令: 無")

    # 買入指令
    if result["buy_orders"]:
        print(f"\n🟢 買入指令")
        for o in result["buy_orders"]:
            print(f"  買入 {o['ticker']}: {o['shares']} 股 ≈ ${o['est_cost']:,.0f}")
    else:
        print(f"\n🟢 買入指令: 無")

    # 再平衡後
    print(f"\n📊 再平衡後持倉")
    for t, alloc in result["new_allocation"].items():
        print(f"  {t}: {alloc['shares']} 股  ${alloc['value']:,.0f}  ({alloc['weight%']:.1f}%)")
    print(f"  現金: ${result['cash_remaining']:,.0f}")
    print(f"  總值: ${result['total_value']:,.0f}")
    print("=" * 65)


def save_rebalance_report(
    state: dict,
    prices: Dict[str, float],
    mas: Dict[str, float],
    above_ma: Dict[str, bool],
    result: dict,
):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
儲存再平衡報告為 JSON"""
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "timestamp": now,
        "prices": prices,
        "ma_200": mas,
        "above_ma": above_ma,
        "sell_orders": result["sell_orders"],
        "buy_orders": result["buy_orders"],
        "new_allocation": result["new_allocation"],
        "cash_remaining": result["cash_remaining"],
        "total_value": result["total_value"],
    }
    fpath = REBALANCE_DIR / f"rebalance_{now}.json"
    with open(fpath, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n💾 報告已儲存: {fpath}")


# ═══════════════════════════════════════════
# Main
# ═══════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="策略 B — 200MA 每月再平衡")
    parser.add_argument("--dry-run", action="store_true", help="只計算唔改持倉狀態")
    parser.add_argument("--update-data", action="store_true", help="自動用 Futu 更新過期數據")
    args = parser.parse_args()

    print("🔄 策略 B — 200MA 每月再平衡系統")
    if args.dry_run:
        print("⚠️ DRY-RUN 模式：唔會修改持倉狀態")
    print(f"📅 執行時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📁 數據目錄: {DATA_DIR}")
    print()

    # 載入現有持倉
    state = load_portfolio_state()
    print(f"📂 載入持倉狀態: {STATE_FILE}")
    if state.get("last_updated"):
        print(f"  上次更新: {state['last_updated']}")
    print(f"  現金: ${state.get('cash', 0):,.0f}")
    print(f"  持倉: {len(state.get('holdings', {}))} 隻")
    print()

    # Step 1: 檢查數據新鮮度
    print("🔍 檢查數據新鮮度...")
    stale_tickers = []
    for ticker in TICKERS:
        is_stale, last_date = check_data_staleness(ticker)
        status = "⚠️ 過期" if is_stale else "✅ 新鮮"
        print(f"  {ticker}: 數據至 {last_date}  {status}")
        if is_stale:
            stale_tickers.append(ticker)
    print()

    # Step 2: 自動補數（如果 --update-data 或自動模式）
    if stale_tickers:
        if args.update_data:
            print(f"📡 自動補數：{', '.join(stale_tickers)}")
            for ticker in stale_tickers:
                fetch_futu_kline(ticker)
            print()
        else:
            print(f"⚠️ {len(stale_tickers)} 隻標的數據過期！加 --update-data 自動補數")
            print()

    # 取得最新價格 & 200MA
    prices, mas, dates, above_ma = {}, {}, {}, {}
    print("📊 取得最新數據...")
    for ticker in TICKERS:
        p, m, d, a = get_latest_price_and_ma(ticker)
        prices[ticker] = p
        mas[ticker] = m
        dates[ticker] = d
        above_ma[ticker] = a
        status = "✅" if a else "❌"
        print(f"  {ticker}: ${p:.1f} | MA${m:.1f} | {status} | 數據至 {d}")
    print()

    # 計算再平衡
    result = compute_rebalance(state, prices, above_ma)

    # 輸出報告
    print_rebalance_report(state, prices, mas, above_ma, dates, result)

    # 儲存報告（dry-run 都會儲存報告）
    save_rebalance_report(state, prices, mas, above_ma, result)

    # 更新持倉狀態（dry-run 跳過）
    if args.dry_run:
        print(f"\n⚠️ DRY-RUN：持倉狀態未更新")
        print(f"💡 如要正式執行，去掉 --dry-run 再跑一次")
    else:
        new_holdings = {}
        for ticker, alloc in result["new_allocation"].items():
            new_holdings[ticker] = {
                "shares": alloc["shares"],
                "avg_cost": prices.get(ticker, 0),
            }
        state["holdings"] = new_holdings
        state["cash"] = result["cash_remaining"]
        state["last_updated"] = datetime.now().strftime("%Y-%m-%d")
        total_val = result["total_value"]
        state["total_invested"] = total_val
        save_portfolio_state(state)
        print(f"💾 持倉狀態已更新: {STATE_FILE}")
        print(f"\n✅ 再平衡完成！組合總值: ${total_val:,.0f}")


if __name__ == "__main__":
    main()

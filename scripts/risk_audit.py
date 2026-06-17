#!/usr/bin/env python3
"""
風險盲點審計 — 揭露目前投資系統嘅未處理風險

Walk-forward 驗證、組合 VaR、Monte Carlo 壓力測試、機會成本
"""

import itertools
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import _run_donchian_backtest

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "historical"

TICKERS = {"0700.HK": "騰訊", "3690.HK": "美團", "9988.HK": "阿里巴巴"}

# Grid search 範圍（同 param_scan.py 一致）
LOOKBACK = [10, 15, 20, 25, 30, 35, 40, 45, 50]
EXIT = [5, 10, 15, 20, 25]
ATR = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]


def load(ticker: str) -> pd.DataFrame:
    f = DATA_DIR / f"{ticker.replace('.', '_')}.parquet"
    df = pd.read_parquet(f)
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("close", "open", "high", "low", "volume", "date"):
            col_map[c] = cl
    df = df.rename(columns=col_map)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def best_params(df: pd.DataFrame) -> dict:
    """Grid search 搵最佳參數 (最高 Sharpe)"""
    best = {"sharpe": -999, "lookback": 20, "exit": 10, "atr_stop": 2.0}
    for lb, ex, atr in itertools.product(LOOKBACK, EXIT, ATR):
        if ex >= lb:
            continue
        try:
            r = _run_donchian_backtest(df, lookback=lb, exit_lookback=ex, atr_stop=atr)
        except Exception:
            continue
        if r["sharpe"] > best["sharpe"]:
            best.update(sharpe=r["sharpe"], lookback=lb, exit=ex, atr_stop=atr,
                        return_pct=r["total_return_pct"], dd=r["max_dd_pct"])
    return best


# ═══════════════════════════════════════════════════════════════
# 1. Walk-forward 驗證
# ═══════════════════════════════════════════════════════════════

def walk_forward(ticker: str, df: pd.DataFrame):
    split_date = "2025-01-01"
    train = df[df["date"] < split_date].copy()
    test = df[df["date"] >= split_date].copy()

    if len(train) < 60 or len(test) < 60:
        return None

    print(f"\n  ── Walk-Forward ({ticker}) ──")
    print(f"     Train: {train['date'].iloc[0].date()} ~ {train['date'].iloc[-1].date()} ({len(train)} 行)")
    print(f"     Test:  {test['date'].iloc[0].date()} ~ {test['date'].iloc[-1].date()} ({len(test)} 行)")

    # Train: 搵最佳參數
    bp = best_params(train)
    print(f"     Train 最佳: L={bp['lookback']} E={bp['exit']} A={bp['atr_stop']} → Sharpe={bp['sharpe']:.3f} 回報={bp['return_pct']:+.2f}%")

    # Test: 用 train 參數驗證
    test_r = _run_donchian_backtest(test, lookback=bp["lookback"], exit_lookback=bp["exit"], atr_stop=bp["atr_stop"])
    print(f"     Test 結果:  Sharpe={test_r['sharpe']:.3f} 回報={test_r['total_return_pct']:+.2f}% 回撤={test_r['max_dd_pct']:.2f}%")

    # 對比: 直接在 test 上 scan 嘅最佳
    test_best = best_params(test)
    diff = test_r["sharpe"] - test_best["sharpe"]
    print(f"     Test 理論最佳: L={test_best['lookback']} E={test_best['exit']} A={test_best['atr_stop']} → Sharpe={test_best['sharpe']:.3f}")
    print(f"     Sharpe 衰減: {diff:+.3f} {'✅ 可接受' if diff > -0.3 else '⚠️ 過擬合風險高'}")

    return {"ticker": ticker, "train_sharpe": bp["sharpe"], "test_sharpe": test_r["sharpe"],
            "test_best_sharpe": test_best["sharpe"], "sharpe_decay": diff}


# ═══════════════════════════════════════════════════════════════
# 2. Portfolio 層 VaR + 相關性
# ═══════════════════════════════════════════════════════════════

def portfolio_analysis():
    print("\n" + "=" * 65)
    print("2. Portfolio 層相關性 + VaR")
    print("=" * 65)

    equity_curves = {}
    config = {
        "0700.HK": {"lookback": 45, "exit_lookback": 10, "atr_stop": 1.5},
        "3690.HK": {"lookback": 30, "exit_lookback": 5, "atr_stop": 1.5},
        "9988.HK": {"lookback": 45, "exit_lookback": 5, "atr_stop": 2.0},
    }

    for ticker in TICKERS:
        df = load(ticker)
        p = config[ticker]
        r = _run_donchian_backtest(df, **p)
        eq = r["equity"]
        # Pad to same length (shortest curve 決定 alignment)
        equity_curves[ticker] = eq
        print(f"  {ticker} ({TICKERS[ticker]}): {len(eq)} 日權益曲線, 終值 ${r['final_equity']:,.0f}")

    # Align lengths
    min_len = min(len(v) for v in equity_curves.values())
    aligned = {k: np.array(v[:min_len]) for k, v in equity_curves.items()}

    # Simple equal-weight portfolio
    portfolio_eq = sum(aligned.values()) / len(aligned)
    portfolio_returns = [(portfolio_eq[i] - portfolio_eq[i - 1]) / portfolio_eq[i - 1]
                         for i in range(1, len(portfolio_eq)) if portfolio_eq[i - 1] > 0]

    # Portfolio metrics
    p_sharpe = 0.0
    p_dd = 0.0
    if portfolio_returns and np.std(portfolio_returns) > 0:
        arr = np.array(portfolio_returns)
        excess = np.mean(arr) - 0.02 / 252
        p_sharpe = (excess / np.std(arr, ddof=1)) * math.sqrt(252)

    peak = portfolio_eq[0]
    max_dd = 0.0
    for v in portfolio_eq:
        if v > peak:
            peak = v
        if peak > 0:
            dd = (peak - v) / peak * 100
            if dd > max_dd:
                max_dd = dd

    # VaR
    if portfolio_returns:
        var_95 = np.percentile(portfolio_returns, 5)
        cvar_95 = np.mean([r for r in portfolio_returns if r <= var_95])
    else:
        var_95 = 0
        cvar_95 = 0

    print(f"\n  ── 等權重組合指標 ──")
    print(f"  最終權益: ${portfolio_eq[-1]:,.0f} (初始 $100,000)")
    print(f"  總回報: {(portfolio_eq[-1] - 100000)/100000*100:+.2f}%")
    print(f"  組合 Sharpe: {p_sharpe:.3f}")
    print(f"  組合最大回撤: {max_dd:.2f}%")
    print(f"  日 VaR (95%): {var_95*100:.3f}%")
    print(f"  日 CVaR (95%): {cvar_95*100:.3f}%")

    # Correlation
    print(f"\n  ── 每日回報相關性 ──")
    rets = {}
    for ticker in TICKERS:
        eq = aligned[ticker]
        rets[ticker] = [(eq[i] - eq[i-1]) / eq[i-1] for i in range(1, len(eq)) if eq[i-1] > 0]
    rets_df = pd.DataFrame(rets)
    corr = rets_df.corr()
    print(f"\n  {corr.to_string()}")
    avg_corr = (corr.values.sum() - 3) / 6  # 扣 diagonal
    print(f"  平均相關性: {avg_corr:.4f} {'✅ 低相關(分散化有效)' if avg_corr < 0.5 else '⚠️ 高相關(分散化效果有限)'}")

    return p_sharpe, max_dd, var_95, cvar_95


# ═══════════════════════════════════════════════════════════════
# 3. Monte Carlo 壓力測試
# ═══════════════════════════════════════════════════════════════

def monte_carlo_stress():
    print("\n" + "=" * 65)
    print("3. Monte Carlo 壓力測試")
    print("=" * 65)

    np.random.seed(42)
    n_sims = 500
    results = defaultdict(list)

    config = {
        "0700.HK": {"lookback": 45, "exit_lookback": 10, "atr_stop": 1.5},
        "3690.HK": {"lookback": 30, "exit_lookback": 5, "atr_stop": 1.5},
        "9988.HK": {"lookback": 45, "exit_lookback": 5, "atr_stop": 2.0},
    }

    for ticker in TICKERS:
        df = load(ticker)
        p = config[ticker]
        base_result = _run_donchian_backtest(df, **p)
        base_return = base_result["total_return_pct"]

        for sim in range(n_sims):
            noise = np.random.normal(0, 1, len(df))
            perturbed = df.copy()
            # Add up to 15% price noise
            perturbed["close"] = df["close"] * (1 + noise * 0.15)
            perturbed["high"] = perturbed["close"] * 1.02
            perturbed["low"] = perturbed["close"] * 0.98
            perturbed["open"] = perturbed["close"] * 0.99

            try:
                r = _run_donchian_backtest(perturbed, **p)
                results[ticker].append(r["total_return_pct"])
            except Exception:
                results[ticker].append(base_return)

    for ticker in TICKERS:
        arr = np.array(results[ticker])
        p5 = np.percentile(arr, 5)
        p50 = np.percentile(arr, 50)
        p95 = np.percentile(arr, 95)
        base = config[ticker]["lookback"]
        print(f"\n  {ticker} ({TICKERS[ticker]}):")
        print(f"    Historical 回報: {_run_donchian_backtest(load(ticker), **config[ticker])['total_return_pct']:+.2f}%")
        print(f"    Monte Carlo (500 sims):")
        print(f"      Worst 5%:  {p5:+.2f}%")
        print(f"      Median 50%: {p50:+.2f}%")
        print(f"      Best 95%:  {p95:+.2f}%")
        print(f"      Downside risk (p5-p50): {p5-p50:+.2f}%")


# ═══════════════════════════════════════════════════════════════
# 4. 空倉期機會成本
# ═══════════════════════════════════════════════════════════════

def opportunity_cost():
    print("\n" + "=" * 65)
    print("4. 空倉期機會成本")
    print("=" * 65)

    config = {
        "0700.HK": {"lookback": 45, "exit_lookback": 10, "atr_stop": 1.5},
        "3690.HK": {"lookback": 30, "exit_lookback": 5, "atr_stop": 1.5},
        "9988.HK": {"lookback": 45, "exit_lookback": 5, "atr_stop": 2.0},
    }

    # 近似空倉日數 = 交易次數 * 平均持倉日數
    avg_holding = 20  # 約略
    for ticker in TICKERS:
        df = load(ticker)
        r = _run_donchian_backtest(df, **config[ticker])
        total_days = len(r["equity"])
        traded_days = r["n_trades"] * avg_holding
        idle_days = total_days - traded_days
        idle_pct = idle_days / total_days * 100

        # 機會成本: 空倉期如果收 2% 年化現金回報
        cash_return = (1 + 0.02) ** (idle_days / 252) - 1
        actual_return = r["total_return_pct"] / 100

        print(f"\n  {ticker} ({TICKERS[ticker]}):")
        print(f"    總日數: {total_days}")
        print(f"    交易次數: {r['n_trades']}")
        print(f"    估計持倉日數: ~{traded_days} ({100-idle_pct:.0f}%)")
        print(f"    空倉日數: ~{idle_days} ({idle_pct:.0f}%)")
        print(f"    空倉期現金回報 (2%年化): +{cash_return*100:.2f}%")
        print(f"    實際策略回報: {actual_return*100:+.2f}%")
        print(f"    包含現金回報後: {(actual_return + cash_return)*100:+.2f}%")

    print()
    print("  ⚠️  注意: 現時 backtest 未計空倉期嘅現金利息回報")
    print("        實際回報會比 backtest 數字略高（約 0.3-1.0%）")


from collections import defaultdict

# ═══════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("Hermes Invest — 風險盲點審計報告")
    print("=" * 65)
    print()

    # 1. Walk-forward
    print("=" * 65)
    print("1. Walk-forward 驗證（過擬合檢測）")
    print("=" * 65)
    print("   Train: 2023-01 ~ 2024-12 搵最佳參數")
    print("   Test:  2025-01 ~ 2026-05 用 train 參數驗證")
    wf_results = []
    for ticker in TICKERS:
        df = load(ticker)
        r = walk_forward(ticker, df)
        if r:
            wf_results.append(r)

    if wf_results:
        avg_decay = np.mean([w["sharpe_decay"] for w in wf_results])
        print(f"\n  平均 Sharpe 衰減: {avg_decay:+.3f}")
        print(f"   {'✅ 整體過擬合風險低' if avg_decay > -0.3 else '⚠️ 過擬合風險存在，建議考慮更保守參數'}")

    # 2. Portfolio
    portfolio_analysis()

    # 3. Monte Carlo
    monte_carlo_stress()

    # 4. Opportunity cost
    opportunity_cost()

    # ── 總結風險矩陣 ──
    print("\n" + "=" * 65)
    print("📋 風險審計總結")
    print("=" * 65)

    print("""
  風險類別            狀態      影響      建議
  ─────────────────────────────────────────────────
  過擬合 (Overfit)    待驗證    中        需要 walk-forward 結果判斷
  組合集中度          存在      高       僅 3 隻港股，分散度不足
  高相關性            待驗證    中        視 portfolio analysis 結果
  尾部風險 (VaR)      待驗證    中        視 Monte Carlo 結果
  空倉期成本          未量化    低        backtest 未計現金回報
  策略單一            存在      高        Only Donchian/RegimeSwitch
  交易對手風險        未評估    低        未用槓桿/衍生品
  流動性風險          未評估    中        港股 0700/3690/9988 成交量大
  """)


if __name__ == "__main__":
    main()

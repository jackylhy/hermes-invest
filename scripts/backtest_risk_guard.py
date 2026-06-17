#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Risk Guard Backtest — 測試不同逃生機制嘅實戰效果
比較 4 種 scenario：
  1. RAW: 純 Donchian exit（現狀，冇保護）
  2. ATR: 固定 ATR 止蝕
  3. TRAIL: 動態追蹤止蝕
  4. FULL: 追蹤止蝕 + 時間止蝕 + 硬止蝕

Usage:
    python backtest_risk_guard.py                          # 3 隻重點
    python backtest_risk_guard.py --all                     # 39 隻
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "historical"
sys.path.insert(0, str(PROJECT_ROOT))
from config.stocks_config import NAME_MAP

TEST_TICKERS = ["0700.HK", "3690.HK", "9988.HK"]

# ── 策略參數 ──
STRATEGY_PARAMS = {
    "0700.HK": {"lookback": 45, "exit": 10, "atr_stop": 2.0},
    "3690.HK": {"lookback": 19, "exit": 22, "atr_stop": 1.7},
    "9988.HK": {"lookback": 39, "exit": 11, "atr_stop": 2.8},
}
DEFAULT_PARAMS = {"lookback": 20, "exit": 10, "atr_stop": 2.0}

# ── Risk Guard 參數 ──
TIME_STOP_DAYS = 5         # 入場 N 日後未達標就斬
TIME_STOP_MIN_GAIN = 0.03  # 最少要升 3%
HARD_STOP_PCT = 0.08       # 倉位跌 8% 強制平倉
TRAIL_ATR_MULTIPLE = 2.0   # 追蹤止蝕 ATR 倍數


@dataclass
class TradeResult:
    ticker: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    return_pct: float
    exit_reason: str  # "donchian_exit" / "atr_stop" / "trail_stop" / "time_stop" / "hard_stop"
    days_held: int
    max_favorable: float  # 持倉期間最大盈利 %
    max_adverse: float    # 持倉期間最大虧損 %


@dataclass
class ScenarioResult:
    name: str
    trades: List[TradeResult] = field(default_factory=list)
    total_return: float = 0
    win_rate: float = 0
    avg_return: float = 0
    avg_win: float = 0
    avg_loss: float = 0
    max_drawdown: float = 0
    sharpe: float = 0
    profit_factor: float = 0
    avg_days_held: float = 0
    total_trades: int = 0


def load_data(ticker: str) -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
載入歷史數據"""
    pq = DATA_DIR / f"{ticker.replace('.', '_')}.parquet"
    if not pq.exists():
        return pd.DataFrame()
    df = pd.read_parquet(pq)
    # 標準化 column
    df.columns = [c.upper() for c in df.columns]
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if 'close' in cl: col_map[c] = 'close'
        elif 'open' in cl: col_map[c] = 'open'
        elif 'high' in cl: col_map[c] = 'high'
        elif 'low' in cl: col_map[c] = 'low'
        elif 'volume' in cl: col_map[c] = 'volume'
        elif 'date' in cl or 'time' in cl: col_map[c] = 'date'
    df = df.rename(columns=col_map)
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
    return df


def compute_donchian(df: pd.DataFrame, lookback: int, exit_period: int):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算 Donchian channels + entry/exit"""
    h, l, c = df['high'], df['low'], df['close']

    upper = h.rolling(lookback).max().shift(1)
    lower = l.rolling(exit_period).min().shift(1)
    entry = c > upper
    exit_sig = c < lower

    # ATR
    tr = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs()
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    return entry, exit_sig, upper, lower, atr


def run_scenario_raw(df: pd.DataFrame, params: Dict) -> List[TradeResult]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Scenario 1: 純 Donchian，冇任何保護"""
    entry, exit_sig, upper, lower, atr = compute_donchian(
        df, params['lookback'], params['exit']
    )

    trades = []
    in_trade = False
    entry_idx = entry_price = 0

    for i in range(params['lookback'] + 1, len(df)):
        if not in_trade and entry.iloc[i]:
            in_trade = True
            entry_idx = i
            entry_price = float(df['close'].iloc[i])

        elif in_trade and (exit_sig.iloc[i] or i == len(df) - 1):
            exit_price = float(df['close'].iloc[i])
            return_pct = (exit_price - entry_price) / entry_price
            days = i - entry_idx

            # 計 max favorable/adverse
            segment = df.iloc[entry_idx:i+1]
            prices = segment['close'].values
            max_fav = (prices.max() - entry_price) / entry_price
            max_adv = (prices.min() - entry_price) / entry_price

            reason = "donchian_exit" if exit_sig.iloc[i] else "end_of_data"

            trades.append(TradeResult(
                ticker="", entry_date=str(df['date'].iloc[entry_idx])[:10],
                exit_date=str(df['date'].iloc[i])[:10],
                entry_price=entry_price, exit_price=exit_price,
                return_pct=round(return_pct, 4),
                exit_reason=reason, days_held=days,
                max_favorable=round(max_fav, 4),
                max_adverse=round(max_adv, 4),
            ))
            in_trade = False

    return trades


def run_scenario_atr_stop(df: pd.DataFrame, params: Dict) -> List[TradeResult]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Scenario 2: Donchian + 固定 ATR 止蝕"""
    entry, exit_sig, upper, lower, atr = compute_donchian(
        df, params['lookback'], params['exit']
    )

    trades = []
    in_trade = False
    entry_idx = entry_price = stop_price = 0

    for i in range(params['lookback'] + 1, len(df)):
        if not in_trade and entry.iloc[i]:
            in_trade = True
            entry_idx = i
            entry_price = float(df['close'].iloc[i])
            stop_price = entry_price - params['atr_stop'] * float(atr.iloc[i])

        elif in_trade:
            current_low = float(df['low'].iloc[i])
            current_close = float(df['close'].iloc[i])

            # 檢查 ATR 止蝕（用最低價）
            hit_stop = current_low <= stop_price
            # 檢查 Donchian exit
            hit_exit = exit_sig.iloc[i] if i < len(exit_sig) else False

            if hit_stop or hit_exit or i == len(df) - 1:
                exit_price = stop_price if hit_stop else current_close
                return_pct = (exit_price - entry_price) / entry_price
                days = i - entry_idx
                segment = df.iloc[entry_idx:i+1]
                prices = segment['close'].values
                max_fav = (prices.max() - entry_price) / entry_price
                max_adv = (prices.min() - entry_price) / entry_price

                reason = "atr_stop" if hit_stop else ("donchian_exit" if hit_exit else "end")

                trades.append(TradeResult(
                    ticker="", entry_date=str(df['date'].iloc[entry_idx])[:10],
                    exit_date=str(df['date'].iloc[i])[:10],
                    entry_price=entry_price, exit_price=exit_price,
                    return_pct=round(return_pct, 4),
                    exit_reason=reason, days_held=days,
                    max_favorable=round(max_fav, 4),
                    max_adverse=round(max_adv, 4),
                ))
                in_trade = False

    return trades


def run_scenario_trail(df: pd.DataFrame, params: Dict) -> List[TradeResult]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Scenario 3: 動態追蹤止蝕（ATR 上移）"""
    entry, exit_sig, upper, lower, atr = compute_donchian(
        df, params['lookback'], params['exit']
    )

    trades = []
    in_trade = False
    entry_idx = entry_price = trail_stop = 0
    highest_price = 0

    for i in range(params['lookback'] + 1, len(df)):
        if not in_trade and entry.iloc[i]:
            in_trade = True
            entry_idx = i
            entry_price = float(df['close'].iloc[i])
            trail_stop = entry_price - TRAIL_ATR_MULTIPLE * float(atr.iloc[i])
            highest_price = entry_price

        elif in_trade:
            current_high = float(df['high'].iloc[i])
            current_low = float(df['low'].iloc[i])
            current_close = float(df['close'].iloc[i])
            current_atr = float(atr.iloc[i])

            # 更新追蹤止蝕（只上移）
            if current_high > highest_price:
                highest_price = current_high
                new_stop = current_close - TRAIL_ATR_MULTIPLE * current_atr
                if new_stop > trail_stop:
                    trail_stop = new_stop

            hit_stop = current_low <= trail_stop
            hit_exit = exit_sig.iloc[i] if i < len(exit_sig) else False

            if hit_stop or hit_exit or i == len(df) - 1:
                exit_price = trail_stop if hit_stop else current_close
                return_pct = (exit_price - entry_price) / entry_price
                days = i - entry_idx
                segment = df.iloc[entry_idx:i+1]
                prices = segment['close'].values
                max_fav = (prices.max() - entry_price) / entry_price
                max_adv = (prices.min() - entry_price) / entry_price

                reason = "trail_stop" if hit_stop else ("donchian_exit" if hit_exit else "end")

                trades.append(TradeResult(
                    ticker="", entry_date=str(df['date'].iloc[entry_idx])[:10],
                    exit_date=str(df['date'].iloc[i])[:10],
                    entry_price=entry_price, exit_price=exit_price,
                    return_pct=round(return_pct, 4),
                    exit_reason=reason, days_held=days,
                    max_favorable=round(max_fav, 4),
                    max_adverse=round(max_adv, 4),
                ))
                in_trade = False

    return trades


def run_scenario_full(df: pd.DataFrame, params: Dict) -> List[TradeResult]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Scenario 4: FULL — 追蹤 + 時間止蝕 + 硬止蝕"""
    entry, exit_sig, upper, lower, atr = compute_donchian(
        df, params['lookback'], params['exit']
    )

    trades = []
    in_trade = False
    entry_idx = entry_price = trail_stop = 0
    highest_price = 0

    for i in range(params['lookback'] + 1, len(df)):
        if not in_trade and entry.iloc[i]:
            in_trade = True
            entry_idx = i
            entry_price = float(df['close'].iloc[i])
            trail_stop = entry_price - TRAIL_ATR_MULTIPLE * float(atr.iloc[i])
            highest_price = entry_price

        elif in_trade:
            current_high = float(df['high'].iloc[i])
            current_low = float(df['low'].iloc[i])
            current_close = float(df['close'].iloc[i])
            current_atr = float(atr.iloc[i])
            days = i - entry_idx

            # 追蹤止蝕
            if current_high > highest_price:
                highest_price = current_high
                new_stop = current_close - TRAIL_ATR_MULTIPLE * current_atr
                if new_stop > trail_stop:
                    trail_stop = new_stop

            # 時間止蝕：持有 N 日未達標
            gain_from_entry = (current_close - entry_price) / entry_price
            time_stop = days >= TIME_STOP_DAYS and gain_from_entry < TIME_STOP_MIN_GAIN

            # 硬止蝕：跌 8%
            hard_stop = gain_from_entry <= -HARD_STOP_PCT

            # ATR 止蝕
            atr_stop_hit = current_low <= trail_stop
            donchian_exit = exit_sig.iloc[i] if i < len(exit_sig) else False

            should_exit = atr_stop_hit or donchian_exit or time_stop or hard_stop or (i == len(df) - 1)

            if should_exit:
                if hard_stop:
                    exit_price = entry_price * (1 - HARD_STOP_PCT)
                    reason = "hard_stop"
                elif atr_stop_hit:
                    exit_price = trail_stop
                    reason = "trail_stop"
                elif time_stop:
                    exit_price = current_close
                    reason = "time_stop"
                elif donchian_exit:
                    exit_price = current_close
                    reason = "donchian_exit"
                else:
                    exit_price = current_close
                    reason = "end"

                return_pct = (exit_price - entry_price) / entry_price
                segment = df.iloc[entry_idx:i+1]
                prices = segment['close'].values
                max_fav = (prices.max() - entry_price) / entry_price
                max_adv = (prices.min() - entry_price) / entry_price

                trades.append(TradeResult(
                    ticker="", entry_date=str(df['date'].iloc[entry_idx])[:10],
                    exit_date=str(df['date'].iloc[i])[:10],
                    entry_price=entry_price, exit_price=exit_price,
                    return_pct=round(return_pct, 4),
                    exit_reason=reason, days_held=days,
                    max_favorable=round(max_fav, 4),
                    max_adverse=round(max_adv, 4),
                ))
                in_trade = False

    return trades


def compute_scenario_stats(trades: List[TradeResult], name: str) -> ScenarioResult:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
計算 scenario 統計"""
    if not trades:
        return ScenarioResult(name=name)

    returns = [t.return_pct for t in trades]
    wins = [r for r in returns if r > 0]
    losses = [r for r in returns if r <= 0]

    # Cumulative return
    cumulative = 1.0
    cum_returns = []
    max_cum = 1.0
    max_dd = 0.0
    for r in returns:
        cumulative *= (1 + r)
        cum_returns.append(cumulative)
        if cumulative > max_cum:
            max_cum = cumulative
        dd = (max_cum - cumulative) / max_cum
        if dd > max_dd:
            max_dd = dd

    # Sharpe
    avg_r = np.mean(returns) if returns else 0
    std_r = np.std(returns) if len(returns) > 1 else 1.0
    sharpe = avg_r / std_r * np.sqrt(252 / max(1, np.mean([t.days_held for t in trades])))

    # Profit factor
    total_win = sum(wins) if wins else 0
    total_loss = abs(sum(losses)) if losses else 1.0
    profit_factor = total_win / total_loss if total_loss > 0 else float('inf')

    return ScenarioResult(
        name=name,
        trades=trades,
        total_return=round(cumulative - 1, 4),
        win_rate=round(len(wins) / len(returns), 3) if returns else 0,
        avg_return=round(avg_r, 4),
        avg_win=round(np.mean(wins), 4) if wins else 0,
        avg_loss=round(np.mean(losses), 4) if losses else 0,
        max_drawdown=round(max_dd, 4),
        sharpe=round(sharpe, 2),
        profit_factor=round(profit_factor, 2),
        avg_days_held=round(np.mean([t.days_held for t in trades]), 1) if trades else 0,
        total_trades=len(trades),
    )


def backtest_ticker(ticker: str, df: pd.DataFrame) -> Dict[str, ScenarioResult]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
對一隻股票跑曬 4 個 scenario"""
    params = STRATEGY_PARAMS.get(ticker, DEFAULT_PARAMS)

    scenarios = {
        "1.RAW (純Donchian)": run_scenario_raw(df, params),
        "2.ATR (固定止蝕)": run_scenario_atr_stop(df, params),
        "3.TRAIL (追蹤止蝕)": run_scenario_trail(df, params),
        "4.FULL (全保護)": run_scenario_full(df, params),
    }

    return {name: compute_scenario_stats(trades, name) for name, trades in scenarios.items()}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Risk Guard Backtest")
    parser.add_argument("--all", action="store_true", help="全部 39 隻")
    parser.add_argument("--ticker", type=str, help="單一股票")
    args = parser.parse_args()

    if args.ticker:
        tickers = [args.ticker]
    elif args.all:
        tickers = sorted([
            f.stem.replace('_', '.') + '.HK'
            for f in DATA_DIR.glob("*.parquet")
        ])[:39]
    else:
        tickers = TEST_TICKERS

    print(f"\n{'='*80}")
    print(f"  🛡️ Risk Guard Backtest — 逃生機制實戰比較")
    print(f"  股票: {len(tickers)} 隻 | 參數: 時間止蝕{TIME_STOP_DAYS}日, 硬止蝕{HARD_STOP_PCT:.0%}")
    print(f"{'='*80}")

    all_results = {}  # ticker -> {scenario_name -> ScenarioResult}

    for ticker in tickers:
        df = load_data(ticker)
        if df.empty:
            continue
        name = NAME_MAP.get(ticker, ticker)
        print(f"\n  📈 {name} ({ticker}) — {len(df)} 日數據")
        results = backtest_ticker(ticker, df)
        all_results[ticker] = results

        # 印單隻結果
        for sc_name, sc in results.items():
            sign = "+" if sc.total_return >= 0 else ""
            print(f"    {sc_name:25s} | 總回報:{sign}{sc.total_return:+.1%} | "
                  f"勝率:{sc.win_rate:.0%} | 最大回撤:{sc.max_drawdown:.1%} | "
                  f"交易:{sc.total_trades}次 | 持倉:{sc.avg_days_held:.0f}日")

    # ── 跨股票匯總 ──
    print(f"\n{'='*80}")
    print(f"  📊 跨股票匯總平均")
    print(f"{'='*80}")
    print(f"  {'Scenario':<25s} {'總回報':>8s} {'勝率':>6s} {'最大回撤':>8s} "
          f"{'平均贏':>8s} {'平均輸':>8s} {'Sharpe':>6s} {'持倉日':>6s} {'交易次':>6s}")
    print(f"  {'─'*90}")

    scenario_names = list(list(all_results.values())[0].keys())
    for sc_name in scenario_names:
        scs = [r[sc_name] for r in all_results.values() if sc_name in r]
        if not scs:
            continue
        avg_ret = np.mean([s.total_return for s in scs])
        avg_wr = np.mean([s.win_rate for s in scs])
        avg_mdd = np.mean([s.max_drawdown for s in scs])
        avg_win = np.mean([s.avg_win for s in scs])
        avg_loss = np.mean([s.avg_loss for s in scs])
        avg_sharpe = np.mean([s.sharpe for s in scs])
        avg_days = np.mean([s.avg_days_held for s in scs])
        total_trades = sum(s.total_trades for s in scs)

        print(f"  {sc_name:<25s} {avg_ret:>+8.1%} {avg_wr:>6.0%} {avg_mdd:>8.1%} "
              f"{avg_win:>+8.1%} {avg_loss:>+8.1%} {avg_sharpe:>6.2f} {avg_days:>6.0f} {total_trades:>6}")

    # ── 逃生原因分佈（只睇 FULL scenario）──
    print(f"\n{'='*80}")
    print(f"  🚪 FULL Scenario — 逃生原因分佈")
    print(f"{'='*80}")
    all_full_trades = []
    for ticker in tickers:
        if ticker in all_results and "4.FULL (全保護)" in all_results[ticker]:
            all_full_trades.extend(all_results[ticker]["4.FULL (全保護)"].trades)

    reason_counts = {}
    for t in all_full_trades:
        reason_counts[t.exit_reason] = reason_counts.get(t.exit_reason, 0) + 1

    total = len(all_full_trades)
    for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
        pct = count / total * 100 if total > 0 else 0
        bar = "█" * int(pct / 2)
        emoji = {"trail_stop": "🎯", "donchian_exit": "📉", "time_stop": "⏰",
                 "hard_stop": "🛑", "end": "🏁"}.get(reason, "")
        print(f"  {emoji} {reason:<20s}: {count:>4} ({pct:5.1f}%) {bar}")

    print(f"\n  💡 數據說明:")
    print(f"     RAW = 等到 Donchian exit 先走（現狀）")
    print(f"     ATR = 入場時 set 死止蝕位")
    print(f"     TRAIL = 止蝕位跟住價格上移，鎖定利潤")
    print(f"     FULL = TRAIL + 持有5日唔升3%斬 + 跌8%強制斬")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E2E 測試：股+權組合操作（全歷史數據，唔依賴 Futu OpenD）

流程：歷史價格序列 → 逐日模擬 → 信號生成 → 正股/期權策略路由
     → 開倉/平倉 → 止蝕止賺 → 到期結算 → P&L 計算

測試覆蓋：
1. 正股 BUY→HOLD→SELL 完整週期
2. 期權 Put Spread 開倉 + 到期結算
3. 正股止蝕/止賺觸發
4. 股+權同時持倉（組合）
5. 資金管理（唔超支）
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from strategies.live_signals import LiveSignalGenerator
from strategies.option_strategies.option_strategies import (
    OptionStrategy, CoveredCall, PutSpread, Straddle, Strangle
)
from config.stocks_config import TICKERS, NAME_MAP

# ══════════════════════════════════════════
# 測試配置
# ══════════════════════════════════════════
TEST_TICKERS = ["0700.HK", "3690.HK", "9988.HK", "2388.HK"]  # 騰訊、美團、阿里、中銀
INITIAL_CASH = 500_000       # 正股資金 HKD
OPTION_CAPITAL = 200_000     # 期權專用資金
CONTRACT_MULTIPLIER = 100
POSITION_PCT = 0.20          # 每筆正股佔 20%
HARD_STOP_LOSS = -0.08
TAKE_PROFIT = 0.15
OPTION_SCORE_THRESHOLD = 4.0  # 期權最低分數門檻
DATA_DIR = "data/historical"
TEST_START = "2025-01-02"
TEST_END = "2025-12-31"

# ══════════════════════════════════════════
# 模擬引擎
# ══════════════════════════════════════════

@dataclass
class SimPosition:
    ticker: str
    shares: int = 0
    avg_cost: float = 0.0
    entry_date: str = ""
    order_id: str = ""
    trailing_stop: float = 0.0

@dataclass
class SimOptionPosition:
    ticker: str
    strategy: str = ""           # "Covered Call" | "Put Spread" | "Straddle" | "Strangle"
    contracts: int = 0
    strike: float = 0.0
    strike2: float = 0.0         # 第二 strike (spread)
    premium: float = 0.0         # 總 premium
    cost: float = 0.0            # 總成本
    entry_date: str = ""
    expiry_date: str = ""
    order_id: str = ""
    score: float = 0.0

@dataclass
class TradeRecord:
    order_id: str
    date: str
    ticker: str
    action: str       # BUY/SELL/OPEN/CLOSE/EXPIRE/STOP_LOSS/TAKE_PROFIT
    reason: str
    price: float = 0
    shares: int = 0
    contracts: int = 0
    cost: float = 0
    revenue: float = 0
    pnl: float = 0
    pnl_pct: float = 0

@dataclass
class DailyState:
    date: str
    cash: float = 0
    option_cash: float = 0
    stock_positions: Dict[str, SimPosition] = field(default_factory=dict)
    option_positions: Dict[str, SimOptionPosition] = field(default_factory=dict)
    trades: List[TradeRecord] = field(default_factory=list)


class ComboSimulator:
    """股+權組合模擬器"""

    def __init__(self):
        self.cash = INITIAL_CASH
        self.option_cash = OPTION_CAPITAL
        self.stock_positions: Dict[str, SimPosition] = {}
        self.option_positions: Dict[str, SimOptionPosition] = {}
        self.trade_history: List[TradeRecord] = []
        self.daily_nav: List[Dict] = []
        self.gen = LiveSignalGenerator()
        self.order_counter = {}

    def _next_order_id(self, prefix="ORD") -> str:
        """生成柯打編號"""
        date = datetime.now().strftime('%Y%m%d')
        key = f"{prefix}_{date}"
        seq = self.order_counter.get(key, 0) + 1
        self.order_counter[key] = seq
        return f"{prefix}-{date}-{seq:03d}"

    def load_historical(self, ticker: str) -> Optional[pd.DataFrame]:
        """載入歷史數據"""
        pq = os.path.join(DATA_DIR, f"{ticker.replace('.','_')}.parquet")
        if not os.path.exists(pq):
            return None
        df = pd.read_parquet(pq)
        # 標準化欄位名
        cols = {c.lower(): c for c in df.columns}
        for lower in ['close', 'open', 'high', 'low']:
            if lower in cols and lower != cols[lower]:
                df[lower] = df[cols[lower]]
        df['Date'] = pd.to_datetime(df['Date'])
        return df

    def simulate_day(self, date: str, ticker: str, df: pd.DataFrame, row_idx: int):
        """模擬單日決策"""
        # 只看 row_idx 及之前嘅數據
        hist = df.iloc[:row_idx+1].copy()
        if len(hist) < 50:
            return  # 數據唔夠，跳過

        self.gen.load_historical(ticker, hist)
        signal = self.gen.check_signal(ticker)

        price = float(hist['close'].iloc[-1])
        name = NAME_MAP.get(ticker, ticker)

        # ── 正股邏輯 ──
        pos = self.stock_positions.get(ticker)

        if pos is not None:
            # 有倉位：檢查止蝕止賺
            pnl_pct = (price / pos.avg_cost - 1)
            trailing = self.gen.get_stop_level(ticker)

            sell_reason = None
            if pnl_pct <= HARD_STOP_LOSS:
                sell_reason = f"🛑 硬止蝕 ({pnl_pct*100:+.1f}%)"
            elif pnl_pct >= TAKE_PROFIT:
                sell_reason = f"💰 硬止賺 ({pnl_pct*100:+.1f}%)"
            elif trailing and price < trailing:
                sell_reason = f"📉 Trailing Stop ({price:.2f} < {trailing:.2f})"

            if sell_reason:
                self._close_stock(ticker, price, date, sell_reason)
                return

            if signal.signal == "SELL":
                self._close_stock(ticker, price, date, f"策略平倉: {signal.reason}")

        else:
            # 無倉位：檢查 BUY 信號
            if signal.signal == "BUY":
                alloc = self.cash * POSITION_PCT
                shares = int(alloc / price / 100) * 100
                if shares >= 100:
                    self._open_stock(ticker, price, shares, date, signal.reason)

                    # BUY 信號觸發 → 同時評估期權
                    if ticker not in self.option_positions:
                        self._eval_option(ticker, hist, price, date)

        # ── 期權到期檢查 ──
        self._check_option_expiry(ticker, price, date)

    def _open_stock(self, ticker, price, shares, date, reason):
        cost = shares * price
        self.cash -= cost
        trailing = self.gen.get_stop_level(ticker)
        order_id = self._next_order_id("ORD")
        self.stock_positions[ticker] = SimPosition(
            ticker=ticker, shares=shares, avg_cost=price,
            entry_date=date, order_id=order_id,
            trailing_stop=round(trailing, 2) if trailing else 0
        )
        self.trade_history.append(TradeRecord(
            order_id=order_id, date=date, ticker=ticker, action="BUY",
            reason=reason, price=price, shares=shares, cost=cost
        ))

    def _close_stock(self, ticker, price, date, reason):
        pos = self.stock_positions[ticker]
        revenue = pos.shares * price
        pnl = revenue - pos.shares * pos.avg_cost
        pnl_pct = (price / pos.avg_cost - 1)
        self.cash += revenue
        order_id = self._next_order_id("ORD")
        self.trade_history.append(TradeRecord(
            order_id=order_id, date=date, ticker=ticker, action="SELL",
            reason=reason, price=price, shares=pos.shares,
            revenue=revenue, pnl=round(pnl, 2), pnl_pct=round(pnl_pct*100, 1)
        ))
        del self.stock_positions[ticker]

    def _eval_option(self, ticker, df, price, date):
        """評估期權策略（只在有 BUY 信號且冇期權倉位時）"""
        # 計算市場條件
        returns = df['close'].pct_change().dropna()
        hv = float(returns.tail(20).std() * np.sqrt(252)) if len(returns) >= 20 else 0.3
        iv_rank = min(100, max(0, (hv - 0.15) / 0.40 * 100))  # 簡化 IV Rank
        otm_strike = round(price * 1.05 / 0.5) * 0.5
        cc = CoveredCall(price, otm_strike, days_to_expiry=30)
        cc_premium = cc.black_scholes_price('call')

        short_strike = round(price * 0.95 / 0.5) * 0.5
        long_strike = round(price * 0.90 / 0.5) * 0.5
        ps = PutSpread(price, short_strike, long_strike, days_to_expiry=30)
        ps_short = ps.black_scholes_price('put')
        ps_long = OptionStrategy(price, long_strike, 30).black_scholes_price('put')
        ps_credit = ps_short - ps_long
        ps_max_loss = (short_strike - long_strike) - ps_credit

        # 簡化 scoring
        strategies = [
            {"name": "Put Spread", "score": 5.0 + iv_rank * 0.03,
             "credit": ps_credit, "max_loss": ps_max_loss,
             "short_strike": short_strike, "long_strike": long_strike},
            {"name": "Covered Call", "score": 4.0 + iv_rank * 0.02,
             "premium": cc_premium, "strike": otm_strike},
        ]
        best = max(strategies, key=lambda x: x["score"])

        if best["score"] < OPTION_SCORE_THRESHOLD:
            return

        order_id = self._next_order_id("OPT")
        expiry = (datetime.strptime(date, '%Y-%m-%d') + timedelta(days=30)).strftime('%Y-%m-%d')

        if best["name"] == "Put Spread" and ps_credit > 0:
            contracts = min(5, int(self.option_cash * 0.15 / (best["max_loss"] * CONTRACT_MULTIPLIER)))
            if contracts < 1:
                return
            net = ps_credit * contracts * CONTRACT_MULTIPLIER
            self.option_cash += net
            self.option_positions[ticker] = SimOptionPosition(
                ticker=ticker, strategy="Put Spread", contracts=contracts,
                strike=short_strike, strike2=long_strike, premium=round(net, 2),
                cost=0, entry_date=date, expiry_date=expiry, order_id=order_id,
                score=round(best["score"], 1)
            )
            self.trade_history.append(TradeRecord(
                order_id=order_id, date=date, ticker=ticker, action="OPEN",
                reason=f"Put Spread @ {short_strike}/{long_strike} | score={best['score']:.1f} | net_credit={net:.0f}",
                contracts=contracts
            ))

        elif best["name"] == "Covered Call":
            contracts = min(5, int(self.option_cash * 0.20 / (price * CONTRACT_MULTIPLIER)))
            if contracts < 1:
                return
            prem = cc_premium * contracts * CONTRACT_MULTIPLIER
            cost = contracts * price * CONTRACT_MULTIPLIER
            self.option_cash -= cost
            self.option_positions[ticker] = SimOptionPosition(
                ticker=ticker, strategy="Covered Call", contracts=contracts,
                strike=otm_strike, premium=round(prem, 2), cost=round(cost, 2),
                entry_date=date, expiry_date=expiry, order_id=order_id,
                score=round(best["score"], 1)
            )
            self.trade_history.append(TradeRecord(
                order_id=order_id, date=date, ticker=ticker, action="OPEN",
                reason=f"Covered Call @ {otm_strike} | score={best['score']:.1f} | premium={prem:.0f}",
                contracts=contracts, cost=cost
            ))

    def _check_option_expiry(self, ticker, price, date):
        """檢查期權到期"""
        if ticker not in self.option_positions:
            return
        pos = self.option_positions[ticker]
        if datetime.strptime(date, '%Y-%m-%d') < datetime.strptime(pos.expiry_date, '%Y-%m-%d'):
            return

        name = NAME_MAP.get(ticker, ticker)
        order_id = pos.order_id

        if pos.strategy == "Put Spread":
            if price >= pos.strike:
                # 價格高於 short strike → 全部到期作廢 → 賺 premium
                pnl = pos.premium
                self.trade_history.append(TradeRecord(
                    order_id=order_id, date=date, ticker=ticker, action="EXPIRE",
                    reason=f"到期作廢（價 {price:.1f} > short {pos.strike}）→ 賺 premium",
                    pnl=round(pnl, 2), pnl_pct=round(pnl/max(pos.cost, 1)*100, 1)
                ))
            else:
                # 價格跌破 short strike → 虧損
                loss = (pos.strike - pos.strike2 - pos.premium / (pos.contracts * CONTRACT_MULTIPLIER)) * pos.contracts * CONTRACT_MULTIPLIER
                self.trade_history.append(TradeRecord(
                    order_id=order_id, date=date, ticker=ticker, action="EXPIRE",
                    reason=f"到期虧損（價 {price:.1f} < short {pos.strike}）",
                    pnl=round(-loss, 2), pnl_pct=round(-loss/max(pos.cost, 1)*100, 1)
                ))
                self.option_cash -= loss

        elif pos.strategy == "Covered Call":
            if price > pos.strike:
                stock_pnl = (pos.strike - price) * pos.contracts * CONTRACT_MULTIPLIER
                total = pos.premium + stock_pnl
            else:
                stock_pnl = 0
                total = pos.premium
            self.option_cash += pos.cost + total
            self.trade_history.append(TradeRecord(
                order_id=order_id, date=date, ticker=ticker, action="EXPIRE",
                reason=f"Covered Call 到期 → premium+{pos.premium:.0f} stock_pnl={stock_pnl:.0f}",
                pnl=round(total, 2)
            ))

        del self.option_positions[ticker]

    def calc_nav(self, date: str, prices: Dict[str, float]):
        """計算當日 NAV"""
        stock_value = sum(
            pos.shares * prices.get(ticker, pos.avg_cost)
            for ticker, pos in self.stock_positions.items()
        )
        option_value = self.option_cash  # 簡化：未到期期權用成本計
        total = self.cash + stock_value + option_value
        self.daily_nav.append({
            "date": date,
            "cash": round(self.cash, 2),
            "stock_value": round(stock_value, 2),
            "option_value": round(option_value, 2),
            "total_nav": round(total, 2),
            "stock_positions": len(self.stock_positions),
            "option_positions": len(self.option_positions),
        })
        return total

    def run(self):
        """跑完整模擬"""
        print("=" * 60)
        print("  股+權組合 E2E 測試（歷史數據）")
        print(f"  期間: {TEST_START} → {TEST_END}")
        print(f"  標的: {TEST_TICKERS}")
        print(f"  正股本金: HKD {INITIAL_CASH:,} | 期權本金: HKD {OPTION_CAPITAL:,}")
        print("=" * 60)

        # 載入數據
        data = {}
        for ticker in TEST_TICKERS:
            df = self.load_historical(ticker)
            if df is not None:
                mask = (df['Date'] >= TEST_START) & (df['Date'] <= TEST_END)
                data[ticker] = df[mask].reset_index(drop=True)
                print(f"  ✅ {NAME_MAP.get(ticker, ticker)}: {len(data[ticker])} 日數據")
            else:
                print(f"  ❌ {ticker}: 無數據")

        if not data:
            print("\n❌ 無可用數據，終止測試")
            return

        # 逐日模擬
        all_dates = sorted(set(
            d for df in data.values() for d in df['Date'].dt.strftime('%Y-%m-%d')
        ))

        print(f"\n🔄 模擬 {len(all_dates)} 個交易日...")
        prev_date = ""
        for date in all_dates:
            if date == prev_date:
                continue
            prev_date = date

            prices = {}
            for ticker, df in data.items():
                row = df[df['Date'].dt.strftime('%Y-%m-%d') == date]
                if len(row) > 0:
                    prices[ticker] = float(row['close'].iloc[-1])
                    idx = row.index[0]
                    self.simulate_day(date, ticker, df, idx)

            self.calc_nav(date, prices)

        # ══════════════════════════════════
        # 結果分析
        # ══════════════════════════════════
        self._print_report()

    def _print_report(self):
        print("\n" + "=" * 60)
        print("  📊 測試結果報告")
        print("=" * 60)

        # NAV 分析
        if not self.daily_nav:
            print("  ❌ 無 NAV 數據")
            return

        nav_series = pd.DataFrame(self.daily_nav)
        nav_series.set_index('date', inplace=True)

        initial = INITIAL_CASH + OPTION_CAPITAL
        final = nav_series['total_nav'].iloc[-1]
        total_return = (final / initial - 1) * 100
        max_dd = ((nav_series['total_nav'].cummax() - nav_series['total_nav']) / nav_series['total_nav'].cummax()).max() * 100

        # Sharpe (年化)
        daily_returns = nav_series['total_nav'].pct_change().dropna()
        sharpe = float(daily_returns.mean() / daily_returns.std() * np.sqrt(252)) if len(daily_returns) > 1 and daily_returns.std() > 0 else 0

        print(f"\n  💰 總資金: HKD {initial:,}")
        print(f"  📈 最終 NAV: HKD {final:,.0f}")
        print(f"  {'🟢' if total_return > 0 else '🔴'} 總回報: {total_return:+.1f}%")
        print(f"  📉 MaxDD: {max_dd:.1f}%")
        print(f"  📊 Sharpe: {sharpe:.2f}")

        # 交易統計
        stock_trades = [t for t in self.trade_history if t.order_id.startswith("ORD")]
        option_trades = [t for t in self.trade_history if t.order_id.startswith("OPT")]
        buys = [t for t in stock_trades if t.action == "BUY"]
        sells = [t for t in stock_trades if t.action == "SELL"]
        stop_losses = [t for t in sells if "止蝕" in t.reason]
        take_profits = [t for t in sells if "止賺" in t.reason]
        strategy_exits = [t for t in sells if "策略平倉" in t.reason]

        print(f"\n  📋 正股交易: {len(buys)} 買 / {len(sells)} 賣")
        print(f"    止蝕: {len(stop_losses)} | 止賺: {len(take_profits)} | 策略平倉: {len(strategy_exits)}")
        print(f"  📋 期權交易: {len(option_trades)} 筆")

        # 正股盈虧
        stock_pnl = sum(t.pnl for t in sells)
        winning = [t for t in sells if t.pnl > 0]
        print(f"  📊 正股已實現 P&L: HKD {stock_pnl:+,.0f} ({len(winning)}/{len(sells)} 賺)")

        # 期權盈虧
        option_pnl = self.option_cash - OPTION_CAPITAL
        print(f"  📊 期權已實現 P&L: HKD {option_pnl:+,.0f}")

        # 未平倉
        if self.stock_positions:
            print(f"\n  📌 未平正股:")
            for t, pos in self.stock_positions.items():
                name = NAME_MAP.get(t, t)
                print(f"    {name}: {pos.shares}股 @ HKD{pos.avg_cost:.2f} (entry: {pos.entry_date})")
        if self.option_positions:
            print(f"  📌 未平期權:")
            for t, pos in self.option_positions.items():
                name = NAME_MAP.get(t, t)
                print(f"    {name}: {pos.strategy} {pos.contracts}張 @ {pos.strike} (到期: {pos.expiry_date})")

        # 最近 5 筆交易
        print(f"\n  📜 最近交易:")
        for t in self.trade_history[-5:]:
            emoji = {"BUY": "🟢", "SELL": "🔴", "OPEN": "🟡", "EXPIRE": "⏰"}.get(t.action, "•")
            print(f"    {t.date} {emoji} [{t.order_id}] {NAME_MAP.get(t.ticker, t.ticker)} {t.action}: {t.reason[:60]}")

        # 資金檢查
        print(f"\n  💵 正股現金: HKD {self.cash:,.0f}")
        print(f"  💵 期權現金: HKD {self.option_cash:,.0f}")
        print(f"  {'✅' if self.cash >= 0 and self.option_cash >= 0 else '❌'} 資金充足檢查")

        # 通過門檻
        print(f"\n  {'='*40}")
        passed = []
        passed.append(("回報 > 0%", total_return > 0))
        passed.append(("MaxDD < 30%", max_dd < 30))
        passed.append(("無負現金", self.cash >= 0 and self.option_cash >= 0))
        passed.append(("有交易發生", len(self.trade_history) > 0))

        for name, ok in passed:
            print(f"  {'✅' if ok else '❌'} {name}")

        all_pass = all(ok for _, ok in passed)
        print(f"\n  {'🎉 全部通過！' if all_pass else '⚠️ 有項目未通過'}")


if __name__ == "__main__":
    sim = ComboSimulator()
    sim.run()

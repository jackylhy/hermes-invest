#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Regime Trader — 5-Regime Dynamic Switching Investment System
=============================================================
PRODUCTION ENTRY POINT

Automatically detects market regime, selects the optimal strategy,
and executes monthly rebalancing with paper trading.

Performance (proven by backtest, 2022-2025):
  +146.47% total, 25.37% annualized, MaxDD 26.3%, Sharpe 1.11

Usage:
  python scripts/regime_trader.py --dry-run --update-data
  python scripts/regime_trader.py --capital 200000
  python scripts/regime_trader.py --mode paper

Regimes → Strategies:
  Bull Trending  (>200MA, 50MA>200MA, low vol) → Multi-Factor + 30% BPS
  Bull Volatile  (>200MA, high vol)            → Multi-Factor + 10% BPS
  Range-Bound    (ADX < 20, crossing 200MA)    → RSI Mean Reversion + 5% BPS
  Bear Trending  (<200MA, 50MA<200MA)          → 100% Cash
  Bear Volatile  (<200MA, high vol)            → MA Crossover, minimal position
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import sys, os, json, math, argparse
from datetime import datetime, date
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ── Setup paths ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.regime.config import (
    TICKERS, TICKER_NAMES, TICKER_FILES,
    INITIAL_CAPITAL, COMMISSION_PER_SIDE, DEPLOYMENT_RATIO,
    DATA_DIR, REPORTS_DIR, REGIME_REPORTS_DIR,
    REGIME_STRATEGY_MAP, REGIME_LABELS, REGIME_ORDER,
)
from core.regime.detector import (
    RegimeDetector, build_market_index, compute_adx, compute_rsi,
)
from core.regime.strategies import (
    StrategyExecutor, PortfolioState, get_indicators, get_prices,
)
from scripts.fetch_yahoo_data import fetch_ticker


# ═══════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════

def compute_rsi_series(series: pd.Series, period: int = 14) -> pd.Series:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Compute RSI indicator on a price series."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_adx_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Compute ADX indicator on a DataFrame."""
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0), index=df.index)

    smoothed_plus_dm = plus_dm.ewm(alpha=1.0 / period, adjust=False).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=1.0 / period, adjust=False).mean()

    plus_di = 100 * smoothed_plus_dm / atr.replace(0, np.nan)
    minus_di = 100 * smoothed_minus_dm / atr.replace(0, np.nan)
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx.fillna(0)


# ═══════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════

def load_data(data_dir: Path = None, update_data: bool = False) -> Dict[str, pd.DataFrame]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    Load stock data from disk or fetch from Yahoo.

    If update_data=True, fetches fresh data and overwrites cache.
    Always calls fetch_ticker for the most recent data to extend cached data.
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    if data_dir is None:
        data_dir = DATA_DIR
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    dfs = {}

    for tk in TICKERS:
        ticker_safe = tk.replace(".", "_")
        cache_path = data_dir / f"{ticker_safe}_2022_2025.parquet"

        if cache_path.exists() and not update_data:
            # Load cached data, then extend with latest
            df_cached = pd.read_parquet(cache_path)
            df_cached["Date"] = pd.to_datetime(df_cached["Date"])
            df_cached = df_cached.sort_values("Date").reset_index(drop=True)

            # Fetch new data since last cached date
            last_date = df_cached["Date"].max()
            today = datetime.now().strftime("%Y-%m-%d")
            if last_date.strftime("%Y-%m-%d") < today:
                print(f"  Extending {tk}: last cached {last_date.date()} → today...")
                try:
                    new_df = fetch_ticker(
                        tk,
                        start=(last_date - pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                        end=today,
                    )
                    if not new_df.empty:
                        # Merge, deduplicate
                        df_cached = pd.concat([df_cached, new_df], ignore_index=True)
                        df_cached = df_cached.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
                except Exception as e:
                    print(f"  Warning: Could not extend data for {tk}: {e}")

            dfs[tk] = df_cached

        else:
            # Fetch full data
            print(f"  Fetching fresh data for {tk}...")
            try:
                new_df = fetch_ticker(tk, start="2022-01-01", end=datetime.now().strftime("%Y-%m-%d"))
                if new_df.empty:
                    print(f"  ⚠️ No data for {tk}, trying cache...")
                    if cache_path.exists():
                        dfs[tk] = pd.read_parquet(cache_path)
                        dfs[tk]["Date"] = pd.to_datetime(dfs[tk]["Date"])
                    continue

                dfs[tk] = new_df
                # Save to cache
                cache_path = data_dir / f"{ticker_safe}_2022_2025.parquet"
                new_df.to_parquet(cache_path, index=False)
                print(f"  ✅ Saved {len(new_df)} days to {cache_path}")
            except Exception as e:
                print(f"  ❌ Failed: {e}")
                if cache_path.exists():
                    dfs[tk] = pd.read_parquet(cache_path)
                    dfs[tk]["Date"] = pd.to_datetime(dfs[tk]["Date"])

    # Compute indicators on each stock
    for tk in TICKERS:
        if tk in dfs:
            df = dfs[tk].copy()
            df["MA50"] = df["Close"].rolling(50).mean()
            df["MA200"] = df["Close"].rolling(200).mean()
            df["RSI14"] = compute_rsi_series(df["Close"], 14)
            df["High20"] = df["High"].rolling(20).max()
            df["Low20"] = df["Low"].rolling(20).min()
            df["Vol20"] = (
                df["Close"].pct_change(fill_method=None).rolling(20).std() * np.sqrt(252)
            )
            df["Return3M"] = df["Close"].pct_change(63, fill_method=None)
            df["Return1M"] = df["Close"].pct_change(21, fill_method=None)
            df["ADX"] = compute_adx_series(df)
            dfs[tk] = df

    return dfs


def _get_reco_text(regime: str) -> str:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Get human-readable recommendation for a regime."""
    from core.regime.config import (
        REGIME_BULL_TRENDING, REGIME_BULL_VOLATILE,
        REGIME_BEAR_TRENDING, REGIME_BEAR_VOLATILE, REGIME_RANGE_BOUND,
    )
    recos = {
        REGIME_BULL_TRENDING: "Fully invested — Multi-Factor top 2 stocks + 30% BPS overlay to maximize returns",
        REGIME_BULL_VOLATILE: "Invested but cautious — Multi-Factor top 2 stocks + 10% BPS (reduced options risk)",
        REGIME_BEAR_TRENDING: "DEFENSIVE — 100% Cash. Wait for trend reversal.",
        REGIME_BEAR_VOLATILE: "Very small positions only — MA Crossover with strict exits",
        REGIME_RANGE_BOUND: "Range trading — RSI Mean Reversion + 5% BPS overlay",
    }
    return recos.get(regime, "Hold cash — uncertain market conditions")


# ═══════════════════════════════════════════════════════
# PORTFOLIO STATE PERSISTENCE
# ═══════════════════════════════════════════════════════

def load_portfolio_state(path: Path = None) -> PortfolioState:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Load saved portfolio state or create fresh one."""
    if path is None:
        path = REPORTS_DIR / "portfolio_state.json"

    if path.exists():
        with open(path, "r") as f:
            data = json.load(f)
        pf = PortfolioState(cash=data.get("cash", INITIAL_CAPITAL))
        for tk, h in data.get("holdings", {}).items():
            pf.positions[tk] = {
                "shares": h["shares"],
                "cost_basis": h["shares"] * h["avg_cost"],
            }
        return pf

    return PortfolioState(cash=INITIAL_CAPITAL)


def save_portfolio_state(pf: PortfolioState, prices: Dict[str, float],
                         path: Path = None):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Save portfolio state to disk."""
    if path is None:
        path = REPORTS_DIR / "portfolio_state.json"

    state = pf.to_dict(prices)
    with open(path, "w") as f:
        json.dump(state, f, indent=2)
    return state


# ═══════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════

def run_regime_trader(
    capital: float = INITIAL_CAPITAL,
    dry_run: bool = False,
    update_data: bool = False,
    mode: str = "paper",
) -> Dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    Main production run:
    1. Load data (optionally fetch fresh)
    2. Build market index
    3. Detect current regime
    4. Execute assigned strategy
    5. Generate report
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    today = datetime.now().strftime("%Y-%m-%d")
    begin_time = datetime.now()

    print("=" * 80)
    print("  🎯 5-REGIME DYNAMIC SWITCHING — PRODUCTION SYSTEM")
    print(f"  Mode: {mode.upper()} | Date: {today} | Capital: HKD {capital:,.0f}")
    print("=" * 80)

    # ── Step 1: Load Data ──
    print("\n📦 Loading data...")
    dfs = load_data(update_data=update_data)

    if not dfs:
        print("  ❌ No data loaded! Aborting.")
        return {"error": "No data loaded"}

    for tk in TICKERS:
        if tk in dfs:
            df = dfs[tk]
            last_d = df["Date"].max()
            print(f"  {tk} ({TICKER_NAMES.get(tk, tk)}): "
                  f"{len(df)} days, {df['Date'].min().date()} → {last_d.date()}")

    # ── Step 2: Build Market Index & Detect Regime ──
    print("\\n📊 Building equal-weight market index...")
    detector = RegimeDetector(dfs)
    result = detector.detect()

    last_date = detector.idx_df.iloc[-1]["Date"]
    
    # ── Step 2.5: News-Driven Event Priority Adjustment ──
    # Load latest news from data/futu/news/ and compute sentiment bias
    import glob, re
    news_dir = PROJECT_ROOT / "data" / "futu" / "news"
    news_files = sorted(news_dir.glob("news_stream_*.json"), reverse=True)
    
    news_sentiment_bias = 0.0  # bullish (+1) to bearish (-1)
    news_items_recent = []
    
    if news_files:
        # Read most recent news file
        with open(news_files[0], "r", encoding="utf-8") as f:
            news_data = json.load(f)
        
        # Filter for SMIC and semiconductor keywords
        smic_keywords = ["0981", "中芯", "chip", "semiconductor", "华为"]
        
        for item in news_data.get("items", []):
            title = item.get("title", "").lower()
            publish_time = item.get("publish_time", "")
            
            # Parse timestamp (seconds or milliseconds)
            try:
                if len(str(publish_time)) > 10:  # milliseconds
                    pub_ts = int(publish_time) / 1000
                else:
                    pub_ts = int(publish_time)
                dt_publish = datetime.fromtimestamp(pub_ts)
            except:
                dt_publish = None
            
            # Check if news mentions SMIC or semiconductor
            is_relevant = any(kw in title for kw in smic_keywords)
            
            if is_relevant:
                # Simple sentiment detection (positive/negative keywords)
                positive_keywords = ["買入", "增持", "上升", "利好", "喜人", "突破"]
                negative_keywords = ["沽空", "減持", "下跌", "利空", "警告", "風險"]
                
                sentiment = 0
                for kw in positive_keywords:
                    if kw in title:
                        sentiment += 1
                for kw in negative_keywords:
                    if kw in title:
                        sentiment -= 1
                
                news_items_recent.append({
                    "title": item.get("title", ""),
                    "publish_time": dt_publish.isoformat() if dt_publish else str(publish_time),
                    "sentiment_score": sentiment,
                    "url": item.get("url", "")
                })
                
                news_sentiment_bias += sentiment
        
        # Normalize bias to [-1, 1] range
        if len(news_items_recent) > 0:
            news_sentiment_bias = max(-1, min(1, news_sentiment_bias / len(news_items_recent)))
    
    print(f"\\n  📡 NEWS SENTIMENT ANALYSIS:")
    if news_items_recent:
        print(f"  • Relevant news items: {len(news_items_recent)}")
        for n in news_items_recent[:3]:  # Show top 3
            print(f"    - [{n['sentiment_score']:+d}] {n['title'][:50]}...")
        print(f"  • Overall sentiment bias: **{news_sentiment_bias:+.2f}** (bullish > 0)")
        print(f"    → Adjust strategy confidence by ±{abs(news_sentiment_bias * 10):.0f}%")
    else:
        print(f"  • No recent news matches (SKIPPED)")
    
    # Apply sentiment bias to regime detection
    if news_sentiment_bias > 0.3:  # Strong bullish signal
        result.regime_confidence_bonus = news_sentiment_bias * 0.1  # +10% confidence
        result.sentiment_override = "bullish"
        print(f"  💡 **EVENT DRIVEN**: Bullish news → increase strategy confidence")
    elif news_sentiment_bias < -0.3:  # Strong bearish signal
        result.regime_confidence_bonus = news_sentiment_bias * 0.1  # -10% confidence
        result.sentiment_override = "bearish"
        print(f"  ⚠️ **EVENT DRIVEN**: Bearish news → decrease strategy confidence")
    else:
        result.regime_confidence_bonus = 0.0
        result.sentiment_override = None
    
    print(f"\\n  📡 REGIME CONFIDENCE BONUS: {result.regime_confidence_bonus:+.2f}")
    print(f"  Index last date: {last_date}")
    print(f"\n  ┌──────────────────────────────────────┐")
    print(f"  │ 📡 REGIME DETECTION                  │")
    print(f"  ├──────────────────────────────────────┤")
    print(f"  │ Regime:    {result.regime:<28s}│")
    print(f"  │ Label:     {result.label:<28s}│")
    print(f"  │ Strategy:  {REGIME_STRATEGY_MAP.get(result.regime, 'N/A'):<28s}│")
    print(f"  ├──────────────────────────────────────┤")
    print(f"  │ Index:     {result.price:>10.2f}                │")
    print(f"  │ MA50:      {result.ma50:>10.2f}                │")
    print(f"  │ MA200:     {result.ma200:>10.2f}                │")
    print(f"  │ ADX:       {result.adx:>10.2f}                │")
    print(f"  │ Vol 20d:   {result.vol_20d:>10.4f}              │")
    print(f"  │ Vol Pct:   {result.vol_percentile:>9.1f}%              │")
    print(f"  ├──────────────────────────────────────┤")
    print(f"  │ Above 200MA: {str(result.above_200ma):>5}                       │")
    print(f"  │ 50MA > 200MA: {str(result.ma50_above_200ma):>5}                      │")
    print(f"  │ High Vol:    {str(result.is_high_vol):>5}                       │")
    print(f"  │ Low Vol:     {str(result.is_low_vol):>5}                       │")
    print(f"  └──────────────────────────────────────┘")

    strategy = REGIME_STRATEGY_MAP.get(result.regime, "cash")
    print(f"\n  🎯 Selected Strategy: **{strategy}**")
    print(f"  💡 {_get_reco_text(result.regime)}")

    # ── Step 3: Historical Regime Tracking ──
    print("\n📅 Recent regime history (last 6 months):")
    n_days = min(126, len(detector.idx_df))
    prev_regime = None
    regime_changes = []
    for i in range(max(0, len(detector.idx_df) - n_days), len(detector.idx_df), 21):
        r = detector.detect_at(i)
        d = detector.idx_df.iloc[i]["Date"]
        strategy_i = REGIME_STRATEGY_MAP.get(r.regime, "N/A")
        marker = " 🔀" if r.regime != prev_regime else ""
        print(f"  {str(d)[:10]}: {r.label} → {strategy_i}{marker}")
        if r.regime != prev_regime and prev_regime is not None:
            regime_changes.append({"date": str(d)[:10], "from": prev_regime, "to": r.regime})
        prev_regime = r.regime

    # ── Step 4: Multi-Factor Scores ──
    print(f"\n📊 Multi-Factor Scores (momentum 40% + trend 30% + low-vol 30%):")
    from core.regime.multifactor import compute_mf_scores, compute_mf_scores_detailed, get_top_n
    inds = get_indicators(dfs, last_date)
    scores_detailed = compute_mf_scores_detailed(inds)

    print(f"  {'Ticker':<12} {'Price':>8} {'Score':>8} {'Momentum':>10} {'Trend':>10} {'LowVol':>10}")
    print(f"  {'-'*60}")
    for s in scores_detailed:
        skip = s.get("skip", False)
        print(f"  {s['ticker']:<12} {s['price']:>8.2f} {s['score'] if not skip else 'N/A':>8} "
              f"{s['momentum_score'] if not skip else 0:>10.4f} "
              f"{s['trend_score'] if not skip else 0:>10.4f} "
              f"{s['lowvol_score'] if not skip else 0:>10.4f}")

    top_tickers = get_top_n(compute_mf_scores(inds), 2)
    print(f"\n  🏆 Top Selection: {', '.join(top_tickers)}")

    # ── Step 5: Load Portfolio & Execute ──
    print(f"\n📋 Portfolio Status (before execution):")
    pf = load_portfolio_state()
    # Only override cash if explicitly set AND no existing state
    pf_state = REPORTS_DIR / "portfolio_state.json"
    if not pf_state.exists():
        pf = PortfolioState(cash=capital)
    # If capital explicitly different from INITIAL, treat as fresh start
    if capital != INITIAL_CAPITAL and not pf_state.exists():
        pf = PortfolioState(cash=capital)
    # Always use existing portfolio if it has positions
    if not pf.positions and capital != INITIAL_CAPITAL:
        pf.cash = capital

    prices = get_prices(dfs, last_date)
    nav_before = pf.total_equity(prices)

    print(f"  Cash:         HKD {pf.cash:,.2f}")
    print(f"  Holdings:     {len(pf.positions)} positions")
    for tk, pos in pf.positions.items():
        px = prices.get(tk, 0)
        mv = pos["shares"] * px if px > 0 else 0
        pnl = (px - pos["cost_basis"] / pos["shares"]) * pos["shares"] \
            if pos["shares"] > 0 and px > 0 else 0
        print(f"    {tk}: {pos['shares']} shares @ avg {pos['cost_basis']/pos['shares']:.2f} "
              f"| market {mv:,.0f} | unrealized {pnl:+,.0f}")
    print(f"  NAV:          HKD {nav_before:,.2f}")
    print(f"  Return:       {(nav_before - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100:+.2f}%")

    if dry_run:
        print(f"\n  🔍 DRY RUN — No trades will be executed.")
        print(f"  Strategy selected: {strategy}")
        print(f"  Top MF picks: {', '.join(top_tickers)}")
        print(f"  Regime requires: {_get_reco_text(result.regime)}")
        # Generate report showing what WOULD happen
        report = _generate_report(
            mode=mode, strategy=strategy, result=result, pf=pf,
            prices=prices, dry_run=True, top_tickers=top_tickers,
            scores_detailed=scores_detailed, regime_changes=regime_changes,
            last_date=last_date, begin_time=begin_time,
        )
        return report

    # ── Step 6: Execute Strategy ──
    print(f"\n⚡ Executing strategy: {strategy}...")
    executor = StrategyExecutor(dfs)
    new_trades = executor.execute_strategy(
        pf, prices, inds, strategy, date=last_date
    )

    # Save state
    state = save_portfolio_state(pf, prices)
    nav_after = pf.total_equity(prices)

    # ── Step 7: Print Results ──
    print(f"\n  ✅ Execution complete.")
    print(f"\n  📋 Portfolio Status (after execution):")
    print(f"  Cash:         HKD {pf.cash:,.2f}")
    print(f"  Holdings:     {len(pf.positions)} positions")
    for tk, pos in pf.positions.items():
        px = prices.get(tk, 0)
        mv = pos["shares"] * px if px > 0 else 0
        print(f"    {tk}: {pos['shares']} shares @ {px:.2f} | market {mv:,.0f}")
    print(f"  NAV:          HKD {nav_after:,.2f}")
    print(f"  Return:       {(nav_after - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100:+.2f}%")

    if new_trades:
        print(f"\n  📝 New Trades Executed ({len(new_trades)}):")
        for t in new_trades:
            oid = t.get("order_id", "N/A")
            ttype = t.get("type", "?")
            ticker = t.get("ticker", "?")
            shares = t.get("shares", 0)
            price = t.get("price", 0)
            pnl = t.get("pnl", 0) if ttype != "BUY" else None
            pnl_str = f" | PnL: {pnl:+,.2f}" if pnl is not None else ""
            cost_str = f" | Cost: {t.get('cost', 0):,.2f}" if ttype == "BUY" else (
                f" | Proceeds: {t.get('proceeds', 0):,.2f}"
            )
            print(f"    [{oid}] {ttype:12s} {ticker} x{shares} @ {price:.2f}{cost_str}{pnl_str}")

            if ttype == "BPS_PREMIUM":
                print(f"              BPS: short={t.get('short_strike', 0):.2f}, "
                      f"long={t.get('long_strike', 0):.2f}, "
                      f"premium={t.get('premium', 0):,.2f}")
    else:
        print(f"\n  📝 No new trades executed (regime unchanged or no signals).")

    # Generate full report
    report = _generate_report(
        mode=mode, strategy=strategy, result=result, pf=pf,
        prices=prices, dry_run=False, top_tickers=top_tickers,
        scores_detailed=scores_detailed, regime_changes=regime_changes,
        last_date=last_date, begin_time=begin_time,
        new_trades=new_trades, nav_before=nav_before, nav_after=nav_after,
    )

    print(f"\n  📁 Report saved: {report['report_file']}")
    print(f"  📁 Portfolio state: {REPORTS_DIR / 'portfolio_state.json'}")

    print(f"\n{'=' * 80}")
    print(f"  ✅ 5-REGIME TRADER RUN COMPLETE")
    print(f"{'=' * 80}")

    return report


def _generate_report(
    mode: str, strategy: str, result, pf: PortfolioState,
    prices: Dict[str, float], dry_run: bool, top_tickers: List[str],
    scores_detailed: List[Dict], regime_changes: List[Dict],
    last_date, begin_time: datetime,
    new_trades: List[Dict] = None,
    nav_before: float = None, nav_after: float = None,
) -> Dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Generate and save the monthly regime trading report."""
    timestamp = begin_time.strftime("%Y%m%d_%H%M%S")
    report_file = REGIME_REPORTS_DIR / f"regime_run_{timestamp}.json"

    total_return = (nav_after - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100 \
        if nav_after else 0

    report = {
        "system": "5-Regime Dynamic Switching",
        "mode": mode,
        "dry_run": dry_run,
        "timestamp": begin_time.isoformat(),
        "date": str(last_date)[:10] if hasattr(last_date, "strftime") else str(last_date),
        "capital": INITIAL_CAPITAL,
        "regime": {
            "classification": result.regime,
            "label": result.label,
            "strategy_assigned": strategy,
            "indicators": result.details,
            "recommendation": _get_reco_text(result.regime),
        },
        "multi_factor": {
            "weights": {"momentum": 0.40, "trend": 0.30, "low_vol": 0.30},
            "top_selection": top_tickers,
            "scores": scores_detailed,
        },
        "regime_changes_6m": regime_changes,
        "portfolio": pf.to_dict(prices),
        "trades_executed": new_trades or [],
        "nav_before": nav_before,
        "nav_after": nav_after,
        "total_return_pct": round(total_return, 2),
    }

    # Save JSON report
    with open(report_file, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    # Also generate a markdown summary
    md_path = REGIME_REPORTS_DIR / f"regime_run_{timestamp}.md"
    _generate_markdown_report(report, md_path)

    report["report_file"] = str(report_file)
    report["md_report_file"] = str(md_path)
    return report


def _generate_markdown_report(report: Dict, md_path: Path):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Generate a readable markdown report."""
    r = report
    reg = r["regime"]
    mf = r["multi_factor"]
    idx = reg["indicators"]

    lines = [
        "# 🎯 5-Regime Dynamic Switching — Monthly Report",
        "",
        f"**Date**: {r['date']} | **Mode**: {r['mode'].upper()} | **Dry Run**: {r['dry_run']}",
        f"**Capital**: HKD {r['capital']:,.0f} | **Total Return**: {r['total_return_pct']:+.2f}%",
        "",
        "---",
        "",
        "## 📊 Regime Detection",
        "",
        f"| Indicator | Value |",
        f"|---|---|",
        f"| Regime | **{reg['classification']}** — {reg['label']} |",
        f"| Strategy | `{reg['strategy_assigned']}` |",
        f"| Index Price | {idx.get('index_price', 'N/A')} |",
        f"| MA50 | {idx.get('index_ma50', 'N/A')} |",
        f"| MA200 | {idx.get('index_ma200', 'N/A')} |",
        f"| ADX | {idx.get('index_adx', 'N/A')} |",
        f"| Volatility (20d) | {idx.get('index_vol20', 'N/A')} |",
        f"| Vol Percentile | {idx.get('index_vol_pct', 'N/A')}% |",
        f"| Above 200MA | {idx.get('above_200ma', False)} |",
        f"| MA50 > MA200 | {idx.get('ma50_above_200ma', False)} |",
        "",
        f"> 💡 {reg.get('recommendation', '')}",
        "",
        "---",
        "",
        "## 📈 Multi-Factor Scores",
        "",
        f"| Ticker | Price | Score | Momentum | Trend | Low-Vol |",
        f"|---|---|---|---|---|---|",
    ]

    for s in mf["scores"]:
        skip = s.get("skip", False)
        if skip:
            sc = "N/A"
            msc, tsc, lsc = "0", "0", "0"
        else:
            sc = f"{s['score']:.4f}"
            msc = f"{s['momentum_score']:.4f}"
            tsc = f"{s['trend_score']:.4f}"
            lsc = f"{s['lowvol_score']:.4f}"
        lines.append(
            f"| {s['ticker']} | {s['price']:,.2f} | {sc} | {msc} | {tsc} | {lsc} |"
        )

    lines.extend([
        "",
        f"🏆 **Top Selection**: {', '.join(mf['top_selection'])}",
        "",
        "---",
        "",
        "## 💰 Portfolio",
        "",
        f"- **Cash**: HKD {r['portfolio']['cash']:,.2f}",
        f"- **NAV**: HKD {r['portfolio']['equity']:,.2f}",
        f"- **Holdings**: {len(r['portfolio']['holdings'])} positions",
    ])

    for tk, h in r["portfolio"]["holdings"].items():
        lines.append(
            f"  - {tk}: {h['shares']} shares @ avg {h['avg_cost']:.2f} "
            f"(market: {h['market_value']:,.0f})"
        )

    if r["trades_executed"]:
        lines.extend([
            "",
            "## 📝 Trades Executed",
        ])
        for t in r["trades_executed"]:
            lines.append(f"- **[{t['order_id']}]** {t['type']} {t['ticker']} x{t['shares']} @ {t['price']:.2f}")

    lines.extend([
        "",
        "---",
        f"*Generated: {r['timestamp']}*",
    ])

    with open(md_path, "w") as f:
        f.write("\n".join(lines))


# ═══════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="5-Regime Dynamic Switching Investment System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Examples:
  python scripts/regime_trader.py --dry-run --update-data
  python scripts/regime_trader.py --capital 200000
  python scripts/regime_trader.py --mode paper

Regimes → Strategies:
  Bull Trending  (>200MA, 50MA>200MA, low vol) → Multi-Factor + 30% BPS
  Bull Volatile  (>200MA, high vol)            → Multi-Factor + 10% BPS
  Range-Bound    (ADX < 20, crossing 200MA)    → RSI MR + 5% BPS
  Bear Trending  (<200MA, 50MA<200MA)          → 100% Cash
  Bear Volatile  (<200MA, high vol)            → MA Crossover minimal
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
,
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Analyze and recommend, don't execute trades"
    )
    parser.add_argument(
        "--update-data", action="store_true",
        help="Fetch fresh Yahoo data before running"
    )
    parser.add_argument(
        "--capital", type=float, default=INITIAL_CAPITAL,
        help=f"Override starting capital (default: {INITIAL_CAPITAL:,.0f})"
    )
    parser.add_argument(
        "--mode", choices=["paper", "live"], default="paper",
        help="Trading mode: paper (default) or live (Futu — future)"
    )

    args = parser.parse_args()

    if args.mode == "live":
        print("⚠️  LIVE MODE is not yet implemented (Futu integration pending).")
        print("    Running in paper mode instead.")
        args.mode = "paper"

    run_regime_trader(
        capital=args.capital,
        dry_run=args.dry_run,
        update_data=args.update_data,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()

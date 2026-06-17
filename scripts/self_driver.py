#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Self-Driver Engine — 自主決策引擎
==================================
Level 1: Perceptual Layer (感知層) — 收集市場資料、新聞情感、倉位變化
Level 2: Analytical Layer (分析層) — 計算策略信心、風險敞口、新聞驅動
Level 3: Executable Layer (執行層) — 自動調倉、觸發交易（紙上交易）

Usage:
  python scripts/self_driver.py --dry-run
  python scripts/self_driver.py --interval 300  # 每5分鐘自動執行
  python scripts/self_driver.py --mode live      # 將來支援實時交易

Author: Alma (Hermes Butler)
Version: 1.0
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import sys, os, json, time, argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

# ── Setup paths ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.regime.config import (
    TICKERS, INITIAL_CAPITAL, COMMISSION_PER_SIDE,
)
from core.regime.detector import RegimeDetector
from core.regime.strategies import StrategyExecutor, PortfolioState

# ── Load live data ──
def load_live_prices() -> Dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Load latest live prices from Futu OpenD."""
    path = PROJECT_ROOT / "data" / "futu" / "live_prices.json"
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print("⚠️ Warning: live_prices.json not found")
        return {}
    except Exception as e:
        print(f"⚠️ Error loading live_prices.json: {e}")
        return {}

def load_news_status() -> Dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Load latest news sentiment from status file."""
    status_dir = PROJECT_ROOT / "data" / "futu" / "news"
    if not status_dir.exists():
        return {}
    
    # Find most recent status file
    files = sorted(status_dir.glob("status_*.json"))
    if not files:
        return {}
    
    try:
        with open(files[-1], 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️ Error loading news status: {e}")
        return {}

# ── Level 1: Perceptual Layer (感知層) ──
class PerceptualLayer:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Collect market signals, news sentiment, portfolio changes."""
    
    def __init__(self):
        self.prices = load_live_prices()
        self.news_status = load_news_status()
        self.current_time = datetime.now()
        
    def get_market_signals(self) -> Dict:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Get current market state from live prices."""
        signals = {
            "timestamp": self.current_time.isoformat(),
            "trading_hours": self._is_trading_hours(),
            "market_index": self.prices.get("market_index", "N/A"),
            "price_updates": len(self.prices.get("quotes", [])),
        }
        
        # Check if market is open
        if not signals["trading_hours"]:
            signals["status"] = "MARKET_CLOSED"
        else:
            signals["status"] = "MARKET_OPEN"
        
        return signals
    
    def _is_trading_hours(self) -> bool:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Check if current time is within Hong Kong trading hours."""
        hour = self.current_time.hour
        minute = self.current_time.minute
        
        # Hong Kong trading hours: 9:30-16:00 (extend to 9:00-16:30 for pre/post)
        start = (9, 0)
        end = (16, 30)
        
        current_minutes = hour * 60 + minute
        start_minutes = start[0] * 60 + start[1]
        end_minutes = end[0] * 60 + end[1]
        
        return start_minutes <= current_minutes < end_minutes
    
    def get_news_sentiment(self) -> Dict:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Extract news sentiment from status file."""
        if not self.news_status:
            return {
                "bias": 0.0,
                "items_count": 0,
                "major_events": [],
            }
        
        bias = self.news_status.get("sentiment_bias", 0.0)
        items_count = len(self.news_status.get("items", []))
        
        # Extract major events
        major_events = []
        for item in self.news_status.get("items", [])[:5]:
            title = item.get("title", "")
            source = item.get("source", "")
            major_events.append({
                "title": title[:50] + "..." if len(title) > 50 else title,
                "source": source,
            })
        
        return {
            "bias": bias,
            "items_count": items_count,
            "major_events": major_events,
        }
    
    def get_portfolio_summary(self) -> Dict:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Get current portfolio state from last run."""
        port_path = PROJECT_ROOT / "reports" / "portfolio_state.json"
        try:
            with open(port_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            return {
                "cash": data.get("cash", 0),
                "equity": data.get("equity", INITIAL_CAPITAL),
                "holdings_count": len(data.get("holdings", {})),
                "nav_before_last_run": data.get("nav_before", 0),
            }
        except FileNotFoundError:
            return {
                "cash": INITIAL_CAPITAL,
                "equity": INITIAL_CAPITAL,
                "holdings_count": 0,
                "nav_before_last_run": 0,
            }

# ── Level 2: Analytical Layer (分析層) ──
class AnalyticalLayer:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Compute strategy confidence, risk exposure, news-driven signals."""
    
    def __init__(self):
        # Load existing data from parquet files (no network needed)
        dfs = {}
        import pandas as pd
        DATA_DIR = PROJECT_ROOT / "data" / "yahoo"
        
        for tk in TICKERS:
            try:
                file_path = DATA_DIR / f"{tk.replace('.', '_')}_2022_2025.parquet"
                if file_path.exists():
                    dfs[tk] = pd.read_parquet(file_path)
                    print(f"  ✅ Loaded {tk} ({len(dfs[tk])} rows)")
                else:
                    print(f"  ⚠️ Warning: {file_path} not found")
            except Exception as e:
                print(f"  ⚠️ Error loading {tk}: {e}")
        
        if not dfs:
            raise RuntimeError("No data loaded. Check parquet files exist.")
        
        self.dfs = dfs
        self.detector = RegimeDetector(self.dfs)
        
    def compute_regime_confidence(self, news_bias: float) -> Dict:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Calculate strategy confidence with news bias adjustment."""
        # Base regime detection (simplified for speed)
        base_confidence = 0.75  # Default confidence
        
        # News bias adjustment: ±6% max
        news_adjustment = min(abs(news_bias), 1.0) * 0.06
        adjusted_confidence = base_confidence + news_adjustment * (1 if news_bias > 0 else -1)
        adjusted_confidence = max(0.0, min(1.0, adjusted_confidence))
        
        return {
            "base_confidence": base_confidence,
            "news_bias": news_bias,
            "adjusted_confidence": round(adjusted_confidence, 4),
            "recommendation": "INCREASE_POSITION" if news_bias > 0.3 else (
                             "DECREASE_POSITION" if news_bias < -0.3 else "HOLD"),
        }
    
    def compute_risk_exposure(self, portfolio: Dict) -> Dict:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Calculate current risk exposure."""
        holdings_count = portfolio.get("holdings_count", 0)
        equity = portfolio.get("equity", INITIAL_CAPITAL)
        
        # Risk limit: max 30% per stock, total exposure < 90%
        risk_exposure = (equity - portfolio.get("cash", equity)) / equity if equity > 0 else 0
        
        return {
            "exposure_pct": round(risk_exposure * 100, 2),
            "holdings_count": holdings_count,
            "risk_level": "HIGH" if risk_exposure > 0.8 else (
                         "MEDIUM" if risk_exposure > 0.5 else "LOW"),
        }
    
    def decide_action(self, regime_conf: Dict, risk: Dict) -> Dict:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Make autonomous trading decision."""
        
        recommendation = regime_conf.get("recommendation", "HOLD")
        risk_level = risk.get("risk_level", "MEDIUM")
        
        # Safety valves
        if risk_level == "HIGH" and recommendation == "INCREASE_POSITION":
            final_recommendation = "REDUCE_EXPOSURE (OVERLORD: Reduce risk first)"
        elif recommendation == "DECREASE_POSITION" and risk_level == "LOW":
            final_recommendation = "MAINTAIN (No need to reduce when risk is low)"
        else:
            final_recommendation = recommendation
        
        return {
            "regime_reco": recommendation,
            "risk_level": risk_level,
            "final_recommendation": final_recommendation,
            "auto_execute_safety": True if recommendation == "HOLD" else False,
        }

# ── Level 3: Executable Layer (執行層) ──
class ExecutableLayer:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Execute autonomous trades (paper mode only)."""
    
    def __init__(self, dry_run: bool = True):
        self.dry_run = dry_run
        
    def execute_trade(self, action: Dict) -> Dict:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Execute autonomous trade decision."""
        
        if self.dry_run:
            return {
                "status": "DRY_RUN",
                "action_taken": action.get("final_recommendation", "NO_ACTION"),
                "reason": "Dry run mode — no actual trades executed",
            }
        
        # In production: call Futu API here
        return {
            "status": "EXECUTED",
            "action_taken": action.get("final_recommendation", "NO_ACTION"),
        }

# ── Self-Driver Engine (自主決策引擎) ──
class SelfDriverEngine:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Main autonomous decision engine."""
    
    def __init__(self, interval: int = 300, dry_run: bool = True):
        self.interval = interval  # seconds between checks
        self.dry_run = dry_run
        self.perceptor = PerceptualLayer()
        self.analyzer = AnalyticalLayer()
        self.executor = ExecutableLayer(dry_run=dry_run)
        
    def run_cycle(self) -> Dict:
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Execute one autonomous decision cycle."""
        
        print(f"\n{'=' * 60}")
        print(f"  🤖 Self-Driver Cycle: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'=' * 60}")
        
        # Level 1: Perceptual
        print("\n📊 LEVEL 1: PERCEPTUAL LAYER (感知)")
        market = self.perceptor.get_market_signals()
        news_sentiment = self.perceptor.get_news_sentiment()
        portfolio = self.perceptor.get_portfolio_summary()
        
        print(f"  • Market Status: {market['status']} (trading_hours={market['trading_hours']})")
        print(f"  • Price Updates: {market['price_updates']} stocks")
        print(f"  • News Items: {news_sentiment['items_count']}")
        print(f"  • Portfolio NAV: HKD {portfolio['equity']:,.0f} ({portfolio['holdings_count']} positions)")
        
        # Level 2: Analytical
        print("\n🧠 LEVEL 2: ANALYTICAL LAYER (分析)")
        regime_conf = self.analyzer.compute_regime_confidence(news_sentiment['bias'])
        risk = self.analyzer.compute_risk_exposure(portfolio)
        action = self.analyzer.decide_action(regime_conf, risk)
        
        print(f"  • Regime Confidence: {regime_conf['adjusted_confidence']:.2%}")
        print(f"  • News Bias: {news_sentiment['bias']:+.2f}")
        print(f"  • Risk Level: {risk['risk_level']} (exposure: {risk['exposure_pct']:.1f}%)")
        print(f"  • Final Recommendation: {action['final_recommendation']}")
        
        # Level 3: Executable
        print("\n⚙️  LEVEL 3: EXECUTABLE LAYER (執行)")
        result = self.executor.execute_trade(action)
        
        print(f"  • Status: {result['status']}")
        print(f"  • Action Taken: {result.get('action_taken', 'N/A')}")
        
        # Summary
        print(f"\n✅ Cycle Complete")
        
        return {
            "timestamp": datetime.now().isoformat(),
            "market_status": market['status'],
            "news_sentiment": news_sentiment,
            "portfolio_state": portfolio,
            "regime_confidence": regime_conf,
            "risk_exposure": risk,
            "final_recommendation": action['final_recommendation'],
            "execution_result": result,
        }
    
    def run_autonomous(self):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Run autonomous loop with configurable interval."""
        
        print("\n🚀 STARTING SELF-DRIVER ENGINE")
        print(f"  Interval: {self.interval}s | Dry Run: {self.dry_run}")
        print("  Press Ctrl+C to stop\n")
        
        try:
            while True:
                self.run_cycle()
                print(f"\n⏸️  Waiting {self.interval}s for next cycle...")
                time.sleep(self.interval)
        except KeyboardInterrupt:
            print("\n🛑 Self-Driver stopped.")

# ── CLI Entry Point ──
def main():
    parser = argparse.ArgumentParser(
        description="Self-Driver Engine — Autonomous Investment Decision System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Examples:
  python scripts/self_driver.py --dry-run          # Run once (dry run)
  python scripts/self_driver.py --interval 300     # Auto-run every 5 minutes
  python scripts/self_driver.py --mode live        # Live trading (not yet implemented)
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    )
    
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Dry run mode (no real trades)"
    )
    
    parser.add_argument(
        "--interval", type=int, default=300,
        help="Auto-run interval in seconds (default: 300 = 5 minutes)"
    )
    
    parser.add_argument(
        "--mode", choices=["paper", "live"], default="paper",
        help="Trading mode (paper only for now)"
    )
    
    args = parser.parse_args()
    
    engine = SelfDriverEngine(
        interval=args.interval,
        dry_run=args.dry_run or args.mode == "paper",
    )
    
    if args.interval > 0:
        engine.run_autonomous()
    else:
        engine.run_cycle()

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Hermès Invest — System Health Report (Read-Only)
=================================================
Hermès agent calls this to report system status.
Strictly read-only — does NOT modify any files or configs.

Usage:
    python3 scripts/health_report.py
"""
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports" / "daily"
LOG_DIR = PROJECT_ROOT / "logs" / "daily"
CONFIG_DIR = PROJECT_ROOT / "config"
REBALANCE_DIR = PROJECT_ROOT / "reports" / "rebalance"


def check_cron() -> Dict:
    """Check if crontab has our 3 trading entries."""
    try:
        result = subprocess.run(
            ["crontab", "-l"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode != 0:
            return {"status": "error", "detail": result.stderr.strip()}

        lines = result.stdout.strip().split("\n")
        entries = {
            "pre_market": False,
            "intraday": False,
            "post_market": False,
        }
        for line in lines:
            if "auto_trade.sh pre" in line:
                entries["pre_market"] = True
            elif "auto_trade.sh intraday" in line:
                entries["intraday"] = True
            elif "auto_trade.sh post" in line:
                entries["post_market"] = True

        all_ok = all(entries.values())
        return {
            "status": "ok" if all_ok else "missing_entries",
            "total_entries": len(lines),
            "pre_market": entries["pre_market"],
            "intraday": entries["intraday"],
            "post_market": entries["post_market"],
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}


def check_latest_report() -> Dict:
    """Read latest pipeline report."""
    latest_log = REPORT_DIR / "report_latest.log"
    if not latest_log.exists():
        # Try full pipeline log
        latest_log = REPORT_DIR / "full_latest.log"

    if not latest_log.exists():
        return {"status": "no_reports_yet"}

    mod_time = datetime.fromtimestamp(latest_log.stat().st_mtime)
    age_hours = (datetime.now() - mod_time).total_seconds() / 3600

    return {
        "status": "ok",
        "file": str(latest_log.name),
        "last_updated": mod_time.strftime("%Y-%m-%d %H:%M:%S"),
        "age_hours": round(age_hours, 1),
        "stale": age_hours > 48,  # stale if > 2 days old
    }


def check_config() -> Dict:
    """Read ticker count from backtest.yaml."""
    yaml_path = CONFIG_DIR / "backtest.yaml"
    if not yaml_path.exists():
        return {"status": "config_missing"}

    try:
        import yaml
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)
        tickers = cfg.get("tickers", [])
        strategies = cfg.get("strategies", {})
        return {
            "status": "ok",
            "n_tickers": len(tickers),
            "n_optimized": sum(1 for s in strategies.values()
                               if s.get("lookback") != 20 or s.get("exit") != 10),
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}


def check_news_boost() -> Dict:
    """Check if news data is available."""
    from engine.news_signals import get_news_summary, NEWS_DIR

    news_files = sorted(NEWS_DIR.glob("news_stream_*.json"))
    if not news_files:
        return {"status": "no_news_data", "note": "news boost disabled"}

    latest = news_files[-1]
    mod_time = datetime.fromtimestamp(latest.stat().st_mtime)
    age_hours = (datetime.now() - mod_time).total_seconds() / 3600

    return {
        "status": "available",
        "latest_file": latest.name,
        "last_updated": mod_time.strftime("%Y-%m-%d %H:%M:%S"),
        "age_hours": round(age_hours, 1),
    }


def check_rebalance_due() -> Dict:
    """Check if quarterly rebalance is due."""
    reports = sorted(REBALANCE_DIR.glob("rebalance_*.json"))
    if not reports:
        return {"status": "never_run", "due": True}

    latest = reports[-1]
    mod_time = datetime.fromtimestamp(latest.stat().st_mtime)
    days_ago = (datetime.now() - mod_time).days
    due = days_ago >= 90

    return {
        "status": "ok",
        "last_rebalance": mod_time.strftime("%Y-%m-%d"),
        "days_since": days_ago,
        "due": due,
    }


def check_options_overlay() -> Dict:
    """Check options overlay config health."""
    ov_path = CONFIG_DIR / "options_overlay.yaml"
    if not ov_path.exists():
        return {"status": "no_config"}

    try:
        import yaml
        with open(ov_path) as f:
            cfg = yaml.safe_load(f)
        per_ticker = cfg.get("per_ticker", {})
        enabled = sum(1 for t, c in per_ticker.items()
                      if c.get("bps", {}).get("enabled", False))
        return {
            "status": "ok",
            "n_tickers_with_bps": enabled,
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}


def main():
    print("=" * 55)
    print("  Hermès Invest — System Health Report")
    print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 55)

    # 1. Cron health
    cron = check_cron()
    print(f"\n📋 Cron Jobs:")
    if cron["status"] == "ok":
        print(f"  ✅ All 3 entries running (pre/intraday/post)")
    elif cron["status"] == "missing_entries":
        missing = []
        if not cron["pre_market"]:
            missing.append("pre-market")
        if not cron["intraday"]:
            missing.append("intraday")
        if not cron["post_market"]:
            missing.append("post-market")
        print(f"  ⚠️  Missing: {', '.join(missing)}")
    else:
        print(f"  ❌ Error: {cron.get('detail', 'unknown')}")

    # 2. Latest report
    report = check_latest_report()
    print(f"\n📊 Latest Report:")
    if report["status"] == "ok":
        print(f"  ✅ Last run: {report['last_updated']} ({report['age_hours']}h ago)")
        if report["stale"]:
            print(f"  ⚠️  Report is stale — > 48h old")
    else:
        print(f"  ⏳ No reports yet")

    # 3. Config
    cfg = check_config()
    print(f"\n⚙️  Config:")
    if cfg["status"] == "ok":
        print(f"  ✅ {cfg['n_tickers']} tickers ({cfg['n_optimized']} optimized)")
    else:
        print(f"  ❌ {cfg.get('detail', 'config missing')}")

    # 4. Options overlay
    ov = check_options_overlay()
    print(f"\n🛡️  Options Overlay:")
    if ov["status"] == "ok":
        print(f"  ✅ {ov['n_tickers_with_bps']} tickers with BPS enabled")
    else:
        print(f"  ℹ️  {ov.get('status', 'unknown')}")

    # 5. News boost
    news = check_news_boost()
    print(f"\n📰 News Boost:")
    if news["status"] == "available":
        print(f"  ✅ News data: {news['latest_file']} ({news['age_hours']}h old)")
    else:
        print(f"  ℹ️  No news data — boost disabled")

    # 6. Rebalance
    reb = check_rebalance_due()
    print(f"\n🔄 Quarterly Rebalance:")
    if reb["status"] == "never_run":
        print(f"  ⚠️  Never rebalanced — run scripts/quarterly_rebalance.py")
    elif reb["due"]:
        print(f"  ⚠️  Due! ({reb['days_since']} days since last rebalance)")
    else:
        print(f"  ✅ {reb['days_since']} days since last ({90 - reb['days_since']} days left)")

    print("\n" + "=" * 55)
    print("  Hermès can run: python3 scripts/pipeline.py --step report")
    print("  Hermès can run: python3 scripts/quarterly_rebalance.py (for preview)")
    print("=" * 55)


if __name__ == "__main__":
    main()

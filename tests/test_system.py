#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
System Validation Test Suite -正股 + 期權雙策略
Complete System Validation (正股 + 期權雙策略)

Usage:
    python tests/test_system.py
"""

import sys


def test_imports():
    """Test completed imports（正股 + 期權雙策略）"""
    print("🔍 Testing completed imports...")

    try:
        sys.path.insert(0, '/Users/jackyleung/hermes-invest')
        from core.backtester import Backtester
        print("  ✅ core/backtester.py")
    except Exception as e:
        print(f"  ❌ core/backtester.py: {e}")
        return False

    try:
        from strategies.mean_reversion.strategies import MeanReversionStrategy
        print("  ✅ strategies/mean_reversion.py")
    except Exception as e:
        print(f"  ❌ strategies/mean_reversion.py: {e}")
        return False

    try:
        from portfolio.optimizer import PortfolioOptimizer
        print("  ✅ portfolio/optimizer.py")
    except Exception as e:
        print(f"  ❌ portfolio/optimizer.py: {e}")
        return False

    try:
        from analysis.fundamentals.data_extractor import FundamentalDataExtractor
        print("  ✅ analysis/fundamentals/data_extractor.py")
    except Exception as e:
        print(f"  ❌ analysis/fundamentals/data_extractor.py: {e}")
        return False

    try:
        from cron.daily_jobs import generate_daily_digest
        print("  ✅ cron/daily_jobs.py")
    except Exception as e:
        print(f"  ❌ cron/daily_jobs.py: {e}")
        return False

    try:
        from dashboard.report import generate_backtest_report
        print("  ✅ dashboard/report.py")
    except Exception as e:
        print(f"  ❌ dashboard/report.py: {e}")
        return False

    try:
        from integration.futu_connector import FutuOpenDConnector
        print("  ✅ integration/futu_connector.py")
    except Exception as e:
        print(f"  ❌ integration/futu_connector.py: {e}")
        return False

    try:
        from utils.logger import setup_logger
        print("  ✅ utils/logger.py")
    except Exception as e:
        print(f"  ❌ utils/logger.py: {e}")
        return False

    return True


if __name__ == "__main__":
    print("=" * 60)
    print("⚔️正股 + 期權雙策略 System Validation Test Suite")
    print("=" * 60)
    print()

    success = test_imports()

    print()
    if success:
        print("✅ All completed imports successful!")
        sys.exit(0)
    else:
        print("❌ Some imports failed!")
        sys.exit(1)

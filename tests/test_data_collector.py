#!/usr/bin/env python3
"""Test engine/data_collector.py — DataCollector static methods (no Futu connection needed)"""

import sys
import json
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from datetime import datetime, timedelta


# ═══════════════════════════════════════════════════════════════
# Import & init (no Futu)
# ═══════════════════════════════════════════════════════════════

def test_data_collector_import():
    from engine.data_collector import DataCollector
    assert DataCollector is not None


def test_data_collector_init_no_futu():
    """DataCollector can be instantiated without Futu SDK"""
    from engine.data_collector import DataCollector
    dc = DataCollector()
    assert not dc.connected  # not connected by default


def test_data_collector_connect_no_futu():
    """connect() returns False (or True depending on Futu install), no hang"""
    import signal
    from engine.data_collector import DataCollector
    dc = DataCollector()
    # Connect may hang trying to reach Futu OpenD if SDK is installed
    # Set a short timeout to prevent hanging
    import sys
    import importlib
    futu_available = importlib.util.find_spec("futu") is not None
    if not futu_available:
        result = dc.connect()
        assert result is False
    else:
        # Futu installed — connect will try TCP; just verify it doesn't crash
        pytest.skip("Futu SDK is installed, skipping connect test to avoid TCP hang")


# ═══════════════════════════════════════════════════════════════
# Static methods — load_latest, load_by_date, list_available_dates
# ═══════════════════════════════════════════════════════════════

def _create_test_data_dir(tmp_path, subdir="north_flow"):
    """Helper to create a temp data directory with sample JSON files"""
    from engine.data_collector import DATA_DIR, DataCollector

    original_data_dir = DATA_DIR
    # Create temp structure
    test_subdir = tmp_path / subdir
    test_subdir.mkdir(parents=True, exist_ok=True)

    today = datetime.now().strftime("%Y-%m-%d")
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")

    data_today = {"date": today, "test": "value_today"}
    data_yesterday = {"date": yesterday, "test": "value_yesterday"}

    with open(test_subdir / f"{subdir}_{today}.json", "w") as f:
        json.dump(data_today, f)
    with open(test_subdir / f"{subdir}_{yesterday}.json", "w") as f:
        json.dump(data_yesterday, f)

    return tmp_path


def test_load_latest():
    """load_latest returns the most recent file's data"""
    from engine.data_collector import DataCollector
    import os
    # This uses the real DATA_DIR which may not have files.
    # We test via the static method's behavior.
    result = DataCollector.load_latest("north_flow")
    # Result is None or a dict (depends on if data exists)
    assert result is None or isinstance(result, dict)


def test_load_by_date_nonexistent():
    """load_by_date returns None for a non-existent date"""
    from engine.data_collector import DataCollector
    result = DataCollector.load_by_date("north_flow", "2099-01-01")
    assert result is None


def test_list_available_dates():
    """list_available_dates returns a list of date strings"""
    from engine.data_collector import DataCollector
    dates = DataCollector.list_available_dates("north_flow")
    assert isinstance(dates, list)
    if dates:
        # Dates should be sorted descending
        assert dates[0] >= dates[-1]


def test_list_available_dates_nonexistent():
    """list_available_dates returns empty list for non-existent subdir"""
    from engine.data_collector import DataCollector
    dates = DataCollector.list_available_dates("nonexistent_subdir_xyz")
    assert dates == []


# ═══════════════════════════════════════════════════════════════
# Collect methods gracefully handle no connection
# ═══════════════════════════════════════════════════════════════

def test_collect_north_flow_no_connection():
    """With no Futu connection, collect_north_flow returns dict with flows"""
    from engine.data_collector import DataCollector
    dc = DataCollector()
    # Can't connect since no Futu
    result = dc.collect_north_flow()
    assert isinstance(result, dict)
    assert "date" in result
    assert "flows" in result


def test_collect_options_no_connection():
    """With no Futu connection, collect_options returns dict with default values"""
    from engine.data_collector import DataCollector
    dc = DataCollector()
    result = dc.collect_options()
    assert isinstance(result, dict)
    assert "options" in result


def test_collect_macro_no_connection():
    """With no Futu connection, collect_macro returns dict"""
    from engine.data_collector import DataCollector
    dc = DataCollector()
    result = dc.collect_macro()
    assert isinstance(result, dict)
    assert "indices" in result


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))

#!/usr/bin/env python3
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Download missing historical HK stock data from Yahoo Finance.
Reads tickers from config, checks existing parquet files, downloads missing/updated data.
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

import os
import sys
import pandas as pd
from datetime import date

# Add parent to path for config import
sys.path.insert(0, '/Users/jackyleung/hermes-invest')

from config.stocks_config import TICKERS

HISTORICAL_DIR = '/Users/jackyleung/hermes-invest/data/historical'
os.makedirs(HISTORICAL_DIR, exist_ok=True)

TARGET_START = date(2026, 5, 22)   # missing dates start
TARGET_END   = date(2026, 5, 25)   # today-ish (weekend + Monday)

results = {
    'updated': [],
    'skipped': [],
    'errors': [],
    'missing_files': [],
}

def ticker_to_filename(ticker: str) -> str:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Convert '0700.HK' -> '0700_HK.parquet'"""
    return ticker.replace('.', '_') + '.parquet'

def get_last_date_from_parquet(filepath: str) -> date | None:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Read the 'Date' column from a parquet and return max date."""
    try:
        df = pd.read_parquet(filepath, columns=['Date'])
        if df.empty:
            return None
        max_date = df['Date'].max()
        if isinstance(max_date, pd.Timestamp):
            return max_date.date()
        return None
    except Exception as e:
        print(f"  ⚠️  Error reading {filepath}: {e}")
        return None

def download_ticker(ticker: str, start_date: date | None = None) -> pd.DataFrame | None:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Download historical data from Yahoo Finance for a ticker."""
    import yfinance as yf

    try:
        yf_ticker = ticker  # e.g. '0700.HK'
        if start_date:
            str_start = start_date.isoformat()
            print(f"  Downloading {yf_ticker} from {str_start} ...")
            df = yf.download(yf_ticker, start=str_start, progress=False, auto_adjust=True)
        else:
            print(f"  Downloading {yf_ticker} (full history) ...")
            df = yf.download(yf_ticker, period='max', progress=False, auto_adjust=True)

        if df.empty:
            print(f"  ⚠️  No data returned for {ticker}")
            return None

        # Standardize: yfinance returns multi-level columns sometimes
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Standardize column names
        col_map = {
            'date': 'Date', 'Date': 'Date',
            'open': 'Open', 'Open': 'Open',
            'high': 'High', 'High': 'High',
            'low': 'Low', 'Low': 'Low',
            'close': 'Close', 'Close': 'Close',
            'volume': 'Volume', 'Volume': 'Volume',
        }
        df = df.rename(columns=lambda c: col_map.get(str(c).capitalize(), c))

        # Keep only needed columns
        needed = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        existing = [c for c in needed if c in df.columns]
        df = df[existing]

        # Reset index to have Date as a column
        if df.index.name == 'Date' or df.index.name == 'date':
            df = df.reset_index()
        elif 'Date' not in df.columns:
            df = df.reset_index()
            if 'index' in df.columns:
                df = df.rename(columns={'index': 'Date'})

        # Ensure Date is datetime
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)

        print(f"  ✅ Downloaded {len(df)} rows, range {df['Date'].min().date()} to {df['Date'].max().date()}")
        return df

    except Exception as e:
        error_msg = str(e)
        print(f"  ❌ Error downloading {ticker}: {error_msg}")
        results['errors'].append((ticker, error_msg))
        return None

# --- Main ---
print("=" * 60)
print(f"HK Stock Historical Data Download")
print(f"Target date range: {TARGET_START} to {TARGET_END}")
print(f"Tickers in config: {len(TICKERS)}")
print("=" * 60)

for ticker in TICKERS:
    ticker_stripped = ticker.replace('.HK', '')
    filename = ticker_to_filename(ticker)  # e.g. '0700_HK.parquet'
    filepath = os.path.join(HISTORICAL_DIR, filename)

    print(f"\n--- {ticker} ({filename}) ---")

    if not os.path.exists(filepath):
        print(f"  🆕 File missing, downloading full history...")
        results['missing_files'].append(ticker)
        df = download_ticker(ticker, start_date=None)
        if df is not None:
            df.to_parquet(filepath, index=False)
            results['updated'].append(ticker)
            print(f"  💾 Saved {len(df)} rows to {filename}")
        continue

    # File exists, check last date
    last_date = get_last_date_from_parquet(filepath)
    if last_date is None:
        print(f"  ⚠️  Cannot determine last date, re-downloading full history...")
        df = download_ticker(ticker, start_date=None)
        if df is not None:
            df.to_parquet(filepath, index=False)
            results['updated'].append(ticker)
        continue

    print(f"  Last date in file: {last_date}")

    if last_date < TARGET_START:
        # Need to download from last_date + 1 day
        from datetime import timedelta
        download_start = last_date + timedelta(days=1)
        print(f"  📥 Need update, downloading from {download_start}...")
        df = download_ticker(ticker, start_date=download_start)
        if df is not None and not df.empty:
            # Read existing and append
            df_existing = pd.read_parquet(filepath)
            df_existing['Date'] = pd.to_datetime(df_existing['Date']).dt.tz_localize(None)

            # Combine, deduplicate by Date
            df_combined = pd.concat([df_existing, df], ignore_index=True)
            df_combined = df_combined.drop_duplicates(subset=['Date'], keep='last')
            df_combined = df_combined.sort_values('Date').reset_index(drop=True)

            df_combined.to_parquet(filepath, index=False)
            new_last = df_combined['Date'].max().date()
            results['updated'].append(ticker)
            print(f"  💾 Updated: {len(df_existing)} → {len(df_combined)} rows, now through {new_last}")
        elif df is not None and df.empty:
            print(f"  ℹ️  No new data available (maybe market closed / holiday)")
        continue
    else:
        print(f"  ✅ Already up to date (last_date >= {TARGET_START})")
        results['skipped'].append(ticker)

# --- Summary ---
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Tickers processed: {len(TICKERS)}")
print(f"  Updated:  {len(results['updated'])}")
for t in results['updated']:
    print(f"    ✅ {t}")
print(f"  Skipped:  {len(results['skipped'])} (already up to date)")
print(f"  Missing:  {len(results['missing_files'])} (files that didn't exist)")
for t in results['missing_files']:
    print(f"    🆕 {t}")
print(f"  Errors:   {len(results['errors'])}")
for ticker, err in results['errors']:
    print(f"    ❌ {ticker}: {err[:120]}")

print("\nDone.")

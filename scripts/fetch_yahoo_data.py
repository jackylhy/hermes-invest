#!/usr/bin/env python3
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Fetch historical data from Yahoo Finance for HK stocks and save as parquet.

Enhanced: Added --days parameter, callable from other scripts,
and always fetches up through today.
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。


import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

OUTPUT_DIR = Path.home() / "hermes-invest" / "data" / "yahoo"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TICKERS = ["0700.HK", "3690.HK", "0388.HK", "0005.HK"]
TICKER_NAMES = {
    "0700.HK": "Tencent",
    "3690.HK": "Meituan",
    "0388.HK": "HKEX",
    "0005.HK": "HSBC",
}
DEFAULT_START = "2022-01-01"


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Standardize column names to Date, Open, High, Low, Close, Volume."""
    df = df.reset_index()

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    # Rename columns to standard names
    col_map = {}
    for col in df.columns:
        col_lower = str(col).lower().replace(" ", "_")
        if "date" in col_lower or col_lower == "date":
            col_map[col] = "Date"
        elif col_lower == "open":
            col_map[col] = "Open"
        elif col_lower == "high":
            col_map[col] = "High"
        elif col_lower == "low":
            col_map[col] = "Low"
        elif col_lower == "close" or col_lower == "adj_close":
            col_map[col] = "Close"
        elif col_lower == "volume":
            col_map[col] = "Volume"

    df = df.rename(columns=col_map)

    # Keep only needed columns
    needed = ["Date", "Open", "High", "Low", "Close", "Volume"]
    existing = [c for c in needed if c in df.columns]
    df = df[existing]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.dropna(subset=["Close"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def fetch_ticker(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Fetch a single ticker from Yahoo Finance."""
    try:
        df = yf.download(
            ticker, start=start, end=end,
            progress=False, auto_adjust=True
        )
    except Exception as e:
        print(f"  ERROR downloading {ticker}: {e}")
        return pd.DataFrame()

    if df.empty:
        print(f"  WARNING: No data returned for {ticker}")
        return pd.DataFrame()

    df = _standardize_columns(df)
    return df


def fetch_all(
    tickers: list = None,
    start: str = DEFAULT_START,
    end: str = None,
    output_dir: Path = None,
    verbose: bool = True,
) -> dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    Fetch all tickers and save to parquet.

    Args:
        tickers: List of tickers (default: 4 core stocks)
        start: Start date (YYYY-MM-DD)
        end: End date (YYYY-MM-DD), defaults to today
        output_dir: Output directory
        verbose: Print progress

    Returns:
        Dict of {ticker: filepath}
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    if tickers is None:
        tickers = DEFAULT_TICKERS

    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")

    if output_dir is None:
        output_dir = OUTPUT_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_frames = {}
    saved_files = {}

    for ticker in tickers:
        name = TICKER_NAMES.get(ticker, ticker)
        if verbose:
            print(f"\n{'=' * 60}")
            print(f"  Fetching {ticker} ({name}) from {start} to {end}...")
            print(f"{'=' * 60}")

        df = fetch_ticker(ticker, start, end)
        if df.empty:
            continue

        if verbose:
            print(f"  Got {len(df)} trading days")
            print(f"  Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
            print(f"  Close range: {df['Close'].min():.2f} - {df['Close'].max():.2f}")

        # Save individual file
        ticker_safe = ticker.replace(".", "_")
        filepath = output_dir / f"{ticker_safe}_2022_2025.parquet"
        df.to_parquet(filepath, index=False)
        saved_files[ticker] = str(filepath)

        if verbose:
            print(f"  ✅ Saved: {filepath}")

        all_frames[ticker] = df

    # Save combined file
    if all_frames:
        combined_parts = []
        for ticker, df in all_frames.items():
            df_copy = df.copy()
            df_copy["Ticker"] = ticker
            combined_parts.append(df_copy)

        combined = pd.concat(combined_parts, ignore_index=True)
        combined_path = output_dir / "all_stocks_2022_2025.parquet"
        combined.to_parquet(combined_path, index=False)
        saved_files["combined"] = str(combined_path)

        if verbose:
            print(f"\n  ✅ Combined file saved: {combined_path} ({len(combined)} rows)")

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"  ✅ ALL DATA FETCHED AND SAVED")
        print(f"{'=' * 60}")
        print(f"\n  Summary:")
        for ticker, df in all_frames.items():
            print(f"    {ticker}: {len(df)} days, "
                  f"date range: {df['Date'].min().date()} to {df['Date'].max().date()}")

    return saved_files


def main():
    parser = argparse.ArgumentParser(
        description="Fetch Yahoo Finance data for HK stocks"
    )
    parser.add_argument(
        "--tickers", nargs="*", default=DEFAULT_TICKERS,
        help=f"Tickers to fetch (default: {' '.join(DEFAULT_TICKERS)})"
    )
    parser.add_argument(
        "--start", default=DEFAULT_START,
        help=f"Start date YYYY-MM-DD (default: {DEFAULT_START})"
    )
    parser.add_argument(
        "--end", default=None,
        help="End date YYYY-MM-DD (default: today)"
    )
    parser.add_argument(
        "--days", type=int, default=None,
        help="Fetch last N days (overrides --start)"
    )
    parser.add_argument(
        "--output-dir", default=str(OUTPUT_DIR),
        help="Output directory"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress progress output"
    )

    args = parser.parse_args()

    start = args.start
    if args.days:
        # Compute start date from days ago
        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=args.days)
        start = start_dt.strftime("%Y-%m-%d")

    fetch_all(
        tickers=args.tickers,
        start=start,
        end=args.end,
        output_dir=Path(args.output_dir),
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Quarterly Stock Universe Rebalance
===================================
每季執行一次，掃描所有 HK 股票，選出最佳嘅 Donchian + BPS 組合，
然後更新 config 檔。

Usage:
    # 只係掃描同產生報告 (唔會改 config)
    python scripts/quarterly_rebalance.py --report
    
    # 掃描 + 自動更新 config (會備份舊 config)
    python scripts/quarterly_rebalance.py --apply
    
    # 指定最少入選嘅 combined annual return threshold
    python scripts/quarterly_rebalance.py --apply --min-annual 5.0
"""
import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import yaml

from utils.backtest import load_data
from engine.options_overlay import _bps_pnl_at_expiry, _bps_premium, RISK_FREE_RATE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
BACKUP_DIR = CONFIG_DIR / "backups"
REPORT_DIR = PROJECT_ROOT / "reports" / "rebalance"

# ── Constants ──
DEFAULT_DON = {'lb': 20, 'ex': 10, 'atr': 3.0, 'sl': 0, 'mhd': 0, 'sizing': 'full'}
DEFAULT_BPS = {'alloc': 0.30, 'short': 0.95, 'long': 0.90}

# All available tickers (will be filtered to those with 3Y data)
ALL_TICKERS = [
    '0002.HK', '0003.HK', '0005.HK', '0012.HK', '0016.HK', '0017.HK',
    '0027.HK', '0066.HK', '0175.HK', '0290.HK', '0291.HK', '0386.HK',
    '0388.HK', '0688.HK', '0700.HK', '0728.HK', '0762.HK', '0823.HK',
    '0857.HK', '0883.HK', '0939.HK', '0941.HK', '0960.HK', '0968.HK',
    '0981.HK', '1024.HK', '1038.HK', '1093.HK', '1109.HK', '1138.HK',
    '1177.HK', '1211.HK', '1288.HK', '1299.HK', '1398.HK', '1801.HK',
    '1810.HK', '1876.HK', '1879.HK', '1888.HK', '1919.HK', '1928.HK',
    '2015.HK', '2020.HK', '2269.HK', '2318.HK', '2319.HK', '2331.HK',
    '2382.HK', '2388.HK', '2601.HK', '2628.HK', '2688.HK', '3690.HK',
    '3968.HK', '3988.HK', '6862.HK', '9618.HK', '9868.HK', '9880.HK',
    '9888.HK', '9961.HK', '9988.HK', '9999.HK',
]

SECTORS = {
    'Banks': ['0005.HK', '0939.HK', '1288.HK', '1398.HK', '2388.HK', '3988.HK', '3968.HK'],
    'Insurance': ['1299.HK', '2628.HK', '2318.HK', '2601.HK'],
    'Properties': ['0012.HK', '0016.HK', '0017.HK', '0823.HK', '1109.HK', '0688.HK'],
    'Utilities': ['0002.HK', '0003.HK', '0066.HK', '1038.HK'],
    'Telecom/IT': ['0700.HK', '0941.HK', '0762.HK', '1888.HK', '2382.HK'],
    'Energy': ['0386.HK', '0857.HK', '0883.HK'],
    'Consumer': ['0291.HK', '0960.HK', '1177.HK', '1211.HK', '1810.HK', '1928.HK',
                 '2015.HK', '2020.HK', '2269.HK', '2319.HK', '2688.HK', '9999.HK'],
    'Tech/Internet': ['0700.HK', '1024.HK', '1801.HK', '1810.HK', '3690.HK',
                      '6862.HK', '9618.HK', '9888.HK', '9988.HK', '9999.HK'],
    'Healthcare': ['1177.HK', '2269.HK', '1879.HK', '9961.HK'],
    'Industrial': ['0728.HK', '1093.HK', '1138.HK', '1876.HK'],
    'Others': ['0027.HK', '0175.HK', '0290.HK', '0968.HK', '0981.HK',
               '1919.HK', '2331.HK', '9868.HK', '9880.HK'],
}


def classify(t):
    for s, ts in SECTORS.items():
        if t in ts:
            return s
    return 'Other'


# ── Backtest helpers (same logic as scan_all_stocks) ──
def compute_ma200(df):
    return df['close'].rolling(200).mean()


def run_bps_simple(df, cal, bps_cfg, protection='MA200'):
    cap, short_pct, long_pct = bps_cfg['alloc'], bps_cfg['short'], bps_cfg['long']
    ma200 = compute_ma200(df)
    date_to_idx = {str(dt.date()): i for i, dt in enumerate(df['date'])}
    cal_series = pd.Series(cal.values)
    ym = cal_series.dt.to_period('M')
    month_end_mask = ym != ym.shift(-1)
    from pandas import Timestamp
    month_end_dates = set(Timestamp(dt) for dt in cal_series[month_end_mask.values])

    total_pnl = 0.0
    trades_count = 0
    wins = 0
    active_trades = []

    for day_idx in range(len(cal_series)):
        date = cal_series.iloc[day_idx]
        date_str = str(date.date())
        if date_str not in date_to_idx:
            continue
        idx = date_to_idx[date_str]
        current_price = float(df.iloc[idx]['close'])

        for t in list(active_trades):
            if day_idx >= t['exit_idx']:
                exp_date_str = str(cal_series.iloc[t['exit_idx']].date())
                if exp_date_str in date_to_idx:
                    exp_idx = date_to_idx[exp_date_str]
                    exp_price = float(df.iloc[exp_idx]['close'])
                else:
                    exp_price = current_price
                pnl = _bps_pnl_at_expiry(t['entry_price'], t['entry_price'] * short_pct,
                                         t['entry_price'] * long_pct,
                                         t['net_credit'], exp_price) * t['contracts']
                total_pnl += pnl
                trades_count += 1
                if pnl > 0:
                    wins += 1
                active_trades.remove(t)

        if date not in month_end_dates:
            continue

        sigma = float(df.iloc[idx]['vol_20d']) if not pd.isna(df.iloc[idx].get('vol_20d', np.nan)) else 0.35
        skip_bps = False
        if protection == 'MA200':
            ma200_val = ma200.iloc[idx] if idx < len(ma200) else np.nan
            if not pd.isna(ma200_val) and current_price < ma200_val:
                skip_bps = True

        if not skip_bps:
            bps_capital = 100000 * cap
            net_credit = _bps_premium(current_price, current_price * short_pct,
                                      current_price * long_pct, 30/365.0, sigma)
            spread_width = (short_pct - long_pct) * current_price
            max_loss_per_contract = max(0.01, spread_width - net_credit) * 100
            if max_loss_per_contract <= 0 or bps_capital <= 0:
                continue
            contracts = max(1, int(bps_capital / max_loss_per_contract))
            expiry_idx = min(day_idx + 30, len(cal_series) - 1)
            active_trades.append({
                'entry_price': current_price, 'net_credit': net_credit,
                'contracts': contracts, 'max_loss': max_loss_per_contract * contracts,
                'exit_idx': expiry_idx,
            })

    for t in active_trades:
        last_price = float(df.iloc[-1]['close'])
        pnl = _bps_pnl_at_expiry(t['entry_price'], t['entry_price'] * short_pct,
                                 t['entry_price'] * long_pct,
                                 t['net_credit'], last_price) * t['contracts']
        total_pnl += pnl
        trades_count += 1
        if pnl > 0:
            wins += 1

    win_rate = round(wins / max(trades_count, 1) * 100, 1)
    return total_pnl, trades_count, win_rate


def donchian_backtest(df, params):
    lb, ex, atr_s, sl, mhd = params['lb'], params['ex'], params['atr'], params['sl'], params['mhd']
    prices = df['close'].values
    high = df['high'].values
    low = df['low'].values
    n = len(prices)

    tr = np.zeros(n)
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - prices[i-1]), abs(low[i] - prices[i-1]))
    atr = pd.Series(tr).rolling(14).mean().values
    don_high = pd.Series(high).rolling(lb).max().values
    don_exit = pd.Series(prices).rolling(ex).max().values if ex > 0 else None

    cap = 100000.0
    equity = [cap]
    in_pos = False
    entry_price = 0
    entry_idx = 0

    for i in range(1, n):
        if not in_pos and i > lb:
            if prices[i] > don_high[i-1]:
                in_pos = True
                entry_price = prices[i]
                entry_idx = i
        if in_pos:
            exit_sig = False
            if don_exit is not None and prices[i] < don_exit[i-1]:
                exit_sig = True
            elif atr_s > 0:
                trail = entry_price - atr[i] * atr_s * (prices[i] / entry_price)
                if prices[i] < trail:
                    exit_sig = True
            if mhd > 0 and (i - entry_idx) >= mhd:
                exit_sig = True
            if exit_sig:
                ret = (prices[i] - entry_price) / entry_price
                cap *= (1 + ret)
                in_pos = False
        if in_pos and i == n - 1:
            ret = (prices[i] - entry_price) / entry_price
            cap *= (1 + ret)
            in_pos = False
        equity.append(cap)

    return {'total_return_pct': (cap / 100000 - 1) * 100, 'final_capital': cap}


def scan_tickers(tickers: List[str], years: List[int]) -> List[Dict]:
    """Run full scan on list of tickers, return results sorted by combined annual return."""
    results = []
    for ticker in tickers:
        try:
            df = load_data(ticker)
        except FileNotFoundError:
            continue

        yr_dfs = {}
        has_all = True
        for year in years:
            yr_df = df[(df['date'] >= pd.Timestamp(f'{year}-01-01')) &
                       (df['date'] <= pd.Timestamp(f'{year}-12-31'))]
            if len(yr_df) < 100:
                has_all = False
                break
            yr_dfs[year] = yr_df

        if not has_all:
            continue

        for year in years:
            prices = yr_dfs[year]['close'].values
            rets = np.diff(prices) / prices[:-1]
            vol = pd.Series(np.concatenate([[0.35], np.abs(rets) * np.sqrt(252)]))
            yr_dfs[year] = yr_dfs[year].copy()
            yr_dfs[year]['vol_20d'] = vol.values[:len(yr_dfs[year])]

        stock_rets = {}
        stock_final = {}
        for year in years:
            stk = donchian_backtest(yr_dfs[year], DEFAULT_DON)
            stock_rets[year] = stk['total_return_pct']
            stock_final[year] = stk['final_capital']

        stock_3y_ret = (stock_final[years[-1]] / 100000 - 1) * 100

        bps_3y_pnl = 0
        bps_trades = 0
        bps_win = 0
        for year in years:
            pnl, n, wr = run_bps_simple(yr_dfs[year], yr_dfs[year]['date'], DEFAULT_BPS, 'MA200')
            bps_3y_pnl += pnl
            bps_trades += n
            bps_win += (n * wr / 100) if n > 0 else 0

        bps_wr = round(bps_win / max(bps_trades, 1) * 100, 1)
        combined_cap = stock_final[years[-1]] + bps_3y_pnl

        if years[-1] - years[0] + 1 > 0:
            n_years = years[-1] - years[0] + 1
            combined_annual = ((combined_cap / 100000) ** (1 / n_years) - 1) * 100 if combined_cap > 0 else -100
        else:
            combined_annual = 0.0

        results.append({
            'ticker': ticker,
            'sector': classify(ticker),
            'stock_3y_ret': round(stock_3y_ret, 1),
            'stock_2023': round(stock_rets[years[0]], 1),
            'stock_2024': round(stock_rets[years[1]], 1),
            'stock_2025': round(stock_rets[years[2]], 1),
            'bps_3y_pnl': round(bps_3y_pnl),
            'bps_trades': bps_trades,
            'bps_win_rate': bps_wr,
            'combined_annual': round(combined_annual, 2),
        })

    return sorted(results, key=lambda r: r['combined_annual'], reverse=True)


def generate_report(results: List[Dict], output_path: Path):
    """Generate JSON + CSV report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # JSON
    with open(output_path.with_suffix('.json'), 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'n_tickers': len(results),
            'results': results,
        }, f, indent=2)

    # CSV
    csv_path = output_path.with_suffix('.csv')
    pd.DataFrame(results).to_csv(csv_path, index=False)

    print(f'Report saved: {output_path.with_suffix(".json")}')
    print(f'CSV saved:    {csv_path}')
    return csv_path


def update_configs(selected: List[Dict], min_annual: float = 0):
    """Update backtest.yaml and options_overlay.yaml with selected tickers."""
    # Filter: positive combined annual return, not terrible stock
    qualified = [r for r in selected
                 if r['combined_annual'] > min_annual and r['stock_3y_ret'] > -20]

    selected_tickers = [r['ticker'] for r in qualified]

    # Backup current configs
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    for cfg in ('backtest.yaml', 'options_overlay.yaml'):
        src = CONFIG_DIR / cfg
        if src.exists():
            dst = BACKUP_DIR / f'{cfg}.{ts}.bak'
            shutil.copy2(src, dst)
            print(f'Backup: {dst}')

    # Update backtest.yaml tickers list
    bt_path = CONFIG_DIR / 'backtest.yaml'
    with open(bt_path) as f:
        bt = yaml.safe_load(f)

    # Preserve existing optimized strategies, add missing tickers
    existing_tickers = bt.get('tickers', [])
    existing_strategies = bt.get('strategies', {})

    # Remove tickers no longer qualified
    new_tickers = [t for t in existing_tickers if t in selected_tickers]
    for t in selected_tickers:
        if t not in new_tickers:
            new_tickers.append(t)

    bt['tickers'] = new_tickers

    # Ensure all new tickers have default strategy entries
    for t in new_tickers:
        if t not in existing_strategies:
            existing_strategies[t] = {
                'strategy': 'Donchian',
                'lookback': 20,
                'exit': 10,
                'atr_stop': 2.0,
            }
    bt['strategies'] = existing_strategies

    with open(bt_path, 'w') as f:
        yaml.dump(bt, f, default_flow_style=False, allow_unicode=True)
    print(f'Updated: {bt_path} ({len(new_tickers)} tickers)')

    # Update options_overlay.yaml
    ov_path = CONFIG_DIR / 'options_overlay.yaml'
    with open(ov_path) as f:
        ov = yaml.safe_load(f)

    existing_per_ticker = ov.get('per_ticker', {})
    for t in new_tickers:
        if t not in existing_per_ticker:
            existing_per_ticker[t] = {
                'bps': {
                    'enabled': True,
                    'capital_pct': 0.30,
                    'short_strike_pct': 0.95,
                    'long_strike_pct': 0.90,
                }
            }
    ov['per_ticker'] = existing_per_ticker

    with open(ov_path, 'w') as f:
        yaml.dump(ov, f, default_flow_style=False, allow_unicode=True)
    print(f'Updated: {ov_path}')

    return selected_tickers


def main():
    parser = argparse.ArgumentParser(description='Quarterly Stock Universe Rebalance')
    parser.add_argument('--apply', action='store_true',
                        help='Actually update config files')
    parser.add_argument('--min-annual', type=float, default=0.0,
                        help='Minimum combined annual return % (default: 0.0)')
    parser.add_argument('--years', type=str, default='2023,2024,2025',
                        help='Backtest years (comma separated, default: 2023,2024,2025)')
    args = parser.parse_args()

    years = [int(y) for y in args.years.split(',')]
    print(f'Hermes Invest Quarterly Rebalance')
    print(f'Backtest period: {years[0]}-{years[-1]}')
    print(f'Scanning {len(ALL_TICKERS)} tickers...')
    print()

    results = scan_tickers(ALL_TICKERS, years)
    print(f'Scanned {len(results)} tickers with data')
    print()

    # Generate report
    report_path = REPORT_DIR / f'rebalance_{datetime.now().strftime("%Y%m%d")}'
    generate_report(results, report_path)

    # Print top 30
    print()
    print(f'{"Rank":>4} {"Ticker":>8} {"Sector":>15} {"Stock3Y":>8} {"BPS P&L":>9} {"Comb Ann":>8}')
    print('-' * 60)
    for i, r in enumerate(results[:30]):
        print(f'{i+1:>4} {r["ticker"]:>8} {r["sector"]:>15} '
              f'{r["stock_3y_ret"]:>+6.1f}% {r["bps_3y_pnl"]:>+8,.0f} '
              f'{r["combined_annual"]:>+6.2f}%')

    # Apply if requested
    if args.apply:
        print()
        print(f'Applying config update (min annual: {args.min_annual}%)...')
        selected = update_configs(results, min_annual=args.min_annual)
        print(f'Selected {len(selected)} tickers')
        print(f'New ticker list: {", ".join(selected[:10])}...')
    else:
        print()
        print('Dry run — no config files changed.')
        print('Use --apply to update configs.')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Scan all HK stocks for Donchian + BPS 3Y performance (2023-2025)

Tests each ticker with default Donchian params + default BPS config
to find which stocks are good candidates for options overlay.
"""
import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
from pathlib import Path
from utils.backtest import load_data, DATA_DIR
from engine.options_overlay import (
    OptionsOverlay, OverlayConfig, OptionTrade,
    _bps_pnl_at_expiry, _bps_premium,
    RISK_FREE_RATE, SHARES_PER_LOT,
)

DEFAULT_DON = {'lb': 20, 'ex': 10, 'atr': 3.0, 'sl': 0, 'mhd': 0, 'sizing': 'full'}
DEFAULT_BPS = {'alloc': 0.30, 'short': 0.95, 'long': 0.90}


def compute_ma200(df):
    return df['close'].rolling(200).mean()


def compute_ma50(df):
    return df['close'].rolling(50).mean()


def run_bps_simple(df, cal, bps_cfg, protection='MA200'):
    cap, short_pct, long_pct = bps_cfg['alloc'], bps_cfg['short'], bps_cfg['long']
    ma200 = compute_ma200(df)

    date_to_idx = {}
    for i, dt in enumerate(df['date']):
        date_to_idx[str(dt.date())] = i

    cal_series = pd.Series(cal.values)
    ym = cal_series.dt.to_period('M')
    month_end_mask = ym != ym.shift(-1)
    from pandas import Timestamp
    month_end_dates = set()
    for dt in cal_series[month_end_mask.values]:
        month_end_dates.add(Timestamp(dt))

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
                'entry_price': current_price,
                'net_credit': net_credit,
                'contracts': contracts,
                'max_loss': max_loss_per_contract * contracts,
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
    lookback = params['lb']
    exit_lb = params['ex']
    atr_stop = params['atr']
    stop_loss_pct = params['sl']
    max_hold = params['mhd']
    sizing = params['sizing']

    prices = df['close'].values
    high = df['high'].values
    low = df['low'].values
    dates = df['date'].values
    n = len(prices)

    tr = np.zeros(n)
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - prices[i-1]), abs(low[i] - prices[i-1]))
    atr = pd.Series(tr).rolling(14).mean().values

    don_high = pd.Series(high).rolling(lookback).max().values
    don_low = pd.Series(low).rolling(lookback).min().values
    don_exit = pd.Series(prices).rolling(exit_lb).max().values if exit_lb > 0 else None

    capital = 100000.0
    equity = [capital]
    in_position = False
    entry_price = 0.0
    entry_idx = 0
    trades = []

    for i in range(1, n):
        if not in_position and i > lookback:
            if prices[i] > don_high[i-1]:
                in_position = True
                entry_price = prices[i]
                entry_idx = i
                trades.append({'type': 'BUY', 'date': dates[i], 'price': entry_price})

        if in_position:
            exit_signal = False
            exit_reason = ''
            if don_exit is not None and prices[i] < don_exit[i-1]:
                exit_signal = True
                exit_reason = 'donchian_exit'
            elif atr_stop > 0:
                trail_stop = entry_price - atr[i] * atr_stop * (prices[i] / entry_price)
                if prices[i] < trail_stop:
                    exit_signal = True
                    exit_reason = 'atr_stop'
            if max_hold > 0 and (i - entry_idx) >= max_hold:
                exit_signal = True
                exit_reason = 'max_hold'
            if exit_signal:
                ret = (prices[i] - entry_price) / entry_price
                capital *= (1 + ret)
                trades.append({'type': 'SELL', 'date': dates[i], 'price': prices[i],
                              'pnl': capital - equity[-1], 'reason': exit_reason})
                in_position = False

        if in_position and i == n - 1:
            ret = (prices[i] - entry_price) / entry_price
            capital *= (1 + ret)
            trades.append({'type': 'SELL', 'date': dates[i], 'price': prices[i],
                          'pnl': capital - equity[-1], 'reason': 'end_of_data'})
            in_position = False

        equity.append(capital)

    total_ret_pct = (capital / 100000 - 1) * 100
    return {'total_return_pct': total_ret_pct, 'final_capital': capital, 'trades': trades}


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


def classify_ticker(t):
    for sector, tickers in SECTORS.items():
        if t in tickers:
            return sector
    return 'Other'


# ── Run ──
years = [2023, 2024, 2025]

print('{:>8} {:>15} {:>8} {:>8} {:>8} {:>8}  {:>9}  {:>9} {:>7} {:>5} {:>5}'.format(
    'Ticker', 'Sector', '2023 Stk', '2024 Stk', '2025 Stk', '3Y Stk%',
    'BPS P&L', '3Y Comb', 'Ann%', 'Trd', 'WR%'))
print('=' * 105)

results = []

for ticker in ALL_TICKERS:
    try:
        df = load_data(ticker)
    except FileNotFoundError:
        continue

    yr_dfs = {}
    has_all = True
    for year in years:
        yr_df = df[(df['date'] >= pd.Timestamp('{}-01-01'.format(year))) &
                   (df['date'] <= pd.Timestamp('{}-12-31'.format(year)))]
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

    stock_3y_ret = (stock_final[2025] / 100000 - 1) * 100

    bps_3y_pnl = 0
    bps_trades_total = 0
    bps_win_total = 0
    for year in years:
        pnl, n, wr = run_bps_simple(yr_dfs[year], yr_dfs[year]['date'], DEFAULT_BPS, 'MA200')
        bps_3y_pnl += pnl
        bps_trades_total += n
        bps_win_total += (n * wr / 100) if n > 0 else 0

    bps_win_rate = round(bps_win_total / max(bps_trades_total, 1) * 100, 1)

    combined_capital = stock_final[2025] + bps_3y_pnl
    combined_3y_ret = (combined_capital / 100000 - 1) * 100
    combined_annual = ((combined_capital / 100000) ** (1/3) - 1) * 100

    sector = classify_ticker(ticker)

    results.append({
        'ticker': ticker,
        'sector': sector,
        'stock_3y_ret': stock_3y_ret,
        'stock_2023': stock_rets[2023],
        'stock_2024': stock_rets[2024],
        'stock_2025': stock_rets[2025],
        'bps_3y_pnl': bps_3y_pnl,
        'bps_trades': bps_trades_total,
        'bps_win_rate': bps_win_rate,
        'combined_3y_ret': combined_3y_ret,
        'combined_annual': combined_annual,
    })

    print('{:>8} {:>15} {:>+7.1f}% {:>+7.1f}% {:>+7.1f}% {:>+7.1f}%  {:>+8,.0f}  {:>+8.1f}% {:>+6.2f}% {:>4} {:>4.0f}%'.format(
        ticker, sector,
        stock_rets[2023], stock_rets[2024], stock_rets[2025], stock_3y_ret,
        bps_3y_pnl,
        combined_3y_ret, combined_annual,
        bps_trades_total, bps_win_rate))


print('\n' + '=' * 105)
print('SUMMARY: Sorted by Combined Annual Return')
print('=' * 105)
print('{:>8} {:>15} {:>8} {:>9} {:>8} {:>7} {:>5} {:>4}'.format(
    'Ticker', 'Sector', 'Stock 3Y', 'BPS P&L', 'Comb 3Y', 'Ann%', 'Trd', 'WR%'))
print('-' * 70)

results_sorted = sorted(results, key=lambda r: r['combined_annual'], reverse=True)

for r in results_sorted:
    print('{:>8} {:>15} {:>+7.1f}% {:>+8,.0f} {:>+7.1f}% {:>+6.2f}% {:>4} {:>3.0f}%'.format(
        r['ticker'], r['sector'],
        r['stock_3y_ret'], r['bps_3y_pnl'],
        r['combined_3y_ret'], r['combined_annual'],
        r['bps_trades'], r['bps_win_rate']))

print('\n\n=== BEST CANDIDATES FOR OPTIONS OVERLAY ===')
print('(Positive combined annual return, sorted by combined return)')
best = [r for r in results_sorted if r['combined_annual'] > 0 and r['stock_3y_ret'] > -20]
print('{:>8} {:>15} {:>8} {:>9} {:>8} {:>7} {:>5}'.format(
    'Ticker', 'Sector', 'Stock 3Y', 'BPS P&L', 'Comb 3Y', 'Ann%', 'BPS WR'))
print('-' * 65)
for r in best:
    print('{:>8} {:>15} {:>+7.1f}% {:>+8,.0f} {:>+7.1f}% {:>+6.2f}% {:>4.0f}%'.format(
        r['ticker'], r['sector'],
        r['stock_3y_ret'], r['bps_3y_pnl'],
        r['combined_3y_ret'], r['combined_annual'],
        r['bps_win_rate']))

print('\nTotal qualified: {} / {}'.format(len(best), len(results)))

#!/usr/bin/env python3
"""
Donchian Parameter Optimization
================================
Grid search: lookback(10-40) x exit_lookback(5-20) x atr_stop(1.0-4.0)
Then test: stop_loss_pct, max_hold_days, position_sizing, volume_filter
to find best stock return per ticker.

Finally combine best Donchian + best BPS config.
"""
import sys, json
sys.path.insert(0, '.')
from pipeline import _run_donchian_backtest
from utils.backtest import load_data
from engine.options_overlay import OptionsOverlay, OverlayConfig
import pandas as pd
import numpy as np

tickers = ['0700.HK', '0005.HK', '2318.HK', '3690.HK', '9988.HK']

# Phase 1: Grid search (core params)
print('=' * 60)
print('PHASE 1: Core Donchian Grid Search')
print('lookback=10..40, exit=5..20, atr_stop=1.0..4.0')
print('=' * 60)

lookbacks = list(range(10, 45, 5))     # 10,15,20,25,30,35,40
exits = list(range(5, 25, 5))          # 5,10,15,20
atr_stops = [1.0, 2.0, 3.0, 4.0]
total_combos = len(lookbacks) * len(exits) * len(atr_stops)

best_params = {}

for ticker in tickers:
    df = load_data(ticker)
    print(f'\n📊 {ticker} ({total_combos} combos)...')
    results = []

    for lb in lookbacks:
        for ex in exits:
            for atr in atr_stops:
                r = _run_donchian_backtest(df, lookback=lb, exit_lookback=ex,
                                            atr_stop=atr, initial_capital=100000)
                results.append({
                    'lookback': lb, 'exit': ex, 'atr_stop': atr,
                    'total_return': r['total_return_pct'],
                    'sharpe': r['sharpe'],
                    'max_dd': r['max_dd_pct'],
                    'n_trades': r['n_trades'],
                    'win_rate': r['win_rate_pct'],
                })

    # Best by total return
    best = max(results, key=lambda r: r['total_return'])
    # Best by Sharpe (risk-adjusted)
    best_sharpe = max(results, key=lambda r: r['sharpe'])

    best_params[ticker] = {
        'best_return': best,
        'best_sharpe': best_sharpe,
    }
    print(f'  Best Return:  lb={best["lookback"]:>2} exit={best["exit"]:>2} atr={best["atr_stop"]:.1f}  '
          f'return={best["total_return"]:+.2f}%  sharpe={best["sharpe"]:.2f}  dd={best["max_dd"]:.1f}%')
    print(f'  Best Sharpe:  lb={best_sharpe["lookback"]:>2} exit={best_sharpe["exit"]:>2} atr={best_sharpe["atr_stop"]:.1f}  '
          f'return={best_sharpe["total_return"]:+.2f}%  sharpe={best_sharpe["sharpe"]:.2f}  dd={best_sharpe["max_dd"]:.1f}%')

# Phase 2: Test advanced features on best-return params
print('\n' + '=' * 60)
print('PHASE 2: Advanced Features (stop_loss, max_hold, position_sizing)')
print('=' * 60)

advanced_best = {}
for ticker in tickers:
    df = load_data(ticker)
    bp = best_params[ticker]['best_return']
    lb = bp['lookback']
    ex = bp['exit']
    atr = bp['atr_stop']

    print(f'\n📊 {ticker} (base: lb={lb} exit={ex} atr={atr})')

    candidates = []

    # Baseline (no extras)
    r = _run_donchian_backtest(df, lookback=lb, exit_lookback=ex, atr_stop=atr)
    baseline_ret = r['total_return_pct']
    baseline_sharpe = r['sharpe']
    candidates.append(('BASELINE', 0, 0, baseline_ret, baseline_sharpe, r['max_dd_pct']))
    print(f'  BASELINE: {baseline_ret:+.2f}%  sharpe={baseline_sharpe:.2f}  dd={r["max_dd_pct"]:.1f}%')

    # Hard stop-loss: 5%, 8%, 12%, 15%
    for sl_pct in [5, 8, 12, 15]:
        r = _run_donchian_backtest(df, lookback=lb, exit_lookback=ex, atr_stop=atr,
                                    stop_loss_pct=sl_pct)
        delta = r['total_return_pct'] - baseline_ret
        candidates.append((f'SL{sl_pct}%', sl_pct, 0, r['total_return_pct'], r['sharpe'], r['max_dd_pct']))
        print(f'  SL{sl_pct:>2}%:     {r["total_return_pct"]:+.2f}%  sharpe={r["sharpe"]:.2f}  dd={r["max_dd_pct"]:.1f}%  delta={delta:+.2f}%')

    # Max hold days: 30, 60, 90
    for mhd in [30, 60, 90]:
        r = _run_donchian_backtest(df, lookback=lb, exit_lookback=ex, atr_stop=atr,
                                    max_hold_days=mhd)
        delta = r['total_return_pct'] - baseline_ret
        candidates.append((f'HOLD{mhd}d', 0, mhd, r['total_return_pct'], r['sharpe'], r['max_dd_pct']))
        print(f'  HOLD{mhd:>2}d:   {r["total_return_pct"]:+.2f}%  sharpe={r["sharpe"]:.2f}  dd={r["max_dd_pct"]:.1f}%  delta={delta:+.2f}%')

    # Position sizing: half-kelly, volatility
    for sizing in ['kelly', 'volatility']:
        r = _run_donchian_backtest(df, lookback=lb, exit_lookback=ex, atr_stop=atr,
                                    position_sizing=sizing)
        delta = r['total_return_pct'] - baseline_ret
        candidates.append((sizing.upper(), 0, 0, r['total_return_pct'], r['sharpe'], r['max_dd_pct']))
        print(f'  {sizing.upper():>10}: {r["total_return_pct"]:+.2f}%  sharpe={r["sharpe"]:.2f}  dd={r["max_dd_pct"]:.1f}%  delta={delta:+.2f}%')

    best_candidate = max(candidates, key=lambda c: c[3])
    advanced_best[ticker] = {
        'config': best_candidate[0],
        'stop_loss_pct': best_candidate[1],
        'max_hold_days': best_candidate[2],
        'return': best_candidate[3],
        'sharpe': best_candidate[4],
        'max_dd': best_candidate[5],
        'baseline_return': baseline_ret,
        'baseline_sharpe': baseline_sharpe,
    }

# Phase 3: Combine best Donchian + best BPS
print('\n' + '=' * 60)
print('PHASE 3: Best Donchian + Best BPS Overlay')
print('=' * 60)

# Best BPS configs from earlier optimization scan
best_bps = {
    '0700.HK': {'allocation': 0.30, 'short_pct': 0.95, 'long_pct': 0.90, 'spread': 'wide'},
    '0005.HK': {'allocation': 0.30, 'short_pct': 0.98, 'long_pct': 0.96, 'spread': 'tight'},
    '2318.HK': {'allocation': 0.30, 'short_pct': 0.98, 'long_pct': 0.96, 'spread': 'tight'},
    '3690.HK': {'allocation': 0.30, 'short_pct': 0.95, 'long_pct': 0.90, 'spread': 'wide'},
    '9988.HK': {'allocation': 0.30, 'short_pct': 0.95, 'long_pct': 0.90, 'spread': 'wide'},
}

combined_report = []
for ticker in tickers:
    df = load_data(ticker)
    cal = df[df['date'] >= '2025-01-01']['date']
    adv = advanced_best[ticker]
    bp = best_params[ticker]

    # Stock: best Donchian
    bp_config = bp['best_return']
    sl = adv.get('stop_loss_pct', 0)
    mhd = adv.get('max_hold_days', 0)
    sizing = 'full'
    if 'SL' in adv['config']:
        sl_val = float(adv['config'].replace('SL', '').replace('%', ''))
        sl = sl_val
    elif 'HOLD' in adv['config']:
        mhd_val = int(adv['config'].replace('HOLD', '').replace('d', ''))
        mhd = mhd_val
    elif adv['config'] in ('KELLY', 'VOLATILITY'):
        sizing = adv['config'].lower()

    # Get baseline BPS from best Donchian params
    bps = best_bps[ticker]

    stock_r = _run_donchian_backtest(df,
        lookback=bp_config['lookback'],
        exit_lookback=bp_config['exit'],
        atr_stop=bp_config['atr_stop'],
        stop_loss_pct=sl, max_hold_days=mhd,
        position_sizing=sizing)

    stock_ret = stock_r['total_return_pct']

    cfg = OverlayConfig(
        bps_enabled=True, bps_capital_pct=bps['allocation'],
        bps_short_strike_pct=bps['short_pct'],
        bps_long_strike_pct=bps['long_pct'],
        cc_enabled=False, csp_enabled=False,
    )
    ov = OptionsOverlay(df, cfg)
    r = ov.run_overlay(cal)
    combined = stock_ret + (r['total_pnl'] / 100000 * 100)

    combined_report.append({
        'ticker': ticker,
        'donchian_params': f'lb={bp_config["lookback"]} exit={bp_config["exit"]} atr={bp_config["atr_stop"]:.1f}',
        'adv_feature': adv['config'],
        'stock_ret': round(stock_ret, 2),
        'stock_sharpe': round(stock_r['sharpe'], 3),
        'stock_dd': round(stock_r['max_dd_pct'], 1),
        'bps_config': f'bps{int(bps["allocation"]*100)}_{bps["spread"]}',
        'opt_pnl': round(r['total_pnl'], 2),
        'combined': round(combined, 2),
        'win_rate': r['win_rate_pct'],
    })

# Print summary
print(f'\n{"Ticker":>8} {"Donchian":>22} {"Adv":>12} {"Stock%":>8} {"Sharpe":>6} {"DD%":>6} '
      f'{"BPS":>12} {"Opt P&L":>10} {"Comb%":>8} {"Win%":>5}')
print('-' * 105)
for cr in combined_report:
    print(f'{cr["ticker"]:>8} {cr["donchian_params"]:>22} {cr["adv_feature"]:>12} '
          f'{cr["stock_ret"]:>+7.2f}% {cr["stock_sharpe"]:>6.2f} {cr["stock_dd"]:>5.1f}% '
          f'{cr["bps_config"]:>12} {cr["opt_pnl"]:>+9,.0f} {cr["combined"]:>+7.2f}% {cr["win_rate"]:>4.0f}%')

# Also compare vs default Donchian + best BPS
print('\n--- Improvement vs Default Donchian (lb=20 exit=10 atr=2.0) ---')
for cr in combined_report:
    ticker = cr['ticker']
    df = load_data(ticker)
    cal = df[df['date'] >= '2025-01-01']['date']
    bps = best_bps[ticker]
    stock_def = _run_donchian_backtest(df, lookback=20, exit_lookback=10, atr_stop=2.0)
    stock_def_ret = stock_def['total_return_pct']
    cfg = OverlayConfig(bps_enabled=True, bps_capital_pct=bps['allocation'],
                        bps_short_strike_pct=bps['short_pct'],
                        bps_long_strike_pct=bps['long_pct'],
                        cc_enabled=False, csp_enabled=False)
    r_def = OptionsOverlay(df, cfg).run_overlay(cal)
    comb_def = stock_def_ret + (r_def['total_pnl'] / 100000 * 100)
    delta = cr['combined'] - comb_def
    stock_delta = cr['stock_ret'] - stock_def_ret
    print(f'{ticker:>8}: stock {stock_def_ret:+.2f}% -> {cr["stock_ret"]:+.2f}%  (Δ{stock_delta:+.2f}%)  '
          f'combined {comb_def:+.2f}% -> {cr["combined"]:+.2f}%  (Δ{delta:+.2f}%)')

save_path = 'reports/optimize_donchian.json'
with open(save_path, 'w') as f:
    json.dump({'best_params': best_params, 'advanced': advanced_best, 'combined': combined_report},
              f, indent=2, default=str)
print(f'\nResults saved to {save_path}')

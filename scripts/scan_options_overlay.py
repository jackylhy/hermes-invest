#!/usr/bin/env python3
"""Scan diverse HK stocks with standard Donchian + BPS overlay"""
import sys, json
sys.path.insert(0, '.')
from pipeline import _run_donchian_backtest
from utils.backtest import load_data
from engine.options_overlay import OptionsOverlay, OverlayConfig

test_tickers = [
    '0005.HK', '0012.HK', '0823.HK', '1211.HK', '1810.HK',
    '2318.HK', '2382.HK', '9618.HK', '0700.HK', '3690.HK', '9988.HK',
]

results = []
for ticker in test_tickers:
    try:
        df = load_data(ticker)
    except FileNotFoundError:
        print(f'{ticker}: no data')
        continue

    stock_result = _run_donchian_backtest(
        df, lookback=20, exit_lookback=10, atr_stop=2.0,
        initial_capital=100000,
    )

    cfg = OverlayConfig(bps_enabled=True, bps_capital_pct=0.15,
                        cc_enabled=False, csp_enabled=False)
    overlay = OptionsOverlay(df, cfg)
    cal = df[df['date'] >= '2025-01-01']['date']
    ov_result = overlay.run_overlay(cal)

    stock_ret = stock_result.get('total_return_pct', 0)
    option_pnl = ov_result.get('total_pnl', 0)
    combined = stock_ret + (option_pnl / 100000 * 100)

    print(f'{ticker:>8}: stock={stock_ret:+6.2f}%  opt_pnl={option_pnl:+,.0f}HKD  '
          f'combined={combined:+6.2f}%  trades={ov_result["n_trades"]}  '
          f'win={ov_result["win_rate_pct"]:.0f}%')
    results.append({
        'ticker': ticker,
        'stock_return_pct': round(stock_ret, 2),
        'option_pnl': round(option_pnl, 2),
        'combined_return_pct': round(combined, 2),
        'option_trades': ov_result['n_trades'],
        'option_win_rate': ov_result['win_rate_pct'],
        'stock_sharpe': stock_result.get('sharpe', 0),
        'stock_max_dd': stock_result.get('max_dd_pct', 0),
    })

results.sort(key=lambda r: r['combined_return_pct'], reverse=True)

print()
print('=' * 95)
hdr = f"{'Rank':>4} {'Ticker':>8} {'Stock%':>8} {'OptP&L':>11} {'Combd%':>9} {'Trd':>5} {'Win':>6} {'Sharpe':>7} {'MaxDD':>7}  {'Note'}"
print(hdr)
print('=' * 95)
for i, r in enumerate(results, 1):
    notes = []
    if r['option_pnl'] >= 15000:
        notes.append('BPS高效')
    elif r['option_pnl'] <= 0:
        notes.append('BPS虧損')
    if r['stock_return_pct'] < -10 and r['option_pnl'] > 0:
        notes.append('減虧')
    elif r['stock_return_pct'] < -10 and r['option_pnl'] <= 0:
        notes.append('雙輸')
    if r['stock_max_dd'] <= 15:
        notes.append('低回撤')
    note = '|'.join(notes) if notes else ''
    print(f"{i:>4} {r['ticker']:>8} {r['stock_return_pct']:>+7.2f}% "
          f"{r['option_pnl']:>+10,.0f} {r['combined_return_pct']:>+8.2f}% "
          f"{r['option_trades']:>5} {r['option_win_rate']:>5.0f}% "
          f"{r['stock_sharpe']:>6.3f} {r['stock_max_dd']:>6.1f}%  {note}")


# Save to JSON
with open('reports/options_overlay_scan.json', 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f'\nFull results saved to reports/options_overlay_scan.json')

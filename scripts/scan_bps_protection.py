#!/usr/bin/env python3
"""
BPS Protection Strategy Scan
=============================
Test 4 protection methods across 2023-2025 to find which best
limits bear-market BPS losses while preserving bull-market upside.

Methods:
  0. NO_PROTECTION — current BPS (baseline)
  1. TREND_FILTER  — skip BPS when price < MA200
  2. TREND_FILTER_MA50 — skip BPS when price < MA50
  3. BPS_STOP_LOSS — exit BPS early if loss > 50% of max loss
  4. TREND_MA200 + SL — both protections together
  5. NO_BPS_IN_BEAR — skip BPS entirely if any month-end price < start-of-year price -5%
  6. REDUCED_BPS — cut BPS allocation by half when in downtrend (below MA200)
"""
import sys
sys.path.insert(0, '.')
from pipeline import _run_donchian_backtest
from utils.backtest import load_data
from engine.options_overlay import (
    OptionsOverlay, OverlayConfig, OptionTrade,
    _bps_pnl_at_expiry, _bps_premium,
    RISK_FREE_RATE, SHARES_PER_LOT,
)
import pandas as pd
import numpy as np

tickers = ['0005.HK', '0700.HK', '2318.HK', '3690.HK', '9988.HK']

# Per-ticker Donchian params (optimized)
DON_PARAMS = {
    '0005.HK': {'lb':10, 'ex':20, 'atr':3.0, 'sl':0, 'mhd':0, 'sizing':'full'},
    '0700.HK': {'lb':40, 'ex':10, 'atr':2.0, 'sl':0, 'mhd':0, 'sizing':'full'},
    '2318.HK': {'lb':15, 'ex':15, 'atr':4.0, 'sl':0, 'mhd':90, 'sizing':'full'},
    '3690.HK': {'lb':25, 'ex':10, 'atr':3.0, 'sl':5, 'mhd':60, 'sizing':'kelly'},
    '9988.HK': {'lb':40, 'ex':5, 'atr':2.0, 'sl':8, 'mhd':30, 'sizing':'full'},
}
# Per-ticker BPS config (best from earlier scan)
BPS_CONFIG = {
    '0005.HK': {'alloc':0.30, 'short':0.98, 'long':0.96},
    '0700.HK': {'alloc':0.30, 'short':0.95, 'long':0.90},
    '2318.HK': {'alloc':0.30, 'short':0.98, 'long':0.96},
    '3690.HK': {'alloc':0.30, 'short':0.95, 'long':0.90},
    '9988.HK': {'alloc':0.30, 'short':0.95, 'long':0.90},
}

def compute_ma200(df):
    """Compute 200-day MA"""
    return df['close'].rolling(200).mean()

def compute_ma50(df):
    """Compute 50-day MA"""
    return df['close'].rolling(50).mean()

def run_bps_with_protection(df, cal, protection, bps_cfg):
    """
    Run BPS with protection method.
    Returns total P&L and trade count.
    """
    cap, short_pct, long_pct = bps_cfg['alloc'], bps_cfg['short'], bps_cfg['long']
    ma200 = compute_ma200(df)
    ma50 = compute_ma50(df)

    # Build date->idx mapping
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
    sl_triggered_count = 0

    # Track active options with intra-expiry stop-loss monitoring
    active_trades = []  # list of dicts with entry info

    for day_idx in range(len(cal_series)):
        date = cal_series.iloc[day_idx]
        date_str = str(date.date())
        if date_str not in date_to_idx:
            continue
        idx = date_to_idx[date_str]
        current_price = float(df.iloc[idx]['close'])

        # ── Check intra-period stop-loss for active BPS trades ──
        if protection in ('BPS_SL', 'MA200_SL'):
            for t in list(active_trades):
                pnl_now = _bps_pnl_at_expiry(t['entry_price'], t['entry_price'] * short_pct,
                                              t['entry_price'] * long_pct,
                                              t['net_credit'], current_price) * t['contracts']
                max_loss = t['max_loss']
                if max_loss > 0 and pnl_now <= -max_loss * 0.5:
                    total_pnl += pnl_now
                    trades_count += 1
                    if pnl_now > 0:
                        wins += 1
                    sl_triggered_count += 1
                    active_trades.remove(t)

        # ── Check expiry ──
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

        # ── Skip if not month-end ──
        if date not in month_end_dates:
            continue

        sigma = float(df.iloc[idx]['vol_20d']) if not pd.isna(df.iloc[idx].get('vol_20d', np.nan)) else 0.35

        # ── Protection checks ──
        skip_bps = False
        multiplier = 1.0  # for REDUCED_BPS

        if protection == 'MA200':
            # Skip BPS if price < MA200 (bear market filter)
            ma200_val = ma200.iloc[idx] if idx < len(ma200) else np.nan
            if not pd.isna(ma200_val) and current_price < ma200_val:
                skip_bps = True

        elif protection == 'MA50':
            ma50_val = ma50.iloc[idx] if idx < len(ma50) else np.nan
            if not pd.isna(ma50_val) and current_price < ma50_val:
                skip_bps = True

        elif protection == 'MA200_SL':
            ma200_val = ma200.iloc[idx] if idx < len(ma200) else np.nan
            if not pd.isna(ma200_val) and current_price < ma200_val:
                skip_bps = True

        elif protection == 'NO_BPS_BEAR':
            # Skip if price is >5% below start-of-year price
            start_price = float(df[df['date'] >= '2023-01-01'].iloc[0]['close'])
            if current_price < start_price * 0.95:
                skip_bps = True

        elif protection == 'REDUCED_BPS':
            ma200_val = ma200.iloc[idx] if idx < len(ma200) else np.nan
            if not pd.isna(ma200_val) and current_price < ma200_val:
                multiplier = 0.5  # half allocation in bear

        # ── Enter BPS trade ──
        if not skip_bps:
            bps_capital = 100000 * cap * multiplier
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

    # Final close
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
    return total_pnl, trades_count, win_rate, sl_triggered_count


# ─── Run scan ───
protections = ['NONE', 'MA200', 'MA50', 'BPS_SL', 'MA200_SL', 'NO_BPS_BEAR', 'REDUCED_BPS']
years = [2023, 2024, 2025]

print(f'{"Ticker":>8} {"Protection":>15} {"2023 P&L":>10} {"2024 P&L":>10} {"2025 P&L":>10} {"3Y Total":>10} {"3Y Avg%":>10} {"Trades":>6} {"Win%":>5} {"SLs":>4}')
print('=' * 105)

all_results = []

for protection in protections:
    for ticker in tickers:
        df = load_data(ticker)
        bps = BPS_CONFIG[ticker]
        pnl_by_year = {}
        trades_by_year = {}
        win_by_year = {}
        sl_by_year = {}

        for year in years:
            yr_df = df[(df['date'] >= pd.Timestamp(f'{year}-01-01')) &
                       (df['date'] <= pd.Timestamp(f'{year}-12-31'))]
            cal = yr_df['date']
            if len(cal) < 50:
                pnl_by_year[year] = 0
                trades_by_year[year] = 0
                win_by_year[year] = 0
                sl_by_year[year] = 0
                continue

            pnl, n, wr, sl = run_bps_with_protection(yr_df, cal, protection, bps)
            pnl_by_year[year] = pnl
            trades_by_year[year] = n
            win_by_year[year] = wr
            sl_by_year[year] = sl

        total_pnl = sum(pnl_by_year.values())
        total_trades = sum(trades_by_year.values())
        avg_pct = total_pnl / 100000 * 100 / 3  # average annual %
        avg_win = np.mean([win_by_year[y] for y in years if trades_by_year[y] > 0]) if total_trades > 0 else 0
        total_sl = sum(sl_by_year.values())

        all_results.append({
            'ticker': ticker, 'protection': protection,
            'pnl_2023': pnl_by_year[2023], 'pnl_2024': pnl_by_year[2024],
            'pnl_2025': pnl_by_year[2025], 'total_pnl': total_pnl,
            'avg_annual_pct': avg_pct,
            'trades': total_trades, 'win_rate': round(avg_win, 1),
            'sl_count': total_sl,
        })

        print(f'{ticker:>8} {protection:>15} {pnl_by_year[2023]:>+9,.0f} {pnl_by_year[2024]:>+9,.0f} '
              f'{pnl_by_year[2025]:>+9,.0f} {total_pnl:>+9,.0f} {avg_pct:>+9.2f}% '
              f'{total_trades:>5} {avg_win:>4.0f}% {total_sl:>3}')

# ─── Summary by protection method ───
print('\n' + '=' * 105)
print('SUMMARY: Average across all tickers')
print('=' * 105)
print(f'{"Protection":>15} {"3Y P&L":>10} {"3Y Stock":>10} {"3Y Comb":>10} {"Avg Ann%":>10} {"Win%":>6} {"SLs":>5}')
print('-' * 65)

for protection in protections:
    pnls = [r for r in all_results if r['protection'] == protection]
    avg_pnl = np.mean([r['total_pnl'] for r in pnls])
    avg_ann = np.mean([r['avg_annual_pct'] for r in pnls])
    avg_wr = np.mean([r['win_rate'] for r in pnls])
    avg_sl = np.mean([r['sl_count'] for r in pnls])

    # Also compute combined: stock + BPS for 3 years
    stock_pnls = []
    combined_pnls = []
    for ticker in tickers:
        df = load_data(ticker)
        p = DON_PARAMS[ticker]
        for year in years:
            yr_df = df[(df['date'] >= pd.Timestamp(f'{year}-01-01')) &
                       (df['date'] <= pd.Timestamp(f'{year}-12-31'))]
            if len(yr_df) < 50:
                continue
            yr_stock = _run_donchian_backtest(yr_df,
                lookback=p['lb'], exit_lookback=p['ex'], atr_stop=p['atr'],
                stop_loss_pct=p['sl'], max_hold_days=p['mhd'],
                position_sizing=p['sizing'], initial_capital=100000)
            # Get BPS pnl for this protection
            bps_cfg = BPS_CONFIG[ticker]
            bps_pnl, _, _, _ = run_bps_with_protection(yr_df, yr_df['date'], protection, bps_cfg)
            stock_ret = yr_stock['total_return_pct']
            comb_ret = stock_ret + (bps_pnl / 100000 * 100)
            stock_pnls.append(stock_ret)
            combined_pnls.append(comb_ret)

    avg_stock_3y = np.mean(stock_pnls) / 3  # avg annual stock
    avg_comb_3y = np.mean(combined_pnls) / 3  # avg annual combined

    print(f'{protection:>15} {avg_pnl:>+9,.0f}  {avg_stock_3y:>+7.2f}% {avg_comb_3y:>+7.2f}% '
          f'{avg_ann:>+9.2f}% {avg_wr:>5.0f}% {avg_sl:>4.0f}')

# Best protection by metric
print('\n=== BEST PROTECTION BY METRIC ===')
for metric, key, higher_better in [
    ('Highest total P&L', 'total_pnl', True),
    ('Lowest 2023 loss', 'pnl_2023', False),
]:
    if higher_better:
        best = max(all_results, key=lambda r: r[key])
        worst = min(all_results, key=lambda r: r[key])
    else:
        best = min(all_results, key=lambda r: r[key])
        worst = max(all_results, key=lambda r: r[key])
    print(f'  {metric}: {best["protection"]:>15} / {best["ticker"]:>8} = {best[key]:>+,.0f}')
    print(f'  Worst:  {worst["protection"]:>15} / {worst["ticker"]:>8} = {worst[key]:>+,.0f}')

# Also show per-ticker best
print('\n=== PER-TICKER BEST PROTECTION ===')
for ticker in tickers:
    tr = [r for r in all_results if r['ticker'] == ticker]
    best = max(tr, key=lambda r: r['total_pnl'])
    print(f'  {ticker}: {best["protection"]:>15}  total_pnl={best["total_pnl"]:>+,.0f} '
          f'avg_ann={best["avg_annual_pct"]:+.2f}%  win={best["win_rate"]:.0f}%')

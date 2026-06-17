#!/usr/bin/env python3
"""
Comprehensive Options Overlay Optimization Scan
================================================
Systematically test ALL proposed improvements to find the best
stock + options configuration per ticker.

Improvement dimensions:
1. BPS allocation:             10%, 15%, 20%, 25%, 30% of NAV
2. BPS spread width:           wide(95/90), mid(97/94), tight(98/96)
3. Dynamic IV sizing:          on/off (scale capital by rolling vol / 0.35)
4. Covered Call buffer:         strike 103%/105%, cover 30%/50%
5. BPS early stop-loss:        on/off (exit at -50% of max loss)
6. Multi-factor stock scoring:  momentum+trend+low-vol composite
"""
import sys, json
sys.path.insert(0, '.')
from pipeline import _run_donchian_backtest
from utils.backtest import load_data, estimate_volatility
from engine.options_overlay import (
    OptionsOverlay, OverlayConfig, OptionTrade,
    _bps_pnl_at_expiry, _bps_premium, _call_premium,
    RISK_FREE_RATE, SHARES_PER_LOT,
)
from scripts.backtest_mf_options_combo import compute_mf_scores
import pandas as pd
import numpy as np

results = []

# ─── configs ───
tickers = ['0700.HK', '0005.HK', '2318.HK', '3690.HK', '9988.HK']
bps_allocations = [0.10, 0.15, 0.20, 0.25, 0.30]
spread_configs = [
    ('wide',  0.95, 0.90),
    ('mid',   0.97, 0.94),
    ('tight', 0.98, 0.96),
]

def run_single(df, cfg, cal):
    ov = OptionsOverlay(df, cfg)
    return ov.run_overlay(cal)

# ─── 1. BPS allocation x spread width (75 runs) ────────────
print('Phase 1: BPS allocation x spread width')
for ticker in tickers:
    df = load_data(ticker)
    cal = df[df['date'] >= '2025-01-01']['date']
    stock = _run_donchian_backtest(df, lookback=20, exit_lookback=10,
                                    atr_stop=2.0, initial_capital=100000)
    sr = stock['total_return_pct']
    for cap_pct in bps_allocations:
        for sname, short_pct, long_pct in spread_configs:
            cfg = OverlayConfig(
                bps_enabled=True, bps_capital_pct=cap_pct,
                bps_short_strike_pct=short_pct, bps_long_strike_pct=long_pct,
                cc_enabled=False, csp_enabled=False,
            )
            r = run_single(df, cfg, cal)
            combined = sr + (r['total_pnl'] / 100000 * 100)
            results.append({
                'ticker': ticker, 'allocation': cap_pct, 'spread': sname,
                'stock_ret': round(sr, 2),
                'opt_pnl': round(r['total_pnl'], 2),
                'combined': round(combined, 2),
                'n_trades': r['n_trades'],
                'win_rate': r['win_rate_pct'],
                'config': f'bps{int(cap_pct*100)}_{sname}',
            })

# ─── 2. Dynamic IV sizing ─────────────────────────────────
print('\nPhase 2: Dynamic IV sizing (20% wide baseline)')
for ticker in tickers:
    df = load_data(ticker)
    cal = df[df['date'] >= '2025-01-01']['date']
    stock = _run_donchian_backtest(df, lookback=20, exit_lookback=10,
                                    atr_stop=2.0, initial_capital=100000)
    sr = stock['total_return_pct']
    cfg = OverlayConfig(bps_enabled=True, bps_capital_pct=0.20,
                        bps_short_strike_pct=0.95, bps_long_strike_pct=0.90,
                        cc_enabled=False, csp_enabled=False)

    r_static = run_single(df, cfg, cal)
    static_pnl = r_static['total_pnl']
    combined_static = sr + (static_pnl / 100000 * 100)

    ov = OptionsOverlay(df, cfg)
    date_to_idx = {}
    for i, dt in enumerate(ov.df['date']):
        date_to_idx[str(dt.date())] = i
    cal_series = pd.Series(cal.values)
    ym = cal_series.dt.to_period('M')
    month_end_mask = ym != ym.shift(-1)
    from pandas import Timestamp
    month_end_dates = set()
    for dt in cal_series[month_end_mask.values]:
        month_end_dates.add(Timestamp(dt))

    total_pnl_dyn = 0.0
    n_trades_dyn = 0
    win_count = 0

    for day_idx in range(len(cal_series)):
        date = cal_series.iloc[day_idx]
        date_str = str(date.date())
        if date_str not in date_to_idx:
            continue
        idx = date_to_idx[date_str]
        current_price = float(ov.df.iloc[idx]['close'])
        if date not in month_end_dates:
            continue

        sigma = ov._sigma_for_date(idx)
        iv_mult = max(0.3, min(2.0, sigma / 0.35))
        bps_capital = 100000 * 0.20 * iv_mult
        net_credit = _bps_premium(current_price,
                                  current_price * 0.95,
                                  current_price * 0.90,
                                  30 / 365.0, sigma)
        spread_width = (0.95 - 0.90) * current_price
        max_loss_per_contract = max(0.01, spread_width - net_credit) * 100
        if max_loss_per_contract <= 0 or bps_capital <= 0:
            continue
        contracts = max(1, int(bps_capital / max_loss_per_contract))
        expiry_idx = min(day_idx + 30, len(cal_series) - 1)
        expiry_date_str = str(cal_series.iloc[expiry_idx].date())
        if expiry_date_str in date_to_idx:
            exp_idx_d = date_to_idx[expiry_date_str]
            expiry_price = float(ov.df.iloc[exp_idx_d]['close'])
        else:
            expiry_price = float(ov.df.iloc[-1]['close'])

        pnl_per_contract = _bps_pnl_at_expiry(current_price,
                                               current_price * 0.95,
                                               current_price * 0.90,
                                               net_credit, expiry_price)
        pnl = pnl_per_contract * contracts
        total_pnl_dyn += pnl
        n_trades_dyn += 1
        if pnl > 0:
            win_count += 1

    combined_dyn = sr + (total_pnl_dyn / 100000 * 100)
    win_rate_dyn = round(win_count / max(n_trades_dyn, 1) * 100, 1)
    delta = combined_dyn - combined_static
    print(f'  {ticker}: static={combined_static:+.2f}%  dynamic={combined_dyn:+.2f}%  delta={delta:+.2f}%')

    results.append({
        'ticker': ticker, 'allocation': 0.20, 'spread': 'dynamic_iv',
        'stock_ret': round(sr, 2),
        'opt_pnl': round(total_pnl_dyn, 2),
        'combined': round(combined_dyn, 2),
        'n_trades': n_trades_dyn,
        'win_rate': win_rate_dyn,
        'config': 'bps20_wide_dynamicIV',
    })

# ─── 3. BPS early stop-loss ────────────────────────────────
print('\nPhase 3: BPS stop-loss at -50% max loss (20% wide baseline)')
for ticker in tickers:
    df = load_data(ticker)
    cal = df[df['date'] >= '2025-01-01']['date']
    stock = _run_donchian_backtest(df, lookback=20, exit_lookback=10,
                                    atr_stop=2.0, initial_capital=100000)
    sr = stock['total_return_pct']
    cfg = OverlayConfig(bps_enabled=True, bps_capital_pct=0.20,
                        bps_short_strike_pct=0.95, bps_long_strike_pct=0.90,
                        cc_enabled=False, csp_enabled=False)

    ov = OptionsOverlay(df, cfg)
    date_to_idx = {}
    for i, dt in enumerate(ov.df['date']):
        date_to_idx[str(dt.date())] = i
    cal_series = pd.Series(cal.values)
    ym = cal_series.dt.to_period('M')
    month_end_mask = ym != ym.shift(-1)
    from pandas import Timestamp
    month_end_dates = set()
    for dt in cal_series[month_end_mask.values]:
        month_end_dates.add(Timestamp(dt))

    total_pnl_sl = 0.0
    n_trades_sl = 0
    win_count_sl = 0
    sl_triggered = 0

    for day_idx in range(len(cal_series)):
        date = cal_series.iloc[day_idx]
        date_str = str(date.date())
        if date_str not in date_to_idx:
            continue
        idx = date_to_idx[date_str]
        current_price = float(ov.df.iloc[idx]['close'])
        if date not in month_end_dates:
            continue

        sigma = ov._sigma_for_date(idx)
        net_credit = _bps_premium(current_price,
                                  current_price * 0.95,
                                  current_price * 0.90,
                                  30 / 365.0, sigma)
        spread_width = (0.95 - 0.90) * current_price
        max_loss_per_contract = max(0.01, spread_width - net_credit) * 100
        bps_capital = 100000 * 0.20
        if max_loss_per_contract <= 0 or bps_capital <= 0:
            continue
        contracts = max(1, int(bps_capital / max_loss_per_contract))
        expiry_idx = min(day_idx + 30, len(cal_series) - 1)
        expiry_date_str = str(cal_series.iloc[expiry_idx].date())

        max_loss = (0.95 * current_price - 0.90 * current_price - net_credit) * 100 * contracts
        if max_loss > 0:
            sl_threshold = max_loss * 0.5
        else:
            sl_threshold = -999999

        hit_sl = False
        early_pnl = None

        for mid_idx in range(day_idx + 1, min(expiry_idx + 1, len(cal_series))):
            mid_date_str = str(cal_series.iloc[mid_idx].date())
            if mid_date_str not in date_to_idx:
                continue
            mid_idx_d = date_to_idx[mid_date_str]
            mid_price = float(ov.df.iloc[mid_idx_d]['close'])
            pnl_now = _bps_pnl_at_expiry(current_price,
                                          current_price * 0.95,
                                          current_price * 0.90,
                                          net_credit, mid_price) * contracts
            if pnl_now <= -sl_threshold:
                early_pnl = pnl_now
                hit_sl = True
                sl_triggered += 1
                break

        if hit_sl:
            pnl = early_pnl
        else:
            if expiry_date_str in date_to_idx:
                exp_idx_d = date_to_idx[expiry_date_str]
                expiry_price = float(ov.df.iloc[exp_idx_d]['close'])
            else:
                expiry_price = float(ov.df.iloc[-1]['close'])
            pnl_per_contract = _bps_pnl_at_expiry(current_price,
                                                   current_price * 0.95,
                                                   current_price * 0.90,
                                                   net_credit, expiry_price)
            pnl = pnl_per_contract * contracts

        total_pnl_sl += pnl
        n_trades_sl += 1
        if pnl > 0:
            win_count_sl += 1

    combined_sl = sr + (total_pnl_sl / 100000 * 100)
    r_static = run_single(df, cfg, cal)
    combined_static = sr + (r_static['total_pnl'] / 100000 * 100)
    delta = combined_sl - combined_static
    print(f'  {ticker}: no-SL={combined_static:+.2f}%  +SL={combined_sl:+.2f}%  '
          f'delta={delta:+.2f}%  sl_trig={sl_triggered}')

    results.append({
        'ticker': ticker, 'allocation': 0.20, 'spread': 'stop_loss',
        'stock_ret': round(sr, 2),
        'opt_pnl': round(total_pnl_sl, 2),
        'combined': round(combined_sl, 2),
        'n_trades': n_trades_sl,
        'win_rate': round(win_count_sl / max(n_trades_sl, 1) * 100, 1),
        'config': 'bps20_wide_stopLoss',
    })

# ─── 4. Multi-factor stock selection ───────────────────────
print('\nPhase 4: Multi-factor stock ranking')
try:
    from scripts.backtest_mf_options_combo import (
        load_data as mf_load_data,
        build_calendar, get_indicators
    )
    mf_dfs = mf_load_data()
    mf_cal = build_calendar(mf_dfs)
    last_date = mf_cal.iloc[-1]
    inds = get_indicators(mf_dfs, last_date)
    mf_scores = compute_mf_scores(inds)
    top2 = [s[0] for s in mf_scores[:2]]
    print(f'  Top-2 multi-factor picks: {top2}')

    for ticker in top2:
        df = load_data(ticker)
        cal = df[df['date'] >= '2025-01-01']['date']
        stock = _run_donchian_backtest(df, lookback=20, exit_lookback=10,
                                        atr_stop=2.0, initial_capital=100000)
        sr = stock['total_return_pct']
        cfg = OverlayConfig(bps_enabled=True, bps_capital_pct=0.20,
                            bps_short_strike_pct=0.95, bps_long_strike_pct=0.90,
                            cc_enabled=False, csp_enabled=False)
        r = run_single(df, cfg, cal)
        combined = sr + (r['total_pnl'] / 100000 * 100)
        print(f'  MF-pick {ticker}: stock={sr:+.2f}%  opt={r["total_pnl"]:+,.0f}  total={combined:+.2f}%')
        results.append({
            'ticker': ticker, 'allocation': 0.20, 'spread': 'wide',
            'stock_ret': round(sr, 2),
            'opt_pnl': round(r['total_pnl'], 2),
            'combined': round(combined, 2),
            'n_trades': r['n_trades'],
            'win_rate': r['win_rate_pct'],
            'config': 'bps20_wide_MFpick',
        })
except Exception as e:
    import traceback
    print(f'  Multi-factor scoring error: {e}')
    traceback.print_exc()

# ─── 5. Covered Call buffer ────────────────────────────────
print('\nPhase 5: Covered Call buffer on top of BPS 20% wide')
cc_tickers = ['0700.HK', '9988.HK']
for ticker in cc_tickers:
    df = load_data(ticker)
    cal = df[df['date'] >= '2025-01-01']['date']
    stock = _run_donchian_backtest(df, lookback=20, exit_lookback=10,
                                    atr_stop=2.0, initial_capital=100000)
    sr = stock['total_return_pct']

    cal_series = pd.Series(cal.values)
    ym = cal_series.dt.to_period('M')
    me_mask = ym != ym.shift(-1)
    from pandas import Timestamp as TS
    me_dates = set()
    for dt in cal_series[me_mask.values]:
        me_dates.add(TS(dt))
    positions = {str(dt.date()): {ticker: 1000.0} for dt in me_dates}

    for cc_strike, cover_pct, label in [
        (1.05, 0.50, 'cc105_50'),
        (1.03, 0.30, 'cc103_30'),
        (1.05, 0.30, 'cc105_30'),
    ]:
        cfg = OverlayConfig(
            bps_enabled=True, bps_capital_pct=0.20,
            bps_short_strike_pct=0.95, bps_long_strike_pct=0.90,
            cc_enabled=True, cc_cover_pct=cover_pct, cc_strike_pct=cc_strike,
            csp_enabled=False,
        )
        ov = OptionsOverlay(df, cfg)
        r = ov.run_overlay(cal, stock_positions_by_date=positions)
        combined = sr + (r['total_pnl'] / 100000 * 100)

        cfg_base = OverlayConfig(
            bps_enabled=True, bps_capital_pct=0.20,
            bps_short_strike_pct=0.95, bps_long_strike_pct=0.90,
            cc_enabled=False, csp_enabled=False,
        )
        r_base = run_single(df, cfg_base, cal)
        base_combined = sr + (r_base['total_pnl'] / 100000 * 100)
        delta = combined - base_combined
        print(f'  {ticker} + {label}: combined={combined:+.2f}%  vs base={base_combined:+.2f}%  delta={delta:+.2f}%')
        results.append({
            'ticker': ticker, 'allocation': 0.20, 'spread': f'+{label}',
            'stock_ret': round(sr, 2),
            'opt_pnl': round(r['total_pnl'], 2),
            'combined': round(combined, 2),
            'n_trades': r['n_trades'],
            'win_rate': r['win_rate_pct'],
            'config': f'bps20_wide+{label}',
        })

# ─── Summary ───────────────────────────────────────────────
print('\n' + '=' * 120)
print(f'{"Rank":>4} {"Ticker":>8} {"Config":>30} {"Stock%":>8} {"Opt P&L":>10} {"Comb%":>8} {"Win%":>6}')
print('=' * 120)
results.sort(key=lambda r: r['combined'], reverse=True)
for i, r in enumerate(results, 1):
    print(f'{i:>4} {r["ticker"]:>8} {r["config"]:>30} {r["stock_ret"]:>+7.2f}% '
          f'{r["opt_pnl"]:>+9,.0f} {r["combined"]:>+7.2f}%  {r["win_rate"]:>5.1f}%')

print('\n' + '=' * 60)
print('Per-ticker BEST')
print('=' * 60)
seen = set()
for r in results:
    if r['ticker'] not in seen:
        seen.add(r['ticker'])
        tr = [x for x in results if x['ticker'] == r['ticker']]
        best = max(tr, key=lambda x: x['combined'])
        worst = min(tr, key=lambda x: x['combined'])
        print(f'  {r["ticker"]}:')
        print(f'    BEST  -> {best["config"]:>30}  comb={best["combined"]:+.2f}%  opt={best["opt_pnl"]:+,.0f}  win={best["win_rate"]:.0f}%')
        print(f'    WORST -> {worst["config"]:>30}  comb={worst["combined"]:+.2f}%  opt={worst["opt_pnl"]:+,.0f}  win={worst["win_rate"]:.0f}%')

save_path = 'reports/optimize_options_overlay.json'
with open(save_path, 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f'\nResults saved to {save_path}')

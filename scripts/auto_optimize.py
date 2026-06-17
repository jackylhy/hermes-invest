#!/usr/bin/env python3
"""
Auto-Optimize Pipeline
======================
定期自動掃描每個 ticker 的最佳 Donchian + BPS overlay 參數，
一鍵更新 config/backtest.yaml 同 config/options_overlay.yaml。

Usage:
    # 完整 scan + 自動更新 config
    python scripts/auto_optimize.py --apply

    # 只睇結果，唔更新 config
    python scripts/auto_optimize.py

    # 只掃指定 tickers
    python scripts/auto_optimize.py --tickers 0700.HK,9988.HK

    # 唔掃，只睇上次結果對比 default
    python scripts/auto_optimize.py --compare

結果會 save 喺 reports/optimize_history/ 做 version tracking。
"""
import argparse, json, re, shutil, sys
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import _run_donchian_backtest
from utils.backtest import load_data
from engine.options_overlay import OptionsOverlay, OverlayConfig
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
HISTORY_DIR = REPORTS_DIR / "optimize_history"
HISTORY_DIR.mkdir(parents=True, exist_ok=True)

# ─── Config ─────────────────────────────────────────────
DEFAULT_TICKERS = ['0700.HK', '0005.HK', '2318.HK', '3690.HK', '9988.HK']

# Donchian grid
LOOKBACKS = list(range(10, 45, 5))      # 10,15,20,25,30,35,40
EXITS = list(range(5, 25, 5))           # 5,10,15,20
ATR_STOPS = [1.0, 2.0, 3.0, 4.0]

# Advanced features to test on best-return params
ADVANCED_FEATURES = [
    # (label, stop_loss_pct, max_hold_days, position_sizing)
    ('BASELINE',  0,   0,  'full'),
    ('SL5%',      5,   0,  'full'),
    ('SL8%',      8,   0,  'full'),
    ('SL12%',    12,   0,  'full'),
    ('SL15%',    15,   0,  'full'),
    ('HOLD30d',   0,  30,  'full'),
    ('HOLD60d',   0,  60,  'full'),
    ('HOLD90d',   0,  90,  'full'),
    ('KELLY',     0,   0,  'kelly'),
    ('VOLATILITY',0,   0,  'volatility'),
]

# BPS grid
BPS_ALLOCATIONS = [0.10, 0.15, 0.20, 0.25, 0.30]
BPS_SPREADS = [
    ('wide',  0.95, 0.90),
    ('mid',   0.97, 0.94),
    ('tight', 0.98, 0.96),
]


def find_best_donchian(df):
    """Phase 1: Grid search Donchian core params → best return + best sharpe"""
    results = []
    for lb in LOOKBACKS:
        for ex in EXITS:
            for atr in ATR_STOPS:
                r = _run_donchian_backtest(df, lookback=lb, exit_lookback=ex,
                                            atr_stop=atr, initial_capital=100000)
                results.append({
                    'lookback': lb, 'exit': ex, 'atr_stop': atr,
                    'return': r['total_return_pct'],
                    'sharpe': r['sharpe'],
                    'dd': r['max_dd_pct'],
                    'n_trades': r['n_trades'],
                    'win_rate': r['win_rate_pct'],
                })
    if not results:
        return None, None
    best_ret = max(results, key=lambda r: r['return'])
    best_shp = max(results, key=lambda r: r['sharpe'])
    return best_ret, best_shp


def find_best_advanced(df, core):
    """Phase 2: Test advanced features on best core params"""
    lb, ex, atr = core['lookback'], core['exit'], core['atr_stop']
    candidates = []
    for label, sl, mhd, sizing in ADVANCED_FEATURES:
        r = _run_donchian_backtest(df, lookback=lb, exit_lookback=ex, atr_stop=atr,
                                    stop_loss_pct=sl, max_hold_days=mhd,
                                    position_sizing=sizing)
        candidates.append({
            'config': label,
            'stop_loss_pct': sl,
            'max_hold_days': mhd,
            'position_sizing': sizing,
            'return': r['total_return_pct'],
            'sharpe': r['sharpe'],
            'dd': r['max_dd_pct'],
            'n_trades': r['n_trades'],
            'win_rate': r['win_rate_pct'],
        })
    best = max(candidates, key=lambda c: c['return'])
    return candidates, best


def find_best_bps(df):
    """Phase 3: Find best BPS overlay config (no stock dependence)"""
    cal = df[df['date'] >= '2025-01-01']['date'] if 'date' in df.columns else pd.Series(dtype='datetime64[ns]')
    results = []
    for cap in BPS_ALLOCATIONS:
        for sname, short_pct, long_pct in BPS_SPREADS:
            cfg = OverlayConfig(bps_enabled=True, bps_capital_pct=cap,
                                bps_short_strike_pct=short_pct, bps_long_strike_pct=long_pct,
                                cc_enabled=False, csp_enabled=False)
            ov = OptionsOverlay(df, cfg)
            r = ov.run_overlay(cal)
            results.append({
                'allocation': cap, 'spread': sname,
                'total_pnl': r['total_pnl'],
                'n_trades': r['n_trades'],
                'win_rate': r['win_rate_pct'],
                'config': f'bps{int(cap*100)}_{sname}',
            })
    if not results:
        return None, None
    best = max(results, key=lambda r: r['total_pnl'])
    return results, best


def run_scan(tickers, verbose=True):
    """Full scan: Donchian grid + advanced + BPS + combined final"""
    results = {}
    for ticker in tickers:
        if verbose:
            print(f'\n{"="*50}')
            print(f'📊 {ticker}')
            print(f'{"="*50}')

        df = load_data(ticker)

        # Phase 1: Donchian grid
        core_best, core_sharpe = find_best_donchian(df)
        if not core_best:
            print(f'  ⚠️  No Donchian results')
            continue

        if verbose:
            print(f'  Donchian: best ret lb={core_best["lookback"]} exit={core_best["exit"]} atr={core_best["atr_stop"]:.1f}  '
                  f'return={core_best["return"]:+.2f}% sharpe={core_best["sharpe"]:.2f} dd={core_best["dd"]:.1f}%')

        # Phase 2: Advanced
        adv_candidates, adv_best = find_best_advanced(df, core_best)
        if verbose:
            print(f'  Advanced: best="{adv_best["config"]}"  return={adv_best["return"]:+.2f}% '
                  f'(baseline={core_best["return"]:+.2f}%)')

        # Phase 3: BPS grid
        bps_results, bps_best = find_best_bps(df)
        if verbose:
            print(f'  BPS: best={bps_best["config"]}  pnl={bps_best["total_pnl"]:+,.0f}  win={bps_best["win_rate"]:.0f}%')

        # Final combined: best Donchian (core + adv) + best BPS
        bps_cfg = OverlayConfig(
            bps_enabled=True,
            bps_capital_pct=bps_best['allocation'],
            bps_short_strike_pct=[s[1] for s in BPS_SPREADS if s[0] == bps_best['spread']][0],
            bps_long_strike_pct=[s[2] for s in BPS_SPREADS if s[0] == bps_best['spread']][0],
            cc_enabled=False, csp_enabled=False,
        )
        stock_r = _run_donchian_backtest(df,
            lookback=core_best['lookback'], exit_lookback=core_best['exit'],
            atr_stop=core_best['atr_stop'],
            stop_loss_pct=adv_best['stop_loss_pct'],
            max_hold_days=adv_best['max_hold_days'],
            position_sizing=adv_best['position_sizing'])
        cal = df[df['date'] >= '2025-01-01']['date'] if 'date' in df.columns else pd.Series(dtype='datetime64[ns]')
        ov_r = OptionsOverlay(df, bps_cfg).run_overlay(cal)
        combined = stock_r['total_return_pct'] + (ov_r['total_pnl'] / 100000 * 100)

        if verbose:
            print(f'  FINAL: stock={stock_r["total_return_pct"]:+.2f}%  opt={ov_r["total_pnl"]:+,.0f}  '
                  f'combined={combined:+.2f}%')

        # Compare vs default
        stock_def = _run_donchian_backtest(df, lookback=20, exit_lookback=10, atr_stop=2.0)
        cfg_def = OverlayConfig(bps_enabled=True, bps_capital_pct=0.15,
                                bps_short_strike_pct=0.95, bps_long_strike_pct=0.90,
                                cc_enabled=False, csp_enabled=False)
        ov_def = OptionsOverlay(df, cfg_def).run_overlay(cal)
        comb_def = stock_def['total_return_pct'] + (ov_def['total_pnl'] / 100000 * 100)
        delta = combined - comb_def
        if verbose:
            print(f'  vs DEFAULT: {comb_def:+.2f}% → {combined:+.2f}%  (Δ{delta:+.2f}%)')

        results[ticker] = {
            'donchian_core': core_best,
            'donchian_advanced': adv_best,
            'advanced_candidates': adv_candidates,
            'bps_best': bps_best,
            'bps_results': bps_results,
            'final_stock_return': round(stock_r['total_return_pct'], 2),
            'final_stock_sharpe': round(stock_r['sharpe'], 3),
            'final_stock_dd': round(stock_r['max_dd_pct'], 1),
            'final_opt_pnl': round(ov_r['total_pnl'], 2),
            'final_combined': round(combined, 2),
            'default_combined': round(comb_def, 2),
            'improvement': round(delta, 2),
        }
    return results


def update_configs(results, dry_run=True):
    """Generate updated YAML config content from scan results"""
    def bt_block(ticker, r):
        dc = r['donchian_core']
        adv = r['donchian_advanced']
        lines = [f'  "{ticker}":',
                 f'    strategy: Donchian',
                 f'    lookback: {dc["lookback"]}',
                 f'    exit: {dc["exit"]}',
                 f'    atr_stop: {dc["atr_stop"]:.1f}']
        if adv['stop_loss_pct'] > 0:
            lines.append(f'    stop_loss_pct: {adv["stop_loss_pct"]:.0f}')
        if adv['max_hold_days'] > 0:
            lines.append(f'    max_hold_days: {adv["max_hold_days"]}')
        if adv['position_sizing'] != 'full':
            lines.append(f'    position_sizing: {adv["position_sizing"]}')
        return '\n'.join(lines) + '\n'

    def ov_block(ticker, r):
        bps = r['bps_best']
        short_pct = [s[1] for s in BPS_SPREADS if s[0] == bps['spread']][0]
        long_pct = [s[2] for s in BPS_SPREADS if s[0] == bps['spread']][0]
        return f'  "{ticker}":\n    bps:\n      enabled: true\n      capital_pct: {bps["allocation"]:.2f}\n      short_strike_pct: {short_pct:.2f}\n      long_strike_pct: {long_pct:.2f}\n'

    return bt_block, ov_block


def _build_strategies_section(results, bt_fn):
    """Build the strategies YAML block from scan results"""
    lines = ['strategies:']
    for ticker in sorted(results.keys()):
        block = bt_fn(ticker, results[ticker])
        for line in block.split('\n'):
            lines.append(line)
    return '\n'.join(lines)


def _build_overlay_section(results, ov_fn):
    """Build the per_ticker YAML block from scan results"""
    lines = ['per_ticker:']
    for ticker in sorted(results.keys()):
        block = ov_fn(ticker, results[ticker])
        for line in block.split('\n'):
            lines.append(line)
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='Auto-Optimize Donchian + BPS params')
    parser.add_argument('--tickers', '-t', type=str, default=None,
                        help='Comma-separated tickers (default: all)')
    parser.add_argument('--apply', '-a', action='store_true',
                        help='Apply to config/backtest.yaml and config/options_overlay.yaml')
    parser.add_argument('--compare', '-c', action='store_true',
                        help='Skip scan, compare last result vs default')
    args = parser.parse_args()

    tickers = [t.strip() for t in args.tickers.split(',')] if args.tickers else DEFAULT_TICKERS

    if args.compare:
        # Load last result
        history_files = sorted(HISTORY_DIR.glob('scan_*.json'), reverse=True)
        if not history_files:
            print('No history found. Run without --compare first.')
            sys.exit(1)
        results = json.load(open(history_files[0]))
        tickers_loaded = results.get('tickers', DEFAULT_TICKERS)
        print(f'Last scan: {history_files[0].name}')
        print(f'{"Ticker":>8} {"Stock%":>8} {"Opt P&L":>10} {"Comb%":>8} {"Default":>8} {"Δ":>8}')
        print('-' * 60)
        for t in tickers_loaded:
            r = results['results'].get(t, {})
            if r:
                print(f'{t:>8} {r["final_stock_return"]:>+7.2f}% {r["final_opt_pnl"]:>+9,.0f} '
                      f'{r["final_combined"]:>+7.2f}% {r["default_combined"]:>+7.2f}% {r["improvement"]:>+7.2f}%')
        sys.exit(0)

    print(f'Auto-Optimize Scan: {", ".join(tickers)}')
    print(f'Grid: {len(LOOKBACKS)} lookbacks × {len(EXITS)} exits × {len(ATR_STOPS)} atr = {len(LOOKBACKS)*len(EXITS)*len(ATR_STOPS)} Donchian combos')
    print(f'      + {len(ADVANCED_FEATURES)} advanced features')
    print(f'      + {len(BPS_ALLOCATIONS)*len(BPS_SPREADS)} BPS combos')
    print(f'      = {len(tickers)} tickers\n')

    results = run_scan(tickers)

    # Save history
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_data = {'timestamp': timestamp, 'tickers': tickers, 'results': results}
    save_path = HISTORY_DIR / f'scan_{timestamp}.json'
    with open(save_path, 'w') as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f'\nSaved to {save_path}')

    # Summary table
    print(f'\n{"Ticker":>8} {"Donchian":>22} {"Adv":>10} {"Stock%":>8} {"Sharpe":>6} {"Opt P&L":>10} {"Comb%":>8} {"Default":>8} {"Δ":>8}')
    print('-' * 100)
    for ticker in tickers:
        r = results.get(ticker, {})
        if not r:
            continue
        dc = r['donchian_core']
        print(f'{ticker:>8} lb={dc["lookback"]:>2} ex={dc["exit"]:>2} atr={dc["atr_stop"]:.1f}  '
              f'{r["donchian_advanced"]["config"]:>10} {r["final_stock_return"]:>+7.2f}% '
              f'{r["final_stock_sharpe"]:>6.2f} {r["final_opt_pnl"]:>+9,.0f} '
              f'{r["final_combined"]:>+7.2f}% {r["default_combined"]:>+7.2f}% {r["improvement"]:>+7.2f}%')

    if args.apply:
        bt_fn, ov_fn = update_configs(results)
        bt_path = PROJECT_ROOT / 'config' / 'backtest.yaml'
        ov_path = PROJECT_ROOT / 'config' / 'options_overlay.yaml'

        # Backup originals
        shutil.copy(bt_path, PROJECT_ROOT / 'config' / 'backtest.yaml.bak')
        shutil.copy(ov_path, PROJECT_ROOT / 'config' / 'options_overlay.yaml.bak')

        # ── Patch backtest.yaml strategies section ──
        bt_content = bt_path.read_text()
        # Remove old strategies section and replace
        bt_content = re.sub(
            r'strategies:.*?(?=\n# System A|\n# System A|\nsystem_a:|\Z)',
            _build_strategies_section(results, bt_fn),
            bt_content, count=1, flags=re.DOTALL
        )
        bt_path.write_text(bt_content)

        # ── Patch options_overlay.yaml per_ticker section ──
        ov_content = ov_path.read_text()
        ov_content = re.sub(
            r'per_ticker:.*(?=\Z)',
            _build_overlay_section(results, ov_fn),
            ov_content, count=1, flags=re.DOTALL
        )
        ov_path.write_text(ov_content)

        print(f'✅ Updated {bt_path}')
        print(f'✅ Updated {ov_path}')
        print(f'📋 Backups saved as *.bak')

    else:
        print(f'\nRun with --apply to update config files.')


if __name__ == '__main__':
    main()

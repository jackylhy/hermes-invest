#!/usr/bin/env python3
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

DE 參數最佳化 + 完整回測 + 報告
優化 OptimizedMeanReversionStrategy 的 6 個參數
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import time
from core.backtester import Backtester
from strategies.mean_reversion.strategies import OptimizedMeanReversionStrategy

TICKERS = ['0700.HK', '3690.HK', '9988.HK']
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'historical')

# ═══════════════════════════════════════
# PARAMETER BOUNDS (DE search space)
# ═══════════════════════════════════════
PARAM_BOUNDS = {
    'bb_period':     (10, 40),      # int
    'bb_std':        (1.5, 3.0),    # float
    'rsi_oversold':  (20, 40),      # float
    'rsi_overbought':(60, 85),      # float
    'atr_stop_mult': (1.0, 4.0),    # float
    'ma_trend_period':(30, 100),    # int
}

param_names = list(PARAM_BOUNDS.keys())

def clip_params(params):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Clip + round int params"""
    p = params.copy()
    p[0] = max(PARAM_BOUNDS['bb_period'][0], min(PARAM_BOUNDS['bb_period'][1], round(p[0])))
    p[5] = max(PARAM_BOUNDS['ma_trend_period'][0], min(PARAM_BOUNDS['ma_trend_period'][1], round(p[5])))
    for i in [1, 2, 3, 4]:
        lo, hi = PARAM_BOUNDS[param_names[i]]
        p[i] = max(lo, min(hi, p[i]))
    return p

def fitness(params, ticker_data, ticker, verbose=False):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
回測 fitness = (avg_return% + sharpe) / 2"""
    p = clip_params(params)
    strat = OptimizedMeanReversionStrategy(
        bb_period=int(p[0]), bb_std=float(p[1]),
        rsi_oversold=float(p[2]), rsi_overbought=float(p[3]),
        atr_stop_mult=float(p[4]), ma_trend_period=int(p[5]),
        cooldown_days=5, take_profit_pct=0.30, atr_period=14,
    )
    
    signals_df = strat.generate_signals(ticker_data.copy())
    if 'signal' not in signals_df.columns or signals_df['signal'].sum() == 0:
        return -999.0
    
    bt = Backtester()
    
    # Make ticker match - need '0700.HK' style
    # The run_strategy expects ticker for data loading, but we already have data
    # So we'll manually feed signals into a modified flow
    df = ticker_data.copy()
    df['Signal'] = signals_df['signal'].values
    
    # Run vectorized backtest
    capital = bt.initial_capital
    position = 0
    cost_basis = 0.0
    entry_price = 0.0
    equity_curve = [bt.initial_capital]
    trades = []
    
    for i in range(1, len(df)):
        close_price = df.iloc[i]['Close']
        signal = df.iloc[i]['Signal']
        
        # Risk management check
        force_exit = False
        if position > 0 and cost_basis > 0:
            # ATR stop
            if 'ATR' in df.columns:
                atr_val = df.iloc[i]['ATR']
                if not pd.isna(atr_val) and close_price <= entry_price - (p[4] * atr_val):
                    force_exit = True
            # Take profit
            if close_price >= entry_price * 1.30:
                force_exit = True
        
        if signal == 1 and position == 0:
            exec_price = close_price * 1.006  # buy: +0.6% slippage+spread
            shares = capital / exec_price
            cost = shares * exec_price
            commission = max(cost * 0.0013, 2.0)
            total_cost = cost + commission
            position = shares
            cost_basis = total_cost
            entry_price = exec_price
            capital -= total_cost
            trades.append({'type': 'BUY', 'cost_basis': total_cost, 'entry': exec_price})
        
        elif (signal == -1 or force_exit) and position > 0:
            exec_price = close_price * 0.994  # sell: -0.6%
            revenue = position * exec_price
            commission = max(revenue * 0.0013, 2.0)
            net_revenue = revenue - commission
            profit = net_revenue - cost_basis
            capital += net_revenue
            trades.append({'type': 'SELL', 'profit': profit, 'force': force_exit})
            position = 0
            cost_basis = 0
            entry_price = 0
        
        if position > 0:
            equity_curve.append(capital + position * close_price)
        else:
            equity_curve.append(capital)
    
    eq_series = pd.Series(equity_curve)
    returns = eq_series.pct_change().dropna()
    
    if len(returns) == 0:
        return -999.0
    
    # Sharpe
    if returns.std() > 0:
        sharpe = (returns.mean() / returns.std()) * np.sqrt(252)
    else:
        sharpe = 0
    
    # Return
    total_return = (equity_curve[-1] - bt.initial_capital) / bt.initial_capital
    
    # Win rate
    sell_trades = [t for t in trades if t.get('type') == 'SELL']
    wins = sum(1 for t in sell_trades if t.get('profit', 0) > 0)
    win_rate = wins / len(sell_trades) if sell_trades else 0
    
    # Combined fitness
    fit = total_return * 0.5 + sharpe * 0.3 + win_rate * 0.2
    
    return fit


def differential_evolution(ticker_data, ticker, popsize=15, generations=30, F=0.8, CR=0.9):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Simple DE optimizer"""
    n = len(param_names)
    bounds = np.array([PARAM_BOUNDS[n] for n in param_names])
    
    # Init population
    pop = np.random.rand(popsize, n)
    for j in range(n):
        pop[:, j] = bounds[j, 0] + pop[:, j] * (bounds[j, 1] - bounds[j, 0])
    
    # Round int params
    pop[:, 0] = np.round(pop[:, 0])
    pop[:, 5] = np.round(pop[:, 5])
    
    best_params = None
    best_fitness = -999
    
    for gen in range(generations):
        new_pop = pop.copy()
        for i in range(popsize):
            # Select 3 distinct random vectors
            idxs = [j for j in range(popsize) if j != i]
            a, b, c = np.random.choice(idxs, 3, replace=False)
            
            # Mutation
            mutant = pop[a] + F * (pop[b] - pop[c])
            mutant = clip_params(mutant)
            
            # Crossover
            trial = pop[i].copy()
            cross_points = np.random.rand(n) < CR
            trial[cross_points] = mutant[cross_points]
            trial = clip_params(trial)
            
            # Selection
            fit_old = fitness(pop[i], ticker_data, ticker)
            fit_new = fitness(trial, ticker_data, ticker)
            
            if fit_new > fit_old:
                new_pop[i] = trial
                if fit_new > best_fitness:
                    best_fitness = fit_new
                    best_params = trial.copy()
        
        pop = new_pop
        
        # Progress
        if gen % 5 == 0:
            print(f"  DE [{ticker}] gen {gen:3d}/{generations} | best_fit={best_fitness:.4f}")
    
    return clip_params(best_params), best_fitness


def run_backtest_with_params(ticker_data, ticker, params):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Full backtest with given params, returning comprehensive results"""
    p = clip_params(params)
    strat = OptimizedMeanReversionStrategy(
        bb_period=int(p[0]), bb_std=float(p[1]),
        rsi_oversold=float(p[2]), rsi_overbought=float(p[3]),
        atr_stop_mult=float(p[4]), ma_trend_period=int(p[5]),
        cooldown_days=5, take_profit_pct=0.30, atr_period=14,
    )
    
    signals_df = strat.generate_signals(ticker_data.copy())
    
    df = ticker_data.copy()
    df['Signal'] = signals_df['signal'].values
    
    bt = Backtester()
    capital = bt.initial_capital
    position = 0
    cost_basis = 0.0
    entry_price = 0.0
    equity_curve = [bt.initial_capital]
    trades_detail = []
    stop_losses = 0
    take_profits = 0
    
    for i in range(1, len(df)):
        date = df.iloc[i]['Date']
        close_price = df.iloc[i]['Close']
        signal = df.iloc[i]['Signal']
        
        force_exit = False
        exit_reason = None
        
        if position > 0 and cost_basis > 0:
            # ATR stop
            atr_val = df.iloc[i]['ATR'] if 'ATR' in df.columns else np.nan
            if not pd.isna(atr_val) and close_price <= entry_price - (p[4] * atr_val):
                force_exit = True
                exit_reason = 'ATR_STOP'
            # Take profit 30%
            elif close_price >= entry_price * 1.30:
                force_exit = True
                exit_reason = 'TAKE_PROFIT'
        
        if signal == 1 and position == 0:
            exec_price = close_price * 1.006
            shares = capital / exec_price
            cost = shares * exec_price
            commission = max(cost * 0.0013, 2.0)
            total_cost = cost + commission
            position = shares
            cost_basis = total_cost
            entry_price = exec_price
            capital -= total_cost
            trades_detail.append({'date': date, 'action': 'BUY', 'price': exec_price, 'shares': shares, 'cost': total_cost})
        
        elif (signal == -1 or force_exit) and position > 0 and cost_basis > 0:
            exec_price = close_price * 0.994
            revenue = position * exec_price
            commission = max(revenue * 0.0013, 2.0)
            net_revenue = revenue - commission
            profit = net_revenue - cost_basis
            capital += net_revenue
            
            if exit_reason == 'ATR_STOP':
                stop_losses += 1
            elif exit_reason == 'TAKE_PROFIT':
                take_profits += 1
            
            trades_detail.append({
                'date': date, 'action': 'SELL', 'price': exec_price,
                'shares': position, 'revenue': net_revenue, 'profit': profit, 'exit_reason': exit_reason
            })
            position = 0
            cost_basis = 0
            entry_price = 0
        
        if position > 0:
            equity_curve.append(capital + position * close_price)
        else:
            equity_curve.append(capital)
    
    eq = pd.Series(equity_curve)
    returns = eq.pct_change().dropna()
    
    total_return = (eq.iloc[-1] - bt.initial_capital) / bt.initial_capital
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
    
    cumulative_max = eq.cummax()
    drawdown = (eq - cumulative_max) / cumulative_max
    max_dd = drawdown.min()
    
    sell_trades = [t for t in trades_detail if t['action'] == 'SELL']
    wins = sum(1 for t in sell_trades if t['profit'] > 0)
    total_trades = len(sell_trades)
    win_rate = wins / total_trades if total_trades > 0 else 0
    
    win_pnls = [t['profit'] for t in sell_trades if t['profit'] > 0]
    loss_pnls = [abs(t['profit']) for t in sell_trades if t['profit'] <= 0]
    avg_win = np.mean(win_pnls) if win_pnls else 0
    avg_loss = np.mean(loss_pnls) if loss_pnls else 0
    
    annual_return = (1 + total_return) ** (252 / max(len(eq), 1)) - 1 if len(eq) > 1 else 0
    
    return {
        'total_return_pct': total_return * 100,
        'annual_return_pct': annual_return * 100,
        'sharpe': sharpe,
        'max_drawdown_pct': max_dd * 100,
        'total_trades': total_trades,
        'win_rate': win_rate * 100,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'profit_loss_ratio': avg_win / avg_loss if avg_loss > 0 else 999,
        'stop_losses': stop_losses,
        'take_profits': take_profits,
        'final_equity': eq.iloc[-1],
        'equity_curve': eq,
        'trades': trades_detail,
        'params': {param_names[k]: (int(v) if k in [0, 5] else float(round(v, 2))) for k, v in enumerate(p)},
    }


## ═══════════════════════════════════════
## MAIN
## ═══════════════════════════════════════
print("=" * 70)
print("  🔀 DIFFERENTIAL EVOLUTION 參數最佳化 → 完整回測")
print("=" * 70)

all_data = {}
for ticker in TICKERS:
    parquet_path = os.path.join(DATA_DIR, f"{ticker.replace('.', '_')}.parquet")
    df = pd.read_parquet(parquet_path)
    # Fix mixed case columns
    col_map = {}
    for col in df.columns:
        col_map[col.lower()] = col
    if 'close' in col_map:
        df['Close'] = df[col_map['close']]
    if 'open' in col_map:
        df['Open'] = df[col_map['open']]
    if 'high' in col_map:
        df['High'] = df[col_map['high']]
    if 'low' in col_map:
        df['Low'] = df[col_map['low']]
    if 'volume' in col_map:
        df['Volume'] = df[col_map['volume']]
    if 'date' in col_map:
        df['Date'] = pd.to_datetime(df[col_map['date']])
    elif 'Date' not in df.columns:
        df = df.reset_index()
    if not pd.api.types.is_datetime64_any_dtype(df['Date']):
        df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    all_data[ticker] = df
    print(f"\n📦 {ticker}: {len(df)} 行 | {df['Date'].iloc[0].strftime('%Y-%m-%d')} → {df['Date'].iloc[-1].strftime('%Y-%m-%d')}")

# ═══ Phase 1: DE 最佳化 ═══
print(f"\n{'─'*60}")
print("  🔀 Phase 1: DE 參數最佳化")
print(f"{'─'*60}")

best_params_all = {}
for ticker in TICKERS:
    t0 = time.time()
    params, fit = differential_evolution(all_data[ticker], ticker, popsize=15, generations=30)
    elapsed = time.time() - t0
    best_params_all[ticker] = params
    print(f"  ✅ {ticker} | {elapsed:.1f}s | fit={fit:.4f}")
    p_dict = {param_names[k]: (int(v) if k in [0, 5] else float(round(v, 2))) for k, v in enumerate(params)}
    for k, v in p_dict.items():
        print(f"     {k}: {v}")

# ═══ Phase 2: 完整回測 ═══
print(f"\n{'─'*60}")
print("  📊 Phase 2: 完整回測")
print(f"{'─'*60}")

all_results = {}
for ticker in TICKERS:
    result = run_backtest_with_params(all_data[ticker], ticker, best_params_all[ticker])
    all_results[ticker] = result

# ═══ Phase 3: 輸出報告 ═══
print(f"\n{'='*70}")
print("  📋 回測報告")
print(f"{'='*70}")

for ticker in TICKERS:
    r = all_results[ticker]
    print(f"\n{'─'*60}")
    print(f"  🏷️  {ticker}")
    print(f"{'─'*60}")
    print(f"  最佳參數: {r['params']}")
    print(f"  {'─'*40}")
    print(f"  總回報:       {r['total_return_pct']:+.2f}%")
    print(f"  年化回報:     {r['annual_return_pct']:+.2f}%")
    print(f"  夏普比率:     {r['sharpe']:.4f}")
    print(f"  最大回撤:     {r['max_drawdown_pct']:.2f}%")
    print(f"  總交易次數:   {r['total_trades']}")
    print(f"  勝率:         {r['win_rate']:.1f}%")
    print(f"  平均盈利:     HKD {r['avg_win']:,.0f}")
    print(f"  平均虧損:     HKD {r['avg_loss']:,.0f}")
    print(f"  盈虧比:       {r['profit_loss_ratio']:.2f}")
    print(f"  ATR止蝕次數:  {r['stop_losses']}")
    print(f"  止賺次數:     {r['take_profits']}")
    print(f"  最終權益:     HKD {r['final_equity']:,.0f} (初始 HKD 100,000)")

# Portfolio summary
print(f"\n{'='*70}")
print("  📊 組合總結")
print(f"{'='*70}")

total_return_pct = sum(r['total_return_pct'] for r in all_results.values()) / 3
total_sharpe = sum(r['sharpe'] for r in all_results.values()) / 3
total_trades = sum(r['total_trades'] for r in all_results.values())
total_win_rate = sum(r['win_rate'] for r in all_results.values()) / 3
total_final = sum(r['final_equity'] for r in all_results.values())

print(f"  🎯 平均回報:     {total_return_pct:+.2f}%")
print(f"  🎯 平均夏普:     {total_sharpe:.4f}")
print(f"  🎯 總交易數:     {total_trades}")
print(f"  🎯 平均勝率:     {total_win_rate:.1f}%")
print(f"  🎯 總權益:       HKD {total_final:,.0f}")
print(f"  🎯 每 HKD 100K 等權 → HKD {total_final/3:,.0f}")

print(f"\n{'='*70}")
print("  ✅ 完成!")
print(f"{'='*70}")

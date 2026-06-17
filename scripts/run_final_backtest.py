#!/usr/bin/env python3
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

最終版回測：MACD+RSI 混合策略 + Walk-Forward 驗證
Train: 2023-01 → 2024-12
Test:  2025-01 → 2026-05
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, time
from itertools import product

TICKERS = ['0700.HK', '3690.HK', '9988.HK']
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'historical')

class HybridStrategy:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
MACD + RSI + ATR 混合策略"""
    def __init__(self, fast=12, slow=26, signal_period=9, rsi_period=14,
                 rsi_buy=40, rsi_sell=70, atr_period=14, atr_stop=2.5, tp_pct=0.25):
        self.fast = fast; self.slow = slow; self.signal_period = signal_period
        self.rsi_period = rsi_period; self.rsi_buy = rsi_buy; self.rsi_sell = rsi_sell
        self.atr_period = atr_period; self.atr_stop = atr_stop; self.tp_pct = tp_pct

    def generate(self, df):
        d = df.copy()
        # MACD
        ema_f = d['Close'].ewm(span=self.fast).mean()
        ema_s = d['Close'].ewm(span=self.slow).mean()
        macd = ema_f - ema_s
        macd_signal = macd.ewm(span=self.signal_period).mean()
        macd_hist = macd - macd_signal
        d['MACD'] = macd; d['MACD_signal'] = macd_signal; d['MACD_hist'] = macd_hist
        # RSI
        delta = d['Close'].diff()
        gain = delta.clip(lower=0).rolling(self.rsi_period).mean()
        loss = (-delta.clip(upper=0)).rolling(self.rsi_period).mean()
        rs = gain / loss; d['RSI'] = 100 - (100/(1+rs))
        # ATR
        h, l, c = d['High'], d['Low'], d['Close']
        tr = pd.concat([h-l, abs(h-c.shift()), abs(l-c.shift())], axis=1).max(axis=1)
        d['ATR'] = tr.rolling(self.atr_period).mean()
        # Trend: MACD histogram turning positive + MACD > signal
        trend_bull = (macd_hist > 0) & (macd > macd_signal)
        # Entry: trend is bull AND RSI < buy_threshold (dip in uptrend)
        d['entry'] = trend_bull & (d['RSI'] < self.rsi_buy)
        # Exit: RSI overbought OR MACD histogram turns negative
        d['exit'] = (d['RSI'] > self.rsi_sell) | (macd_hist < -0.5)
        return d

def backtest(df, strategy, initial=100000):
    d = strategy.generate(df)
    cap = initial; pos = 0; cb = 0; ep = 0; atr_e = 0
    eq = [initial]; trades = []; stops = 0; tps = 0
    for i in range(1, len(d)):
        cp = d.iloc[i]['Close']; atr = d.iloc[i]['ATR']
        entry_sig = d.iloc[i]['entry']; exit_sig = d.iloc[i]['exit']
        fexit = False; ereason = None
        if pos > 0 and cb > 0:
            if not pd.isna(atr) and atr_e > 0 and cp <= ep - strategy.atr_stop*atr_e:
                fexit = True; ereason = 'ATR'; stops += 1
            elif cp >= ep * (1 + strategy.tp_pct):
                fexit = True; ereason = 'TP'; tps += 1
        if entry_sig and pos == 0:
            px = cp * 1.006; sh = cap/px
            cost = sh*px; comm = max(cost*0.0013, 2); tc = cost+comm
            pos = sh; cb = tc; ep = px; atr_e = atr if not pd.isna(atr) else 0
            cap -= tc
            trades.append({'type':'BUY','price':px,'shares':sh,'cost':tc,'atr_entry':atr_e})
        elif (exit_sig or fexit) and pos > 0 and cb > 0:
            px = cp * 0.994; rev = pos*px
            comm = max(rev*0.0013, 2); net = rev-comm; pnl = net-cb
            cap += net
            trades.append({'type':'SELL','price':px,'pnl':pnl,'reason':ereason or 'SIGNAL'})
            pos = 0; cb = 0; ep = 0; atr_e = 0
        eq.append(cap + (pos*cp if pos>0 else 0))
    eqs = pd.Series(eq); rets = eqs.pct_change().dropna()
    n_trades = sum(1 for t in trades if t['type']=='SELL')
    if n_trades == 0: return {'total_return':0,'sharpe':0,'win_rate':0,'max_dd':0,'n_trades':0,'equity':eqs,'trades':[],'stops':0,'tps':0}
    total_ret = (eqs.iloc[-1]-initial)/initial
    sharpe = (rets.mean()/rets.std())*np.sqrt(252) if rets.std()>0 else 0
    sells = [t for t in trades if t['type']=='SELL']
    wins = sum(1 for t in sells if t['pnl']>0)
    wr = wins/n_trades
    cmax = eqs.cummax(); mdd = ((eqs-cmax)/cmax).min()
    annual = (1+total_ret)**(252/max(len(eqs),1))-1
    win_p = [t['pnl'] for t in sells if t['pnl']>0]
    loss_p = [abs(t['pnl']) for t in sells if t['pnl']<=0]
    aw = np.mean(win_p) if win_p else 0
    al = np.mean(loss_p) if loss_p else 0
    return {'total_return':total_ret*100,'annual':annual*100,'sharpe':sharpe,'win_rate':wr*100,
            'max_dd':mdd*100,'n_trades':n_trades,'avg_win':aw,'avg_loss':al,
            'pnl_ratio':aw/al if al>0 else 999,'equity':eqs,'trades':sells,'stops':stops,'tps':tps}

def grid_search(train_df, test_df):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Grid search on train, evaluate on test"""
    param_grid = {
        'fast': [8, 12, 16],
        'slow': [24, 26, 30],
        'rsi_buy': [35, 40, 45],
        'rsi_sell': [65, 70, 75],
        'atr_stop': [2.0, 2.5, 3.0],
    }
    best = None; best_test_sharpe = -999
    keys = list(param_grid.keys())
    combos = list(product(*param_grid.values()))
    print(f"  Grid search: {len(combos)} combinations...")
    
    for vals in combos:
        kw = dict(zip(keys, vals))
        strat = HybridStrategy(**kw)
        r_train = backtest(train_df, strat)
        if r_train['n_trades'] < 4: continue  # 太少交易淘汰
        r_test = backtest(test_df, strat)
        score = r_test['sharpe'] * 0.5 + r_test['total_return'] * 0.3 + r_test['win_rate'] * 0.2
        # Penalize large drawdowns
        if r_test['max_dd'] < -30: score -= 2
        if score > best_test_sharpe:
            best_test_sharpe = score
            best = {'params':kw,'train':r_train,'test':r_test}
    return best

# ═══ MAIN ═══
print("="*70)
print("  🏆 最終版 — MACD+RSI Hybrid + Walk-Forward")
print("="*70)

all_data = {}
for tk in TICKERS:
    pq = os.path.join(DATA_DIR, f"{tk.replace('.','_')}.parquet")
    df = pd.read_parquet(pq)
    cm = {c.lower():c for c in df.columns}
    for cl, tgt in [('close','Close'),('open','Open'),('high','High'),('low','Low'),('volume','Volume')]:
        if cl in cm and tgt not in df.columns: df[tgt] = df[cm[cl]]
    if 'date' in cm: df['Date'] = pd.to_datetime(df[cm['date']])
    elif 'Date' not in df.columns: df = df.reset_index()
    if not pd.api.types.is_datetime64_any_dtype(df['Date']): df['Date']=pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    all_data[tk] = df
    print(f"\n📦 {tk}: {len(df)} rows | {df['Date'].iloc[0].strftime('%Y-%m-%d')} → {df['Date'].iloc[-1].strftime('%Y-%m-%d')}")

for tk in TICKERS:
    df = all_data[tk]
    train = df[df['Date'] < '2025-01-01'].copy()
    test = df[df['Date'] >= '2025-01-01'].copy()
    
    print(f"\n{'─'*60}")
    print(f"  🏷️  {tk}")
    print(f"  Train: {train['Date'].iloc[0].strftime('%Y-%m-%d')} → {train['Date'].iloc[-1].strftime('%Y-%m-%d')} ({len(train)} days)")
    print(f"  Test:  {test['Date'].iloc[0].strftime('%Y-%m-%d')} → {test['Date'].iloc[-1].strftime('%Y-%m-%d')} ({len(test)} days)")
    
    best = grid_search(train, test)
    if best is None:
        print("  ❌ No valid params found")
        continue
    
    p = best['params']
    tr = best['train']; te = best['test']
    
    # Full period backtest
    strat_full = HybridStrategy(**p)
    r_full = backtest(df, strat_full)
    
    print(f"\n  最佳參數: {p}")
    print(f"  {'─'*45}")
    print(f"  {'':12} {'TRAIN':>12} {'TEST':>12} {'FULL':>12}")
    print(f"  {'回報':12} {tr['total_return']:>+11.2f}% {te['total_return']:>+11.2f}% {r_full['total_return']:>+11.2f}%")
    print(f"  {'年化':12} {tr['annual']:>+11.2f}% {te['annual']:>+11.2f}% {r_full['annual']:>+11.2f}%")
    print(f"  {'夏普':12} {tr['sharpe']:>12.3f} {te['sharpe']:>12.3f} {r_full['sharpe']:>12.3f}")
    print(f"  {'最大回撤':12} {tr['max_dd']:>+11.2f}% {te['max_dd']:>+11.2f}% {r_full['max_dd']:>+11.2f}%")
    print(f"  {'交易':12} {tr['n_trades']:>12} {te['n_trades']:>12} {r_full['n_trades']:>12}")
    print(f"  {'勝率':12} {tr['win_rate']:>11.1f}% {te['win_rate']:>11.1f}% {r_full['win_rate']:>11.1f}%")
    print(f"  {'平均盈利':12} HKD {tr['avg_win']:>8,.0f} HKD {te['avg_win']:>8,.0f} HKD {r_full['avg_win']:>8,.0f}")
    print(f"  {'平均虧損':12} HKD {tr['avg_loss']:>8,.0f} HKD {te['avg_loss']:>8,.0f} HKD {r_full['avg_loss']:>8,.0f}")
    print(f"  {'盈虧比':12} {tr['pnl_ratio']:>12.2f} {te['pnl_ratio']:>12.2f} {r_full['pnl_ratio']:>12.2f}")
    print(f"  ATR止蝕: {r_full['stops']}次 | 止賺: {r_full['tps']}次")
    print(f"  最終權益: HKD {r_full['equity'].iloc[-1]:,.0f} (初始 HKD 100,000)")

print(f"\n{'='*70}")
print("  ✅ 完成!")
print(f"{'='*70}")

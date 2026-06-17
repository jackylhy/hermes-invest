#!/usr/bin/env python3
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

DE 參數最佳化 v2 — 實戰版
關鍵修正：
1. 參數範圍收窄 → 防止極端保守
2. 最少交易次數限制 → <10 trades 直接淘汰
3. Fitness = 回報×0.4 + 夏普×0.3 + 勝率×0.15 + 頻率分×0.15
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, time
from strategies.mean_reversion.strategies import OptimizedMeanReversionStrategy

TICKERS = ['0700.HK', '3690.HK', '9988.HK']
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'historical')

# ═══ 收窄參數範圍（實戰版） ═══
PARAM_BOUNDS = {
    'bb_period':      (12, 30),     # 短週期 → 多訊號
    'bb_std':         (1.5, 2.5),
    'rsi_oversold':   (25, 38),     # 唔洗等到 20 先買
    'rsi_overbought': (65, 78),     # 唔洗等到 85 先賣
    'atr_stop_mult':  (1.5, 3.0),   # 合理止蝕
    'ma_trend_period':(25, 70),     # 短趨勢確認
}
param_names = list(PARAM_BOUNDS.keys())
MIN_TRADES = 10  # 最少要 10 次交易先合格

def clip_params(params):
    p = params.copy()
    for i, name in enumerate(param_names):
        lo, hi = PARAM_BOUNDS[name]
        p[i] = max(lo, min(hi, p[i]))
    # Int params
    p[0] = round(p[0])
    p[5] = round(p[5])
    return p

def run_strategy_backtest(ticker_data, params):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Return (total_return, sharpe, win_rate, trades_list, n_trades)"""
    p = clip_params(params)
    strat = OptimizedMeanReversionStrategy(
        bb_period=int(p[0]), bb_std=float(p[1]),
        rsi_oversold=float(p[2]), rsi_overbought=float(p[3]),
        atr_stop_mult=float(p[4]), ma_trend_period=int(p[5]),
        cooldown_days=3, take_profit_pct=0.30, atr_period=14,
    )
    signals_df = strat.generate_signals(ticker_data.copy())
    df = ticker_data.copy()
    df['Signal'] = signals_df['signal'].values

    initial = 100000
    capital = initial
    pos = 0
    cb = 0.0
    ep = 0.0
    eq = [initial]
    trades = []

    for i in range(1, len(df)):
        cp = df.iloc[i]['Close']
        sig = df.iloc[i]['Signal']
        fexit = False

        if pos > 0 and cb > 0:
            av = df.iloc[i]['ATR'] if 'ATR' in df.columns else np.nan
            if not pd.isna(av) and cp <= ep - (p[4] * av):
                fexit = True
            elif cp >= ep * 1.30:
                fexit = True

        if sig == 1 and pos == 0:
            px = cp * 1.006
            sh = capital / px
            cost = sh * px
            comm = max(cost * 0.0013, 2.0)
            tc = cost + comm
            pos = sh; cb = tc; ep = px; capital -= tc
            trades.append({'type':'BUY','cb':tc,'ep':px})

        elif (sig == -1 or fexit) and pos > 0 and cb > 0:
            px = cp * 0.994
            rev = pos * px
            comm = max(rev * 0.0013, 2.0)
            net = rev - comm
            pnl = net - cb
            capital += net
            trades.append({'type':'SELL','pnl':pnl,'force':fexit})
            pos = 0; cb = 0; ep = 0

        eq.append(capital + (pos * cp if pos > 0 else 0))

    eq_s = pd.Series(eq)
    rets = eq_s.pct_change().dropna()
    n = len(ticker_data) - 1
    total_ret = (eq_s.iloc[-1] - initial) / initial
    sharpe = (rets.mean() / rets.std()) * np.sqrt(252) if rets.std() > 0 else 0
    sells = [t for t in trades if t['type']=='SELL']
    n_trades = len(sells)
    wins = sum(1 for t in sells if t['pnl']>0)
    wr = wins/n_trades if n_trades else 0
    return total_ret, sharpe, wr, sells, n_trades

def fitness(params, ticker_data, ticker):
    p = clip_params(params)
    tr, sr, wr, sells, nt = run_strategy_backtest(ticker_data, p)
    if nt < MIN_TRADES:
        return -1000.0 + nt  # 嚴厲懲罰交易不足
    # 頻率分：trades 越多越好（但 capped）
    freq_score = min(nt / 30.0, 1.0)
    return tr * 0.4 + sr * 0.3 + wr * 0.15 + freq_score * 0.15

def de_optimize(data, ticker, popsize=20, gens=40, F=0.8, CR=0.9):
    n = len(param_names)
    bnd = np.array([PARAM_BOUNDS[nm] for nm in param_names])
    pop = np.random.rand(popsize, n)
    for j in range(n): pop[:,j] = bnd[j,0] + pop[:,j]*(bnd[j,1]-bnd[j,0])
    pop[:,0] = np.round(pop[:,0]); pop[:,5] = np.round(pop[:,5])

    best_p = None; best_f = -9999
    for gen in range(gens):
        new_pop = pop.copy()
        for i in range(popsize):
            idxs = [j for j in range(popsize) if j!=i]
            a,b,c = np.random.choice(idxs,3,replace=False)
            mut = clip_params(pop[a] + F*(pop[b]-pop[c]))
            trial = pop[i].copy()
            cross = np.random.rand(n) < CR
            trial[cross] = mut[cross]; trial = clip_params(trial)
            fo = fitness(pop[i], data, ticker)
            fn = fitness(trial, data, ticker)
            if fn > fo:
                new_pop[i] = trial
                if fn > best_f:
                    best_f = fn; best_p = trial.copy()
        pop = new_pop
        if gen%10==0:
            _,_,_,_,nt = run_strategy_backtest(data, clip_params(best_p if best_p is not None else pop[0]))
            print(f"  DE [{ticker}] gen {gen:3d}/{gens} | best_fit={best_f:.4f} | trades={nt}")
    return clip_params(best_p), best_f

## ═══ MAIN ═══
print("="*70)
print("  🔀 DE v2 實戰參數最佳化 → 完整回測")
print("="*70)

all_data = {}
for tk in TICKERS:
    pq = os.path.join(DATA_DIR, f"{tk.replace('.','_')}.parquet")
    df = pd.read_parquet(pq)
    cm = {c.lower():c for c in df.columns}
    for col_lower, target in [('close','Close'),('open','Open'),('high','High'),('low','Low'),('volume','Volume')]:
        if col_lower in cm and target not in df.columns:
            df[target] = df[cm[col_lower]]
    if 'date' in cm: df['Date'] = pd.to_datetime(df[cm['date']])
    elif 'Date' not in df.columns: df = df.reset_index()
    if not pd.api.types.is_datetime64_any_dtype(df['Date']): df['Date']=pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    all_data[tk] = df
    print(f"\n📦 {tk}: {len(df)} rows | {df['Date'].iloc[0].strftime('%Y-%m-%d')} → {df['Date'].iloc[-1].strftime('%Y-%m-%d')}")

# Phase 1: DE
print(f"\n{'─'*60}\n  🔀 Phase 1: DE 最佳化 (min {MIN_TRADES} trades)\n{'─'*60}")
best_all = {}
for tk in TICKERS:
    t0 = time.time()
    p, f = de_optimize(all_data[tk], tk)
    elapsed = time.time()-t0
    best_all[tk] = p
    tr, sr, wr, sells, nt = run_strategy_backtest(all_data[tk], p)
    print(f"  ✅ {tk} | {elapsed:.1f}s | fit={f:.4f} | trades={nt} | ret={tr*100:+.1f}% | sr={sr:.3f}")
    pdict = {param_names[k]:(int(v) if k in [0,5] else round(v,2)) for k,v in enumerate(p)}
    for k,v in pdict.items(): print(f"     {k}: {v}")

# Phase 2: 完整回測報告
print(f"\n{'─'*60}\n  📊 Phase 2: 完整回測報告\n{'─'*60}")
for tk in TICKERS:
    p = best_all[tk]
    tr, sr, wr, sells, nt = run_strategy_backtest(all_data[tk], p)
    win_pnls = [t['pnl'] for t in sells if t['pnl']>0]
    loss_pnls = [abs(t['pnl']) for t in sells if t['pnl']<=0]
    aw = np.mean(win_pnls) if win_pnls else 0
    al = np.mean(loss_pnls) if loss_pnls else 0
    # Equity curve for max DD
    strat = OptimizedMeanReversionStrategy(
        bb_period=int(p[0]), bb_std=float(p[1]), rsi_oversold=float(p[2]),
        rsi_overbought=float(p[3]), atr_stop_mult=float(p[4]),
        ma_trend_period=int(p[5]), cooldown_days=3, take_profit_pct=0.30, atr_period=14
    )
    sdf = strat.generate_signals(all_data[tk].copy())
    df2 = all_data[tk].copy(); df2['Signal'] = sdf['signal'].values
    cap=100000; pos=0; cb=0; ep=0; eq=[cap]; stops=0; tps=0
    for i in range(1,len(df2)):
        cp=df2.iloc[i]['Close']; sig=df2.iloc[i]['Signal']; fexit=False; ereason=None
        if pos>0 and cb>0:
            av=df2.iloc[i]['ATR'] if 'ATR' in df2.columns else np.nan
            if not pd.isna(av) and cp<=ep-(p[4]*av): fexit=True; ereason='ATR'; stops+=1
            elif cp>=ep*1.30: fexit=True; ereason='TP'; tps+=1
        if sig==1 and pos==0:
            px=cp*1.006; sh=cap/px; cost=sh*px; comm=max(cost*0.0013,2); tc=cost+comm
            pos=sh; cb=tc; ep=px; cap-=tc
        elif (sig==-1 or fexit) and pos>0 and cb>0:
            px=cp*0.994; rev=pos*px; comm=max(rev*0.0013,2); net=rev-comm; cap+=net
            pos=0; cb=0; ep=0
        eq.append(cap+(pos*cp if pos>0 else 0))
    eqs=pd.Series(eq); cmax=eqs.cummax(); dd=(eqs-cmax)/cmax; mdd=dd.min()
    annual = (1+tr)**(252/max(len(eqs),1))-1 if len(eqs)>1 else 0
    final_eq = eqs.iloc[-1]
    print(f"\n{'─'*50}")
    print(f"  🏷️  {tk}")
    print(f"  {'─'*50}")
    print(f"  DE 參數: {pdict}")
    print(f"  總回報:      {tr*100:+.2f}%")
    print(f"  年化回報:    {annual*100:+.2f}%")
    print(f"  夏普比率:    {sr:.3f}")
    print(f"  最大回撤:    {mdd*100:.2f}%")
    print(f"  交易次數:    {nt}  (年均 ~{nt/3.3:.1f}次)")
    print(f"  勝率:        {wr*100:.1f}%")
    print(f"  平均盈利:    HKD {aw:,.0f}")
    print(f"  平均虧損:    HKD {al:,.0f}")
    print(f"  盈虧比:      {aw/al if al>0 else 999:.2f}")
    print(f"  ATR止蝕:     {stops}次 | 止賺: {tps}次")
    print(f"  最終權益:    HKD {final_eq:,.0f} (初始 HKD 100,000)")

# 組合總結
print(f"\n{'='*70}\n  📊 組合總結\n{'='*70}")
avg_ret = sum(run_strategy_backtest(all_data[tk], best_all[tk])[0] for tk in TICKERS)/3
avg_sr = sum(run_strategy_backtest(all_data[tk], best_all[tk])[1] for tk in TICKERS)/3
total_nt = sum(run_strategy_backtest(all_data[tk], best_all[tk])[4] for tk in TICKERS)
avg_wr = sum(run_strategy_backtest(all_data[tk], best_all[tk])[2] for tk in TICKERS)/3
print(f"  🎯 平均回報:   {avg_ret*100:+.2f}%")
print(f"  🎯 平均夏普:   {avg_sr:.3f}")
print(f"  🎯 總交易數:   {total_nt}")
print(f"  🎯 平均勝率:   {avg_wr*100:.1f}%")
print(f"  🎯 年均交易:   每隻 ~{total_nt/3/3.3:.1f} 次/年")
print(f"\n✅ 完成!")

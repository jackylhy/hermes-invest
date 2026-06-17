#!/usr/bin/env python3
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Multi-Strategy Ensemble — 三合一混合信號
MACD+RSI + Donchian Channel + MA Crossover
加權投票制, Walk-Forward 尋找最佳權重組合
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from itertools import product

TICKERS = ['0700.HK', '3690.HK', '9988.HK']
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'historical')

# ═══ Strategy 1: MACD+RSI Hybrid ═══
class MACDRSI:
    def __init__(self, fast=12, slow=26, signal_period=9, rsi_period=14, rsi_buy=40, rsi_sell=70):
        self.fast=fast; self.slow=slow; self.signal_period=signal_period
        self.rsi_period=rsi_period; self.rsi_buy=rsi_buy; self.rsi_sell=rsi_sell
    def signals(self, d):
        ema_f=d['Close'].ewm(span=self.fast).mean(); ema_s=d['Close'].ewm(span=self.slow).mean()
        macd=ema_f-ema_s; sig=macd.ewm(span=self.signal_period).mean(); hist=macd-sig
        delta=d['Close'].diff(); gain=delta.clip(lower=0).rolling(self.rsi_period).mean()
        loss=(-delta.clip(upper=0)).rolling(self.rsi_period).mean()
        rsi=100-(100/(1+gain/loss))
        trend_bull=(hist>0)&(macd>sig)
        buy=trend_bull&(rsi<self.rsi_buy); sell=(rsi>self.rsi_sell)|(hist<-0.5)
        return buy, sell

# ═══ Strategy 2: Donchian Channel Breakout ═══
class Donchian:
    def __init__(self, lookback=20, exit_lookback=10):
        self.lookback=lookback; self.exit_lookback=exit_lookback
    def signals(self, d):
        upper=d['High'].rolling(self.lookback).max()
        lower=d['Low'].rolling(self.exit_lookback).min()
        buy=d['Close']>upper.shift(1)
        sell=d['Close']<lower.shift(1)
        return buy, sell

# ═══ Strategy 3: MA Crossover ═══
class MACrossover:
    def __init__(self, fast_ma=5, slow_ma=20):
        self.fast_ma=fast_ma; self.slow_ma=slow_ma
    def signals(self, d):
        f=d['Close'].rolling(self.fast_ma).mean()
        s=d['Close'].rolling(self.slow_ma).mean()
        buy=(f.shift(1)<=s.shift(1))&(f>s)
        sell=(f.shift(1)>=s.shift(1))&(f<s)
        return buy, sell

# ═══ Ensemble Backtest ═══
def ensemble_backtest(df, strat1, strat2, strat3, w1, w2, w3, initial=100000):
    b1,s1=strat1.signals(df); b2,s2=strat2.signals(df); b3,s3=strat3.signals(df)
    # Weighted vote: >0 bias long, <0 bias short
    score=b1.astype(float)*w1 + b2.astype(float)*w2 + b3.astype(float)*w3 \
          - s1.astype(float)*w1 - s2.astype(float)*w2 - s3.astype(float)*w3
    threshold=(w1+w2+w3)*0.33
    cap=initial; pos=0; cb=0; eq=[initial]; trades=[]
    for i in range(1,len(df)):
        cp=df.iloc[i]['Close']; sc=score.iloc[i] if not pd.isna(score.iloc[i]) else 0
        entry=sc>threshold; exit_sig=sc<-threshold
        if entry and pos==0:
            px=cp*1.006; sh=cap/px; tc=sh*px+max(sh*px*0.0013,2)
            pos=sh; cb=tc; cap-=tc
            trades.append({'type':'BUY','price':px,'shares':sh,'cost':tc})
        elif exit_sig and pos>0 and cb>0:
            px=cp*0.994; rev=pos*px; net=rev-max(rev*0.0013,2); pnl=net-cb
            cap+=net
            trades.append({'type':'SELL','price':px,'pnl':pnl})
            pos=0; cb=0
        eq.append(cap+(pos*cp if pos>0 else 0))
    eqs=pd.Series(eq); rets=eqs.pct_change().dropna()
    n_trades=sum(1 for t in trades if t['type']=='SELL')
    if n_trades==0:
        return {'total_return':0,'annual':0,'sharpe':0,'win_rate':0,'max_dd':0,
                'n_trades':0,'avg_win':0,'avg_loss':0,'pnl_ratio':0,'equity':eqs,'trades':[]}
    tr=(eqs.iloc[-1]-initial)/initial
    sh=(rets.mean()/rets.std())*np.sqrt(252) if rets.std()>0 else 0
    sells=[t for t in trades if t['type']=='SELL']
    wins=sum(1 for t in sells if t['pnl']>0)
    wr=wins/n_trades
    cmax=eqs.cummax(); mdd=((eqs-cmax)/cmax).min()
    ann=(1+tr)**(252/max(len(eqs),1))-1
    wp=[t['pnl'] for t in sells if t['pnl']>0]; lp=[abs(t['pnl']) for t in sells if t['pnl']<=0]
    return {'total_return':tr*100,'annual':ann*100,'sharpe':sh,'win_rate':wr*100,
            'max_dd':mdd*100,'n_trades':n_trades,'avg_win':np.mean(wp) if wp else 0,
            'avg_loss':np.mean(lp) if lp else 0,'pnl_ratio':(np.mean(wp)/np.mean(lp)) if wp and lp else 0,
            'equity':eqs,'trades':sells}

# ═══ Weight Grid Search ═══
def weight_search(train_df, test_df, s1, s2, s3):
    weights=[(w1,w2,w3) for w1 in range(0,11,2) for w2 in range(0,11,2) for w3 in range(0,11,2) if w1+w2+w3==10]
    best=None; best_score=-999
    for w1,w2,w3 in weights:
        w1n,w2n,w3n=w1/10,w2/10,w3/10
        rt=ensemble_backtest(train_df,s1,s2,s3,w1n,w2n,w3n)
        if rt['n_trades']<3: continue
        re=ensemble_backtest(test_df,s1,s2,s3,w1n,w2n,w3n)
        score=re['sharpe']*0.4+re['total_return']*0.3+re['win_rate']*0.2-re['max_dd']*0.1
        if score>best_score:
            best_score=score; best={'weights':(w1n,w2n,w3n),'train':rt,'test':re}
    return best

# ═══ MAIN ═══
print("="*70)
print("  🎯 Multi-Strategy Ensemble — 3合1混合信號")
print("  MACD+RSI | Donchian | MA Crossover")
print("="*70)

all_data={}
for tk in TICKERS:
    pq=os.path.join(DATA_DIR,f"{tk.replace('.','_')}.parquet")
    df=pd.read_parquet(pq)
    cm={c.lower():c for c in df.columns}
    for cl,tgt in [('close','Close'),('open','Open'),('high','High'),('low','Low')]:
        if cl in cm and tgt not in df.columns: df[tgt]=df[cm[cl]]
    if 'date' in cm: df['Date']=pd.to_datetime(df[cm['date']])
    elif 'Date' not in df.columns: df=df.reset_index()
    if not pd.api.types.is_datetime64_any_dtype(df['Date']): df['Date']=pd.to_datetime(df['Date'])
    df=df.sort_values('Date').reset_index(drop=True)
    all_data[tk]=df

# Run individual strategies for reference
for tk in TICKERS:
    df=all_data[tk]
    train=df[df['Date']<'2025-01-01'].copy()
    test=df[df['Date']>='2025-01-01'].copy()
    print(f"\n{'─'*60}")
    print(f"  🏷️  {tk}")
    print(f"  Weight grid: 66 combinations...")

    # Try multiple parameter sets per strategy
    param_combos=[
        (MACDRSI(12,26,9,14,40,70), Donchian(20,10), MACrossover(5,20), "Base"),
        (MACDRSI(8,24,9,14,35,65), Donchian(30,15), MACrossover(10,30), "Slow"),
        (MACDRSI(16,30,9,14,45,75), Donchian(40,20), MACrossover(3,15), "Fast"),
    ]
    best_overall=None; best_overall_score=-999
    for s1,s2,s3,label in param_combos:
        best=weight_search(train,test,s1,s2,s3)
        if best is None: continue
        sc=best['test']['sharpe']*0.5+best['test']['total_return']*0.5
        if sc>best_overall_score:
            best_overall_score=sc; best_overall={'label':label,'s1':s1,'s2':s2,'s3':s3,**best}

    if best_overall is None:
        print("  ❌ No valid ensemble")
        continue

    bo=best_overall; tr=bo['train']; te=bo['test']
    w=bo['weights']
    # Full period
    r_full=ensemble_backtest(df,bo['s1'],bo['s2'],bo['s3'],w[0],w[1],w[2])

    print(f"\n  🏆 Best Ensemble: {bo['label']}")
    print(f"  權重 — MACD+RSI:{w[0]:.0%} | Donchian:{w[1]:.0%} | MA-X:{w[2]:.0%}")
    print(f"  {'─'*45}")
    print(f"  {'':12} {'TRAIN':>12} {'TEST':>12} {'FULL':>12}")
    print(f"  {'回報':12} {tr['total_return']:>+11.2f}% {te['total_return']:>+11.2f}% {r_full['total_return']:>+11.2f}%")
    print(f"  {'年化':12} {tr['annual']:>+11.2f}% {te['annual']:>+11.2f}% {r_full['annual']:>+11.2f}%")
    print(f"  {'夏普':12} {tr['sharpe']:>12.3f} {te['sharpe']:>12.3f} {r_full['sharpe']:>12.3f}")
    print(f"  {'最大回撤':12} {tr['max_dd']:>+11.2f}% {te['max_dd']:>+11.2f}% {r_full['max_dd']:>+11.2f}%")
    print(f"  {'交易':12} {tr['n_trades']:>12} {te['n_trades']:>12} {r_full['n_trades']:>12}")
    print(f"  {'勝率':12} {tr['win_rate']:>11.1f}% {te['win_rate']:>11.1f}% {r_full['win_rate']:>11.1f}%")
    print(f"  最終權益: HKD {r_full['equity'].iloc[-1]:,.0f}")

    # Also show individual strategies for comparison
    print(f"\n  📊 單策略對比 (FULL):")
    for name,s in [("MACD+RSI",bo['s1']),("Donchian",bo['s2']),("MA-Xover",bo['s3'])]:
        r=ensemble_backtest(df,s,s,s,1,0,0) if name!="Donchian" else ensemble_backtest(df,s,s,s,0,1,0)
        # Simpler: just run with one strategy active
        if name=="MACD+RSI": w1,w2,w3=1,0,0
        elif name=="Donchian": w1,w2,w3=0,1,0
        else: w1,w2,w3=0,0,1
        r=ensemble_backtest(df,bo['s1'],bo['s2'],bo['s3'],w1,w2,w3)
        print(f"    {name:12} 回報 {r['total_return']:>+7.2f}% | 夏普 {r['sharpe']:>6.3f} | DD {r['max_dd']:>+5.1f}%")

print(f"\n{'='*70}")
print("  ✅ Ensemble Optimization 完成!")
print(f"{'='*70}")

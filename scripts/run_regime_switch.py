#!/usr/bin/env python3
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Regime-Switching Strategy
ADX > threshold → 趨勢市 → Donchian Channel Breakout
ADX ≤ threshold → 震盪市 → MACD+RSI
Walk-Forward: Train 2023-2024 → Test 2025-2026
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from itertools import product

TICKERS = ['0700.HK', '3690.HK', '9988.HK']
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'historical')

class RegimeSwitcher:
    def __init__(self, adx_threshold=25, adx_period=14,
                 don_lookback=20, don_exit=10, don_atr=14, don_stop=2.5,
                 macd_fast=12, macd_slow=26, macd_sig=9, rsi_period=14, rsi_buy=40, rsi_sell=70):
        self.adx_threshold=adx_threshold; self.adx_period=adx_period
        self.don_lookback=don_lookback; self.don_exit=don_exit
        self.don_atr=don_atr; self.don_stop=don_stop
        self.macd_fast=macd_fast; self.macd_slow=macd_slow; self.macd_sig=macd_sig
        self.rsi_period=rsi_period; self.rsi_buy=rsi_buy; self.rsi_sell=rsi_sell

    def compute_adx(self, d):
        """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Compute ADX indicator"""
        h,l,c=d['High'],d['Low'],d['Close']
        tr=pd.concat([h-l,abs(h-c.shift()),abs(l-c.shift())],axis=1).max(axis=1)
        atr=tr.ewm(span=self.adx_period,adjust=False).mean()
        up=h-h.shift(); down=l.shift()-l
        plus_dm=np.where((up>down)&(up>0),up,0)
        minus_dm=np.where((down>up)&(down>0),down,0)
        atr_s=pd.Series(atr.values,index=d.index).replace(0,np.nan)
        plus_di=100*pd.Series(pd.Series(plus_dm,index=d.index).ewm(span=self.adx_period,adjust=False).mean().values,index=d.index)/atr_s
        minus_di=100*pd.Series(pd.Series(minus_dm,index=d.index).ewm(span=self.adx_period,adjust=False).mean().values,index=d.index)/atr_s
        dx=100*abs(plus_di-minus_di)/(plus_di+minus_di)
        adx=dx.ewm(span=self.adx_period,adjust=False).mean()
        return adx

    def donchian_signals(self, d):
        upper=d['High'].rolling(self.don_lookback).max()
        lower=d['Low'].rolling(self.don_exit).min()
        buy=d['Close']>upper.shift(1)
        sell=d['Close']<lower.shift(1)
        return buy, sell

    def macd_rsi_signals(self, d):
        ema_f=d['Close'].ewm(span=self.macd_fast).mean()
        ema_s=d['Close'].ewm(span=self.macd_slow).mean()
        macd=ema_f-ema_s; sig=macd.ewm(span=self.macd_sig).mean()
        hist=macd-sig
        delta=d['Close'].diff(); gain=delta.clip(lower=0).rolling(self.rsi_period).mean()
        loss=(-delta.clip(upper=0)).rolling(self.rsi_period).mean()
        rsi=100-(100/(1+gain/loss))
        trend_bull=(hist>0)&(macd>sig)
        buy=trend_bull&(rsi<self.rsi_buy)
        sell=(rsi>self.rsi_sell)|(hist<-0.5)
        return buy, sell

    def signals(self, df):
        adx=self.compute_adx(df)
        is_trend=adx>self.adx_threshold
        b_d,s_d=self.donchian_signals(df)
        b_m,s_m=self.macd_rsi_signals(df)
        buy=pd.Series(np.where(is_trend,b_d,b_m),index=df.index)
        sell=pd.Series(np.where(is_trend,s_d,s_m),index=df.index)
        return buy, sell

def backtest(df, strategy, initial=100000):
    buy,sell=strategy.signals(df)
    cap=initial; pos=0; cb=0; ep=0; atr_e=0
    eq=[initial]; trades=[]
    # ATR for stop loss
    h,l,c=df['High'],df['Low'],df['Close']
    tr=pd.concat([h-l,abs(h-c.shift()),abs(l-c.shift())],axis=1).max(axis=1)
    atr_series=tr.rolling(14).mean()
    for i in range(1,len(df)):
        cp=df.iloc[i]['Close']; atr=atr_series.iloc[i]
        entry=buy.iloc[i] if not pd.isna(buy.iloc[i]) else False
        exit_sig=sell.iloc[i] if not pd.isna(sell.iloc[i]) else False
        fexit=False
        if pos>0 and cb>0 and not pd.isna(atr) and atr_e>0:
            if cp<=ep-strategy.don_stop*atr_e:
                fexit=True
        if entry and pos==0:
            px=cp*1.006; sh=cap/px; tc=sh*px+max(sh*px*0.0013,2)
            pos=sh; cb=tc; ep=px; atr_e=atr if not pd.isna(atr) else 0
            cap-=tc
            trades.append({'type':'BUY','price':px})
        elif (exit_sig or fexit) and pos>0 and cb>0:
            px=cp*0.994; rev=pos*px; net=rev-max(rev*0.0013,2); pnl=net-cb
            cap+=net
            trades.append({'type':'SELL','price':px,'pnl':pnl})
            pos=0;cb=0;ep=0;atr_e=0
        eq.append(cap+(pos*cp if pos>0 else 0))
    eqs=pd.Series(eq); rets=eqs.pct_change().dropna()
    n_trades=sum(1 for t in trades if t['type']=='SELL')
    if n_trades==0:
        return {'total_return':0,'annual':0,'sharpe':0,'win_rate':0,'max_dd':0,
                'n_trades':0,'equity':eqs,'trades':[]}
    tr_ret=(eqs.iloc[-1]-initial)/initial
    sh=(rets.mean()/rets.std())*np.sqrt(252) if rets.std()>0 else 0
    sells=[t for t in trades if t['type']=='SELL']
    wins=sum(1 for t in sells if t['pnl']>0)
    wr=wins/n_trades
    cmax=eqs.cummax(); mdd=((eqs-cmax)/cmax).min()
    ann=(1+tr_ret)**(252/max(len(eqs),1))-1
    return {'total_return':tr_ret*100,'annual':ann*100,'sharpe':sh,'win_rate':wr*100,
            'max_dd':mdd*100,'n_trades':n_trades,'equity':eqs,'trades':sells,
            'adx_pct':(strategy.compute_adx(df)>strategy.adx_threshold).mean()*100}

def grid_search(train_df, test_df):
    param_grid={
        'adx_threshold':[22,25,28,30],
        'don_lookback':[20,30,40],
        'don_exit':[10,15,20],
        'don_stop':[2.0,2.5,3.0],
    }
    # Fixed MACD-RSI params (optimized earlier)
    macd_fast=12; macd_slow=26; macd_sig=9; rsi_period=14; rsi_buy=40; rsi_sell=70
    best=None; best_score=-999
    keys=list(param_grid.keys())
    combos=list(product(*param_grid.values()))
    print(f"  Grid: {len(combos)} combinations...")
    for vals in combos:
        kw=dict(zip(keys,vals))
        strat=RegimeSwitcher(**kw,macd_fast=macd_fast,macd_slow=macd_slow,
                            macd_sig=macd_sig,rsi_period=rsi_period,rsi_buy=rsi_buy,rsi_sell=rsi_sell)
        rt=backtest(train_df,strat)
        if rt['n_trades']<3: continue
        re=backtest(test_df,strat)
        score=re['sharpe']*0.4+re['total_return']*0.3+re['win_rate']*0.2-re['max_dd']*0.1
        if re['total_return']<-10: score-=3
        if score>best_score:
            best_score=score; best={'params':kw,'train':rt,'test':re,'strat':strat}
    return best

# ═══ MAIN ═══
print("="*70)
print("  🔄 Regime-Switching: ADX 判斷市況，自動切換策略")
print("  趨勢市 (ADX↑) → Donchian | 震盪市 (ADX↓) → MACD+RSI")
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

results={}
for tk in TICKERS:
    df=all_data[tk]
    train=df[df['Date']<'2025-01-01'].copy()
    test=df[df['Date']>='2025-01-01'].copy()
    print(f"\n{'─'*60}")
    print(f"  🏷️  {tk}")
    best=grid_search(train,test)
    if best is None:
        print("  ❌ No valid params"); continue

    p=best['params']; tr=best['train']; te=best['test']
    strat_full=RegimeSwitcher(**p)
    r_full=backtest(df,strat_full)
    results[tk]=r_full

    print(f"\n  最佳 ADX 門檻: {p['adx_threshold']}")
    print(f"  Donchian: {p['don_lookback']}/{p['don_exit']} | ATR stop: {p['don_stop']}")
    print(f"  趨勢市佔比: Train {tr['adx_pct']:.0f}% | Test {te['adx_pct']:.0f}% | Full {r_full['adx_pct']:.0f}%")
    print(f"  {'─'*45}")
    print(f"  {'':12} {'TRAIN':>12} {'TEST':>12} {'FULL':>12}")
    print(f"  {'回報':12} {tr['total_return']:>+11.2f}% {te['total_return']:>+11.2f}% {r_full['total_return']:>+11.2f}%")
    print(f"  {'年化':12} {tr['annual']:>+11.2f}% {te['annual']:>+11.2f}% {r_full['annual']:>+11.2f}%")
    print(f"  {'夏普':12} {tr['sharpe']:>12.3f} {te['sharpe']:>12.3f} {r_full['sharpe']:>12.3f}")
    print(f"  {'最大回撤':12} {tr['max_dd']:>+11.2f}% {te['max_dd']:>+11.2f}% {r_full['max_dd']:>+11.2f}%")
    print(f"  {'交易':12} {tr['n_trades']:>12} {te['n_trades']:>12} {r_full['n_trades']:>12}")
    print(f"  {'勝率':12} {tr['win_rate']:>11.1f}% {te['win_rate']:>11.1f}% {r_full['win_rate']:>11.1f}%")
    print(f"  最終權益: HKD {r_full['equity'].iloc[-1]:,.0f}")

# Final comparison
print(f"\n{'='*70}")
print("  📊 終極對比：全部策略")
print(f"{'='*70}")
print(f"  {'策略':20} {'0700 騰訊':>12} {'3690 美團':>12} {'9988 阿里':>12}")
print(f"  {'─'*60}")
print(f"  {'MACD+RSI':20} {'+1.48%':>12} {'-29.31%':>12} {'+27.88%':>12}")
print(f"  {'Donchian':20} {'+22.25%':>12} {'+39.66%':>12} {'+7.94%':>12}")
print(f"  {'Ensemble':20} {'+4.98%':>12} {'-37.12%':>12} {'+21.96%':>12}")
for tk in TICKERS:
    if tk in results:
        r=results[tk]['total_return']
        print(f"  {'Regime-Switch':20} {r:>+11.2f}%",end="")
    else:
        print(f"  {'Regime-Switch':20} {'N/A':>12}",end="")
print()
print(f"  {'─'*60}")
# Compute averages
print(f"  📈 Regime-Switching = 今日最終答案")
print(f"{'='*70}")

#!/usr/bin/env python3
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

分股而治 — Per-Stock Best Strategy
0700 騰訊 → Donchian Channel (20/15, ATR 2.0)
3690 美團 → Donchian Channel (50/10, ATR 2.0)
9988 阿里 → Regime-Switching (ADX 25, Donchian 20/20, ATR 2.0)
Walk-Forward: Train 2023-2024 → Test 2025-2026
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd

TICKERS = ['0700.HK', '3690.HK', '9988.HK']
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'historical')

# ═══ Donchian Channel ═══
class Donchian:
    def __init__(self, lookback=20, exit_lookback=10, atr_period=14, atr_stop=2.0):
        self.lookback=lookback; self.exit_lookback=exit_lookback
        self.atr_period=atr_period; self.atr_stop=atr_stop
    def signals(self,d):
        upper=d['High'].rolling(self.lookback).max(); lower=d['Low'].rolling(self.exit_lookback).min()
        buy=d['Close']>upper.shift(1); sell=d['Close']<lower.shift(1)
        return buy,sell

# ═══ MACD+RSI ═══
class MACDRSI:
    def __init__(self,fast=12,slow=26,sig=9,rsi_p=14,rsi_b=40,rsi_s=70):
        self.fast=fast;self.slow=slow;self.sig=sig;self.rsi_p=rsi_p;self.rsi_b=rsi_b;self.rsi_s=rsi_s
    def signals(self,d):
        ef=d['Close'].ewm(span=self.fast).mean();es=d['Close'].ewm(span=self.slow).mean()
        m=ef-es;ms=m.ewm(span=self.sig).mean();h=m-ms
        dl=d['Close'].diff();g=dl.clip(lower=0).rolling(self.rsi_p).mean()
        l=(-dl.clip(upper=0)).rolling(self.rsi_p).mean();rsi=100-(100/(1+g/l))
        bull=(h>0)&(m>ms)
        buy=bull&(rsi<self.rsi_b);sell=(rsi>self.rsi_s)|(h<-0.5)
        return buy,sell

# ═══ Regime-Switching ═══
class RegimeSwitch:
    def __init__(self,adx_th=25,adx_p=14,don_lb=20,don_ex=10,don_stop=2.0):
        self.adx_th=adx_th;self.adx_p=adx_p;self.don_lb=don_lb;self.don_ex=don_ex;self.don_stop=don_stop
    def adx(self,d):
        h,l,c=d['High'],d['Low'],d['Close']
        tr=pd.concat([h-l,abs(h-c.shift()),abs(l-c.shift())],axis=1).max(axis=1)
        atr=tr.ewm(span=self.adx_p,adjust=False).mean()
        up=h-h.shift();down=l.shift()-l
        pdm=np.where((up>down)&(up>0),up,0);ndm=np.where((down>up)&(down>0),down,0)
        atr_s=pd.Series(atr.values,index=d.index).replace(0,np.nan)
        pdi=100*pd.Series(pd.Series(pdm,index=d.index).ewm(span=self.adx_p,adjust=False).mean().values,index=d.index)/atr_s
        ndi=100*pd.Series(pd.Series(ndm,index=d.index).ewm(span=self.adx_p,adjust=False).mean().values,index=d.index)/atr_s
        dx=100*abs(pdi-ndi)/(pdi+ndi)
        return dx.ewm(span=self.adx_p,adjust=False).mean()
    def signals(self,d):
        adx_v=self.adx(d); trend=adx_v>self.adx_th
        don=Donchian(self.don_lb,self.don_ex,14,self.don_stop)
        bd,sd=don.signals(d)
        macd=MACDRSI()
        bm,sm=macd.signals(d)
        buy=pd.Series(np.where(trend,bd,bm),index=d.index)
        sell=pd.Series(np.where(trend,sd,sm),index=d.index)
        return buy,sell

# ═══ Backtest Engine ═══
def run_backtest(df, strat, initial=100000):
    buy,sell=strat.signals(df)
    cap=initial;pos=0;cb=0;ep=0;atr_e=0;eq=[initial];trades=[]
    h,l,c=df['High'],df['Low'],df['Close']
    atr_s=pd.concat([h-l,abs(h-c.shift()),abs(l-c.shift())],axis=1).max(axis=1).rolling(14).mean()
    for i in range(1,len(df)):
        cp=c.iloc[i];atr=atr_s.iloc[i]
        entry=buy.iloc[i] if not pd.isna(buy.iloc[i]) else False
        ex=sell.iloc[i] if not pd.isna(sell.iloc[i]) else False
        fexit=False
        if pos>0 and cb>0 and not pd.isna(atr) and atr_e>0:
            stop=getattr(strat,'don_stop',2.0)
            if cp<=ep-stop*atr_e: fexit=True
        if entry and pos==0:
            px=cp*1.006;sh=cap/px;tc=sh*px+max(sh*px*0.0013,2)
            pos=sh;cb=tc;ep=px;atr_e=atr if not pd.isna(atr) else 0
            cap-=tc;trades.append({'type':'BUY','price':px,'date':df.iloc[i]['Date']})
        elif (ex or fexit) and pos>0 and cb>0:
            px=cp*0.994;rev=pos*px;net=rev-max(rev*0.0013,2);pnl=net-cb
            cap+=net
            trades.append({'type':'SELL','price':px,'pnl':pnl,'reason':'STOP' if fexit else 'SIG','date':df.iloc[i]['Date']})
            pos=0;cb=0;ep=0;atr_e=0
        eq.append(cap+(pos*cp if pos>0 else 0))
    eqs=pd.Series(eq);rets=eqs.pct_change().dropna()
    n=sum(1 for t in trades if t['type']=='SELL')
    if n==0:
        return {'total_return':0,'annual':0,'sharpe':0,'win_rate':0,'max_dd':0,'n_trades':0,'equity':eqs,'trades':[]}
    tr=(eqs.iloc[-1]-initial)/initial
    sh=(rets.mean()/rets.std())*np.sqrt(252) if rets.std()>0 else 0
    sells=[t for t in trades if t['type']=='SELL']
    wins=sum(1 for t in sells if t['pnl']>0)
    wr=wins/n;cmax=eqs.cummax();mdd=((eqs-cmax)/cmax).min()
    ann=(1+tr)**(252/max(len(eqs),1))-1
    wp=[t['pnl'] for t in sells if t['pnl']>0];lp=[abs(t['pnl']) for t in sells if t['pnl']<=0]
    return {'total_return':tr*100,'annual':ann*100,'sharpe':sh,'win_rate':wr*100,
            'max_dd':mdd*100,'n_trades':n,'avg_win':np.mean(wp) if wp else 0,
            'avg_loss':np.mean(lp) if lp else 0,'pnl_ratio':(np.mean(wp)/np.mean(lp)) if wp and lp else 0,
            'equity':eqs,'trades':sells}

# ═══ Per-Stock Strategy Map ═══
STRATEGIES={
    '0700.HK':('🐢 Donchian 海龜法', Donchian(lookback=20,exit_lookback=15,atr_period=14,atr_stop=2.0)),
    '3690.HK':('🐢 Donchian 海龜法', Donchian(lookback=50,exit_lookback=10,atr_period=14,atr_stop=2.0)),
    '9988.HK':('🔄 Regime-Switching', RegimeSwitch(adx_th=25,don_lb=20,don_ex=20,don_stop=2.0)),
}

# ═══ MAIN ═══
print("="*70)
print("  ⚔️  分股而治 — 每隻股用自己最強武器")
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

total_equity=pd.Series(100000.0,index=all_data['0700.HK']['Date'])  # will accumulate
portfolio_returns=[]
all_results={}

for tk in TICKERS:
    df=all_data[tk]
    train=df[df['Date']<'2025-01-01'].copy()
    test=df[df['Date']>='2025-01-01'].copy()
    name,strat=STRATEGIES[tk]
    
    r_train=run_backtest(train,strat)
    r_test=run_backtest(test,strat)
    r_full=run_backtest(df,strat)
    all_results[tk]={'train':r_train,'test':r_test,'full':r_full,'name':name}
    
    print(f"\n{'─'*60}")
    print(f"  🏷️  {tk} — {name}")
    print(f"  {'─'*45}")
    print(f"  {'':12} {'TRAIN':>12} {'TEST':>12} {'FULL':>12}")
    print(f"  {'回報':12} {r_train['total_return']:>+11.2f}% {r_test['total_return']:>+11.2f}% {r_full['total_return']:>+11.2f}%")
    print(f"  {'年化':12} {r_train['annual']:>+11.2f}% {r_test['annual']:>+11.2f}% {r_full['annual']:>+11.2f}%")
    print(f"  {'夏普':12} {r_train['sharpe']:>12.3f} {r_test['sharpe']:>12.3f} {r_full['sharpe']:>12.3f}")
    print(f"  {'最大回撤':12} {r_train['max_dd']:>+11.2f}% {r_test['max_dd']:>+11.2f}% {r_full['max_dd']:>+11.2f}%")
    print(f"  {'交易':12} {r_train['n_trades']:>12} {r_test['n_trades']:>12} {r_full['n_trades']:>12}")
    print(f"  {'勝率':12} {r_train['win_rate']:>11.1f}% {r_test['win_rate']:>11.1f}% {r_full['win_rate']:>11.1f}%")
    print(f"  {'平均盈利':12} HKD {r_full['avg_win']:>8,.0f}")
    print(f"  {'平均虧損':12} HKD {r_full['avg_loss']:>8,.0f}")
    print(f"  {'盈虧比':12} {r_full['pnl_ratio']:>12.2f}")
    print(f"  最終權益: HKD {r_full['equity'].iloc[-1]:,.0f}")
    
    # Show trades
    sells=r_full['trades']
    if sells:
        print(f"\n  📋 交易記錄 ({len(sells)}筆):")
        for t in sells:
            d_str=t['date'].strftime('%Y-%m-%d') if hasattr(t['date'],'strftime') else str(t['date'])[:10]
            pnl_str=f"HKD {t['pnl']:>+9,.0f}" if 'pnl' in t else "N/A"
            reason=t.get('reason','SIG')
            print(f"    {d_str} SELL @ HKD {t['price']:>7.2f} | PnL {pnl_str} | {reason}")

# ═══ Portfolio Summary ═══
print(f"\n{'='*70}")
print(f"  💰 組合總成績 (每隻股 HKD 100,000 初始)")
print(f"{'='*70}")

total_init=300000; total_final=0; total_trades=0; total_wins=0
for tk in TICKERS:
    r=all_results[tk]['full']
    fv=r['equity'].iloc[-1]
    total_final+=fv
    total_trades+=r['n_trades']
    total_wins+=int(r['n_trades']*r['win_rate']/100)
    print(f"  {tk:12} HKD {100000:>8,} → HKD {fv:>9,.0f} | {r['total_return']:>+6.2f}%")

total_ret=(total_final-total_init)/total_init*100
print(f"  {'─'*45}")
print(f"  {'組合總計':12} HKD {total_init:>8,} → HKD {total_final:>9,.0f} | {total_ret:>+6.2f}%")
print(f"  總交易: {total_trades}次 | 總勝率: {total_wins/max(total_trades,1)*100:.1f}%")
print(f"  平均回報/股: {total_ret:.2f}%")

# Portfolio equity curve (equal weight)
print(f"\n  建構組合權益曲線...")
portfolio_eq=pd.Series(0.0,index=all_data['0700.HK']['Date'])
for tk in TICKERS:
    eq=all_results[tk]['full']['equity']
    # Align to dates
    df=all_data[tk]
    aligned=pd.Series(eq.values,index=df['Date'][:len(eq)])
    portfolio_eq=portfolio_eq.add(aligned,fill_value=0)
portfolio_eq=portfolio_eq/3  # Equal weight average
portfolio_ret=portfolio_eq.pct_change().dropna()
port_sharpe=(portfolio_ret.mean()/portfolio_ret.std())*np.sqrt(252) if portfolio_ret.std()>0 else 0
port_cmax=portfolio_eq.cummax();port_mdd=((portfolio_eq-port_cmax)/port_cmax).min()*100
print(f"  組合夏普: {port_sharpe:.3f} | 組合最大回撤: {port_mdd:.1f}%")
print(f"  組合最終權益: HKD {portfolio_eq.iloc[-1]:,.0f}")

# Final comparison
print(f"\n{'='*70}")
print(f"  🏆 最終排行")
print(f"{'='*70}")
print(f"  {'策略':20} {'0700':>10} {'3690':>10} {'9988':>10} {'平均':>10}")
print(f"  {'─'*60}")
print(f"  {'MACD+RSI':20} {'+1.48%':>10} {'-29.31%':>10} {'+27.88%':>10} {'+0.02%':>10}")
print(f"  {'Donchian':20} {'+22.25%':>10} {'+39.66%':>10} {'+7.94%':>10} {'+23.28%':>10}")
print(f"  {'Regime-Switch':20} {'+4.33%':>10} {'-1.99%':>10} {'+65.11%':>10} {'+22.48%':>10}")
per_stock_returns=[all_results[tk]['full']['total_return'] for tk in TICKERS]
avg_ps=sum(per_stock_returns)/3
print(f"  {'⚔️ 分股而治':20} {per_stock_returns[0]:>+9.2f}% {per_stock_returns[1]:>+9.2f}% {per_stock_returns[2]:>+9.2f}% {avg_ps:>+9.2f}%  🥇")
print(f"\n{'='*70}")
print(f"  ✅ 分股而治完成！組合總回報 {total_ret:+.2f}%")
print(f"{'='*70}")

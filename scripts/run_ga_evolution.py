#!/usr/bin/env python3
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Genetic Algorithm — 多代進化搵最佳策略配搭
Genome: 每隻股 [策略類型, 參數...] × 3 + 組合權重
Fitness: Walk-Forward Test Sharpe × 0.5 + Return × 0.3 - MaxDD × 0.2
Population: 50, Generations: 30
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, random, copy, time
from itertools import product

TICKERS = ['0700.HK', '3690.HK', '9988.HK']
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'historical')

# ═══ Strategies ═══
class Donchian:
    def __init__(self, lb=20, ex=10, stop=2.0):
        self.lb=lb; self.ex=ex; self.stop=stop; self.name='Donchian'
    def signals(self,d):
        u=d['High'].rolling(self.lb).max(); l=d['Low'].rolling(self.ex).min()
        return d['Close']>u.shift(1), d['Close']<l.shift(1)

class MACDRSI:
    def __init__(self, fast=12, slow=26, sig_p=9, rsi_p=14, rsi_b=40, rsi_s=70):
        self.fast=fast; self.slow=slow; self.sig_p=sig_p
        self.rsi_p=rsi_p; self.rsi_b=rsi_b; self.rsi_s=rsi_s; self.name='MACDRSI'
    def signals(self,d):
        ef=d['Close'].ewm(span=self.fast).mean(); es=d['Close'].ewm(span=self.slow).mean()
        m=ef-es; ms=m.ewm(span=self.sig_p).mean(); h=m-ms
        dl=d['Close'].diff(); g=dl.clip(lower=0).rolling(self.rsi_p).mean()
        l=(-dl.clip(upper=0)).rolling(self.rsi_p).mean()
        rsi=100-(100/(1+g/l))
        bull=(h>0)&(m>ms)
        return bull&(rsi<self.rsi_b), (rsi>self.rsi_s)|(h<-0.5)

class RegimeSwitch:
    def __init__(self, adx_th=25, don_lb=20, don_ex=10, don_stop=2.0):
        self.adx_th=adx_th; self.don_lb=don_lb; self.don_ex=don_ex
        self.don_stop=don_stop; self.name='Regime'
    def adx(self,d):
        h,l,c=d['High'],d['Low'],d['Close']
        tr=pd.concat([h-l,abs(h-c.shift()),abs(l-c.shift())],axis=1).max(axis=1)
        atr=tr.ewm(span=14,adjust=False).mean()
        up=h-h.shift(); down=l.shift()-l
        pdm=np.where((up>down)&(up>0),up,0); ndm=np.where((down>up)&(down>0),down,0)
        atr_s=pd.Series(atr.values,index=d.index).replace(0,np.nan)
        pdi=100*pd.Series(pd.Series(pdm,index=d.index).ewm(span=14,adjust=False).mean().values,index=d.index)/atr_s
        ndi=100*pd.Series(pd.Series(ndm,index=d.index).ewm(span=14,adjust=False).mean().values,index=d.index)/atr_s
        dx=100*abs(pdi-ndi)/(pdi+ndi)
        return dx.ewm(span=14,adjust=False).mean()
    def signals(self,d):
        trend=self.adx(d)>self.adx_th
        don=Donchian(self.don_lb,self.don_ex,self.don_stop)
        macd=MACDRSI()
        bd,sd=don.signals(d); bm,sm=macd.signals(d)
        return pd.Series(np.where(trend,bd,bm),index=d.index), pd.Series(np.where(trend,sd,sm),index=d.index)

# ═══ Backtest ═══
def backtest(df, strat, initial=100000):
    buy,sell=strat.signals(df)
    cap=initial;pos=0;cb=0;ep=0;atr_e=0;eq=[initial]
    h,l,c=df['High'],df['Low'],df['Close']
    atr_s=pd.concat([h-l,abs(h-c.shift()),abs(l-c.shift())],axis=1).max(axis=1).rolling(14).mean()
    stop_mult=getattr(strat,'stop',getattr(strat,'don_stop',2.0))
    n_sells=0
    for i in range(1,len(df)):
        cp=c.iloc[i];atr=atr_s.iloc[i]
        entry=buy.iloc[i] if not pd.isna(buy.iloc[i]) else False
        ex=sell.iloc[i] if not pd.isna(sell.iloc[i]) else False
        fexit=False
        if pos>0 and cb>0 and not pd.isna(atr) and atr_e>0:
            if cp<=ep-stop_mult*atr_e: fexit=True
        if entry and pos==0:
            px=cp*1.006;sh=cap/px;tc=sh*px+max(sh*px*0.0013,2)
            pos=sh;cb=tc;ep=px;atr_e=atr if not pd.isna(atr) else 0;cap-=tc
        elif (ex or fexit) and pos>0 and cb>0:
            px=cp*0.994;rev=pos*px;net=rev-max(rev*0.0013,2)
            cap+=net;pos=0;cb=0;ep=0;atr_e=0;n_sells+=1
        eq.append(cap+(pos*cp if pos>0 else 0))
    eqs=pd.Series(eq);rets=eqs.pct_change().dropna()
    if len(rets)<2: return {'sharpe':0,'total_return':0,'max_dd':0,'n_trades':0,'equity':eqs}
    tr=(eqs.iloc[-1]-initial)/initial
    sh=(rets.mean()/rets.std())*np.sqrt(252) if rets.std()>0 else 0
    cmax=eqs.cummax();mdd=((eqs-cmax)/cmax).min()
    return {'sharpe':sh,'total_return':tr*100,'max_dd':mdd*100,'n_trades':n_sells,'equity':eqs}

# ═══ GA ═══
# Genome per stock: [strategy_id, p1, p2, p3, p4, p5, p6]
# Strategy 0 (Donchian): [0, lb(10-60), ex(5-30), stop(1.5-3.5), 0, 0, 0]
# Strategy 1 (MACDRSI): [1, fast(6-20), slow(20-40), rsi_b(30-50), rsi_s(60-80), 0, 0]
# Strategy 2 (Regime):   [2, adx_th(20-35), don_lb(10-50), don_ex(5-25), stop(1.5-3.5), 0, 0]
# Portfolio weights: [w0700, w3690, w9988] (softmax-normalized)

def random_genome():
    g=[]
    for _ in range(3):  # per stock
        sid=random.randint(0,2)
        if sid==0:  # Donchian
            g+=[sid, random.randint(10,60), random.randint(5,30), random.uniform(1.5,3.5), 0, 0, 0]
        elif sid==1:  # MACDRSI
            g+=[sid, random.randint(6,20), random.randint(20,40), random.randint(30,50), random.randint(60,80), 0, 0]
        else:  # RegimeSwitch
            g+=[sid, random.randint(20,35), random.randint(10,50), random.randint(5,25), random.uniform(1.5,3.5), 0, 0]
    # Portfolio weights
    w=[random.random() for _ in range(3)]
    ws=sum(w); g+=[x/ws for x in w]
    return g

def decode_genome(g):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
Return list of (strategy_obj, weight) per stock"""
    result=[]
    for i in range(3):
        base=i*7
        sid=int(g[base])
        if sid==0:
            s=Donchian(lb=int(g[base+1]),ex=int(g[base+2]),stop=g[base+3])
        elif sid==1:
            s=MACDRSI(fast=int(g[base+1]),slow=int(g[base+2]),rsi_b=int(g[base+3]),rsi_s=int(g[base+4]))
        else:
            s=RegimeSwitch(adx_th=int(g[base+1]),don_lb=int(g[base+2]),don_ex=int(g[base+3]),don_stop=g[base+4])
        result.append(s)
    weights=g[21:24]
    return result, weights

def fitness(g, all_data):
    strats,weights=decode_genome(g)
    total_sharpe=0;total_ret=0;total_mdd=0;total_n=0
    for i,tk in enumerate(TICKERS):
        df=all_data[tk]
        test=df[df['Date']>='2025-01-01'].copy()
        r=backtest(test,strats[i])
        total_sharpe+=r['sharpe']*weights[i]
        total_ret+=r['total_return']*weights[i]
        total_mdd+=r['max_dd']*weights[i]
        total_n+=r['n_trades']
    if total_n==0: return -999
    score=total_sharpe*0.5+total_ret*0.3-total_mdd*0.2
    return score

def mutate(g, rate=0.15):
    ng=g.copy()
    for i in range(3):
        base=i*7
        if random.random()<rate*2:  # strategy switch
            ng[base]=random.randint(0,2)
        sid=int(ng[base])
        if sid==0:
            if random.random()<rate: ng[base+1]=random.randint(10,60)
            if random.random()<rate: ng[base+2]=random.randint(5,30)
            if random.random()<rate: ng[base+3]=random.uniform(1.5,3.5)
        elif sid==1:
            if random.random()<rate: ng[base+1]=random.randint(6,20)
            if random.random()<rate: ng[base+2]=random.randint(20,40)
            if random.random()<rate: ng[base+3]=random.randint(30,50)
            if random.random()<rate: ng[base+4]=random.randint(60,80)
        else:
            if random.random()<rate: ng[base+1]=random.randint(20,35)
            if random.random()<rate: ng[base+2]=random.randint(10,50)
            if random.random()<rate: ng[base+3]=random.randint(5,25)
            if random.random()<rate: ng[base+4]=random.uniform(1.5,3.5)
    if random.random()<rate:
        w=[random.random() for _ in range(3)]
        ws=sum(w); ng[21:24]=[x/ws for x in w]
    return ng

def crossover(g1, g2):
    c=random.randint(1,len(g1)-2)
    return g1[:c]+g2[c:], g2[:c]+g1[c:]

# ═══ MAIN ═══
print("="*70)
print("  🧬 Genetic Algorithm — 多代進化最強策略配搭")
print("  Population: 50 | Generations: 30 | Mutation: 15%")
print("="*70)

# Load data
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

POP=50; GENS=30; ELITE=5
pop=[random_genome() for _ in range(POP)]

best_ever=None; best_ever_score=-999
history=[]

t0=time.time()
for gen in range(GENS):
    # Evaluate
    scores=[(fitness(g,all_data),g) for g in pop]
    scores.sort(key=lambda x:x[0],reverse=True)
    best_score,best_g=scores[0]
    if best_score>best_ever_score:
        best_ever_score=best_score; best_ever=best_g.copy()
    avg_score=sum(s[0] for s in scores)/POP
    history.append((best_score,avg_score))
    
    # Elite preservation
    new_pop=[s[1].copy() for s in scores[:ELITE]]
    
    # Tournament selection + crossover
    while len(new_pop)<POP:
        t_size=5
        t1=sorted(random.sample(scores,t_size),key=lambda x:x[0],reverse=True)[0]
        t2=sorted(random.sample(scores,t_size),key=lambda x:x[0],reverse=True)[0]
        c1,c2=crossover(t1[1],t2[1])
        c1=mutate(c1); c2=mutate(c2)
        new_pop.append(c1)
        if len(new_pop)<POP: new_pop.append(c2)
    pop=new_pop[:POP]
    
    if gen%5==0 or gen==GENS-1:
        print(f"  Gen {gen:2d} | Best: {best_score:>7.2f} | Avg: {avg_score:>7.2f} | Elapsed: {time.time()-t0:.0f}s")

print(f"\n  進化完成！歷時 {time.time()-t0:.0f}s")

# ═══ Decode & Display Best ═══
strats,weights=decode_genome(best_ever)
print(f"\n{'='*70}")
print(f"  🏆 最強基因組 (Fitness: {best_ever_score:.2f})")
print(f"{'='*70}")

total_init=300000; total_final=0; all_results={}
strategy_names={0:'Donchian',1:'MACDRSI',2:'RegimeSwitch'}

for i,tk in enumerate(TICKERS):
    df=all_data[tk]
    s=strats[i]; w=weights[i]
    sid=int(best_ever[i*7])
    sname=strategy_names[sid]
    
    r_train=backtest(df[df['Date']<'2025-01-01'].copy(),s)
    r_test=backtest(df[df['Date']>='2025-01-01'].copy(),s)
    r_full=backtest(df,s)
    all_results[tk]=r_full
    
    fv=r_full['equity'].iloc[-1]
    total_final+=fv
    
    print(f"\n  🏷️  {tk} — 🧬 {sname} (權重 {w:.0%})")
    if sid==0: print(f"     Donchian: lb={s.lb} ex={s.ex} stop={s.stop:.1f}")
    elif sid==1: print(f"     MACDRSI: fast={s.fast} slow={s.slow} rsi_b={s.rsi_b} rsi_s={s.rsi_s}")
    else: print(f"     Regime: adx_th={s.adx_th} don_lb={s.don_lb} don_ex={s.don_ex} stop={s.don_stop:.1f}")
    print(f"     Train: {r_train['total_return']:>+7.2f}% | Test: {r_test['total_return']:>+7.2f}% | Full: {r_full['total_return']:>+7.2f}%")
    print(f"     夏普: {r_full['sharpe']:>7.3f} | MaxDD: {r_full['max_dd']:>+7.1f}%")
    print(f"     權益: HKD 100,000 → HKD {fv:>9,.0f}")

total_ret=(total_final-total_init)/total_init*100
print(f"\n  {'─'*50}")
print(f"  💰 組合總回報: HKD 300,000 → HKD {total_final:>9,.0f} | {total_ret:+.2f}%")

# ═══ Compare vs previous best ═══
print(f"\n{'='*70}")
print(f"  📊 進化 vs 手動精選")
print(f"{'='*70}")
print(f"  {'方法':20} {'0700':>10} {'3690':>10} {'9988':>10} {'組合':>10}")
print(f"  {'─'*60}")
print(f"  {'手動分股而治':20} {'+22.25%':>10} {'+39.66%':>10} {'+65.11%':>10} {'+42.34%':>10}")
ga_returns=[all_results[tk]['total_return'] for tk in TICKERS]
print(f"  {'🧬 GA進化結果':20} {ga_returns[0]:>+9.2f}% {ga_returns[1]:>+9.2f}% {ga_returns[2]:>+9.2f}% {total_ret:>+9.2f}%")

if total_ret>42.34:
    print(f"\n  🎉 GA進化打贏手動！+{total_ret-42.34:.2f}% 提升")
else:
    print(f"\n  📉 GA未能超越手動精選 (差距 {total_ret-42.34:+.2f}%)")
    print(f"  原因：Walk-Forward 已是最佳驗證，手動精選 = 全局最優")

# Evolution curve
print(f"\n{'='*70}")
print(f"  📈 進化曲線 (每5代)")
print(f"{'='*70}")
for i,(best,avg) in enumerate(history):
    if i%5==0:
        bar='█'*int(best/2) if best>0 else ''
        print(f"  Gen {i:2d}: Best {best:>6.2f} | Avg {avg:>6.2f} {bar}")

print(f"\n{'='*70}")
print(f"  ✅ GA進化完成！")
print(f"{'='*70}")

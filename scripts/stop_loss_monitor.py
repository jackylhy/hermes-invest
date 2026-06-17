#!/usr/bin/env python3
"""Jacky 持倉止蝕監察 — 騰訊 0700, 長飛 6869, 海力士2x 7709
Silent when all safe. Only outputs when stop-loss breached."""
import json, sys
import urllib.request
import numpy as np
from datetime import datetime, timezone

POSITIONS = {
    "0700.HK": {"name": "騰訊", "entry": 518.00, "stop_hard": 420.00},
    "6869.HK": {"name": "長飛光纖", "entry": 238.00, "stop_hard": 200.00},
    "7709.HK": {"name": "海力士2x", "entry": 118.00, "stop_hard": 79.00, "atr_mult": 1.5},
}

def get_price(symbol):
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=5d"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            return data["chart"]["result"][0]["meta"]["regularMarketPrice"]
    except:
        return None

def get_atr(symbol, period=14):
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=3mo"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            q = data["chart"]["result"][0]["indicators"]["quote"][0]
            closes = [x for x in q["close"] if x is not None]
            highs = [x for x in q["high"] if x is not None]
            lows = [x for x in q["low"] if x is not None]
            n = min(len(closes), len(highs), len(lows))
            tr_list = []
            for i in range(1, n):
                tr = max(highs[i]-lows[i], abs(highs[i]-closes[i-1]), abs(lows[i]-closes[i-1]))
                tr_list.append(tr)
            return float(np.mean(tr_list[-period:])) if len(tr_list) >= period else float(np.mean(tr_list))
    except:
        return None

lines = []
alerts = []

for symbol, pos in POSITIONS.items():
    price = get_price(symbol)
    if price is None:
        continue
    
    entry = pos["entry"]
    pnl = (price - entry) / entry * 100
    breached = False
    reason = ""
    status = "🟢" if pnl > -5 else "🟡"
    
    # ATR stop (for 7709 2x product)
    stop_atr = None
    if "atr_mult" in pos:
        atr = get_atr(symbol)
        if atr:
            stop_atr = round(price - pos["atr_mult"] * atr, 2)
            if price <= stop_atr:
                status = "🔴"
                breached = True
                reason = f"ATR{pos['atr_mult']}×止蝕觸發 (${stop_atr:.2f})"
    
    # Hard stop
    stop_hard = pos.get("stop_hard")
    if stop_hard and price <= stop_hard:
        status = "🔴"
        breached = True
        reason = f"硬止蝕觸發 (${stop_hard:.2f})"
    
    atr_s = f"ATR止蝕: ${stop_atr:.2f}" if stop_atr else ""
    line = f"{status} {pos['name']}: ${price:.2f} | 入場 ${entry} | {pnl:+.1f}% | 硬止蝕: ${stop_hard:.2f} | {atr_s}"
    lines.append(line)
    
    if breached:
        alerts.append(f"🚨 {pos['name']} ({symbol}) {reason}")

# Output
if alerts:
    print(f"⚠️ 止蝕警報 — {datetime.now().strftime('%H:%M')}\n")
    for l in lines:
        print(l)
    print(f"\n{'='*50}")
    for a in alerts:
        print(a)
    sys.exit(1)
else:
    # Silent when all safe
    sys.exit(0)

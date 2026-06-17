#!/usr/bin/env python3
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Live Signal Monitor — 定時檢查 + Telegram 推送
- 連接 Futu OpenD 攞實時數據
- 檢測 GA 最強策略信號
- BUY/SELL 時發 Telegram 通知
- 冷卻期防止重複警報
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from strategies.live_signals import LiveSignalGenerator, SignalResult

TICKERS = ['0700.HK', '3690.HK', '9988.HK']
STATE_FILE = os.path.expanduser("~/.hermes/signal_state.json")
COOLDOWN_HOURS = 4  # 同一信號冷卻期


def load_state() -> dict:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
載入上次信號狀態"""
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {"last_alert": {}, "last_signal": {}}


def save_state(state: dict):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
儲存信號狀態"""
    Path(os.path.dirname(STATE_FILE)).mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=2, default=str)


def format_telegram_message(signal: SignalResult, is_alert: bool = True) -> str:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
格式化 Telegram 通知訊息"""
    emoji = "🚨" if is_alert else "📊"
    name_map = {"0700.HK": "騰訊", "3690.HK": "美團", "9988.HK": "阿里"}
    name = name_map.get(signal.ticker, signal.ticker)
    
    signal_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "⚪"}
    se = signal_emoji.get(signal.signal, "⚪")
    
    msg = f"{emoji} **{se} {name} ({signal.ticker})**\n\n"
    msg += f"*信號:* {signal.signal}\n"
    msg += f"*策略:* {signal.strategy}\n"
    msg += f"*現價:* HKD {signal.current_price:.2f}\n"
    msg += f"*信心:* {signal.confidence:.0%}\n"
    msg += f"*時間:* {signal.timestamp.strftime('%Y-%m-%d %H:%M')}\n\n"
    msg += f"_{signal.reason}_"
    
    return msg


def should_alert(ticker: str, new_signal: str, state: dict) -> bool:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
判斷是否需要發警報（避重複）"""
    last = state["last_signal"].get(ticker)
    last_alert_time = state["last_alert"].get(ticker)
    
    # 唔係 BUY/SELL 就唔發警報
    if new_signal not in ("BUY", "SELL"):
        state["last_signal"][ticker] = "HOLD"
        return False
    
    # 同上一次一樣就唔重複
    if last == new_signal:
        return False
    
    # 冷卻期檢查
    if last_alert_time:
        last_time = datetime.fromisoformat(last_alert_time)
        if datetime.now() - last_time < timedelta(hours=COOLDOWN_HOURS):
            return False
    
    # 更新狀態
    state["last_signal"][ticker] = new_signal
    state["last_alert"][ticker] = datetime.now().isoformat()
    return True


def run_scan(use_futu: bool = False) -> list:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
執行一次完整掃描"""
    gen = LiveSignalGenerator()
    results = []
    
    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                           'data', 'historical')
    
    for ticker in TICKERS:
        # 優先嘗試 load 歷史數據
        loaded = False
        pq = os.path.join(DATA_DIR, f"{ticker.replace('.','_')}.parquet")
        if os.path.exists(pq):
            import pandas as pd
            df = pd.read_parquet(pq)
            gen.load_historical(ticker, df)
            loaded = True
        
        if use_futu and not loaded:
            # TODO: 接 Futu 實時數據
            pass
        
        if loaded:
            signal = gen.check_signal(ticker)
            results.append(signal)
            print(f"  {signal.ticker}: {signal.signal} @ HKD {signal.current_price:.2f} ({signal.strategy})")
        else:
            print(f"  {ticker}: ⚠️ 無數據")
    
    return results


def main():
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
主循環 — 畀 cron job 或手動執行"""
    print(f"\n{'='*60}")
    print(f"  📡 Live Signal Monitor — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")
    
    state = load_state()
    results = run_scan(use_futu=False)
    
    alerts = []
    for signal in results:
        if should_alert(signal.ticker, signal.signal, state):
            alerts.append(signal)
    
    save_state(state)
    
    if alerts:
        print(f"\n  🚨 {len(alerts)} 個新警報！")
        for alert in alerts:
            msg = format_telegram_message(alert, is_alert=True)
            print(msg)
            # Telegram 推送 — 畀 cron job 用
            print("TELEGRAM_ALERT:" + json.dumps({
                "ticker": alert.ticker,
                "signal": alert.signal,
                "price": alert.current_price,
                "strategy": alert.strategy,
                "confidence": alert.confidence,
                "reason": alert.reason
            }, ensure_ascii=False))
    else:
        print(f"\n  ✅ 無新警報")
    
    # 每日總結（開市時段）
    print(f"\n  📊 當前持倉建議:")
    for signal in results:
        w = "⚪ HOLD"
        if signal.signal == "BUY": w = "🟢 BUY "
        elif signal.signal == "SELL": w = "🔴 SELL"
        print(f"    {signal.ticker:10} {w:10} HKD {signal.current_price:>8.2f} | {signal.strategy}")
    
    print(f"\n{'='*60}\n")
    return alerts


if __name__ == "__main__":
    main()

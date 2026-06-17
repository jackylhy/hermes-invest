"""
Live Signal Generator — 整合 GA 最強策略 + Futu 實時數據
支援三隻港股: 0700.HK (騰訊), 3690.HK (美團), 9988.HK (阿里)

策略配搭：
  0700 → Donchian(lb=45, ex=10, atr_stop=2.0)
  3690 → RegimeSwitch(ADX=35, don_lb=19, don_ex=22, atr_stop=1.7)
  9988 → Donchian(lb=39, ex=11, atr_stop=2.8)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
from config.ga_strategy_params import GA_GENOME, RISK

# 盡量唔使 Futu SDK 都可以測試
try:
    from futu import OpenQuoteContext, SubType, KLType
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False


@dataclass
class SignalResult:
    ticker: str
    timestamp: datetime
    signal: str          # "BUY", "SELL", "HOLD"
    strategy: str        # "Donchian" / "RegimeSwitch"
    reason: str
    confidence: float    # 0-1
    current_price: float
    params_used: dict


# ═══ 策略引擎 ═══

class DonchianEngine:
    """Donchian Channel 突破策略"""
    
    def __init__(self, lookback: int, exit_period: int, atr_stop: float):
        self.lookback = lookback
        self.exit_period = exit_period
        self.atr_stop = atr_stop
    
    def compute(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """回傳 (entry, exit, atr_stop_level)"""
        h, l, c = df['high'], df['low'], df['close']
        
        # Donchian Channels
        upper = h.rolling(self.lookback).max().shift(1)
        lower = l.rolling(self.exit_period).min().shift(1)
        
        # Entry: 突破上軌
        entry = c > upper
        
        # Exit: 跌破下軌
        exit_signal = c < lower
        
        # ATR for stop
        tr = pd.concat([
            h - l,
            (h - c.shift()).abs(),
            (l - c.shift()).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        stop_level = c - self.atr_stop * atr  # trailing stop level
        
        return entry, exit_signal, stop_level


class RegimeSwitchEngine:
    """市況判斷 + 策略切換"""
    
    def __init__(self, adx_threshold: int, don_lb: int, don_ex: int, atr_stop: float):
        self.adx_threshold = adx_threshold
        self.don = DonchianEngine(don_lb, don_ex, atr_stop)
    
    def _compute_adx(self, df: pd.DataFrame) -> pd.Series:
        """計算 ADX"""
        h, l, c = df['high'], df['low'], df['close']
        n = 14
        
        tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.ewm(span=n, adjust=False).mean()
        
        up = h.diff()
        down = -l.diff()
        pdm = pd.Series(np.where((up > down) & (up > 0), up, 0), index=df.index)
        ndm = pd.Series(np.where((down > up) & (down > 0), down, 0), index=df.index)
        
        atr_s = atr.replace(0, np.nan)
        pdi = 100 * pdm.ewm(span=n, adjust=False).mean() / atr_s
        ndi = 100 * ndm.ewm(span=n, adjust=False).mean() / atr_s
        
        dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
        adx = dx.ewm(span=n, adjust=False).mean()
        return adx
    
    def compute(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """回傳 (entry, exit, stop_level)"""
        adx = self._compute_adx(df)
        trend = adx > self.adx_threshold
        
        entry_don, exit_don, stop_don = self.don.compute(df)
        
        # MACDRSI fallback for non-trending
        def macdrsi_signals(d):
            ef = d['close'].ewm(span=12, adjust=False).mean()
            es = d['close'].ewm(span=26, adjust=False).mean()
            m = ef - es
            ms = m.ewm(span=9, adjust=False).mean()
            bull = m > ms
            
            delta = d['close'].diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            rsi = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
            
            return bull & (rsi < 40), rsi > 70
        
        entry_macd, exit_macd = macdrsi_signals(df)
        
        # 趨勢市用 Donchian，震盪市用 MACDRSI
        entry = pd.Series(np.where(trend, entry_don, entry_macd), index=df.index)
        exit_s = pd.Series(np.where(trend, exit_don, exit_macd), index=df.index)
        
        return entry, exit_s, stop_don


# ═══ 信號產生器 ═══

class LiveSignalGenerator:
    """即時交易信號產生器"""
    
    def __init__(self):
        self.strategies = {}
        self._init_strategies()
        self.history: Dict[str, pd.DataFrame] = {}
        self.last_signal: Dict[str, SignalResult] = {}
    
    def _init_strategies(self):
        """從 GA 參數初始化各股策略"""
        for ticker, config in GA_GENOME.items():
            params = config["params"]
            if config["strategy"] == "Donchian":
                self.strategies[ticker] = DonchianEngine(
                    lookback=params.lookback,
                    exit_period=params.exit,
                    atr_stop=params.atr_stop
                )
            elif config["strategy"] == "RegimeSwitch":
                self.strategies[ticker] = RegimeSwitchEngine(
                    adx_threshold=params.adx_threshold,
                    don_lb=params.don_lookback,
                    don_ex=params.don_exit,
                    atr_stop=params.atr_stop
                )
    
    def load_historical(self, ticker: str, df: pd.DataFrame):
        """載入歷史數據（回測用）"""
        # Standardize column names
        cols = {c.lower(): c for c in df.columns}
        for col, wanted in [('close', 'close'), ('open', 'open'), 
                           ('high', 'high'), ('low', 'low')]:
            if col in cols and wanted not in df.columns:
                df[wanted] = df[cols[col]]
        self.history[ticker] = df
    
    def load_from_futu(self, ticker: str, connector, days: int = 100) -> bool:
        """從 Futu OpenD 拉取歷史 K 線"""
        if not FUTU_AVAILABLE:
            return False
        
        try:
            ret, data, _ = connector.quote_ctx.request_history_kline(
                code=ticker.replace('.HK', '').replace('HK.', ''),
                start=datetime.now() - timedelta(days=days),
                end=datetime.now(),
                ktype=KLType.K_DAY,
                max_count=days + 10
            )
            if ret != 0:
                return False
            
            df = pd.DataFrame({
                'close': data['close'].values,
                'open': data['open'].values,
                'high': data['high'].values,
                'low': data['low'].values,
                'volume': data['volume'].values,
                'date': pd.to_datetime(data['time_key'].values)
            })
            self.history[ticker] = df.sort_values('date').reset_index(drop=True)
            return True
        except Exception:
            return False
    
    def check_signal(self, ticker: str) -> SignalResult:
        """檢查即時交易信號"""
        if ticker not in self.strategies:
            return SignalResult(ticker, datetime.now(), "HOLD", "N/A", 
                              f"無策略配置: {ticker}", 0, 0, {})
        
        if ticker not in self.history or self.history[ticker].empty:
            return SignalResult(ticker, datetime.now(), "HOLD", "N/A",
                              f"無歷史數據: {ticker}", 0, 0, {})
        
        strat = self.strategies[ticker]
        df = self.history[ticker]
        entry, exit_sig, stop_level = strat.compute(df)
        
        # 最新信號
        latest_entry = entry.iloc[-1] if not pd.isna(entry.iloc[-1]) else False
        latest_exit = exit_sig.iloc[-1] if not pd.isna(exit_sig.iloc[-1]) else False
        prev_entry = entry.iloc[-2] if len(entry) > 1 and not pd.isna(entry.iloc[-2]) else False
        current_price = float(df['close'].iloc[-1])
        
        config = GA_GENOME[ticker]
        params = config["params"]
        
        # 判斷信號
        if latest_entry and not prev_entry:
            # 新買入信號出現！
            signal = "BUY"
            confidence = self._calc_confidence(ticker, df)
            reason = self._build_reason(ticker, "entry")
            
        elif latest_exit:
            signal = "SELL"
            confidence = 0.8
            reason = self._build_reason(ticker, "exit")
            
        else:
            signal = "HOLD"
            confidence = 0.5
            reason = f"無觸發信號 | 現價: HKD {current_price:.2f}"
        
        params_dict = config["strategy"]
        result = SignalResult(
            ticker=ticker,
            timestamp=datetime.now(),
            signal=signal,
            strategy=config["strategy"],
            reason=reason,
            confidence=confidence,
            current_price=current_price,
            params_used={
                "strategy": config["strategy"],
                "weight": config["weight"],
            }
        )
        
        return result
    
    def get_stop_level(self, ticker: str) -> Optional[float]:
        """Get the current trailing stop level for a stock (ATR-based)"""
        if ticker not in self.strategies or ticker not in self.history:
            return None
        strat = self.strategies[ticker]
        df = self.history[ticker]
        if len(df) < 20:
            return None
        _, _, stop_level = strat.compute(df)
        last_stop = stop_level.iloc[-1]
        if pd.isna(last_stop):
            return None
        return float(last_stop)

    def _calc_confidence(self, ticker: str, df: pd.DataFrame) -> float:
        """計算信號可信度 (0-1)"""
        config = GA_GENOME[ticker]
        results = config["results"]
        
        # 基於 train/test gap — gap 細 = 可信
        gap = abs(results["train"] - results["test"])
        gap_score = max(0, 1 - gap / 50)  # gap < 50% → score > 0
        
        # 基於夏普比率
        sharpe_score = min(1.0, max(0, results["sharpe"] / 2.0))
        
        # 近期波動率
        returns = df['close'].pct_change().dropna().tail(20)
        vol = returns.std() * np.sqrt(252) if len(returns) > 0 else 0.5
        vol_score = max(0, 1 - vol)  # 低波動 = 高信心
        
        return round(0.4 * gap_score + 0.4 * sharpe_score + 0.2 * vol_score, 2)
    
    def _build_reason(self, ticker: str, direction: str) -> str:
        """建立信號原因說明"""
        config = GA_GENOME[ticker]
        from config.stocks_config import NAME_MAP
        name = NAME_MAP.get(ticker, ticker)
        
        if config["strategy"] == "Donchian":
            p = config["params"]
            detail = f"突破 Donchian({p.lookback}/{p.exit})，ATR止損 {p.atr_stop}×"
        else:
            p = config["params"]
            detail = f"Regime(ADX>{p.adx_threshold})→Donchian({p.don_lookback}/{p.don_exit})"
        
        arrow = "🟢 買入" if direction == "entry" else "🔴 賣出"
        return f"{name}({ticker}) {arrow}: {detail}"


# ═══ 快速測試 ═══
if __name__ == "__main__":
    # 用歷史數據測試信號產生器
    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'historical')
    
    gen = LiveSignalGenerator()
    
    for ticker in ['0700.HK', '3690.HK', '9988.HK']:
        pq = os.path.join(DATA_DIR, f"{ticker.replace('.','_')}.parquet")
        if not os.path.exists(pq):
            print(f"❌ {ticker}: 無歷史數據")
            continue
        
        df = pd.read_parquet(pq)
        gen.load_historical(ticker, df)
        
        signal = gen.check_signal(ticker)
        print(f"\n{'='*60}")
        print(f"  {signal.ticker} | {signal.signal} | 信心: {signal.confidence:.0%}")
        print(f"  策略: {signal.strategy} | 現價: HKD {signal.current_price:.2f}")
        print(f"  原因: {signal.reason}")

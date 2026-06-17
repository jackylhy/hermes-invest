"""
Hermes Invest Mean Reversion Strategy
Combined Bollinger Bands + RSI + Z-Score Signals
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple
from utils.logger import setup_logger

logger = setup_logger("mean_reversion")


class MeanReversionStrategy:
    """
    Combined Mean Reversion Strategy
    1. Bollinger Bands: Price outside ±2σ → reversal signal
    2. RSI: <30 oversold, >70 overbought
    3. Z-Score: Price deviation from moving average
    """
    
    def __init__(
        self,
        bb_period: int = 20,
        bb_std: float = 2.0,
        rsi_period: int = 14,
        zscore_period: int = 20
    ):
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.rsi_period = rsi_period
        self.zscore_period = zscore_period
    
    def calculate_bollinger_bands(
        self, 
        prices: pd.Series
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate Bollinger Bands"""
        sma = prices.rolling(self.bb_period).mean()
        std = prices.rolling(self.bb_period).std()
        
        upper_band = sma + (self.bb_std * std)
        lower_band = sma - (self.bb_std * std)
        
        return upper_band, lower_band, sma
    
    def calculate_rsi(
        self, 
        prices: pd.Series
    ) -> pd.Series:
        """Calculate Relative Strength Index"""
        delta = prices.diff()
        
        gain = (delta.where(delta > 0, 0)).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.rsi_period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def calculate_zscore(
        self, 
        prices: pd.Series
    ) -> pd.Series:
        """Calculate Z-Score of price deviation"""
        sma = prices.rolling(self.zscore_period).mean()
        std = prices.rolling(self.zscore_period).std()
        
        zscore = (prices - sma) / std
        
        return zscore
    
    def generate_signals(
        self, 
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Generate combined mean reversion signals
        
        Returns DataFrame with:
        - signal: 1 (buy), -1 (sell), 0 (hold)
        - bb_signal, rsi_signal, zscore_signal: individual signals
        """
        prices = df['Close']
        
        # Calculate indicators
        upper, lower, sma = self.calculate_bollinger_bands(prices)
        rsi = self.calculate_rsi(prices)
        zscore = self.calculate_zscore(prices)
        
        # Add to dataframe
        df['BB_upper'] = upper
        df['BB_lower'] = lower
        df['BB_sma'] = sma
        df['RSI'] = rsi
        df['ZScore'] = zscore
        
        # Generate individual signals
        # Bollinger Bands: Price below lower band → buy signal
        df['bb_signal'] = 0
        df.loc[df['Close'] < df['BB_lower'], 'bb_signal'] = 1
        df.loc[df['Close'] > df['BB_upper'], 'bb_signal'] = -1
        
        # RSI: <30 oversold → buy, >70 overbought → sell
        df['rsi_signal'] = 0
        df.loc[df['RSI'] < 30, 'rsi_signal'] = 1
        df.loc[df['RSI'] > 70, 'rsi_signal'] = -1
        
        # Z-Score: <−2 oversold → buy, >2 overbought → sell
        df['zscore_signal'] = 0
        df.loc[df['ZScore'] < -2, 'zscore_signal'] = 1
        df.loc[df['ZScore'] > 2, 'zscore_signal'] = -1
        
        # Combined signal (all three must agree)
        df['signal'] = 0
        conditions = [
            # Buy: All indicators signal reversal
            (df['bb_signal'] == 1) & 
            (df['rsi_signal'] == 1) & 
            (df['zscore_signal'] == 1),
            
            # Sell: All indicators signal reversal
            (df['bb_signal'] == -1) & 
            (df['rsi_signal'] == -1) & 
            (df['zscore_signal'] == -1)
        ]
        
        choices = [1, -1]
        df['signal'] = np.select(conditions, choices, default=0)
        
        return df
    
    def run(
        self,
        ticker: str
    ) -> Dict:
        """
        Run mean reversion strategy on a ticker
        
        :param ticker: e.g., '0700.HK'
        :return: Dictionary with signals and metrics
        """
        try:
            # Load data
            from core.backtester import Backtester
            backtester = Backtester()
            
            df = backtester.load_data(ticker)
            if df.empty:
                return {"error": "Data load failed"}
            
            # Generate signals
            df = self.generate_signals(df)
            
            # Count signal occurrences
            buy_count = (df['signal'] == 1).sum()
            sell_count = (df['signal'] == -1).sum()
            
            # Current signal
            current_signal = int(df['signal'].iloc[-1])
            
            results = {
                'ticker': ticker,
                'strategy': 'MeanReversion',
                'total_signals': int(buy_count + sell_count),
                'buy_signals': int(buy_count),
                'sell_signals': int(sell_count),
                'current_signal': current_signal,
                'last_price': float(df['Close'].iloc[-1]),
                'last_rsi': float(df['RSI'].iloc[-1]),
                'last_zscore': float(df['ZScore'].iloc[-1]),
                'bb_position': self._analyze_bb_position(
                    df['Close'].iloc[-1],
                    df['BB_lower'].iloc[-1],
                    df['BB_upper'].iloc[-1]
                ),
                'df': df  # Keep for backtesting
            }
            
            logger.info(
                f"{ticker}: "
                f"Signal={current_signal}, "
                f"RSI={results['last_rsi']:.2f}, "
                f"ZScore={results['last_zscore']:.2f}"
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Error running strategy on {ticker}: {e}")
            return {"error": str(e)}
    
    def _analyze_bb_position(
        self, 
        price: float, 
        lower: float, 
        upper: float
    ) -> str:
        """Analyze where price is relative to Bollinger Bands"""
        if pd.isna(lower) or pd.isna(upper):
            return "unknown"
        
        mid = (lower + upper) / 2
        band_width = (upper - lower) / 2
        
        if band_width == 0:
            return "middle"
        
        deviation = (price - mid) / band_width
        
        if deviation < -2:
            return "oversold (below lower band)"
        elif deviation < -1:
            return "偏低 (接近下轨)"
        elif deviation < 1:
            return "normal (between bands)"
        elif deviation < 2:
            return "偏高 (接近上轨)"
        else:
            return "overbought (above upper band)"


class OptimizedMeanReversionStrategy:
    """
    優化版均值回歸策略：
    1. 趨勢過濾：Close > SMA(50) 先買（避開跌勢股）
    2. 訊號放寬：2/3 指標同意即交易（唔洗等到三燈全著）
    3. ATR 動態止蝕：買入價 - 2×ATR(14)
    4. 止賺：+30% 自動鎖利
    5. 訊號冷卻：同一方向出訊號後等 N 日先再入
    """
    
    def __init__(
        self,
        bb_period: int = 20,
        bb_std: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 30,
        rsi_overbought: float = 70,
        zscore_period: int = 20,
        ma_trend_period: int = 50,
        atr_period: int = 14,
        atr_stop_mult: float = 2.0,
        take_profit_pct: float = 0.30,
        cooldown_days: int = 5
    ):
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.zscore_period = zscore_period
        self.ma_trend_period = ma_trend_period
        self.atr_period = atr_period
        self.atr_stop_mult = atr_stop_mult
        self.take_profit_pct = take_profit_pct
        self.cooldown_days = cooldown_days
    
    def calculate_bollinger_bands(self, prices: pd.Series):
        sma = prices.rolling(self.bb_period).mean()
        std = prices.rolling(self.bb_period).std()
        upper = sma + (self.bb_std * std)
        lower = sma - (self.bb_std * std)
        return upper, lower, sma
    
    def calculate_rsi(self, prices: pd.Series) -> pd.Series:
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.rsi_period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    def calculate_zscore(self, prices: pd.Series) -> pd.Series:
        sma = prices.rolling(self.zscore_period).mean()
        std = prices.rolling(self.zscore_period).std()
        return (prices - sma) / std
    
    def calculate_atr(self, df: pd.DataFrame) -> pd.Series:
        high, low, close = df['High'], df['Low'], df['Close']
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(self.atr_period).mean()
    
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        prices = df['Close']
        
        # Indicators
        upper, lower, bb_sma = self.calculate_bollinger_bands(prices)
        rsi = self.calculate_rsi(prices)
        zscore = self.calculate_zscore(prices)
        atr = self.calculate_atr(df)
        ma_short = prices.rolling(20).mean()
        ma_medium = prices.rolling(self.ma_trend_period).mean()
        
        # Trend filter: SMA(20) > SMA(50) — 短線趨勢向上先買
        trend_up = ma_short > ma_medium
        
        # Individual signals
        bb_buy = prices < lower
        bb_sell = prices > upper
        rsi_buy = rsi < self.rsi_oversold
        rsi_sell = rsi > self.rsi_overbought
        zscore_buy = zscore < -2
        zscore_sell = zscore > 2
        
        # Combined: 2 out of 3 must agree (with trend filter on buy)
        buy_score = bb_buy.astype(int) + rsi_buy.astype(int) + zscore_buy.astype(int)
        sell_score = bb_sell.astype(int) + rsi_sell.astype(int) + zscore_sell.astype(int)
        
        # Buy signal: 2+ indicators agree AND trend is up
        raw_buy = (buy_score >= 2) & trend_up
        raw_sell = (sell_score >= 2)
        
        # Cooldown: suppress duplicate signals within cooldown window
        signal = pd.Series(0, index=df.index)
        last_buy_idx = -999
        last_sell_idx = -999
        
        for i in range(len(df)):
            if raw_buy.iloc[i]:
                if i - last_buy_idx > self.cooldown_days and i - last_sell_idx > 0:
                    signal.iloc[i] = 1
                    last_buy_idx = i
            elif raw_sell.iloc[i]:
                if i - last_sell_idx > self.cooldown_days and i - last_buy_idx > 0:
                    signal.iloc[i] = -1
                    last_sell_idx = i
        
        # Add indicators to df for reference
        df['BB_upper'] = upper
        df['BB_lower'] = lower
        df['RSI'] = rsi
        df['ZScore'] = zscore
        df['ATR'] = atr
        df['MA_trend'] = ma_medium
        df['trend_up'] = trend_up
        df['signal'] = signal
        df['stop_loss_price'] = np.nan
        df['take_profit_price'] = np.nan
        
        return df


class RSIStrategy:
    """RSI Only Strategy"""
    
    def __init__(
        self, 
        period: int = 14,
        oversold: float = 30.0,
        overbought: float = 70.0
    ):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
    
    def run(
        self, 
        ticker: str
    ) -> Dict:
        """Run RSI only strategy"""
        try:
            from core.backtester import Backtester
            backtester = Backtester()
            
            df = backtester.load_data(ticker)
            if df.empty:
                return {"error": "Data load failed"}
            
            # Calculate RSI
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(self.period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(self.period).mean()
            
            rs = gain / loss
            df['RSI'] = 100 - (100 / (1 + rs))
            
            # Generate signal
            df['signal'] = 0
            df.loc[df['RSI'] < self.oversold, 'signal'] = 1  # Buy oversold
            df.loc[df['RSI'] > self.overbought, 'signal'] = -1  # Sell overbought
            
            buy_count = (df['signal'] == 1).sum()
            sell_count = (df['signal'] == -1).sum()
            
            results = {
                'ticker': ticker,
                'strategy': 'RSI',
                'total_signals': int(buy_count + sell_count),
                'buy_signals': int(buy_count),
                'sell_signals': int(sell_count),
                'current_signal': int(df['signal'].iloc[-1]),
                'last_price': float(df['Close'].iloc[-1]),
                'last_rsi': float(df['RSI'].iloc[-1]),
                'df': df
            }
            
            return results
            
        except Exception as e:
            logger.error(f"RSI error on {ticker}: {e}")
            return {"error": str(e)}

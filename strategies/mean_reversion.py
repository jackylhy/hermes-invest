"""Strategy implementation module"""
from typing import Optional, Dict, List
import pandas as pd
import numpy as np


class MeanReversionStrategy:
    """
    Mean Reversion Strategy for Hong Kong stocks
    
    Features:
    - Bollinger Bands signal detection
    - RSI overbought/oversold zones
    - Z-score normalization for signal scoring
    
    Strategy Weights:
    - Fundamentals: 60%
    - Technicals: 20%
    - Sentiment: 20%
    """
    
    def __init__(
        self,
        bb_period: int = 20,
        bb_std_dev: float = 2.0,
        rsi_period: int = 14,
        zscore_period: int = 30
    ):
        self.bb_period = bb_period
        self.bb_std_dev = bb_std_dev
        self.rsi_period = rsi_period
        self.zscore_period = zscore_period
        
    def calculate_bollinger_bands(self, prices: pd.Series) -> Dict[str, pd.Series]:
        """Calculate Bollinger Bands"""
        rolling_mean = prices.rolling(window=self.bb_period).mean()
        rolling_std = prices.rolling(window=self.bb_period).std()
        
        upper_band = rolling_mean + (self.bb_std_dev * rolling_std)
        lower_band = rolling_mean - (self.bb_std_dev * rolling_std)
        
        return {
            'upper': upper_band,
            'middle': rolling_mean,
            'lower': lower_band
        }
    
    def calculate_rsi(self, prices: pd.Series) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def calculate_zscore(self, prices: pd.Series) -> pd.Series:
        """Calculate Z-score for signal scoring"""
        rolling_mean = prices.rolling(window=self.zscore_period).mean()
        rolling_std = prices.rolling(window=self.zscore_period).std()
        
        zscore = (prices - rolling_mean) / rolling_std
        return zscore
    
    def generate_signal(self, data: pd.DataFrame) -> Dict:
        """
        Generate trading signal based on mean reversion strategy
        
        :param data: DataFrame with 'Close' price column
        :return: Signal dictionary with score and recommendations
        """
        if 'Close' not in data.columns:
            raise ValueError("DataFrame must contain 'Close' column")
        
        prices = data['Close']
        
        # Calculate indicators
        bbands = self.calculate_bollinger_bands(prices)
        rsi = self.calculate_rsi(prices)
        zscore = self.calculate_zscore(prices)
        
        # Generate signal score (0-100)
        signal_score = self._calculate_signal_score(prices, bbands, rsi, zscore)
        
        # Determine signal direction
        if signal_score > 70:
            signal = "BUY"
            confidence = (signal_score - 70) / 30
        elif signal_score < 30:
            signal = "SELL"
            confidence = (30 - signal_score) / 30
        else:
            signal = "HOLD"
            confidence = (signal_score - 30) / 40
        
        return {
            'signal': signal,
            'score': signal_score,
            'confidence': confidence,
            'bb_position': self._get_bb_position(prices.iloc[-1], bbands),
            'rsi': rsi.iloc[-1] if not rsi.empty else None,
            'zscore': zscore.iloc[-1] if not zscore.empty else None
        }
    
    def _calculate_signal_score(self, prices: pd.Series, bbands: Dict, 
                                rsi: pd.Series, zscore: pd.Series) -> float:
        """Calculate composite signal score (0-100)"""
        if prices.empty or rsi.empty or zscore.empty:
            return 50.0
        
        latest_price = prices.iloc[-1]
        
        # Bollinger Band position score (0-40 points)
        bb_position = self._get_bb_position(latest_price, bbands)
        
        # RSI score (0-30 points)
        rsi_val = rsi.iloc[-1]
        if pd.isna(rsi_val):
            rsi_score = 50
        else:
            rsi_score = min(100, max(0, 100 - abs(rsi_val - 50) * 2))
        
        # Z-score score (0-30 points)
        zscore_val = zscore.iloc[-1]
        if pd.isna(zscore_val):
            zscore_score = 50
        else:
            zscore_score = min(100, max(0, 100 - abs(zscore_val) * 20))
        
        # Weighted average
        score = bb_position * 0.4 + rsi_score * 0.3 + zscore_score * 0.3
        
        return min(100, max(0, score))
    
    def _get_bb_position(self, price: float, bbands: Dict) -> float:
        """Get position within Bollinger Bands (0-100%)"""
        if pd.isna(price):
            return 50.0
        
        upper = bbands['upper'].iloc[-1] if not bbands['upper'].empty else price
        middle = bbands['middle'].iloc[-1] if not bbands['middle'].empty else price
        lower = bbands['lower'].iloc[-1] if not bbands['lower'].empty else price
        
        if upper == lower:
            return 50.0
        
        position = ((price - lower) / (upper - lower)) * 100
        return min(100, max(0, position))


# Standalone signal function for easy import
def generate_mean_reversion_signal(data: pd.DataFrame) -> Dict:
    """Convenience function for signal generation"""
    strategy = MeanReversionStrategy()
    return strategy.generate_signal(data)

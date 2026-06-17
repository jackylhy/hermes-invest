"""
[DEPRECATED] Sentiment scoring module.

This module is deprecated. Use `analysis/sentiment.py:SentimentAnalyzer` instead,
which provides a more complete 60/20/20 weighted analysis pipeline (fundamental,
technical, sentiment) with integrated API calls via HermesHttpClient.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime

# sentiment scoring weights (default 60/20/20)
FUNDAMENTAL_WEIGHT = 0.60
TECHNICAL_WEIGHT = 0.20
SENTIMENT_WEIGHT = 0.20


class SentimentScorer:
    """
    sentiment scoring system for Hong Kong stocks
    
    Strategy Weights (default):
    - Fundamentals: 60%
    - Technicals: 20%
    - sentiment: 20%
    
    sentiment Sources:
    - Futu community sentiment (real-time)
    - News sentiment analysis
    - Social media sentiment (Twitter/X)
    """
    
    def __init__(
        self,
        fundamental_weight: float = FUNDAMENTAL_WEIGHT,
        technical_weight: float = TECHNICAL_WEIGHT,
        sentiment_weight: float = SENTIMENT_WEIGHT,
    ):
        self.fundamental_weight = fundamental_weight
        self.technical_weight = technical_weight
        self.sentiment_weight = sentiment_weight
        
    def calculate_fundamental_score(self, fundamentals: Dict) -> float:
        """
        Calculate fundamental score (0-100)
        
        Metrics considered:
        - PE ratio (lower is better for value stocks)
        - ROE (higher is better)
        - EPS growth (positive growth is better)
        - Debt-to-Equity ratio (lower is better)
        """
        score = 50.0
        
        # PE ratio scoring (assuming Hong Kong market average PE ~12)
        pe_ratio = fundamentals.get('pe_ratio', 12)
        if pd.notna(pe_ratio):
            if pe_ratio < 10:
                score += 20
            elif pe_ratio < 15:
                score += 10
            elif pe_ratio > 20:
                score -= 15
            else:
                score += 5
        
        # ROE scoring (Hong Kong market average ~10%)
        roe = fundamentals.get('roe', 10)
        if pd.notna(roe):
            if roe > 15:
                score += 20
            elif roe > 10:
                score += 15
            elif roe > 5:
                score += 5
            else:
                score -= 10
        
        # EPS growth scoring
        eps_growth = fundamentals.get('eps_growth', 0)
        if pd.notna(eps_growth):
            if eps_growth > 20:
                score += 15
            elif eps_growth > 10:
                score += 10
            elif eps_growth > 0:
                score += 5
        
        # Debt-to-Equity ratio scoring (lower is better)
        de_ratio = fundamentals.get('de_ratio', 1.0)
        if pd.notna(de_ratio):
            if de_ratio < 0.5:
                score += 15
            elif de_ratio < 1.0:
                score += 10
            elif de_ratio < 2.0:
                score += 5
            else:
                score -= 10
        
        # Clamp to [0, 100]
        return min(100, max(0, score))
    
    def calculate_technical_score(self, technicals: Dict) -> float:
        """
        Calculate technical score (0-100)
        
        Indicators considered:
        - RSI (oversold/overbought zones)
        - MACD signal
        - Moving averages (MA20, MA50, MA200)
        - Bollinger Bands position
        """
        score = 50.0
        
        # RSI scoring (oversold <30, overbought >70)
        rsi = technicals.get('rsi', 50)
        if pd.notna(rsi):
            if rsi < 30:
                score += 25
            elif rsi < 45:
                score += 10
            elif rsi > 70:
                score -= 25
            elif rsi > 55:
                score -= 10
        
        # MACD scoring
        macd_signal = technicals.get('macd_signal', 'neutral')
        if macd_signal == 'bullish':
            score += 20
        elif macd_signal == 'bearish':
            score -= 20
        
        # Moving averages scoring
        ma_status = technicals.get('ma_status', 'neutral')
        if ma_status == 'bullish':
            score += 20
        elif ma_status == 'bearish':
            score -= 20
        
        # Bollinger Bands position
        bb_position = technicals.get('bb_position', 50)
        if pd.notna(bb_position):
            if bb_position < 20:
                score += 15
            elif bb_position > 80:
                score -= 15
        
        # Clamp to [0, 100]
        return min(100, max(0, score))
    
    def calculate_sentiment_score(self, sentiment_data: Dict) -> float:
        """
        Calculate sentiment score (0-100)
        
        Sources:
        - Futu community sentiment
        - News sentiment (positive/negative ratio)
        - Social media sentiment (Twitter/X)
        
        sentiment scoring logic:
        - Positive sentiment > 70%: score += 30
        - Neutral sentiment (40-70%): score += 15
        - Negative sentiment < 40%: score -= 20
        """
        score = 50.0
        
        # Futu community sentiment
        futu_positive_ratio = sentiment_data.get('futu_positive_ratio', 0.5)
        if pd.notna(futu_positive_ratio):
            if futu_positive_ratio > 0.7:
                score += 25
            elif futu_positive_ratio > 0.4:
                score += 10
            else:
                score -= 20
        
        # News sentiment (positive/negative ratio)
        news_positive_ratio = sentiment_data.get('news_positive_ratio', 0.5)
        if pd.notna(news_positive_ratio):
            if news_positive_ratio > 0.7:
                score += 25
            elif news_positive_ratio > 0.4:
                score += 10
            else:
                score -= 20
        
        # Social media sentiment (Twitter/X)
        social_positive_ratio = sentiment_data.get('social_positive_ratio', 0.5)
        if pd.notna(social_positive_ratio):
            if social_positive_ratio > 0.7:
                score += 25
            elif social_positive_ratio > 0.4:
                score += 10
            else:
                score -= 20
        
        # Clamp to [0, 100]
        return min(100, max(0, score))
    
    def calculate_overall_score(self, fundamentals: Dict, technicals: Dict, sentiment_data: Dict) -> Dict:
        """
        Calculate overall score using weighted average
        
        Returns:
            {
                'overall_score': float (0-100),
                'fundamental_score': float,
                'technical_score': float,
                'sentiment_score': float,
                'rating': str (BUY/SELL/HOLD),
                'confident': bool
            }
        """
        fundamental_score = self.calculate_fundamental_score(fundamentals)
        technical_score = self.calculate_technical_score(technicals)
        sentiment_score = self.calculate_sentiment_score(sentiment_data)
        
        # Weighted average
        overall_score = (
            fundamental_score * self.fundamental_weight +
            technical_score * self.technical_weight +
            sentiment_score * self.sentiment_weight
        )
        
        # Determine rating based on score threshold (default 65 for BUY)
        threshold = sentiment_data.get('threshold', 65)
        
        if overall_score >= threshold:
            rating = 'BUY'
            confident = (overall_score - threshold) / 35
        elif overall_score < threshold - 20:
            rating = 'SELL'
            confident = (threshold - 20 - overall_score) / 35
        else:
            rating = 'HOLD'
            confident = abs(overall_score - threshold) / 20
        
        return {
            'overall_score': round(overall_score, 2),
            'fundamental_score': round(fundamental_score, 2),
            'technical_score': round(technical_score, 2),
            'sentiment_score': round(sentiment_score, 2),
            'rating': rating,
            'confident': min(1.0, max(0.0, confident)),
            'timestamp': datetime.now().isoformat()
        }


# Standalone function for easy import
def calculate_sentiment_score(
    fundamentals: Dict,
    technicals: Dict,
    sentiment_data: Dict,
    fundamental_weight: float = FUNDAMENTAL_WEIGHT,
    technical_weight: float = TECHNICAL_WEIGHT,
    sentiment_weight: float = SENTIMENT_WEIGHT
) -> Dict:
    """Convenience function for sentiment scoring"""
    scorer = SentimentScorer(
        fundamental_weight=fundamental_weight,
        technical_weight=technical_weight,
        sentiment_weight=sentiment_weight
    )
    return scorer.calculate_overall_score(fundamentals, technicals, sentiment_data)

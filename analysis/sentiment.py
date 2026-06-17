"""
Hermes Invest Sentiment Analysis Pipeline
Combined 60% Fundamental + 20% Technical + 20% Sentiment scoring
"""
from typing import Dict, Optional, Tuple
from datetime import datetime

from utils.http_client import get_http_client
from utils.logger import setup_logger

logger = setup_logger("sentiment")


class SentimentAnalyzer:
    """
    Sentiment Analysis Pipeline
    
    Weight Distribution:
    - Fundamental: 60%
    - Technical: 20%
    - Sentiment: 20%
    
    Total Score: 0-100 (buy threshold ≥65)
    """
    
    def __init__(
        self,
        fundamental_weight: float = 0.60,
        technical_weight: float = 0.20,
        sentiment_weight: float = 0.20
    ):
        self.fundamental_weight = fundamental_weight
        self.technical_weight = technical_weight
        self.sentiment_weight = sentiment_weight
        
        # Futu AI API endpoints
        self.base_url = "https://ai-news-search.futunn.com"
        
    def analyze(
        self,
        ticker: str
    ) -> Dict:
        """
        Run complete sentiment analysis
        
        :param ticker: e.g., '0700.HK'
        :return: Dictionary with scores and recommendations
        """
        logger.info(f"Starting sentiment analysis for {ticker}")
        
        # Get fundamental score
        fundamental_score, fundamental_data = self._analyze_fundamental(ticker)
        
        # Get technical score
        technical_score, technical_data = self._analyze_technical(ticker)
        
        # Get sentiment score
        sentiment_score, sentiment_data = self._analyze_sentiment(ticker)
        
        # Calculate weighted total
        total_score = (
            fundamental_score * self.fundamental_weight +
            technical_score * self.technical_weight +
            sentiment_score * self.sentiment_weight
        )
        
        # Determine recommendation
        if total_score >= 65:
            recommendation = "BUY"
        elif total_score >= 40:
            recommendation = "HOLD"
        else:
            recommendation = "SELL/AVOID"
        
        results = {
            'ticker': ticker,
            'timestamp': datetime.now().isoformat(),
            'scores': {
                'fundamental': fundamental_score,
                'technical': technical_score,
                'sentiment': sentiment_score
            },
            'total_score': total_score,
            'recommendation': recommendation,
            'fundamental_data': fundamental_data,
            'technical_data': technical_data,
            'sentiment_data': sentiment_data
        }
        
        logger.info(
            f"{ticker}: "
            f"Fundamental={fundamental_score:.1f}, "
            f"Technical={technical_score:.1f}, "
            f"Sentiment={sentiment_score:.1f}, "
            f"Total={total_score:.1f} -> {recommendation}"
        )
        
        return results
    
    def _analyze_fundamental(
        self,
        ticker: str
    ) -> Tuple[float, Dict]:
        """Analyze fundamental factors (60% weight)"""
        
        # Get financial data from Futu AI
        fundamental_data = self._get_fundamental_data(ticker)
        
        # Calculate fundamental score
        if 'error' in fundamental_data:
            logger.warning(
                f"Fundamental data not available for {ticker}, "
                "using neutral score 50"
            )
            return 50.0, fundamental_data
        
        # Weight components
        pe_ratio = fundamental_data.get('pe_ratio', 0)
        pb_ratio = fundamental_data.get('pb_ratio', 0)
        roe = fundamental_data.get('roe', 0)
        net_profit_growth = fundamental_data.get('net_profit_growth', 0)
        
        # PE ratio scoring (lower is better, but reasonable range matters)
        if pe_ratio <= 10:
            pe_score = 100
        elif pe_ratio <= 20:
            pe_score = 80
        elif pe_ratio <= 30:
            pe_score = 60
        elif pe_ratio <= 40:
            pe_score = 40
        else:
            pe_score = 20
        
        # PB ratio scoring
        if pb_ratio <= 1:
            pb_score = 100
        elif pb_ratio <= 2:
            pb_score = 80
        elif pb_ratio <= 3:
            pb_score = 60
        else:
            pb_score = 40
        
        # ROE scoring (higher is better)
        if roe >= 15:
            roe_score = 100
        elif roe >= 10:
            roe_score = 80
        elif roe >= 5:
            roe_score = 60
        else:
            roe_score = 40
        
        # Net profit growth scoring
        if net_profit_growth >= 20:
            growth_score = 100
        elif net_profit_growth >= 10:
            growth_score = 80
        elif net_profit_growth >= 0:
            growth_score = 60
        else:
            growth_score = 40
        
        # Weighted fundamental score
        fundamental_score = (
            pe_score * 0.25 +
            pb_score * 0.25 +
            roe_score * 0.25 +
            growth_score * 0.25
        )
        
        fundamental_summary = {
            'pe_ratio': pe_ratio,
            'pb_ratio': pb_ratio,
            'roe': roe,
            'net_profit_growth': net_profit_growth,
            'pe_score': pe_score,
            'pb_score': pb_score,
            'roe_score': roe_score,
            'growth_score': growth_score
        }
        
        return fundamental_score, fundamental_summary
    
    def _analyze_technical(
        self,
        ticker: str
    ) -> Tuple[float, Dict]:
        """Analyze technical indicators (20% weight)"""
        
        # Get technical data
        technical_data = self._get_technical_data(ticker)
        
        # Calculate technical score
        if 'error' in technical_data:
            logger.warning(
                f"Technical data not available for {ticker}, "
                "using neutral score 50"
            )
            return 50.0, technical_data
        
        # Weight components
        rsi = technical_data.get('rsi', 50)
        macd_signal = technical_data.get('macd_signal', 'neutral')
        moving_avg_position = technical_data.get('moving_avg_position', 0)
        
        # RSI scoring
        if rsi < 30:
            rsi_score = 100  # Oversold
        elif rsi < 45:
            rsi_score = 80
        elif rsi <= 55:
            rsi_score = 60  # Neutral
        elif rsi < 70:
            rsi_score = 40
        else:
            rsi_score = 20  # Overbought
        
        # MACD scoring
        macd_scores = {
            'bullish': 100,
            'neutral': 60,
            'bearish': 20
        }
        macd_score = macd_scores.get(macd_signal, 60)
        
        # Moving average scoring
        ma_scores = {
            'above': 100,    # Price above MA20
            'near_above': 80,
            'neutral': 60,   # Price near MA20
            'near_below': 40,
            'below': 20      # Price below MA20
        }
        ma_score = ma_scores.get(moving_avg_position, 60)
        
        # Weighted technical score
        technical_score = (
            rsi_score * 0.4 +
            macd_score * 0.3 +
            ma_score * 0.3
        )
        
        technical_summary = {
            'rsi': rsi,
            'macd_signal': macd_signal,
            'moving_avg_position': moving_avg_position,
            'rsi_score': rsi_score,
            'macd_score': macd_score,
            'ma_score': ma_score
        }
        
        return technical_score, technical_summary
    
    def _analyze_sentiment(
        self,
        ticker: str
    ) -> Tuple[float, Dict]:
        """Analyze market sentiment (20% weight)"""
        
        # Get sentiment data from Futu AI
        sentiment_data = self._get_sentiment_data(ticker)
        
        # Calculate sentiment score
        if 'error' in sentiment_data:
            logger.warning(
                f"Sentiment data not available for {ticker}, "
                "using neutral score 50"
            )
            return 50.0, sentiment_data
        
        # Weight components
        news_sentiment = sentiment_data.get('news_sentiment', 0)
        community_sentiment = sentiment_data.get('community_sentiment', 0)
        trading_volume_trend = sentiment_data.get('trading_volume_trend', 'neutral')
        
        # News sentiment scoring (-100 to +100)
        news_score = (news_sentiment + 100) / 2
        
        # Community sentiment scoring (-100 to +100)
        community_score = (community_sentiment + 100) / 2
        
        # Trading volume scoring
        volume_scores = {
            'increasing': 100,
            'stable': 60,
            'decreasing': 20
        }
        volume_score = volume_scores.get(trading_volume_trend, 60)
        
        # Weighted sentiment score
        sentiment_score = (
            news_score * 0.4 +
            community_score * 0.4 +
            volume_score * 0.2
        )
        
        sentiment_summary = {
            'news_sentiment': news_sentiment,
            'community_sentiment': community_sentiment,
            'trading_volume_trend': trading_volume_trend,
            'news_score': news_score,
            'community_score': community_score,
            'volume_score': volume_score
        }
        
        return sentiment_score, sentiment_summary
    
    def _get_fundamental_data(
        self,
        ticker: str
    ) -> Dict:
        """Get fundamental data from Futu AI (via HermesHttpClient)"""
        
        try:
            client = get_http_client(timeout=10)
            url = f"{self.base_url}/api/financials"
            code = ticker.replace('.', '.')
            
            status, data = client.post(
                url,
                json={'code': code, 'lang': 'zh-HK'},
            )
            
            if status == 200 and isinstance(data, dict):
                fundamental_data = {
                    'pe_ratio': float(data.get('pe_ttm', 0)),
                    'pb_ratio': float(data.get('pb_latest', 0)),
                    'roe': float(data.get('roenav_latest', 0)),
                    'net_profit_growth': float(data.get('profit_yoy_ratio_latest', 0))
                }
                return fundamental_data
            else:
                logger.error(f"Fundamental API error for {ticker}: Status {status}")
                return {'error': 'API error'}
                
        except Exception as e:
            logger.error(f"Error fetching fundamental data: {e}")
            return {'error': str(e)}
    
    def _get_technical_data(
        self,
        ticker: str
    ) -> Dict:
        """Get technical indicators (via utils.backtest)"""
        
        try:
            import pandas as pd
            from utils.backtest import load_data
            
            df = load_data(ticker)
            
            if df.empty:
                return {'error': 'No historical data'}
            
            # Use existing data columns (lowercase-normalized by load_data)
            prices = df['close'] if 'close' in df.columns else df['Close']
            
            # RSI (14 days)
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            
            # MACD
            ema_12 = prices.ewm(span=12, adjust=False).mean()
            ema_26 = prices.ewm(span=26, adjust=False).mean()
            macd_line = ema_12 - ema_26
            signal_line = macd_line.ewm(span=9, adjust=False).mean()
            
            # Moving average
            ma_20 = prices.rolling(20).mean()
            
            # Get latest values
            latest_price = float(prices.iloc[-1])
            latest_rsi = float(rsi.iloc[-1]) if not rsi.empty and not pd.isna(rsi.iloc[-1]) else 50
            
            # Determine MACD signal
            if macd_line.iloc[-1] > signal_line.iloc[-1]:
                macd_signal = 'bullish'
            elif macd_line.iloc[-1] < signal_line.iloc[-1]:
                macd_signal = 'bearish'
            else:
                macd_signal = 'neutral'
            
            # Determine moving average position
            if latest_price > ma_20.iloc[-1]:
                ma_position = 'above'
            elif latest_price < ma_20.iloc[-1] * 0.98:
                ma_position = 'below'
            else:
                ma_position = 'neutral'
            
            technical_data = {
                'rsi': latest_rsi,
                'macd_signal': macd_signal,
                'moving_avg_position': ma_position
            }
            
            return technical_data
            
        except Exception as e:
            logger.error(f"Error fetching technical data: {e}")
            return {'error': str(e)}
    
    def _get_sentiment_data(
        self,
        ticker: str
    ) -> Dict:
        """Get sentiment data from Futu AI (via HermesHttpClient)"""
        
        try:
            client = get_http_client(timeout=10)
            url = f"{self.base_url}/api/search"
            code = ticker.replace('.', '.')
            
            status, data = client.post(
                url,
                json={'keyword': code, 'lang': 'zh-HK', 'type': 'all'},
            )
            
            if status == 200 and isinstance(data, dict):
                news_sentiment = self._calculate_overall_sentiment(
                    data.get('news_list', [])
                )
                community_sentiment = self._calculate_overall_sentiment(
                    data.get('community_list', [])
                )
                trading_volume_trend = self._analyze_volume_trend(ticker, days=7)
                
                sentiment_data = {
                    'news_sentiment': news_sentiment,
                    'community_sentiment': community_sentiment,
                    'trading_volume_trend': trading_volume_trend
                }
                return sentiment_data
            else:
                logger.error(f"Sentiment API error for {ticker}: Status {status}")
                return {'error': 'API error'}
                
        except Exception as e:
            logger.error(f"Error fetching sentiment data: {e}")
            return {'error': str(e)}
    
    def _calculate_overall_sentiment(
        self, 
        items: list
    ) -> float:
        """Calculate overall sentiment score (-100 to +100)"""
        
        if len(items) == 0:
            return 0.0
        
        # Simple scoring based on title keywords
        positive_keywords = [
            '看好', '買入', '增持', '强劲', '突破', '上升', 
            '盈利', '增长', '低估', '機會'
        ]
        negative_keywords = [
            '看淡', '沽出', '减持', '疲弱', '跌破', '下降',
            '亏损', '下滑', '高估', '風險'
        ]
        
        positive_count = 0
        negative_count = 0
        
        for item in items:
            title = str(item.get('title', '')).lower()
            
            # Count positive keywords
            for keyword in positive_keywords:
                if keyword in title:
                    positive_count += 1
                    break
            
            # Count negative keywords
            for keyword in negative_keywords:
                if keyword in title:
                    negative_count += 1
                    break
        
        # Calculate sentiment score (-100 to +100)
        total_count = positive_count + negative_count
        
        if total_count == 0:
            return 0.0
        
        # Weight positive and negative
        score = ((positive_count - negative_count) / total_count) * 100
        
        return score
    
    def _analyze_volume_trend(
        self, 
        ticker: str, 
        days: int = 7
    ) -> str:
        """Analyze trading volume trend"""
        
        try:
            from data.historical.fetcher import fetch_hk_stock
            
            df = fetch_hk_stock(ticker, start='2025-01-01')
            
            if len(df) < days:
                return 'stable'
            
            # Get volume data
            volumes = df['Volume'].tail(days)
            
            if len(volumes) < 2:
                return 'stable'
            
            # Calculate trend
            avg_volume = volumes.mean()
            
            # Compare last 3 days to average
            recent_avg = volumes.tail(3).mean()
            
            if recent_avg > avg_volume * 1.2:
                return 'increasing'
            elif recent_avg < avg_volume * 0.8:
                return 'decreasing'
            else:
                return 'stable'
                
        except Exception as e:
            logger.error(f"Error analyzing volume trend: {e}")
            return 'stable'


class DailySentimentDigest:
    """Generate daily sentiment digest for multiple stocks"""
    
    def __init__(self):
        self.analyzer = SentimentAnalyzer()
    
    def generate(
        self,
        tickers: list
    ) -> Dict:
        """Generate sentiment digest for multiple stocks"""
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'stocks': {}
        }
        
        for ticker in tickers:
            try:
                analysis = self.analyzer.analyze(ticker)
                results['stocks'][ticker] = analysis
            except Exception as e:
                logger.error(f"Error analyzing {ticker}: {e}")
        
        # Summary
        results['summary'] = {
            'total_stocks': len(results['stocks']),
            'buy_count': 0,
            'hold_count': 0,
            'sell_count': 0
        }
        
        for ticker, data in results['stocks'].items():
            recommendation = data.get('recommendation', 'UNKNOWN')
            
            if recommendation == 'BUY':
                results['summary']['buy_count'] += 1
            elif recommendation == 'HOLD':
                results['summary']['hold_count'] += 1
            else:
                results['summary']['sell_count'] += 1
        
        return results


def run_analysis(
    ticker: str
) -> Dict:
    """Run sentiment analysis and return results"""
    
    analyzer = SentimentAnalyzer()
    results = analyzer.analyze(ticker)
    
    return results

"""動態股票篩選器
排除平淡/下跌/高風險股票，只交易有機會的標的
"""
import pandas as pd
from typing import Dict, List, Optional


class StockFilter:
    """股票篩選器：動態排除平淡/下跌/高風險股票"""
    
    def __init__(
        self,
        min_volatility: float = 1.5,      # 最小波動率 (%)
        max_drawdown: float = 15.0,       # 最大回撤容忍 (%)
        min_volume: int = 1_000_000,      # 最小日均成交量 (股)
        min_trend_strength: float = 0.5,  # 最小趨勢強度
    ):
        self.min_volatility = min_volatility
        self.max_drawdown = max_drawdown
        self.min_volume = min_volume
        self.min_trend_strength = min_trend_strength
    
    def calculate_volatility(self, prices: pd.Series, period: int = 20) -> float:
        """計算波動率 (每日標準差 %)"""
        returns = prices.pct_change().dropna()
        volatility = returns.tail(period).std() * 100
        return float(volatility)
    
    def calculate_max_drawdown(self, prices: pd.Series) -> float:
        """計算最大回撤 (%)"""
        peak = prices.expanding().max()
        drawdown = (prices - peak) / peak * 100
        max_dd = drawdown.min()
        return abs(float(max_dd))
    
    def calculate_trend_strength(
        self, 
        prices: pd.Series, 
        short_ma: int = 10,
        long_ma: int = 30
    ) -> float:
        """計算趨勢強度 (短期均線相對長期均線的位置)"""
        sma_short = prices.rolling(short_ma).mean()
        sma_long = prices.rolling(long_ma).mean()
        
        # 趨勢強度 = (短期均線 - 長期均線) / 長期均線
        trend_strength = (sma_short.iloc[-1] - sma_long.iloc[-1]) / sma_long.iloc[-1]
        return float(trend_strength)
    
    def calculate_volume_avg(self, volumes: pd.Series, period: int = 20) -> float:
        """計算日均成交量"""
        return volumes.tail(period).mean()
    
    def filter_stock(
        self, 
        ticker: str,
        df: pd.DataFrame
    ) -> Dict:
        """
        單支股票篩選
        
        :param ticker: 股票代碼
        :param df: 包含 Close, Volume 的 DataFrame
        :return: 篩選結果字典
        """
        prices = df['Close']
        volumes = df.get('Volume', pd.Series())
        
        # 計算指標
        volatility = self.calculate_volatility(prices)
        max_dd = self.calculate_max_drawdown(prices)
        
        # 有成交量才計算
        if len(volumes) > 0:
            avg_volume = self.calculate_volume_avg(volumes)
        else:
            avg_volume = 0
        
        trend_strength = self.calculate_trend_strength(prices)
        
        # 判斷是否通過篩選
        passed = True
        reasons = []
        
        # 檢查波動率
        if volatility < self.min_volatility:
            passed = False
            reasons.append(f"波動率 {volatility:.2f}% < 最小 {self.min_volatility}%")
        
        # 檢查最大回撤
        if max_dd > self.max_drawdown:
            passed = False
            reasons.append(f"最大回撤 {max_dd:.2f}% > 最大容忍 {self.max_drawdown}%")
        
        # 檢查成交量
        if avg_volume < self.min_volume:
            passed = False
            reasons.append(f"日均成交量 {avg_volume:,.0f} < 最小 {self.min_volume:,}")
        
        # 檢查趨勢（不要做下跌股票）
        if trend_strength < self.min_trend_strength:
            passed = False
            reasons.append(f"趨勢強度 {trend_strength:.4f} < 最小 {self.min_trend_strength}")
        
        return {
            'ticker': ticker,
            'passed': passed,
            'volatility': volatility,
            'max_drawdown': max_dd,
            'avg_volume': avg_volume,
            'trend_strength': trend_strength,
            'reasons': reasons
        }
    
    def filter_stocks(
        self, 
        ticker_list: List[str],
        data_dict: Dict[str, pd.DataFrame]
    ) -> Dict:
        """
        批量篩選股票
        
        :param ticker_list: 股票代碼列表
        :param data_dict: {ticker: DataFrame}
        :return: 篩選結果字典
        """
        results = {}
        
        for ticker in ticker_list:
            if ticker in data_dict:
                results[ticker] = self.filter_stock(ticker, data_dict[ticker])
        
        # 分類
        passed_stocks = [
            ticker for ticker, result in results.items() 
            if result['passed']
        ]
        
        failed_stocks = [
            ticker for ticker, result in results.items() 
            if not result['passed']
        ]
        
        return {
            'all': results,
            'passed': passed_stocks,
            'failed': failed_stocks
        }


# 預設篩選器（適合 HK 股票）
default_filter = StockFilter(
    min_volatility=1.2,     # HK 股票波動率可以略低
    max_drawdown=20.0,      # HK 科技股波動大，放寬回撤容忍
    min_volume=500_000,     # HK 股票流動性較差，放寬成交量要求
    min_trend_strength=0.3, # 放寬趨勢要求
)

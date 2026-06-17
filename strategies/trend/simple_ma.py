"""
Hermes Invest 簡單趨勢策略
MA 交叉策略 (最簡單的 Demo)
"""
import pandas as pd
from typing import Dict
import sys
sys.path.insert(0, '/Users/jackyleung/hermes-invest')
from core.backtester import Backtester
from core.risk import RiskManager
from utils.logger import setup_logger

logger = setup_logger("simple_ma")


class SimpleMAStrategy:
    """
    簡單 MA 交叉策略
    - 快線 MA(5) 上穿慢線 MA(20) → 買入
    - 快線 MA(5) 下穿慢線 MA(20) → 賣出
    """
    
    def __init__(
        self,
        fast_ma: int = 5,
        slow_ma: int = 20
    ):
        self.fast_ma = fast_ma
        self.slow_ma = slow_ma
        self.backtester = Backtester()
        self.risk_manager = RiskManager()
    
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        生成交易信號
        :param df: 含有 Close 列的 DataFrame
        :return: 交易信號 Series (1=買, -1=賣, 0=空倉)
        """
        # 計算 MA
        df['MA_fast'] = df['Close'].rolling(self.fast_ma).mean()
        df['MA_slow'] = df['Close'].rolling(self.slow_ma).mean()
        
        # 初始化信號
        signals = pd.Series(0, index=df.index)
        
        # 生成交易信號
        for i in range(1, len(df)):
            if pd.isna(df.loc[i-1, 'MA_fast']) or pd.isna(df.loc[i-1, 'MA_slow']):
                signals.iloc[i] = 0
                continue
            
            # 快線突破慢線
            if df.loc[i-1, 'MA_fast'] <= df.loc[i-1, 'MA_slow'] and \
               df.loc[i, 'MA_fast'] > df.loc[i, 'MA_slow']:
                signals.iloc[i] = 1
            
            # 快線跌破慢線
            elif df.loc[i-1, 'MA_fast'] >= df.loc[i-1, 'MA_slow'] and \
                 df.loc[i, 'MA_fast'] < df.loc[i, 'MA_slow']:
                signals.iloc[i] = -1
        
        return signals
    
    def run(
        self,
        ticker: str
    ) -> Dict:
        """
        運行策略
        :param ticker: 股票代碼
        :return: 回測結果
        """
        # 載入數據
        df = self.backtester.load_data(ticker)
        if df.empty:
            return {"error": "數據載入失敗"}
        
        # 生成信號
        signals = self.generate_signals(df)
        
        # 運行回測
        results = self.backtester.run_strategy(ticker, signals)
        
        # 添加策略資訊
        results['strategy'] = {
            'name': f'SimpleMA_{self.fast_ma}_{self.slow_ma}',
            'fast_ma': self.fast_ma,
            'slow_ma': self.slow_ma
        }
        
        return results


if __name__ == "__main__":
    # 測試
    import sys
    sys.path.insert(0, '/Users/jackyleung/hermes-invest')
    
    # 測試單只股票
    ticker = "0700.HK"
    strategy = SimpleMAStrategy(fast_ma=5, slow_ma=20)
    
    print(f"=== 測試 {ticker} 簡單 MA 策略 ===")
    results = strategy.run(ticker)
    
    if 'error' in results:
        print(f"錯誤: {results['error']}")
    else:
        print(f"\n績效指標:")
        print(f"  夏普比率: {results['sharpe_ratio']:.2f}")
        print(f"  最大回撤: {results['max_drawdown']:.2%}")
        print(f"  胜率: {results['win_rate']:.2%}")
        print(f"  盈虧比: {results['profit_loss_ratio']:.2f}")
        print(f"  總交易次數: {results['total_trades']}")
        print(f"\n最終回報率: {results['final_return']:.2%}")
        
        # 顯示前5筆交易
        if results['trades']:
            print(f"\n前5筆交易:")
            for trade in results['trades'][:5]:
                print(f"  {trade['date'].strftime('%Y-%m-%d')}: {trade['type']} @ HKD {trade['price']:.2f}")

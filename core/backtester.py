"""
Hermes Invest 向量化回測引擎
港股手續費/滑點精確計算，夏普比率/最大回撤等績效指標
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from utils.logger import setup_logger

logger = setup_logger("backtester")


class Backtester:
    """
    向量化回測引擎
    支援港股交易規則：
    - 手續費：0.13% (最低 HKD 2) + 承接費 0.005%
    - 滑點：港股流動性差，建議 ±0.3%
    """
    
    def __init__(
        self,
        initial_capital: float = 100000,  # 初始資金 HKD
        commission_rate: float = 0.0013,   # 手續費 0.13%
        min_commission: float = 2.0,       # 最低手續費 HKD 2
        bid_ask_spread: float = 0.003,     # 港股買賣差價 0.3%
        slippage: float = 0.003,           # 滑點 0.3%
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.min_commission = min_commission
        self.bid_ask_spread = bid_ask_spread
        self.slippage = slippage
        
        # 回測結果
        self.results: Dict = {}
        self.trades: List[Dict] = []
        self.equity_curve: pd.Series = None
        self.positions: pd.DataFrame = None
        
    def load_data(self, ticker: str) -> pd.DataFrame:
        """載入港股歷史數據"""
        try:
            # 支援多種文件格式
            parquet_file = f"data/historical/{ticker.replace('.', '_')}.parquet"
            csv_file = f"data/historical/{ticker.replace('.', '_')}.csv"
            
            import os
            if os.path.exists(parquet_file):
                df = pd.read_parquet(parquet_file)
                logger.info(f"載入 {ticker} Parquet 數據: {len(df)} 行")
            elif os.path.exists(csv_file):
                df = pd.read_csv(csv_file)
                logger.info(f"載入 {ticker} CSV 數據: {len(df)} 行")
            else:
                # 使用 fetcher 抓取
                from data.historical.fetcher import fetch_hk_stock
                df = fetch_hk_stock(ticker)
            
            # 確保必要列存在（兼容大小寫）
            col_map = {
                'close': 'Close', 'Close': 'Close',
                'open': 'Open', 'Open': 'Open',
                'high': 'High', 'High': 'High',
                'low': 'Low', 'Low': 'Low',
                'volume': 'Volume', 'Volume': 'Volume',
            }
            for src, dst in col_map.items():
                if src in df.columns and dst not in df.columns:
                    df[dst] = df[src]
            
            # 重置索引
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
            
            # 確保 Date 是 datetime
            if not pd.api.types.is_datetime64_any_dtype(df['Date']):
                df['Date'] = pd.to_datetime(df['Date'])
            
            # 排序
            df = df.sort_values('Date').reset_index(drop=True)
            
            return df
            
        except Exception as e:
            logger.error(f"載入 {ticker} 數據失敗: {e}")
            return pd.DataFrame()
    
    def calculate_commission(self, amount: float) -> float:
        """計算港股手續費"""
        commission = amount * self.commission_rate
        return max(commission, self.min_commission)
    
    def calculate_real_price(self, price: float, position: str) -> float:
        """
        計算包含滑點和買賣差價的實際成交價
        :param price: 報價
        :param position: 'long' (買) 或 'short' (賣)
        """
        if position == 'long':
            # 買入價 = 報價 × (1 + 手續費 + 滑點)
            return price * (1 + self.bid_ask_spread + self.slippage)
        else:
            # 賣出價 = 報價 × (1 - 手續費 - 滑點)
            return price * (1 - self.bid_ask_spread - self.slippage)
    
    def run_strategy(
        self,
        ticker: str,
        signals: pd.Series,
        position_size: float = 1.0,
        stop_loss_pct: float = None,
        take_profit_pct: float = None,
        atr_series: pd.Series = None,
        atr_stop_mult: float = 2.0
    ) -> Dict:
        """
        運行策略回測（支援止蝕/止賺/ATR動態止蝕）
        
        :param ticker: 股票代碼
        :param signals: 交易信號 Series (1=買, -1=賣, 0=空倉)
        :param position_size: 單次交易比例 (default 1.0 = 全倉)
        :param stop_loss_pct: 固定止蝕% (e.g., 0.15 = -15%)
        :param take_profit_pct: 固定止賺% (e.g., 0.30 = +30%)
        :param atr_series: ATR Series（用於動態止蝕）
        :param atr_stop_mult: ATR 止蝕倍數 (default 2x ATR)
        :return: 回測結果字典
        """
        # 載入數據
        df = self.load_data(ticker)
        if df.empty:
            return {"error": "數據載入失敗"}
        
        # 添加交易信號
        df['Signal'] = signals.values
        
        # 初始化
        capital = self.initial_capital
        position = 0
        cost_basis = 0.0  # 持倉總成本（含手續費）
        entry_price = 0.0  # 買入價（做止蝕/止賺基準）
        atr_entry = 0.0     # 買入時既 ATR（做動態止蝕）
        equity_curve = [self.initial_capital]
        trades = []
        stop_losses = 0
        take_profits = 0
        
        # 向量化回測
        for i in range(1, len(df)):
            date = df.loc[i, 'Date']
            close_price = df.loc[i, 'Close']
            
            # 檢查交易信號
            signal = df.loc[i, 'Signal']
            force_exit = False
            exit_reason = None
            
            # ═══ 風險管理：止蝕 / 止賺 ═══
            if position > 0:
                # 固定止蝕
                if stop_loss_pct and close_price <= entry_price * (1 - stop_loss_pct):
                    force_exit = True
                    exit_reason = 'STOP_LOSS'
                # 固定止賺
                elif take_profit_pct and close_price >= entry_price * (1 + take_profit_pct):
                    force_exit = True
                    exit_reason = 'TAKE_PROFIT'
                # ATR 動態止蝕
                elif atr_series is not None and atr_entry > 0:
                    current_atr = df.loc[i, 'ATR'] if 'ATR' in df.columns else atr_series.iloc[i]
                    if not pd.isna(current_atr) and close_price <= entry_price - (atr_stop_mult * atr_entry):
                        force_exit = True
                        exit_reason = 'ATR_STOP'
            
            if signal == 1 and position == 0:
                # 買入
                exec_price = self.calculate_real_price(close_price, 'long')
                shares = min(position_size * capital / exec_price, capital / exec_price)
                
                if shares > 0:
                    cost = shares * exec_price
                    commission = self.calculate_commission(cost)
                    total_cost = cost + commission
                    
                    position = shares
                    cost_basis = total_cost
                    entry_price = exec_price
                    capital -= total_cost
                    
                    # 記錄 ATR（如有）
                    if atr_series is not None:
                        atr_entry = df.loc[i, 'ATR'] if 'ATR' in df.columns else atr_series.iloc[i]
                    
                    trades.append({
                        'date': date,
                        'type': 'BUY',
                        'price': exec_price,
                        'shares': shares,
                        'cost': cost,
                        'commission': commission,
                        'cost_basis': total_cost,
                        'entry_price': exec_price,
                        'atr_entry': atr_entry
                    })
            
            elif signal == -1 and position > 0 and cost_basis > 0:
                # 賣出
                exec_price = self.calculate_real_price(close_price, 'short')
                revenue = position * exec_price
                commission = self.calculate_commission(revenue)
                net_revenue = revenue - commission
                profit_loss = net_revenue - cost_basis
                
                capital += net_revenue
                
                trades.append({
                    'date': date,
                    'type': 'SELL',
                    'price': exec_price,
                    'shares': position,
                    'revenue': revenue,
                    'commission': commission,
                    'cost_basis': cost_basis,
                    'profit_loss': profit_loss
                })
                
                position = 0
                cost_basis = 0
            
            # ═══ 強制平倉（止蝕/止賺/ATR） ═══
            if force_exit and position > 0 and cost_basis > 0:
                exec_price = self.calculate_real_price(close_price, 'short')
                revenue = position * exec_price
                commission = self.calculate_commission(revenue)
                net_revenue = revenue - commission
                profit_loss = net_revenue - cost_basis
                
                capital += net_revenue
                
                if exit_reason == 'STOP_LOSS':
                    stop_losses += 1
                elif exit_reason == 'TAKE_PROFIT':
                    take_profits += 1
                
                trades.append({
                    'date': date,
                    'type': 'SELL',
                    'price': exec_price,
                    'shares': position,
                    'revenue': revenue,
                    'commission': commission,
                    'cost_basis': cost_basis,
                    'profit_loss': profit_loss,
                    'exit_reason': exit_reason
                })
                
                position = 0
                cost_basis = 0
                entry_price = 0
                atr_entry = 0
            
            # 計算當日 Equity
            if position > 0:
                equity_curve.append(capital + position * close_price)
            else:
                equity_curve.append(capital)
        
        # 計算績效指標
        results = self.calculate_metrics(equity_curve, trades)
        
        # 添加額外資訊
        results['ticker'] = ticker
        results['trades'] = trades
        results['equity_curve'] = pd.Series(equity_curve, index=df['Date'])
        results['stop_losses'] = stop_losses
        results['take_profits'] = take_profits
        results['final_return'] = (equity_curve[-1] - self.initial_capital) / self.initial_capital
        
        return results
    
    def calculate_metrics(self, equity_curve: List[float], trades: List[Dict]) -> Dict:
        """計算績效指標"""
        equity_series = pd.Series(equity_curve)
        
        # 計算每日回報
        returns = equity_series.pct_change().dropna()
        
        # 夏普比率
        if len(returns) > 0:
            sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() != 0 else 0
        else:
            sharpe_ratio = 0
        
        # 最大回撤
        cumulative_max = equity_series.cummax()
        drawdown = (equity_series - cumulative_max) / cumulative_max
        max_drawdown = drawdown.min()
        
        # 勝率（用 SELL trade 入面既 profit_loss）
        sell_trades = [t for t in trades if t.get('type') == 'SELL']
        wins = sum(1 for t in sell_trades if t.get('profit_loss', 0) > 0)
        total_completed = len(sell_trades)
        win_rate = wins / total_completed if total_completed > 0 else 0
        
        # 盈虧比（平均盈利 / |平均虧損|）
        win_pnls = [t['profit_loss'] for t in sell_trades if t.get('profit_loss', 0) > 0]
        loss_pnls = [abs(t['profit_loss']) for t in sell_trades if t.get('profit_loss', 0) < 0]
        avg_win = np.mean(win_pnls) if win_pnls else 0
        avg_loss = np.mean(loss_pnls) if loss_pnls else 0
        profit_loss_ratio = avg_win / avg_loss if avg_loss > 0 else (999 if avg_win > 0 else 1)
        
        return {
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_loss_ratio': profit_loss_ratio,
            'total_trades': total_completed,
            'total_pnl': sum(t.get('profit_loss', 0) for t in sell_trades),
        }
    
    def run_multiple_stocks(
        self,
        tickers: List[str],
        signals_dict: Dict[str, pd.Series]
    ) -> Dict:
        """多股票回測"""
        results = {}
        
        for ticker in tickers:
            if ticker in signals_dict:
                logger.info(f"回測 {ticker}...")
                results[ticker] = self.run_strategy(
                    ticker, 
                    signals_dict[ticker]
                )
        
        # 計算組合績效
        if results:
            combined_equity = pd.DataFrame({
                ticker: results[ticker]['equity_curve'] 
                for ticker in results
            })
            
            # 簡單等權重
            portfolio_equity = combined_equity.mean(axis=1)
            
            results['portfolio'] = self.calculate_metrics(
                portfolio_equity.tolist(), 
                [t for r in results.values() if isinstance(r, dict) and 'trades' in r 
                 for t in r['trades']]
            )
            
        return results

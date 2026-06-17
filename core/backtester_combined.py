#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combined System A + System B Watchlist Recovery Backtester
動態觀察平淡股突破時機，系統從觀察池自動移入交易池

回測規則:
1. System A (嚴格篩選): 波動率 > 1.2%, 最大回撤 < 20%, 趨勢強度 > 0.3
2. System B (觀察突破): 波動率 > 1.2%, 最大回撤 < 90%, 趨勢強度 > -0.1
   + 突破觀察期: 股價突破前 20 日最高點 + 波動率放大至 1.5 倍
   + 成交量 > 150 日均量 2 倍

回報比較:
- System A: 高勝率，嚴格篩選
- System B: 觀察突破，抓龍股
- Combined: 兩系統Combined，觀察系統B突破時自動移入System A交易池
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from utils.logger import setup_logger

logger = setup_logger("backtester_combined")


class CombinedBacktester:
    """Combined System A + System B Backtester"""
    
    def __init__(
        self,
        initial_capital: float = 100000,  # 初始資金 HKD
        commission_rate: float = 0.0013,   # 手續費 0.13%
        min_commission: float = 2.0,       # 最低手續費 HKD 2
        bid_ask_spread: float = 0.003,     # 港股買賣差價 0.3%
        slippage: float = 0.003,           # 滑點 0.3%
        # System A 參數
        a_min_volatility: float = 1.2,     # System A 最小波動率 (%)
        a_max_drawdown: float = 20.0,      # System A 最大回撤 (%)
        a_min_trend_strength: float = 0.3, # System A 最小趨勢強度
        # System B 參數
        b_min_volatility: float = 1.2,     # System B 最小波動率 (%)
        b_max_drawdown: float = 90.0,      # System B 最大回撤 (%)
        b_min_trend_strength: float = -0.1,# System B 最小趨勢強度
        b_breakout_period: int = 20,       # System B 突破觀察期 (日)
        b_breakout_multiplier: float = 1.5,# System B 波動率放大倍數
        b_volume_multiplier: float = 2.0,  # System B 成交量倍數
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.min_commission = min_commission
        self.bid_ask_spread = bid_ask_spread
        self.slippage = slippage
        
        # System A 參數
        self.a_min_volatility = a_min_volatility
        self.a_max_drawdown = a_max_drawdown
        self.a_min_trend_strength = a_min_trend_strength
        
        # System B 參數
        self.b_min_volatility = b_min_volatility
        self.b_max_drawdown = b_max_drawdown
        self.b_min_trend_strength = b_min_trend_strength
        self.b_breakout_period = b_breakout_period
        self.b_breakout_multiplier = b_breakout_multiplier
        self.b_volume_multiplier = b_volume_multiplier
        
        # 回測結果
        self.results: Dict = {}
        
    def calculate_commission(self, amount: float) -> float:
        """計算港股手續費"""
        commission = amount * self.commission_rate
        return max(commission, self.min_commission)
    
    def calculate_real_price(self, price: float, position: str) -> float:
        """計算包含滑點和買賣差價的實際成交價"""
        if position == 'long':
            return price * (1 + self.bid_ask_spread + self.slippage)
        else:
            return price * (1 - self.bid_ask_spread - self.slippage)
    
    def calculate_volatility(self, prices: np.ndarray) -> float:
        """計算波動率 (每日收益率標準差 × √252)"""
        if len(prices) < 2:
            return 0.0
        returns = np.diff(prices) / prices[:-1]
        annualized_volatility = np.std(returns) * np.sqrt(252) * 100
        return annualized_volatility
    
    def calculate_max_drawdown(self, prices: np.ndarray) -> float:
        """計算最大回撤 (%)"""
        if len(prices) < 2:
            return 0.0
        peak = prices[0]
        max_dd = 0.0
        for price in prices:
            if price > peak:
                peak = price
            dd = (peak - price) / peak * 100
            if dd > max_dd:
                max_dd = dd
        return max_dd
    
    def calculate_trend_strength(self, prices: np.ndarray, days: int = 20) -> float:
        """計算趨勢強度 (線性回歸斜率 / 价格)"""
        if len(prices) < days + 1:
            return 0.0
        y = prices[-days:]
        x = np.arange(len(y))
        slope, _ = np.polyfit(x, y, 1)
        trend_strength = slope / prices[-1] * 252
        return trend_strength
    
    def calculate_volume_ma(self, volumes: np.ndarray, days: int = 150) -> float:
        """計算日均成交量"""
        if len(volumes) < days:
            days = len(volumes)
        return np.mean(volumes[-days:])
    
    def run_strategy(
        self,
        ticker: str,
        prices: np.ndarray,
        volumes: np.ndarray
    ) -> Dict:
        """運行 Combined System A + System B 回測"""
        
        # 初始化
        capital = self.initial_capital
        position = 0
        equity_curve = [self.initial_capital]
        trades = []
        
        # System A 交易池
        system_a_signal = False
        
        # System B 觀察池狀態
        system_b_observing = {}
        
        for i in range(1, len(prices)):
            close_price = prices[i]
            volume = volumes[i]
            
            # System A 嚴格篩選
            volatility_a = self.calculate_volatility(prices[:i+1])
            max_dd_a = self.calculate_max_drawdown(prices[:i+1])
            trend_strength_a = self.calculate_trend_strength(prices[:i+1], days=20)
            
            system_a_pass = (
                volatility_a >= self.a_min_volatility and
                max_dd_a <= self.a_max_drawdown and
                trend_strength_a >= self.a_min_trend_strength
            )
            
            # System B 觀察篩選 (放寬條件)
            volatility_b = self.calculate_volatility(prices[:i+1])
            max_dd_b = self.calculate_max_drawdown(prices[:i+1])
            
            system_b_pass = (
                volatility_b >= self.b_min_volatility and
                max_dd_b <= self.b_max_drawdown
            )
            
            # System A 通過，直接交易
            if system_a_pass:
                system_a_signal = True
            
            # System B 觀察，檢查突破
            if system_b_pass:
                prev_high = np.max(prices[i-self.b_breakout_period:i]) if i >= self.b_breakout_period else prices[0]
                volatility_b_window = self.calculate_volatility(prices[i-self.b_breakout_period:i+1])
                volume_ma = self.calculate_volume_ma(volumes[i-self.b_breakout_period:i+1])
                
                breakout_flag = (
                    close_price > prev_high and
                    volatility_b_window >= self.b_min_volatility * self.b_breakout_multiplier and
                    volume >= volume_ma * self.b_volume_multiplier
                )
                
                if breakout_flag:
                    system_a_signal = True  # System B 突破，移入 System A 交易池
            
            # 執行交易
            signal = 1 if system_a_signal else (-1 if position > 0 else 0)
            
            if signal == 1 and position == 0:
                # 買入
                exec_price = self.calculate_real_price(close_price, 'long')
                position_size_usable = 1.0  # 全倉
                
                if position_size_usable > 0:
                    cost = position_size_usable * exec_price
                    commission = self.calculate_commission(cost)
                    
                    position += 1  # 單位交易
                    capital -= (cost + commission)
                    
                    trades.append({
                        'type': 'BUY',
                        'price': exec_price,
                        'commission': commission
                    })
            
            elif signal == -1 and position > 0:
                # 賣出
                exec_price = self.calculate_real_price(close_price, 'short')
                
                revenue = exec_price
                commission = self.calculate_commission(revenue)
                
                capital += (revenue - commission)
                position = 0
                
                trades.append({
                    'type': 'SELL',
                    'price': exec_price,
                    'commission': commission
                })
            
            # System A 交易池狀態重置（每日）
            system_a_signal = False
            
            # 計算當日 Equity
            if position > 0:
                equity_curve.append(capital + position * close_price)
            else:
                equity_curve.append(capital)
        
        # 計算績效指標
        results = self.calculate_metrics(equity_curve, trades)
        
        results['ticker'] = ticker
        results['trades'] = trades
        results['equity_curve'] = equity_curve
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
        
        # 胜率
        wins = 0
        buy_price = None
        for t in trades:
            if t.get('type') == 'BUY':
                buy_price = t['price']
            elif t.get('type') == 'SELL' and buy_price is not None:
                if t['price'] > buy_price:
                    wins += 1
                buy_price = None
        
        win_rate = wins / len([t for t in trades if t.get('type') == 'SELL']) if trades else 0
        
        # 盈虧比
        profits = [t['price'] for t in trades if t.get('type') == 'SELL']
        losses = [t['price'] for t in trades if t.get('type') == 'BUY']
        
        profit_loss_ratio = np.mean(profits) / np.abs(np.mean(losses)) if losses and profits else 1
        
        return {
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_loss_ratio': profit_loss_ratio,
            'total_trades': len(trades),
        }
    
    def run_multiple_stocks(
        self,
        tickers: List[str],
        prices_dict: Dict[str, np.ndarray],
        volumes_dict: Dict[str, np.ndarray]
    ) -> Dict:
        """多股票回測"""
        results = {}
        
        for ticker in tickers:
            if ticker in prices_dict and ticker in volumes_dict:
                logger.info(f"回測 Combined System A + B: {ticker}...")
                results[ticker] = self.run_strategy(
                    ticker, 
                    prices_dict[ticker],
                    volumes_dict[ticker]
                )
        
        # 計算組合績效
        if results:
            portfolio_equity = np.mean([
                results[ticker]['equity_curve'] 
                for ticker in results
            ], axis=0)
            
            portfolio_trades = [
                t for r in results.values() 
                for t in r['trades']
            ]
            
            results['portfolio'] = self.calculate_metrics(
                portfolio_equity.tolist(), 
                portfolio_trades
            )
        
        return results

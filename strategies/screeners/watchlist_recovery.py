#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
System B Watchlist Recovery Module
動態觀察平淡股突破時機，系統從觀察池自動移入交易池

規則:
1. 波動率 > 1.2%
2. 最大回撤 < 90% (放寬)
3. 趨勢強度 > -0.1 (不要求上升，容忍盤整)
4. 突破觀察期: 股價突破前 20 日最高點 + 波動率放大至 1.5 倍
5. 成交量 > 150 日均量 2 倍
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


class WatchlistRecovery:
    """System B: Watchlist Recovery Module"""
    
    def __init__(
        self,
        min_volatility: float = 1.2,
        max_drawdown: float = 90.0,
        min_trend_strength: float = -0.1,
        breakout_period: int = 20,
        breakout_multiplier: float = 1.5,
        volume_multiplier: float = 2.0,
    ):
        self.min_volatility = min_volatility
        self.max_drawdown = max_drawdown
        self.min_trend_strength = min_trend_strength
        self.breakout_period = breakout_period
        self.breakout_multiplier = breakout_multiplier
        self.volume_multiplier = volume_multiplier
    
    def calculate_volatility(self, prices: np.ndarray) -> float:
        if len(prices) < 2:
            return 0.0
        returns = np.diff(prices) / prices[:-1]
        annualized_volatility = np.std(returns) * np.sqrt(252) * 100
        return annualized_volatility
    
    def calculate_max_drawdown(self, prices: np.ndarray) -> float:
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
        if len(prices) < days + 1:
            return 0.0
        y = prices[-days:]
        x = np.arange(len(y))
        slope, _ = np.polyfit(x, y, 1)
        trend_strength = slope / prices[-1] * 252
        return trend_strength
    
    def calculate_volume_ma(self, volumes: np.ndarray, days: int = 150) -> float:
        if len(volumes) < days:
            days = len(volumes)
        return np.mean(volumes[-days:])
    
    def check_breakout(
        self, prices: np.ndarray, volumes: np.ndarray,
        current_price: float, current_volume: float
    ) -> Tuple[bool, Dict[str, float]]:
        if len(prices) < self.breakout_period + 1:
            return False, {}
        
        prev_high = np.max(prices[-self.breakout_period - 1:-1])
        volatility = self.calculate_volatility(prices[-self.breakout_period:])
        volume_ma = self.calculate_volume_ma(volumes[-self.breakout_period:])
        
        breakout_flag = (
            current_price > prev_high and
            volatility >= self.min_volatility * self.breakout_multiplier and
            current_volume >= volume_ma * self.volume_multiplier
        )
        
        indicators = {
            "突破前高": prev_high,
            "當前價格": current_price,
            "突破_flag": breakout_flag,
            "波動率": volatility,
            "成交量均值": volume_ma,
            "當前成交量": current_volume,
        }
        
        return breakout_flag, indicators
    
    def filter_stock(
        self, prices: np.ndarray, volumes: np.ndarray,
        current_price: float, current_volume: float
    ) -> Tuple[bool, Dict[str, float]]:
        volatility = self.calculate_volatility(prices[-252:])
        max_dd = self.calculate_max_drawdown(prices[-252:])
        trend_strength = self.calculate_trend_strength(prices[-252:])
        
        system_a_pass = (
            volatility >= self.min_volatility and
            max_dd <= self.max_drawdown and
            trend_strength >= self.min_trend_strength
        )
        
        system_b_pass = (
            volatility >= self.min_volatility and
            max_dd <= 90.0
        )
        
        if system_a_pass:
            return True, {
                "system": "A",
                "volatility": volatility,
                "max_drawdown": max_dd,
                "trend_strength": trend_strength,
            }
        
        if system_b_pass:
            breakout_flag, indicators = self.check_breakout(
                prices[-252:], volumes[-252:],
                current_price, current_volume
            )
            
            if breakout_flag:
                return True, {
                    "system": "B",
                    "突破_flag": True,
                    **indicators,
                }
        
        return False, {
            "system": None,
            "volatility": volatility,
            "max_drawdown": max_dd,
            "trend_strength": trend_strength,
        }
    
    def run(
        self, ticker: str, prices: np.ndarray, volumes: np.ndarray,
        current_price: float, current_volume: float
    ) -> Dict[str, any]:
        观察_flag, indicators = self.filter_stock(
            prices, volumes, current_price, current_volume
        )
        
        return {
            "ticker": ticker,
            "观察_flag": 观察_flag,
            "system": indicators.get("system"),
            "indicators": indicators,
        }
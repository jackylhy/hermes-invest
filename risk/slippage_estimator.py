"""Slippage estimation for investment system."""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class SlippageEstimator:
    """
    Estimate slippage for trading orders
    
    Features:
    - Market impact estimation
    - Order book depth analysis
    - Slippage prediction for different order sizes
    
    Note: This class provides realistic slippage estimates
    """
    
    def __init__(self, base_slippage: float = 0.001):
        """Initialize slippage estimator"""
        self.base_slippage = base_slippage
        
    def estimate_market_impact(self, order_size: float,
                              market_volume: float,
                              volatility: float = None) -> Dict:
        """
        Estimate market impact for order
        
        Args:
            order_size: Order size (number of shares)
            market_volume: Average daily volume
            volatility: Stock volatility (default: 0.2)
        
        Returns:
            Market impact estimates
        """
        volatility = volatility or 0.2
        
        # Calculate order-to-volume ratio
        ovr = order_size / market_volume if market_volume > 0 else 1.0
        
        # Estimate price impact (permanent + temporary)
        permanent_impact = self.base_slippage * np.sqrt(ovr)
        
        temporary_impact = permanent_impact * (1 - np.exp(-0.5)) / 0.5
        
        total_impact = permanent_impact + temporary_impact
        
        return {
            'order_size': order_size,
            'market_volume': market_volume,
            'ovr': round(ovr, 4),
            'volatility': volatility,
            'permanent_impact': round(permanent_impact, 6),
            'temporary_impact': round(temporary_impact, 6),
            'total_impact': round(total_impact, 6),
            'slippage_cost': round(order_size * volatility * total_impact, 2)
        }
    
    def estimate_order_book_slippage(self, order_size: float,
                                     bid_levels: List[Dict],
                                     ask_levels: List[Dict]) -> Dict:
        """
        Estimate slippage based on order book depth
        
        Args:
            order_size: Order size (number of shares)
            bid_levels: List of bid levels [{'price': float, 'size': int}, ...]
            ask_levels: List of ask levels [{'price': float, 'size': int}, ...]
        
        Returns:
            Order book slippage estimates
        """
        if not bid_levels or not ask_levels:
            return {'error': 'No order book data provided'}
        
        # Calculate weighted average prices
        bid_weighted_price = sum(level['price'] * level['size'] for level in bid_levels)
        ask_weighted_price = sum(level['price'] * level['size'] for level in ask_levels)
        
        bid_total_size = sum(level['size'] for level in bid_levels)
        ask_total_size = sum(level['size'] for level in ask_levels)
        
        bid_avg_price = bid_weighted_price / bid_total_size if bid_total_size > 0 else bid_levels[0]['price']
        ask_avg_price = ask_weighted_price / ask_total_size if ask_total_size > 0 else ask_levels[0]['price']
        
        spread = ask_avg_price - bid_avg_price
        
        # Estimate slippage based on order size vs book depth
        if order_size > bid_total_size or order_size > ask_total_size:
            slippage_ratio = 1.0
        else:
            slippage_ratio = order_size / min(bid_total_size, ask_total_size)
        
        estimated_slippage = spread * slippage_ratio
        
        return {
            'order_size': order_size,
            'bid_levels': bid_levels,
            'ask_levels': ask_levels,
            'bid_total_size': bid_total_size,
            'ask_total_size': ask_total_size,
            'spread': round(spread, 4),
            'slippage_ratio': round(slippage_ratio, 4),
            'estimated_slippage': round(estimated_slippage, 6)
        }
    
    def estimate_execution_cost(self, order_size: float,
                               average_price: float,
                                volatility: float = None,
                                market_volume: float = None) -> Dict:
        """
        Estimate total execution cost
        
        Args:
            order_size: Order size (number of shares)
            average_price: Average execution price
            volatility: Stock volatility (default: 0.2)
            market_volume: Average daily volume
        
        Returns:
            Execution cost estimates
        """
        volatility = volatility or 0.2
        
        # Calculate slippage cost
        market_impact = self.estimate_market_impact(order_size, 
                                                   market_volume or order_size * 10,
                                                   volatility)
        
        # Calculate commission (default: 0.13% for Hong Kong)
        commission_rate = 0.0013
        commission_cost = average_price * order_size * commission_rate
        
        # Calculate stamp duty (default: 0.1% for Hong Kong)
        stamp_duty_rate = 0.001
        stamp_duty_cost = average_price * order_size * stamp_duty_rate
        
        # Calculate SEHK levy (default: 0.0027% for Hong Kong)
        sehk_levy_rate = 0.000027
        sehk_levy_cost = average_price * order_size * sehk_levy_rate
        
        total_execution_cost = (market_impact['slippage_cost'] +
                               commission_cost +
                               stamp_duty_cost +
                               sehk_levy_cost)
        
        return {
            'order_size': order_size,
            'average_price': average_price,
            'market_impact': market_impact,
            'commission_cost': round(commission_cost, 2),
            'stamp_duty_cost': round(stamp_duty_cost, 2),
            'sehk_levy_cost': round(sehk_levy_cost, 2),
            'total_execution_cost': round(total_execution_cost, 2),
            'execution_cost_ratio': round(total_execution_cost / (average_price * order_size), 6)
        }


# Convenience functions for easy import
def estimate_market_impact(order_size: float, market_volume: float,
                          volatility: float = 0.2) -> Dict:
    """Estimate market impact for order"""
    estimator = SlippageEstimator()
    return estimator.estimate_market_impact(order_size, market_volume, volatility)


def estimate_order_book_slippage(order_size: float,
                                 bid_levels: List[Dict],
                                 ask_levels: List[Dict]) -> Dict:
    """Estimate slippage based on order book depth"""
    estimator = SlippageEstimator()
    return estimator.estimate_order_book_slippage(order_size, bid_levels, ask_levels)


def estimate_execution_cost(order_size: float, average_price: float,
                           volatility: float = 0.2,
                           market_volume: float = None) -> Dict:
    """Estimate total execution cost"""
    estimator = SlippageEstimator()
    return estimator.estimate_execution_cost(order_size, average_price,
                                            volatility, market_volume)

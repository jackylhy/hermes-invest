"""Daily option digest for option trading."""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio.option_hedger import OptionHedger
from strategies.option_strategies import (
    CoveredCall, PutSpread, Straddle, Strangle,
)


class OptionDigest:
    """
    Generate daily option digest for trading strategies
    
    Features:
    - Strategy performance summary
    - Delta hedging recommendations
    - IV rank analysis
    - Trade opportunities
    """
    
    def __init__(self, underlying_price: float = None):
        self.underlying_price = underlying_price or 100.0
        self.hedger = OptionHedger()
        
    def analyze_strategy(self, strategy_type: str, params: Dict) -> Dict:
        """
        Analyze a specific option strategy
        
        Strategy types:
            - covered_call
            - put_spread
            - straddle
            - strangle
        
        Returns:
            Strategy analysis with P&L, Greeks, and hedging recommendations
        """
        strategy_functions = {
            'covered_call': lambda p: CoveredCall(
                underlying_price=p['underlying_price'],
                strike_price=p['strike_price'],
                days_to_expiry=p['days_to_expiry'],
                premium=p.get('premium')
            ),
            'put_spread': lambda p: PutSpread(
                underlying_price=p['underlying_price'],
                short_strike=p['short_strike'],
                long_strike=p['long_strike'],
                days_to_expiry=p['days_to_expiry']
            ),
            'straddle': lambda p: Straddle(
                underlying_price=p['underlying_price'],
                strike_price=p['strike_price'],
                days_to_expiry=p['days_to_expiry']
            ),
            'strangle': lambda p: Strangle(
                underlying_price=p['underlying_price'],
                call_strike=p['call_strike'],
                put_strike=p['put_strike'],
                days_to_expiry=p['days_to_expiry']
            )
        }
        
        if strategy_type not in strategy_functions:
            return {'error': f'Unknown strategy type: {strategy_type}'}
        
        try:
            strategy = strategy_functions[strategy_type](params)
            
            # Calculate P&L at current underlying price
            pnl_info = strategy.calculate_pnl(expiry_price=self.underlying_price)
            
            # Calculate IV rank if available
            iv_info = strategy.calculate_iv_rank(
                historical_volatility=params.get('historical_volatility', 0.25)
            ) if hasattr(strategy, 'calculate_iv_rank') else {'iv_rank': None}
            
            # Calculate Greeks
            greeks_info = strategy.greeks if hasattr(strategy, 'greeks') else {}
            
            return {
                'strategy': strategy_type,
                'params': params,
                'pnl': pnl_info,
                'iv_rank': iv_info,
                'greeks': greeks_info,
                'timestamp': datetime.now().isoformat()
            }
        except Exception as e:
            return {'error': str(e)}
    
    def generate_strategy_recommendations(self, options: List[Dict]) -> Dict:
        """
        Generate strategy recommendations based on current market conditions
        
        Returns:
            Strategy recommendations with hedging advice
        """
        if not options:
            return {'recommendations': [], 'summary': 'No options provided'}
        
        recommendations = []
        
        for option in options:
            option_type = option['type']
            strike = option['strike']
            days_to_expiry = option['days_to_expiry']
            volatility = option['volatility']
            
            # 使用 Black-Scholes 計算 delta (OptionHedger 無此方法，內聯計算)
            from math import erf, sqrt, log, exp
            def _norm_cdf(x): return 0.5 * (1 + erf(x / sqrt(2)))
            S = self.underlying_price
            K = strike
            T = days_to_expiry / 365.0
            sigma = volatility
            if T > 0:
                d1 = (log(S/K) + (0.5 * sigma**2) * T) / (sigma * sqrt(T))
                delta_info = _norm_cdf(d1) if option_type == 'call' else _norm_cdf(d1) - 1
            else:
                delta_info = 1.0 if option_type == 'call' and S > K else (-1.0 if option_type == 'put' and S < K else 0.0)
            iv_info = {'iv_rank': None}
            
            recommendation = self._generate_single_recommendation(
                option_type, strike, days_to_expiry, delta_info, iv_info
            )
            
            if recommendation:
                recommendations.append(recommendation)
        
        return {
            'recommendations': recommendations,
            'summary': self._generate_summary(recommendations),
            'timestamp': datetime.now().isoformat()
        }
    
    def _generate_single_recommendation(self, option_type: str, strike: float,
                                        days_to_expiry: int, delta_info: float,
                                        iv_info: Dict) -> Optional[Dict]:
        """Generate recommendation for a single option"""
        
        if option_type == 'call':
            if delta_info > 0.5:
                recommendation = 'BUY' if iv_info.get('iv_rank', 50) < 60 else 'SELL'
            else:
                recommendation = 'NEUTRAL' if iv_info.get('iv_rank', 50) < 40 else 'SELL'
        else:  # put
            if delta_info < -0.5:
                recommendation = 'BUY' if iv_info.get('iv_rank', 50) < 40 else 'NEUTRAL'
            else:
                recommendation = 'NEUTRAL' if iv_info.get('iv_rank', 50) < 60 else 'BUY'
        
        if recommendation == 'NEUTRAL':
            return None
        
        hedging_info = self.hedger.calculate_hedge(
            portfolio_greeks={'delta': delta_info, 'vega': 0.0, 'current_stock_price': self.underlying_price},
            option_chain=[]
        )
        
        return {
            'option_type': option_type,
            'strike': strike,
            'days_to_expiry': days_to_expiry,
            'delta': delta_info,
            'recommendation': recommendation,
            'hedging': hedging_info.get('delta_hedge') if hedging_info.get('is_delta_neutral') is False else None,
            'timestamp': datetime.now().isoformat()
        }
    
    def _generate_summary(self, recommendations: List[Dict]) -> str:
        """Generate summary of recommendations"""
        if not recommendations:
            return 'No trading opportunities found'
        
        buy_count = sum(1 for r in recommendations if r['recommendation'] == 'BUY')
        sell_count = sum(1 for r in recommendations if r['recommendation'] == 'SELL')
        
        if buy_count > sell_count:
            return f' BUY opportunities: {buy_count}, SELL opportunities: {sell_count}'
        elif sell_count > buy_count:
            return f' BUY opportunities: {buy_count}, SELL opportunities: {sell_count}'
        else:
            return f' BUY opportunities: {buy_count}, SELL opportunities: {sell_count}'


# Convenience functions for easy import
def generate_option_digest(underlying_price: float = None) -> OptionDigest:
    """Create option digest instance"""
    return OptionDigest(underlying_price)


def analyze_strategy(strategy_type: str, params: Dict) -> Dict:
    """Analyze a specific option strategy"""
    digest = OptionDigest(params.get('underlying_price'))
    return digest.analyze_strategy(strategy_type, params)


def generate_recommendations(options: List[Dict], underlying_price: float = None) -> Dict:
    """Generate strategy recommendations"""
    digest = OptionDigest(underlying_price)
    return digest.generate_strategy_recommendations(options)

"""Option dashboard report for investment system."""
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


class OptionDashboard:
    """
    Generate option dashboard report for investment system
    
    Features:
    - Strategy performance dashboard
    - Portfolio allocation visualization
    - Risk metrics summary
    - Trading opportunities
    """
    
    def __init__(self, underlying_price: float = None):
        self.underlying_price = underlying_price or 100.0
        self.hedger = OptionHedger()
        
    def generate_strategy_dashboard(self, strategies: List[Dict]) -> Dict:
        """
        Generate strategy performance dashboard
        
        Args:
            strategies: List of strategy positions
                [{'type': 'covered_call', 'params': {...}, 'pnl': float}, ...]
        
        Returns:
            Strategy dashboard with performance metrics
        """
        if not strategies:
            return {'error': 'No strategies provided'}
        
        dashboard = {
            'summary': self._calculate_summary(strategies),
            'strategies': {},
            'allocations': {},
            'risks': self._calculate_risks(strategies),
            'timestamp': datetime.now().isoformat()
        }
        
        for strategy in strategies:
            dashboard['strategies'][strategy['type']] = self._analyze_strategy(strategy)
        
        dashboard['allocations'] = self._calculate_allocations(strategies)
        
        return dashboard
    
    def _calculate_summary(self, strategies: List[Dict]) -> Dict:
        """Calculate dashboard summary"""
        total_pnl = sum(s['pnl'] for s in strategies if 'pnl' in s)
        winning_count = sum(1 for s in strategies if s.get('pnl', 0) > 0)
        
        return {
            'total_strategies': len(strategies),
            'total_pnl': round(total_pnl, 2),
            'winning_count': winning_count,
            'win_rate': round(winning_count / len(strategies) * 100, 2) if strategies else 0,
            'timestamp': datetime.now().isoformat()
        }
    
    def _analyze_strategy(self, strategy: Dict) -> Dict:
        """Analyze a single strategy"""
        strategy_type = strategy['type']
        
        if strategy_type == 'covered_call':
            s = CoveredCall(
                underlying_price=strategy['params']['underlying_price'],
                strike_price=strategy['params']['strike_price'],
                days_to_expiry=strategy['params']['days_to_expiry'],
                premium=strategy['params'].get('premium')
            )
            pnl_info = s.calculate_pnl(expiry_price=self.underlying_price)
        elif strategy_type == 'put_spread':
            s = PutSpread(
                underlying_price=strategy['params']['underlying_price'],
                short_strike=strategy['params']['short_strike'],
                long_strike=strategy['params']['long_strike'],
                days_to_expiry=strategy['params']['days_to_expiry']
            )
            pnl_info = s.calculate_pnl(expiry_price=self.underlying_price)
        elif strategy_type == 'straddle':
            s = Straddle(
                underlying_price=strategy['params']['underlying_price'],
                strike_price=strategy['params']['strike_price'],
                days_to_expiry=strategy['params']['days_to_expiry']
            )
            pnl_info = s.calculate_pnl(expiry_price=self.underlying_price)
        elif strategy_type == 'strangle':
            s = Strangle(
                underlying_price=strategy['params']['underlying_price'],
                call_strike=strategy['params']['call_strike'],
                put_strike=strategy['params']['put_strike'],
                days_to_expiry=strategy['params']['days_to_expiry']
            )
            pnl_info = s.calculate_pnl(expiry_price=self.underlying_price)
        else:
            pnl_info = {'error': 'Unknown strategy type'}
        
        return {
            'type': strategy_type,
            'params': strategy['params'],
            'pnl': pnl_info,
            'greeks': self._calculate_greeks(strategy['params']),
            'timestamp': datetime.now().isoformat()
        }
    
    def _calculate_greeks(self, params: Dict) -> Dict:
        """Calculate option Greeks using Black-Scholes."""
        days_to_expiry = params['days_to_expiry']

        if days_to_expiry <= 0:
            return {'delta': 1.0, 'gamma': 0.0, 'theta': -1.0, 'vega': 0.0}

        T = days_to_expiry / 365.0
        K = params.get('strike_price', params.get('strike', params.get('short_strike', 100)))
        sigma = params.get('volatility', 0.25)
        from math import erf, sqrt, log, exp
        def _ncdf(x): return 0.5 * (1 + erf(x / sqrt(2)))
        def _npdf(x): return exp(-0.5 * x**2) / sqrt(2 * 3.141592653589793)

        d1 = (log(self.underlying_price / K) + (0.5 * sigma**2) * T) / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)

        # ATM approximation: delta = 0.5 call / -0.5 put
        option_type = params.get('option_type', params.get('type', 'call'))
        delta = _ncdf(d1) if option_type == 'call' else _ncdf(d1) - 1

        return {
            'delta': round(delta, 4),
            'gamma': round(_npdf(d1) / (self.underlying_price * sigma * sqrt(T)), 6),
            'theta': round(-(self.underlying_price * _npdf(d1) * sigma) / (2 * sqrt(T)) / 365, 4),
            'vega': round(self.underlying_price * sqrt(T) * _npdf(d1) / 100, 4),
            'timestamp': datetime.now().isoformat()
        }
    
    def _calculate_risks(self, strategies: List[Dict]) -> Dict:
        """Calculate portfolio risks"""
        if not strategies:
            return {'error': 'No strategies provided'}
        
        max_loss = sum(s['params']['max_loss'] for s in strategies if 'params' in s and 'max_loss' in s['params'])
        
        return {
            'total_max_loss': round(max_loss, 2),
            'risk_ratio': round(max_loss / len(strategies), 2) if strategies else 0,
            'VaR': round(np.percentile([s['pnl'] for s in strategies if 'pnl' in s], 5), 2),
            'timestamp': datetime.now().isoformat()
        }
    
    def _calculate_allocations(self, strategies: List[Dict]) -> Dict:
        """Calculate portfolio allocations"""
        if not strategies:
            return {'error': 'No strategies provided'}
        
        allocation = {}
        
        for strategy in strategies:
            strategy_type = strategy['type']
            pnl = strategy.get('pnl', 0)
            
            if strategy_type not in allocation:
                allocation[strategy_type] = {'count': 0, 'total_pnl': 0}
            
            allocation[strategy_type]['count'] += 1
            allocation[strategy_type]['total_pnl'] += pnl
        
        return allocation
    
    def generate_trading_opportunities(self, options: List[Dict]) -> Dict:
        """
        Generate trading opportunities based on option chain
        
        Returns:
            Trading opportunities with hedging recommendations
        """
        if not options:
            return {'error': 'No options provided'}
        
        opportunities = []
        
        for option in options:
            option_type_upper = option['type'].upper()
            hedged = self.hedger.calculate_hedge(
                portfolio_greeks={'delta': 0.0, 'vega': 0.0, 'current_stock_price': self.underlying_price},
                option_chain=[{'code': f'{option_type_upper}_{option["strike"]}',
                               'strike_price': option['strike'],
                               'option_type': option_type_upper, 'expiry_date': datetime.now().isoformat()}]
            )
            
            if hedged.get('delta_hedge') and hedged['delta_hedge'].get('qty', 0) != 0:
                opportunities.append({
                    'option': option,
                    'hedging': hedged,
                    'timestamp': datetime.now().isoformat()
                })
        
        return {
            'opportunities': opportunities,
            'summary': f'Found {len(opportunities)} trading opportunities',
            'timestamp': datetime.now().isoformat()
        }


# Convenience functions for easy import
def generate_option_dashboard(underlying_price: float = None) -> OptionDashboard:
    """Create option dashboard instance"""
    return OptionDashboard(underlying_price)


def generate_strategy_dashboard(strategies: List[Dict], underlying_price: float = None) -> Dict:
    """Generate strategy dashboard"""
    dashboard = OptionDashboard(underlying_price)
    return dashboard.generate_strategy_dashboard(strategies)


def generate_trading_opportunities(options: List[Dict], underlying_price: float = None) -> Dict:
    """Generate trading opportunities"""
    dashboard = OptionDashboard(underlying_price)
    return dashboard.generate_trading_opportunities(options)

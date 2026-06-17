"""Option strategies module for option trading."""
import pandas as pd
import numpy as np
import math
from typing import Dict, List, Optional, Tuple
from datetime import datetime


class OptionStrategy:
    """Base class for option strategies"""
    
    def __init__(self, underlying_price: float, strike_price: float, 
                 days_to_expiry: int, risk_free_rate: float = 0.02,
                 volatility: float = 0.3):
        self.underlying_price = underlying_price
        self.strike_price = strike_price
        self.days_to_expiry = days_to_expiry
        self.risk_free_rate = risk_free_rate
        self.volatility = volatility
        
    def black_scholes_price(self, option_type: str) -> float:
        S = self.underlying_price
        K = self.strike_price
        T = self.days_to_expiry / 365.0
        r = self.risk_free_rate
        sigma = self.volatility
        
        if T <= 0:
            if option_type == 'call':
                return max(0, S - K)
            else:
                return max(0, K - S)
        
        d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        if option_type == 'call':
            price = S * self._norm_cdf(d1) - K * math.exp(-r * T) * self._norm_cdf(d2)
        else:
            price = K * math.exp(-r * T) * self._norm_cdf(-d2) - S * self._norm_cdf(-d1)
        
        return max(0, price)
    
    def _norm_cdf(self, x: float) -> float:
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))
    
    def calculate_greeks(self) -> Dict[str, float]:
        S = self.underlying_price
        K = self.strike_price
        T = self.days_to_expiry / 365.0
        r = self.risk_free_rate
        sigma = self.volatility
        
        if T <= 0:
            return {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0, 'rho': 0}
        
        d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        pdf = math.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi)
        
        delta = self._norm_cdf(d1)
        gamma = pdf / (S * sigma * math.sqrt(T))
        theta = (-S * pdf * sigma / (2 * math.sqrt(T)) - r * K * math.exp(-r * T) * self._norm_cdf(d2)) / 365
        vega = S * pdf * math.sqrt(T) / 100
        rho = K * T * math.exp(-r * T) * self._norm_cdf(d2) / 100
        
        return {
            'delta': round(delta, 4),
            'gamma': round(gamma, 6),
            'theta': round(theta, 4),
            'vega': round(vega, 4),
            'rho': round(rho, 4)
        }


class CoveredCall(OptionStrategy):
    def __init__(self, underlying_price: float, strike_price: float,
                 days_to_expiry: int, premium: float = None):
        super().__init__(underlying_price, strike_price, days_to_expiry)
        self.premium = premium
        
    def calculate_pnl(self, expiry_price: float) -> Dict:
        stock_profit = expiry_price - self.underlying_price
        
        if self.premium is None:
            option_price = self.black_scholes_price('call')
            premium_received = option_price
        else:
            premium_received = self.premium
        
        total_profit = stock_profit + premium_received
        
        return {
            'stock_profit': round(stock_profit, 2),
            'premium_received': round(premium_received, 2),
            'total_profit': round(total_profit, 2),
            'profit_ratio': round(total_profit / self.underlying_price * 100, 2),
            'break_even': round(self.underlying_price - premium_received, 2)
        }
    
    def calculate_iv_rank(self, historical_volatility: float) -> Dict:
        if historical_volatility == 0:
            iv_rank = 50
        else:
            iv_rank = (self.volatility - historical_volatility * 0.5) / (historical_volatility * 1.5) * 100
        
        iv_rank = max(0, min(100, iv_rank))
        
        return {
            'implied_volatility': round(self.volatility * 100, 2),
            'historical_volatility': round(historical_volatility * 100, 2),
            'iv_rank': round(iv_rank, 2),
            'recommendation': 'SELL' if iv_rank > 70 else 'NEUTRAL' if iv_rank > 40 else 'BUY'
        }


class PutSpread(OptionStrategy):
    def __init__(self, underlying_price: float, short_strike: float,
                 long_strike: float, days_to_expiry: int,
                 short_premium: float = None, long_premium: float = None):
        super().__init__(underlying_price, short_strike, days_to_expiry)
        self.long_strike = long_strike
        self.short_strike = short_strike
        self.short_premium = short_premium
        self.long_premium = long_premium
        
    def calculate_pnl(self, expiry_price: float) -> Dict:
        if self.short_premium is None or self.long_premium is None:
            short_price = self.black_scholes_price('put')
            long_price = OptionStrategy(self.underlying_price, self.long_strike, 
                                        self.days_to_expiry).black_scholes_price('put')
            net_credit = short_price - long_price
        else:
            net_credit = self.short_premium - self.long_premium
        
        if expiry_price >= self.short_strike:
            profit = net_credit
        elif expiry_price <= self.long_strike:
            loss = (self.short_strike - self.long_strike) - net_credit
            profit = -loss
        else:
            profit = (expiry_price - self.long_strike) - net_credit
        
        max_profit = net_credit
        max_loss = (self.short_strike - self.long_strike) - net_credit
        
        return {
            'max_profit': round(max_profit, 2),
            'max_loss': round(abs(max_loss), 2),
            'profit': round(profit, 2),
            'break_even': round(self.short_strike - net_credit, 2)
        }


class Straddle(OptionStrategy):
    def __init__(self, underlying_price: float, strike_price: float,
                 days_to_expiry: int, call_premium: float = None,
                 put_premium: float = None):
        super().__init__(underlying_price, strike_price, days_to_expiry)
        self.call_premium = call_premium
        self.put_premium = put_premium
        
    def calculate_pnl(self, expiry_price: float) -> Dict:
        if self.call_premium is None or self.put_premium is None:
            call_price = self.black_scholes_price('call')
            put_price = self.black_scholes_price('put')
            total_cost = call_price + put_price
        else:
            total_cost = self.call_premium + self.put_premium
        
        if expiry_price > self.strike_price:
            profit = (expiry_price - self.strike_price) - total_cost
        else:
            profit = (self.strike_price - expiry_price) - total_cost
        
        max_loss = total_cost
        break_even_up = self.strike_price + total_cost
        break_even_down = self.strike_price - total_cost
        
        return {
            'max_loss': round(max_loss, 2),
            'profit': round(profit, 2),
            'break_even_up': round(break_even_up, 2),
            'break_even_down': round(break_even_down, 2)
        }
    
    def calculate_iv_rank(self, historical_volatility: float) -> Dict:
        if historical_volatility == 0:
            iv_rank = 50
        else:
            iv_rank = (self.volatility - historical_volatility * 0.5) / (historical_volatility * 1.5) * 100
        
        iv_rank = max(0, min(100, iv_rank))
        
        return {
            'implied_volatility': round(self.volatility * 100, 2),
            'historical_volatility': round(historical_volatility * 100, 2),
            'iv_rank': round(iv_rank, 2),
            'recommendation': 'BUY' if iv_rank < 30 else 'NEUTRAL' if iv_rank < 70 else 'SELL'
        }


class Strangle(OptionStrategy):
    def __init__(self, underlying_price: float, call_strike: float,
                 put_strike: float, days_to_expiry: int,
                 call_premium: float = None, put_premium: float = None):
        super().__init__(underlying_price, call_strike, days_to_expiry)
        self.call_strike = call_strike
        self.put_strike = put_strike
        self.call_premium = call_premium
        self.put_premium = put_premium
        
    def calculate_pnl(self, expiry_price: float) -> Dict:
        if self.call_premium is None or self.put_premium is None:
            call_price = OptionStrategy(self.underlying_price, self.call_strike,
                                        self.days_to_expiry).black_scholes_price('call')
            put_price = OptionStrategy(self.underlying_price, self.put_strike,
                                       self.days_to_expiry).black_scholes_price('put')
            total_cost = call_price + put_price
        else:
            total_cost = self.call_premium + self.put_premium
        
        if expiry_price > self.call_strike:
            profit = (expiry_price - self.call_strike) - total_cost
        elif expiry_price < self.put_strike:
            profit = (self.put_strike - expiry_price) - total_cost
        else:
            profit = -total_cost
        
        max_loss = total_cost
        break_even_up = self.call_strike + total_cost
        break_even_down = self.put_strike - total_cost
        
        return {
            'max_loss': round(max_loss, 2),
            'profit': round(profit, 2),
            'break_even_up': round(break_even_up, 2),
            'break_even_down': round(break_even_down, 2)
        }

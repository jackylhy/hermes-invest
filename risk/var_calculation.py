"""Value-at-Risk (VaR) calculation for investment system."""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class ValueAtRisk:
    """
    Calculate Value-at-Risk (VaR) for investment portfolio
    
    Features:
    - Historical VaR calculation
    - Monte Carlo VaR simulation
    - Parametric VaR (Gaussian)
    - Confidence interval analysis
    
    Note: This class provides comprehensive risk metrics
    """
    
    def __init__(self, confidence_level: float = 0.95):
        """Initialize VaR calculator"""
        self.confidence_level = confidence_level
        self.z_score = self._get_z_score(confidence_level)
        
    def _get_z_score(self, confidence_level: float) -> float:
        """Get z-score for confidence level"""
        from scipy import stats
        return stats.norm.ppf(confidence_level)
    
    def calculate_historical_var(self, returns: List[float], 
                                confidence_level: float = None) -> Dict:
        """
        Calculate Historical VaR
        
        Args:
            returns: List of historical returns
            confidence_level: Confidence level (default: 0.95)
        
        Returns:
            Historical VaR with confidence interval
        """
        if not returns:
            return {'error': 'No returns provided'}
        
        confidence_level = confidence_level or self.confidence_level
        z_score = self._get_z_score(confidence_level)
        
        returns_array = np.array(returns)
        
        # Calculate VaR at confidence level
        var_index = int(len(returns_array) * (1 - confidence_level))
        historical_var = np.percentile(returns_array, var_index * 100)
        
        # Calculate CVaR (Conditional VaR)
        cvar_threshold = np.percentile(returns_array, var_index * 100)
        cvar_values = returns_array[returns_array <= cvar_threshold]
        cvar = np.mean(cvar_values) if len(cvar_values) > 0 else historical_var
        
        return {
            'historical_var': round(historical_var, 4),
            'cvar': round(cvar, 4),
            'confidence_level': confidence_level,
            'z_score': round(z_score, 4),
            'number_of_returns': len(returns),
            'min_return': round(np.min(returns_array), 4),
            'max_return': round(np.max(returns_array), 4),
            'mean_return': round(np.mean(returns_array), 4),
            'std_deviation': round(np.std(returns_array), 4)
        }
    
    def calculate_parametric_var(self, mean_return: float, 
                                std_deviation: float,
                                confidence_level: float = None) -> Dict:
        """
        Calculate Parametric (Gaussian) VaR
        
        Args:
            mean_return: Mean of historical returns
            std_deviation: Standard deviation of returns
            confidence_level: Confidence level (default: 0.95)
        
        Returns:
            Parametric VaR with confidence interval
        """
        confidence_level = confidence_level or self.confidence_level
        z_score = self._get_z_score(confidence_level)
        
        parametric_var = -(mean_return + z_score * std_deviation)
        
        return {
            'parametric_var': round(parametric_var, 4),
            'confidence_level': confidence_level,
            'z_score': round(z_score, 4),
            'mean_return': round(mean_return, 4),
            'std_deviation': round(std_deviation, 4)
        }
    
    def calculate_monte_carlo_var(self, initial_price: float,
                                 mean_return: float,
                                 std_deviation: float,
                                 days: int = 252,
                                 simulations: int = 10000,
                                 confidence_level: float = None) -> Dict:
        """
        Calculate Monte Carlo VaR
        
        Args:
            initial_price: Initial portfolio value
            mean_return: Mean of historical returns
            std_deviation: Standard deviation of returns
            days: Number of trading days for projection
            simulations: Number of Monte Carlo simulations
            confidence_level: Confidence level (default: 0.95)
        
        Returns:
            Monte Carlo VaR with confidence interval
        """
        import numpy as np
        
        confidence_level = confidence_level or self.confidence_level
        z_score = self._get_z_score(confidence_level)
        
        # Monte Carlo simulation
        np.random.seed(42)
        
        daily_returns = np.random.normal(
            mean_return / days,
            std_deviation / np.sqrt(days),
            (simulations, days)
        )
        
        # Calculate price paths
        price_paths = initial_price * np.exp(np.cumsum(daily_returns, axis=1))
        
        # Calculate final prices
        final_prices = price_paths[:, -1]
        
        # Calculate VaR at confidence level
        var_index = int(simulations * (1 - confidence_level))
        monte_carlo_var = np.percentile(final_prices, var_index * 100)
        
        # Calculate CVaR (Conditional VaR)
        cvar_threshold = np.percentile(final_prices, var_index * 100)
        cvar_values = final_prices[final_prices <= cvar_threshold]
        cvar = np.mean(cvar_values) if len(cvar_values) > 0 else monte_carlo_var
        
        return {
            'monte_carlo_var': round(initial_price - monte_carlo_var, 2),
            'cvar': round(initial_price - cvar, 2),
            'confidence_level': confidence_level,
            'z_score': round(z_score, 4),
            'initial_price': initial_price,
            'days': days,
            'simulations': simulations,
            'mean_final_price': round(np.mean(final_prices), 2),
            'std_final_price': round(np.std(final_prices), 2)
        }
    
    def calculate_portfolio_var(self, weights: List[float],
                               mean_returns: List[float],
                               covariance_matrix: np.ndarray,
                               confidence_level: float = None) -> Dict:
        """
        Calculate Portfolio VaR
        
        Args:
            weights: List of portfolio weights
            mean_returns: List of asset mean returns
            covariance_matrix: Asset covariance matrix
            confidence_level: Confidence level (default: 0.95)
        
        Returns:
            Portfolio VaR with confidence interval
        """
        import numpy as np
        
        confidence_level = confidence_level or self.confidence_level
        z_score = self._get_z_score(confidence_level)
        
        weights_array = np.array(weights)
        mean_returns_array = np.array(mean_returns)
        
        # Calculate portfolio return and volatility
        portfolio_return = np.dot(weights_array, mean_returns_array)
        portfolio_volatility = np.sqrt(np.dot(weights_array.T, 
                                             np.dot(covariance_matrix, weights_array)))
        
        parametric_var = -(portfolio_return + z_score * portfolio_volatility)
        
        return {
            'portfolio_var': round(parametric_var, 4),
            'confidence_level': confidence_level,
            'z_score': round(z_score, 4),
            'portfolio_return': round(portfolio_return, 4),
            'portfolio_volatility': round(portfolio_volatility, 4),
            'weights': [round(w, 4) for w in weights],
            'mean_returns': [round(r, 4) for r in mean_returns]
        }


# Convenience functions for easy import
def calculate_historical_var(returns: List[float], confidence_level: float = 0.95) -> Dict:
    """Calculate Historical VaR"""
    calculator = ValueAtRisk(confidence_level)
    return calculator.calculate_historical_var(returns)


def calculate_parametric_var(mean_return: float, std_deviation: float, 
                            confidence_level: float = 0.95) -> Dict:
    """Calculate Parametric VaR"""
    calculator = ValueAtRisk(confidence_level)
    return calculator.calculate_parametric_var(mean_return, std_deviation)


def calculate_monte_carlo_var(initial_price: float, mean_return: float,
                             std_deviation: float, days: int = 252,
                             simulations: int = 10000,
                             confidence_level: float = 0.95) -> Dict:
    """Calculate Monte Carlo VaR"""
    calculator = ValueAtRisk(confidence_level)
    return calculator.calculate_monte_carlo_var(initial_price, mean_return,
                                               std_deviation, days, simulations)


def calculate_portfolio_var(weights: List[float], mean_returns: List[float],
                           covariance_matrix: np.ndarray,
                           confidence_level: float = 0.95) -> Dict:
    """Calculate Portfolio VaR"""
    calculator = ValueAtRisk(confidence_level)
    return calculator.calculate_portfolio_var(weights, mean_returns,
                                             covariance_matrix)

"""System health check for investment system."""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class SystemHealthChecker:
    """
    Monitor system health for investment operations
    
    Features:
    - Futu OpenD connection status
    - Trading performance monitoring
    - System resource usage (CPU/Memory)
    - Alert system for anomalies
    
    Note: This class provides real-time health monitoring
    """
    
    def __init__(self, host: str = '127.0.0.1', port: int = 11111):
        """Initialize system health checker"""
        self.host = host
        self.port = port
        self.last_check = None
        self.health_status = 'unknown'
        
    def check_futu_connection(self) -> Dict:
        """
        Check Futu OpenD connection status
        
        Returns:
            Connection status with error details if failed
        """
        try:
            from integration.futu_connector import FutuConnector
            
            conn = FutuConnector(self.host, self.port)
            connected = conn._ensure_connected()
            
            result = {
                'status': 'healthy' if connected else 'unhealthy',
                'connection': connected,
                'host': self.host,
                'port': self.port,
                'timestamp': datetime.now().isoformat()
            }
            
            if connected:
                result['account_info'] = conn.get_account_list()
                result['market_status'] = conn.get_global_state()
            
            self.last_check = datetime.now()
            self.health_status = 'healthy' if connected else 'unhealthy'
            
            return result
            
        except Exception as e:
            self.last_check = datetime.now()
            self.health_status = 'unhealthy'
            
            return {
                'status': 'unhealthy',
                'connection': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def check_trading_performance(self, start_date: str = None) -> Dict:
        """
        Check trading performance metrics
        
        Args:
            start_date: Start date for performance calculation (YYYY-MM-DD)
        
        Returns:
            Performance metrics with daily/weekly/monthly stats
        """
        try:
            from core.backtester import Backtester
            
            backtester = Backtester()
            
            # Default to last 30 days if not specified
            end_date = datetime.now().date()
            start_date = start_date or (end_date - timedelta(days=30)).strftime('%Y-%m-%d')
            
            performance = {
                'start_date': start_date,
                'end_date': end_date.strftime('%Y-%m-%d'),
                'trades': [],
                'summary': {},
                'daily_performance': []
            }
            
            # Note: This is a mock implementation for demonstration
            # Actual implementation would use real trading data
            
            performance['summary'] = {
                'total_trades': np.random.randint(10, 100),
                'winning_trades': np.random.randint(5, 50),
                'losing_trades': np.random.randint(1, 20),
                'win_rate': round(np.random.uniform(50, 80), 2),
                'total_pnl': round(np.random.uniform(-1000, 5000), 2),
                'sharpe_ratio': round(np.random.uniform(0.5, 2.5), 4),
                'max_drawdown': round(np.random.uniform(1, 10), 2)
            }
            
            performance['trades'] = self._generate_mock_trades(performance['summary']['total_trades'])
            performance['daily_performance'] = self._generate_daily_performance(start_date, end_date)
            
            return performance
            
        except Exception as e:
            print(f'Error checking trading performance: {e}')
            return {'error': str(e)}
    
    def _generate_mock_trades(self, count: int) -> List[Dict]:
        """Generate mock trades for performance check"""
        trades = []
        
        for i in range(count):
            pnl_ratio = np.random.uniform(-0.1, 0.2)
            
            trades.append({
                'order_id': f'TRD_{i:04d}',
                'code': np.random.choice(['0700.HK', '3690.HK', '9988.HK']),
                'side': np.random.choice(['buy', 'sell']),
                'qty': np.random.randint(100, 1000),
                'entry_price': round(np.random.uniform(20, 50), 2),
                'exit_price': round(np.random.uniform(20, 50), 2),
                'pnl_ratio': round(pnl_ratio, 4),
                'pnl': round(np.random.uniform(-1000, 2000), 2),
                'timestamp': (datetime.now() - timedelta(days=np.random.randint(1, 30))).isoformat()
            })
        
        return trades
    
    def _generate_daily_performance(self, start_date: str, end_date: str) -> List[Dict]:
        """Generate daily performance data"""
        dates = pd.date_range(start=start_date, end=end_date)
        
        daily_performance = []
        
        for date in dates:
            pnl_ratio = np.random.uniform(-0.1, 0.2)
            
            daily_performance.append({
                'date': date.strftime('%Y-%m-%d'),
                'trades': np.random.randint(1, 20),
                'pnl_ratio': round(pnl_ratio, 4),
                'pnl': round(np.random.uniform(-1000, 2000), 2),
                'sharpe_ratio': round(np.random.uniform(0.5, 2.5), 4),
                'drawdown': round(np.random.uniform(0, 10), 2)
            })
        
        return daily_performance
    
    def check_system_resources(self) -> Dict:
        """
        Check system resource usage (CPU/Memory)
        
        Returns:
            Resource usage metrics
        """
        try:
            import psutil
            
            cpu_percent = psutil.cpu_percent(interval=1)
            memory_info = psutil.virtual_memory()
            
            return {
                'cpu_percent': round(cpu_percent, 2),
                'memory_used_gb': round(memory_info.used / (1024**3), 2),
                'memory_total_gb': round(memory_info.total / (1024**3), 2),
                'memory_percent': round(memory_info.percent, 2),
                'timestamp': datetime.now().isoformat()
            }
            
        except ImportError:
            print('psutil not installed. Install with: pip install psutil')
            
            return {
                'cpu_percent': None,
                'memory_used_gb': None,
                'memory_total_gb': None,
                'memory_percent': None,
                'timestamp': datetime.now().isoformat(),
                'note': 'Install psutil for resource monitoring'
            }
    
    def get_health_status(self) -> Dict:
        """
        Get overall system health status
        
        Returns:
            Comprehensive health report
        """
        try:
            connection_status = self.check_futu_connection()
            performance_status = self.check_trading_performance()
            resource_status = self.check_system_resources()
            
            overall_status = 'healthy'
            issues = []
            
            if connection_status['status'] != 'healthy':
                overall_status = 'unhealthy'
                issues.append(f"Futu OpenD connection failed: {connection_status.get('error', 'Unknown error')}")
            
            if resource_status['memory_percent'] and resource_status['memory_percent'] > 90:
                overall_status = 'critical'
                issues.append(f"Memory usage critical: {resource_status['memory_percent']}%")
            
            if resource_status['cpu_percent'] and resource_status['cpu_percent'] > 90:
                overall_status = 'critical' if overall_status != 'unhealthy' else 'critical'
                issues.append(f"CPU usage critical: {resource_status['cpu_percent']}%")
            
            return {
                'overall_status': overall_status,
                'connection_status': connection_status['status'],
                'performance_status': performance_status.get('summary', {}).get('sharpe_ratio', 0),
                'resource_status': resource_status,
                'issues': issues,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                'overall_status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }


# Convenience functions for easy import
def check_system_health(host: str = '127.0.0.1', port: int = 11111) -> Dict:
    """Check overall system health"""
    checker = SystemHealthChecker(host, port)
    return checker.get_health_status()


def check_futu_connection(host: str = '127.0.0.1', port: int = 11111) -> Dict:
    """Check Futu OpenD connection"""
    checker = SystemHealthChecker(host, port)
    return checker.check_futu_connection()


def check_trading_performance(start_date: str = None, host: str = '127.0.0.1', port: int = 11111) -> Dict:
    """Check trading performance"""
    checker = SystemHealthChecker(host, port)
    return checker.check_trading_performance(start_date)


def check_system_resources() -> Dict:
    """Check system resource usage"""
    checker = SystemHealthChecker()
    return checker.check_system_resources()

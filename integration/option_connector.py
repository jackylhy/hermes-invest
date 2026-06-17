"""Option connector for Futu OpenD API."""
import futu as ft
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from integration.futu_connector import FutuOpenDConnector

# 標準輸出欄位（API 失敗時返回空 DataFrame）
_STANDARD_COLUMNS = [
    'code', 'name', 'lot_size', 'option_type', 'strike_price',
    'expiry_date', 'last_price', 'bid_price', 'ask_price',
    'volume', 'open_interest', 'implied_volatility',
    'delta', 'gamma', 'theta', 'vega', 'stock_price', 'timestamp'
]


class OptionConnector(FutuOpenDConnector):
    """Connect to Futu OpenD for option trading."""

    def __init__(self, host: str = '127.0.0.1', port: int = 11111):
        super().__init__(host, port)

    def _ensure_connected(self) -> bool:
        """Ensure quote context is available (auto-connect if needed)."""
        if self.quote_ctx is not None and self.connected:
            return True
        return self.connect()

    def get_option_chain(self, underlying: str, option_type: str = 'all',
                        start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Get option chain for underlying stock via Futu OpenD API.

        Args:
            underlying: Stock code (e.g., 'HK.00700')
            option_type: 'CALL', 'PUT', or 'ALL'
            start_date: Start date for options (YYYY-MM-DD)
            end_date: End date for options (YYYY-MM-DD)

        Returns:
            DataFrame with option chain data (real data from OpenD)
        """
        try:
            self._ensure_connected()

            if self.quote_ctx is None:
                print(f"⚠️ Quote context not available for {underlying}")
                return pd.DataFrame(columns=_STANDARD_COLUMNS)

            # Convert option_type to Futu enum
            if option_type.upper() == 'CALL':
                ft_option_type = ft.OptionType.CALL
            elif option_type.upper() == 'PUT':
                ft_option_type = ft.OptionType.PUT
            else:
                ft_option_type = ft.OptionType.ALL

            # Default date range: today → 90 days
            if start_date is None:
                start_date = datetime.now().strftime('%Y-%m-%d')
            if end_date is None:
                end_date = (datetime.now() + timedelta(days=90)).strftime('%Y-%m-%d')

            # Call Futu OpenD API
            ret, data = self.quote_ctx.get_option_chain(
                code=underlying,
                start=start_date,
                end=end_date,
                option_type=ft_option_type,
                option_cond_type=ft.OptionCondType.ALL
            )

            if ret != 0 or data is None or len(data) == 0:
                print(f"⚠️ get_option_chain({underlying}) returned empty or error: {data if ret != 0 else 'empty'}")
                return pd.DataFrame(columns=_STANDARD_COLUMNS)

            # Rename/map Futu columns to our standard schema
            column_map = {
                'code': 'code',
                'name': 'name',
                'lot_size': 'lot_size',
                'option_type': 'option_type',
                'strike_price': 'strike_price',
                'strike_time': 'expiry_date',
            }
            # Keep all available columns from Futu
            result = data.rename(columns=column_map)
            result['timestamp'] = datetime.now().isoformat()

            # Ensure all standard columns exist
            for col in _STANDARD_COLUMNS:
                if col not in result.columns:
                    result[col] = None

            return result[_STANDARD_COLUMNS]

        except Exception as e:
            print(f'Error getting option chain for {underlying}: {e}')
            return pd.DataFrame(columns=_STANDARD_COLUMNS)

    def place_option_order(self, code: str, qty: int, price: float = None,
                          order_type: str = 'market', side: str = 'buy') -> Dict:
        """Place option order via Futu OpenD."""
        try:
            self._ensure_connected()
            if self.order_ctx is None:
                self.connect_trade()

            if self.order_ctx is None:
                return {'error': 'Trade context not available'}

            trd_side = ft.TrdSide.BUY if side == 'buy' else ft.TrdSide.SELL
            trd_env = ft.TrdEnv.REAL

            if order_type == 'market' or price is None:
                ret, data = self.order_ctx.place_order(
                    price=0,
                    qty=qty,
                    code=code,
                    trd_side=trd_side,
                    trd_env=trd_env,
                    order_type=ft.OrderType.MARKET,
                )
            else:
                ret, data = self.order_ctx.place_order(
                    price=price,
                    qty=qty,
                    code=code,
                    trd_side=trd_side,
                    trd_env=trd_env,
                    order_type=ft.OrderType.NORMAL,
                )

            if ret != 0:
                return {'error': f'Order failed: {data}', 'status': 'FAILED'}

            return {
                'order_id': data.get('order_id', f'OPT_{datetime.now().strftime("%Y%m%d%H%M%S")}'),
                'code': code,
                'side': side,
                'qty': qty,
                'price': price,
                'order_type': order_type,
                'status': 'SUBMITTED',
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            print(f'Error placing option order: {e}')
            return {'error': str(e)}

    def get_option_positions(self) -> List[Dict]:
        """Get option positions via Futu OpenD."""
        try:
            self._ensure_connected()
            if self.order_ctx is None:
                self.connect_trade()

            positions = self.get_position()  # Inherited from FutuOpenDConnector
            # Filter for options only
            option_positions = [
                p for p in positions
                if 'option' in str(p.get('code', '')).lower() or p.get('type') in ('call', 'put')
            ]
            return option_positions

        except Exception as e:
            print(f'Error getting option positions: {e}')
            return []

    def close_option_position(self, code: str, qty: int = None) -> Dict:
        """Close option position by placing opposing order."""
        try:
            self._ensure_connected()
            if self.order_ctx is None:
                self.connect_trade()

            if qty is None:
                qty = 1  # close all; actual qty determined by position API

            ret, data = self.order_ctx.place_order(
                price=0,
                qty=qty,
                code=code,
                trd_side=ft.TrdSide.SELL,
                trd_env=ft.TrdEnv.REAL,
                order_type=ft.OrderType.MARKET,
            )

            if ret != 0:
                return {'error': f'Close position failed: {data}'}

            return {
                'code': code,
                'qty': qty,
                'side': 'sell',
                'status': 'FILLED' if ret == 0 else 'FAILED',
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            print(f'Error closing option position: {e}')
            return {'error': str(e)}

    def calculate_option_greeks(self, code: str, underlying_price: float,
                                strike_price: float, days_to_expiry: int,
                                option_type: str, volatility: float) -> Dict:
        """Calculate option Greeks using Black-Scholes."""
        try:
            T = days_to_expiry / 365.0

            if T <= 0:
                return {'code': code, 'delta': 0.0, 'gamma': 0.0, 'theta': 0.0, 'vega': 0.0,
                        'timestamp': datetime.now().isoformat()}

            d1 = (np.log(underlying_price / strike_price) +
                  (0.5 * volatility ** 2) * T) / (volatility * np.sqrt(T))
            d2 = d1 - volatility * np.sqrt(T)

            if option_type == 'call':
                delta = self._norm_cdf(d1)
                theta = (
                    -underlying_price * self._norm_pdf(d1) * volatility / (2 * np.sqrt(T))
                    - strike_price * np.exp(-0.02 * T) * self._norm_cdf(d2) * 0.01
                ) / 365
            else:
                delta = self._norm_cdf(d1) - 1
                theta = (
                    -underlying_price * self._norm_pdf(d1) * volatility / (2 * np.sqrt(T))
                    + strike_price * np.exp(-0.02 * T) * self._norm_cdf(-d2) * 0.01
                ) / 365

            gamma = self._norm_pdf(d1) / (underlying_price * volatility * np.sqrt(T))
            vega = underlying_price * np.sqrt(T) * self._norm_pdf(d1) / 100

            return {
                'code': code,
                'delta': round(delta, 4),
                'gamma': round(gamma, 6),
                'theta': round(theta, 4),
                'vega': round(vega, 4),
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            print(f'Error calculating Greeks: {e}')
            return {'error': str(e)}

    def _norm_cdf(self, x: float) -> float:
        """Standard normal cumulative distribution function."""
        from math import erf
        return 0.5 * (1 + erf(x / np.sqrt(2)))

    def _norm_pdf(self, x: float) -> float:
        """Standard normal probability density function."""
        return np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)


# Convenience functions for easy import
def create_option_connector(host: str = '127.0.0.1', port: int = 11111) -> OptionConnector:
    """Create option connector instance."""
    return OptionConnector(host, port)


def get_option_chain(underlying: str, option_type: str = 'all',
                    start_date: str = None, end_date: str = None,
                    host: str = '127.0.0.1', port: int = 11111) -> pd.DataFrame:
    """Get option chain for underlying stock."""
    connector = OptionConnector(host, port)
    return connector.get_option_chain(underlying, option_type, start_date, end_date)


def place_option_order(code: str, qty: int, price: float = None,
                      order_type: str = 'market', side: str = 'buy',
                      host: str = '127.0.0.1', port: int = 11111) -> Dict:
    """Place option order."""
    connector = OptionConnector(host, port)
    return connector.place_option_order(code, qty, price, order_type, side)

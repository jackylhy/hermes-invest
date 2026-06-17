"""
Hermes Invest Trading Execution Module
Live trading integration with Futu OpenD
"""
import sys
from typing import Dict, Optional, Tuple
from datetime import datetime
from utils.logger import setup_logger

logger = setup_logger("execution")

try:
    from futu import OpenQuoteContext, TradeContext, TradeOrder
    FUTU_AVAILABLE = True
except ImportError:
    logger.warning("Futu SDK not installed, trading disabled")
    FUTU_AVAILABLE = False


class TradingExecutor:
    """
    Live Trading Executor with Futu OpenD
    
    Features:
    - Market orders, limit orders
    - Position management
    - Order tracking
    """
    
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 11111,
        env_type: int = 0  # 0=Simulate, 1=Real
    ):
        """Initialize trading connection"""
        self.host = host
        self.port = port
        self.env_type = env_type
        
        # Trading context (for trading operations)
        self.trade_ctx: Optional[TradeContext] = None
        
        # Quote context (for market data)
        self.quote_ctx: Optional[OpenQuoteContext] = None
        
        # Order cache
        self.orders: Dict[str, Dict] = {}
        
        logger.info(
            f"TradingExecutor initialized "
            f"(Host={host}, Port={port}, Env={'Real' if env_type == 1 else 'Simulate'})"
        )
        
        # Try to connect
        self._connect()
    
    def _connect(self):
        """Connect to Futu OpenD"""
        if not FUTU_AVAILABLE:
            logger.error("Futu SDK not available")
            return False
        
        try:
            # Connect to quote context
            self.quote_ctx = OpenQuoteContext(
                host=self.host, 
                port=self.port
            )
            
            # Test connection
            ret, data = self.quote_ctx.get_stock_basicinfo(
                market=1,  # HK
                stock_type=1  # Stock
            )
            
            if ret != 0:
                logger.error(f"Quote connection failed: {data}")
                return False
            
            # Connect to trade context (only for real trading)
            if self.env_type == 1:
                # Get trading password from config
                import os
                trading_password = os.environ.get('FUTU_TRADING_PASSWORD')
                
                self.trade_ctx = TradeContext(
                    host=self.host,
                    port=self.port,
                    trd_env=1,  # 1=Real trading
                    trd_auth_app='your-app-id',  # Replace with your app ID
                    trd_auth_cert='your-cert'  # Replace with your cert
                )
            
            logger.info("Connected to Futu OpenD")
            return True
            
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return False
    
    def _ensure_connected(self) -> bool:
        """Ensure connection is active"""
        if not FUTU_AVAILABLE:
            logger.error("Futu SDK not available")
            return False
        
        if self.quote_ctx is None:
            logger.error("Quote context not initialized")
            return False
        
        # Test connection
        ret, _ = self.quote_ctx.get_stock_basicinfo(
            market=1,  # HK
            stock_type=1  # Stock
        )
        
        if ret != 0:
            logger.warning("Connection lost, attempting reconnect")
            return self._connect()
        
        return True
    
    def get_account_list(self) -> Optional[list]:
        """Get account list"""
        if not self._ensure_connected():
            return None
        
        try:
            ret, data = self.trade_ctx.acc_list_query()
            
            if ret == 0:
                return data
            else:
                logger.error(f"Failed to get account list: {data}")
                return None
                
        except Exception as e:
            logger.error(f"Error getting account list: {e}")
            return None
    
    def get_position_list(
        self, 
        trd_env: int = 1
    ) -> Optional[list]:
        """Get position list"""
        if not self._ensure_connected():
            return None
        
        try:
            ret, data = self.trade_ctx.position_list_query(
                trd_env=trd_env
            )
            
            if ret == 0:
                return data
            else:
                logger.error(f"Failed to get position list: {data}")
                return None
                
        except Exception as e:
            logger.error(f"Error getting position list: {e}")
            return None
    
    def get_order_list(
        self, 
        trd_env: int = 1,
        order_status_filter: str = "ALL"
    ) -> Optional[list]:
        """Get order list"""
        if not self._ensure_connected():
            return None
        
        try:
            ret, data = self.trade_ctx.order_list_query(
                trd_env=trd_env,
                order_status_filter=order_status_filter
            )
            
            if ret == 0:
                return data
            else:
                logger.error(f"Failed to get order list: {data}")
                return None
                
        except Exception as e:
            logger.error(f"Error getting order list: {e}")
            return None
    
    def place_order(
        self,
        ticker: str,
        quantity: int,
        price: Optional[float] = None,
        order_type: int = 1,  # 1=Market, 2=Limit
        trd_env: int = 1,
        note: str = ""
    ) -> Tuple[bool, Optional[str]]:
        """
        Place a trading order
        
        :param ticker: e.g., '0700.HK'
        :param quantity: Number of shares
        :param price: Price for limit order (None for market order)
        :param order_type: 1=Market, 2=Limit
        :param trd_env: 0=Simulate, 1=Real
        :param note: Order note
        :return: (success, order_id)
        """
        if not self._ensure_connected():
            logger.error("Not connected to trading system")
            return False, None
        
        try:
            # Parse ticker
            code = ticker.replace('.', '.')
            
            # Prepare order parameters
            order_params = {
                'code': code,
                'qty': quantity,
                'trd_env': trd_env
            }
            
            if order_type == 2 and price is not None:
                order_params['price'] = price
                logger.info(
                    f"Placing LIMIT order: "
                    f"{ticker} x {quantity} @ HKD {price:.2f}"
                )
            else:
                logger.info(
                    f"Placing MARKET order: "
                    f"{ticker} x {quantity}"
                )
            
            # Place the order
            ret, data = self.trade_ctx.place_order(
                **order_params
            )
            
            if ret == 0:
                order_id = data.get('order_id')
                logger.info(f"Order placed successfully: {order_id}")
                
                # Cache order
                self.orders[order_id] = {
                    'ticker': ticker,
                    'quantity': quantity,
                    'price': price,
                    'order_type': order_type,
                    'timestamp': datetime.now().isoformat(),
                    'status': 'SUBMITTED'
                }
                
                return True, str(order_id)
            else:
                logger.error(f"Order placement failed: {data}")
                return False, None
                
        except Exception as e:
            logger.error(f"Error placing order: {e}")
            return False, None
    
    def cancel_order(
        self,
        order_id: str
    ) -> Tuple[bool, Optional[str]]:
        """Cancel an order"""
        if not self._ensure_connected():
            logger.error("Not connected to trading system")
            return False, None
        
        try:
            ret, data = self.trade_ctx.modify_order(
                modify_order_op=2,  # 2=Cancel
                order_id=int(order_id)
            )
            
            if ret == 0:
                logger.info(f"Order {order_id} cancelled")
                
                # Update order status
                if order_id in self.orders:
                    self.orders[order_id]['status'] = 'CANCELLED'
                
                return True, None
            else:
                logger.error(f"Failed to cancel order: {data}")
                return False, None
                
        except Exception as e:
            logger.error(f"Error cancelling order: {e}")
            return False, None
    
    def get_stock_price(
        self,
        ticker: str
    ) -> Optional[Dict]:
        """Get current stock price"""
        if not self._ensure_connected():
            return None
        
        try:
            # Parse ticker
            code = ticker.replace('.', '.')
            
            ret, data = self.quote_ctx.market_snapshot(
                stock_code_list=[code]
            )
            
            if ret == 0 and len(data) > 0:
                stock_data = data.iloc[0]
                
                price_info = {
                    'ticker': ticker,
                    'last_price': float(stock_data.get('last_price', 0)),
                    'bid_price': float(stock_data.get('bid_price', 0)),
                    'ask_price': float(stock_data.get('ask_price', 0)),
                    'volume': int(stock_data.get('volume', 0)),
                    'timestamp': stock_data.get('timestamp')
                }
                
                return price_info
            else:
                logger.error(f"Failed to get stock price: {data}")
                return None
                
        except Exception as e:
            logger.error(f"Error getting stock price: {e}")
            return None
    
    def get_stock_basic_info(
        self,
        ticker: str
    ) -> Optional[Dict]:
        """Get stock basic information"""
        if not self._ensure_connected():
            return None
        
        try:
            # Parse ticker
            code = ticker.replace('.', '.')
            
            ret, data = self.quote_ctx.stock_basicinfo(
                market=1,  # HK
                stock_type=1,  # Stock
                code_list=[code]
            )
            
            if ret == 0 and len(data) > 0:
                stock_info = data.iloc[0]
                
                info = {
                    'code': ticker,
                    'name': stock_info.get('stock_name', ''),
                    'market_val': float(stock_info.get('total_market_val', 0)),
                    'pe_ratio': float(stock_info.get('pe_ratio', 0)),
                    'pb_ratio': float(stock_info.get('pb_ratio', 0))
                }
                
                return info
            else:
                logger.error(f"Failed to get stock info: {data}")
                return None
                
        except Exception as e:
            logger.error(f"Error getting stock info: {e}")
            return None
    
    def calculate_order_quantity(
        self,
        ticker: str,
        amount_hkd: float
    ) -> int:
        """Calculate quantity for a given HKD amount"""
        price_info = self.get_stock_price(ticker)
        
        if price_info is None:
            logger.error(f"Cannot calculate quantity for {ticker}")
            return 0
        
        # Get current price
        current_price = price_info['last_price']
        
        if current_price == 0:
            logger.error(f"Invalid price for {ticker}")
            return 0
        
        # Calculate quantity (1 lot = 100 shares for HK stocks)
        # Round to nearest lot
        quantity = int(amount_hkd / current_price / 100) * 100
        
        # Minimum 1 lot
        if quantity < 100:
            quantity = 100
        
        logger.info(
            f"Amount HKD {amount_hkd:.2f} -> "
            f"Quantity: {quantity} shares "
            f"(at HKD {current_price:.2f})"
        )
        
        return quantity
    
    def get_account_balance(
        self,
        trd_env: int = 1
    ) -> Optional[Dict]:
        """Get account balance"""
        if not self._ensure_connected():
            return None
        
        try:
            ret, data = self.trade_ctx.acc_list_query(
                trd_env=trd_env
            )
            
            if ret == 0 and len(data) > 0:
                account = data.iloc[0]
                
                balance = {
                    'cash': float(account.get('cash', 0)),
                    'total_asset': float(account.get('total_asset', 0)),
                    'power': float(account.get('power', 0)),
                    'available_cash': float(account.get('available_cash', 0))
                }
                
                return balance
            else:
                logger.error(f"Failed to get account balance: {data}")
                return None
                
        except Exception as e:
            logger.error(f"Error getting account balance: {e}")
            return None


class PositionManager:
    """Position management utility"""
    
    def __init__(self, trading_executor: TradingExecutor):
        self.executor = trading_executor
    
    def get_current_positions(
        self,
        trd_env: int = 1
    ) -> Dict[str, Dict]:
        """Get current positions"""
        positions_list = self.executor.get_position_list(trd_env=trd_env)
        
        if positions_list is None:
            return {}
        
        # Convert to dictionary
        positions = {}
        
        for _, row in positions_list.iterrows():
            ticker = row['code']
            
            # Remove market prefix (e.g., 'HK.0700' -> '0700.HK')
            ticker_formatted = ticker.replace('.', '.')
            
            positions[ticker_formatted] = {
                'quantity': int(row.get('qty', 0)),
                'cost_price': float(row.get('cost_price', 0)),
                'current_price': float(row.get('price', 0)),
                'market_value': float(row.get('market_val', 0)),
                'profit_loss': float(row.get('profit', 0))
            }
        
        return positions
    
    def calculate_total_position_value(
        self,
        trd_env: int = 1
    ) -> float:
        """Calculate total position value"""
        positions = self.get_current_positions(trd_env=trd_env)
        
        total_value = 0
        for ticker, info in positions.items():
            total_value += info['market_value']
        
        return total_value
    
    def calculate_position_percentage(
        self,
        ticker: str,
        trd_env: int = 1
    ) -> float:
        """Calculate percentage of portfolio for a ticker"""
        positions = self.get_current_positions(trd_env=trd_env)
        
        if ticker not in positions:
            return 0.0
        
        ticker_value = positions[ticker]['market_value']
        
        # Get account balance
        balance = self.executor.get_account_balance(trd_env=trd_env)
        
        if balance is None:
            return 0.0
        
        total_asset = balance['total_asset']
        
        if total_asset == 0:
            return 0.0
        
        percentage = ticker_value / total_asset
        return percentage


def run_backtest(
    ticker: str,
    quantity: int,
    entry_price: float,
    exit_price: Optional[float] = None
) -> Dict:
    """Simulate a single trade for backtesting"""
    
    # Calculate costs
    entry_cost = quantity * entry_price
    
    # HK fees (0.13% + min HKD 2)
    entry_commission = max(entry_cost * 0.0013, 2.0)
    
    # Total entry cost
    total_entry = entry_cost + entry_commission
    
    if exit_price is None:
        # No exit yet
        results = {
            'entry_date': datetime.now().isoformat(),
            'entry_price': entry_price,
            'quantity': quantity,
            'total_cost': total_entry
        }
        
        return results
    
    # Calculate exit
    exit_revenue = quantity * exit_price
    exit_commission = max(exit_revenue * 0.0013, 2.0)
    
    # Total exit revenue
    total_exit = exit_revenue - exit_commission
    
    # Calculate profit/loss
    profit_loss = total_exit - total_entry
    profit_loss_pct = (profit_loss / total_entry) * 100
    
    results = {
        'entry_date': datetime.now().isoformat(),
        'entry_price': entry_price,
        'exit_price': exit_price,
        'quantity': quantity,
        'total_cost': total_entry,
        'total_revenue': total_exit,
        'profit_loss': profit_loss,
        'profit_loss_pct': profit_loss_pct
    }
    
    logger.info(
        f"Backtest Trade Results: "
        f"Profit/Loss: HKD {profit_loss:.2f} "
        f"({profit_loss_pct:.2f}%)"
    )
    
    return results

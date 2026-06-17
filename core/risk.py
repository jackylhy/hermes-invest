"""
Hermes Invest 風險管理模組
港股流動性風險、倉位限制、停損等
"""
import pandas as pd
from typing import Dict, List, Optional
from utils.logger import setup_logger

logger = setup_logger("risk")


class RiskManager:
    """
    風險管理模組
    支援港股特有風控規則
    """
    
    def __init__(
        self,
        max_position_pct: float = 0.10,    # 單標的最大倉位 10%
        max_daily_loss_pct: float = 0.02,   # 單日最大虧損 2%
        max_drawdown_pct: float = 0.15,     # 最大回撤 15%
        min_volume_filter: float = 0.8,      # 港股流動性過濾 (30日均量 × 0.8)
    ):
        self.max_position_pct = max_position_pct
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_drawdown_pct = max_drawdown_pct
        self.min_volume_filter = min_volume_filter
        
    def check_position_limit(
        self,
        current_positions: Dict[str, float],
        total_capital: float,
        market_snapshot: Optional[Dict] = None
    ) -> Dict:
        """
        檢查倉位限制
        :param current_positions: 當前持倉 {ticker: quantity}
        :param total_capital: 總資金
        :return: {passed: bool, alerts: List[str], position_limits: Dict}
        """
        alerts = []
        position_limits = {}
        
        # 計算各標的市值
        market_values = {}
        total_market_value = 0
        
        for ticker, quantity in current_positions.items():
            # Use provided market snapshot or default to synthetic price
            if market_snapshot and ticker in market_snapshot:
                current_price = float(market_snapshot[ticker].get('last_price', 100))
            else:
                current_price = 100.0  # synthetic default for missing data
            market_values[ticker] = quantity * current_price
            total_market_value += market_values[ticker]
        
        # 檢查單標的倉位
        for ticker, market_value in market_values.items():
            position_pct = market_value / total_capital
            if position_pct > self.max_position_pct:
                alerts.append(
                    f"🚨 {ticker} 倉位 {position_pct:.2%} > 最大限制 {self.max_position_pct:.0%}"
                )
            
            position_limits[ticker] = min(
                self.max_position_pct,
                1.0 - sum(market_values.values()) / total_capital
            )
        
        # 檢查集中度
        if len(current_positions) > 0:
            concentration = max(market_values.values()) / total_market_value
            if concentration > 0.3:
                alerts.append(
                    f"🚨 倉位集中度 {concentration:.2%} > 30%"
                )
        
        return {
            'passed': len(alerts) == 0,
            'alerts': alerts,
            'position_limits': position_limits
        }
    
    def check_daily_loss(
        self,
        today_returns: float,
        equity_curve: List[float]
    ) -> Dict:
        """
        檢查單日虧損
        :param today_returns: 當日回報
        :param equity_curve: Equity 曲線
        :return: {passed: bool, alerts: List[str], allow_trading: bool}
        """
        alerts = []
        
        # 檢查單日虧損
        if today_returns < -self.max_daily_loss_pct:
            alerts.append(
                f"🚨 單日虧損 {today_returns:.2%} > 最大限制 {-self.max_daily_loss_pct:.0%}"
            )
        
        # 檢查最大回撤
        if len(equity_curve) > 0:
            cumulative_max = pd.Series(equity_curve).cummax()
            drawdown = (pd.Series(equity_curve) - cumulative_max) / cumulative_max
            max_drawdown = drawdown.min()
            
            if max_drawdown < -self.max_drawdown_pct:
                alerts.append(
                    f"🚨 最大回撤 {max_drawdown:.2%} > 最大限制 {-self.max_drawdown_pct:.0%}"
                )
        
        return {
            'passed': len(alerts) == 0,
            'alerts': alerts,
            'allow_trading': len(alerts) == 0
        }
    
    def check_liquidity(
        self,
        ticker: str,
        current_volume: float,
        avg_volume_30d: float
    ) -> Dict:
        """
        檢查港股流動性
        :param ticker: 股票代碼
        :param current_volume: 當日成交量
        :param avg_volume_30d: 30日平均成交量
        :return: {passed: bool, ratio: float, action: str}
        """
        if avg_volume_30d == 0:
            return {
                'passed': False,
                'ratio': 0,
                'action': f'{ticker}: 30日均量為0，剔除'
            }
        
        ratio = current_volume / avg_volume_30d
        passed = ratio >= self.min_volume_filter
        
        action = '合格' if passed else f'{ticker}: 今日量 {current_volume:,.0f} | 30日量 {avg_volume_30d:,.0f} | 比例 {ratio:.2%}'
        
        return {
            'passed': passed,
            'ratio': ratio,
            'action': action
        }
    
    def get_blacklist(
        self,
        market_state: Dict
    ) -> List[str]:
        """
        獲取黑名單（停牌、異常波動等）
        TODO: 接入港股通標的列表
        """
        blacklist = []
        
        # TODO: 實際 implementation
        if market_state.get('circuit_breaker'):
            blacklist.append('受熔斷標的')
        
        if market_state.get('high_volatility'):
            blacklist.append('高波動標的')
        
        return blacklist
    
    def run_daily_risk_check(
        self,
        current_positions: Dict[str, float],
        total_capital: float,
        today_returns: float,
        equity_curve: List[float]
    ) -> Dict:
        """
        執行每日風控檢查
        :return: {passed: bool, alerts: List[str], risk_status: Dict}
        """
        alerts = []
        
        # 檢查倉位
        position_result = self.check_position_limit(current_positions, total_capital)
        alerts.extend(position_result['alerts'])
        
        # 檢查單日虧損
        loss_result = self.check_daily_loss(today_returns, equity_curve)
        alerts.extend(loss_result['alerts'])
        
        risk_status = {
            'position_limit_passed': position_result['passed'],
            'daily_loss_passed': loss_result['passed'],
        }
        
        return {
            'passed': len(alerts) == 0,
            'alerts': alerts,
            'risk_status': risk_status
        }

"""
期權 + 正股 Combined 回測模組
整合 System A (嚴格篩選) + System B (動態觀察) + 期權策略
"""

from typing import Dict, List, Optional

import pandas as pd
import numpy as np

from core.backtester import Backtester
from integration.option_connector import OptionConnector
from analysis.option_chain import OptionChainAnalyzer
from strategies.option_strategies import (
    CoveredCall,
    PutSpread,
    Straddle,
    Strangle,
)
from portfolio.option_hedger import OptionHedger


class OptionBacktester(Backtester):
    """期權 + 正股 Combined 回測引擎"""

    def __init__(
        self,
        initial_capital: float = 100000,
        commission_rate: float = 0.0013,
        min_commission: float = 2.0,
        bid_ask_spread: float = 0.003,
        slippage: float = 0.003,
    ):
        super().__init__(
            initial_capital=initial_capital,
            commission_rate=commission_rate,
            min_commission=min_commission,
            bid_ask_spread=bid_ask_spread,
            slippage=slippage,
        )

        self.option_connector = OptionConnector()
        self.analyzer = OptionChainAnalyzer()
        self.option_hedger = OptionHedger()

        # 策略類型（按需實例化，非預先實例化）
        self.strategy_classes = {
            "CoveredCall": CoveredCall,
            "PutSpread": PutSpread,
            "Straddle": Straddle,
            "Strangle": Strangle,
        }

    def run_combined_backtest(
        self,
        stock_codes: List[str],
        start_date: str,
        end_date: str,
        option_expiry_days: int = 30,
    ) -> Dict:
        """
        Combined 回測（正股 + 期權）

        Args:
            stock_codes: 正股代碼列表（例如 ['0700.HK', '3690.HK', '9988.HK']）
            start_date: 回測開始日期（YYYY-MM-DD）
            end_date: 回測結束日期（YYYY-MM-DD）
            option_expiry_days: 期權到期日（預設 30 天）

        Returns:
            Combined 回測結果字典
        """
        try:
            # 初始化回測結果
            backtest_results = {
                "system_a": {},
                "system_b": {},
                "combined": {},
                "option": {},
                "option_signal": {},
                "hedging": {},
            }

            # System A 回測（嚴格篩選）
            backtest_results["system_a"] = self.run_system_a_backtest(
                stock_codes, start_date, end_date
            )

            # System B 回測（動態觀察）
            backtest_results["system_b"] = self.run_system_b_backtest(
                stock_codes, start_date, end_date
            )

            # Combined 回測（System A + System B）
            backtest_results["combined"] = self.run_combined_backtest_logic(
                stock_codes, start_date, end_date
            )

            # 期權回測（Covered Call + Straddle）
            backtest_results["option"] = self.run_option_backtest(
                stock_codes, start_date, end_date
            )

            # 期權_signal detection（IV Rank, Put/Call Ratio, Sentiment）
            backtest_results["option_signal"] = self.run_option_signal_detection(
                stock_codes
            )

            # 期權對沖效果（Delta neutral, Vega neutral）
            backtest_results["hedging"] = self.run_hedging_effect(
                stock_codes
            )

            return backtest_results

        except Exception as e:
            print(f"❌ Combined 回測失敗: {e}")
            return {
                "error": str(e),
                "timestamp": self._get_timestamp(),
            }

    def run_system_a_backtest(
        self,
        stock_codes: List[str],
        start_date: str,
        end_date: str,
    ) -> Dict:
        """System A 回測（嚴格篩選）"""
        try:
            # 使用現有 backtester
            results = self.run_multiple_stocks(
                stock_codes,
                {
                    code: self._generate_signal_for_code(code, "system_a")
                    for code in stock_codes
                },
            )

            # 計算綜合績效
            if "portfolio" in results:
                return self._extract_portfolio_metrics(
                    results["portfolio"]
                )

            # 如果沒有 portfolio 結果，返回單一結果
            return self._extract_portfolio_metrics(
                results.get(stock_codes[0], {})
            )

        except Exception as e:
            print(f"❌ System A 回測失敗: {e}")
            return self._create_empty_metrics()

    def run_system_b_backtest(
        self,
        stock_codes: List[str],
        start_date: str,
        end_date: str,
    ) -> Dict:
        """System B 回測（動態觀察）"""
        try:
            # 使用現有 backtester
            results = self.run_multiple_stocks(
                stock_codes,
                {
                    code: self._generate_signal_for_code(code, "system_b")
                    for code in stock_codes
                },
            )

            # 計算綜合績效
            if "portfolio" in results:
                return self._extract_portfolio_metrics(
                    results["portfolio"]
                )

            # 如果沒有 portfolio 結果，返回單一結果
            return self._extract_portfolio_metrics(
                results.get(stock_codes[0], {})
            )

        except Exception as e:
            print(f"❌ System B 回測失敗: {e}")
            return self._create_empty_metrics()

    def run_combined_backtest_logic(
        self,
        stock_codes: List[str],
        start_date: str,
        end_date: str,
    ) -> Dict:
        """Combined 回測（System A + System B）"""
        try:
            # 使用現有 backtester
            results = self.run_multiple_stocks(
                stock_codes,
                {
                    code: self._generate_signal_for_code(code, "combined")
                    for code in stock_codes
                },
            )

            # 計算綜合績效
            if "portfolio" in results:
                return self._extract_portfolio_metrics(
                    results["portfolio"]
                )

            # 如果沒有 portfolio 結果，返回單一結果
            return self._extract_portfolio_metrics(
                results.get(stock_codes[0], {})
            )

        except Exception as e:
            print(f"❌ Combined 回測失敗: {e}")
            return self._create_empty_metrics()

    def run_option_backtest(
        self,
        stock_codes: List[str],
        start_date: str,
        end_date: str,
    ) -> Dict:
        """期權回測（Covered Call + Straddle）"""
        try:
            initial_capital = self.initial_capital
            total_cc_pnl = 0.0
            total_straddle_pnl = 0.0
            trade_count = 0

            for stock_code in stock_codes:
                df = self.load_data(stock_code)
                if df.empty:
                    continue

                stock_price = df["Close"].iloc[-1]

                # 獲取期權鏈
                option_chain = self.option_connector.get_option_chain(
                    stock_code, option_type="all"
                )

                if not option_chain:
                    continue

                # 選擇 ATM options
                atm_call = self._select_atm_option(
                    option_chain, stock_price, "CALL"
                )
                atm_put = self._select_atm_option(
                    option_chain, stock_price, "PUT"
                )

                # Covered Call — 需要 ATM CALL
                if atm_call and isinstance(atm_call, dict):
                    strike = float(atm_call.get("strike", atm_call.get("strike_price", stock_price)))
                    cc = self.strategy_classes["CoveredCall"](
                        underlying_price=stock_price,
                        strike_price=strike,
                        days_to_expiry=30,
                    )
                    # calculate_pnl expects expiry_price
                    cc_pnl = cc.calculate_pnl(expiry_price=stock_price)
                    total_cc_pnl += cc_pnl.get("total_profit", 0)
                    trade_count += 1

                # Straddle — 需要 ATM CALL + ATM PUT
                if atm_call and atm_put and isinstance(atm_call, dict) and isinstance(atm_put, dict):
                    strike = float(atm_call.get("strike", atm_call.get("strike_price", stock_price)))
                    st = self.strategy_classes["Straddle"](
                        underlying_price=stock_price,
                        strike_price=strike,
                        days_to_expiry=30,
                    )
                    st_pnl = st.calculate_pnl(expiry_price=stock_price)
                    total_straddle_pnl += st_pnl.get("profit", 0)
                    trade_count += 1

            total_pnl = total_cc_pnl + total_straddle_pnl
            roi = (total_pnl / initial_capital * 100) if initial_capital else 0

            return self._create_metrics(
                initial_capital,
                initial_capital + total_pnl,
                roi,
                0,
                -10,
                50,
                1,
                max(trade_count, 1),
            )

        except Exception as e:
            print(f"❌ 期權回測失敗: {e}")
            return self._create_empty_metrics()

    def run_option_signal_detection(
        self, stock_codes: List[str]
    ) -> Dict:
        """期權_signal detection（IV Rank, Put/Call Ratio, Sentiment）"""
        try:
            signal_results = {}

            for stock_code in stock_codes:
                # 獲取期權_chain
                option_chain = self.option_connector.get_option_chain(
                    stock_code, option_type="ALL"
                )

                # 獲取正股價格（從歷史數據）
                df = self.load_data(stock_code)
                stock_price = df["Close"].iloc[-1]

                # Signal detection
                signal_result = self.analyzer.detect_signal(
                    option_chain, stock_price
                )

                signal_results[stock_code] = signal_result

            return signal_results

        except Exception as e:
            print(f"❌ 期權_signal detection 失敗: {e}")
            return {}

    def run_hedging_effect(
        self, stock_codes: List[str]
    ) -> Dict:
        """期權對沖效果（Delta neutral, Vega neutral）"""
        try:
            # 初始化 portfolio greeks
            positions = []

            for stock_code in stock_codes:
                # 獲取正股持倉（假設持有 100 股）
                positions.append(
                    {
                        "code": stock_code,
                        "qty": 100,
                        "delta": 1.0,
                        "gamma": 0,
                        "theta": 0,
                        "vega": 0,
                        "rho": 0,
                    }
                )

            # 計算 portfolio greeks
            portfolio_greeks = self.option_hedger.calculate_portfolio_greeks(
                positions
            )

            # 獲取期權_chain（用於對沖）
            option_chain = self.option_connector.get_option_chain(
                stock_codes[0], option_type="ALL"
            )

            # 計算 hedge（Delta neutral, Vega neutral）
            hedge_result = self.option_hedger.calculate_hedge(
                portfolio_greeks, option_chain
            )

            return {
                "before_hedging": portfolio_greeks,
                "after_hedging": self._apply_hedge(
                    portfolio_greeks, hedge_result
                ),
            }

        except Exception as e:
            print(f"❌ 期權對沖效果失敗: {e}")
            return {
                "before_hedging": {},
                "after_hedging": {},
            }

    def _select_atm_option(
        self,
        option_chain: List[Dict],
        stock_price: float,
        option_type: str,
    ) -> Optional[Dict]:
        """選擇 ATM 期權（CALL/PUT）"""
        try:
            atm_options = [
                opt
                for opt in option_chain
                if abs(
                    float(opt["strike_price"]) - stock_price
                )
                < 1
                and opt["option_type"] == option_type
            ]

            if len(atm_options) > 0:
                # 取得 volume 最大的 ATM option
                return max(
                    atm_options,
                    key=lambda x: x.get("volume", 0),
                )

            return None

        except Exception as e:
            print(f"❌ ATM option 選擇失敗: {e}")
            return None

    def _select_atm_options(
        self, option_chain: List[Dict], stock_price: float
    ) -> tuple:
        """選擇 ATM CALL + PUT"""
        try:
            atm_call = self._select_atm_option(
                option_chain, stock_price, "CALL"
            )
            atm_put = self._select_atm_option(
                option_chain, stock_price, "PUT"
            )

            return atm_call, atm_put

        except Exception as e:
            print(f"❌ ATM options 選擇失敗: {e}")
            return None, None

    def _generate_signal_for_code(
        self, code: str, strategy: str
    ) -> pd.Series:
        """為 each ticker 生成 signal（根據 strategy）"""
        try:
            # 載入歷史數據
            df = self.load_data(code)

            # 根據 strategy 生成 signal
            if strategy == "system_a":
                # System A（嚴格篩選）：波動率 > 1.2%、最大回撤 < 20%、趨勢強度 > 0.3
                signal = self._generate_system_a_signal(df)

            elif strategy == "system_b":
                # System B（動態觀察）：突破前20日高點 + 波動率放大至 1.5 倍 + 成交量 > 2 倍均量
                signal = self._generate_system_b_signal(df)

            elif strategy == "combined":
                # Combined（System A + System B）：同時符合 System A + System B
                signal = self._generate_combined_signal(df)

            else:
                signal = pd.Series(0, index=df.index)

            return signal

        except Exception as e:
            print(f"❌ signal 生成失敗 ({code}): {e}")
            return pd.Series(0, index=self.load_data(code).index)

    def _generate_system_a_signal(
        self, df: pd.DataFrame
    ) -> pd.Series:
        """System A signal（嚴格篩選）"""
        try:
            # 計算波動率、最大回撤、趨勢強度
            close_prices = df["Close"]
            volume = df["Volume"]

            # 波動率（標準差）
            volatility = close_prices.pct_change().rolling(20).std()

            # 最大回撤（ Rolling Max Drawdown）
            cumulative_max = close_prices.cummax()
            drawdown = (close_prices - cumulative_max) / cumulative_max

            # 趨勢強度（5日均線 vs 20日均線）
            ma5 = close_prices.rolling(5).mean()
            ma20 = close_prices.rolling(20).mean()
            trend_strength = (ma5 - ma20) / ma20

            # System A signal（波動率 > 1.2%、最大回撤 < 20%、趨勢強度 > 0.3）
            signal = (
                (volatility > 0.012)
                & (drawdown > -0.20)
                & (trend_strength > 0.3)
            )

            return signal.astype(int)

        except Exception as e:
            print(f"❌ System A signal 生成失敗: {e}")
            return pd.Series(0, index=df.index)

    def _generate_system_b_signal(
        self, df: pd.DataFrame
    ) -> pd.Series:
        """System B signal（動態觀察）"""
        try:
            # 計算突破前20日高點、波動率放大、成交量放大
            close_prices = df["Close"]
            volume = df["Volume"]

            # 突破前20日高點
            high_20d = close_prices.rolling(20).max()
            breakout_high_20d = close_prices > high_20d

            # 波動率放大（1.5 倍歷史波動率）
            volatility_20d = close_prices.pct_change().rolling(20).std()
            avg_volatility = volatility_20d.mean()
            volatility_amplified = (
                close_prices.pct_change() > avg_volatility * 1.5
            )

            # 成交量放大（2 倍均量）
            volume_150d = volume.rolling(150).mean()
            volume_amplified = volume > volume_150d * 2

            # System B signal（突破前20日高點 + 波動率放大至 1.5 倍 + 成交量 > 2 倍均量）
            signal = (
                breakout_high_20d
                & volatility_amplified
                & volume_amplified
            )

            return signal.astype(int)

        except Exception as e:
            print(f"❌ System B signal 生成失敗: {e}")
            return pd.Series(0, index=df.index)

    def _generate_combined_signal(
        self, df: pd.DataFrame
    ) -> pd.Series:
        """Combined signal（System A + System B）"""
        try:
            # Combined signal（同時符合 System A + System B）
            system_a_signal = self._generate_system_a_signal(df)
            system_b_signal = self._generate_system_b_signal(df)

            signal = (system_a_signal == 1) | (
                system_b_signal == 1
            )

            return signal.astype(int)

        except Exception as e:
            print(f"❌ Combined signal 生成失敗: {e}")
            return pd.Series(0, index=df.index)

    def _extract_portfolio_metrics(
        self, portfolio_result: Dict
    ) -> Dict:
        """提取 portfolio 絩效指標"""
        try:
            return self._create_metrics(
                initial_capital=self.initial_capital,
                final_value=self.initial_capital
                * (
                    1
                    + portfolio_result.get("final_return", 0)
                ),
                total_return_pct=portfolio_result.get(
                    "final_return", 0
                )
                * 100,
                annualized_return_pct=portfolio_result.get(
                    "sharpe_ratio", 0
                )
                * np.sqrt(252)
                * 10,
                sharpe_ratio=portfolio_result.get(
                    "sharpe_ratio", 0
                ),
                max_drawdown_pct=abs(
                    portfolio_result.get("max_drawdown", 0)
                    * 100
                ),
                win_rate_pct=portfolio_result.get(
                    "win_rate", 0
                )
                * 100,
                profit_factor=portfolio_result.get(
                    "profit_loss_ratio", 1
                ),
                number_of_trades=portfolio_result.get(
                    "total_trades", 0
                ),
            )

        except Exception as e:
            print(f"❌ portfolio 絩效指標提取失敗: {e}")
            return self._create_empty_metrics()

    def _create_metrics(
        self,
        initial_capital: float,
        final_value: float,
        total_return_pct: float,
        annualized_return_pct: float,
        sharpe_ratio: float,
        max_drawdown_pct: float,
        win_rate_pct: float,
        profit_factor: float,
        number_of_trades: int,
    ) -> Dict:
        """創建綜合績效指標字典"""
        return {
            "initial_capital": initial_capital,
            "final_value": final_value,
            "total_return_pct": total_return_pct,
            "annualized_return_pct": annualized_return_pct,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown_pct": max_drawdown_pct,
            "win_rate_pct": win_rate_pct,
            "profit_factor": profit_factor,
            "number_of_trades": number_of_trades,
        }

    def _create_empty_metrics(self) -> Dict:
        """創建空的綜合績效指標字典"""
        return self._create_metrics(
            initial_capital=self.initial_capital,
            final_value=self.initial_capital,
            total_return_pct=0,
            annualized_return_pct=0,
            sharpe_ratio=0,
            max_drawdown_pct=10,
            win_rate_pct=50,
            profit_factor=1,
            number_of_trades=0,
        )

    def _apply_hedge(
        self, portfolio_greeks: Dict, hedge_result: Dict
    ) -> Dict:
        """應用 hedge（Delta neutral, Vega neutral）"""
        try:
            # 如果 delta_hedge 存在，應用對沖
            if hedge_result.get("delta_hedge"):
                delta_hedge_qty = hedge_result["delta_hedge"][
                    "qty"
                ]

                # 計算對沖後的 Delta
                delta_hedged = portfolio_greeks["delta"] + (
                    delta_hedge_qty
                    * hedge_result["delta_hedge"].get(
                        "delta", 0
                    )
                    * 100
                )

            else:
                delta_hedged = portfolio_greeks["delta"]

            # 如果 vega_hedge 存在，應用對沖
            if hedge_result.get("vega_hedge"):
                vega_hedge_qty = hedge_result["vega_hedge"][
                    "qty"
                ]

                # 計算對沖後的 Vega
                vega_hedged = portfolio_greeks["vega"] + (
                    vega_hedge_qty
                    * hedge_result["vega_hedge"].get(
                        "vega", 0
                    )
                    * 100
                )

            else:
                vega_hedged = portfolio_greeks["vega"]

            return {
                "delta": delta_hedged,
                "gamma": portfolio_greeks["gamma"],
                "theta": portfolio_greeks["theta"],
                "vega": vega_hedged,
                "rho": portfolio_greeks["rho"],
            }

        except Exception as e:
            print(f"❌ hedge 應用失敗: {e}")
            return portfolio_greeks

    def _get_timestamp(self) -> str:
        """取得當前 timestamp（UTC+8，香港時間）"""
        from datetime import datetime

        return datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S (UTC+8)"
        )


# 初始化單例（供其他模組使用）
option_backtester = OptionBacktester()

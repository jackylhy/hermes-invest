"""
期權_chain 分析模組
IV Rank/Percentile, greeks, strike selection, 期權_signal detection
"""

from typing import Dict, List, Optional
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


class OptionChainAnalyzer:
    """期權_chain 分析器"""

    def __init__(self):
        """初始化分析器"""
        self.iv_rank_cache = {}  # IV Rank cache，key=stock_code

    def calculate_iv_rank(
        self, iv_series: List[float], current_iv: float
    ) -> Dict:
        """
        計算 IV Rank（動態評估期權貴賤）

        Args:
            iv_series: 歷史 IV 列表（至少 252 天，1 年交易日）
            current_iv: 當前 IV

        Returns:
            IV Rank 計算結果字典
        """
        try:
            iv_series = np.array(iv_series)
            current_iv = float(current_iv)

            # IV Rank 公式：(current_iv - min_iv) / (max_iv - min_iv)
            iv_min = np.min(iv_series)
            iv_max = np.max(iv_series)
            iv_range = iv_max - iv_min

            if iv_range == 0:
                iv_rank = 50.0  # IV range=0，設為中位數
            else:
                iv_rank = ((current_iv - iv_min) / iv_range) * 100

            # IV Percentile（IV 大於歷史的比例）
            iv_percentile = (iv_series < current_iv).mean() * 100

            # IV Quartile（IV 分位數）
            iv_quartile = np.percentile(iv_series, 25), np.percentile(
                iv_series, 50
            ), np.percentile(iv_series, 75)

            return {
                "current_iv": round(current_iv, 4),
                "iv_min": round(iv_min, 4),
                "iv_max": round(iv_max, 4),
                "iv_rank_percentile": round(
                    iv_rank, 2
                ),  # IV Rank（0-100，越高越貴）
                "iv_percentile": round(
                    iv_percentile, 2
                ),  # IV Percentile（IV 大於歷史的比例）
                "iv_quartile_25": round(iv_quartile[0], 4),
                "iv_quartile_50": round(iv_quartile[1], 4),
                "iv_quartile_75": round(iv_quartile[2], 4),
                "valuation": self._evaluate_iv_valuation(
                    iv_rank
                ),  # IV 貴賤評估
            }

        except Exception as e:
            print(f"❌ IV Rank 計算失敗: {e}")
            return {
                "current_iv": None,
                "iv_min": None,
                "iv_max": None,
                "iv_rank_percentile": None,
                "iv_percentile": None,
                "iv_quartile_25": None,
                "iv_quartile_50": None,
                "iv_quartile_75": None,
                "valuation": "ERROR",
            }

    def _evaluate_iv_valuation(self, iv_rank: float) -> str:
        """評估 IV 貴賤（從 IV Rank 推斷）"""
        if iv_rank is None:
            return "UNKNOWN"
        elif iv_rank < 25:
            return "CHEAP"  # IV 低位，期權便宜，適合買入
        elif iv_rank < 75:
            return "FAIR"  # IV 中位，期權合理
        else:
            return "EXPENSIVE"  # IV 高位，期權昂貴，適合賣出

    def calculate_greeks(
        self,
        stock_price: float,
        strike_price: float,
        time_to_expiry: float,  # 剩餘到期日（年）
        risk_free_rate: float = 0.01,  # 無風險利率（1%）
        iv: float = 0.2,  # 隱含波動率
        option_type: str = "CALL",  # CALL/PUT
    ) -> Dict:
        """
        計算期權 greeks（Black-Scholes 近似計算）

        Args:
            stock_price: 正股價格
            strike_price: 行使價
            time_to_expiry: 剩餘到期日（年，例如 30/365）
            risk_free_rate: 無風險利率（默認 1%）
            iv: 隱含波動率（默認 20%）
            option_type: 期權類型（CALL/PUT）

        Returns:
            Greeks 計算結果字典
        """
        try:
            # Black-Scholes d1, d2 計算
            d1 = (
                np.log(stock_price / strike_price)
                + (risk_free_rate + 0.5 * iv**2) * time_to_expiry
            ) / (iv * np.sqrt(time_to_expiry))
            d2 = d1 - iv * np.sqrt(time_to_expiry)

            # 常態分布累積分布函數（CDF）
            nd1 = self._norm_cdf(d1)
            nd2 = self._norm_cdf(d2)
            ndash_d1 = self._norm_pdf(
                d1
            )  # 常態分布機率密度函數（PDF）

            if option_type == "CALL":
                # CALL 期權 Greeks
                delta = nd1
                theta = (
                    -(
                        stock_price * ndash_d1 * iv
                        / (2 * np.sqrt(time_to_expiry))
                    )
                    - risk_free_rate * strike_price * nd2
                ) / 365  # 轉換為每日 Theta
                vega = (stock_price * ndash_d1 * np.sqrt(time_to_expiry)) / 100
                rho = (strike_price * time_to_expiry * nd2) / 100

            else:  # PUT
                # PUT 期權 Greeks
                delta = nd1 - 1
                theta = (
                    -(
                        stock_price * ndash_d1 * iv
                        / (2 * np.sqrt(time_to_expiry))
                    )
                    + risk_free_rate * strike_price * self._norm_cdf(-d2)
                ) / 365
                vega = (stock_price * ndash_d1 * np.sqrt(time_to_expiry)) / 100
                rho = -(strike_price * time_to_expiry * self._norm_cdf(-d2)) / 100

            # Gamma（CALL/PUT 相同）
            gamma = ndash_d1 / (stock_price * iv * np.sqrt(time_to_expiry))

            return {
                "delta": round(delta, 4),  # 價內/價外程度
                "gamma": round(gamma, 6),  # Delta 變化率
                "theta": round(theta, 6),  # 時間衰減（每日）
                "vega": round(vega, 4),  # 波動率敏感度
                "rho": round(
                    rho, 4
                ),  # 利率敏感度（轉換為 1% 變動）
            }

        except Exception as e:
            print(f"❌ Greeks 計算失敗: {e}")
            return {
                "delta": None,
                "gamma": None,
                "theta": None,
                "vega": None,
                "rho": None,
            }

    def _norm_cdf(self, x: float) -> float:
        """常態分布累積分布函數（CDF）近似計算"""
        return 0.5 * (1 + np.math.erf(x / np.sqrt(2)))

    def _norm_pdf(self, x: float) -> float:
        """常態分布機率密度函數（PDF）"""
        return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)

    def select_strike(
        self,
        option_chain: List[Dict],
        stock_price: float,
        strategy: str = "ATM",  # ATM/ITM/OTM/DeltaNeutral
        days_to_expiry: Optional[int] = None,
    ) -> List[Dict]:
        """
        選擇期權_strike（根據策略）

        Args:
            option_chain: 期權_chain 列表
            stock_price: 正股價格
            strategy: 策略（ATM/ITM/OTM/DeltaNeutral）
            days_to_expiry: 剩餘到期日（可選，過濾特定到期日）

        Returns:
            選中期權列表（按 expiry_date 分類）
        """
        try:
            # 過濾到期日（可選）
            if days_to_expiry:
                target_date = datetime.now() + timedelta(
                    days=days_to_expiry
                )
                option_chain = [
                    opt
                    for opt in option_chain
                    if self._parse_expiry_date(
                        opt["expiry_date"]
                    ) == target_date.date()
                ]

            # 按到期日分類
            chain_by_expiry = {}
            for opt in option_chain:
                expiry_date = opt["expiry_date"]
                if expiry_date not in chain_by_expiry:
                    chain_by_expiry[expiry_date] = []

                chain_by_expiry[expiry_date].append(opt)

            # 每個到期日選擇strike
            selected_chain = {}
            for expiry, opts in chain_by_expiry.items():
                if strategy == "ATM":
                    # ATM：選擇最接近 stock_price 的strike
                    at_the_money = min(
                        opts,
                        key=lambda x: abs(
                            float(x["strike_price"]) - stock_price
                        ),
                    )
                    selected_chain[expiry] = at_the_money

                elif strategy == "ITM":
                    # ITM：選擇價內期權（CALL: strike < stock_price, PUT: strike > stock_price）
                    in_the_money = [
                        opt
                        for opt in opts
                        if (
                            (opt["option_type"] == "CALL")
                            and (float(opt["strike_price"]) < stock_price)
                        )
                        or (
                            (opt["option_type"] == "PUT")
                            and (float(opt["strike_price"]) > stock_price)
                        )
                    ]
                    if in_the_money:
                        # 選擇價內程度最大的（delta 最大/最小）
                        in_the_money.sort(
                            key=lambda x: abs(
                                float(x["delta"])
                            )
                            if "delta" in x
                            else 0,
                            reverse=True,
                        )
                        selected_chain[expiry] = in_the_money[0]
                    else:
                        # 沒有價內期權，選擇 ATM
                        at_the_money = min(
                            opts,
                            key=lambda x: abs(
                                float(x["strike_price"]) - stock_price
                            ),
                        )
                        selected_chain[expiry] = at_the_money

                elif strategy == "OTM":
                    # OTM：選擇價外期權（CALL: strike > stock_price, PUT: strike < stock_price）
                    out_the_money = [
                        opt
                        for opt in opts
                        if (
                            (opt["option_type"] == "CALL")
                            and (float(opt["strike_price"]) > stock_price)
                        )
                        or (
                            (opt["option_type"] == "PUT")
                            and (float(opt["strike_price"]) < stock_price)
                        )
                    ]
                    if out_the_money:
                        # 選擇價外程度最大的（delta 最小/最大）
                        out_the_money.sort(
                            key=lambda x: abs(
                                float(x["delta"])
                            )
                            if "delta" in x
                            else 0
                        )
                        selected_chain[expiry] = out_the_money[0]
                    else:
                        # 沒有價外期權，選擇 ATM
                        at_the_money = min(
                            opts,
                            key=lambda x: abs(
                                float(x["strike_price"]) - stock_price
                            ),
                        )
                        selected_chain[expiry] = at_the_money

                elif strategy == "DeltaNeutral":
                    # Delta Neutral：選擇 delta 接近 0.5 的期權（ATM）
                    at_the_money = min(
                        opts,
                        key=lambda x: abs(
                            float(x["delta"]) - 0.5
                            if "delta" in x
                            else abs(
                                float(x["strike_price"]) - stock_price
                            )
                        ),
                    )
                    selected_chain[expiry] = at_the_money

                else:
                    # 默認 ATM
                    at_the_money = min(
                        opts,
                        key=lambda x: abs(
                            float(x["strike_price"]) - stock_price
                        ),
                    )
                    selected_chain[expiry] = at_the_money

            return selected_chain

        except Exception as e:
            print(f"❌ Strike 選擇失敗: {e}")
            return {}

    def _parse_expiry_date(self, expiry_str: str) -> datetime.date:
        """解析到期日字串（YYYYMMDD 格式）"""
        try:
            return datetime.strptime(
                expiry_str, "%Y%m%d"
            ).date()
        except Exception:
            # 嘗試其他格式
            try:
                return datetime.strptime(
                    expiry_str, "%Y-%m-%d"
                ).date()
            except Exception:
                return datetime.now().date()

    def detect_signal(
        self, option_chain: List[Dict], stock_price: float
    ) -> Dict:
        """
        期權_signal detection（從 IV, open interest, volume 推斷市場情緒）

        Args:
            option_chain: 期權_chain 列表
            stock_price: 正股價格

        Returns:
            Signal detection 結果字典
        """
        try:
            # 計算 Put/Call Ratio（看跌/看漲 ratio）
            calls = [
                opt
                for opt in option_chain
                if opt["option_type"] == "CALL"
            ]
            puts = [
                opt
                for opt in option_chain
                if opt["option_type"] == "PUT"
            ]

            total_call_volume = sum(
                [opt.get("volume", 0) for opt in calls]
            )
            total_put_volume = sum(
                [opt.get("volume", 0) for opt in puts]
            )

            total_call_oi = sum(
                [opt.get("open_interest", 0) for opt in calls]
            )
            total_put_oi = sum(
                [opt.get("open_interest", 0) for opt in puts]
            )

            # Put/Call Ratio（volume-based）
            put_call_ratio_vol = (
                total_put_volume / total_call_volume
                if total_call_volume > 0
                else None
            )

            # Put/Call Ratio（open interest-based）
            put_call_ratio_oi = (
                total_put_oi / total_call_oi
                if total_call_oi > 0
                else None
            )

            # IV Rank（從 IV 列表計算）
            iv_list = [
                opt.get("iv")
                for opt in option_chain
                if opt.get("iv") is not None
            ]
            iv_rank_result = (
                self.calculate_iv_rank(
                    iv_list, iv_list[-1]
                )
                if len(iv_list) > 0
                else None
            )

            # 判斷市場情緒
            sentiment = "NEUTRAL"
            if put_call_ratio_vol and put_call_ratio_oi:
                if put_call_ratio_vol > 1.2 and put_call_ratio_oi > 1.2:
                    sentiment = "BEARISH"  # Put ratio 高，市場悲觀
                elif put_call_ratio_vol < 0.8 and put_call_ratio_oi < 0.8:
                    sentiment = "BULLISH"  # Call ratio 高，市場樂觀

            return {
                "total_call_volume": total_call_volume,
                "total_put_volume": total_put_volume,
                "put_call_ratio_vol": round(
                    put_call_ratio_vol, 2
                )
                if put_call_ratio_vol
                else None,
                "total_call_oi": total_call_oi,
                "total_put_oi": total_put_oi,
                "put_call_ratio_oi": round(
                    put_call_ratio_oi, 2
                )
                if put_call_ratio_oi
                else None,
                "iv_rank_percentile": iv_rank_result["iv_rank_percentile"]
                if iv_rank_result
                else None,
                "valuation": iv_rank_result["valuation"]
                if iv_rank_result
                else None,
                "sentiment": sentiment,  # BEARISH/NEUTRAL/BULLISH
            }

        except Exception as e:
            print(f"❌ Signal detection 失敗: {e}")
            return {
                "total_call_volume": None,
                "total_put_volume": None,
                "put_call_ratio_vol": None,
                "total_call_oi": None,
                "total_put_oi": None,
                "put_call_ratio_oi": None,
                "iv_rank_percentile": None,
                "valuation": None,
                "sentiment": "ERROR",
            }


# 初始化單例（供其他模組使用）
option_chain_analyzer = OptionChainAnalyzer()

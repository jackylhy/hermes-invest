"""Options Overlay Engine

Stock + Options 整合核心模組。
在現有 Donchian 股票 signals 之上，疊加期權 overlay（BPS / Covered Call / CSP），
共用在 pipeline 嘅 capital + calendar。

不用依賴 Futu API — 全部用 Black-Scholes 模擬定價。
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.backtest import black_scholes, estimate_volatility, calc_sharpe, calc_max_dd

# ── Constants ──
RISK_FREE_RATE = 0.02
SHARES_PER_LOT = 100
COMMISSION_PER_SIDE = 0.0025  # 0.25% per side (broker + stamp)
DEFAULT_DTE = 30


# ── Data classes ──

@dataclass
class OverlayConfig:
    """Per-ticker options overlay 配置"""
    bps_enabled: bool = True
    bps_capital_pct: float = 0.15       # 佔 NAV 嘅 % 畀 BPS
    bps_short_strike_pct: float = 0.95   # short put strike = price * 0.95
    bps_long_strike_pct: float = 0.90    # long put strike = price * 0.90
    bps_dte: int = 30

    cc_enabled: bool = False
    cc_cover_pct: float = 0.50           # 覆蓋持倉嘅 %
    cc_strike_pct: float = 1.05          # sell OTM call at 105% price
    cc_dte: int = 30

    csp_enabled: bool = False
    csp_capital_pct: float = 0.10
    csp_strike_pct: float = 0.95
    csp_dte: int = 30

    @classmethod
    def from_dict(cls, d: dict) -> "OverlayConfig":
        """從 dict 建立（由 yaml config 載入）"""
        bps = d.get("bps", {})
        cc = d.get("covered_call", {})
        csp = d.get("cash_secured_put", {})
        return cls(
            bps_enabled=bps.get("enabled", True),
            bps_capital_pct=bps.get("capital_pct", 0.15),
            bps_short_strike_pct=bps.get("short_strike_pct", 0.95),
            bps_long_strike_pct=bps.get("long_strike_pct", 0.90),
            bps_dte=bps.get("dte", 30),
            cc_enabled=cc.get("enabled", False),
            cc_cover_pct=cc.get("cover_pct", 0.50),
            cc_strike_pct=cc.get("strike_pct", 1.05),
            cc_dte=cc.get("dte", 30),
            csp_enabled=csp.get("enabled", False),
            csp_capital_pct=csp.get("capital_pct", 0.10),
            csp_strike_pct=csp.get("strike_pct", 0.95),
            csp_dte=csp.get("dte", 30),
        )


@dataclass
class OptionTrade:
    """一筆期權交易的記錄"""
    ticker: str
    strategy: str              # "BPS" | "COVERED_CALL" | "CASH_SECURED_PUT"
    entry_date: str
    exit_date: str
    entry_price: float         # 入場時標的價格
    strike1: float             # short strike
    strike2: float = 0.0       # long strike (for BPS)
    premium_per_share: float = 0.0
    contracts: int = 0         # 合約數（1 contract = 100 shares）
    capital_allocated: float = 0.0
    pnl: float = 0.0
    exit_reason: str = "EXPIRY"


# ── P&L helpers (independent) ──

def _bps_pnl_at_expiry(entry_price: float, short_strike: float, long_strike: float,
                        net_credit_per_share: float, current_price: float) -> float:
    """Bull Put Spread 到期 P&L per contract (100 shares)"""
    if current_price >= short_strike:
        return net_credit_per_share * 100   # max profit
    elif current_price <= long_strike:
        spread_width = short_strike - long_strike
        return (net_credit_per_share - spread_width) * 100  # max loss
    else:
        return (net_credit_per_share - (short_strike - current_price)) * 100


def _bps_premium(S: float, short_strike: float, long_strike: float,
                 T: float, sigma: float) -> float:
    """計算 BPS net credit per share"""
    short_put = black_scholes(S, short_strike, T, RISK_FREE_RATE, sigma, "PUT")
    long_put = black_scholes(S, long_strike, T, RISK_FREE_RATE, sigma, "PUT")
    return max(0.01, short_put - long_put)


def _call_premium(S: float, strike: float, T: float, sigma: float) -> float:
    """Covered Call premium per share"""
    return black_scholes(S, strike, T, RISK_FREE_RATE, sigma, "CALL")


def _put_premium(S: float, strike: float, T: float, sigma: float) -> float:
    """Cash-Secured Put premium per share"""
    return black_scholes(S, strike, T, RISK_FREE_RATE, sigma, "PUT")


# ── Main overlay engine ──

class OptionsOverlay:
    """期權疊加引擎

    每月月尾 roll options positions，跟 Donchian backtest 共用 calendar。
    回傳 overlay P&L timeline — 可以疊加喺 stock equity curve 上面。

    Usage:
        overlay = OptionsOverlay(df, config)
        result = overlay.run_overlay(calendar_dates, stock_positions_by_date)
        # result: {"total_pnl": ..., "trades": [...], "monthly_pnl": {...}}
    """

    def __init__(self, df: pd.DataFrame, config: OverlayConfig):
        """
        Args:
            df: OHLCV DataFrame (loaded via utils.backtest.load_data)
            config: OverlayConfig for this ticker
        """
        self.df = df.copy()
        self.config = config
        self._prepare_data()

    def _prepare_data(self):
        """計算波動率序列，找月尾日期"""
        vol = estimate_volatility(self.df)
        self.df["vol_20d"] = vol

        # 找月尾
        self.df["year_month"] = self.df["date"].dt.to_period("M")
        ym_shifted = self.df["year_month"].shift(-1)
        self.df["is_month_end"] = self.df["year_month"] != ym_shifted

    def _sigma_for_date(self, idx: int) -> float:
        """取嗰日嘅波動率，fallback 0.35"""
        sigma = self.df.iloc[idx].get("vol_20d", np.nan)
        if pd.isna(sigma) or sigma <= 0:
            return 0.35
        return float(sigma)

    def _contracts_for_capital(self, capital: float, max_loss_per_contract: float) -> int:
        """根據 capital 同每 contract max loss 計算 contract 數量"""
        if max_loss_per_contract <= 0 or capital <= 0:
            return 0
        contracts = max(1, int(capital / max_loss_per_contract))
        return contracts

    def run_overlay(
        self,
        calendar_dates: pd.Series,
        stock_positions_by_date: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> Dict:
        """執行 options overlay

        Args:
            calendar_dates: 回測日曆（pd.Series of Timestamps）
            stock_positions_by_date: 可選，dict[date_str -> ticker -> shares]
                用來判斷 Covered Call 可以 cover 幾多 shares。
                如果無提供，assume 有持倉。

        Returns:
            { "total_pnl": float,
              "trades": List[OptionTrade],
              "trade_pnls": List[float],
              "monthly_pnl": Dict[str, float] }
        """
        config = self.config
        ticker_name = "TICKER"  # will be set externally

        # Calendar mapping: date_str -> idx in self.df
        date_to_idx = {}
        for i, dt in enumerate(self.df["date"]):
            date_to_idx[str(dt.date())] = i

        # Build month-end dates within calendar
        cal_series = pd.Series(calendar_dates.values)
        ym = cal_series.dt.to_period("M")
        month_end_mask = ym != ym.shift(-1)
        # Convert to proper Timestamps
        from pandas import Timestamp
        month_end_dates = set()
        for dt in cal_series[month_end_mask.values]:
            month_end_dates.add(Timestamp(dt))

        trades: List[OptionTrade] = []
        active_options: List[OptionTrade] = []  # positions currently held
        total_pnl = 0.0

        # Track per-month P&L
        monthly_pnl: Dict[str, float] = {}

        for day_idx in range(len(calendar_dates)):
            date = calendar_dates.iloc[day_idx]
            date_str = str(date.date())

            if date_str not in date_to_idx:
                continue
            idx = date_to_idx[date_str]
            current_price = float(self.df.iloc[idx]["close"])

            # ── Check existing options expiry ──
            for opt in list(active_options):
                # For CSP: check if assigned (price < strike)
                if opt.strategy == "CASH_SECURED_PUT" and current_price < opt.strike1:
                    # Assigned: effectively we buy stock at strike. The loss is strike - market.
                    # Since we're an overlay, we just realize the max loss at expiry.
                    pass  # handled by expiry date logic below

                # Close at expiry
                if day_idx >= opt.exit_date_idx:
                    sigma = self._sigma_for_date(idx)
                    # Compute final P&L
                    if opt.strategy == "BPS":
                        pnl_contract = _bps_pnl_at_expiry(
                            opt.entry_price, opt.strike1, opt.strike2,
                            opt.premium_per_share, current_price
                        )
                    elif opt.strategy == "COVERED_CALL":
                        # Covered Call: premium kept + stock upside capped at strike
                        intrinsic = max(0, current_price - opt.strike1) * 100
                        pnl_contract = (opt.premium_per_share * 100) - intrinsic
                    elif opt.strategy == "CASH_SECURED_PUT":
                        if current_price < opt.strike1:
                            # Assigned: loss = (strike - market) per share - premium
                            pnl_contract = (opt.premium_per_share - (opt.strike1 - current_price)) * 100
                        else:
                            pnl_contract = opt.premium_per_share * 100  # full premium kept
                    else:
                        pnl_contract = 0.0

                    pnl = pnl_contract * opt.contracts
                    opt.pnl = pnl
                    total_pnl += pnl

                    # Record
                    opt.exit_date = date_str
                    opt.exit_reason = "EXPIRY"
                    trades.append(opt)
                    active_options.remove(opt)

            # ── Month-end: roll new options ──
            is_me = date in month_end_dates
            if not is_me:
                continue

            # Close any remaining options at month-end (shouldn't happen if DTE=30, but safety)
            for opt in list(active_options):
                sigma = self._sigma_for_date(idx)
                if opt.strategy == "BPS":
                    pnl_contract = _bps_pnl_at_expiry(
                        opt.entry_price, opt.strike1, opt.strike2,
                        opt.premium_per_share, current_price
                    )
                elif opt.strategy == "COVERED_CALL":
                    intrinsic = max(0, current_price - opt.strike1) * 100
                    pnl_contract = (opt.premium_per_share * 100) - intrinsic
                elif opt.strategy == "CASH_SECURED_PUT":
                    if current_price < opt.strike1:
                        pnl_contract = (opt.premium_per_share - (opt.strike1 - current_price)) * 100
                    else:
                        pnl_contract = opt.premium_per_share * 100
                else:
                    pnl_contract = 0.0
                pnl = pnl_contract * opt.contracts
                opt.pnl = pnl
                total_pnl += pnl
                opt.exit_date = date_str
                opt.exit_reason = "MONTHLY_CLOSE"
                trades.append(opt)
                active_options.remove(opt)

            sigma = self._sigma_for_date(idx)

            # Default: no stock held unless we have data
            held_shares = 0
            if stock_positions_by_date is not None and date_str in stock_positions_by_date:
                pos = stock_positions_by_date[date_str]
                # Assume first stock in positions
                if isinstance(pos, dict):
                    for tk, sh in pos.items():
                        held_shares = int(sh)
                        ticker_name = tk
                        break
                else:
                    held_shares = int(pos)

            # ── BPS ──
            if config.bps_enabled and config.bps_capital_pct > 0:
                bps_capital = 100000 * config.bps_capital_pct  # simplified; real NAV computed externally
                net_credit = _bps_premium(current_price,
                                          current_price * config.bps_short_strike_pct,
                                          current_price * config.bps_long_strike_pct,
                                          config.bps_dte / 365.0, sigma)
                spread_width = (config.bps_short_strike_pct - config.bps_long_strike_pct) * current_price
                max_loss_per_contract = max(0.01, spread_width - net_credit) * 100
                contracts = self._contracts_for_capital(bps_capital, max_loss_per_contract)
                if contracts > 0:
                    expiry_idx = min(day_idx + config.bps_dte, len(calendar_dates) - 1)
                    expiry_date = str(calendar_dates.iloc[expiry_idx].date()) if expiry_idx < len(calendar_dates) else date_str
                    opt = OptionTrade(
                        ticker=ticker_name, strategy="BPS",
                        entry_date=date_str, exit_date=expiry_date,
                        entry_price=current_price,
                        strike1=current_price * config.bps_short_strike_pct,
                        strike2=current_price * config.bps_long_strike_pct,
                        premium_per_share=net_credit,
                        contracts=contracts,
                        capital_allocated=max_loss_per_contract * contracts,
                    )
                    # Store exit_day_idx for expiry checking
                    opt.exit_date_idx = expiry_idx
                    active_options.append(opt)

            # ── Covered Call ──
            if config.cc_enabled and held_shares > 0:
                cover_shares = int(held_shares * config.cc_cover_pct / SHARES_PER_LOT) * SHARES_PER_LOT
                if cover_shares >= SHARES_PER_LOT:
                    contracts = cover_shares // 100
                    premium = _call_premium(
                        current_price,
                        current_price * config.cc_strike_pct,
                        config.cc_dte / 365.0, sigma
                    )
                    expiry_idx = min(day_idx + config.cc_dte, len(calendar_dates) - 1)
                    expiry_date = str(calendar_dates.iloc[expiry_idx].date()) if expiry_idx < len(calendar_dates) else date_str
                    opt = OptionTrade(
                        ticker=ticker_name, strategy="COVERED_CALL",
                        entry_date=date_str, exit_date=expiry_date,
                        entry_price=current_price,
                        strike1=current_price * config.cc_strike_pct,
                        premium_per_share=premium,
                        contracts=contracts,
                        capital_allocated=0.0,  # covered by stock
                    )
                    opt.exit_date_idx = expiry_idx
                    active_options.append(opt)

            # ── Cash-Secured Put ──
            if config.csp_enabled and config.csp_capital_pct > 0:
                csp_capital = 100000 * config.csp_capital_pct
                strike = current_price * config.csp_strike_pct
                premium = _put_premium(current_price, strike, config.csp_dte / 365.0, sigma)
                if premium > 0:
                    # Capital needed per contract: strike * 100 (cash to secure assignment)
                    capital_per_contract = strike * 100
                    contracts = max(1, int(csp_capital / capital_per_contract))
                    expiry_idx = min(day_idx + config.csp_dte, len(calendar_dates) - 1)
                    expiry_date = str(calendar_dates.iloc[expiry_idx].date()) if expiry_idx < len(calendar_dates) else date_str
                    opt = OptionTrade(
                        ticker=ticker_name, strategy="CASH_SECURED_PUT",
                        entry_date=date_str, exit_date=expiry_date,
                        entry_price=current_price,
                        strike1=strike,
                        premium_per_share=premium,
                        contracts=contracts,
                        capital_allocated=capital_per_contract * contracts,
                    )
                    opt.exit_date_idx = expiry_idx
                    active_options.append(opt)

            # Track month-end P&L for reporting
            month_key = str(date.to_period("M"))
            if month_key not in monthly_pnl:
                monthly_pnl[month_key] = 0.0

        # Final close for any remaining options
        if active_options:
            last_date = calendar_dates.iloc[-1]
            last_date_str = str(last_date.date())
            if last_date_str in date_to_idx:
                last_idx = date_to_idx[last_date_str]
                last_price = float(self.df.iloc[last_idx]["close"])
            else:
                last_price = float(self.df.iloc[-1]["close"])

            for opt in list(active_options):
                sigma = self._sigma_for_date(len(self.df) - 1)
                if opt.strategy == "BPS":
                    pnl_contract = _bps_pnl_at_expiry(
                        opt.entry_price, opt.strike1, opt.strike2,
                        opt.premium_per_share, last_price
                    )
                elif opt.strategy == "COVERED_CALL":
                    intrinsic = max(0, last_price - opt.strike1) * 100
                    pnl_contract = (opt.premium_per_share * 100) - intrinsic
                elif opt.strategy == "CASH_SECURED_PUT":
                    if last_price < opt.strike1:
                        pnl_contract = (opt.premium_per_share - (opt.strike1 - last_price)) * 100
                    else:
                        pnl_contract = opt.premium_per_share * 100
                else:
                    pnl_contract = 0.0
                pnl = pnl_contract * opt.contracts
                opt.pnl = pnl
                total_pnl += pnl
                opt.exit_date = last_date_str
                opt.exit_reason = "FINAL"
                trades.append(opt)
                active_options.remove(opt)

        # Build trade P&L list
        trade_pnls = [t.pnl for t in trades]

        return {
            "total_pnl": round(total_pnl, 2),
            "n_trades": len(trades),
            "trades": trades,
            "trade_pnls": [round(p, 2) for p in trade_pnls],
            "n_winning_trades": sum(1 for p in trade_pnls if p > 0),
            "win_rate_pct": round(sum(1 for p in trade_pnls if p > 0) / max(len(trade_pnls), 1) * 100, 1),
            "avg_pnl_per_trade": round(total_pnl / max(len(trade_pnls), 1), 2),
        }

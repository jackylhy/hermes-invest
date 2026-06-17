#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
共用 Backtest Utilities

萃取自 scripts/ 各腳本嘅重複函數，提供標準化嘅：
- 數據載入
- 績效計算 (Sharpe, Max DD, Volatility)
- 期權定價 (Black-Scholes)
- 信號生成 (Donchian)

Usage:
    from utils.backtest import load_data, calc_sharpe, donchian_signals
"""
import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "historical"


# ═══════════════════════════════════════════════════════════════
# 數據載入
# ═══════════════════════════════════════════════════════════════

def load_data(ticker: str, data_dir: Optional[Path] = None) -> pd.DataFrame:
    """載入股票歷史數據（Parquet）

    自動處理 column 名稱大小寫、Date 欄位標準化。

    Args:
        ticker: 股票代碼，如 "0700.HK"
        data_dir: 數據目錄，預設 data/historical/

    Returns:
        pd.DataFrame: 標準化嘅 OHLCV DataFrame

    Raises:
        FileNotFoundError: 如果數據文件不存在
    """
    data_dir = data_dir or DATA_DIR
    filename = f"{ticker.replace('.', '_')}.parquet"
    filepath = data_dir / filename

    if not filepath.exists():
        raise FileNotFoundError(f"數據文件不存在: {filepath}")

    df = pd.read_parquet(filepath)

    # Column 標準化
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ("close", "open", "high", "low", "volume", "date"):
            col_map[c] = cl
    df = df.rename(columns=col_map)

    # Date 標準化
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

    # 確保 OHLCV column 存在
    for col in ("close", "open", "high", "low"):
        if col not in df.columns:
            df[col] = df.get("close", np.nan)

    if "volume" not in df.columns:
        df["volume"] = 0

    return df


# ═══════════════════════════════════════════════════════════════
# 績效指標
# ═══════════════════════════════════════════════════════════════

def calc_sharpe(equity: List[float], risk_free: float = 0.02, periods_per_year: int = 252) -> float:
    """計算年化 Sharpe Ratio

    Args:
        equity: 權益曲線列表
        risk_free: 無風險利率（預設 2%）
        periods_per_year: 年化 period（日=252, 月=12）

    Returns:
        float: 年化 Sharpe Ratio
    """
    if len(equity) < 2:
        return 0.0

    returns = [(equity[i] - equity[i - 1]) / equity[i - 1]
               for i in range(1, len(equity))
               if equity[i - 1] > 0]

    if not returns or np.std(returns) == 0:
        return 0.0

    arr = np.array(returns)
    excess = np.mean(arr) - risk_free / periods_per_year
    std = np.std(arr, ddof=1)

    if std == 0:
        return 0.0

    return float((excess / std) * math.sqrt(periods_per_year))


def calc_max_dd(equity: List[float]) -> float:
    """計算最大回撤（百分比）

    Args:
        equity: 權益曲線列表

    Returns:
        float: 最大回撤百分比（正數），eg 33.5 = 33.5%
    """
    if not equity:
        return 0.0

    peak = equity[0]
    max_dd = 0.0

    for val in equity:
        if val > peak:
            peak = val
        if peak > 0:
            dd = (peak - val) / peak * 100
            if dd > max_dd:
                max_dd = dd

    return max_dd


def calc_volatility(prices: np.ndarray, window: int = 20) -> float:
    """計算年化波動率

    Args:
        prices: 價格數組
        window: 滾動 window（預設 20 日）

    Returns:
        float: 年化波動率百分比（eg 25.0 = 25%）
    """
    if len(prices) < 2:
        return 0.0

    returns = np.diff(prices) / prices[:-1]
    annualized = float(np.std(returns, ddof=1) * math.sqrt(252) * 100)
    return annualized


def calc_annual_return(equity: List[float]) -> float:
    """計算年化回報率

    Args:
        equity: 權益曲線列表

    Returns:
        float: 年化回報百分比
    """
    if len(equity) < 2:
        return 0.0

    total_ret = (equity[-1] - equity[0]) / equity[0]
    years = max(len(equity), 1) / 252
    if years <= 0:
        return 0.0
    return float((math.pow(1 + total_ret, 1 / years) - 1) * 100)


def calc_win_rate(trades: List[dict]) -> float:
    """計算勝率

    Args:
        trades: 交易列表，每項需含 "pnl" 鍵

    Returns:
        float: 勝率百分比（eg 65.0 = 65%）
    """
    if not trades:
        return 0.0

    sells = [t for t in trades if t.get("type", "").upper() == "SELL" or t.get("type", "").upper() == "EXIT"]
    if not sells:
        sells = trades

    wins = sum(1 for t in sells if t.get("pnl", 0) > 0)
    return float(wins / len(sells) * 100) if sells else 0.0


# ═══════════════════════════════════════════════════════════════
# 期權定價 (Black-Scholes)
# ═══════════════════════════════════════════════════════════════

def norm_cdf(x: float) -> float:
    """標準正態 CDF"""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def black_scholes(S: float, K: float, T: float, r: float, sigma: float,
                  option_type: str = "CALL") -> float:
    """Black-Scholes 期權定價

    Args:
        S: 標的當前價格
        K: 行使價
        T: 到期時間（年）
        r: 無風險利率
        sigma: 波動率
        option_type: "CALL" 或 "PUT"

    Returns:
        float: 期權價格
    """
    if T <= 0 or S <= 0 or K <= 0 or sigma <= 0:
        if option_type.upper() == "CALL":
            return max(0.0, S - K)
        return max(0.0, K - S)

    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t

    if option_type.upper() == "CALL":
        price = S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    else:
        price = K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)

    return max(0.01, price)


def estimate_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """計算歷史波動率（年化）序列

    Args:
        df: OHLCV DataFrame
        window: 滾動 window

    Returns:
        pd.Series: 年化波動率序列
    """
    returns = df["close"].pct_change()
    vol = returns.rolling(window).std() * math.sqrt(252)
    return vol.fillna(0.30)


# ═══════════════════════════════════════════════════════════════
# 信號生成
# ═══════════════════════════════════════════════════════════════

def calc_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """計算 ADX (Average Directional Index) — 趨勢強度指標

    ADX > 25 = 強趨勢, ADX < 20 = 橫行/無趨勢

    Args:
        df: OHLCV DataFrame（需含 High, Low, Close column）
        period: ADX period（預設 14）

    Returns:
        pd.Series: ADX 序列 (0-100)
    """
    high = df["high"] if "high" in df.columns else df["High"]
    low = df["low"] if "low" in df.columns else df["Low"]
    close = df["close"] if "close" in df.columns else df["Close"]

    # True Range
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()

    # +DM / -DM
    up_move = high.diff()
    down_move = low.diff()

    plus_dm = pd.Series(0.0, index=df.index)
    minus_dm = pd.Series(0.0, index=df.index)

    pos = (up_move > down_move) & (up_move > 0)
    neg = (down_move > up_move) & (down_move > 0)

    plus_dm[pos] = up_move[pos]
    minus_dm[neg] = down_move[neg]

    plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / atr.replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(span=period, adjust=False).mean()

    return adx.fillna(0)


def donchian_signals(df: pd.DataFrame, lookback: int = 20,
                     exit_lookback: int = 10) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Donchian Channel 信號生成

    Args:
        df: OHLCV DataFrame（需含 High, Low, Close column）
        lookback: 突破觀察期（預設 20）
        exit_lookback: exit 觀察期（預設 10）

    Returns:
        (entry, exit, upper, lower): entry/exit boolean Series + channel 上下軌
    """
    high = df["high"] if "high" in df.columns else df["High"]
    low = df["low"] if "low" in df.columns else df["Low"]
    close = df["close"] if "close" in df.columns else df["Close"]

    upper = high.rolling(lookback).max().shift(1)
    lower = low.rolling(exit_lookback).min().shift(1)

    entry = close > upper
    exit_sig = close < lower

    return entry, exit_sig, upper, lower


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """計算 Average True Range

    Args:
        df: OHLCV DataFrame
        period: ATR period（預設 14）

    Returns:
        pd.Series: ATR 序列
    """
    high = df["high"] if "high" in df.columns else df["High"]
    low = df["low"] if "low" in df.columns else df["Low"]
    close = df["close"] if "close" in df.columns else df["Close"]

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)

    return tr.rolling(period).mean()

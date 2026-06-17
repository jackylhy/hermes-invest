#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RegimeDetector — 市況分類引擎 v2.1

根據價格行為、趨勢強度、波動率，將市況分為八類：
- BULL_TREND: 牛市趨勢（價格在MA20上方 + 上升 + ADX > 25）
- SLOW_BULL: 慢牛市（價格在MA20上方 + 價格 > 60天前 + 20 < ADX <= 25）
- BEAR_TREND: 熊市趨勢（價格在MA20下方 + 下跌 + ADX > 25）
- SIDEWAYS: 橫行震盪（ADX < 20，無明顯趨勢）
- HIGH_VOL_RALLY: 高波動上升（波動率高 + 價格在MA20上方 + 20天回報 > 0）
- HIGH_VOL_CRASH: 高波動下跌（波動率高 + 價格在MA20下方 + 20天回報 < 0）
- CRASH: 暴跌（20天內跌超過15%）

優先級：CRASH > HIGH_VOL_CRASH > HIGH_VOL_RALLY > BULL_TREND > SLOW_BULL > BEAR_TREND > SIDEWAYS
"""

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


# ══════════════════════════════════════════════════════════
# 市況分類常數
# ══════════════════════════════════════════════════════════

REGIME_BULL_TREND = "BULL_TREND"
REGIME_SLOW_BULL = "SLOW_BULL"
REGIME_BEAR_TREND = "BEAR_TREND"
REGIME_SIDEWAYS = "SIDEWAYS"
REGIME_HIGH_VOL_RALLY = "HIGH_VOL_RALLY"
REGIME_HIGH_VOL_CRASH = "HIGH_VOL_CRASH"
REGIME_CRASH = "CRASH"

# 優先級順序（數字越大優先級越高）
REGIME_PRIORITY = {
    REGIME_CRASH: 5,
    REGIME_HIGH_VOL_CRASH: 4,
    REGIME_HIGH_VOL_RALLY: 4,
    REGIME_BULL_TREND: 3,
    REGIME_SLOW_BULL: 2,
    REGIME_BEAR_TREND: 2,
    REGIME_SIDEWAYS: 1,
}

# 市況中文描述
REGIME_LABELS = {
    REGIME_BULL_TREND: "牛市趨勢 📈",
    REGIME_SLOW_BULL: "慢牛市 🐢📈",
    REGIME_BEAR_TREND: "熊市趨勢 📉",
    REGIME_SIDEWAYS: "橫行震盪 ↔️",
    REGIME_HIGH_VOL_RALLY: "高波急升 ⚡🟢",
    REGIME_HIGH_VOL_CRASH: "高波下跌 ⚡🔴",
    REGIME_CRASH: "暴跌 🚨",
}


@dataclass
class RegimeResult:
    """市況檢測結果"""
    regime: str
    adx: float
    plus_di: float
    minus_di: float
    ma20: float
    price: float
    vol_20d: float  # 20天年化波動率
    vol_percentile: float  # 波動率百分位 (0-100)
    price_change_20d: float  # 20天價格變動 %
    price_vs_ma20_pct: float  # 價格 vs MA20 %
    price_vs_60d: float  # 價格 vs 60天前 %
    details: Dict = field(default_factory=dict)

    def is_bull(self) -> bool:
        return self.regime in (REGIME_BULL_TREND, REGIME_SLOW_BULL)

    def is_slow_bull(self) -> bool:
        return self.regime == REGIME_SLOW_BULL

    def is_bear(self) -> bool:
        return self.regime == REGIME_BEAR_TREND

    def is_sideways(self) -> bool:
        return self.regime == REGIME_SIDEWAYS

    def is_high_vol(self) -> bool:
        return self.regime in (REGIME_HIGH_VOL_RALLY, REGIME_HIGH_VOL_CRASH)

    def is_high_vol_rally(self) -> bool:
        return self.regime == REGIME_HIGH_VOL_RALLY

    def is_high_vol_crash(self) -> bool:
        return self.regime == REGIME_HIGH_VOL_CRASH

    def is_crash(self) -> bool:
        return self.regime == REGIME_CRASH

    def is_trending(self) -> bool:
        return self.regime in (REGIME_BULL_TREND, REGIME_BEAR_TREND)

    def label(self) -> str:
        return REGIME_LABELS.get(self.regime, self.regime)


class RegimeDetector:
    """
    市況分類引擎

    檢測當前市場狀態，分類為五種市況之一。

    Parameters:
        adx_threshold: ADX 趨勢判斷閾值（默認 25）
        adx_period: ADX 計算週期（默認 14）
        ma_period: 移動平均線週期（默認 20）
        vol_lookback: 波動率百分位計算回看期（默認 252 或全部數據）
        vol_percentile_threshold: 高波動百分位門檻（默認 80，即 >80% 分位 = 高波動）
        crash_threshold: 暴跌閾值（默認 -0.15，即 20天跌超過 15%）
        vol_window: 波動率計算窗口（默認 20）
    """

    def __init__(
        self,
        adx_threshold: float = 25.0,
        adx_period: int = 14,
        ma_period: int = 20,
        vol_lookback: int = 252,
        vol_percentile_threshold: float = 80.0,
        crash_threshold: float = -0.15,
        vol_window: int = 20,
    ):
        self.adx_threshold = adx_threshold
        self.adx_period = adx_period
        self.ma_period = ma_period
        self.vol_lookback = vol_lookback
        self.vol_percentile_threshold = vol_percentile_threshold
        self.crash_threshold = crash_threshold
        self.vol_window = vol_window

    # ── 指標計算 ──

    def compute_ma(self, df: pd.DataFrame) -> pd.Series:
        """計算移動平均線"""
        return df["Close"].rolling(self.ma_period).mean()

    def compute_adx(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        計算 ADX, +DI, -DI

        Returns:
            (adx_series, plus_di_series, minus_di_series)
        """
        high = df["High"]
        low = df["Low"]
        close = df["Close"]

        # True Range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Directional Movement
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low

        plus_dm = pd.Series(
            np.where((up_move > down_move) & (up_move > 0), up_move, 0),
            index=df.index,
        )
        minus_dm = pd.Series(
            np.where((down_move > up_move) & (down_move > 0), down_move, 0),
            index=df.index,
        )

        # Smoothed
        atr = tr.ewm(alpha=1.0 / self.adx_period, adjust=False).mean()
        smoothed_plus_dm = plus_dm.ewm(alpha=1.0 / self.adx_period, adjust=False).mean()
        smoothed_minus_dm = minus_dm.ewm(alpha=1.0 / self.adx_period, adjust=False).mean()

        # Directional Indicators
        plus_di = 100 * smoothed_plus_dm / atr.replace(0, np.nan)
        minus_di = 100 * smoothed_minus_dm / atr.replace(0, np.nan)

        # ADX
        di_sum = plus_di + minus_di
        dx = 100 * abs(plus_di - minus_di) / di_sum.replace(0, np.nan)
        adx = dx.ewm(alpha=1.0 / self.adx_period, adjust=False).mean()

        return adx.fillna(0), plus_di.fillna(0), minus_di.fillna(0)

    def compute_volatility(self, df: pd.DataFrame) -> pd.Series:
        """計算年化歷史波動率（20天滾動）"""
        returns = df["Close"].pct_change()
        vol = returns.rolling(self.vol_window).std() * math.sqrt(252)
        return vol.fillna(0)

    def compute_vol_percentile(self, df: pd.DataFrame, vol_series: pd.Series) -> pd.Series:
        """
        計算波動率百分位（0-100）

        用 rolling percentile 或 expanding percentile
        """
        # Expanding percentile: 每個點計算當時為止的百分位
        result = pd.Series(index=df.index, dtype=float)
        for i in range(len(df)):
            if i < self.vol_window:
                result.iloc[i] = 50.0
                continue
            window_vols = vol_series.iloc[max(0, i - self.vol_lookback):i + 1]
            current_vol = vol_series.iloc[i]
            if len(window_vols) > 1:
                percentile = (window_vols < current_vol).mean() * 100
            else:
                percentile = 50.0
            result.iloc[i] = percentile
        return result

    def compute_price_change(self, df: pd.DataFrame, window: int = 20) -> pd.Series:
        """計算指定窗口的價格變動百分比"""
        return df["Close"].pct_change(window)

    # ── 主要檢測方法 ──

    def detect(self, df: pd.DataFrame, idx: Optional[int] = None) -> RegimeResult:
        """
        檢測當前市況

        Args:
            df: K線 DataFrame，需包含 Date, Open, High, Low, Close
            idx: 指定檢測行索引。如果為 None，檢測最後一行。

        Returns:
            RegimeResult
        """
        if idx is None:
            idx = len(df) - 1

        if idx < self.ma_period:
            return RegimeResult(
                regime=REGIME_SIDEWAYS,
                adx=0,
                plus_di=0,
                minus_di=0,
                ma20=df.iloc[idx]["Close"],
                price=df.iloc[idx]["Close"],
                vol_20d=0,
                vol_percentile=50,
                price_change_20d=0,
                price_vs_ma20_pct=0,
                price_vs_60d=0,
                details={"reason": "數據不足"},
            )

        # 計算所有指標的完整序列
        ma20_series = self.compute_ma(df)
        adx_series, plus_di_series, minus_di_series = self.compute_adx(df)
        vol_series = self.compute_volatility(df)
        vol_percentile_series = self.compute_vol_percentile(df, vol_series)
        price_change_20d_series = self.compute_price_change(df, 20)

        # 提取當前值
        price = float(df.iloc[idx]["Close"])
        ma20 = float(ma20_series.iloc[idx])
        adx = float(adx_series.iloc[idx])
        plus_di = float(plus_di_series.iloc[idx])
        minus_di = float(minus_di_series.iloc[idx])
        vol_20d = float(vol_series.iloc[idx])
        vol_percentile = float(vol_percentile_series.iloc[idx])
        price_change_20d = float(price_change_20d_series.iloc[idx]) if not pd.isna(price_change_20d_series.iloc[idx]) else 0.0

        # 價格 vs MA20
        price_vs_ma20_pct = (price - ma20) / ma20 * 100 if ma20 > 0 else 0

        # 價格 vs 60天前
        price_vs_60d = 0.0
        if idx >= 60:
            price_60d_ago = float(df.iloc[idx - 60]["Close"])
            price_vs_60d = (price - price_60d_ago) / price_60d_ago * 100 if price_60d_ago > 0 else 0

        # ── 按優先級判斷市況 ──

        # 1. CRASH: 20天內跌超過 15%
        if price_change_20d < self.crash_threshold:
            regime = REGIME_CRASH
        # 2. HIGH_VOL 方向判斷（波動率高 + 方向判斷）
        elif vol_percentile >= self.vol_percentile_threshold:
            if price > ma20 and price_change_20d > 0:
                regime = REGIME_HIGH_VOL_RALLY
            elif price < ma20 and price_change_20d < 0:
                regime = REGIME_HIGH_VOL_CRASH
            else:
                # 高波動但方向不明確 → 保持為 RALLY（偏樂觀）
                regime = REGIME_HIGH_VOL_RALLY
        # 3. BULL_TREND / BEAR_TREND: ADX > 25 + 價格方向
        elif adx > self.adx_threshold:
            if price > ma20 and price_vs_60d > 0:
                regime = REGIME_BULL_TREND
            elif price < ma20 and price_vs_60d < 0:
                regime = REGIME_BEAR_TREND
            else:
                # ADX high but direction unclear → SLOW_BULL if price above MA20
                regime = REGIME_SLOW_BULL if price > ma20 else REGIME_SIDEWAYS
        # 4. SLOW_BULL: 價格在MA20上方 + 60天上升 + 20 < ADX <= 25
        elif price > ma20 and price_vs_60d > 0 and adx > 20:
            regime = REGIME_SLOW_BULL
        # 5. SIDEWAYS: ADX < 20 或方向不明
        elif adx < 20:
            regime = REGIME_SIDEWAYS
        # 6. 其他：微弱趨勢 → SIDEWAYS
        else:
            regime = REGIME_SIDEWAYS

        return RegimeResult(
            regime=regime,
            adx=round(adx, 2),
            plus_di=round(plus_di, 2),
            minus_di=round(minus_di, 2),
            ma20=round(ma20, 2),
            price=round(price, 2),
            vol_20d=round(vol_20d, 4),
            vol_percentile=round(vol_percentile, 1),
            price_change_20d=round(price_change_20d * 100, 2),
            price_vs_ma20_pct=round(price_vs_ma20_pct, 2),
            price_vs_60d=round(price_vs_60d, 2),
            details={
                "adx_threshold": self.adx_threshold,
                "vol_percentile_threshold": self.vol_percentile_threshold,
                "crash_threshold": self.crash_threshold,
            },
        )

    def detect_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        對整個 DataFrame 逐行檢測市況

        Returns:
            DataFrame with columns: regime, adx, plus_di, minus_di, price, ma20,
                                    vol_20d, vol_percentile, price_change_20d, etc.
        """
        results = []
        for i in range(len(df)):
            r = self.detect(df, idx=i)
            results.append({
                "date": df.iloc[i]["Date"],
                "regime": r.regime,
                "adx": r.adx,
                "plus_di": r.plus_di,
                "minus_di": r.minus_di,
                "price": r.price,
                "ma20": r.ma20,
                "vol_20d": r.vol_20d,
                "vol_percentile": r.vol_percentile,
                "price_change_20d_pct": r.price_change_20d,
                "price_vs_ma20_pct": r.price_vs_ma20_pct,
                "price_vs_60d_pct": r.price_vs_60d,
            })
        return pd.DataFrame(results)

    def get_regime_distribution(self, df: pd.DataFrame) -> Dict[str, float]:
        """獲取整個數據集的市況分佈（百分比）"""
        regime_df = self.detect_all(df)
        counts = regime_df["regime"].value_counts()
        total = len(regime_df)
        return {r: round(c / total * 100, 1) for r, c in counts.items()}

    # ── 批量檢測（高性能） ──

    def detect_batch(self, df: pd.DataFrame) -> pd.Series:
        """
        批量檢測所有行的市況（向量化版本，更快）

        Returns:
            pd.Series of regime strings
        """
        # 預計算所有指標
        ma20 = self.compute_ma(df)
        adx, plus_di, minus_di = self.compute_adx(df)
        vol = self.compute_volatility(df)
        vol_pct = self.compute_vol_percentile(df, vol)
        price_chg_20 = self.compute_price_change(df, 20)

        close = df["Close"]
        price_vs_60d = close.pct_change(60).fillna(0)

        regimes = pd.Series(REGIME_SIDEWAYS, index=df.index)

        # CRASH
        regimes[price_chg_20 < self.crash_threshold] = REGIME_CRASH

        # HIGH_VOL_RALLY / HIGH_VOL_CRASH (only if not already CRASH)
        mask_high_vol = (vol_pct >= self.vol_percentile_threshold) & (regimes == REGIME_SIDEWAYS)
        regimes[mask_high_vol & (close > ma20) & (price_chg_20 > 0)] = REGIME_HIGH_VOL_RALLY
        regimes[mask_high_vol & (close < ma20) & (price_chg_20 < 0)] = REGIME_HIGH_VOL_CRASH
        # 剩餘高波動（方向不明）→ RALLY
        regimes[mask_high_vol & (regimes == REGIME_SIDEWAYS)] = REGIME_HIGH_VOL_RALLY

        # BULL / BEAR (only if not already classified)
        mask_trend = (adx > self.adx_threshold) & (regimes == REGIME_SIDEWAYS)
        regimes[mask_trend & (close > ma20) & (price_vs_60d > 0)] = REGIME_BULL_TREND
        regimes[mask_trend & (close < ma20) & (price_vs_60d < 0)] = REGIME_BEAR_TREND
        # ADX high but direction unclear → SLOW_BULL if price above MA20
        regimes[mask_trend & (close > ma20) & (regimes == REGIME_SIDEWAYS)] = REGIME_SLOW_BULL

        # SLOW_BULL: price > MA20 + up 60d + 20 < ADX <= 25
        mask_slow = (close > ma20) & (price_vs_60d > 0) & (adx > 20) & (adx <= self.adx_threshold) & (regimes == REGIME_SIDEWAYS)
        regimes[mask_slow] = REGIME_SLOW_BULL

        return regimes

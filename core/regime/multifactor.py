#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Factor Scoring Engine
============================
Scoring: momentum 40% + trend 30% + low-vol 30%
Select top 2 stocks.
"""

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import (
    TICKERS,
    MF_MOMENTUM_WEIGHT,
    MF_TREND_WEIGHT,
    MF_LOWVOL_WEIGHT,
)


def compute_mf_scores(
    inds: Dict[str, dict],
) -> List[Tuple[str, float]]:
    """
    Compute Multi-Factor scores for all tickers.

    Multi-Factor scoring:
      - Momentum (40%): 3-month return (63-day), scaled by 10
      - Trend (30%): Distance from 200MA, scaled by 10  
      - Low-Vol (30%): Lower volatility = higher score (inverted), scaled by 5

    Args:
        inds: Dict of per-ticker indicators from get_indicators()

    Returns:
        List of (ticker, score) sorted by score descending
    """
    scores = []
    for tk in TICKERS:
        price = inds[tk]["price"]
        ret3m = inds[tk]["ret3m"]
        vol20 = inds[tk]["vol20"]
        ma200 = inds[tk]["ma200"]

        if np.isnan(price) or price <= 0:
            continue

        score = 0.0

        # 1. Momentum component (40%)
        if not np.isnan(ret3m):
            score += ret3m * MF_MOMENTUM_WEIGHT * 10

        # 2. Trend component (30%) — distance above/below 200MA
        if not np.isnan(ma200) and ma200 > 0:
            distance_pct = (price - ma200) / ma200
            score += distance_pct * MF_TREND_WEIGHT * 10

        # 3. Low-vol component (30%) — lower vol = higher score
        if not np.isnan(vol20) and vol20 > 0:
            score -= vol20 * MF_LOWVOL_WEIGHT * 5

        scores.append((tk, score))

    # Sort descending
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores


def get_top_n(scores: List[Tuple[str, float]], n: int = 2) -> List[str]:
    """Get top N tickers from sorted scores."""
    return [tk for tk, _ in scores[:n]]


def compute_mf_scores_detailed(
    inds: Dict[str, dict],
) -> List[Dict]:
    """
    Compute detailed Multi-Factor scores with breakdown for reporting.
    """
    detailed = []
    for tk in TICKERS:
        price = inds[tk]["price"]
        ret3m = inds[tk]["ret3m"]
        vol20 = inds[tk]["vol20"]
        ma200 = inds[tk]["ma200"]

        if np.isnan(price) or price <= 0:
            detailed.append({
                "ticker": tk,
                "price": float(price) if not np.isnan(price) else 0,
                "score": -999,
                "momentum_score": 0,
                "trend_score": 0,
                "lowvol_score": 0,
                "skip": True,
            })
            continue

        momentum_score = 0.0
        trend_score = 0.0
        lowvol_score = 0.0

        if not np.isnan(ret3m):
            momentum_score = round(ret3m * MF_MOMENTUM_WEIGHT * 10, 4)

        if not np.isnan(ma200) and ma200 > 0:
            distance_pct = (price - ma200) / ma200
            trend_score = round(distance_pct * MF_TREND_WEIGHT * 10, 4)

        if not np.isnan(vol20) and vol20 > 0:
            lowvol_score = round(-vol20 * MF_LOWVOL_WEIGHT * 5, 4)

        total_score = momentum_score + trend_score + lowvol_score

        detailed.append({
            "ticker": tk,
            "price": round(float(price), 2),
            "score": round(total_score, 4),
            "momentum_score": momentum_score,
            "trend_score": trend_score,
            "lowvol_score": lowvol_score,
            "ret3m_pct": round(float(ret3m) * 100, 2) if not np.isnan(ret3m) else None,
            "vol20": round(float(vol20), 4) if not np.isnan(vol20) else None,
            "ma200_dist_pct": round((price - ma200) / ma200 * 100, 2) 
                if not np.isnan(ma200) and ma200 > 0 else None,
        })

    # Sort by score descending
    detailed.sort(key=lambda x: x["score"], reverse=True)
    return detailed

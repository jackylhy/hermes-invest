"""
GA 進化最強參數 — 禁止手改，呢組係經 30 代進化揀出嘅
Fitness: 39.05 | 回報: +63.65% | 夏普: 0.81 | 歷時 84s

新增股票統一用 Donchian(20,10,2.0)，待 GA 優化
"""
from dataclasses import dataclass
from typing import Dict, Union, Tuple


@dataclass(frozen=True)
class DonchianParams:
    lookback: int
    exit: int
    atr_stop: float


@dataclass(frozen=True)
class RegimeSwitchParams:
    adx_threshold: int
    don_lookback: int
    don_exit: int
    atr_stop: float


# ═══ 最強基因組 (Gen 29 + 擴充) ═══
GA_GENOME: Dict[str, Union[DonchianParams, RegimeSwitchParams, float]] = {
    # ── GA 優化組 ──
    "0700.HK": {
        "strategy": "Donchian",
        "params": DonchianParams(lookback=45, exit=10, atr_stop=2.0),
        "weight": 0.50,
        "results": {
            "train": +26.30, "test": +19.75, "full": +69.53,
            "sharpe": 1.087, "max_dd": -16.0, "trades": 4,
        }
    },
    "3690.HK": {
        "strategy": "RegimeSwitch",
        "params": RegimeSwitchParams(adx_threshold=35, don_lookback=19, don_exit=22, atr_stop=1.7),
        "weight": 0.52,
        "results": {
            "train": +41.15, "test": -0.71, "full": +61.60,
            "sharpe": 0.678, "max_dd": -25.9, "trades": 16,
        }
    },
    "9988.HK": {
        "strategy": "Donchian",
        "params": DonchianParams(lookback=39, exit=11, atr_stop=2.8),
        "weight": 0.45,
        "results": {
            "train": +11.66, "test": +6.87, "full": +59.81,
            "sharpe": 0.665, "max_dd": -29.7, "trades": 6,
        }
    },
}

# ═══ 擴充股票 (預設 Donchian 參數) ═══
_EXPAND_STOCKS = [
    "0005.HK", "0011.HK", "0016.HK", "0027.HK", "0066.HK",
    "0175.HK", "0386.HK", "0388.HK", "0823.HK", "0857.HK",
    "0883.HK", "0939.HK", "0941.HK", "0981.HK", "1024.HK",
    "1211.HK", "1288.HK", "1299.HK", "1398.HK", "1810.HK",
    "1928.HK", "2020.HK", "2269.HK", "2318.HK", "2319.HK",
    "2331.HK", "2382.HK", "2388.HK", "2628.HK", "2688.HK",
    "3968.HK", "3988.HK", "6862.HK", "9618.HK", "9888.HK",
    "9961.HK", "9999.HK",
    # ── 2026-05-22 擴充：回測驗證 + 有期權 ──
    "0002.HK", "0003.HK", "0017.HK", "0728.HK", "0762.HK",
    "1038.HK", "1093.HK", "1138.HK", "1177.HK", "1801.HK",
    "2601.HK",
]

for ticker in _EXPAND_STOCKS:
    if ticker not in GA_GENOME:
        GA_GENOME[ticker] = {
            "strategy": "Donchian",
            "params": DonchianParams(lookback=20, exit=10, atr_stop=2.0),
            "weight": 0.40,
            "results": {"train": 0, "test": 0, "full": 0, "sharpe": 0, "max_dd": 0, "trades": 0}
        }

# 組合級別
PORTFOLIO = {
    "initial_capital": 300_000,
    "total_return": +63.65,
    "final_value": 490_945,
}

# 風險參數
RISK = {
    "max_position_pct": 0.30,
    "atr_stop_multiplier": 2.0,
    "max_daily_loss": 0.05,
    "cooldown_days": 5,
}

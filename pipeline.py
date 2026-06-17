#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hermes Invest Pipeline — Daily Run 唯一入口

整合 data collection → signal analysis → backtest → report 四步，
支援獨立執行每個 step。

Usage:
    # 完整 pipeline
    python pipeline.py

    # 獨立 step
    python pipeline.py --step collect
    python pipeline.py --step backtest
    python pipeline.py --step report

    # 指定 ticker
    python pipeline.py --tickers 0700.HK,3690.HK,9988.HK
"""
import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import yaml

from utils.logger import setup_logger

logger = setup_logger("pipeline")

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIG_PATH = PROJECT_ROOT / "config" / "backtest.yaml"
OVERLAY_CONFIG_PATH = PROJECT_ROOT / "config" / "options_overlay.yaml"


class Pipeline:
    """每日 Pipeline — 四步依次執行"""

    STEPS = ["collect", "analyze", "backtest", "report"]

    def __init__(self, config_path: Path = CONFIG_PATH):
        self.config_path = config_path
        self.config = self._load_config()
        self.tickers = self.config.get("tickers", ["0700.HK", "3690.HK", "9988.HK"])
        self.results: Dict = {}

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Config ──

    def _load_config(self) -> Dict:
        """載入 backtest.yaml 配置"""
        if not self.config_path.exists():
            logger.warning("Config %s not found, using defaults", self.config_path)
            return self._default_config()

        with open(self.config_path) as f:
            config = yaml.safe_load(f)

        logger.info("Loaded config: %d tickers, %d strategies",
                     len(config.get("tickers", [])),
                     len(config.get("strategies", {})))
        return config

    @staticmethod
    def _default_config() -> Dict:
        return {
            "tickers": ["0700.HK", "3690.HK", "9988.HK"],
            "default_donchian": {"lookback": 20, "exit": 10, "atr_stop": 2.0},
            "portfolio": {"initial_capital": 100000},
        }

    @property
    def steps(self) -> List[str]:
        """可用嘅 steps 列表"""
        return list(self.STEPS)

    # ── Step 1: Data Collection ──

    def step_collect(self) -> Dict:
        """Step 1: 收集數據

        依賴 DataCollector 收集港股通資金流、期權鏈等數據。
        如果 Futu OpenD 未連接，會優雅跳過並記錄。
        """
        logger.info("📍 Step 1/4: Data Collection")

        try:
            from engine.data_collector import DataCollector
            collector = DataCollector()
            collector.connect()

            results = {
                "timestamp": datetime.now().isoformat(),
                "north_flow": collector.collect_north_flow(),
                "options": collector.collect_options(),
                "short_selling": collector.collect_short_selling(),
                "macro": collector.collect_macro(),
            }
            collector.disconnect()

            logger.info("✅ Collection complete: %d categories", len(results))
            return results

        except Exception as e:
            logger.warning("Data collection skipped: %s", e)
            return {"timestamp": datetime.now().isoformat(), "status": "skipped", "reason": str(e)}

    # ── Step 2: Analysis (Technical + Causal) ──

    def step_analyze(self) -> Dict:
        """Step 2: 技術分析 + 因果分析

        對每個 ticker 執行：
        - Donchian Channel entry/exit 信號
        - ATR 波動率計算
        - 因果鏈分析（如有 CausalExtractor）
        """
        logger.info("📍 Step 2/4: Analysis (%d tickers)", len(self.tickers))

        from utils.backtest import load_data, donchian_signals, calc_atr, estimate_volatility

        results = {}
        for ticker in self.tickers:
            try:
                df = load_data(ticker)
                entry, exit_sig, upper, lower = donchian_signals(df)
                atr = calc_atr(df)
                vol = estimate_volatility(df)

                last_close = float(df["close"].iloc[-1]) if len(df) > 0 else 0
                in_position = bool(entry.iloc[-1]) if len(entry) > 0 else False

                results[ticker] = {
                    "price": last_close,
                    "in_position": in_position,
                    "atr": float(atr.iloc[-1]) if len(atr) > 0 and not pd.isna(atr.iloc[-1]) else 0,
                    "volatility_pct": float(vol.iloc[-1] * 100) if len(vol) > 0 else 0,
                    "donchian_upper": float(upper.iloc[-1]) if len(upper) > 0 else 0,
                    "donchian_lower": float(lower.iloc[-1]) if len(lower) > 0 else 0,
                    "signal": "BUY" if in_position else "WAIT",
                }
                logger.info("  %s: %.2f → %s", ticker, last_close, results[ticker]["signal"])

            except FileNotFoundError as e:
                logger.warning("  %s: %s", ticker, e)
                results[ticker] = {"error": str(e)}

        return results

# ── Step 3: Backtest ──

    def step_backtest(self) -> Dict:
        """Step 3: 回測（Donchian Channel）

        使用 config 中每個 ticker 的參數進行 Donchian 回測。
        """
        logger.info("📍 Step 3/4: Backtest (%d tickers)", len(self.tickers))

        from utils.backtest import load_data

        strategies = self.config.get("strategies", {})
        default = self.config.get("default_donchian", {"lookback": 20, "exit": 10, "atr_stop": 2.0})
        portfolio_config = self.config.get("portfolio", {"initial_capital": 100000, "commission_rate": 0.0013,
                                                          "min_commission": 2.0, "slippage": 0.003})
        initial_capital = portfolio_config.get("initial_capital", 100000)

        # ── Options overlay config ──
        overlay_config_all = self._load_overlay_config()
        overlay_default = overlay_config_all.get("default", {})
        overlay_per_ticker = overlay_config_all.get("per_ticker", {})

        combined_results = {}
        for ticker in self.tickers:
            try:
                df = load_data(ticker)
            except FileNotFoundError:
                combined_results[ticker] = {"error": "no data"}
                continue

            params = strategies.get(ticker, default)
            lookback = params.get("lookback", default["lookback"])
            exit_lk = params.get("exit", default["exit"])
            atr_stop = params.get("atr_stop", default["atr_stop"])
            adx_th = params.get("adx_threshold", 0)

            result = _run_donchian_backtest(
                df,
                lookback=lookback,
                exit_lookback=exit_lk,
                atr_stop=atr_stop,
                initial_capital=initial_capital,
                commission_rate=portfolio_config.get("commission_rate", 0.0013),
                min_commission=portfolio_config.get("min_commission", 2.0),
                slippage=portfolio_config.get("slippage", 0.003),
                adx_threshold=adx_th,
                stop_loss_pct=params.get("stop_loss_pct", 0),
                max_hold_days=params.get("max_hold_days", 0),
                position_sizing=params.get("position_sizing", "full"),
                target_volatility=params.get("target_volatility", 0.20),
                volume_filter=params.get("volume_filter", False),
                volume_ma_period=params.get("volume_ma_period", 20),
                volume_multiplier=params.get("volume_multiplier", 1.5),
            )

            # ── Options overlay ──
            overlay_result = self._run_options_overlay(
                ticker, df, overlay_default, overlay_per_ticker,
                initial_capital
            )
            result["options_overlay"] = overlay_result

            # Combined portfolio return
            stock_return = result.get("total_return_pct", 0)
            option_pnl = overlay_result.get("total_pnl", 0)
            combined_return_pct = stock_return + (option_pnl / initial_capital * 100)
            result["combined_return_pct"] = round(combined_return_pct, 2)

            combined_results[ticker] = result

            logger.info("  %s: stock=%+.2f%% options=+%.0fHKD combined=%+.2f%%",
                         ticker, result["total_return_pct"],
                         overlay_result["total_pnl"],
                         result["combined_return_pct"])

        return {"results": combined_results, "timestamp": datetime.now().isoformat()}

    def _load_overlay_config(self) -> Dict:
        """載入 options overlay config"""
        cfg_path = Path(__file__).resolve().parent / "config" / "options_overlay.yaml"
        if not cfg_path.exists():
            return {"default": {}, "per_ticker": {}}
        import yaml
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}

    def _run_options_overlay(
        self,
        ticker: str,
        df: pd.DataFrame,
        overlay_default: Dict,
        overlay_per_ticker: Dict,
        initial_capital: float,
    ) -> Dict:
        """對一個 ticker 執行 options overlay"""
        from engine.options_overlay import OptionsOverlay, OverlayConfig

        # Merge per-ticker config over defaults
        per_ov = overlay_per_ticker.get(ticker, {})
        merged = {}
        for section in ("bps", "covered_call", "cash_secured_put"):
            merged[section] = {}
            base = overlay_default.get(section, {})
            over = per_ov.get(section, {})
            for k, v in base.items():
                merged[section][k] = over.get(k, v)
            # If per-ticker has extra keys
            for k, v in over.items():
                if k not in merged[section]:
                    merged[section][k] = v

        config = OverlayConfig.from_dict(merged)
        overlay = OptionsOverlay(df, config)

        # Build calendar from df dates in 2025
        if "date" in df.columns:
            cal = df[df["date"] >= "2025-01-01"]["date"]
        else:
            cal = pd.Series(dtype="datetime64[ns]")

        result = overlay.run_overlay(cal)
        return result

    # ── Step 4: Report ──

    def step_report(self, backtest_results: Optional[Dict] = None) -> str:
        """Step 4: 生成報告（JSON + HTML）

        Args:
            backtest_results: 可選，唔傳就用 self.results

        Returns:
            報告 HTML 字串
        """
        logger.info("📍 Step 4/4: Report")

        results = backtest_results or self.results.get("backtest", {})
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # JSON
        json_path = REPORTS_DIR / f"pipeline_report_{timestamp}.json"
        with open(json_path, "w") as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "pipeline": self.results,
                "backtest": results,
            }, f, indent=2, ensure_ascii=False)
        logger.info("  JSON: %s", json_path)

        # HTML
        html = self._generate_html(results)
        html_path = REPORTS_DIR / f"pipeline_report_{timestamp}.html"
        with open(html_path, "w") as f:
            f.write(html)
        logger.info("  HTML: %s", html_path)

        return html

    def _generate_html(self, results: Dict) -> str:
        """生成簡易 HTML 報告（含 Options Overlay 分析）"""
        rows = ""
        overlay_rows = ""
        per_ticker = results.get("results", {})

        for ticker, r in per_ticker.items():
            if "error" in r:
                rows += f"<tr><td>{ticker}</td><td colspan='6' style='color:red'>❌ {r['error']}</td></tr>\n"
                continue

            arrow = "🟢" if r.get("total_return_pct", 0) > 0 else "🔴"
            combined = r.get("combined_return_pct", r.get("total_return_pct", 0))
            rows += f"""<tr>
                <td>{ticker}</td>
                <td>{arrow} {r.get('total_return_pct', 0):+.2f}%</td>
                <td>{r.get('annual_return_pct', 0):+.2f}%</td>
                <td>{r.get('sharpe', 0):.3f}</td>
                <td>{r.get('max_dd_pct', 0):.2f}%</td>
                <td>{r.get('n_trades', 0)}</td>
                <td>{r.get('win_rate_pct', 0):.1f}%</td>
                <td>{r.get('combined_return_pct', 0):+.2f}%</td>
            </tr>\n"""

            ov = r.get("options_overlay", {})
            ov_arrow = "🟢" if ov.get("total_pnl", 0) > 0 else "🔴"
            overlay_rows += f"""<tr>
                <td>{ticker}</td>
                <td>{ov_arrow} {ov.get('total_pnl', 0):+,.0f}</td>
                <td>{ov.get('n_trades', 0)}</td>
                <td>{ov.get('win_rate_pct', 0):.1f}%</td>
                <td>{ov.get('n_winning_trades', 0)}</td>
                <td>{ov.get('avg_pnl_per_trade', 0):+,.0f}</td>
            </tr>\n"""

        return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Hermes Invest Pipeline Report</title>
<style>
  body {{ font-family: Arial, sans-serif; padding: 20px; }}
  h1 {{ color: #333; }}
  h2 {{ color: #555; margin-top: 30px; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
  th, td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
  th {{ background-color: #4CAF50; color: white; }}
  .th-opt {{ background-color: #FF8C00; }}
  .info {{ color: #666; font-size: 0.9em; margin-bottom: 20px; }}
  .note {{ color: #888; font-style: italic; font-size: 0.85em; margin-top: 5px; }}
</style></head><body>
<h1>📊 Hermes Invest Pipeline Report</h1>
<div class="info">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>

<h2>📈 正股回測 (Donchian)</h2>
<table>
<tr><th>Ticker</th><th>總回報</th><th>年化</th><th>Sharpe</th><th>MaxDD</th><th>交易</th><th>勝率</th><th>含Option</th></tr>
{rows}
</table>

<h2>📊 Options Overlay</h2>
<table>
<tr><th class="th-opt">Ticker</th><th class="th-opt">期權 P&amp;L</th><th class="th-opt">交易</th><th class="th-opt">勝率</th><th class="th-opt">獲利次數</th><th class="th-opt">平均每筆</th></tr>
{overlay_rows}
</table>
<p class="note">註：Options overlay 用 Black-Scholes 模擬，每月月尾 roll，30 DTE。BPS = Bull Put Spread (short 95% / long 90% strike)</p>
</body></html>"""

    # ── Run All Steps ──

    def run(self, steps: Optional[List[str]] = None) -> Dict:
        """執行指定 steps（預設全部）

        Args:
            steps: step 名稱列表，預設全部 4 步

        Returns:
            完整結果字典
        """
        steps = steps or self.STEPS
        logger.info("=" * 50)
        logger.info("🚀 Pipeline run: %s", ", ".join(steps))
        logger.info("=" * 50)

        if "collect" in steps:
            self.results["collection"] = self.step_collect()

        if "analyze" in steps:
            self.results["analysis"] = self.step_analyze()

        if "backtest" in steps:
            self.results["backtest"] = self.step_backtest()

        if "report" in steps:
            if "backtest" not in steps:
                # 如果 skip 咗 backtest step，用空結果
                self.results.setdefault("backtest", {})
            self.step_report()

        logger.info("=" * 50)
        logger.info("✅ Pipeline complete!")
        logger.info("=" * 50)

        return self.results


# ── 抽取式回測函數 ──

def _run_donchian_backtest(
    df,
    lookback: int = 20,
    exit_lookback: int = 10,
    atr_stop: float = 2.0,
    initial_capital: float = 100000,
    commission_rate: float = 0.0013,
    min_commission: float = 2.0,
    slippage: float = 0.003,
    adx_threshold: float = 0,
    *,
    # ── 多層出場 ──
    stop_loss_pct: float = 0,       # 固定 % 止蝕，eg 8.0 = 買入價 -8%
    max_hold_days: int = 0,          # 最長持倉日數，0 = 唔限制
    # ── Position Sizing ──
    position_sizing: str = "full",   # "full" | "kelly" | "volatility"
    target_volatility: float = 0.20, # volatility scaling 用，年化目標波動率
    # ── 成交量確認 ──
    volume_filter: bool = False,     # 突破日需要成交量確認
    volume_ma_period: int = 20,      # 成交量均線 period
    volume_multiplier: float = 1.5,  # 成交量 threshold 倍數
    # ── News-driven Entry ──
    use_news_boost: bool = False,      # 啟用消息推動加大倉位
    ticker: str = "",                  # ticker name for news lookup
):
    """
    對一個 DataFrame 執行 Donchian Channel 回測（加強版）。

    支援多層出場 (ATR stop / 固定 % stop / time stop)，
    position sizing (full / kelly / volatility scaling)，
    同成交量確認濾波。
    """
    import numpy as np
    from utils.backtest import donchian_signals, calc_atr, calc_adx, calc_sharpe, calc_max_dd, calc_annual_return

    entry, exit_sig, _, _ = donchian_signals(df, lookback, exit_lookback)
    atr = calc_atr(df)

    adx = None
    if adx_threshold > 0:
        adx = calc_adx(df)

    # ── Volume filter 用嘅 rolling mean ──
    volume_series = df["volume"]
    volume_sma = volume_series.rolling(volume_ma_period).mean() if volume_filter else None

    # ── News-driven sizing boost (1.0 = disabled, 1.0-1.5 = active) ──
    news_boost = 1.0
    if use_news_boost:
        try:
            from engine.news_signals import get_news_boost
            news_boost = get_news_boost(ticker)
        except Exception:
            news_boost = 1.0

    cap = initial_capital
    position = 0
    cost_basis = 0
    entry_price = 0
    atr_entry = 0
    entry_day = 0  # for time stop
    # rolling win/loss tracking for kelly
    trade_pnls: list = []
    equity = [initial_capital]
    trades = []
    close_prices = df["close"].values
    volumes = df["volume"].values if "volume" in df.columns else None

    for i in range(max(lookback, exit_lookback) + 1, len(df)):
        current_price = close_prices[i]

        # ── Exit checks (positioned only) ──
        force_exit = False
        exit_reason = None
        if position > 0 and cost_basis > 0:
            # 1. ATR trailing stop
            if not np.isnan(atr.iloc[i]) and atr_entry > 0:
                if current_price <= entry_price - atr_stop * atr_entry:
                    force_exit = True
                    exit_reason = "ATR_STOP"
            # 2. Hard % stop
            if not force_exit and stop_loss_pct > 0:
                stop_price = entry_price * (1 - stop_loss_pct / 100)
                if current_price <= stop_price:
                    force_exit = True
                    exit_reason = f"HARD_STOP({stop_loss_pct:.0f}%)"
            # 3. Time stop
            if not force_exit and max_hold_days > 0:
                hold_days = i - entry_day
                if hold_days >= max_hold_days:
                    force_exit = True
                    exit_reason = f"TIME_STOP({hold_days}d)"

        # ── Entry check ──
        can_enter = entry.iloc[i] and position == 0
        if can_enter and adx is not None:
            if np.isnan(adx.iloc[i]) or adx.iloc[i] < adx_threshold:
                can_enter = False
        # Volume filter
        if can_enter and volume_filter and volume_sma is not None and volumes is not None:
            if np.isnan(volume_sma.iloc[i]) or volumes[i] < volume_sma.iloc[i] * volume_multiplier:
                can_enter = False

        if can_enter:
            exec_price = current_price * (1 + slippage)

            # ── Position sizing ──
            sizing_fraction = 1.0
            if position_sizing == "kelly" and len(trade_pnls) >= 5:
                wins_k = sum(1 for p in trade_pnls if p > 0)
                losses_k = sum(1 for p in trade_pnls if p < 0)
                total_k = len(trade_pnls)
                win_rate_k = wins_k / total_k
                avg_win = np.mean([p for p in trade_pnls if p > 0]) if wins_k > 0 else 0
                avg_loss = abs(np.mean([p for p in trade_pnls if p < 0])) if losses_k > 0 else 1
                b_k = avg_win / avg_loss if avg_loss > 0 else 1
                if b_k > 0 and win_rate_k < 1.0:
                    kelly_f = (win_rate_k * b_k - (1 - win_rate_k)) / b_k
                    # 半 Kelly (保守)
                    sizing_fraction = max(0.05, min(1.0, kelly_f * 0.5))

            elif position_sizing == "volatility":
                recent_rets = close_prices[max(0, i - 20):i + 1]
                if len(recent_rets) > 1:
                    daily_rets = np.diff(recent_rets) / recent_rets[:-1]
                    current_vol = float(np.std(daily_rets, ddof=1) * np.sqrt(252))
                    if current_vol > 0:
                        sizing_fraction = max(0.05, min(1.0, target_volatility / current_vol))

            # ── Apply news boost to sizing ──
            boosted_fraction = min(sizing_fraction * news_boost, 1.5)
            shares = (cap * boosted_fraction) / exec_price
            if shares > 0:
                cost = shares * exec_price
                commission = max(cost * commission_rate, min_commission)
                total_cost = cost + commission
                position = shares
                cost_basis = total_cost
                entry_price = exec_price
                atr_entry = atr.iloc[i] if not np.isnan(atr.iloc[i]) else 0
                entry_day = i
                cap -= total_cost
                trades.append({"type": "BUY", "price": exec_price, "shares": shares,
                              "fraction": round(sizing_fraction, 3)})

        # ── Exit ──
        elif (exit_sig.iloc[i] or force_exit) and position > 0 and cost_basis > 0:
            exec_price = current_price * (1 - slippage)
            proceeds = position * exec_price
            commission = max(proceeds * commission_rate, min_commission)
            net = proceeds - commission
            pnl = net - cost_basis
            cap += net
            trade_pnls.append(pnl)
            trades.append({"type": "SELL", "price": exec_price, "pnl": pnl, "reason": exit_reason or "CHANNEL"})
            position = 0
            cost_basis = 0
            entry_price = 0
            atr_entry = 0
            entry_day = 0

        equity.append(cap + (position * current_price if position > 0 else 0))

    sells = [t for t in trades if t["type"] == "SELL"]
    n_trades = len(sells)
    total_return = (equity[-1] - initial_capital) / initial_capital * 100 if len(equity) > 1 else 0
    wins = sum(1 for t in sells if t.get("pnl", 0) > 0)
    win_rate = wins / n_trades * 100 if n_trades > 0 else 0

    return {
        "equity": equity,
        "trades": trades,
        "params": {"lookback": lookback, "exit": exit_lookback, "atr_stop": atr_stop},
        "total_return_pct": round(total_return, 2),
        "sharpe": round(calc_sharpe(equity), 3),
        "max_dd_pct": round(calc_max_dd(equity), 2),
        "annual_return_pct": round(calc_annual_return(equity), 2),
        "n_trades": n_trades,
        "win_rate_pct": round(win_rate, 1),
        "final_equity": round(equity[-1], 2) if equity else initial_capital,
    }


def run_pipeline(
    tickers: Optional[List[str]] = None,
    steps: Optional[List[str]] = None,
    config_path: Optional[Path] = None,
) -> Dict:
    """便捷函數 — 一鍵執行 pipeline

    Args:
        tickers: 目標股票列表
        steps: step 名稱列表
        config_path: config 路徑

    Returns:
        完整結果字典
    """
    pipeline = Pipeline(config_path or CONFIG_PATH)
    if tickers:
        pipeline.tickers = tickers
    return pipeline.run(steps)


# ── CLI ──

def main():
    parser = argparse.ArgumentParser(description="Hermes Invest Daily Pipeline")
    parser.add_argument("--step", "-s", type=str, default=None,
                        help="執行單一 step: collect / analyze / backtest / report")
    parser.add_argument("--tickers", "-t", type=str, default=None,
                        help="目標股票，逗號分隔 (default: config)")
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="自訂 config 路徑")

    args = parser.parse_args()

    steps = [args.step] if args.step else None
    tickers = [t.strip() for t in args.tickers.split(",")] if args.tickers else None
    config_path = Path(args.config) if args.config else None

    run_pipeline(tickers=tickers, steps=steps, config_path=config_path)


if __name__ == "__main__":
    main()

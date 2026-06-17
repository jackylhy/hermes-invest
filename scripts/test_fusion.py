#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

End-to-End 投資系統融合測試
收集技術+因果+資金流+情緒 → SignalFusionEngine → 最終信號

Usage:
    python test_fusion.py                        # 3 隻重點股票
    python test_fusion.py --tickers 0700,3690,9988,1211
"""


import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

# 項目根目錄
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.stocks_config import TICKERS, NAME_MAP, STRATEGIES, DEFAULT_DONCHIAN
from strategies.live_signals import DonchianEngine, RegimeSwitchEngine
from engine.signal_fusion import SignalFusionEngine
from risk.risk_guard import RiskGuard, GuardSignal

TEST_TICKERS = ["0700.HK", "3690.HK", "9988.HK"]


# ═══════════════════════════════════════════════════════════
# 1. 技術信號
# ═══════════════════════════════════════════════════════════

def get_technical_signals(tickers: List[str]) -> Dict[str, Dict]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
用 Futu SDK 攞 kline + 策略引擎計算技術信號"""
    try:
        from futu import OpenQuoteContext, KLType, RET_OK
    except ImportError:
        print("[技術] futu-api 未安裝")
        return {}

    results = {}
    futu_codes = []
    for t in tickers:
        parts = t.split(".")
        futu_codes.append(f"{parts[1]}.{int(parts[0]):05d}")
    code_map = dict(zip(futu_codes, tickers))

    quote_ctx = None
    try:
        quote_ctx = OpenQuoteContext("127.0.0.1", 11111)
        print(f"[技術] 已連接 Futu OpenD")

        for futu_code, ticker in code_map.items():
            try:
                ret, df, _ = quote_ctx.request_history_kline(
                    futu_code, start="2026-01-01", ktype=KLType.K_DAY, max_count=120
                )
                if ret != RET_OK or df.empty:
                    print(f"  {ticker}: 冇 kline 數據")
                    continue

                # 標準化 column
                df = df.rename(columns={
                    "open": "open", "close": "close",
                    "high": "high", "low": "low", "volume": "volume",
                })

                # 攞策略配置
                strategy_cfg = STRATEGIES.get(ticker, DEFAULT_DONCHIAN)
                strategy_name = strategy_cfg.get("strategy", "Donchian")

                # 建立引擎（用正確嘅參數名）
                if strategy_name == "RegimeSwitch":
                    engine = RegimeSwitchEngine(
                        adx_threshold=strategy_cfg.get("adx_threshold", 35),
                        don_lb=strategy_cfg.get("lookback", 19),
                        don_ex=strategy_cfg.get("exit", 22),
                        atr_stop=strategy_cfg.get("atr_stop", 1.7),
                    )
                else:
                    engine = DonchianEngine(
                        lookback=strategy_cfg.get("lookback", 20),
                        exit_period=strategy_cfg.get("exit", 10),
                        atr_stop=strategy_cfg.get("atr_stop", 2.0),
                    )

                # 計算 entry/exit/stop
                entry, exit_sig, stop_level = engine.compute(df)

                # 判斷最新信號
                latest_entry = bool(entry.iloc[-1]) if not pd.isna(entry.iloc[-1]) else False
                latest_exit = bool(exit_sig.iloc[-1]) if not pd.isna(exit_sig.iloc[-1]) else False
                current_price = float(df["close"].iloc[-1])

                if latest_entry and not latest_exit:
                    signal = "BUY"
                    confidence = 0.70
                    reason = f"突破 Donchian 上軌"
                elif latest_exit:
                    signal = "SELL"
                    confidence = 0.75
                    reason = f"跌破 Donchian 下軌"
                else:
                    signal = "HOLD"
                    confidence = 0.50
                    reason = f"無觸發，價格區間內"

                # ── Continuous technical score (Donchian position) ──
                # 用標準 20 日 Donchian channel（唔好用策略優化參數，太長太極端）
                h2, l2, c2 = df["high"], df["low"], df["close"]
                upper20 = h2.rolling(20).max().iloc[-1]
                lower20 = l2.rolling(20).min().iloc[-1]
                if upper20 > lower20:
                    position = (current_price - lower20) / (upper20 - lower20)
                    tech_score = max(-1.0, min(1.0, round(position * 2 - 1, 3)))
                else:
                    tech_score = 0.0

                # 計 ATR
                h, l, c = df["high"], df["low"], df["close"]
                tr = np.maximum(h - l, np.maximum(
                    abs(h - c.shift()), abs(l - c.shift())
                ))
                atr = float(tr.rolling(14).mean().iloc[-1])
                atr_pct = atr / current_price if current_price > 0 else 0.03

                results[ticker] = {
                    "signal": signal,
                    "confidence": round(max(0.3, abs(tech_score) + 0.3), 2),  # 用 continuous score
                    "strategy": strategy_name,
                    "reason": reason,
                    "price": round(current_price, 2),
                    "atr": round(atr, 2),
                    "atr_pct": round(atr_pct, 4),
                    "tech_score": tech_score,  # continuous -1 to +1
                }

                emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "⚪"}
                pos_bar = "█" * int(abs(tech_score) * 10)
                pos_sign = "+" if tech_score >= 0 else ""
                print(f"  {ticker}: {emoji.get(signal,'')} {signal} "
                      f"(tech={pos_sign}{tech_score:.2f} {pos_bar}, "
                      f"價={current_price:.2f}, ATR={atr:.2f})")

            except Exception as e:
                print(f"  {ticker}: 技術信號出錯 - {e}")
                import traceback
                traceback.print_exc()

    except Exception as e:
        print(f"[技術] Futu 連接失敗: {e}")
    finally:
        if quote_ctx:
            quote_ctx.close()

    return results


# ═══════════════════════════════════════════════════════════
# 2. 因果信號（新聞）
# ═══════════════════════════════════════════════════════════

def get_causal_signals(tickers: List[str]) -> Dict[str, Dict]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    兩層因果分析：關鍵字計數（第一層）+ DeepSeek 因果鏈（第二層）
    - 第一層：快速關鍵字計數（即時可用）
    - 第二層：DeepSeek 分析新聞標題間嘅因果關係（「X 導致 Y」）
    - 最終合併：DeepSeek 70% + 關鍵字 30%（如有；否則純關鍵字）
    """

    import urllib.request
    import urllib.parse

    base_url = "https://ai-news-search.futunn.com/news_search"
    keyword_scores = {}  # 第一層：關鍵字
    ticker_titles = {}   # 儲存新聞標題俾 DeepSeek 用
    ticker_items = {}    # 原始 items

    # ── 第一層：撈新聞 + 關鍵字計分 ──
    print("  第一層：關鍵字計數...")
    for ticker in tickers:
        name = NAME_MAP.get(ticker, ticker)
        try:
            params = urllib.parse.urlencode({
                "keyword": name,
                "size": 5,
                "news_type": "1",
                "sort_type": "2",
            })
            url = f"{base_url}?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "hermes-test/1.0"})

            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read())

            if data.get("code") != 0 or not data.get("data"):
                keyword_scores[ticker] = 0.0
                ticker_titles[ticker] = []
                ticker_items[ticker] = []
                print(f"  {ticker}: 冇新聞")
                continue

            items = data["data"][:5]
            ticker_items[ticker] = items
            titles = " ".join(it.get("title", "") for it in items)
            ticker_titles[ticker] = [it.get("title", "") for it in items]

            # 關鍵字計分
            bullish = sum(titles.count(w) for w in [
                "回购", "回購", "增持", "突破", "利好", "上调", "上調", "净流入", "淨流入",
                "增长", "增長", "买入", "買入", "升级", "升級", "强劲", "強勁", "创新高", "創新高",
                "反弹", "反彈", "稳健", "穩健", "评级", "評級",
            ])
            bearish = sum(titles.count(w) for w in [
                "沽空", "减持", "減持", "利空", "警告", "调查", "調查", "罚款", "罰款",
                "下调", "下調", "净流出", "淨流出", "萎缩", "萎縮", "暴跌", "裁员", "裁員",
            ])
            score = (bullish - bearish) * 0.3
            score = max(-3, min(3, score))
            keyword_scores[ticker] = score

            emoji_short = "🟢" if score > 0.5 else ("🔴" if score < -0.5 else ("🟡" if score != 0 else "⚪"))
            print(f"  {ticker}: {emoji_short} kw={score:+.1f} ({len(items)}條)")

        except Exception as e:
            print(f"  {ticker}: 新聞 API 出錯 - {e}")
            keyword_scores[ticker] = 0.0
            ticker_titles[ticker] = []
            ticker_items[ticker] = []

    # ── 第二層：DeepSeek 因果鏈分析 ──
    tickers_with_news = {t: ti for t, ti in ticker_titles.items() if ti}
    deepseek_scores = None

    if tickers_with_news:
        deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if deepseek_key:
            print("  第二層：DeepSeek 因果鏈分析...")
            try:
                stock_blocks = []
                for ticker, titles in tickers_with_news.items():
                    name = NAME_MAP.get(ticker, ticker)
                    titles_text = "\n".join(f"  - {t}" for t in titles)
                    stock_blocks.append(f"{ticker} ({name}):\n{titles_text}")

                prompt = (
                    "你係一個專業嘅港股因果分析師。以下係各股票最近嘅新聞標題，"
                    "請分析每隻股票嘅因果鏈：邊啲宏觀/行業/公司事件會導致股價點變？\n\n"
                    "評分準則（impact score，-3 到 +3）：\n"
                    "  +3：重大因果利好（政策、新產品、大筆回購會推算 +15% 以上升幅）\n"
                    "  +2：明確利好（業績增長、大行上調，因果鏈清晰）\n"
                    "  +1：輕微利好（消息正面但因果鏈弱）\n"
                    "   0：中性 / 冇明顯因果關係\n"
                    "  -1：輕微利空（負面但影響有限）\n"
                    "  -2：明確利空（下調、政策收緊、市場萎縮）\n"
                    "  -3：重大因果利空（罰款、調查、行業災難）\n\n"
                    "新聞標題：\n\n" + "\n\n".join(stock_blocks) + "\n\n"
                    "請嚴格按以下 JSON 格式回覆（唔好加任何其他文字）：\n"
                    '{"TICKER": impact_score, "TICKER": impact_score, ...}'
                )

                req_body = json.dumps({
                    "model": "deepseek-chat",
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a causal analyst for stock markets. Reply ONLY with valid JSON mapping ticker to integer score. No markdown, no explanation.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 1000,
                }).encode("utf-8")

                api_req = urllib.request.Request(
                    "https://api.deepseek.com/chat/completions",
                    data=req_body,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {deepseek_key}",
                    },
                )

                with urllib.request.urlopen(api_req, timeout=60) as resp:
                    api_resp = json.loads(resp.read())

                content = api_resp["choices"][0]["message"]["content"].strip()
                if content.startswith("```"):
                    content = content.split("\n", 1)[-1] if "\n" in content else content[3:]
                    if content.endswith("```"):
                        content = content.rsplit("\n", 1)[0] if "\n" in content else content[:-3]
                    content = content.strip()

                deepseek_scores = json.loads(content)
                print(f"  [DeepSeek 因果] 成功分析 {len(deepseek_scores)} 隻股票")

            except Exception as e:
                print(f"  [DeepSeek 因果] API 失敗: {e}，用關鍵字 only")
                deepseek_scores = None
        else:
            print("  第二層：DEEPSEEK_API_KEY 未設定，用關鍵字 only")
    else:
        print("  第二層：冇股票有新聞，跳過 DeepSeek")

    # ── 合併分數：DeepSeek 70% + 關鍵字 30% ──
    results = {}
    for ticker in tickers:
        kw = keyword_scores.get(ticker, 0.0)
        items = ticker_items.get(ticker, [])

        if deepseek_scores and ticker in deepseek_scores:
            ds_raw = float(deepseek_scores[ticker])
            ds_raw = max(-3, min(3, ds_raw))
            # 合併
            score = ds_raw * 0.7 + kw * 0.3
            source = f"DeepSeek+KW"
        else:
            score = kw
            source = "KW only"

        score = round(max(-3, min(3, score)), 2)
        confidence = min(0.85, abs(score) / 3 + 0.15)

        results[ticker] = {
            "impact_score": score,
            "confidence": round(confidence, 2),
            "event_count": len(items),
            "top_titles": [it.get("title", "")[:60] for it in items[:3]],
            "_source": source,
        }

        if score > 0.5:
            emoji = "🟢利好"
        elif score < -0.5:
            emoji = "🔴利空"
        elif score != 0:
            emoji = "🟡輕微"
        else:
            emoji = "⚪中性"

        print(f"  {ticker}: {emoji} impact={score:+.1f} conf={confidence:.0%} [{source}]")
        for t in results[ticker].get("top_titles", [])[:2]:
            print(f"    └ {t}")

    return results


# ═══════════════════════════════════════════════════════════
# 3. 資金流 + 沽空
# ═══════════════════════════════════════════════════════════

def get_per_stock_capital_flow(quote_ctx, tickers: List[str]) -> Dict[str, Dict]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
用 Futu get_capital_flow() 攞個股資金流"""
    try:
        from futu import RET_OK
    except ImportError:
        return {}

    results = {}
    futu_codes = []
    for t in tickers:
        parts = t.split(".")
        futu_codes.append((f"{parts[1]}.{int(parts[0]):05d}", t))

    for futu_code, ticker in futu_codes:
        try:
            ret, data = quote_ctx.get_capital_flow(futu_code, period_type='INTRADAY')
            if ret == RET_OK and not data.empty:
                latest = data.iloc[-1]
                # in_flow 實際上係 net flow（唔係 gross）
                net_inflow = float(latest.get("in_flow", 0))
                results[ticker] = {
                    "net_flow": net_inflow,
                    "direction": "inflow" if net_inflow > 0 else ("outflow" if net_inflow < 0 else "neutral"),
                    "source": "futu_per_stock",
                }
            else:
                results[ticker] = {"net_flow": 0, "direction": "neutral", "source": "futu_per_stock"}
        except Exception:
            results[ticker] = {"net_flow": 0, "direction": "neutral", "source": "futu_per_stock"}

    return results

def get_market_data() -> tuple:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
載入港股通資金流 + 沽空數據"""
    # 資金流
    north_dir = PROJECT_ROOT / "data" / "north_flow"
    north_files = sorted(north_dir.glob("north_flow_*.json"), reverse=True) if north_dir.exists() else []
    capital_flows = {}
    if north_files:
        with open(north_files[0]) as f:
            capital_flows = json.load(f).get("signal_format", {})
        south_net = capital_flows.get("HK_MARKET", {}).get("southbound_net_billion_rmb", "?")
        print(f"[資金流] {north_files[0].name}: 南向淨買入={south_net}億 RMB")
    else:
        print("[資金流] 冇數據")

    # 沽空
    short_dir = PROJECT_ROOT / "data" / "short_selling"
    short_files = sorted(short_dir.glob("short_selling_*.json"), reverse=True) if short_dir.exists() else []
    short_sellings = {}
    if short_files:
        with open(short_files[0]) as f:
            data = json.load(f)
            short_sellings = data.get("signal_format", {})
        summary = data.get("summary", {})
        print(f"[沽空] {short_files[0].name}: {summary.get('total_stocks','?')}隻, "
              f"高警戒={summary.get('high_alert_count',0)}, "
              f"中警戒={summary.get('medium_alert_count',0)}")
    else:
        print("[沽空] 冇數據")

    return capital_flows, short_sellings


# ═══════════════════════════════════════════════════════════
# 4. 情緒信號
# ═══════════════════════════════════════════════════════════

def get_sentiment_signals(tickers: List[str]) -> Dict[str, Dict]:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    用 Futu news_search API 攞新聞標題 → DeepSeek batch 情感分類
    Fallback: 關鍵字計數
    """

    import urllib.request
    import urllib.parse

    results = {}
    base_url = "https://ai-news-search.futunn.com/news_search"

    # ── Step 1: Fetch news titles for all tickers ──
    ticker_titles: Dict[str, List[str]] = {}

    for ticker in tickers:
        name = NAME_MAP.get(ticker, ticker)
        try:
            params = urllib.parse.urlencode({
                "keyword": name,
                "size": 5,
                "news_type": "1",
                "sort_type": "2",
            })
            url = f"{base_url}?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "hermes-test/1.0"})

            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read())

            if data.get("code") != 0 or not data.get("data"):
                ticker_titles[ticker] = []
                print(f"  {ticker}: 冇新聞標題")
                continue

            titles = [it.get("title", "") for it in data["data"][:5]]
            ticker_titles[ticker] = titles
            print(f"  {ticker}: 攞到 {len(titles)} 條新聞")

        except Exception as e:
            print(f"  {ticker}: 新聞 API 出錯 - {e}")
            ticker_titles[ticker] = []

    # ── Step 2: Batch classify via DeepSeek ──
    tickers_with_news = {t: ti for t, ti in ticker_titles.items() if ti}
    deepseek_scores = None

    if tickers_with_news:
        deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if deepseek_key:
            try:
                # Build batch prompt: one block per ticker with its news titles
                stock_blocks = []
                for ticker, titles in tickers_with_news.items():
                    name = NAME_MAP.get(ticker, ticker)
                    titles_text = "\n".join(f"  - {t}" for t in titles)
                    stock_blocks.append(f"{ticker} ({name}):\n{titles_text}")

                prompt = (
                    "你係一個專業嘅港股情緒分析師。以下係各股票最近嘅新聞標題，請根據標題內容判斷整體市場情緒。\n"
                    "對每隻股票，評分 -100（極度悲觀）到 +100（極度樂觀）。\n"
                    "評分準則：\n"
                    "  +80~+100：重大利好（回購、強勁業績、大行上調、政策大利好）\n"
                    "  +40~+79：溫和利好（增持、增長、突破）\n"
                    "  -40~+39：中性（消息混雜或冇明顯方向）\n"
                    "  -79~-40：溫和利空（減持、下調、萎縮）\n"
                    "  -100~-80：重大利空（調查、罰款、暴跌、裁員）\n\n"
                    "新聞標題：\n\n" + "\n\n".join(stock_blocks) + "\n\n"
                    "請嚴格按以下 JSON 格式回覆（唔好加任何其他文字）：\n"
                    '{"TICKER": 分數, "TICKER": 分數, ...}'
                )

                req_body = json.dumps({
                    "model": "deepseek-chat",
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a sentiment analyst. Reply ONLY with valid JSON. No markdown, no explanation.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 1000,
                }).encode("utf-8")

                api_req = urllib.request.Request(
                    "https://api.deepseek.com/chat/completions",
                    data=req_body,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {deepseek_key}",
                    },
                )

                with urllib.request.urlopen(api_req, timeout=60) as resp:
                    api_resp = json.loads(resp.read())

                content = api_resp["choices"][0]["message"]["content"].strip()

                # Clean up markdown code fences if present
                if content.startswith("```"):
                    content = content.split("\n", 1)[-1] if "\n" in content else content[3:]
                    if content.endswith("```"):
                        content = content.rsplit("\n", 1)[0] if "\n" in content else content[:-3]
                    content = content.strip()

                deepseek_scores = json.loads(content)
                print(f"  [DeepSeek] 成功分類 {len(deepseek_scores)} 隻股票")

            except Exception as e:
                print(f"  [DeepSeek] API 失敗: {e}")
                deepseek_scores = None
        else:
            print("  [DeepSeek] DEEPSEEK_API_KEY 未設定，用關鍵字 fallback")
    else:
        print("  [情緒] 所有股票都冇新聞，全用中性分")

    # ── Step 3: Map scores → output format ──
    bullish_kw = [
        "回购", "回購", "增持", "突破", "利好", "上调", "上調", "净流入", "淨流入",
        "增长", "增長", "买入", "買入", "升级", "升級", "强劲", "強勁", "创新高", "創新高",
        "反弹", "反彈", "稳健", "穩健", "评级", "評級",
    ]
    bearish_kw = [
        "沽空", "减持", "減持", "利空", "警告", "调查", "調查", "罚款", "罰款",
        "下调", "下調", "净流出", "淨流出", "萎缩", "萎縮", "暴跌", "裁员", "裁員",
    ]

    for ticker in tickers:
        titles = ticker_titles.get(ticker, [])
        titles_text = " ".join(titles)
        bullish = sum(titles_text.count(w) for w in bullish_kw)
        bearish = sum(titles_text.count(w) for w in bearish_kw)

        if deepseek_scores and ticker in deepseek_scores:
            raw_score = float(deepseek_scores[ticker])
            raw_score = max(-100, min(100, raw_score))
            # Convert -100..+100 → 0..100
            overall_score = round((raw_score + 100) / 2, 1)

            rating = "BUY" if raw_score > 20 else ("SELL" if raw_score < -20 else "HOLD")

            results[ticker] = {
                "overall_score": overall_score,
                "rating": rating,
                "bullish": bullish,
                "bearish": bearish,
            }

            emoji = "🟢" if rating == "BUY" else ("🔴" if rating == "SELL" else "⚪")
            print(f"  {ticker}: {emoji} {rating} "
                  f"(分={overall_score:.0f}, DS raw={raw_score:+.0f}, 好淡={bullish}/{bearish})")

        else:
            # ── Fallback: keyword-based scoring ──
            net = bullish - bearish
            overall_score = 50 + max(-50, min(50, net * 10))

            rating = "BUY" if overall_score > 60 else ("SELL" if overall_score < 40 else "HOLD")

            results[ticker] = {
                "overall_score": round(overall_score, 1),
                "rating": rating,
                "bullish": bullish,
                "bearish": bearish,
            }

            emoji = "🟢" if rating == "BUY" else ("🔴" if rating == "SELL" else "⚪")
            source = "關鍵字 fallback" if titles else "冇新聞"
            print(f"  {ticker}: {emoji} {rating} "
                  f"(分={overall_score:.0f}, {source}, 好淡={bullish}/{bearish})")

    return results


# ═══════════════════════════════════════════════════════════
# 5. 融合！
# ═══════════════════════════════════════════════════════════

def run_fusion(
    technicals: Dict,
    causals: Dict,
    capital_flows: Dict,
    sentiments: Dict,
    short_sellings: Dict,
    tickers: List[str],
    per_stock_flows: Dict = None,
):
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
四維融合 → 最終信號"""
    engine = SignalFusionEngine()

    print(f"\n{'='*70}")
    print(f"  📊 四維信號融合結果")
    print(f"  技術(40%) + 因果(30%) + 資金流(20%) + 情緒(10%)")
    print(f"  時間: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*70}")

    # fuse() 期望 causal/capital_flow 係 dict-of-dicts indexed by ticker

    market_flow = capital_flows.get("HK_MARKET", {})
    south_net = market_flow.get("southbound_net_billion_rmb", 0)

    cap_per_ticker = {}
    for ticker in tickers:
        # 合併：港股通資金流 + 個股資金流 + 沽空
        per_stock = (per_stock_flows or {}).get(ticker, {})
        short = short_sellings.get(ticker, {})
        short_rate = short.get("short_sell_rate", 0)

        # 個股資金流
        ps_net = per_stock.get("net_flow", 0)
        ps_dir = per_stock.get("direction", "neutral")

        # 港股通市場級別資金流（按比例攤分）
        market_net = south_net * 1e8 / len(tickers) if south_net > 2.0 else 0

        # 合併 net flow
        total_net = market_net + ps_net

        # 判斷方向
        if short_rate > 0.25:
            direction = "outflow"
        elif ps_dir == "inflow" and total_net > 0:
            direction = "inflow"
        elif ps_dir == "outflow" and total_net < 0:
            direction = "outflow"
        elif south_net > 2.0:
            direction = "inflow"
        elif south_net < -2.0:
            direction = "outflow"
        else:
            direction = "neutral"

        cap_per_ticker[ticker] = {
            "net_flow": abs(total_net) if direction != "neutral" else 0,
            "direction": direction,
            "market_flow_billion": round(south_net, 1),
            "per_stock_flow": round(ps_net, 0),
        }

    price_per_ticker = {}
    for ticker in tickers:
        tech = technicals.get(ticker)
        if tech and tech.get("price", 0) > 0:
            price_per_ticker[ticker] = {"price": tech["price"], "atr_pct": tech.get("atr_pct", 0.03)}

    signals = []
    for ticker in tickers:
        tech = technicals.get(ticker)

        # fuse() 用 ticker 做 key 從 dict 中提取 → 傳成個 dict
        result = engine.fuse(
            ticker=ticker,
            technical=tech,
            causal=causals,               # full dict indexed by ticker
            capital_flow=cap_per_ticker,  # full dict indexed by ticker
            sentiment=sentiments.get(ticker),  # per-ticker dict (not full dict)
            price_data=price_per_ticker.get(ticker),
        )
        signals.append(result)
        # ── 格式化輸出 ──
        name = NAME_MAP.get(ticker, ticker)
        action_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "⚪"}
        tier_emoji = {"STRONG": "🔥🔥🔥", "MODERATE": "🔥🔥", "WEAK": "🔥", "OPPOSE": "❄️"}

        print(f"\n{'─'*60}")
        print(f"  {name} ({ticker})")
        print(f"  {action_emoji.get(result.action, '')} **{result.action}** | "
              f"信心: **{result.confidence:.0%}** | "
              f"{tier_emoji.get(result.tier, '')} {result.tier}")

        if result.price > 0:
            print(f"  價格: {result.price:.2f} | "
                  f"目標: {result.target_price:.2f} | "
                  f"止蝕: {result.stop_loss:.2f} | "
                  f"R/R: {result.risk_reward_ratio:.2f}")

        # 各維度分數
        dims = result.dimensions
        dim_names = {"technical": "技術", "causal": "因果",
                     "capital_flow": "資金流", "sentiment": "情緒"}
        dim_strs = []
        for k, v in dims.items():
            bar = "█" * int(abs(v) * 10)
            sign = "+" if v >= 0 else ""
            dim_strs.append(f"{dim_names.get(k, k)}: {sign}{v:.2f} {bar}")
        print("  " + "\n  ".join(dim_strs))

        # 原因
        if result.reasons:
            for reason in result.reasons:
                print(f"  {reason}")

        # 衝突
        if result.conflicts:
            print(f"  ⚠️ 衝突:")
            for c in result.conflicts:
                print(f"    {c}")

    # ── 摘要 ──
    print(f"\n{'='*70}")
    print(f"  📋 摘要")
    buy_count = sum(1 for s in signals if s.action == "BUY")

    # ── RiskGuard 狀態 ──
    guard = RiskGuard(atr_stop_multiple=2.0)
    for ticker in tickers:
        tech = technicals.get(ticker, {})
        # 搵返呢個 ticker 嘅 result
        result = None
        for s in signals:
            if s.ticker == ticker:
                result = s
                break
        if result and result.action == "BUY" and result.price > 0:
            atr_val = tech.get("atr", result.price * 0.03)
            guard.set_stop(ticker, result.price, atr_val)

    if guard.get_all_positions():
        print(f"\n  🛡️ RiskGuard 活躍倉位:")
        print(guard.summary())
    sell_count = sum(1 for s in signals if s.action == "SELL")
    hold_count = sum(1 for s in signals if s.action == "HOLD")
    strong_count = sum(1 for s in signals if s.tier == "STRONG")
    moderate_count = sum(1 for s in signals if s.tier == "MODERATE")
    print(f"  買入: {buy_count} | 賣出: {sell_count} | 持有: {hold_count}")
    print(f"  強烈建議: {strong_count} | 適度建議: {moderate_count}")

    # 排最佳
    scored = sorted(signals, key=lambda s: s.confidence * (
        1 if s.action == "BUY" else -1 if s.action == "SELL" else 0
    ), reverse=True)

    print(f"\n  🎯 信號排名:")
    for i, s in enumerate(scored):
        name = NAME_MAP.get(s.ticker, s.ticker)
        a = "買" if s.action == "BUY" else ("賣" if s.action == "SELL" else "持")
        print(f"  {i+1}. {name}: {a}入 (信心={s.confidence:.0%}, 目標={s.target_price:.2f})")

    print(f"{'='*70}")
    return signals


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="投資系統 End-to-End 融合測試")
    parser.add_argument("--tickers", type=str, help="逗號分隔 (例如: 0700,3690,9988)")
    parser.add_argument("--skip-news", action="store_true")
    parser.add_argument("--skip-sentiment", action="store_true")
    args = parser.parse_args()

    if args.tickers:
        tickers = [f"{t.strip()}.HK" if not t.strip().endswith(".HK") else t.strip()
                   for t in args.tickers.split(",")]
    else:
        tickers = TICKERS

    print(f"\n{'='*70}")
    print(f"  🚀 Hermes 自主投資系統 — 全維度融合測試")
    print(f"  股票: {', '.join(NAME_MAP.get(t, t) for t in tickers)}")
    print(f"  時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    # 1. 技術信號
    print("═══ 維度 1/4: 技術信號 (Futu K線 + Donchian/RegimeSwitch) ═══")
    t0 = time.time()
    technicals = get_technical_signals(tickers)
    print(f"  ⏱ {time.time()-t0:.1f}s\n")

    # 2. 因果信號
    if not args.skip_news:
        print("═══ 維度 2/4: 因果信號 (Futu 新聞 API → 情感分析) ═══")
        t0 = time.time()
        causals = get_causal_signals(tickers)
        print(f"  ⏱ {time.time()-t0:.1f}s\n")
    else:
        print("═══ 維度 2/4: 因果信號 ═══ [跳過]")
        causals = {}

    # 3. 資金流
    print("═══ 維度 3/4: 資金流 (港股通 + 個股資金流 + 沽空) ═══")
    capital_flows, short_sellings = get_market_data()

    # 額外：個股資金流（用同一個 Futu connection）
    per_stock_flows = {}
    try:
        from futu import OpenQuoteContext
        fq = OpenQuoteContext("127.0.0.1", 11111)
        per_stock_flows = get_per_stock_capital_flow(fq, tickers)
        fq.close()
        non_zero = sum(1 for v in per_stock_flows.values() if v.get("net_flow", 0) != 0)
        print(f"[個股資金流] {non_zero}/{len(tickers)} 隻有數據")
    except Exception as e:
        print(f"[個股資金流] 唔可用 ({e})")

    # 4. 情緒
    if not args.skip_sentiment:
        print(f"\n═══ 維度 4/4: 情緒信號 ═══")
        t0 = time.time()
        sentiments = get_sentiment_signals(tickers)
        print(f"  ⏱ {time.time()-t0:.1f}s\n")
    else:
        print(f"\n═══ 維度 4/4: 情緒信號 ═══ [跳過]")
        sentiments = {}

    # 5. 融合
    signals = run_fusion(technicals, causals, capital_flows, sentiments, short_sellings, tickers, per_stock_flows)

    return signals


if __name__ == "__main__":
    main()

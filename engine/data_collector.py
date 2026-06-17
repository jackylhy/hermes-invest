#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多維數據收集器 — 港股通資金流、期權異動、賣空數據、宏觀指標、資金流

Usage:
    from engine.data_collector import DataCollector
    dc = DataCollector()
    dc.collect_all()

    # 或獨立運行
    python -m engine.data_collector
"""

import json
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# Futu SDK
try:
    import futu as ft
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False

# 項目根目錄
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# 目標股票
TICKERS = ["0700.HK", "3690.HK", "9988.HK"]
FUTU_TICKERS = ["HK.00700", "HK.03690", "HK.09988"]  # Futu ticker 格式
NAME_MAP = {"0700.HK": "騰訊", "3690.HK": "美團", "9988.HK": "阿里巴巴"}

# Logging
logger = logging.getLogger("data_collector")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)


class DataCollector:
    """多維數據收集器"""

    def __init__(self, host: str = "127.0.0.1", port: int = 11111):
        self.host = host
        self.port = port
        self.quote_ctx = None
        self.connected = False
        self._subscribed = set()

        # 確保數據目錄存在
        for subdir in ["north_flow", "options", "short_selling", "macro", "capital_flow", "news"]:
            (DATA_DIR / subdir).mkdir(parents=True, exist_ok=True)

    # ── 連接管理 ──

    def connect(self) -> bool:
        """連接 Futu OpenD"""
        if not FUTU_AVAILABLE:
            logger.warning("Futu SDK 不可用，將使用 fallback 模式")
            return False

        try:
            self.quote_ctx = ft.OpenQuoteContext(host=self.host, port=self.port)
            self.connected = True
            logger.info(f"✅ Futu OpenD 連接成功 ({self.host}:{self.port})")
            return True
        except Exception as e:
            logger.error(f"❌ Futu OpenD 連接失敗: {e}")
            self.connected = False
            return False

    def disconnect(self):
        """斷開連接"""
        if self.quote_ctx:
            self.quote_ctx.close()
        self.connected = False
        self._subscribed.clear()

    def _ensure_subscribed(self, ticker: str) -> bool:
        """確保已訂閱"""
        if not self.connected or not self.quote_ctx:
            return False
        if ticker in self._subscribed:
            return True
        try:
            ret, _ = self.quote_ctx.subscribe([ticker], [ft.SubType.QUOTE])
            if ret == 0:
                self._subscribed.add(ticker)
                return True
            return False
        except Exception:
            return False

    # ── 港股通資金流（改用 get_capital_distribution） ──

    def collect_north_flow(self) -> Dict:
        """
        收集港股通資金流（個股資金分布）
        Futu SDK 沒有 get_north_flow()，改用 get_capital_distribution 獲取主力/散戶資金分布
        """
        result = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "timestamp": datetime.now().isoformat(),
            "flows": {},
        }

        if not self.connected:
            logger.warning("未連接 Futu，跳過資金流數據")
            return self._save_and_return("north_flow", result)

        for i, ticker in enumerate(FUTU_TICKERS):
            stock = TICKERS[i]
            try:
                ret, data = self.quote_ctx.get_capital_distribution(ticker)
                if ret == 0 and data is not None and not data.empty:
                    row = data.iloc[0].to_dict() if len(data) > 0 else {}
                    result["flows"][stock] = {
                        "main_inflow": float(row.get("main_in", 0)),
                        "main_outflow": float(row.get("main_out", 0)),
                        "main_net": float(row.get("main_in", 0)) - float(row.get("main_out", 0)),
                        "super_inflow": float(row.get("super_in", 0)),
                        "super_outflow": float(row.get("super_out", 0)),
                        "small_inflow": float(row.get("small_in", 0)),
                        "small_outflow": float(row.get("small_out", 0)),
                        "medium_inflow": float(row.get("mid_in", 0)),
                        "medium_outflow": float(row.get("mid_out", 0)),
                    }
                    logger.info(f"✅ {stock} 資金分布收集完成")
                else:
                    logger.warning(f"⚠️ {stock} 資金分布無數據 (ret={ret})")
            except Exception as e:
                logger.warning(f"{stock} 資金分布收集失敗: {e}")

        return self._save_and_return("north_flow", result)

    # ── 期權異動 ──

    def collect_options(self) -> Dict:
        """
        收集期權鏈數據，重點監控成交量異常 + Put/Call Ratio
        """
        result = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "timestamp": datetime.now().isoformat(),
            "options": {},
            "pcr_summary": {},  # Put/Call Ratio 摘要
        }

        if not self.connected:
            logger.warning("未連接 Futu，跳過期權數據")
            return self._save_and_return("options", result)

        for i, ticker in enumerate(FUTU_TICKERS):
            stock = TICKERS[i]
            try:
                if not self._ensure_subscribed(ticker):
                    continue

                # 獲取期權鏈
                ret, data = self.quote_ctx.get_option_chain(ticker)
                if ret != 0 or data is None or data.empty:
                    continue

                option_data = []
                call_volume = 0
                put_volume = 0
                abnormal_contracts = []

                for _, row in data.iterrows():
                    vol = int(row.get("volume", 0))
                    oi = int(row.get("open_interest", 0))
                    strike = float(row.get("strike_price", 0))
                    cp = str(row.get("option_type", ""))

                    if "call" in cp.lower() or cp == "C":
                        call_volume += vol
                    elif "put" in cp.lower() or cp == "P":
                        put_volume += vol

                    # 異常成交（OI > 0 且 volume/OI > 3）
                    if oi > 0 and vol / oi > 3:
                        abnormal_contracts.append({
                            "strike": strike,
                            "type": cp,
                            "volume": vol,
                            "oi": oi,
                            "ratio": round(vol / oi, 2),
                        })

                    option_data.append({
                        "strike": strike,
                        "type": cp,
                        "volume": vol,
                        "oi": oi,
                        "last_price": float(row.get("last_price", 0)),
                    })

                pcr = round(put_volume / call_volume, 3) if call_volume > 0 else 0

                result["options"][stock] = {
                    "total_contracts": len(option_data),
                    "call_volume": call_volume,
                    "put_volume": put_volume,
                    "pcr": pcr,
                    "abnormal_contracts": abnormal_contracts[:10],  # 最多10個
                }

                result["pcr_summary"][stock] = {
                    "pcr": pcr,
                    "signal": "bearish" if pcr > 1.0 else "bullish" if pcr < 0.7 else "neutral",
                }

                logger.info(f"✅ {stock} 期權數據: PCR={pcr}, 異常合約={len(abnormal_contracts)}")

            except Exception as e:
                logger.warning(f"{stock} 期權數據收集失敗: {e}")

        return self._save_and_return("options", result)

    # ── 賣空數據（改用 get_capital_flow 日頻） ──

    def collect_short_selling(self) -> Dict:
        """收集賣空數據
        Futu SDK 沒有 get_short_selling()，改用 get_capital_flow 獲取日頻資金流
        """
        result = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "timestamp": datetime.now().isoformat(),
            "short_data": {},
        }

        if not self.connected:
            logger.warning("未連接 Futu，跳過資金流數據")
            return self._save_and_return("short_selling", result)

        for i, ticker in enumerate(FUTU_TICKERS):
            stock = TICKERS[i]
            try:
                # 用日頻資金流替代（包含主力買賣比率）
                ret, data = self.quote_ctx.get_capital_flow(
                    ticker, period_type=ft.PeriodType.DAY
                )
                if ret == 0 and data is not None and not data.empty:
                    row = data.iloc[-1].to_dict() if len(data) > 0 else {}
                    result["short_data"][stock] = {
                        "main_inflow": float(row.get("main_in", 0)),
                        "main_outflow": float(row.get("main_out", 0)),
                        "main_net": float(row.get("main_net_inflow", 0)),
                        "small_inflow": float(row.get("small_in", 0)),
                        "small_outflow": float(row.get("small_out", 0)),
                        "mid_inflow": float(row.get("mid_in", 0)),
                        "mid_outflow": float(row.get("mid_out", 0)),
                        "note": "from get_capital_flow DAY (no short_selling API available)",
                    }
                    logger.info(f"✅ {stock} 日頻資金流收集完成")
                else:
                    logger.warning(f"⚠️ {stock} 資金流無數據 (ret={ret})")
            except Exception as e:
                logger.warning(f"{stock} 資金流收集失敗: {e}")

        return self._save_and_return("short_selling", result)

    # ── 宏觀指標 ──

    def collect_macro(self) -> Dict:
        """
        收集宏觀指標：USD/HKD、恆指期貨、主要指數
        """
        result = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "timestamp": datetime.now().isoformat(),
            "indices": {},
            "fx": {},
        }

        if not self.connected:
            logger.warning("未連接 Futu，跳過宏觀數據")
            return self._save_and_return("macro", result)

        # 主要指數
        macro_tickers = {
            "HSI": "HK.800000",     # 恆生指數
            "HSCEI": "HK.800100",   # 國企指數
            "HSTECH": "HK.800700",  # 恆生科技指數
        }

        for name, code in macro_tickers.items():
            try:
                if not self._ensure_subscribed(code):
                    continue
                ret, data = self.quote_ctx.get_stock_quote([code])
                if ret == 0 and data is not None and not data.empty:
                    row = data.iloc[0].to_dict()
                    result["indices"][name] = {
                        "price": float(row.get("last_price", 0)),
                        "change_pct": float(row.get("change_rate", 0)),
                        "volume": int(row.get("volume", 0)),
                    }
                    logger.info(f"✅ {name}: {row.get('last_price', 'N/A')}")
            except Exception as e:
                logger.warning(f"{name} 數據收集失敗: {e}")

        # USD/HKD 匯率
        try:
            fx_code = "USDSAR.FX"  # Futu 可用的外匯代碼
            if self._ensure_subscribed(fx_code):
                ret, data = self.quote_ctx.get_stock_quote([fx_code])
                if ret == 0 and data is not None and not data.empty:
                    row = data.iloc[0].to_dict()
                    result["fx"]["USDHKD"] = float(row.get("last_price", 7.8))
        except Exception:
            # USD/HKD 大約 7.80-7.82 區間，聯繫匯率穩定
            result["fx"]["USDHKD"] = 7.80

        return self._save_and_return("macro", result)

    # ── 資金流數據 ──

    def collect_capital_flow(self) -> Dict:
        """收集個股資金流數據"""
        result = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "timestamp": datetime.now().isoformat(),
            "flows": {},
        }

        if not self.connected:
            logger.warning("未連接 Futu，跳過資金流數據")
            return self._save_and_return("capital_flow", result)

        for i, ticker in enumerate(FUTU_TICKERS):
            stock = TICKERS[i]
            try:
                if not self._ensure_subscribed(ticker):
                    continue

                # 嘗試 get_capital_flow
                if hasattr(self.quote_ctx, 'get_capital_flow'):
                    ret, data = self.quote_ctx.get_capital_flow(ticker)
                    if ret == 0 and data is not None and not data.empty:
                        row = data.iloc[-1].to_dict() if len(data) > 0 else {}
                        result["flows"][stock] = {
                            "inflow": float(row.get("inflow", 0)),
                            "outflow": float(row.get("outflow", 0)),
                            "net_flow": float(row.get("net_inflow", 0)),
                            "main_inflow": float(row.get("main_inflow", 0)),
                            "main_outflow": float(row.get("main_outflow", 0)),
                            "main_net": float(row.get("main_net_inflow", 0)),
                        }
                else:
                    # Fallback: 用成交量推算
                    ret, data = self.quote_ctx.get_stock_quote([ticker])
                    if ret == 0 and data is not None and not data.empty:
                        row = data.iloc[0].to_dict()
                        result["flows"][stock] = {
                            "turnover": float(row.get("turnover", 0)),
                            "volume": int(row.get("volume", 0)),
                            "note": "estimated from quote data",
                        }

                logger.info(f"✅ {stock} 資金流數據收集完成")

            except Exception as e:
                logger.warning(f"{stock} 資金流數據收集失敗: {e}")

        return self._save_and_return("capital_flow", result)

    # ── 統一收集 ──

    def collect_all(self) -> Dict:
        """統一收集所有數據"""
        if not self.connected:
            self.connect()

        results = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "timestamp": datetime.now().isoformat(),
            "north_flow": None,
            "options": None,
            "short_selling": None,
            "macro": None,
            "capital_flow": None,
        }

        logger.info("🚀 開始收集多維數據...")

        # 按順序收集，避免 Futu rate limit
        try:
            results["macro"] = self.collect_macro()
        except Exception as e:
            logger.error(f"宏觀數據失敗: {e}")

        try:
            results["north_flow"] = self.collect_north_flow()
        except Exception as e:
            logger.error(f"港股通數據失敗: {e}")

        try:
            results["capital_flow"] = self.collect_capital_flow()
        except Exception as e:
            logger.error(f"資金流數據失敗: {e}")

        try:
            results["options"] = self.collect_options()
        except Exception as e:
            logger.error(f"期權數據失敗: {e}")

        try:
            results["short_selling"] = self.collect_short_selling()
        except Exception as e:
            logger.error(f"賣空數據失敗: {e}")

        # 儲存總覽
        summary_path = DATA_DIR / f"collect_summary_{datetime.now().strftime('%Y%m%d')}.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)

        logger.info(f"✅ 全部數據收集完成 → {summary_path}")
        self.disconnect()
        return results

    # ── 內部工具 ──

    def _save_and_return(self, subdir: str, data: Dict) -> Dict:
        """儲存數據到對應目錄"""
        date_str = datetime.now().strftime("%Y-%m-%d")
        path = DATA_DIR / subdir / f"{subdir}_{date_str}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        logger.info(f"💾 儲存到 {path}")
        return data

    # ── 讀取歷史數據 ──

    @staticmethod
    def load_latest(subdir: str) -> Optional[Dict]:
        """載入最新嘅數據"""
        folder = DATA_DIR / subdir
        if not folder.exists():
            return None
        files = sorted(folder.glob(f"{subdir}_*.json"), reverse=True)
        if not files:
            return None
        with open(files[0], "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def load_by_date(subdir: str, date: str) -> Optional[Dict]:
        """載入指定日期嘅數據"""
        path = DATA_DIR / subdir / f"{subdir}_{date}.json"
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def list_available_dates(subdir: str) -> List[str]:
        """列出可用日期"""
        folder = DATA_DIR / subdir
        if not folder.exists():
            return []
        dates = []
        for f in sorted(folder.glob(f"{subdir}_*.json"), reverse=True):
            # Extract date from filename: subdir_YYYY-MM-DD.json
            name = f.stem
            date_part = name.replace(f"{subdir}_", "")
            dates.append(date_part)
        return dates


# ═══ 獨立運行 ═══

if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))
    dc = DataCollector()
    results = dc.collect_all()

    print("\n" + "=" * 60)
    print("📊 數據收集結果摘要")
    print("=" * 60)
    for key, val in results.items():
        if key in ("date", "timestamp"):
            print(f"  {key}: {val}")
        elif val is not None:
            print(f"  {key}: ✅")
        else:
            print(f"  {key}: ❌")

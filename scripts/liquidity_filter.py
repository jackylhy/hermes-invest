"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

Hermes Invest: 港股流動性監控
邏輯：剔除成交量低於 30 日均量 80% 嘅標的
"""
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

import pandas as pd
import yfinance as yf

def is_liquid(ticker: str, min_volume_ratio: float = 0.8) -> bool:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    :param ticker: 港股代碼 (e.g., '0700.HK')
    :param min_volume_ratio: 當日成交量 / 30日均量 < 0.8 即不合格
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。

    try:
        # 將港股代碼轉換為 yfinance 格式 (0700.HK -> 0700.HK)
        # yfinance 對港股支持可能需要特殊處理
        # 這裡使用 futu_api 獲取歷史數據（更穩定）
        
        from futu import OpenQuoteContext
        
        # 將港股代碼轉換為 futu 格式 (0700.HK -> HK.0700)
        futu_code = ticker.replace('.', '.')
        
        # 將港股代碼轉換為 futu 格式 (0700.HK -> HK.0700)
        futu_code = f"HK.{ticker.split('.')[0]}"
        
        ctx = OpenQuoteContext('127.0.0.1', 11111)
        
        # 獲取最近 60 日歷史數據（足夠計算 30 日均量）
        ret, data, _ = ctx.req_history_kline(
            code=futu_code,
            start_time='2026-03-16 09:30:00',  # 60日前
            end_time='2026-05-16 16:00:00',    # 當前
            ktype='K_DAY',
            autype='qfq'  # 前复权
        )
        
        ctx.close()
        
        if ret != 0 or data.empty:
            # 如果 futu_api 失敗，嘗試用 yfinance
            return is_liquid_yfinance(ticker, min_volume_ratio)
        
        # 檢查是否有足夠的數據
        if len(data) < 30:
            print(f"{ticker}: 數據不足 {len(data)} 日")
            return False
        
        # 計算當日成交量與 30 日均量
        current_vol = data['vol'].iloc[-1]
        avg_vol_30 = data['vol'].rolling(30).mean().iloc[-1]
        
        if avg_vol_30 == 0:
            print(f"{ticker}: 30日均量為0")
            return False
        
        ratio = current_vol / avg_vol_30
        is_safe = ratio >= min_volume_ratio
        
        print(f"{ticker}: 今日量 {current_vol:,.0f} | 30日量 {avg_vol_30:,.0f} | 比例 {ratio:.2%} | {'合格' if is_safe else '剔除'}")
        return is_safe
        
    except Exception as e:
        print(f"{ticker} 數據獲取失敗: {e}")
        # 如果 futu_api 失敗，嘗試用 yfinance
        return is_liquid_yfinance(ticker, min_volume_ratio)

def is_liquid_yfinance(ticker: str, min_volume_ratio: float = 0.8) -> bool:
    """
[DEPRECATED] 請使用 pipeline.py (python pipeline.py) 取代獨立腳本。
備用方案：使用 yfinance 獲取港股數據"""
    try:
        # 將港股代碼轉換為 yfinance 格式
        # 港股在 yfinance 中通常以 .HK 後綴表示
        if not ticker.endswith('.HK'):
            # 將 0700.HK 轉換為 0700.HK（已經是正確格式）
            pass
        
        # 將港股代碼轉換為 futu 格式 (0700.HK -> HK.0700)
        futu_code = f"HK.{ticker.split('.')[0]}"
        
        # 將港股代碼轉換為 yfinance 格式
        ticker_yf = f"{ticker.split('.')[0]}.HK"
        
        data = yf.download(ticker_yf, period="2mo", progress=False)
        
        if data.empty or len(data) < 30:
            print(f"{ticker} (yfinance): 數據不足 {len(data)} 日")
            return False
        
        current_vol = data['Volume'].iloc[-1]
        avg_vol_30 = data['Volume'].rolling(30).mean().iloc[-1]
        
        if avg_vol_30 == 0:
            print(f"{ticker} (yfinance): 30日均量為0")
            return False
        
        ratio = current_vol / avg_vol_30
        is_safe = ratio >= min_volume_ratio
        
        print(f"{ticker} (yfinance): 今日量 {current_vol:,.0f} | 30日量 {avg_vol_30:,.0f} | 比例 {ratio:.2%} | {'合格' if is_safe else '剔除'}")
        return is_safe
        
    except Exception as e:
        print(f"{ticker} (yfinance) 數據獲取失敗: {e}")
        return False

if __name__ == "__main__":
    # 測試例子 (騰訊)
    is_liquid("0700.HK")

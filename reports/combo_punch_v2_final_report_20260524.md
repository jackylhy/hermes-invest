# ⚔️ 組合拳 v2 市況感知回測報告：0700.HK (2024-2025)

> **測試期間**：2024-01-01 → 2025-12-31（492 個交易日）
> **股票**：騰訊控股 (0700.HK) — 期間價格：HKD 254.7 → 608.9（+111.3% 自然漲幅）
> **回測日期**：2026-05-24
> **版本**：v2 Regime-Aware (Phase 5-8)

---

## 一、市況分類系統 (RegimeDetector v2)

### 分類規則
| 市況 | 條件 | 佔比 |
|------|------|:---:|
| 🚨 CRASH | 20天跌 > 15% | 0.6% |
| ⚡ HIGH_VOL | 20天波動率 > 80% 歷史百分位 | 21.3% |
| 📈 BULL_TREND | ADX > 25 + 價格在MA20上方 + 上升趨勢 | 15.9% |
| 📉 BEAR_TREND | ADX > 25 + 價格在MA20下方 + 下跌趨勢 | 0.6% |
| ↔️ SIDEWAYS | ADX < 20（無明顯趨勢） | 61.6% |

### 關鍵發現：0700.HK 在 2024-2025
- 2024 年漲 +42.8%，2025 年再漲 +45.2% — **緩慢上升趨勢**
- 但 ADX 大部分時間 < 20，61.6% 交易日被歸類為 SIDEWAYS
- 這說明：**慢牛 = 低 ADX = 系統判斷為「橫行」**
- 高波動主要出現在急升/回調時段（21.3%）
- CRASH/BEAR_TREND 極少（各 0.6%）→ 0700.HK 這兩年幾乎冇大調整

---

## 二、回測方法對比

### 三種方法說明

| 方法 | 說明 |
|------|------|
| **Baseline A: PureStock** | 收到買入信號 → 買 100 股正股，DTE=30天後賣出，唔理市況 |
| **Baseline B: 固定組合拳** | 每個信號同時模擬 CoveredCall / ProtectivePut / BullPutSpread |
| **Regime-Aware** | 先判斷市況 → 根據市況+信號強度選最佳策略 |

### 市況感知路由矩陣

| 市況 | 高置信度 (>70%) | 中置信度 (50-70%) | 低置信度 (<50%) |
|------|:---:|:---:|:---:|
| 📈 BULL_TREND | Bull Put Spread | Pure Stock | Pure Stock |
| 📉 BEAR_TREND | 不參與 | Protective Put | 不參與 |
| ↔️ SIDEWAYS | Covered Call | Covered Call | 不參與 |
| ⚡ HIGH_VOL | Protective Put | Protective Put | 不參與 |
| 🚨 CRASH | Bull Put Spread | 觀望 | 觀望 |

---

## 三、回測結果 A：Donchian Breakout 信號

> 信號生成：收盤價突破 20 天最高價 → BUY
> 原始信號數：42 個 → 去重疊後：9 筆（每筆間隔最少 30 天）

### 方法總表

| 方法 | 筆數 | 總回報 | Sharpe | MaxDD | 勝率 | 每筆平均 |
|------|:---:|------:|------:|------:|------:|------:|
| BaselineA PureStock | 9 | **+62.2%** | 8.83 | 9.0% | 55.6% | +6.91% |
| BaselineB CoveredCall | 9 | +13.8% | 4.11 | 8.4% | 66.7% | +1.53% |
| BaselineB ProtectivePut | 9 | +57.5% | 8.73 | 8.2% | 55.6% | +6.39% |
| BaselineB BullPutSpread | 9 | -73.1% | -2.69 | 100% | 77.8% | -8.13% |
| **Regime-Aware** | **9** | **+11.0%** | **3.10** | **8.4%** | **55.6%** | **+1.23%** |

> ⚠️ **Regime-Aware vs Baseline A 差異：-51.1%**

### 按市況細分

**📈 BULL_TREND（2筆）：**

| 策略 | 總回報 | 勝率 | MaxDD |
|------|------:|------:|------:|
| BullPutSpread | **+41.2%** 👑 | 100% | 0% |
| PureStock | -0.1% | 50% | 0% |
| CoveredCall | +2.6% | 100% | 0% |
| ProtectivePut | -2.4% | 50% | 0% |

**↔️ SIDEWAYS（7筆）：**

| 策略 | 總回報 | 勝率 | MaxDD |
|------|------:|------:|------:|
| PureStock | **+62.3%** 👑 | 57.1% | 9.0% |
| ProtectivePut | +60.0% | 57.1% | 5.8% |
| CoveredCall | +11.2% | 57.1% | 8.4% |
| BullPutSpread | -114.4% | 71.4% | 100% |

### Regime-Aware 實際行為
- 牛市趨勢(2筆) → PureStock：+0.2%
- 橫行震盪(7筆) → CoveredCall：+10.8%
- **總計 HKD +4,410 P&L**

### 問題分析
Donchian Breakout 信號大多出現在**突破歷史高位**時。這些位置：
- 系統判斷為「橫行震盪」（因為 ADX 偏低）
- Regime-Aware 選擇 CoveredCall → 上限被 cap 在 +5% OTM call strike
- 但 0700.HK 在這些位置後仍持續上漲，PureStock 賺足全段升幅

---

## 四、回測結果 B：MA_CROSS 信號

> 信號生成：MA5 上穿 MA20 → BUY
> 原始信號數：15 個 → 去重疊後：8 筆

### 方法總表

| 方法 | 筆數 | 總回報 | Sharpe | MaxDD | 勝率 | 每筆平均 |
|------|:---:|------:|------:|------:|------:|------:|
| BaselineA PureStock | 8 | +44.3% | 7.85 | 4.0% | 50.0% | +5.54% |
| BaselineB CoveredCall | 8 | +22.9% | 9.64 | 2.7% | 62.5% | +2.86% |
| BaselineB ProtectivePut | 8 | +30.7% | 5.46 | 5.3% | 50.0% | +3.84% |
| BaselineB BullPutSpread | 8 | **+207.6%** | **35.52** | **0%** | **100%** | +25.94% |
| **Regime-Aware** | **8** | **+35.2%** | **6.95** | **2.7%** | **50.0%** | **+4.40%** |

> ⚡ **Regime-Aware vs Baseline A 差異：-9.1%**（MA_CROSS 下差距明顯縮小）

### 按市況細分

**↔️ SIDEWAYS（5筆）：**

| 策略 | 總回報 | 勝率 | MaxDD |
|------|------:|------:|------:|
| **BullPutSpread** | **+96.0%** 👑 | **100%** | **0%** |
| PureStock | +6.5% | 40% | 4.0% |
| CoveredCall | +5.5% | 40% | 2.4% |
| ProtectivePut | +1.1% | 40% | 5.3% |

**⚡ HIGH_VOL（3筆）：**

| 策略 | 總回報 | 勝率 | MaxDD |
|------|------:|------:|------:|
| **BullPutSpread** | **+111.6%** 👑 | **100%** | **0%** |
| PureStock | +37.8% | 66.7% | 0% |
| ProtectivePut | +29.6% | 66.7% | 0% |
| CoveredCall | +17.4% | 100% | 0% |

### Regime-Aware 實際行為
- 橫行震盪(5筆) → CoveredCall：+5.5%
- 高波動(3筆) → ProtectivePut：+29.7%
- **總計 HKD +14,834 P&L**

---

## 五、關鍵發現與分析

### 1. 信號方法決定策略成效
| 信號方法 | 最佳策略 | 最佳回報 | Regime-Aware 回報 | 差額 |
|------|------|------:|------:|------:|
| Donchian (追高) | PureStock | +62.2% | +11.0% | **-51.2%** |
| MA_CROSS (抄底) | BullPutSpread | +207.6% | +35.2% | **-172.4%** ⚠️ |

> **MA_CROSS 信號 + BullPutSpread 是回測中表現最佳組合**（+207.6%，100% 勝率），但 Regime-Aware 系統在 SIDEWAYS/HIGH_VOL 都選擇了 CoveredCall/ProtectivePut，錯失了 BullPutSpread 的巨額回報。

### 2. 為何 Regime-Aware 表現欠佳？
- **慢牛市歸類錯誤**：0700.HK 兩年漲 111%，但 ADX 偏低 → 61.6% 交易日被標記為 SIDEWAYS
- **Covered Call 上限問題**：SIDEWAYS 中選擇 Covered Call（+5% OTM），上限封頂導致錯失升幅
- **路由矩陣過於保守**：HIGH_VOL 中選擇 ProtectivePut（防守），但實際上 0700.HK 的高波動 = 急升而非急跌

### 3. BullPutSpread 的巨大差異
- **Donchian（追高信號）**：BullPutSpread = -73.1%（77.8% 勝率但一次大虧）
- **MA_CROSS（抄底信號）**：BullPutSpread = +207.6%（100% 勝率，零虧損！）
- **原因**：MA_CROSS 信號出現在價格回調後反彈 → 支撐位做 Sell Put 極安全

### 4. 各市況「最佳策略」總結

| 市況 | Donchian 最佳 | MA_CROSS 最佳 | 結論 |
|------|------|------|------|
| 📈 BULL_TREND | BullPutSpread (+41%) | N/A（無信號） | BullPutSpread 一致勝出 |
| ↔️ SIDEWAYS | PureStock (+62%) | BullPutSpread (+96%) | **信號品質決定策略選擇** |
| ⚡ HIGH_VOL | N/A（無信號） | BullPutSpread (+112%) | 高波動 ≠ 危險，可能是急升 |

---

## 六、v2 升級建議

### 路由矩陣需要修改
當前的 v2 路由矩陣在 0700.HK 慢牛市中過於保守：

```python
# ❌ 當前（過於保守）
"SIDEWAYS": {"HIGH": "CoveredCall", "MEDIUM": "CoveredCall", "LOW": "NONE"}
"HIGH_VOL": {"HIGH": "ProtectivePut", "MEDIUM": "ProtectivePut", "LOW": "NONE"}

# ✅ 建議（加入信號品質判斷）
# 如果 MA_CROSS 信號（支撐位反彈）→ SIDEWAYS/HIGH_VOL 也可做 BullPutSpread
# 如果 Donchian 信號（突破追高）→ SIDEWAYS 中仍建議 PureStock
```

### 市況分類需微調
- 加入「SLOW_BULL」子分類：價格在 MA20 上方 + 價格 > 60天前，但 ADX 介於 20-25
- 將這類慢牛歸類為「可買正股」而非「橫行」

### 信號整合
- Regime-Aware 路由應考慮**信號來源**（MA_CROSS vs Donchian vs 其他）
- MA_CROSS 信號 + SIDEWAYS → 可直接 BullPutSpread（歷史勝率 100%）

---

## 七、結論

| 指標 | Baseline A (PureStock) | Regime-Aware v2 |
|------|------:|------:|
| Donchian 總回報 | **+62.2%** | +11.0% |
| MA_CROSS 總回報 | **+44.3%** | +35.2% |
| Donchian MaxDD | 9.0% | 8.4% |
| MA_CROSS MaxDD | 4.0% | **2.7%** |
| MA_CROSS Sharpe | 7.85 | 6.95 |

**核心發現**：
1. ✅ RegimeDetector 正確識別了 5 種市況，分類邏輯有效
2. ✅ Regime-Aware 有效降低 MaxDD（尤其在 MA_CROSS 下：4.0% → 2.7%）
3. ⚠️ 但路由矩陣對慢牛市過於保守 → 錯失升幅
4. ⚠️ HIGH_VOL 不應自動等於「避險」— 0700.HK 的高波動多為急升
5. 🎯 **最佳實踐**：MA_CROSS 信號 + BullPutSpread + 注意市況轉變時減倉

**下一步**：建議將信號品質（signal_quality）納入路由邏輯，實現 v2.1 版本。

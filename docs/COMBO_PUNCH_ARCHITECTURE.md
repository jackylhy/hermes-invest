# 股票信號 → 期權策略自動觸發「組合拳」架構方案

> 文檔日期：2026-05-24  
> 代碼庫：~/hermes-invest  
> 目標：設計 Orchestrator 層，令股票信號系統與期權策略系統聯動，實現「組合拳」自動觸發。

---

## 1. 現有系統深度逆向分析

### 1.1 股票信號系統 (Signal Side)

#### A. `SignalResult` — 即時監控信號輸出（`strategies/live_signals.py`）

```python
@dataclass
class SignalResult:
    ticker: str              # e.g. "0700.HK"
    timestamp: datetime
    signal: str              # "BUY" | "SELL" | "HOLD"
    strategy: str            # "Donchian" | "RegimeSwitch"
    reason: str              # 人類可讀原因
    confidence: float        # 0-1（GA 回測推算）
    current_price: float     # HKD
    params_used: dict        # {"strategy": "Donchian", "weight": 0.50}
```

**產生流程**：`LiveSignalGenerator.check_signal(ticker)` 用歷史 `close` + `high`/`low` 數據計算 Donchian/RegimeSwitch 突破信號，出口為 `SignalResult`。

#### B. `FusedSignal` — 四維融合信號（`engine/signal_fusion.py`）

```python
@dataclass
class FusedSignal:
    ticker: str
    timestamp: str
    action: str              # "BUY" | "SELL" | "HOLD"
    confidence: float        # 0-1
    tier: str                # "STRONG" | "MODERATE" | "WEAK" | "OPPOSE"
    dimensions: Dict         # 各維度分數明細（technical/causal/capital_flow/sentiment）
    conflicts: List[str]     # 衝突描述
    reasons: List[str]       # 融合原因
    price: float
    target_price: float      # 建議目標價
    stop_loss: float         # ATR-based 止損
    risk_reward_ratio: float # 風險回報比
    guard_status: str        # RiskGuard 狀態
```

**權重分配**：`technical: 0.40 | causal: 0.30 | capital_flow: 0.20 | sentiment: 0.10`

**信心度分級**：
| Tier | Range | 意義 |
|------|-------|------|
| STRONG | 0.80-1.00 | 強烈建議，可直接執行 |
| MODERATE | 0.60-0.79 | 適度建議，需加條件 |
| WEAK | 0.40-0.59 | 觀望，不建議操作 |
| OPPOSE | 0.00-0.39 | 明確反對 |

> ⚠️ **關鍵發現**：`FusedSignal` 比 `SignalResult` 多了 `target_price`、`stop_loss`、`risk_reward_ratio` 三個欄位，對組合拳決策極其重要。但 `signal_monitor.py` 目前只使用 `SignalResult`，未接入融合引擎。

#### C. 信號監控循環（`scripts/signal_monitor.py`）

- 監控標的：`['0700.HK', '3690.HK', '9988.HK']`（只三隻！）
- 冷卻期：4 小時內同信號不重複推送
- Telegram 推送：`TELEGRAM_ALERT:` JSON payload
- **目前零期權聯動** — 只管推送不管執行

---

### 1.2 期權策略系統 (Option Side)

#### A. 四大策略輸入參數（`strategies/option_strategies/`）

| 策略 | 構造參數 | 來源依賴 |
|------|---------|---------|
| `CoveredCall` | `underlying_price, strike_price, days_to_expiry, premium` | 須查期權鏈 |
| `PutSpread` | `underlying_price, short_strike, long_strike, days_to_expiry` | 須查期權鏈 |
| `Straddle` | `underlying_price, strike_price, days_to_expiry` | 須查期權鏈 |
| `Strangle` | `underlying_price, call_strike, put_strike, days_to_expiry` | 須查期權鏈 |

**共同需求**：所有策略都需要從 Futu API 查詢 **實時期權鏈** 才能獲得真實 `strike_price`、`premium`、`days_to_expiry`。

#### B. 期權數據接口（`integration/option_connector.py`）

```python
class OptionConnector:
    def get_option_chain(stock_code, strike_price=None, option_type=None,
                         exercise_start=None, exercise_end=None) -> pd.DataFrame
        # 返回 52 欄標準 DataFrame，包括：
        # code, name, lot_size, option_type, strike_price, expiry_date, 
        # last_price, bid_price, ask_price, volume, open_interest,
        # delta, gamma, theta, vega, implied_volatility

    def get_option_expiration_date(stock_code) -> List[str]
        # 返回可用的到期日列表

    def place_option_order(stock_code, qty, price, trd_side, ...) -> Dict
        # 期權下單（Futu OpenD 支援期權 order）
```

**Futu OpenD API 支援能力**：
- ✅ `GetOptionChain` — 獲取完整期權鏈
- ✅ `GetOptionExpirationDate` — 獲取到期日
- ✅ `PlaceOrder` — 下單（支援期權合約）
- ✅ `GetMarketSnapshot` — 即時價格
- ✅ Greeks 數據（`delta`, `gamma`, `theta`, `vega`, `implied_volatility`）由 API 直接返回

#### C. 期權分析器（`analysis/option_chain.py`）

```python
class OptionChainAnalyzer:
    def calculate_iv_rank(iv_series, current_iv) -> Dict
    def calculate_greeks(stock_price, strike_price, time_to_expiry, iv, option_type) -> Dict
    def select_strike(option_chain, stock_price, strategy="ATM") -> Dict
        # strategy: "ATM" | "ITM" | "OTM" | "DeltaNeutral"
    def detect_signal(option_chain, stock_price) -> Dict
        # 返回: put_call_ratio_vol, put_call_ratio_oi, iv_rank_percentile, 
        #       valuation (CHEAP/FAIR/EXPENSIVE), sentiment (BEARISH/NEUTRAL/BULLISH)
```

#### D. 對沖器（`portfolio/option_hedger.py`）

```python
class OptionHedger:
    def calculate_portfolio_greeks(positions) -> Dict
    def calculate_hedge(portfolio_greeks, option_chain) -> Dict
    def calculate_stock_replacement(option_chain, stock_price) -> Dict
```

---

### 1.3 風險系統（`risk/risk_guard.py`）

現有 RiskGuard 只管正股持倉：
- `max_position_pct`: 30%（單一標的佔組合上限）
- `atr_stop_multiplier`: 2.0×
- `max_daily_loss`: 5%
- `cooldown_days`: 5 天
- **目前期權風險完全無約束**

#### 風控方法：
```python
class RiskGuard:
    def check_position_limit(ticker, proposed_qty, total_portfolio) -> bool
    def check_stop_loss(ticker, entry_price, current_price, atr) -> bool
    def check_daily_loss(day_pnl, total_portfolio) -> bool
    def check_cooldown(ticker, last_trade_date) -> bool
```

---

### 1.4 GA 策略參數配置（`config/ga_strategy_params.py`）

```python
# 已 GA 優化的 3 隻股票：
GA_GENOME = {
    "0700.HK": {"strategy": "Donchian",     "params": DonchianParams(lb=45, ex=10, atr=2.0), "weight": 0.50},
    "3690.HK": {"strategy": "RegimeSwitch", "params": RegimeSwitchParams(adx=35, ...), "weight": 0.52},
    "9988.HK": {"strategy": "Donchian",     "params": DonchianParams(lb=39, ex=11, atr=2.8), "weight": 0.45},
}
# 擴充組：54 隻股票用 Donchian(20,10,2.0) 預設參數
```

**風險參數**：
```python
RISK = {
    "max_position_pct": 0.30,
    "atr_stop_multiplier": 2.0,
    "max_daily_loss": 0.05,
    "cooldown_days": 5,
}
```

---

### 1.5 現有系統「零聯動」確認

| 檢查點 | 現狀 |
|--------|------|
| 股票信號是否觸發期權評估？ | ❌ 無 |
| Event Bus / Message Queue？ | ❌ 無 |
| 期權策略是否查詢當前股票信號？ | ❌ 無 |
| 是否有跨系統狀態機？ | ❌ 無 |
| 是否有統一風險預算？ | ❌ 無（各自獨立） |

---

## 2. 組合拳策略設計

### 2.1 信號 → 策略映射矩陣

| 股票信號 | 條件 | 期權動作 | 理由 |
|---------|------|---------|------|
| **STRONG BUY** (confidence≥80%, RRR≥1.05) | 冇持倉 | **Sell OTM Put**（Bull Put Spread）| 強烈看好，收 premium + 低風險接貨 |
| **STRONG BUY** + IV Rank > 70 | 冇持倉 | **Sell ATM Put**（高 IV premium）| IV 處於高位，賣 Put 收更多 premium |
| **BUY** (confidence≥60%, RRR≥1.05) | 冇持倉 | **Bull Put Spread**（short OTM Put + long further OTM Put）| 適度看好，定義最大虧損 |
| **BUY** + 已持正股 | 已持倉 | **Covered Call**（Sell OTM Call）| 持有正股時增收 premium |
| **SELL** | 已持正股 | **Buy Protective Put**（ATM/OTM Put）| 保護下行風險 |
| **SELL** + IV Rank < 30 | 已持倉 | **Sell Stock + Sell Call（Collar 概念）** | IV 低，直接賣股，唔 sell option |
| **急跌 > -5%**（單日） | 有 Covered Call | **Roll Down Call**（Buy back + Sell lower strike）| 鎖定利潤，降低 Strike |
| **急升 > +5%**（單日） | 有 Protective Put | **Roll Up Put** | 提高保護位，鎖定更多利潤 |
| **HOLD** | 任何 | 無動作 | — |

### 2.2 每個組合拳的 Risk/Reward Profile

#### A. STRONG BUY → Bull Put Spread

```
策略: Sell OTM Put (Strike = 0.95×Stock) + Buy further OTM Put (Strike = 0.90×Stock)
Max Profit: Net Credit Received (e.g., HKD 2.00 per share)
Max Loss: (Short Strike - Long Strike) - Net Credit (e.g., HKD 3.00 per share)
Break Even: Short Strike - Net Credit
RRR: ~0.67 (limited reward, limited risk)
適合場景: 強烈看好但不想全倉買入，收 premium 降低持倉成本
```

#### B. BUY → Covered Call（需先持倉再開）

```
前提: 已持有正股
策略: Sell OTM Call (Strike = 1.05×Stock, DTE=30)
Max Profit: (Strike - Stock) + Premium (capped)
Max Loss: Stock - Premium (正股下跌風險仍在)
Break Even: Stock - Premium
適合場景: 持倉中，想增收 premium，願意在 Strike 位出貨
```

#### C. BUY → Stock Replacement（Sell ATM Put + Buy Call）

```
策略: 用期權合成正股持倉（Stock Replacement via OptionHedger）
成本: ATM Call Price - ATM Put Price (net debit)
杠桿: Stock Price / Net Debit（通常 5-10×）
Risk: Net Debit（有限下行）
適合場景: 資金有限，想用杠杆參與上升
```

#### D. SELL → Protective Put

```
前提: 已持有正股
策略: Buy OTM Put (Strike=0.95×Stock, DTE=30)
成本: Put Premium (e.g., ~2-3% of stock value)
Max Loss: (Stock - Strike) + Premium (capped)
適合場景: 賣出信號出現但不想清倉，對沖下行
```

#### E. SELL → Collar（零成本對沖）

```
策略: Buy OTM Put + Sell OTM Call (淨成本≈0)
     Put Strike = 0.95×Stock, Call Strike = 1.05×Stock
Max Profit: Capped at Call Strike
Max Loss: Capped at Put Strike
適合場景: 不確定方向，想鎖定利潤同時保留部分上升空間
```

---

### 2.3 IV Rank 輔助決策

| IV Rank | 含義 | 組合拳調整 |
|---------|------|-----------|
| < 25 (CHEAP) | 期權便宜 | 偏好 **買期權**（Protective Put、Long Call 替代持股） |
| 25-75 (FAIR) | 合理定價 | 預設策略不調整 |
| > 75 (EXPENSIVE) | 期權昂貴 | 偏好 **賣期權**（Covered Call、Sell Put、Iron Condor） |

---

## 3. Orchestrator 架構設計

### 3.1 總體架構圖

```
┌─────────────────────────────────────────────────────────────┐
│                      Cron Scheduler                          │
│              (每 15 分鐘 / 港股開市時段)                       │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                   Event Bus (Queue)                          │
│  UnifiedEvent: {type, ticker, signal, confidence, price,     │
│                 target, stop_loss, rrr, timestamp}           │
└──────────┬──────────────────────────────────┬───────────────┘
           │                                  │
           ▼                                  ▼
┌─────────────────────┐          ┌──────────────────────────┐
│   Signal Pipeline    │          │  Portfolio State Tracker  │
│  - SignalResult      │          │  - 當前持倉 (正股+期權)     │
│  - FusedSignal       │          │  - 現有期權合約到期日       │
│  - IV Rank 評估       │          │  - 盈虧狀況               │
└──────────┬──────────┘          └──────────┬───────────────┘
           │                                │
           └────────────┬───────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│               ⚔️ ComboPunchOrchestrator ⚔️                    │
│                                                              │
│  1. 接收 UnifiedEvent                                        │
│  2. 查詢 PortfolioState（持倉狀況）                             │
│  3. 查詢 OptionChain（Futu API 期權鏈）                        │
│  4. 執行 StrategyRouter 選策略                                │
│  5. 調用 RiskGuard.assess_combo() 風險驗證                    │
│  6. 輸出 ComboSignal → Telegram / 模擬下單 / 真實下單          │
└─────────────────────┬───────────────────────────────────────┘
                      │
          ┌───────────┼───────────┐
          ▼           ▼           ▼
┌──────────────┐ ┌──────────┐ ┌──────────────┐
│ Strategy     │ │ Risk     │ │ Execution    │
│ Router       │ │ Guard    │ │ Engine       │
│ (信號→策略)   │ │ (combo)  │ │ (下單/模擬)   │
└──────────────┘ └──────────┘ └──────────────┘
```

### 3.2 統一事件格式（UnifiedEvent）

```python
@dataclass
class UnifiedEvent:
    """統一的跨系統事件格式"""
    # 事件識別
    event_id: str            # UUID
    event_type: str          # "STOCK_SIGNAL" | "OPTION_EXPIRY" | "PRICE_ALERT" | "RISK_BREACH"
    source: str              # "signal_monitor" | "signal_fusion" | "cron_watchdog"
    
    # 信號核心
    ticker: str              # "0700.HK"
    signal: str              # "BUY" | "SELL" | "HOLD"
    tier: str                # "STRONG" | "MODERATE" | "WEAK" | "OPPOSE"
    confidence: float        # 0-1
    price: float             # 當前股價 HKD
    
    # 融合信號附加（可選）
    target_price: Optional[float] = None    # 目標價
    stop_loss: Optional[float] = None       # 止損價
    risk_reward_ratio: Optional[float] = None  # RRR
    reason: Optional[str] = None            # 信號原因
    
    # 中繼資料
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    processed: bool = False
```

### 3.3 PortfolioState — 持倉狀態追蹤器

```python
@dataclass
class PortfolioState:
    """組合拳決策所需的完整持倉視圖"""
    # 正股持倉
    stock_positions: Dict[str, StockPosition]  # ticker → 正股持倉
    
    # 期權持倉
    option_positions: Dict[str, List[OptionPosition]]  # ticker → 該股所有期權合約
    
    # 組合級別
    total_nav: float           # 總淨值
    available_cash: float      # 可用現金
    daily_pnl: float           # 當日盈虧
    
    # 輔助方法
    def has_stock(self, ticker: str) -> bool: ...
    def has_option(self, ticker: str, strategy: str) -> bool: ...
    def get_open_covered_calls(self, ticker: str) -> List[OptionPosition]: ...
    def get_open_puts(self, ticker: str) -> List[OptionPosition]: ...

@dataclass
class StockPosition:
    ticker: str
    quantity: int              # 股數
    avg_cost: float            # 平均成本
    current_price: float       # 現價
    unrealized_pnl: float      # 浮動盈虧

@dataclass
class OptionPosition:
    ticker: str                # 標的
    option_code: str           # 期權合約代碼
    strategy: str              # "COVERED_CALL" | "PUT_SPREAD" | "PROTECTIVE_PUT" | ...
    option_type: str           # "CALL" | "PUT"
    strike_price: float
    expiry_date: str           # "YYYYMMDD"
    quantity: int              # 合約張數（正=long, 負=short）
    avg_premium: float         # 平均成交價
    current_premium: float     # 現價
    days_to_expiry: int        # 剩餘天數
    greeks: Dict               # {"delta": ..., "gamma": ..., "theta": ..., "vega": ...}
```

### 3.4 ComboPunchOrchestrator — 核心決策引擎

```python
class ComboPunchOrchestrator:
    """
    組合拳編排器 — 接收股票信號，查詢狀態，輸出期權策略信號
    
    決策流程:
    1. on_stock_signal(event: UnifiedEvent)
    2. state = portfolio_state.get(ticker)
    3. chain = option_connector.get_option_chain(ticker, ...)
    4. analysis = option_analyzer.detect_signal(chain)
    5. strategy = strategy_router.route(event, state, analysis)
    6. combo_event = risk_guard.assess_combo(strategy, state)
    7. if combo_event.approved: execute / alert
    """
    
    def __init__(self):
        self.strategy_router = StrategyRouter()
        self.risk_guard = ComboRiskGuard()
        self.portfolio_state = PortfolioStateTracker()
        self.option_connector = OptionConnector()
        self.option_analyzer = OptionChainAnalyzer()
        self.execution_mode = "ALERT_ONLY"  # "ALERT_ONLY" | "SIMULATE" | "LIVE"
    
    def on_stock_signal(self, event: UnifiedEvent) -> ComboSignal:
        """
        接收股票信號，執行完整組合拳決策鏈
        """
        ticker = event.ticker
        
        # Step 1: 取得當前持倉狀態
        state = self.portfolio_state.get_snapshot(ticker)
        
        # Step 2: 查詢期權鏈數據
        chain = self.option_connector.get_option_chain(
            stock_code=ticker,
            exercise_start=datetime.now().strftime('%Y-%m-%d'),
            exercise_end=(datetime.now() + timedelta(days=90)).strftime('%Y-%m-%d')
        )
        if chain is None or chain.empty:
            return ComboSignal.no_chain(ticker, "No option chain available")
        
        # Step 3: 分析期權市場狀態
        option_market = self.option_analyzer.detect_signal(chain, event.price)
        iv_rank = option_market.get("iv_rank_percentile", 50)
        sentiment = option_market.get("sentiment", "NEUTRAL")
        
        # Step 4: 策略路由
        strategy_plan = self.strategy_router.route(
            event=event,
            state=state,
            iv_rank=iv_rank,
            sentiment=sentiment,
            option_chain=chain
        )
        
        if strategy_plan is None:
            return ComboSignal.no_action(ticker, "No matching combo strategy")
        
        # Step 5: 具體化期權合約（選 strike/expiry）
        strategy_plan = self._concretize_plan(strategy_plan, chain, event.price)
        
        # Step 6: 風險評估
        risk_result = self.risk_guard.assess_combo(strategy_plan, state)
        
        # Step 7: 輸出
        return ComboSignal(
            ticker=ticker,
            approved=risk_result.approved,
            strategy=strategy_plan,
            risk=risk_result,
            execution_mode=self.execution_mode
        )
```

### 3.5 StrategyRouter — 策略路由邏輯

```python
class StrategyRouter:
    """根據信號 + 持倉 + 市場狀態選擇最佳期權策略"""
    
    def route(self, event: UnifiedEvent, state: PortfolioState, 
              iv_rank: float, sentiment: str, option_chain: pd.DataFrame) -> Optional[StrategyPlan]:
        
        ticker = event.ticker
        has_stock = state.has_stock(ticker)
        has_cc = len(state.get_open_covered_calls(ticker)) > 0
        has_pp = len(state.get_open_puts(ticker)) > 0
        
        # ── BUY 信號 ──
        if event.signal == "BUY":
            if event.tier == "STRONG" and event.confidence >= 0.80:
                if not has_stock:
                    if iv_rank >= 75:
                        # 強烈看好 + IV 高 = 賣 Put 收 premium
                        return StrategyPlan("BULL_PUT_SPREAD", reason="STRONG BUY + High IV")
                    else:
                        # 強烈看好 + IV 正常 = 股票替代（杠杆參與）
                        return StrategyPlan("STOCK_REPLACEMENT", reason="STRONG BUY + Normal IV")
                else:
                    # 已持倉 + 強烈看好 = 加倉 Covered Call
                    return StrategyPlan("COVERED_CALL", reason="STRONG BUY + holding stock")
            
            elif event.tier in ("STRONG", "MODERATE") and event.confidence >= 0.60:
                if not has_stock:
                    # 普通買入信號 = Bull Put Spread（定義風險）
                    return StrategyPlan("BULL_PUT_SPREAD", reason="BUY signal + no position")
                else:
                    # 已持倉 = Covered Call 增收益
                    return StrategyPlan("COVERED_CALL", reason="BUY signal + holding stock")
        
        # ── SELL 信號 ──
        elif event.signal == "SELL":
            if has_stock:
                if iv_rank < 25:
                    # IV 低 → Protective Put 便宜，買保護
                    return StrategyPlan("PROTECTIVE_PUT", reason="SELL + cheap IV")
                elif iv_rank > 75:
                    # IV 高 → Collar (Sell Call 融資買 Put)
                    return StrategyPlan("COLLAR", reason="SELL + expensive IV → zero cost")
                else:
                    return StrategyPlan("PROTECTIVE_PUT", reason="SELL signal + holding stock")
            elif has_cc:
                # 有 Covered Call，急跌時 roll down
                return StrategyPlan("ROLL_DOWN_CALL", reason="SELL + existing Covered Call")
        
        # ── 急跌觸發 ──
        elif event.event_type == "PRICE_ALERT" and event.signal == "DROP_5PCT":
            if has_cc:
                return StrategyPlan("ROLL_DOWN_CALL", reason="Sharp drop → roll call down")
        
        return None  # 無匹配策略
```

### 3.6 ComboRiskGuard — 組合拳風險驗證

```python
class ComboRiskGuard:
    """
    組合拳風險驗證器 — 同時約束正股 + 期權的總風險敞口
    
    規則:
    1. 單一標的總 Delta 敞口 ≤ max_position_pct (30%)
    2. 期權總權利金支出 ≤ total_nav × 5%
    3. 組合總 Gamma 風險（任一方向 1% move 後損失 ≤ 2% NAV）
    4. 當日總虧損 ≤ max_daily_loss (5%)
    5. 單一策略冷卻期（同 ticker 同 strategy ≥ 5 天）
    """
    
    def __init__(self):
        self.max_position_delta_pct = 0.30
        self.max_premium_pct = 0.05
        self.max_gamma_impact_pct = 0.02
        self.max_daily_loss_pct = 0.05
        self.cooldown_days = 5
    
    def assess_combo(self, plan: StrategyPlan, state: PortfolioState) -> RiskAssessment:
        checks = []
        
        # Check 1: Delta 敞口
        existing_delta = state.get_total_delta(plan.ticker)
        proposed_delta = plan.estimate_delta()
        total_delta = existing_delta + proposed_delta
        delta_check = abs(total_delta) <= self.max_position_delta_pct * state.total_nav
        checks.append(("Delta敞口", delta_check, f"{total_delta:.2f}"))
        
        # Check 2: 期權金上限
        premium_cost = plan.estimate_premium_cost()
        premium_check = abs(premium_cost) <= self.max_premium_pct * state.total_nav
        checks.append(("權利金上限", premium_check, f"HKD {premium_cost:.2f}"))
        
        # Check 3: Gamma 風險
        gamma_check = plan.estimate_gamma_impact() <= self.max_gamma_impact_pct * state.total_nav
        checks.append(("Gamma風險", gamma_check, f"{plan.estimate_gamma_impact():.2f}"))
        
        # Check 4: 當日虧損
        daily_loss_check = state.daily_pnl > -self.max_daily_loss_pct * state.total_nav
        checks.append(("當日虧損", daily_loss_check, f"HKD {state.daily_pnl:.2f}"))
        
        # Check 5: 冷卻期
        cooldown_check = state.check_cooldown(plan.ticker, plan.strategy_type, self.cooldown_days)
        checks.append(("冷卻期", cooldown_check, f"{self.cooldown_days}天"))
        
        all_ok = all(passed for _, passed, _ in checks)
        return RiskAssessment(approved=all_ok, checks=checks)
```

### 3.7 Cron Job 設計

```python
# cron/combo_punch_jobs.py

class ComboPunchCronJob:
    """
    組合拳定時掃描任務
    建議頻率：港股交易時段內每 15 分鐘一次
    """
    
    SCAN_INTERVAL = 15 * 60  # 15 分鐘
    HK_MARKET_HOURS = [
        ("09:30", "12:00"),   # 早市
        ("13:00", "16:00"),   # 午市
    ]
    
    def __init__(self):
        self.orchestrator = ComboPunchOrchestrator()
        self.signal_gen = LiveSignalGenerator()
    
    def is_market_open(self) -> bool:
        now = datetime.now()
        # 週末跳過
        if now.weekday() >= 5:
            return False
        # 港股時段檢查
        current = now.strftime("%H:%M")
        for start, end in self.HK_MARKET_HOURS:
            if start <= current <= end:
                return True
        return False
    
    def run_scan(self):
        """執行一次完整掃描"""
        if not self.is_market_open():
            return
        
        events = []
        
        # Step 1: 掃描所有配置股票的技術信號
        for ticker in self.get_tickers_with_options():
            signal = self.signal_gen.check_signal(ticker)
            if signal.signal in ("BUY", "SELL"):
                event = UnifiedEvent.from_signal_result(signal)
                events.append(event)
        
        # Step 2: 檢查活躍期權合約（到期日 < 7 天 → Roll 提醒）
        for expiry_event in self.check_expiring_options():
            events.append(expiry_event)
        
        # Step 3: 檢查價格急變（單日 ±5%）
        for alert_event in self.check_price_alerts():
            events.append(alert_event)
        
        # Step 4: 逐一送入 Orchestrator
        combo_signals = []
        for event in events:
            combo = self.orchestrator.on_stock_signal(event)
            combo_signals.append(combo)
        
        # Step 5: 輸出 & 推送
        self.report_and_alert(combo_signals)
        return combo_signals
    
    def get_tickers_with_options(self) -> List[str]:
        """返回所有有期權的港股標的"""
        # 從 GA_GENOME 中篩選有期權的（通常是權重股、藍籌）
        # 實務上可維護一個「有期權標的清單」
        optionable = [
            "0700.HK", "3690.HK", "9988.HK",  # GA 優化組
            "0005.HK", "0011.HK", "0388.HK",  # 銀行
            "0939.HK", "0941.HK", "1398.HK",  # 國有大行
            "2318.HK", "2628.HK",            # 保險
            "1211.HK", "1810.HK",            # 科技
            "2269.HK", "9618.HK",            # 醫藥/電商
        ]
        return [t for t in optionable if t in GA_GENOME]
```

---

## 4. 分階段實行路徑

### Phase 1: 最小可行（2-3 星期）— 只評估，不執行

**目標**：證明架構可行，產出 Telegram 推送的組合拳建議

| 任務 | 檔案 | 說明 |
|------|------|------|
| 1.1 實作 `UnifiedEvent` | `core/combo_punch/events.py` | 統一事件格式 dataclass |
| 1.2 實作 `PortfolioStateTracker` | `core/combo_punch/portfolio_state.py` | 持倉快照（先 mock，後接 Futu） |
| 1.3 實作 `StrategyRouter` | `core/combo_punch/strategy_router.py` | 信號→策略映射邏輯 |
| 1.4 實作 `ComboPunchOrchestrator` | `core/combo_punch/orchestrator.py` | 核心決策引擎（ALERT_ONLY 模式） |
| 1.5 整合 `OptionConnector` | — | 確保期權鏈 API 可用，加入錯誤處理 |
| 1.6 實作 `ComboPunchCronJob` | `cron/combo_punch_jobs.py` | 15 分鐘掃描循環 |
| 1.7 Telegram 推送格式化 | — | 組合拳建議的 Telegram 訊息格式 |
| 1.8 單元測試 | `tests/test_combo_punch.py` | 測試所有核心邏輯 |

**產出**：運行 `python cron/combo_punch_jobs.py` → Telegram 收到：
```
⚔️ 組合拳建議: 騰訊 (0700.HK)
🟢 股票信號: STRONG BUY | 信心: 85%
📊 建議策略: Covered Call
   - Sell 0700.HK 380C (30 DTE)
   - Premium: ~HKD 3.50/share
   - Break Even: HKD 374.50
🛡️ 風險: ✅ 通過 (Delta 敞口 18%)
⏰ 模式: 僅評估 (ALERT_ONLY)
```

---

### Phase 2: 加入多策略 + 動態調整（2-3 星期）

| 任務 | 說明 |
|------|------|
| 2.1 `ProtectivePut` 策略 | 實作買入 Protective Put 邏輯 |
| 2.2 `Collar` 策略 | 零成本對沖 (Buy Put + Sell Call) |
| 2.3 `StockReplacement` 策略 | 期權合成正股持倉 |
| 2.4 `RollDownCall` 策略 | Covered Call 下跌時 rolling |
| 2.5 `ComboRiskGuard` 完整版 | Delta/Gamma/Premium 三重風險驗證 |
| 2.6 模擬下單模式 | `execution_mode=SIMULATE`，記錄但不執行 |
| 2.7 回測整合 | 在 `OptionBacktester` 中加入組合拳回測 |

---

### Phase 3: 全自動執行（2-3 星期）

| 任務 | 說明 |
|------|------|
| 3.1 Futu OpenD 期權下單 | 整合 `OptionConnector.place_option_order()` |
| 3.2 真實交易風控層 | 雙重確認（Orchestrator + 人手 Telegram 確認） |
| 3.3 保證金計算 | 期權保證金要求檢查（港股期權需 margin） |
| 3.4 組合再平衡 | 到期前自動評估 roll/close/expire |
| 3.5 交易日誌 | 記錄所有組合拳執行細節到 DB/JSON |
| 3.6 Dashboard 整合 | `option_report.py` 顯示組合拳狀態 |

---

### Phase 4: 高階優化（持續）

| 任務 | 說明 |
|------|------|
| 4.1 機器學習優化策略選擇 | 根據歷史組合拳表現，ML 推薦最佳策略 |
| 4.2 多腿同時下單 | 複雜策略（Spread/Collar）的 atomic execution |
| 4.3 實時 Greeks 監控 | Portfolio Delta/Gamma/Theta 實時追蹤 |
| 4.4 跨標的協調 | 避免同 sector 過度集中 |

---

## 5. 關鍵技術風險評估

### 5.1 Futu OpenD 期權下單能力

| 功能 | Futu API 支援 | 評估 |
|------|-------------|------|
| `GetOptionChain` | ✅ 完整 | 可獲取所有合約 + Greeks |
| `GetOptionExpirationDate` | ✅ | 獲取可用到期日 |
| `PlaceOrder` (期權) | ✅ | 支援期權合約下單，需 TRTOrderContext |
| 期權保證金查詢 | ⚠️ 部分 | 需 `GetMaxTrdQtys` 介面檢查 |
| 組合單（多腿） | ⚠️ 有限 | 複雜 Spread 可能需逐腿下單 |
| 港股期權 | ✅ | 支援 HK 市場期權 |
| **風險等級**：🟡 中等 — API 可用但有延遲，非所有期權有報價 |

### 5.2 港股期權流動性問題

**這是最大風險**。港股期權市場特點：
- 權重股（騰訊、港交所、匯豐）期權有一定流動性
- 二三線股票期權幾乎零成交
- Bid-Ask Spread 可以非常大（>5%）
- Open Interest 可能只有幾十張

**緩解措施**：
1. 第一期 **只對流動性好的標的**執行組合拳（騰訊 0700、港交所 0388、匯豐 0005、美團 3690、阿里 9988）
2. 用 `volume > 0 AND open_interest > 100` 過濾期權合約
3. 用 `bid_price > 0 AND ask_price > 0 AND spread < 5%` 確保可成交
4. 使用限價單而非市價單（避免滑點過大）
5. 在 Telegram 推送中顯示 Bid/Ask/Spread 數據

```python
def filter_liquid_options(chain: pd.DataFrame) -> pd.DataFrame:
    """過濾有流動性的期權合約"""
    if chain is None or chain.empty:
        return chain
    
    # 必須有成交量
    chain = chain[chain['volume'] > 0]
    # 必須有 Bid/Ask
    chain = chain[(chain['bid_price'] > 0) & (chain['ask_price'] > 0)]
    # Spread 不能太大
    chain['spread_pct'] = (chain['ask_price'] - chain['bid_price']) / chain['bid_price'].replace(0, np.nan)
    chain = chain[chain['spread_pct'] < 0.05]
    # Open Interest > 100 張
    chain = chain[chain['open_interest'] > 100]
    
    return chain
```

### 5.3 交易成本分析：正股 vs 期權

#### 正股交易成本（港股）
| 費用 | 費率 |
|------|------|
| 佣金 | 0.03-0.25% (min HKD 3-100) |
| 印花稅 | 0.13% (買賣各 0.1% + 0.0027% SFC) |
| 交易徵費 | 0.0027% |
| 結算費 | 0.002% (min HKD 2, max HKD 100) |
| **總成本** | **~0.3-0.5%** |

#### 期權交易成本（港股）
| 費用 | 費率 |
|------|------|
| 佣金 | ~HKD 30-100/張 |
| 交易所費用 | HKD 3-10/張 |
| **總成本** | **HKD 30-110/張** |

> ⚠️ **關鍵差異**：一手期權合約代表的股數 × 合約價值 vs 交易成本的比例可能比正股高很多。
> 例如：0700 騰訊現價 HKD 380 → 1 張期權 = 100 股 → 名義價值 HKD 38,000
> 期權成本 HKD 50 / HKD 38,000 = 0.13%（比正股便宜）
> 但若期權 premium 只有 HKD 500 → HKD 50 / HKD 500 = 10%（非常貴！）

**組合拳成本優化策略**：
- Spread 策略（Bull Put Spread）交易兩腿，成本翻倍，但風險定義明確
- Covered Call 只需一腿（Sell Call），成本最低
- 優先選擇 premium 高的合約（OTM Call 可能 premium 太低不值得）

### 5.4 保證金要求

| 策略 | 保證金要求 |
|------|-----------|
| Covered Call | 持正股抵保證金 → **零額外保證金** |
| Sell Put (naked) | 需保證金（約 Put Strike × 100 × 20%） |
| Bull Put Spread | **僅需 Spread Width × 100**（定義風險） |
| Protective Put | **全額支付 premium**（無保證金） |
| Collar | Covered Call 部分零保證金 + Protective Put 付 premium |

> ⚠️ **建議**：Phase 1-2 只用 **Covered Call** + **Bull Put Spread** + **Protective Put** 這三種策略，保證金要求清晰且可控。

### 5.5 其他技術風險

| 風險 | 等級 | 緩解措施 |
|------|------|---------|
| Futu API 限流 | 🟡 中 | 每 15 分鐘掃描一次，不做高頻 |
| 期權數據延遲 | 🟡 中 | 用 `bid_price`/`ask_price` 而非 `last_price` 估算 |
| 放假/除息影響 | 🟢 低 | CronJob 內建交易日檢查 |
| 組合拳重複觸發 | 🟡 中 | 冷卻期機制 + Event ID 去重 |
| 系統崩潰後狀態丟失 | 🟡 中 | 定期儲存 PortfolioState 到 JSON |
| Black-Scholes 假設偏差 | 🟢 低 | 以 Futu API 提供的 Greeks 為準，自算僅作 fallback |

---

## 6. 建議檔案結構

```
hermes-invest/
├── core/
│   └── combo_punch/                    # 新建
│       ├── __init__.py
│       ├── events.py                   # UnifiedEvent, ComboSignal
│       ├── portfolio_state.py          # PortfolioStateTracker
│       ├── strategy_router.py          # StrategyRouter
│       ├── combo_risk_guard.py         # ComboRiskGuard
│       ├── orchestrator.py             # ComboPunchOrchestrator
│       └── strategy_plans.py           # StrategyPlan (CoveredCallPlan, ...)
├── cron/
│   └── combo_punch_jobs.py             # 新建：定時組合拳掃描
├── tests/
│   └── test_combo_punch.py             # 新建：組合拳單元測試
└── docs/
    └── COMBO_PUNCH_ARCHITECTURE.md     # 本文檔
```

---

## 7. 立即可以執行的下一步

1. **建立 `core/combo_punch/` 目錄結構**（10 分鐘）
2. **實作 `events.py` — UnifiedEvent + ComboSignal dataclass**（30 分鐘）
3. **實作 `strategy_router.py` — 信號→策略映射**（1 小時）
4. **實作 `orchestrator.py` — 核心決策鏈路**（2 小時）
5. **在 `signal_monitor.py` 增加 `--combo` flag，輸出組合拳建議**（1 小時）
6. **編寫 Phase 1 單元測試**（1 小時）

---

## 附錄：關鍵檔案清單

| 檔案 | 用途 |
|------|------|
| `strategies/live_signals.py` | `SignalResult` + 即時信號產生 |
| `engine/signal_fusion.py` | `FusedSignal` + 四維融合（有 RRR/target/stop） |
| `scripts/signal_monitor.py` | 定時掃描 + Telegram 推送 |
| `strategies/option_strategies/option_strategies.py` | CoveredCall/PutSpread/Straddle/Strangle |
| `integration/option_connector.py` | Futu OpenD 期權 API（chain/下單） |
| `analysis/option_chain.py` | IV Rank, Greeks, Strike Selection, Signal Detection |
| `portfolio/option_hedger.py` | Delta/Vega Neutral 對沖 + Stock Replacement |
| `risk/risk_guard.py` | 正股持倉風險驗證（需擴展到 combo） |
| `config/ga_strategy_params.py` | 54 隻 HK 股票的 GA 參數 |
| `core/option_backtester.py` | Combined 回測引擎 |
| `cron/option_digest.py` | 期權每日摘要 |
| `dashboard/option_report.py` | 期權 Dashboard |

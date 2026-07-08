# Forex Bot Ports (bruh7463/forex_bot)

> 5 modules ported from [bruh7463/forex_bot](https://github.com/bruh7463/forex_bot)
> — a clean, well-architected AI forex trading bot with dual-binary XGBoost
> models, 28-feature indicator set, ADX filtering, and multi-broker support.

## Why

The forex_bot repo is a rare example of a CLEAN, well-documented AI trading
bot. Its key innovations:

1. **Dual binary models** — separate BUY and SELL classifiers instead of a
   single 3-class model. Each outputs an absolute probability (sigmoid, not
   softmax). When both fire, it's a natural HOLD (conflict = uncertainty).
2. **28-feature indicator set** — organized into 8 categories including
   cyclical time encoding (sin/cos for hour and day-of-week).
3. **ADX trend filter** — only trades when ADX ≥ 20 (trending markets).
4. **ATR-based risk** — SL = 2×ATR, TP = 3×ATR, position size from risk %.
5. **Broker factory** — abstract `BrokerBase` + factory for multi-broker.

## Module layout

```
features/indicators_v5.py       28-feature indicator set with cyclical time
ml/dual_binary_model.py          Dual binary XGBoost (BUY + SELL models)
analysis/adx_trend_filter.py     ADX trend strength filter
risk/atr_risk_manager.py         ATR-based SL/TP + position sizing
broker/broker_factory.py         Abstract broker + factory + PaperBroker
```

## 1. 28-Feature Indicator Set

```python
from features.indicators_v5 import add_indicators, get_feature_columns

df = add_indicators(df)  # adds 28 columns
features = get_feature_columns()  # list of 28 feature names
```

Categories:
- **Trend (3)**: ema_fast_mid, adx, adx_diff
- **Momentum (5)**: rsi, macd_hist, stoch_rsi, williams_r, cci
- **Volatility (4)**: atr_pct, bb_position, bb_width, candle_range
- **Price Action (3)**: body_ratio, upper_shadow, lower_shadow
- **Lag Returns (4)**: return_1, return_3, return_5, return_10
- **Swing Distance (2)**: dist_to_high, dist_to_low
- **Time Features (4)**: hour_sin, hour_cos, dow_sin, dow_cos ← **cyclical encoding**
- **Z-Scores (3)**: rsi_z, cci_z, atr_pct_z

The **cyclical time encoding** (sin/cos) lets ML models learn session effects
(London open, NY close) without treating time as a linear integer.

## 2. Dual Binary XGBoost Model

```python
from ml.dual_binary_model import train_dual_model, predict_signal

# Train
model = train_dual_model(df, feature_names, forward_bars=5,
                          buy_threshold=0.55, sell_threshold=0.55)

# Predict
result = predict_signal(model, df)
# → {"signal": "BUY", "buy_probability": 0.67, "sell_probability": 0.12,
#    "confidence": 0.67, "conflict": False}
```

Signal logic:
- **BUY** if buy_prob ≥ 0.55 AND sell_prob < 0.55
- **SELL** if sell_prob ≥ 0.55 AND buy_prob < 0.55
- **HOLD** otherwise (including when both fire — conflict = uncertainty)

## 3. ADX Trend Filter

```python
from analysis.adx_trend_filter import compute, should_trade, get_trend_context

df = compute(df, min_adx=20)  # adds adx, adx_pos, adx_neg, adx_filter_pass
if should_trade(df, min_adx=20):
    # ADX ≥ 20 — market is trending
    ctx = get_trend_context(df)
    print(f"ADX: {ctx['adx']}, direction: {ctx['direction']}, "
          f"strength: {ctx['trend_strength']}")
```

ADX categories:
- < 20: weak (ranging)
- 20-25: forming
- 25-50: strong
- 50-75: very strong
- > 75: extreme (parabolic)

## 4. ATR Risk Manager

```python
from risk.atr_risk_manager import compute_trade_params

params = compute_trade_params(
    signal="BUY",
    current_price=1.10000,
    atr=0.00080,
    account_balance=10000.0,
    pair="EURUSD",
    risk_pct=0.01,      # 1% risk
    sl_atr_mult=2.0,    # SL = 2 × ATR
    tp_atr_mult=3.0,    # TP = 3 × ATR (1:1.5 R:R)
)
# params.stop_loss, params.take_profit, params.position_size,
# params.risk_amount, params.risk_reward_ratio
```

## 5. Broker Factory

```python
from broker.broker_factory import get_executor, register_broker, BrokerBase

# Built-in paper broker
broker = get_executor("paper", initial_balance=10000.0)

# Register your own broker
class MyMT5Broker(BrokerBase):
    def get_account_balance(self): ...
    def get_open_trades(self): ...
    def place_order(self, pair, signal, size, sl, tp): ...
    def close_trade(self, trade_id): ...

register_broker("mt5", MyMT5Broker)
broker = get_executor("mt5")
```

The `BrokerBase` abstract class defines the interface. The factory pattern
lets you switch brokers by changing one string.

## Tests

`tests/test_forex_bot_ports.py` — **28 tests**:
- 5 indicator tests (features present, no NaN, cyclical range, column count, missing cols)
- 4 dual binary model tests (target creation, train+predict, conflict detection, save/load)
- 5 ADX filter tests (columns, categories, direction, should_trade, context)
- 8 ATR risk manager tests (BUY SL/TP, SELL SL/TP, position size, JPY pips, R:R, invalid inputs, OANDA units)
- 6 broker factory tests (paper broker, place+close, unknown broker, custom registration, close all, abstract)

All passing.

## Credits

- **Original author**: [bruh7463](https://github.com/bruh7463) — educational project.
- **Port author**: Forex AI project contributors.

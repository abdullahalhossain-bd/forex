# SmartEdge-Inspired Modules

> Five modules inspired by [smartedgetrading/SmartEdge-EA](https://github.com/smartedgetrading/SmartEdge-EA).
> **Note**: SmartEdge EA is a closed-source commercial product — its strategy
> code runs on a remote server and is never distributed to clients. This repo
> only contains documentation. The modules below are **original implementations**
> based on the architectural concepts described in that documentation (VW-MACD,
> SymbolLock, controlled grid scaling, average-price exit, multi-strategy sets).

## Why

The SmartEdge docs describe a well-architected EA with several design patterns
that are valuable for any trading system:

1. **VW-MACD** — volume-weighted MACD that reacts more to high-volume bars
2. **SymbolLock** — one direction per symbol to prevent conflicting trades
3. **Controlled grid scaling** — limited, non-martingale position scaling
4. **Average-price exit** — basket-level TP/SL based on VWAP, not individual entries
5. **Multi-strategy sets** — parallel strategy sets with independent configs

These patterns are language-agnostic. We implement them in Python, integrated
with the existing forex_ai architecture.

## Module layout

```
analysis/vw_macd.py                    Volume-Weighted MACD indicator
risk/symbol_lock.py                    One-direction-per-symbol guard
risk/controlled_grid_scaler.py         Non-martingale grid scaling
risk/basket_exit.py                    Average-price basket exit system
strategy/multi_strategy_set.py         Multi-strategy set registry (Set1–Set11 pattern)
```

## 1. VW-MACD (Volume-Weighted MACD)

```python
from analysis.vw_macd import compute

out = compute(df, fast_period=12, slow_period=26, signal_period=9)
# Columns: vwmacd, vwmacd_signal, vwmacd_hist, vwmacd_cross
# vwmacd_cross: +1 (bullish cross), -1 (bearish cross), 0 (no cross)
```

Traditional MACD uses EMA smoothing. VW-MACD replaces EMAs with volume-weighted
moving averages (VWMA), so high-volume bars have more influence. This filters
low-volume noise — especially useful for forex where tick volume is a proxy
for real volume.

## 2. SymbolLock

```python
from risk.symbol_lock import SymbolLock

lock = SymbolLock(max_positions_per_symbol=1)

if lock.try_open("EURUSD", "BUY", ticket=1001):
    # Position recorded — send order to broker
    broker.buy("EURUSD", 0.1)
else:
    # Blocked: EURUSD already has an open position
    log.info("EURUSD locked — skipping")

# When position closes:
lock.on_close("EURUSD", ticket=1001)
```

Ensures at most ONE direction per symbol at a time. If a BUY is open on
EURUSD, no SELL can be opened until the BUY closes. Prevents conflicting
trades in multi-strategy systems.

## 3. Controlled Grid Scaler

```python
from risk.controlled_grid_scaler import ControlledGridScaler

scaler = ControlledGridScaler(
    max_levels=3,              # 1 initial + 2 scales
    lot_size=0.1,              # fixed (not doubling)
    lot_multiplier=1.0,        # 1.0 = no martingale (capped at 1.5)
    min_spacing_pips=20,       # scales must be 20+ pips apart
    max_basket_loss_usd=100.0, # stop scaling if basket loses $100+
)

# Initial entry
if scaler.can_scale("EURUSD", "BUY", 1.0850):
    scaler.on_scale("EURUSD", "BUY", 1.0850, ticket=1)

# Price drops 25 pips — can we scale in?
if scaler.can_scale("EURUSD", "BUY", 1.0825, current_loss=-15.0):
    scaler.on_scale("EURUSD", "BUY", 1.0825, ticket=2)
```

Non-martingale grid scaling. Adds positions as price moves against the entry,
but with strict limits:
- **Fixed or capped lot sizing** (multiplier ≤ 1.5, default 1.0)
- **Max levels** (hard ceiling, default 3)
- **Min spacing** (prevents clustering)
- **Max basket loss** (stops scaling if loss is too large)
- **Direction lock** (scales must match initial direction)

## 4. Basket Exit Manager

```python
from risk.basket_exit import BasketExitManager

exit_mgr = BasketExitManager(tp_pips=30, sl_pips=50, pip_size=0.0001)

# Add positions (from grid scaler or manually)
exit_mgr.add_position("EURUSD", "BUY", price=1.0850, lot=0.1, ticket=1)
exit_mgr.add_position("EURUSD", "BUY", price=1.0825, lot=0.1, ticket=2)

# Check exit on each tick
signal = exit_mgr.check_exit("EURUSD", current_price=1.0870)
if signal == "TP":
    # Close entire basket
    for ticket in exit_mgr.get_tickets("EURUSD"):
        broker.close_position(ticket)
    exit_mgr.clear("EURUSD")
elif signal == "SL":
    # Stop loss hit — close basket
    for ticket in exit_mgr.get_tickets("EURUSD"):
        broker.close_position(ticket)
    exit_mgr.clear("EURUSD")
```

When using grid scaling, the exit logic must consider the **basket as a whole**.
This module computes:
- Volume-weighted average entry price
- Basket TP = average ± tp_pips
- Basket SL = average ± sl_pips

And checks whether the current price triggers a basket-level TP or SL.

## 5. Multi-Strategy Set System

```python
from strategy.multi_strategy_set import StrategySetRegistry, StrategySet

registry = StrategySetRegistry()

# Set1: RSI oversold + EMA uptrend
registry.register("Set1", StrategySet(
    name="RSI+EMA Trend Follow",
    indicators={
        "rsi": {"type": "rsi", "period": 14, "oversold": 30},
        "ema": {"type": "ema", "period": 50},
    },
    entry_rule="rsi < rsi_oversold AND close > ema",
    weight=1.0,
))

# Set2: MACD bullish cross
registry.register("Set2", StrategySet(
    name="MACD Cross",
    indicators={"macd": {"type": "macd", "fast": 12, "slow": 26, "signal": 9}},
    entry_rule="macd_cross == 1",
    weight=0.8,
))

# Evaluate all sets
signals = registry.evaluate_all(df)
# → {"Set1": 1, "Set2": 0, ...}

# Combine signals
final = StrategySetRegistry.combine(signals, method="weighted_vote")
# → +1 (BUY), -1 (SELL), or 0 (HOLD)
```

Implements the "Set1–Set11" architecture: multiple strategy sets with
independent indicator configs, each producing a signal. The combiner
merges them into a single action using:
- `majority_vote` — most common non-zero signal
- `weighted_vote` — weight-adjusted average
- `unanimous_buy` / `unanimous_sell` — all must agree
- `any` — any non-zero signal triggers
- `all` — all must agree (strictest)

Built-in indicators: RSI, EMA, SMA, MACD. Custom indicators can be added
by extending `INDICATOR_CALCULATORS`.

## Putting it all together

```python
from analysis.vw_macd import compute as vwmacd
from risk.symbol_lock import SymbolLock
from risk.controlled_grid_scaler import ControlledGridScaler
from risk.basket_exit import BasketExitManager
from strategy.multi_strategy_set import StrategySetRegistry, StrategySet

# 1. Multi-strategy evaluation
registry = StrategySetRegistry()
registry.register("Set1", StrategySet(
    name="VW-MACD + RSI",
    indicators={
        "vwmacd": ...,  # pre-computed or use a custom calculator
        "rsi": {"type": "rsi", "period": 14, "oversold": 30},
    },
    entry_rule="rsi < rsi_oversold AND vwmacd_cross == 1",
    weight=1.0,
))
signals = registry.evaluate_all(df)
action = StrategySetRegistry.combine(signals, "weighted_vote")

# 2. If action is BUY, check SymbolLock
lock = SymbolLock()
if action > 0 and lock.try_open("EURUSD", "BUY", ticket=next_ticket):
    # 3. Initial entry
    scaler = ControlledGridScaler(max_levels=3, min_spacing_pips=20)
    scaler.on_scale("EURUSD", "BUY", current_price, ticket=next_ticket)

    # 4. Register with basket exit manager
    exit_mgr = BasketExitManager(tp_pips=30, sl_pips=50)
    exit_mgr.add_position("EURUSD", "BUY", current_price, 0.1, ticket=next_ticket)

# 5. On each tick: check for scale-in and exit
if scaler.can_scale("EURUSD", "BUY", current_price, current_loss):
    scaler.on_scale("EURUSD", "BUY", current_price, ticket=next_ticket)
    exit_mgr.add_position("EURUSD", "BUY", current_price, 0.1, ticket=next_ticket)

exit_signal = exit_mgr.check_exit("EURUSD", current_price)
if exit_signal in ("TP", "SL"):
    # Close all positions
    for t in exit_mgr.get_tickets("EURUSD"):
        broker.close_position(t)
    exit_mgr.clear("EURUSD")
    scaler.clear("EURUSD")
    lock.clear()  # or track per-symbol
```

## Tests

`tests/test_smartedge_inspired_ports.py` — **44 tests**:
- 7 VW-MACD tests (columns, warmup, histogram, cross values, volume columns, invalid params)
- 8 SymbolLock tests (initial state, one-direction, multi-symbol, close, try_open, stacking, state, invalid direction)
- 9 ControlledGridScaler tests (initial entry, max levels, spacing, direction lock, basket loss, average price, multiplier cap, multiplier applied, close all)
- 9 BasketExitManager tests (average price, TP/SL prices, TP hit, SL hit, no exit, SELL basket, direction mismatch, empty basket, volume-weighted average)
- 11 Multi-Strategy Set tests (register, unregister, enable/disable, RSI, MACD, callable rule, majority vote, unanimous, any, all, weighted)

All passing.

## Credits

- **Conceptual inspiration**: [SmartEdge EA](https://github.com/smartedgetrading/SmartEdge-EA)
  documentation. The EA itself is closed-source and server-side — no code
  was copied. The modules here are original Python implementations of the
  architectural patterns described in the public docs.
- **Implementation**: Forex AI project contributors.

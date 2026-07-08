# MT5 Trade Split Manager Ports (codedpro)

> Order splitting + TP2 trailing stop manager ported from
> [codedpro/mt5-trade-split-manager](https://github.com/codedpro/mt5-trade-split-manager)
> — a professional MT5 EA with REST API, MCP server, and intelligent order splitting.

## Why

Order splitting is a professional technique: instead of one large position
with a single TP, you split into 1-10 smaller positions with a TP ladder.
This captures partial profits at each level and lets the trailing stop
protect remaining positions as TPs fill.

Key innovation: **TP2 trailing stop** — when TP2 closes, the stop-loss for
all remaining positions (TP3, TP4, ...) automatically moves to TP1's price
(breakeven). This locks in profit while letting runners continue.

## Module layout

```
risk/order_split_manager.py    OrderSplitManager + OrderGroup + SplitPosition
```

## Quick start

```python
from risk.order_split_manager import OrderSplitManager

manager = OrderSplitManager()

# Create a 5-TP split order (default volume: 60/10/10/10/10)
group = manager.create_split_order(
    symbol="EURUSD",
    direction="BUY",
    entry_price=1.0850,
    stop_loss=1.0820,
    lot_size=1.0,
    tp_levels=[1.0880, 1.0910, 1.0940, 1.0970, 1.1000],
)
# → 5 positions: 0.60, 0.10, 0.10, 0.10, 0.10 lots

# When broker fills a position:
manager.mark_position_filled(group.group_id, tp_level=1, ticket=1001)

# When a TP is hit (position closes):
manager.mark_position_closed(group.group_id, tp_level=1)

# When TP2 closes → trailing triggers:
actions = manager.mark_position_closed(group.group_id, tp_level=2)
# → [{"ticket": 1003, "new_sl": 1.0880, "tp_level": 3}, ...]
# SL for TP3, TP4, TP5 moves to TP1's price (breakeven)

# Custom volume split:
group2 = manager.create_split_order(
    symbol="XAUUSD", direction="SELL", entry_price=4100,
    stop_loss=4150, lot_size=2.0,
    tp_levels=[4080, 4060, 4040],
    volume_split=[0.5, 0.3, 0.2],  # 50/30/20
)

# Persistence (survives restarts):
manager = OrderSplitManager(persist_path="memory/order_groups.json")
```

## Default volume split

| N TPs | Split |
| --- | --- |
| 1 | [1.0] |
| 2 | [0.60, 0.40] |
| 3 | [0.60, 0.20, 0.20] |
| 5 | [0.60, 0.10, 0.10, 0.10, 0.10] |
| 10 | [0.60, 0.044, 0.044, ..., 0.044] |

## Tests

`tests/test_mt5split_ports.py` — **20 tests**, all passing.

## Credits

- **Original author**: [codedpro](https://github.com/codedpro) — MIT license.
- **Port author**: Forex AI project contributors.

# Zipline Ports (quantopian/zipline)

> Trading controls module ported from [quantopian/zipline](https://github.com/quantopian/zipline)
> — the institutional-grade Python backtesting framework by Quantopian.

## Why

Zipline is a 288-file framework. We extract the **trading controls** module —
pre-trade guard rails that validate every order before it reaches the broker.
These are clean, self-contained, and directly useful for any trading system.

## Module layout

```
risk/trading_controls.py    Pre-trade guards: MaxOrderCount, MaxOrderSize, MaxPositionSize, LongOnly
```

## Quick start

```python
from risk.trading_controls import (
    TradingControls, MaxOrderCount, MaxOrderSize, MaxPositionSize,
    LongOnly, PortfolioState, TradingControlViolation
)

# Register controls
controls = TradingControls()
controls.add(MaxOrderCount(max_count=10))          # max 10 orders/day
controls.add(MaxOrderSize(max_notional=50000))     # max $50k per order
controls.add(MaxPositionSize(max_shares=1000))     # max 1000 shares position
controls.add(LongOnly())                            # no shorting

# Before each order:
portfolio = PortfolioState(positions={"EURUSD": 500}, cash=100000)
try:
    controls.validate("EURUSD", 200, portfolio, current_price=1.085)
    # Safe to place order
    broker.place_order(...)
except TradingControlViolation as e:
    print(f"Order blocked: {e.constraint}")
```

## Available controls

| Control | What it blocks |
| --- | --- |
| `MaxOrderCount` | Too many orders in one day |
| `MaxOrderSize` | Single order too large (shares or notional) |
| `MaxPositionSize` | Post-fill position too large (shares or notional) |
| `LongOnly` | Short positions (position going negative) |

## on_error modes

- `"fail"` (default) — raises `TradingControlViolation` exception
- `"log"` — logs a warning and blocks the order silently

## Tests

`tests/test_zipline_ports.py` — **18 tests**, all passing.

## Credits

- **Original author**: [Quantopian](https://github.com/quantopian) — Apache 2.0.
- **Port author**: Forex AI project contributors.

# Backtrader Ports (mementum/backtrader)

> Trade analyzer module ported from [mementum/backtrader](https://github.com/mementum/backtrader)
> — the most popular Python backtesting framework.

## Why

Backtrader is a 345-file framework. We don't port the entire framework (it's
available via `pip install backtrader`). Instead, we extract the **trade
analyzer** — a self-contained module that computes comprehensive statistics
from a list of closed trades.

## Module layout

```
backtest/trade_analyzer.py    TradeAnalyzer + TradeRecord
```

## Quick start

```python
from backtest.trade_analyzer import TradeAnalyzer, TradeRecord

# Create analyzer
analyzer = TradeAnalyzer()

# Add closed trades
analyzer.add_trade(TradeRecord(pnl=50, direction="long", holding_bars=5))
analyzer.add_trade(TradeRecord(pnl=-30, direction="short", holding_bars=3))
analyzer.add_trade(TradeRecord(pnl=80, direction="long", holding_bars=8))

# Get full statistics
stats = analyzer.get_analysis()
print(f"Win rate: {stats['won']['count']}/{stats['total']['closed']}")
print(f"Net PNL: ${stats['pnl']['net']['total']:.2f}")
print(f"Longest win streak: {stats['streak']['won']['longest']}")

# Or print a formatted summary
print(analyzer.summary())
```

## Statistics computed

| Category | Metrics |
| --- | --- |
| **Total** | Total, open, closed trade counts |
| **Streaks** | Current + longest win/loss streaks |
| **PNL** | Net total, net average |
| **Won** | Count, total, average, max |
| **Lost** | Count, total, average, max (most negative) |
| **Long** | Count, total, average, won/lost breakdown |
| **Short** | Count, total, average, won/lost breakdown |
| **Length** | Total, average, max, min holding bars |

## Tests

`tests/test_backtrader_ports.py` — **13 tests**, all passing.

## Credits

- **Original author**: [Daniel Rodriguez (mementum)](https://github.com/mementum) — GPL v3.
- **Port author**: Forex AI project contributors.

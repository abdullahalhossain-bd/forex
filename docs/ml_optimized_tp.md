# ML-Optimized Take-Profit Workflow

> Ported from [MaxwellMendenhall/ml_backtest](https://github.com/MaxwellMendenhall/ml_backtest).
> Train a regressor on past trade outcomes to predict the optimal take-profit
> distance for each new candlestick-pattern entry — instead of using a fixed
> pip-based or USD-based TP.

## Why

Most trading systems use a fixed take-profit (e.g., "50 pips" or "$25 per lot").
This leaves money on the table for strong patterns (which move further) and
gets stopped out on weak ones (which don't reach the target). An ML-predicted
TP captures the **geometry** of each pattern:

- A Hammer with a 5x lower-shadow-to-body ratio typically produces a larger
  follow-through than a Hammer with a 2.1x ratio.
- A Bullish Engulfing with a 3x engulfing ratio is stronger than one with a
  1.2x ratio.
- A Morning Star where the 3rd candle's body is 2x the 1st candle's body is
  more decisive than one where they're equal.

The ML model learns these relationships from historical trade outcomes and
predicts the optimal TP distance for each new pattern occurrence.

## Pipeline

```
   ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
   │  1. Baseline      │     │  2. Train ML      │     │  3. ML Backtest   │
   │  Backtest         │ ──> │  TP Predictor     │ ──> │  (per-trade TP)   │
   │  (fixed TP=50)    │     │                   │     │                   │
   └──────────────────┘     └──────────────────┘     └──────────────────┘
         │                          │                        │
         ▼                          ▼                        ▼
   trades DataFrame           trained model            compare results
   (entry, exit, PnL,         (RandomForest            (typically higher
    target = high-entry)      Regressor)               win rate + larger
                                                       average winner)
```

## Module layout

```
analysis/candlestick_patterns_ml.py   8 pattern detectors (boolean output)
ml/pattern_features.py                8 pattern-specific feature calculators
backtest/ml_engine.py                 Event-driven engine + Strategy base class
ml/optimal_tp_predictor.py            RandomForest TP regressor (train/predict/save/load)
strategies/pattern_strategies_ml.py   8 ready-to-use pattern strategies
```

## Quick start

```python
import pandas as pd
from backtest.ml_engine import MLBacktest
from strategies.pattern_strategies_ml import HammerStrategy
from ml.optimal_tp_predictor import train_tp_predictor_from_trades

# Load MT5-cached data
df = pd.read_parquet('data/backtest_cache/EURUSD_H1_3000.parquet')
df = df.rename(columns={'time': 'date'})  # engine expects 'date' column

# === Step 1: Baseline backtest with fixed TP=50 ===
strategy = HammerStrategy()
bt = MLBacktest(df, strategy, initial_cash=100_000)
print(bt.get_results())
trades = bt.get_trades()
print(f"{len(trades)} trades completed")

# === Step 2: Train ML model ===
if len(trades) >= 20:  # need enough trades for meaningful training
    predictor = train_tp_predictor_from_trades(
        trades, 'Hammer', save_path='models/hammer_tp_model'
    )
    print(f"MSE: {predictor.get_mse():.6f}")
    print(f"Feature importances: {predictor.feature_importances()}")

    # === Step 3: Re-backtest with ML-predicted TP ===
    strategy2 = HammerStrategy()
    bt2 = MLBacktest(df, strategy2, initial_cash=100_000,
                     model=predictor.model, columns=['close'], rows=10,
                     cs_pattern=True)
    print(bt2.get_results())

    # Compare
    print(f"Baseline net: {bt.get_results().loc['net profit', 0]}")
    print(f"ML net:       {bt2.get_results().loc['net profit', 0]}")
```

## Pattern feature calculators

Each pattern has a dedicated feature calculator in `ml/pattern_features.py`
that extracts geometry-aware numeric features from the candlestick OHLC:

| Pattern | Features | Description |
| --- | --- | --- |
| Hammer / Hanging Man | `lower_to_body_ratio`, `body_to_total_ratio` | Lower shadow dominance + body compactness |
| Inverted Hammer / Shooting Star | `upper_to_body_ratio`, `body_to_total_ratio` | Upper shadow dominance |
| Dragonfly Doji / Gravestone Doji | `lower_to_body_ratio`, `body_to_total_ratio` | Same as Hammer (doji variant) |
| Bullish/Bearish Engulfing | `engulfing_ratio` | Current body / previous body |
| Bullish/Bearish Harami | `body_length_ratio` | Current body / previous body |
| Piercing Line / Dark Cloud Cover | `body_length_ratio`, `penetration_ratio` | Body ratio + how deep the penetration |
| Morning Star / Evening Star | `body_length_ratio`, `middle_range_to_body_ratio` | 3rd/1st body ratio + middle candle range |
| Morning/Evening Doji Star | `first_to_third_body_ratio`, `doji_to_body_ratio` | 1st/3rd body + doji range |

These features are what the RandomForestRegressor uses to predict TP distance.

## Strategy registry

8 ready-to-use strategies in `strategies/pattern_strategies_ml.py`:

```python
from strategies.pattern_strategies_ml import PATTERN_STRATEGIES

# PATTERN_STRATEGIES is a dict: pattern name → strategy class
for name, cls in PATTERN_STRATEGIES.items():
    print(f"{name}: {cls.__name__}")
```

| Pattern | Strategy class |
| --- | --- |
| Hammer | `HammerStrategy` |
| Inverted Hammer | `InvertedHammerStrategy` |
| Dragonfly Doji | `DragonflyDojiStrategy` |
| Bullish Engulfing | `BullishEngulfingStrategy` |
| Bullish Harami | `BullishHaramiStrategy` |
| Piercing Line | `PiercingPatternStrategy` |
| Morning Star | `MorningStarStrategy` |
| Morning Doji Star | `MorningStarDojiStrategy` |

## Custom strategies

Subclass `backtest.ml_engine.Strategy` and override `init()` + `on_data()`:

```python
from backtest.ml_engine import Strategy
from analysis.candlestick_patterns_ml import CandleStickPatterns
from ml.pattern_features import hammer_features
from datetime import time as dt_time

class CustomHammerStrategy(Strategy):
    def init(self):
        self.market_open_time = dt_time(7, 0)   # London open
        self.market_close_time = dt_time(20, 0) # NY close

    def on_data(self, index, low, high, close, open, dates):
        if index < 1:
            return
        if (CandleStickPatterns.is_hammer(open[index], close[index],
                                           high[index], low[index])
                and not self.in_position
                and self.trading_hours(dates[index])):
            metadata = {
                'current_open': open[index],
                'current_close': close[index],
                'current_high': high[index],
                'current_low': low[index],
            }
            entry = close[index]

            # ML-predicted TP if model loaded, else fixed TP
            if self.model is not None:
                if self.cs_patterns:
                    features = hammer_features(**metadata).reshape(1, -1)
                    tp_distance = self.predict(dates[index], features)
                else:
                    tp_distance = self.predict(dates[index])
            else:
                tp_distance = 0.0050  # 50 pips

            self.buy(price=entry,
                     take_profit=entry + tp_distance,
                     stop_loss=entry - 0.0037,
                     entry_time=dates[index],
                     metadata=metadata)
```

## Differences from the original Mendenhall implementation

| Aspect | ml_backtest original | This port |
| --- | --- | --- |
| Language | Python (standalone package) | Python (integrated into forex_ai) |
| Dependency | talib (for RSI/MACD/EMA) | Optional — strategies work without it |
| ML class hierarchy | MachineLearningInterface (abstract) | Decoupled — any sklearn regressor |
| Date handling | Unix timestamps only | Any sortable type (auto-converts) |
| Strategy base class | Strategy (with `@final` methods) | Same API, no `@final` restriction |
| Model persistence | joblib dump | Same (joblib) |
| Tests | None in upstream | 30 unit tests |
| Progress bar | tqdm (required) | tqdm (optional) |

## Integration with the existing system

This module is **independent** of:
- `backtest/engine.py` (existing event-driven engine with full risk/ modules)
- `backtest/vectorized_*.py` (vectorized strategies)
- `analysis/candlestick_patterns_mw.py` (33-pattern MotiveWave scanner)

All three coexist. Use this module when you want **ML-optimized TP** specifically.
Use `engine.py` for realistic simulation with risk overlays. Use `vectorized_*.py`
for fast parameter optimization. Use `candlestick_patterns_mw.py` for broad
pattern scanning.

## Tests

`tests/test_ml_backtest_ports.py` — **30 tests**:
- 10 candlestick pattern detector tests
- 8 pattern feature tests (shape, registry, no-NaN-on-zero-body)
- 4 ML engine tests (backtest runs, strategy API, trading hours filter)
- 5 optimal TP predictor tests (extract, train, predict, save/load, helper)
- 3 pattern strategy tests (subclass check, registry, init)

All passing.

## Credits

- **Original author**: [Maxwell Mendenhall](https://github.com/MaxwellMendenhall) — MIT license.
- **Source**: `ml_backtest/` Python package.
- **Port author**: Forex AI project contributors.
- The original copyright notice is preserved in each ported module's header.

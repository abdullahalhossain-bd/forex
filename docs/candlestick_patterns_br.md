# Brazilian-Book Candlestick Patterns

> 11 candlestick patterns + crossover helpers + MT5 data fetcher ported from
> [JimmyAreaFiscal/MercadoFinanceiro](https://github.com/JimmyAreaFiscal/MercadoFinanceiro)
> (based on the Brazilian book *"Candlestick: um método para ampliar lucros
> na bolsa de valores"*). Faithful Python port with English function names
> and Portuguese aliases for backwards compatibility.

## Why a third candlestick module?

The project now has three candlestick modules:

| Module | Source | Patterns | Key differentiator |
| --- | --- | --- | --- |
| `analysis/candlestick_patterns_mw.py` | MotiveWave (Java) | 33 | Broad scanner with trend-aware filtering |
| `analysis/candlestick_patterns_ml.py` | ml_backtest (Python) | 8 | Boolean detectors for ML-optimized TP workflow |
| `analysis/candlestick_patterns_br.py` | MercadoFinanceiro (Brazilian book) | 11 | Triple-filter: trend + volume + next-bar confirmation |

The Brazilian-book module is unique because every pattern adds **three layers
of filtering**:

1. **Trend confirmation** — 9-EMA vs 50-SMA crossover with a rolling percentage
   threshold (e.g., 80% of the last 5 bars must be in downtrend for a bullish
   reversal to fire).
2. **Volume confirmation** — volume must exceed the recent max/average
   (configurable period and ratio).
3. **Next-bar confirmation** — some patterns (e.g., Inverted Hammer) wait 1
   bar and require the next bar to confirm (close above the pattern's high)
   before firing.

This triple-filter approach significantly reduces false signals. The trade-off:
fewer signals, but higher quality.

## Module layout

```
analysis/crossover_signals.py        Vectorized crossover helpers (Cruzamentos)
analysis/candlestick_patterns_br.py  11 Brazilian-book patterns with triple filtering
broker/mt5_historical_fetcher.py     Chunked MT5 historical data fetcher
```

## Patterns detected

### Ambivalent (4)
- **Marubozu** (`marobozu`) — candle with negligible shadows (≤ 1% of body)
- **Doji** (`doji`) — body ≤ threshold (absolute, not percentage)
- **Spinning Top** (`spinning_top`) — small body, roughly equal shadows
- **Star** (`estrela`) — small candle with gap, detects Morning/Evening Star variants

### Bullish (7)
- **Hammer** (`martelo`) — long lower shadow, in downtrend, volume increase
- **Inverted Hammer** (`martelo_invertido`) — long upper shadow + next-bar confirmation
- **Bullish Engulfing** (`engolfo_de_alta`) — body engulfs prev, in downtrend, volume
- **Bullish Harami** (`harami_fundo`) — small body inside large prev body, in downtrend
- **Piercing Line** (`linha_perfuracao`) — opens below prev low, closes above midpoint
- **Tweezer Bottom** (`pinca_fundo`) — two candles with similar lows, in downtrend
- **Bullish Kicking** (`chute_alta`) — bearish Marubozu then bullish Marubozu with gap

## Quick example

```python
import pandas as pd
from analysis.candlestick_patterns_br import detect_all

# Load MT5-cached data
df = pd.read_parquet('data/backtest_cache/EURUSD_H1_3000.parquet')

# Run all 11 patterns
results = detect_all(df)
print(results.sum())  # count of signals per pattern

# Or run individual patterns
from analysis.candlestick_patterns_br import martelo, engolfo_de_alta
hammer_signals = martelo(df)                    # Hammer with trend+volume filter
engulfing_signals = engolfo_de_alta(df)         # Bullish Engulfing with all filters

# Get the bars where Hammer fired
hammer_bars = df[hammer_signals]
print(f"Hammer signals: {len(hammer_bars)}")
```

## Crossover helpers

```python
import pandas as pd
from analysis.crossover_signals import cross_above, cross_below, golden_cross

# Fast MA crosses above slow MA
fast_ma = df['close'].ewm(span=9).mean()
slow_ma = df['close'].rolling(50).mean()

bullish_cross = cross_above(fast_ma, slow_ma, confirmation=True)
bearish_cross = cross_below(fast_ma, slow_ma, confirmation=True)

# Or use the convenience wrappers
golden = golden_cross(fast_ma, slow_ma)  # = cross_above with confirmation=True
```

The `confirmation=True` flag requires the crossover to persist on the current
bar, filtering out "fake" crossovers that reverse immediately.

## MT5 historical data fetcher

```python
from datetime import datetime, timedelta
from broker.mt5_historical_fetcher import fetch_and_cache

end = datetime.now()
start = end - timedelta(days=365)  # 1 year

# Fetches in monthly chunks (avoids MT5's single-call bar limit)
# Caches to data/backtest_cache/EURUSD_H1_<start>_<end>.parquet
df = fetch_and_cache("EURUSD", start, end, timeframe="H1")
print(f"Fetched {len(df)} bars")
```

## Triple-filter methodology

Each bullish pattern applies the same three filters:

### 1. Trend confirmation

```python
mm_9 = df['close'].ewm(span=9).mean()    # fast EMA
mm_50 = df['close'].rolling(50).mean()    # slow SMA
downtrend = (mm_9 < mm_50)
# Require ≥80% of last 5 bars to be in downtrend
trend_confirmed = downtrend.rolling(5).mean() >= 0.8
```

### 2. Volume confirmation

```python
# Volume must exceed the max of the last N bars
volume_surge = df['real_volume'] >= df['real_volume'].rolling(5).max()
```

### 3. Next-bar confirmation (Inverted Hammer only)

```python
# The bar AFTER the pattern must close above the pattern's high
confirmation = (df['close'] > df[['close','open']].max(axis=1).shift(1)) | \
               (df['open'] > df[['close','open']].max(axis=1).shift(1))
signal = pattern_signal.shift(1) & confirmation
```

## Differences from the original notebook

| Aspect | Original notebook | This port |
| --- | --- | --- |
| Language | Portuguese (encontrar_*) | English + Portuguese aliases |
| Volume column | Required (real_volume) | Optional (skips filter if missing) |
| Function signature | Single `dados` arg | Same, with type hints |
| Error handling | Would crash on missing columns | Graceful fallback |
| Tests | None | 17 unit tests |
| MT5 fetcher | Inline in notebook | Standalone module with parquet caching |

## Tests

`tests/test_mercadofinanceiro_ports.py` — **17 tests**:
- 6 crossover signal tests (above, below, confirmation, no-crossover, golden/death, Portuguese API)
- 7 Brazilian pattern tests (return types, Marubozu, Doji, no-volume, detect_all, aliases, trend filter)
- 4 MT5 fetcher tests (import, timeframes, empty-without-MT5, Portuguese alias)

All passing.

## Credits

- **Original author**: [JimmyAreaFiscal](https://github.com/JimmyAreaFiscal) — public repo.
- **Source book**: *"Candlestick: um método para ampliar lucros na bolsa de valores"* (Brazilian).
- **Port author**: Forex AI project contributors.
- Portuguese function aliases are preserved for backwards compatibility.

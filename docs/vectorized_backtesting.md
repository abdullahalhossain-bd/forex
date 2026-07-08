# Vectorized Backtesting Framework

> Vectorized backtesting framework ported from
> [FXBot](https://github.com/trentstauff/FXBot). Faster than event-driven
> backtesting — ideal for parameter optimization.

## Why two backtesting frameworks?

The project already has `backtest/engine.py` (event-driven). Why add a
vectorized one?

| Aspect | Event-driven (`engine.py`) | Vectorized (`vectorized_base.py`) |
| --- | --- | --- |
| Speed | Slow (1 bar at a time) | Fast (whole series at once) |
| Realism | High (slippage, partial fills, latency) | Low (assumes fills at close) |
| Parameter optimization | Painfully slow | Fast enough for grid search |
| Strategy types | Any (including those using live indicators) | Simple rule-based (SMA, BB, momentum) |
| Risk management | Full (uses `risk/` modules) | Minimal (just trading_cost) |
| Trade log | Detailed (per-bar decisions) | Compact (position array + returns) |

**Use event-driven for**: realistic performance estimates, walk-forward
validation, strategies that use complex indicators or risk overlays.

**Use vectorized for**: parameter optimization, quick strategy comparison,
sanity-checking a new idea before committing to a full event-driven run.

## Module layout

```
backtest/
├── vectorized_base.py             # VectorizedBacktester base class
├── vectorized_strategies.py       # SMA, Bollinger, Momentum, Contrarian
├── ml_backtest_vectorized.py      # MLClassificationBacktest, MLRegressionBacktest
└── engine.py                      # (existing) event-driven BacktestEngine
```

## API

```python
from backtest.vectorized_strategies import SMABacktest

# Create
bt = SMABacktest(
    symbol="EURUSD",
    start="2024-01-01",
    end="2024-06-01",
    granularity="H1",
    smas=10,
    smal=20,
    trading_cost=0.0001,
    data=my_dataframe,  # optional: skip data download
)

# Test
performance, out_performance = bt.test()
# performance = cumulative return (1.05 = +5%)
# out_performance = strategy - buy_and_hold

# Plot
bt.plot_results(save_path="sma_results.png")  # or omit save_path to show

# Optimize
max_return, best_smas, best_smal = bt.optimize(
    smas_range=range(5, 30),
    smal_range=range(30, 100),
)
```

## Strategies

### SMABacktest

SMA crossover. BUY when short SMA > long SMA, SELL otherwise.

```python
SMABacktest("EURUSD", "2024-01-01", "2024-06-01", "H1",
            smas=10, smal=50, trading_cost=0.0001)
```

### BollingerBandsBacktest

Mean-reversion. BUY when price < lower band, SELL when price > upper band.

```python
BollingerBandsBacktest("EURUSD", "2024-01-01", "2024-06-01", "H1",
                       sma=20, deviation=2.0, trading_cost=0.0001)
```

### MomentumBacktest

Trend-following. BUY when recent rolling returns > 0, SELL otherwise.

```python
MomentumBacktest("EURUSD", "2024-01-01", "2024-06-01", "H1",
                 window=5, trading_cost=0.0001)
```

### ContrarianBacktest

Mean-reversion on returns. BUY when recent rolling returns ≤ 0 (expect
reversal), SELL otherwise. The mirror of Momentum.

```python
ContrarianBacktest("EURUSD", "2024-01-01", "2024-06-01", "H1",
                   window=5, trading_cost=0.0001)
```

### MLClassificationBacktest

LogisticRegression on lagged log-returns. Predicts sign(returns). Position
= sign(prediction). Time-based 70/30 train/test split.

```python
MLClassificationBacktest("EURUSD", "2024-01-01", "2024-06-01", "H1",
                         lags=5, train_ratio=0.7, trading_cost=0.0001)
# After test():
hit_ratio = bt.get_hitratio()  # 0..1
```

### MLRegressionBacktest

LinearRegression on lagged returns. Predicts the continuous return value,
then takes the sign for the position.

```python
MLRegressionBacktest("EURUSD", "2024-01-01", "2024-06-01", "H1",
                     lags=3, train_ratio=0.7, trading_cost=0.0001)
```

## Data sources

By default, the framework reads from the project's MT5 backtest cache
(`data/backtest_cache/<SYMBOL>_<TF>_*.parquet`). You can override:

```python
# Pass a DataFrame directly
bt = SMABacktest(..., data=my_df)

# Or pass a custom loader
def my_loader(symbol, start, end, granularity):
    # Fetch from anywhere: yfinance, a database, your own MT5 fetcher, etc.
    return pd.DataFrame(...)

bt = SMABacktest(..., data_loader=my_loader)
```

The DataFrame must have:
- A `DatetimeIndex` (preferably tz-aware UTC).
- A `close` column (or another column specified via `price_col=`).
- Optional `open`, `high`, `low`, `volume` columns (ignored by the base
  class but useful for your custom loaders).

## Optimization patterns

Each strategy class has an `optimize()` method that grid-searches its
parameters. Default ranges are conservative — narrow them for speed:

```python
# Fast: 25 combos
bt.optimize(smas_range=range(5, 10), smal_range=range(20, 25))

# Slow: 5000 combos — go get coffee
bt.optimize(smas_range=range(5, 50), smal_range=range(50, 150))
```

For walk-forward validation across multiple windows, use the existing
`backtest/walk_forward.py` with a vectorized strategy inside.

## Plotting

```python
bt.plot_results()                              # show
bt.plot_results(save_path="results.png")       # save
bt.plot_results(columns=("cstrategy",))        # only strategy line
```

Plots cumulative log-returns (strategy vs buy & hold). Requires matplotlib.

## Trading costs

`trading_cost` is subtracted from strategy returns on every trade (position
change). It's a per-unit-cost in the same units as `price`. For FX:

- Typical EURUSD spread: 0.0001 to 0.0003 (1-3 pips)
- Commission (if any): broker-specific
- Slippage: 0 to 0.0002 for liquid pairs

A reasonable default: `trading_cost=0.0002` (2 pips round-trip).

## Credits

- **Original framework**: [FXBot](https://github.com/trentstauff/FXBot)
  by Trent Stauffner.
- **Differences from FXBot**:
  - Data source is pluggable (FXBot hard-codes tpqoa).
  - Edge cases handled (empty data, single bar, all-NaN).
  - Returns a `BacktestResult` dataclass with `n_trades` and `hit_ratio`.
  - Plot supports `save_path` (FXBot always shows interactively).
  - ML strategies support `prepare_features()` / `fit_model()` separation
    for walk-forward use.

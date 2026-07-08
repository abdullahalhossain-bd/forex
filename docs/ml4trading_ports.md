# ML for Trading Ports (stefan-jansen)

> Triple-barrier labeling + MFE/MAE excursion analysis ported from
> [stefan-jansen/machine-learning-for-trading](https://github.com/stefan-jansen/machine-learning-for-trading)
> — the companion repo for the book *"Machine Learning for Trading, 3rd Edition"*.

## Why

Stefan Jansen's book is the gold standard for ML trading education. The
triple-barrier labeling method (originally from Marcos López de Prado) is the
**correct way to label ML training data for trading**:

- **Fixed-horizon labels** (used by most beginners) compare return at t+N to a
  threshold. This ignores the PATH the price took — a trade that hit +5% then
  reversed to -2% is labeled the same as one that went straight to -2%.

- **Triple-barrier labels** set three barriers (take-profit, stop-loss,
  time-expiry) and label by WHICH BARRIER WAS HIT FIRST. This captures
  path-dependent outcomes and naturally aligns with how trades actually work.

## Module layout

```
ml/triple_barrier_labels.py    Triple-barrier + fixed-horizon + meta-labels + MFE/MAE
```

## Functions

### `triple_barrier_labels()`
```python
from ml.triple_barrier_labels import triple_barrier_labels

labels = triple_barrier_labels(
    df, holding_period=10,
    take_profit_width=2.0,   # ATR multiples
    stop_loss_width=2.0,
    use_atr=True,             # adaptive to volatility
)
# → +1 (TP hit), -1 (SL hit), 0 (timeout), NaN (insufficient data)
```

### `fixed_horizon_labels()`
```python
labels = fixed_horizon_labels(df, horizon=5, threshold=0.0002)
```

### `meta_labels()`
```python
# Secondary model: was the primary signal correct?
meta = meta_labels(primary_signal, returns, horizon=5, threshold=0.0)
# → 1 (correct), 0 (wrong)
```

### `mfe_mae()`
```python
# Calibrate barrier widths empirically
excursions = mfe_mae(df, holding_period=10)
# → DataFrame with 'mfe' (max favorable) and 'mae' (max adverse) columns
# Use the distribution to set TP/SL widths (e.g., 75th percentile of MFE)
```

### `compute_label_uniqueness()`
```python
# Weight samples by how much they overlap with neighbors
weights = compute_label_uniqueness(labels, holding_period=10)
```

## Tests

`tests/test_ml4trading_ports.py` — **12 tests**, all passing.

## Credits

- **Original author**: [Stefan Jansen](https://github.com/stefan-jansen) — MIT license.
- **Book**: *"Machine Learning for Trading, 3rd Edition"* — [ml4trading.io](https://ml4trading.io)
- **Port author**: Forex AI project contributors.

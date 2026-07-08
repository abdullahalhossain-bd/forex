# Target & Backtest Utils (sallamy2580/forex-trading-bot)

> Utility functions ported from [sallamy2580/forex-trading-bot](https://github.com/sallamy2580/forex-trading-bot)
> — an ML-based FX trading bot with logistic regression, LSTM, and CNN models.

## Why

The original repo has clean, reusable utility functions in `helpers/utils.py` that
are valuable for any ML trading project:

1. **3-class price direction target** — UP/DOWN/FLAT with auto-threshold for 1/3 split
2. **Portfolio value with transaction costs** — simple backtest P&L calculator
3. **Market session dummies** — London/NY/Sydney/Tokyo binary indicators
4. **3-way train/test/cv split** — time-series-aware (no shuffling)
5. **Outlier-aware MinMax scaling** — removes outliers before fitting scaler
6. **PCA feature reduction** — with variance threshold
7. **Polynomial feature expansion** — for non-linear model experiments

All pure numpy/pandas — no TensorFlow or ta-lib needed.

## Module layout

```
ml/target_and_backtest_utils.py    7 utility functions for ML trading
```

## Quick examples

```python
from ml.target_and_backtest_utils import *

# 1. Create 3-class targets (UP/DOWN/FLAT)
targets, delta = price_to_binary_target(prices, delta=None)  # auto 1/3 split

# 2. Backtest portfolio with transaction costs
pv = portfolio_value(price_changes, signals, trans_cost=0.0002)

# 3. Market session indicators
sessions = get_market_session_dummies(df.index)  # London/NY/Sydney/Tokyo

# 4. 3-way split
x_tr, x_te, x_cv, y_tr, y_te, y_cv = train_test_cv_split(x, y)

# 5. Outlier-aware scaling
x_tr_s, x_te_s, x_cv_s = min_max_scale_outlier_aware(x_tr, x_te, x_cv)

# 6. PCA
x_tr_p, x_te_p, x_cv_p, n = get_pca_features(x_tr_s, x_te_s, x_cv_s)

# 7. Polynomial expansion
x_tr_poly, x_te_poly, x_cv_poly = get_polynomial_features(x_tr_p, x_te_p, x_cv_p)
```

## Tests

`tests/test_sallamy_ports.py` — **17 tests**, all passing.

## Credits

- **Original author**: [sallamy2580](https://github.com/sallamy2580) — educational project.
- **Port author**: Forex AI project contributors.

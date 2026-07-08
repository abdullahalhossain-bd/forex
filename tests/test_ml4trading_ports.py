# tests/test_ml4trading_ports.py — Tests for machine-learning-for-trading ports
# =============================================================================
# Verifies the triple-barrier labeling + MFE/MAE module ported from
# https://github.com/stefan-jansen/machine-learning-for-trading
#
# Run: python tests/test_ml4trading_ports.py
# =============================================================================

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import types, logging
logger_mod = types.ModuleType('utils.logger')
def get_logger(name): return logging.getLogger(name)
logger_mod.get_logger = get_logger
sys.modules['utils.logger'] = logger_mod
if 'utils' not in sys.modules:
    sys.modules['utils'] = types.ModuleType('utils')


def _synthetic_ohlc(n=200, seed=42):
    np.random.seed(seed)
    close = 1.0850 + np.cumsum(np.random.randn(n) * 0.0005)
    high = close + np.random.uniform(0.0001, 0.0005, n)
    low = close - np.random.uniform(0.0001, 0.0005, n)
    return pd.DataFrame({"high": high, "low": low, "close": close},
                        index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"))


class TestTripleBarrierLabels(unittest.TestCase):
    def test_returns_series(self):
        from ml.triple_barrier_labels import triple_barrier_labels
        df = _synthetic_ohlc()
        labels = triple_barrier_labels(df, holding_period=10)
        self.assertIsInstance(labels, pd.Series)

    def test_label_values(self):
        from ml.triple_barrier_labels import triple_barrier_labels
        df = _synthetic_ohlc()
        labels = triple_barrier_labels(df, holding_period=10)
        valid = labels.dropna()
        self.assertTrue(set(valid.unique()).issubset({-1, 0, 1}))

    def test_last_bars_are_nan(self):
        from ml.triple_barrier_labels import triple_barrier_labels
        df = _synthetic_ohlc(n=50)
        labels = triple_barrier_labels(df, holding_period=10)
        # Last 10 bars should be NaN (not enough future data)
        self.assertTrue(labels.iloc[-10:].isna().all())

    def test_atr_mode(self):
        from ml.triple_barrier_labels import triple_barrier_labels
        df = _synthetic_ohlc()
        labels_atr = triple_barrier_labels(df, holding_period=5, use_atr=True)
        labels_fixed = triple_barrier_labels(df, holding_period=5, use_atr=False,
                                              take_profit_width=0.002, stop_loss_width=0.002)
        # Both should produce valid labels
        self.assertGreater(labels_atr.dropna().shape[0], 0)
        self.assertGreater(labels_fixed.dropna().shape[0], 0)

    def test_wider_barriers_more_timeouts(self):
        from ml.triple_barrier_labels import triple_barrier_labels
        df = _synthetic_ohlc(n=500)
        narrow = triple_barrier_labels(df, holding_period=10, take_profit_width=0.5,
                                        stop_loss_width=0.5, use_atr=True)
        wide = triple_barrier_labels(df, holding_period=10, take_profit_width=5.0,
                                      stop_loss_width=5.0, use_atr=True)
        # Narrow barriers → more TP/SL hits; wide barriers → more timeouts
        narrow_timeouts = (narrow.dropna() == 0).sum()
        wide_timeouts = (wide.dropna() == 0).sum()
        self.assertGreaterEqual(wide_timeouts, narrow_timeouts)


class TestFixedHorizonLabels(unittest.TestCase):
    def test_basic(self):
        from ml.triple_barrier_labels import fixed_horizon_labels
        df = _synthetic_ohlc()
        labels = fixed_horizon_labels(df, horizon=5, threshold=0.0002)
        valid = labels.dropna()
        self.assertTrue(set(valid.unique()).issubset({-1, 0, 1}))

    def test_last_bars_nan(self):
        from ml.triple_barrier_labels import fixed_horizon_labels
        df = _synthetic_ohlc(n=30)
        labels = fixed_horizon_labels(df, horizon=5)
        self.assertTrue(labels.iloc[-5:].isna().all())


class TestMetaLabels(unittest.TestCase):
    def test_returns_binary(self):
        from ml.triple_barrier_labels import meta_labels
        df = _synthetic_ohlc()
        primary = pd.Series(np.random.choice([-1, 0, 1], len(df)), index=df.index)
        returns = df["close"].pct_change()
        meta = meta_labels(primary, returns, horizon=5)
        valid = meta.dropna()
        self.assertTrue(set(valid.unique()).issubset({0, 1}))


class TestLabelUniqueness(unittest.TestCase):
    def test_returns_weights(self):
        from ml.triple_barrier_labels import compute_label_uniqueness, triple_barrier_labels
        df = _synthetic_ohlc()
        labels = triple_barrier_labels(df, holding_period=10)
        uniq = compute_label_uniqueness(labels, holding_period=10)
        valid = uniq.dropna()
        self.assertTrue((valid >= 0).all())
        self.assertTrue((valid <= 1).all())


class TestMFE_MAE(unittest.TestCase):
    def test_returns_dataframe(self):
        from ml.triple_barrier_labels import mfe_mae
        df = _synthetic_ohlc()
        exc = mfe_mae(df, holding_period=10)
        self.assertIn("mfe", exc.columns)
        self.assertIn("mae", exc.columns)

    def test_last_bars_nan(self):
        from ml.triple_barrier_labels import mfe_mae
        df = _synthetic_ohlc(n=30)
        exc = mfe_mae(df, holding_period=10)
        self.assertTrue(exc["mfe"].iloc[-10:].isna().all())

    def test_valid_values_exist(self):
        from ml.triple_barrier_labels import mfe_mae
        df = _synthetic_ohlc()
        exc = mfe_mae(df, holding_period=10)
        self.assertGreater(exc["mfe"].dropna().shape[0], 0)
        self.assertGreater(exc["mae"].dropna().shape[0], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

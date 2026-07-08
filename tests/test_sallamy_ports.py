# tests/test_sallamy_ports.py — Tests for sallamy2580/forex-trading-bot ports
# =============================================================================
# Verifies the utility functions ported from
# https://github.com/sallamy2580/forex-trading-bot (helpers/utils.py + helpers/get_features.py)
#
# Run: python tests/test_sallamy_ports.py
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


class TestPriceToBinaryTarget(unittest.TestCase):
    def test_shape(self):
        from ml.target_and_backtest_utils import price_to_binary_target
        prices = np.array([1.0, 1.001, 0.998, 1.005, 1.003])
        target, delta = price_to_binary_target(prices, delta=0.001)
        self.assertEqual(target.shape, (5, 3))

    def test_last_row_nan(self):
        from ml.target_and_backtest_utils import price_to_binary_target
        prices = np.array([1.0, 1.001, 0.998, 1.005, 1.003])
        target, _ = price_to_binary_target(prices, delta=0.001)
        self.assertTrue(np.isnan(target[-1]).all())

    def test_one_hot(self):
        from ml.target_and_backtest_utils import price_to_binary_target
        prices = np.array([1.0, 1.01, 0.99, 1.0])
        target, _ = price_to_binary_target(prices, delta=0.001)
        for i in range(len(target) - 1):
            self.assertEqual(target[i].sum(), 1.0)  # exactly one 1 per row

    def test_auto_delta(self):
        from ml.target_and_backtest_utils import price_to_binary_target
        rng = np.random.default_rng(42)
        prices = 1.0 + np.cumsum(rng.normal(0, 0.001, 1000))
        target, delta = price_to_binary_target(prices)  # auto delta
        self.assertGreater(delta, 0)
        valid = target[:-1]
        up_pct = valid[:, 0].sum() / len(valid)
        # With auto delta, classes should be roughly 1/3 each
        self.assertGreater(up_pct, 0.2)
        self.assertLess(up_pct, 0.5)


class TestPortfolioValue(unittest.TestCase):
    def test_no_trade_no_change(self):
        from ml.target_and_backtest_utils import portfolio_value
        price_change = np.array([0.01, -0.01, 0.01])
        signal = np.array([0, 0, 0])  # no trades
        pv = portfolio_value(price_change, signal)
        self.assertTrue(np.allclose(pv, 1.0))  # flat

    def test_long_profit(self):
        from ml.target_and_backtest_utils import portfolio_value
        price_change = np.array([0.01, 0.02, 0.01])
        signal = np.array([1, 1, 1])  # always long
        pv = portfolio_value(price_change, signal)
        self.assertGreater(pv[-1], 1.0)  # profit

    def test_transaction_costs_reduce(self):
        from ml.target_and_backtest_utils import portfolio_value
        price_change = np.array([0.01, -0.01, 0.01])
        signal = np.array([1, -1, 1])  # flip each bar
        pv_cost = portfolio_value(price_change, signal, trans_cost=0.001)
        pv_free = portfolio_value(price_change, signal, trans_cost=0.0)
        self.assertLess(pv_cost[-1], pv_free[-1])


class TestMarketSessionDummies(unittest.TestCase):
    def test_columns(self):
        from ml.target_and_backtest_utils import get_market_session_dummies
        ts = pd.date_range("2024-01-01", periods=48, freq="1h", tz="UTC")
        df = get_market_session_dummies(ts)
        for col in ["mrkt_london", "mrkt_ny", "mrkt_sydney", "mrkt_tokyo"]:
            self.assertIn(col, df.columns)

    def test_london_hours(self):
        from ml.target_and_backtest_utils import get_market_session_dummies
        ts = pd.date_range("2024-01-01", periods=48, freq="1h", tz="UTC")
        df = get_market_session_dummies(ts)
        self.assertEqual(df["mrkt_london"].iloc[3], 1)   # 03:00 UTC
        self.assertEqual(df["mrkt_london"].iloc[0], 0)   # midnight
        self.assertEqual(df["mrkt_london"].iloc[12], 0)  # 12:00 UTC

    def test_ny_hours(self):
        from ml.target_and_backtest_utils import get_market_session_dummies
        ts = pd.date_range("2024-01-01", periods=48, freq="1h", tz="UTC")
        df = get_market_session_dummies(ts)
        self.assertEqual(df["mrkt_ny"].iloc[8], 1)   # 08:00 UTC
        self.assertEqual(df["mrkt_ny"].iloc[0], 0)   # midnight

    def test_values_are_binary(self):
        from ml.target_and_backtest_utils import get_market_session_dummies
        ts = pd.date_range("2024-01-01", periods=48, freq="1h", tz="UTC")
        df = get_market_session_dummies(ts)
        for col in df.columns:
            self.assertTrue(df[col].isin([0, 1]).all())


class TestTrainTestCvSplit(unittest.TestCase):
    def test_default_split(self):
        from ml.target_and_backtest_utils import train_test_cv_split
        x = np.random.randn(100, 5)
        y = np.random.randint(0, 3, 100)
        x_tr, x_te, x_cv, y_tr, y_te, y_cv = train_test_cv_split(x, y)
        self.assertEqual(len(x_tr), 50)
        self.assertEqual(len(x_te), 35)
        self.assertEqual(len(x_cv), 15)

    def test_custom_split(self):
        from ml.target_and_backtest_utils import train_test_cv_split
        x = np.random.randn(100, 5)
        x_tr, x_te, x_cv = train_test_cv_split(x, split=(0.6, 0.2, 0.2))
        self.assertEqual(len(x_tr), 60)
        self.assertEqual(len(x_te), 20)
        self.assertEqual(len(x_cv), 20)

    def test_multiple_arrays(self):
        from ml.target_and_backtest_utils import train_test_cv_split
        x = np.random.randn(100, 5)
        y = np.random.randint(0, 3, 100)
        z = np.random.randn(100)
        result = train_test_cv_split(x, y, z)
        self.assertEqual(len(result), 9)  # 3 arrays × 3 splits


class TestMinMaxScaleOutlierAware(unittest.TestCase):
    def test_shape_preserved(self):
        from ml.target_and_backtest_utils import min_max_scale_outlier_aware
        train = np.random.randn(100, 5)
        test = np.random.randn(50, 5)
        cv = np.random.randn(20, 5)
        s_tr, s_te, s_cv = min_max_scale_outlier_aware(train, test, cv)
        self.assertEqual(s_tr.shape, train.shape)
        self.assertEqual(s_te.shape, test.shape)
        self.assertEqual(s_cv.shape, cv.shape)


class TestPcaFeatures(unittest.TestCase):
    def test_reduces_dimensions(self):
        from ml.target_and_backtest_utils import get_pca_features
        train = np.random.randn(100, 10)
        test = np.random.randn(50, 10)
        cv = np.random.randn(20, 10)
        tr, te, cv_pca, n = get_pca_features(train, test, cv, variance_threshold=0.01)
        self.assertGreaterEqual(n, 1)
        self.assertEqual(tr.shape[1], n)
        self.assertEqual(te.shape[1], n)
        self.assertEqual(cv_pca.shape[1], n)


class TestPolynomialFeatures(unittest.TestCase):
    def test_expands(self):
        from ml.target_and_backtest_utils import get_polynomial_features
        train = np.random.randn(50, 3)
        test = np.random.randn(20, 3)
        cv = np.random.randn(10, 3)
        tr, te, cv_p = get_polynomial_features(train, test, cv, degree=2)
        self.assertGreater(tr.shape[1], train.shape[1])  # more features


if __name__ == "__main__":
    unittest.main(verbosity=2)

# tests/test_fxbot_ports.py — Tests for FXBot-ported modules
# =============================================================================
# Verifies the vectorized strategies, ML backtests, and optimal-trading-time
# helper ported from FXBot (https://github.com/trentstauff/FXBot).
# OANDA broker modules are NOT tested here (they require live API access);
# see tests/test_oanda_mocked.py for mocked tests.
#
# Run: python tests/test_fxbot_ports.py
# =============================================================================

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Make the project importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Mock utils.logger before importing project modules
import types, logging
logger_mod = types.ModuleType('utils.logger')
def get_logger(name): return logging.getLogger(name)
logger_mod.get_logger = get_logger
sys.modules['utils.logger'] = logger_mod
if 'utils' not in sys.modules:
    sys.modules['utils'] = types.ModuleType('utils')


def _synthetic_ohlc(n=1000, seed=42):
    """Synthetic OHLC series with trend + sine + noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    close = 1.0850 + 0.0001 * t + 0.0030 * np.sin(t / 20.0) + rng.normal(0, 0.0005, n)
    high = close + 0.0003
    low = close - 0.0003
    return pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close},
        index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"),
    )


# ── Vectorized strategies ────────────────────────────────────────────────────

class TestSMABacktest(unittest.TestCase):
    def test_runs_and_returns_performance(self):
        from backtest.vectorized_strategies import SMABacktest
        bt = SMABacktest("EURUSD", "2024-01-01", "2024-02-11", "H1",
                         smas=5, smal=20, trading_cost=0.0, data=_synthetic_ohlc())
        perf, outperf = bt.test(mute=True)
        self.assertIsInstance(perf, float)
        self.assertIsInstance(outperf, float)
        # Performance should be > 0 (cumulative return)
        self.assertGreater(perf, 0)

    def test_results_df_populated(self):
        from backtest.vectorized_strategies import SMABacktest
        bt = SMABacktest("EURUSD", "2024-01-01", "2024-02-11", "H1",
                         smas=5, smal=20, data=_synthetic_ohlc())
        bt.test(mute=True)
        results = bt.get_results()
        self.assertIsNotNone(results)
        for col in ("position", "strategy", "creturns", "cstrategy"):
            self.assertIn(col, results.columns, f"missing {col}")

    def test_invalid_smas_smal_raises(self):
        from backtest.vectorized_strategies import SMABacktest
        with self.assertRaises(ValueError):
            SMABacktest("EURUSD", "2024-01-01", "2024-02-11", "H1",
                        smas=20, smal=10, data=_synthetic_ohlc())

    def test_optimize_finds_best(self):
        from backtest.vectorized_strategies import SMABacktest
        bt = SMABacktest("EURUSD", "2024-01-01", "2024-02-11", "H1",
                         smas=3, smal=10, data=_synthetic_ohlc())
        max_ret, best_smas, best_smal = bt.optimize(
            smas_range=range(2, 6), smal_range=range(10, 15), mute=True
        )
        self.assertGreater(max_ret, 0)
        self.assertGreater(best_smas, 0)
        self.assertGreater(best_smal, best_smas)


class TestBollingerBandsBacktest(unittest.TestCase):
    def test_runs(self):
        from backtest.vectorized_strategies import BollingerBandsBacktest
        bt = BollingerBandsBacktest("EURUSD", "2024-01-01", "2024-02-11", "H1",
                                    sma=20, deviation=2.0, data=_synthetic_ohlc())
        perf, _ = bt.test(mute=True)
        self.assertGreater(perf, 0)

    def test_band_columns_present(self):
        from backtest.vectorized_strategies import BollingerBandsBacktest
        bt = BollingerBandsBacktest("EURUSD", "2024-01-01", "2024-02-11", "H1",
                                    sma=20, deviation=2.0, data=_synthetic_ohlc())
        bt.test(mute=True)
        data = bt.get_data()
        for col in ("sma", "lower", "upper"):
            self.assertIn(col, data.columns)


class TestMomentumBacktest(unittest.TestCase):
    def test_runs(self):
        from backtest.vectorized_strategies import MomentumBacktest
        bt = MomentumBacktest("EURUSD", "2024-01-01", "2024-02-11", "H1",
                              window=5, data=_synthetic_ohlc())
        perf, _ = bt.test(mute=True)
        self.assertGreater(perf, 0)


class TestContrarianBacktest(unittest.TestCase):
    def test_runs(self):
        from backtest.vectorized_strategies import ContrarianBacktest
        bt = ContrarianBacktest("EURUSD", "2024-01-01", "2024-02-11", "H1",
                                window=5, data=_synthetic_ohlc())
        perf, _ = bt.test(mute=True)
        self.assertGreater(perf, 0)


# ── ML backtests (optional — requires scikit-learn) ─────────────────────────

class TestMLClassificationBacktest(unittest.TestCase):
    def setUp(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed")

    def test_runs_and_returns_hit_ratio(self):
        from backtest.ml_backtest_vectorized import MLClassificationBacktest
        bt = MLClassificationBacktest("EURUSD", "2024-01-01", "2024-02-11", "H1",
                                      lags=5, train_ratio=0.7,
                                      data=_synthetic_ohlc(n=2000))
        perf, _ = bt.test(mute=True)
        hr = bt.get_hitratio()
        self.assertGreater(perf, 0)
        self.assertGreaterEqual(hr, 0.0)
        self.assertLessEqual(hr, 1.0)


class TestMLRegressionBacktest(unittest.TestCase):
    def setUp(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed")

    def test_runs(self):
        from backtest.ml_backtest_vectorized import MLRegressionBacktest
        bt = MLRegressionBacktest("EURUSD", "2024-01-01", "2024-02-11", "H1",
                                  lags=3, train_ratio=0.7,
                                  data=_synthetic_ohlc(n=2000))
        perf, _ = bt.test(mute=True)
        self.assertGreater(perf, 0)


# ── Optimal trading time ────────────────────────────────────────────────────

class TestOptimalTradingTime(unittest.TestCase):
    def test_returns_hourly_dataframe(self):
        from analysis.optimal_trading_time import find_optimal_trading_time
        df = _synthetic_ohlc(n=500)
        # Add fake bid/ask columns
        df["bid"] = df["close"] - 0.00005
        df["ask"] = df["close"] + 0.00005
        hourly = find_optimal_trading_time(df, plot=False)
        self.assertEqual(len(hourly), 24)
        self.assertIn("coverage_pct", hourly.columns)
        # Coverage should be between 0 and 100
        self.assertTrue((hourly["coverage_pct"] >= 0).all())
        self.assertTrue((hourly["coverage_pct"] <= 100).all())

    def test_mid_col_fallback(self):
        from analysis.optimal_trading_time import find_optimal_trading_time
        df = _synthetic_ohlc(n=500)
        # No bid/ask → use 'close' as mid
        hourly = find_optimal_trading_time(df, mid_col="close", plot=False)
        self.assertEqual(len(hourly), 24)

    def test_best_trading_hours(self):
        from analysis.optimal_trading_time import best_trading_hours
        df = _synthetic_ohlc(n=500)
        df["bid"] = df["close"] - 0.00005
        df["ask"] = df["close"] + 0.00005
        best = best_trading_hours(df, top_n=3)
        self.assertEqual(len(best), 3)
        # All hours 0-23
        for h in best:
            self.assertGreaterEqual(h, 0)
            self.assertLessEqual(h, 23)


if __name__ == "__main__":
    unittest.main(verbosity=2)

# tests/test_ml_backtest_ports.py — Tests for MaxwellMendenhall/ml_backtest ports
# =============================================================================
# Verifies the four modules ported from
# https://github.com/MaxwellMendenhall/ml_backtest:
#   - analysis/candlestick_patterns_ml.py  (8 pattern detectors)
#   - ml/pattern_features.py                (8 feature calculators)
#   - backtest/ml_engine.py                 (event-driven engine + Strategy base)
#   - ml/optimal_tp_predictor.py            (RandomForest TP regressor)
#   - strategies/pattern_strategies_ml.py   (5 pattern strategies)
#
# Run: python tests/test_ml_backtest_ports.py
# =============================================================================

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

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


# ── Candlestick pattern detectors ────────────────────────────────────────────

class TestCandleStickPatterns(unittest.TestCase):
    def setUp(self):
        from analysis.candlestick_patterns_ml import CandleStickPatterns
        self.csp = CandleStickPatterns

    def test_hammer(self):
        # body=0.05, range=0.21 (>3*0.05=0.15), close in upper 60%, open in upper 60%
        self.assertTrue(self.csp.is_hammer(1.0, 1.05, 1.06, 0.85))

    def test_not_hammer(self):
        # body too large relative to range
        self.assertFalse(self.csp.is_hammer(1.0, 1.10, 1.12, 0.98))

    def test_inverted_hammer(self):
        self.assertTrue(self.csp.is_inverted_hammer(1.0, 1.01, 1.10, 0.99))

    def test_dragonfly_doji(self):
        # body=0.001, range=0.10, body/range=0.01<0.1, lower>3*body, upper<body
        self.assertTrue(self.csp.is_dragonfly_doji(1.000, 1.001, 1.001, 0.900))

    def test_bullish_engulfing(self):
        self.assertTrue(self.csp.is_bullish_engulfing(
            current_open=0.95, current_close=1.10, prev_open=1.05, prev_close=0.95
        ))

    def test_not_bullish_engulfing(self):
        # current doesn't engulf prev
        self.assertFalse(self.csp.is_bullish_engulfing(
            current_open=1.00, current_close=1.05, prev_open=1.10, prev_close=0.90
        ))

    def test_bullish_harami(self):
        self.assertTrue(self.csp.is_bullish_harami(
            current_open=0.95, current_close=1.00, prev_open=1.10, prev_close=0.90
        ))

    def test_piercing_pattern(self):
        self.assertTrue(self.csp.is_piercing_pattern(
            current_open=0.85, current_close=1.05, prev_open=1.10, prev_close=0.90
        ))

    def test_morning_star(self):
        self.assertTrue(self.csp.is_morning_star(
            b_prev_open=1.20, b_prev_close=1.00,
            prev_open=0.99, prev_close=1.00,
            current_open=1.00, current_close=1.15,
        ))

    def test_morning_star_doji(self):
        self.assertTrue(self.csp.is_morning_star_doji(
            b_prev_open=1.20, b_prev_close=1.00,
            prev_open=1.000, prev_close=1.001, prev_high=1.05, prev_low=0.95,
            current_open=1.00, current_close=1.15,
        ))


# ── Pattern features ─────────────────────────────────────────────────────────

class TestPatternFeatures(unittest.TestCase):
    def setUp(self):
        from ml import pattern_features as pf
        self.pf = pf

    def test_hammer_features_shape(self):
        f = self.pf.hammer_features(current_open=1.0, current_close=1.02,
                                     current_high=1.03, current_low=0.95)
        self.assertEqual(len(f), 2)
        self.assertTrue(np.all(np.isfinite(f)))

    def test_engulfing_features_shape(self):
        f = self.pf.engulfing_features(current_open=1.0, current_close=1.10,
                                        prev_open=1.05, prev_close=0.95)
        self.assertEqual(len(f), 1)

    def test_piercing_features_shape(self):
        f = self.pf.piercing_pattern_features(prev_open=1.10, prev_close=0.90,
                                               current_open=0.85, current_close=1.05)
        self.assertEqual(len(f), 2)

    def test_morning_star_features_shape(self):
        f = self.pf.morning_star_features(b_prev_open=1.10, b_prev_close=0.90,
                                           prev_open=0.90, prev_close=0.91,
                                           current_open=0.91, current_close=1.15)
        self.assertEqual(len(f), 2)

    def test_morning_star_doji_features_shape(self):
        f = self.pf.morning_star_doji_features(b_prev_open=1.10, b_prev_close=0.90,
                                                prev_high=1.05, prev_low=0.95,
                                                current_open=0.91, current_close=1.15)
        self.assertEqual(len(f), 2)

    def test_registry(self):
        self.assertIsNotNone(self.pf.get_feature_calculator("Hammer"))
        self.assertIsNotNone(self.pf.get_feature_calculator("Bullish Engulfing"))
        self.assertIsNone(self.pf.get_feature_calculator("Unknown Pattern"))

    def test_feature_vector_length(self):
        self.assertEqual(self.pf.feature_vector_length("Hammer"), 2)
        self.assertEqual(self.pf.feature_vector_length("Bullish Engulfing"), 1)
        self.assertEqual(self.pf.feature_vector_length("Morning Star"), 2)

    def test_no_nan_on_zero_body(self):
        # body=0 should not produce NaN (epsilon in denominator)
        f = self.pf.hammer_features(current_open=1.0, current_close=1.0,
                                     current_high=1.01, current_low=0.99)
        self.assertTrue(np.all(np.isfinite(f)))


# ── ML engine (Backtest + Strategy) ──────────────────────────────────────────

class TestMLEngine(unittest.TestCase):
    def _make_data(self, n=500):
        """Synthetic OHLC with date column."""
        rng = np.random.default_rng(42)
        close = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
        open_ = close + rng.normal(0, 0.2, n)
        high = np.maximum(open_, close) + rng.uniform(0.1, 0.5, n)
        low = np.minimum(open_, close) - rng.uniform(0.1, 0.5, n)
        return pd.DataFrame({
            'date': pd.date_range('2024-01-01', periods=n, freq='1h', tz='UTC'),
            'open': open_, 'high': high, 'low': low, 'close': close,
        })

    def test_backtest_runs_and_returns_results(self):
        from backtest.ml_engine import MLBacktest, Strategy

        class NoOpStrategy(Strategy):
            def init(self): pass
            def on_data(self, index, low, high, close, open, dates): pass

        df = self._make_data()
        bt = MLBacktest(df, NoOpStrategy(), initial_cash=100_000)
        results = bt.get_results()
        self.assertIsNotNone(results)
        self.assertIn(0, results.columns)
        # With no trades, should have 0 net profit
        self.assertEqual(results.loc['# of trades', 0], 0)

    def test_backtest_with_simple_buy_and_hold(self):
        from backtest.ml_engine import MLBacktest, Strategy

        class BuyAndHoldStrategy(Strategy):
            def init(self): pass
            def on_data(self, index, low, high, close, open, dates):
                if index == 0 and not self.in_position:
                    # Buy at first bar, no TP/SL (hold to end)
                    self.buy(price=close[index], entry_time=dates[index])

        df = self._make_data()
        bt = MLBacktest(df, BuyAndHoldStrategy(), initial_cash=100_000)
        trades = bt.get_trades()
        # Position is opened but never closed (no TP/SL) → 0 completed trades
        self.assertEqual(len(trades), 0)

    def test_strategy_buy_sell_api(self):
        from backtest.ml_engine import Strategy

        class TestStrategy(Strategy):
            def init(self): pass
            def on_data(self, index, low, high, close, open, dates): pass

        s = TestStrategy()
        s.buy(price=100.0, take_profit=105.0, stop_loss=95.0,
              entry_time=0, metadata={'test': True})
        self.assertTrue(s.in_position)
        self.assertEqual(len(s.positions), 1)
        self.assertEqual(s.positions[0]['type'], 'long')
        self.assertEqual(s.positions[0]['entry price'], 100.0)
        self.assertEqual(s.positions[0]['metadata'], {'test': True})

    def test_trading_hours_filter(self):
        from backtest.ml_engine import Strategy
        from datetime import time as dt_time

        class TestStrategy(Strategy):
            def init(self):
                self.market_open_time = dt_time(9, 30)
                self.market_close_time = dt_time(16, 0)
            def on_data(self, *args): pass

        s = TestStrategy()
        s.init()  # call init to set market hours
        # Within hours
        self.assertTrue(s.trading_hours('01/01/2024 10:00:00 AM'))
        # Outside hours
        self.assertFalse(s.trading_hours('01/01/2024 08:00:00 AM'))
        # No filter (market_open_time is None)
        s.market_open_time = None
        self.assertTrue(s.trading_hours('01/01/2024 08:00:00 AM'))


# ── Optimal TP Predictor ────────────────────────────────────────────────────

class TestOptimalTPPredictor(unittest.TestCase):
    def setUp(self):
        try:
            import sklearn  # noqa: F401
            self.has_sklearn = True
        except ImportError:
            self.has_sklearn = False

    def _make_trades(self, n=100, pattern='Hammer'):
        """Synthetic trades with metadata matching the pattern's feature calculator."""
        rng = np.random.default_rng(42)
        trades = []
        for i in range(n):
            open_ = 1.0 + rng.normal(0, 0.001)
            close = open_ + rng.uniform(0.001, 0.01)
            high = close + rng.uniform(0.001, 0.005)
            low = open_ - rng.uniform(0.001, 0.01)
            target = high - open_
            if pattern in ('Bullish Engulfing', 'Bearish Engulfing',
                           'Bullish Harami', 'Bearish Harami'):
                metadata = {
                    'current_open': open_, 'current_close': close,
                    'prev_open': open_ - 0.005, 'prev_close': close - 0.005,
                }
            elif pattern in ('Piercing Line', 'Dark Cloud Cover'):
                metadata = {
                    'current_open': open_, 'current_close': close,
                    'prev_open': open_ + 0.005, 'prev_close': close - 0.005,
                }
            elif pattern in ('Morning Star', 'Evening Star'):
                metadata = {
                    'b_prev_open': open_ + 0.01, 'b_prev_close': close - 0.01,
                    'prev_open': open_, 'prev_close': close,
                    'current_open': open_, 'current_close': close,
                }
            elif pattern in ('Morning Doji Star', 'Evening Doji Star'):
                metadata = {
                    'b_prev_open': open_ + 0.01, 'b_prev_close': close - 0.01,
                    'prev_high': high, 'prev_low': low,
                    'current_open': open_, 'current_close': close,
                }
            else:  # 1-bar patterns
                metadata = {
                    'current_open': open_, 'current_close': close,
                    'current_high': high, 'current_low': low,
                }
            trades.append({
                'entry time': i, 'entry price': open_, 'target': target,
                'metadata': metadata,
            })
        return pd.DataFrame(trades)

    def test_extract_features(self):
        if not self.has_sklearn:
            self.skipTest("scikit-learn not installed")
        from ml.optimal_tp_predictor import OptimalTPPredictor
        from ml.pattern_features import hammer_features

        trades = self._make_trades(50, 'Hammer')
        predictor = OptimalTPPredictor(trades, hammer_features)
        X, y = predictor.extract_features()
        self.assertEqual(X.shape, (50, 2))  # hammer_features returns 2 features
        self.assertEqual(len(y), 50)

    def test_train_and_predict(self):
        if not self.has_sklearn:
            self.skipTest("scikit-learn not installed")
        from ml.optimal_tp_predictor import OptimalTPPredictor
        from ml.pattern_features import hammer_features

        trades = self._make_trades(100, 'Hammer')
        predictor = OptimalTPPredictor(trades, hammer_features)
        predictor.extract_features()
        result = predictor.train()
        self.assertIn('mse', result)
        self.assertGreater(result['train_size'], 0)

        # Predict on new metadata
        pred = predictor.predict(current_open=1.0, current_close=1.005,
                                  current_high=1.008, current_low=0.995)
        self.assertIsInstance(pred, float)
        self.assertGreaterEqual(pred, 0.0)  # TP distance should be non-negative

    def test_save_and_load(self):
        if not self.has_sklearn:
            self.skipTest("scikit-learn not installed")
        import tempfile, os
        from ml.optimal_tp_predictor import OptimalTPPredictor
        from ml.pattern_features import hammer_features

        trades = self._make_trades(100, 'Hammer')
        predictor = OptimalTPPredictor(trades, hammer_features)
        predictor.extract_features()
        predictor.train()

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'test_model')
            predictor.save(path)
            self.assertTrue(os.path.exists(path + '.joblib'))

            loaded = OptimalTPPredictor.load(path, hammer_features)
            pred1 = predictor.predict(current_open=1.0, current_close=1.005,
                                       current_high=1.008, current_low=0.995)
            pred2 = loaded.predict(current_open=1.0, current_close=1.005,
                                    current_high=1.008, current_low=0.995)
            self.assertAlmostEqual(pred1, pred2, places=9)

    def test_empty_trades_raises(self):
        if not self.has_sklearn:
            self.skipTest("scikit-learn not installed")
        from ml.optimal_tp_predictor import OptimalTPPredictor
        from ml.pattern_features import hammer_features

        empty = pd.DataFrame(columns=['entry time', 'target', 'metadata'])
        with self.assertRaises(ValueError):
            OptimalTPPredictor(empty, hammer_features)

    def test_train_tp_predictor_from_trades_helper(self):
        if not self.has_sklearn:
            self.skipTest("scikit-learn not installed")
        from ml.optimal_tp_predictor import train_tp_predictor_from_trades

        trades = self._make_trades(100, 'Hammer')
        predictor = train_tp_predictor_from_trades(trades, 'Hammer')
        self.assertIsNotNone(predictor.model)
        self.assertIsNotNone(predictor.get_mse())


# ── Pattern strategies ───────────────────────────────────────────────────────

class TestPatternStrategies(unittest.TestCase):
    def test_strategies_are_subclasses_of_strategy(self):
        from backtest.ml_engine import Strategy
        from strategies.pattern_strategies_ml import (
            HammerStrategy, InvertedHammerStrategy, DragonflyDojiStrategy,
            BullishEngulfingStrategy, BullishHaramiStrategy,
            PiercingPatternStrategy, MorningStarStrategy, MorningStarDojiStrategy,
        )
        for cls in [HammerStrategy, InvertedHammerStrategy, DragonflyDojiStrategy,
                    BullishEngulfingStrategy, BullishHaramiStrategy,
                    PiercingPatternStrategy, MorningStarStrategy, MorningStarDojiStrategy]:
            self.assertTrue(issubclass(cls, Strategy),
                            f"{cls.__name__} should subclass Strategy")

    def test_strategy_registry(self):
        from strategies.pattern_strategies_ml import PATTERN_STRATEGIES
        self.assertEqual(len(PATTERN_STRATEGIES), 8)
        for name, cls in PATTERN_STRATEGIES.items():
            self.assertTrue(callable(cls), f"{name} should map to a callable class")

    def test_strategy_init(self):
        from strategies.pattern_strategies_ml import HammerStrategy
        s = HammerStrategy()
        s.init()
        self.assertIsNotNone(s.market_open_time)
        self.assertIsNotNone(s.market_close_time)


if __name__ == "__main__":
    unittest.main(verbosity=2)

# tests/test_forex_bot_ports.py — Tests for bruh7463/forex_bot ports
# =============================================================================
# Verifies the five modules ported from
# https://github.com/bruh7463/forex_bot:
#   - features/indicators_v5.py       (28-feature indicator set)
#   - ml/dual_binary_model.py          (dual binary XGBoost)
#   - analysis/adx_trend_filter.py     (ADX trend filter)
#   - risk/atr_risk_manager.py         (ATR-based SL/TP + position sizing)
#   - broker/broker_factory.py         (abstract broker + factory)
#
# Run: python tests/test_forex_bot_ports.py
# =============================================================================

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Mock utils.logger
import types, logging
logger_mod = types.ModuleType('utils.logger')
def get_logger(name): return logging.getLogger(name)
logger_mod.get_logger = get_logger
sys.modules['utils.logger'] = logger_mod
if 'utils' not in sys.modules:
    sys.modules['utils'] = types.ModuleType('utils')


def _synthetic_ohlc(n=500, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    base = 1.1000
    return pd.DataFrame({
        "time": dates,
        "open": base + np.random.randn(n) * 0.001,
        "high": base + np.random.randn(n) * 0.001 + 0.0005,
        "low": base + np.random.randn(n) * 0.001 - 0.0005,
        "close": base + np.random.randn(n) * 0.001,
        "volume": np.random.randint(1000, 10000, n),
    })


# ── Indicators V5 ────────────────────────────────────────────────────────────

class TestIndicatorsV5(unittest.TestCase):
    def setUp(self):
        try:
            import ta  # noqa: F401
            self.has_ta = True
        except ImportError:
            self.has_ta = False

    def test_all_28_features_present(self):
        if not self.has_ta:
            self.skipTest("ta not installed")
        from features.indicators_v5 import add_indicators, FEATURE_COLS
        df = _synthetic_ohlc()
        result = add_indicators(df)
        for col in FEATURE_COLS:
            self.assertIn(col, result.columns, f"missing {col}")

    def test_no_nan_after_drop(self):
        if not self.has_ta:
            self.skipTest("ta not installed")
        from features.indicators_v5 import add_indicators, FEATURE_COLS
        df = _synthetic_ohlc()
        result = add_indicators(df, drop_nan=True)
        self.assertFalse(result[FEATURE_COLS].isna().any().any())

    def test_cyclical_time_in_range(self):
        if not self.has_ta:
            self.skipTest("ta not installed")
        from features.indicators_v5 import add_indicators
        df = _synthetic_ohlc()
        result = add_indicators(df)
        for col in ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]:
            self.assertTrue(result[col].between(-1, 1).all(),
                            f"{col} out of [-1,1]")

    def test_get_feature_columns(self):
        from features.indicators_v5 import get_feature_columns
        cols = get_feature_columns()
        self.assertEqual(len(cols), 28)

    def test_missing_columns_raises(self):
        if not self.has_ta:
            self.skipTest("ta not installed")
        from features.indicators_v5 import add_indicators
        df = pd.DataFrame({"open": [1], "close": [1]})  # missing high, low, volume
        with self.assertRaises(ValueError):
            add_indicators(df)


# ── Dual Binary Model ────────────────────────────────────────────────────────

class TestDualBinaryModel(unittest.TestCase):
    def setUp(self):
        try:
            import xgboost  # noqa: F401
            import sklearn  # noqa: F401
            self.has_ml = True
        except ImportError:
            self.has_ml = False

    def test_create_target(self):
        from ml.dual_binary_model import create_target
        df = pd.DataFrame({"close": [1.0, 1.001, 1.002, 1.003, 1.004, 1.005, 1.006, 1.007]})
        result = create_target(df, forward_bars=2, threshold_pct=0.001)
        self.assertIn("target_buy", result.columns)
        self.assertIn("target_sell", result.columns)
        # Last 2 rows should have NaN targets (no future data)
        self.assertTrue(result["target_buy"].iloc[-2:].isna().all(),
                        f"expected NaN in last 2 rows, got: {result['target_buy'].iloc[-2:].tolist()}")

    def test_train_and_predict(self):
        if not self.has_ml:
            self.skipTest("xgboost not installed")
        from ml.dual_binary_model import train_dual_model, predict_signal

        np.random.seed(42)
        n = 500
        df = pd.DataFrame({
            "close": 1.1000 + np.cumsum(np.random.randn(n) * 0.001),
            "f1": np.random.randn(n),
            "f2": np.random.randn(n),
        })
        model = train_dual_model(df, ["f1", "f2"], forward_bars=5)
        result = predict_signal(model, df)
        self.assertIn(result["signal"], ["BUY", "SELL", "HOLD"])
        self.assertGreaterEqual(result["buy_probability"], 0.0)
        self.assertLessEqual(result["buy_probability"], 1.0)

    def test_conflict_detection(self):
        if not self.has_ml:
            self.skipTest("xgboost not installed")
        from ml.dual_binary_model import train_dual_model, predict_signal

        np.random.seed(42)
        n = 500
        df = pd.DataFrame({
            "close": 1.1000 + np.cumsum(np.random.randn(n) * 0.001),
            "f1": np.random.randn(n),
        })
        model = train_dual_model(df, ["f1"], forward_bars=5)
        # Force both thresholds to 0 → both always fire → conflict
        model.buy_threshold = 0.0
        model.sell_threshold = 0.0
        result = predict_signal(model, df)
        self.assertTrue(result["conflict"])
        self.assertEqual(result["signal"], "HOLD")

    def test_save_load(self):
        if not self.has_ml:
            self.skipTest("xgboost not installed")
        import tempfile, os
        from ml.dual_binary_model import train_dual_model, predict_signal, save_model, load_model

        np.random.seed(42)
        n = 500
        df = pd.DataFrame({
            "close": 1.1000 + np.cumsum(np.random.randn(n) * 0.001),
            "f1": np.random.randn(n),
        })
        model = train_dual_model(df, ["f1"], forward_bars=5)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test_model")
            save_model(model, path)
            self.assertTrue(os.path.exists(path + ".joblib"))
            loaded = load_model(path)
            r1 = predict_signal(model, df)
            r2 = predict_signal(loaded, df)
            self.assertEqual(r1["signal"], r2["signal"])


# ── ADX Trend Filter ─────────────────────────────────────────────────────────

class TestADXTrendFilter(unittest.TestCase):
    def setUp(self):
        try:
            import ta  # noqa: F401
            self.has_ta = True
        except ImportError:
            self.has_ta = False

    def test_columns_added(self):
        if not self.has_ta:
            self.skipTest("ta not installed")
        from analysis.adx_trend_filter import compute
        df = _synthetic_ohlc().drop(columns=["time", "open", "volume"])
        result = compute(df)
        for col in ("adx", "adx_pos", "adx_neg", "adx_trend_strength",
                     "adx_direction", "adx_filter_pass"):
            self.assertIn(col, result.columns)

    def test_trend_strength_categories(self):
        if not self.has_ta:
            self.skipTest("ta not installed")
        from analysis.adx_trend_filter import compute
        df = _synthetic_ohlc().drop(columns=["time", "open", "volume"])
        result = compute(df)
        valid = set(result["adx_trend_strength"].unique())
        self.assertTrue(valid.issubset({"weak", "forming", "strong",
                                         "very_strong", "extreme", "unknown"}))

    def test_direction_values(self):
        if not self.has_ta:
            self.skipTest("ta not installed")
        from analysis.adx_trend_filter import compute
        df = _synthetic_ohlc().drop(columns=["time", "open", "volume"])
        result = compute(df)
        valid = set(result["adx_direction"].unique())
        self.assertTrue(valid.issubset({"bullish", "bearish", "neutral"}))

    def test_should_trade(self):
        if not self.has_ta:
            self.skipTest("ta not installed")
        from analysis.adx_trend_filter import compute, should_trade
        df = _synthetic_ohlc().drop(columns=["time", "open", "volume"])
        result = compute(df, min_adx=20)
        # should_trade returns a bool (Python bool, not numpy bool)
        val = should_trade(result, min_adx=20)
        self.assertIn(val, [True, False])

    def test_get_trend_context(self):
        if not self.has_ta:
            self.skipTest("ta not installed")
        from analysis.adx_trend_filter import compute, get_trend_context
        df = _synthetic_ohlc().drop(columns=["time", "open", "volume"])
        result = compute(df)
        ctx = get_trend_context(result)
        self.assertIn("adx", ctx)
        self.assertIn("direction", ctx)
        self.assertIn("trend_strength", ctx)


# ── ATR Risk Manager ─────────────────────────────────────────────────────────

class TestATRRiskManager(unittest.TestCase):
    def test_buy_sl_tp(self):
        from risk.atr_risk_manager import get_stop_loss, get_take_profit
        sl = get_stop_loss("BUY", 1.10000, 0.00080, sl_atr_mult=2.0)
        tp = get_take_profit("BUY", 1.10000, 0.00080, tp_atr_mult=3.0)
        self.assertAlmostEqual(sl, 1.09840, places=5)
        self.assertAlmostEqual(tp, 1.10240, places=5)

    def test_sell_sl_tp(self):
        from risk.atr_risk_manager import get_stop_loss, get_take_profit
        sl = get_stop_loss("SELL", 1.10000, 0.00080, sl_atr_mult=2.0)
        tp = get_take_profit("SELL", 1.10000, 0.00080, tp_atr_mult=3.0)
        self.assertAlmostEqual(sl, 1.10160, places=5)
        self.assertAlmostEqual(tp, 1.09760, places=5)

    def test_position_size(self):
        from risk.atr_risk_manager import calculate_position_size
        # $10000 * 1% = $100 risk, 16 pips SL, $10/lot/pip → 0.625 lots
        size = calculate_position_size(10000.0, 0.01, 16.0, "EURUSD")
        self.assertGreater(size, 0.5)
        self.assertLess(size, 0.7)

    def test_jpy_pip_size(self):
        from risk.atr_risk_manager import compute_trade_params
        params = compute_trade_params(
            "BUY", 150.000, 0.800, 10000.0, "USDJPY",
            sl_atr_mult=2.0, tp_atr_mult=3.0,
        )
        # SL = 150 - 2*0.8 = 148.4, pips = 1.6/0.01 = 160
        self.assertAlmostEqual(params.sl_pips, 160.0, places=1)

    def test_risk_reward(self):
        from risk.atr_risk_manager import calculate_risk_reward
        rr = calculate_risk_reward(1.10000, 1.09840, 1.10240)
        self.assertAlmostEqual(rr, 1.5, places=2)  # 24/16 = 1.5

    def test_compute_trade_params(self):
        from risk.atr_risk_manager import compute_trade_params
        params = compute_trade_params(
            "BUY", 1.10000, 0.00080, 10000.0, "EURUSD"
        )
        self.assertEqual(params.signal, "BUY")
        self.assertAlmostEqual(params.entry_price, 1.10000, places=5)
        self.assertGreater(params.position_size, 0)
        self.assertEqual(params.risk_reward_ratio, 1.5)

    def test_invalid_risk_raises(self):
        from risk.atr_risk_manager import calculate_position_size
        with self.assertRaises(ValueError):
            calculate_position_size(10000.0, 0.0, 16.0)  # risk=0
        with self.assertRaises(ValueError):
            calculate_position_size(10000.0, 1.5, 16.0)  # risk>1
        with self.assertRaises(ValueError):
            calculate_position_size(10000.0, 0.01, 0.0)  # sl=0

    def test_oanda_units(self):
        from risk.atr_risk_manager import calculate_position_size
        units = calculate_position_size(10000.0, 0.01, 16.0, "EURUSD", return_units=True)
        self.assertGreaterEqual(units, 1)
        self.assertIsInstance(units, int)


# ── Broker Factory ───────────────────────────────────────────────────────────

class TestBrokerFactory(unittest.TestCase):
    def test_paper_broker(self):
        from broker.broker_factory import get_executor
        broker = get_executor("paper", initial_balance=10000.0)
        self.assertEqual(broker.get_account_balance(), 10000.0)
        self.assertEqual(len(broker.get_open_trades()), 0)

    def test_place_and_close_order(self):
        from broker.broker_factory import get_executor
        broker = get_executor("paper")
        result = broker.place_order("EURUSD", "BUY", 0.1, 1.098, 1.105)
        self.assertEqual(result["status"], "filled")
        self.assertTrue(broker.has_open_trade("EURUSD"))
        self.assertTrue(broker.close_trade(result["trade_id"]))
        self.assertFalse(broker.has_open_trade("EURUSD"))

    def test_unknown_broker_raises(self):
        from broker.broker_factory import get_executor
        with self.assertRaises(ValueError):
            get_executor("nonexistent")

    def test_register_custom_broker(self):
        from broker.broker_factory import register_broker, get_executor, BrokerBase, list_available_brokers

        class CustomBroker(BrokerBase):
            def get_account_balance(self): return 500.0
            def get_open_trades(self): return []
            def place_order(self, **kw): return {"status": "filled"}
            def close_trade(self, trade_id): return True

        register_broker("custom_test", CustomBroker)
        self.assertIn("custom_test", list_available_brokers())
        broker = get_executor("custom_test")
        self.assertEqual(broker.get_account_balance(), 500.0)

    def test_close_all_trades(self):
        from broker.broker_factory import get_executor
        broker = get_executor("paper")
        broker.place_order("EURUSD", "BUY", 0.1, 1.098, 1.105)
        broker.place_order("GBPUSD", "SELL", 0.1, 1.298, 1.285)
        self.assertEqual(len(broker.get_open_trades()), 2)
        closed = broker.close_all_trades()
        self.assertEqual(len(closed), 2)
        self.assertEqual(len(broker.get_open_trades()), 0)

    def test_abstract_methods_required(self):
        from broker.broker_factory import BrokerBase
        # Can't instantiate abstract class
        with self.assertRaises(TypeError):
            BrokerBase()


if __name__ == "__main__":
    unittest.main(verbosity=2)

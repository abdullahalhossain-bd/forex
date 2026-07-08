# tests/test_smartedge_inspired_ports.py — Tests for SmartEdge-EA-inspired modules
# =============================================================================
# Verifies the five modules inspired by
# https://github.com/smartedgetrading/SmartEdge-EA (concepts only — no source
# code was available, the EA is proprietary and server-side):
#   - analysis/vw_macd.py                 (Volume-Weighted MACD)
#   - risk/symbol_lock.py                 (one-direction-per-symbol guard)
#   - risk/controlled_grid_scaler.py      (non-martingale grid scaling)
#   - risk/basket_exit.py                 (average-price basket exit)
#   - strategy/multi_strategy_set.py      (Set1–Set11 multi-strategy system)
#
# Run: python tests/test_smartedge_inspired_ports.py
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


def _synthetic_ohlc(n=200, seed=42, with_volume=True):
    rng = np.random.default_rng(seed)
    close = 1.0850 + np.cumsum(rng.normal(0, 0.0005, n))
    df = pd.DataFrame({
        "open": close, "high": close + 0.0003, "low": close - 0.0003,
        "close": close,
    }, index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"))
    if with_volume:
        df["tick_volume"] = rng.integers(100, 1000, n).astype(float)
    return df


# ── VW-MACD ──────────────────────────────────────────────────────────────────

class TestVWMACD(unittest.TestCase):
    def test_columns_added(self):
        from analysis.vw_macd import compute
        out = compute(_synthetic_ohlc())
        for col in ("vwmacd", "vwmacd_signal", "vwmacd_hist", "vwmacd_cross"):
            self.assertIn(col, out.columns)

    def test_warmup_nans(self):
        from analysis.vw_macd import compute
        out = compute(_synthetic_ohlc(), fast_period=12, slow_period=26)
        # VWMA(26) has 25 NaN warmup
        self.assertEqual(out["vwmacd"].isna().sum(), 25)

    def test_histogram_equals_macd_minus_signal(self):
        from analysis.vw_macd import compute
        out = compute(_synthetic_ohlc())
        valid = out.dropna(subset=["vwmacd"])
        self.assertTrue(np.allclose(
            valid["vwmacd_hist"],
            valid["vwmacd"] - valid["vwmacd_signal"],
            atol=1e-10
        ))

    def test_cross_values_valid(self):
        from analysis.vw_macd import compute
        out = compute(_synthetic_ohlc())
        valid = set(out["vwmacd_cross"].unique())
        self.assertTrue(valid.issubset({-1, 0, 1}))

    def test_works_with_real_volume(self):
        from analysis.vw_macd import compute
        df = _synthetic_ohlc()
        df = df.rename(columns={"tick_volume": "real_volume"})
        out = compute(df)
        self.assertFalse(out["vwmacd"].isna().all())

    def test_invalid_periods_raise(self):
        from analysis.vw_macd import compute
        with self.assertRaises(ValueError):
            compute(_synthetic_ohlc(), fast_period=26, slow_period=12)

    def test_missing_volume_raises(self):
        from analysis.vw_macd import compute
        df = _synthetic_ohlc(with_volume=False)
        with self.assertRaises(ValueError):
            compute(df)


# ── SymbolLock ───────────────────────────────────────────────────────────────

class TestSymbolLock(unittest.TestCase):
    def setUp(self):
        from risk.symbol_lock import SymbolLock
        self.SymbolLock = SymbolLock

    def test_initially_unlocked(self):
        lock = self.SymbolLock()
        self.assertFalse(lock.is_locked("EURUSD"))
        self.assertTrue(lock.can_open("EURUSD", "BUY"))

    def test_one_direction_per_symbol(self):
        lock = self.SymbolLock()
        lock.on_open("EURUSD", "BUY", 1001)
        self.assertTrue(lock.is_locked("EURUSD"))
        self.assertFalse(lock.can_open("EURUSD", "SELL"))  # opposite blocked
        self.assertFalse(lock.can_open("EURUSD", "BUY"))   # same blocked (max=1)

    def test_different_symbols_independent(self):
        lock = self.SymbolLock()
        lock.on_open("EURUSD", "BUY", 1001)
        self.assertTrue(lock.can_open("GBPUSD", "SELL"))

    def test_close_unlocks(self):
        lock = self.SymbolLock()
        lock.on_open("EURUSD", "BUY", 1001)
        lock.on_close("EURUSD", 1001)
        self.assertFalse(lock.is_locked("EURUSD"))
        self.assertTrue(lock.can_open("EURUSD", "SELL"))

    def test_try_open_atomic(self):
        lock = self.SymbolLock()
        self.assertTrue(lock.try_open("EURUSD", "BUY", 1001))
        self.assertFalse(lock.try_open("EURUSD", "SELL", 1002))

    def test_stacking_mode(self):
        lock = self.SymbolLock(max_positions_per_symbol=3,
                               allow_same_direction_stacking=True)
        self.assertTrue(lock.try_open("EURUSD", "BUY", 1))
        self.assertTrue(lock.try_open("EURUSD", "BUY", 2))  # same direction OK
        self.assertTrue(lock.try_open("EURUSD", "BUY", 3))
        self.assertFalse(lock.try_open("EURUSD", "BUY", 4))  # max reached
        self.assertFalse(lock.try_open("EURUSD", "SELL", 5)) # opposite blocked

    def test_get_state(self):
        lock = self.SymbolLock()
        lock.on_open("EURUSD", "BUY", 1001)
        state = lock.get_state()
        self.assertIn("EURUSD", state)
        self.assertEqual(state["EURUSD"][0]["direction"], "BUY")

    def test_invalid_direction_raises(self):
        lock = self.SymbolLock()
        with self.assertRaises(ValueError):
            lock.can_open("EURUSD", "LONG")


# ── ControlledGridScaler ─────────────────────────────────────────────────────

class TestControlledGridScaler(unittest.TestCase):
    def setUp(self):
        from risk.controlled_grid_scaler import ControlledGridScaler
        self.Scaler = ControlledGridScaler

    def test_initial_entry_always_allowed(self):
        scaler = self.Scaler(max_levels=3, min_spacing_pips=20)
        self.assertTrue(scaler.can_scale("EURUSD", "BUY", 1.0850))

    def test_max_levels_enforced(self):
        scaler = self.Scaler(max_levels=2, min_spacing_pips=20)
        scaler.on_scale("EURUSD", "BUY", 1.0850, 1)
        scaler.on_scale("EURUSD", "BUY", 1.0820, 2)  # 30 pips drop
        self.assertFalse(scaler.can_scale("EURUSD", "BUY", 1.0790))  # at max

    def test_min_spacing_enforced(self):
        scaler = self.Scaler(max_levels=3, min_spacing_pips=20, pip_size=0.0001)
        scaler.on_scale("EURUSD", "BUY", 1.0850, 1)
        # Only 5 pips drop — not enough
        self.assertFalse(scaler.can_scale("EURUSD", "BUY", 1.0845))
        # 25 pips drop — enough
        self.assertTrue(scaler.can_scale("EURUSD", "BUY", 1.0825))

    def test_direction_lock(self):
        scaler = self.Scaler(max_levels=3, min_spacing_pips=20)
        scaler.on_scale("EURUSD", "BUY", 1.0850, 1)
        self.assertFalse(scaler.can_scale("EURUSD", "SELL", 1.0900))  # opposite blocked

    def test_basket_loss_limit(self):
        scaler = self.Scaler(max_levels=3, min_spacing_pips=20,
                             max_basket_loss_usd=100.0)
        scaler.on_scale("EURUSD", "BUY", 1.0850, 1)
        # Loss exceeds $100 — blocked even if spacing is OK
        self.assertFalse(scaler.can_scale("EURUSD", "BUY", 1.0820, current_loss=-105))

    def test_average_price(self):
        scaler = self.Scaler(max_levels=3, min_spacing_pips=20)
        scaler.on_scale("EURUSD", "BUY", 1.0850, 1)
        scaler.on_scale("EURUSD", "BUY", 1.0825, 2)
        avg = scaler.get_average_price("EURUSD")
        self.assertAlmostEqual(avg, 1.08375, places=6)

    def test_lot_multiplier_capped(self):
        with self.assertRaises(ValueError):
            self.Scaler(lot_multiplier=2.0)  # martingale territory

    def test_lot_multiplier_applied(self):
        scaler = self.Scaler(max_levels=3, lot_size=0.1, lot_multiplier=1.2,
                             min_spacing_pips=20)
        scaler.on_scale("EURUSD", "BUY", 1.0850, 1)
        scaler.on_scale("EURUSD", "BUY", 1.0820, 2)
        state = scaler.get_basket_state("EURUSD")
        self.assertAlmostEqual(state["positions"][0]["lot"], 0.1)
        self.assertAlmostEqual(state["positions"][1]["lot"], 0.12)

    def test_close_all(self):
        scaler = self.Scaler(max_levels=3, min_spacing_pips=20)
        scaler.on_scale("EURUSD", "BUY", 1.0850, 1)
        scaler.on_scale("EURUSD", "BUY", 1.0820, 2)
        scaler.close_all("EURUSD")
        self.assertEqual(scaler.get_levels("EURUSD"), 0)


# ── BasketExitManager ────────────────────────────────────────────────────────

class TestBasketExitManager(unittest.TestCase):
    def setUp(self):
        from risk.basket_exit import BasketExitManager
        self.Manager = BasketExitManager

    def test_average_price(self):
        mgr = self.Manager(tp_pips=30, sl_pips=50, pip_size=0.0001)
        mgr.add_position("EURUSD", "BUY", 1.0850, 0.1, 1)
        mgr.add_position("EURUSD", "BUY", 1.0825, 0.1, 2)
        self.assertAlmostEqual(mgr.get_average_price("EURUSD"), 1.08375, places=6)

    def test_tp_sl_prices(self):
        mgr = self.Manager(tp_pips=30, sl_pips=50, pip_size=0.0001)
        mgr.add_position("EURUSD", "BUY", 1.0850, 0.1, 1)
        # avg=1.0850, TP=1.0850+0.003=1.0880, SL=1.0850-0.005=1.0800
        self.assertAlmostEqual(mgr.get_tp_price("EURUSD"), 1.0880, places=6)
        self.assertAlmostEqual(mgr.get_sl_price("EURUSD"), 1.0800, places=6)

    def test_tp_hit_buy(self):
        mgr = self.Manager(tp_pips=30, sl_pips=50, pip_size=0.0001)
        mgr.add_position("EURUSD", "BUY", 1.0850, 0.1, 1)
        self.assertEqual(mgr.check_exit("EURUSD", 1.0881), "TP")

    def test_sl_hit_buy(self):
        mgr = self.Manager(tp_pips=30, sl_pips=50, pip_size=0.0001)
        mgr.add_position("EURUSD", "BUY", 1.0850, 0.1, 1)
        self.assertEqual(mgr.check_exit("EURUSD", 1.0799), "SL")

    def test_no_exit(self):
        mgr = self.Manager(tp_pips=30, sl_pips=50, pip_size=0.0001)
        mgr.add_position("EURUSD", "BUY", 1.0850, 0.1, 1)
        self.assertIsNone(mgr.check_exit("EURUSD", 1.0860))

    def test_sell_basket(self):
        mgr = self.Manager(tp_pips=30, sl_pips=50, pip_size=0.01)  # JPY
        mgr.add_position("USDJPY", "SELL", 150.00, 0.1, 1)
        # avg=150, TP=150-0.30=149.70, SL=150+0.50=150.50
        self.assertEqual(mgr.check_exit("USDJPY", 149.50), "TP")
        self.assertEqual(mgr.check_exit("USDJPY", 150.60), "SL")

    def test_direction_mismatch_raises(self):
        mgr = self.Manager(tp_pips=30, sl_pips=50)
        mgr.add_position("EURUSD", "BUY", 1.0850, 0.1, 1)
        with self.assertRaises(ValueError):
            mgr.add_position("EURUSD", "SELL", 1.0800, 0.1, 2)

    def test_empty_basket_returns_none(self):
        mgr = self.Manager(tp_pips=30, sl_pips=50)
        self.assertIsNone(mgr.get_average_price("EURUSD"))
        self.assertIsNone(mgr.check_exit("EURUSD", 1.0850))

    def test_volume_weighted_average(self):
        mgr = self.Manager(tp_pips=30, sl_pips=50, pip_size=0.0001)
        mgr.add_position("EURUSD", "BUY", 1.0850, 0.2, 1)  # 2x weight
        mgr.add_position("EURUSD", "BUY", 1.0800, 0.1, 2)
        # avg = (1.0850*0.2 + 1.0800*0.1) / 0.3 = (0.2170 + 0.1080) / 0.3 = 1.08333
        avg = mgr.get_average_price("EURUSD")
        self.assertAlmostEqual(avg, (1.0850*0.2 + 1.0800*0.1) / 0.3, places=6)


# ── Multi-Strategy Set System ────────────────────────────────────────────────

class TestMultiStrategySet(unittest.TestCase):
    def setUp(self):
        from strategy.multi_strategy_set import StrategySetRegistry, StrategySet
        self.Registry = StrategySetRegistry
        self.StrategySet = StrategySet
        self.df = _synthetic_ohlc()

    def test_register_and_list(self):
        registry = self.Registry()
        registry.register("Set1", self.StrategySet(name="Test1"))
        registry.register("Set2", self.StrategySet(name="Test2"))
        self.assertEqual(len(registry.list_sets()), 2)
        self.assertIn("Set1", registry.list_sets())

    def test_unregister(self):
        registry = self.Registry()
        registry.register("Set1", self.StrategySet(name="Test1"))
        registry.unregister("Set1")
        self.assertEqual(len(registry.list_sets()), 0)

    def test_enable_disable(self):
        registry = self.Registry()
        registry.register("Set1", self.StrategySet(
            name="Test",
            indicators={"rsi": {"type": "rsi", "period": 14}},
            entry_rule="rsi < 30",
        ))
        registry.disable("Set1")
        signals = registry.evaluate_all(self.df)
        self.assertEqual(signals["Set1"], 0)  # disabled → 0

        registry.enable("Set1")
        signals = registry.evaluate_all(self.df)
        # Should evaluate (may be 0 or 1 depending on data)
        self.assertIn(signals["Set1"], [-1, 0, 1])

    def test_rsi_indicator(self):
        registry = self.Registry()
        registry.register("Set1", self.StrategySet(
            name="RSI Test",
            indicators={"rsi": {"type": "rsi", "period": 14}},
            entry_rule="rsi < rsi_oversold",
        ))
        result = registry.evaluate("Set1", self.df)
        self.assertIn("rsi", result["data"].columns)

    def test_macd_indicator(self):
        registry = self.Registry()
        registry.register("Set1", self.StrategySet(
            name="MACD Test",
            indicators={"macd": {"type": "macd", "fast": 12, "slow": 26, "signal": 9}},
            entry_rule="macd_cross == 1",
        ))
        result = registry.evaluate("Set1", self.df)
        for col in ("macd", "macd_signal", "macd_hist", "macd_cross"):
            self.assertIn(col, result["data"].columns)

    def test_callable_rule(self):
        registry = self.Registry()
        registry.register("Set1", self.StrategySet(
            name="Callable",
            indicators={"rsi": {"type": "rsi", "period": 14}},
            entry_rule=lambda df: df["rsi"] < 20,
        ))
        result = registry.evaluate("Set1", self.df)
        self.assertIsInstance(result["entry_signal"], bool)

    def test_combine_majority_vote(self):
        registry = self.Registry()
        signals = {"Set1": 1, "Set2": 1, "Set3": -1, "Set4": 0}
        result = self.Registry.combine(signals, method="majority_vote")
        self.assertEqual(result, 1)  # 2 buys vs 1 sell

    def test_combine_unanimous(self):
        registry = self.Registry()
        signals = {"Set1": 1, "Set2": 1, "Set3": 1}
        self.assertEqual(self.Registry.combine(signals, "unanimous_buy"), 1)
        signals = {"Set1": 1, "Set2": -1}
        self.assertEqual(self.Registry.combine(signals, "unanimous_buy"), 0)

    def test_combine_any(self):
        signals = {"Set1": 0, "Set2": 0, "Set3": 1}
        self.assertEqual(self.Registry.combine(signals, "any"), 1)

    def test_combine_all(self):
        signals = {"Set1": 1, "Set2": 1, "Set3": 1}
        self.assertEqual(self.Registry.combine(signals, "all"), 1)
        signals = {"Set1": 1, "Set2": 0, "Set3": 1}
        self.assertEqual(self.Registry.combine(signals, "all"), 0)

    def test_combine_weighted(self):
        signals = {"Set1": 1, "Set2": -1}
        weights = {"Set1": 2.0, "Set2": 1.0}
        # weighted_avg = (1*2 + (-1)*1) / 3 = 0.33 → +1 (above 0.3 threshold)
        result = self.Registry.combine(signals, "weighted_vote", weights=weights)
        self.assertEqual(result, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

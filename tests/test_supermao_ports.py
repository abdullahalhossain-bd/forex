# tests/test_supermao_ports.py — Tests for TradingRobot (SuperMao) ports
# =============================================================================
# Verifies the three modules ported from
# https://github.com/tanvird3/TradingRobot:
#   - analysis/supermao_bands.py    (SuperMao BB+MACD multi-band strategy)
#   - analysis/supermao_ichimoku.py (SuperMao Ichimoku cloud strategy)
#   - risk/usd_tp_sl_calculator.py  (cross-currency USD-denominated TP/SL)
#   - broker/magic_number.py        (per-(symbol,tf) magic number hashing)
#
# Run: python tests/test_supermao_ports.py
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


def _synthetic_ohlc(n=500, seed=42):
    """Synthetic OHLC with mean-reverting sine + noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    close = 1.0850 + 0.0050 * np.sin(t / 25.0) + rng.normal(0, 0.0005, n)
    high = close + 0.0003
    low = close - 0.0003
    return pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close},
        index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"),
    )


def _synthetic_trending_ohlc(n=500, seed=42):
    """Synthetic OHLC with a trend + sine — useful for Ichimoku."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    close = 1.0850 + 0.0001 * t + 0.0030 * np.sin(t / 30.0) + rng.normal(0, 0.0003, n)
    high = close + 0.0003
    low = close - 0.0003
    return pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close},
        index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"),
    )


# ── SuperMao Bands ───────────────────────────────────────────────────────────

class TestSuperMaoBands(unittest.TestCase):
    def test_columns_added(self):
        from analysis.supermao_bands import compute
        out = compute(_synthetic_ohlc())
        for col in ("sma", "std",
                    "bb1_upper", "bb1_lower", "bb2_upper", "bb2_lower",
                    "bb6_upper", "bb6_lower",
                    "macd_main", "macd_signal",
                    "sm_signal", "sm_tp", "sm_sl"):
            self.assertIn(col, out.columns, f"missing {col}")

    def test_band_ordering(self):
        from analysis.supermao_bands import compute
        out = compute(_synthetic_ohlc())
        valid = out.dropna(subset=["bb1_upper"])
        self.assertTrue((valid["bb6_upper"] > valid["bb2_upper"]).all())
        self.assertTrue((valid["bb2_upper"] > valid["bb1_upper"]).all())
        self.assertTrue((valid["bb1_upper"] > valid["sma"]).all())
        self.assertTrue((valid["sma"] > valid["bb1_lower"]).all())
        self.assertTrue((valid["bb1_lower"] > valid["bb2_lower"]).all())
        self.assertTrue((valid["bb2_lower"] > valid["bb6_lower"]).all())

    def test_warmup_nan(self):
        from analysis.supermao_bands import compute
        out = compute(_synthetic_ohlc(), avg_period=50)
        # SMA(50) has 49 NaN warmup
        self.assertEqual(out["sma"].isna().sum(), 49)

    def test_signal_values(self):
        from analysis.supermao_bands import compute
        out = compute(_synthetic_ohlc())
        valid_signals = set(out["sm_signal"].unique())
        self.assertTrue(valid_signals.issubset({-1, 0, 1}))

    def test_tp_sl_only_on_signal_bars(self):
        from analysis.supermao_bands import compute
        out = compute(_synthetic_ohlc())
        sig_bars = out[out["sm_signal"] != 0]
        nonsig_bars = out[out["sm_signal"] == 0]
        self.assertTrue(not sig_bars["sm_tp"].isna().any(),
                        "all signal bars should have TP")
        if not nonsig_bars.empty:
            self.assertTrue(nonsig_bars["sm_tp"].isna().all(),
                            "non-signal bars should have NaN TP")

    def test_tp_sl_direction(self):
        from analysis.supermao_bands import compute
        out = compute(_synthetic_ohlc())
        long_bars = out[out["sm_signal"] == 1]
        if not long_bars.empty:
            self.assertTrue((long_bars["sm_tp"] > long_bars["close"]).all())
            self.assertTrue((long_bars["sm_sl"] < long_bars["close"]).all())
        short_bars = out[out["sm_signal"] == -1]
        if not short_bars.empty:
            self.assertTrue((short_bars["sm_tp"] < short_bars["close"]).all())
            self.assertTrue((short_bars["sm_sl"] > short_bars["close"]).all())

    def test_invalid_params_raise(self):
        from analysis.supermao_bands import compute
        with self.assertRaises(ValueError):
            compute(_synthetic_ohlc(), avg_period=1)
        with self.assertRaises(ValueError):
            compute(_synthetic_ohlc(), macd_fast=52, macd_slow=24)


# ── SuperMao Ichimoku ────────────────────────────────────────────────────────

class TestSuperMaoIchimoku(unittest.TestCase):
    def test_columns_added(self):
        from analysis.supermao_ichimoku import compute
        out = compute(_synthetic_trending_ohlc())
        for col in ("tenkan_sen", "kijun_sen",
                    "senkou_span_a", "senkou_span_b",
                    "smi_signal", "smi_tp", "smi_sl", "smi_exit"):
            self.assertIn(col, out.columns, f"missing {col}")

    def test_warmup_periods(self):
        from analysis.supermao_ichimoku import compute
        out = compute(_synthetic_trending_ohlc(),
                      tenkan_period=9, kijun_period=26,
                      senkou_span_b_period=52, displacement=26)
        # Tenkan needs 9 bars; Kijun 26; Senkou Span B 52+26 displacement
        self.assertEqual(out["tenkan_sen"].isna().sum(), 8)
        self.assertEqual(out["kijun_sen"].isna().sum(), 25)

    def test_signal_values(self):
        from analysis.supermao_ichimoku import compute
        out = compute(_synthetic_trending_ohlc())
        self.assertTrue(set(out["smi_signal"].unique()).issubset({-1, 0, 1}))
        self.assertTrue(set(out["smi_exit"].unique()).issubset({-1, 0, 1}))

    def test_tp_sl_direction(self):
        from analysis.supermao_ichimoku import compute
        out = compute(_synthetic_trending_ohlc())
        long_bars = out[out["smi_signal"] == 1]
        if not long_bars.empty:
            self.assertTrue((long_bars["smi_tp"] > long_bars["close"]).all())
            self.assertTrue((long_bars["smi_sl"] < long_bars["close"]).all())
        short_bars = out[out["smi_signal"] == -1]
        if not short_bars.empty:
            self.assertTrue((short_bars["smi_tp"] < short_bars["close"]).all())
            self.assertTrue((short_bars["smi_sl"] > short_bars["close"]).all())


# ── USD TP/SL Calculator ─────────────────────────────────────────────────────

class TestUSDTpSlCalculator(unittest.TestCase):
    def test_eurusd_usd_quoted(self):
        from risk.usd_tp_sl_calculator import tp_long, sl_short
        # EURUSD 1 lot, $10 profit at ask=1.1000
        # TP = 1.1000 + 10/(100000*1) = 1.1001
        tp = tp_long("EURUSD", 1.0, 10.0, 1.1000)
        self.assertAlmostEqual(tp, 1.10010, places=6)
        sl = sl_short("EURUSD", 1.0, 10.0, 1.1000)
        self.assertAlmostEqual(sl, 1.10010, places=6)

    def test_usdjpy_usd_base(self):
        from risk.usd_tp_sl_calculator import tp_long, sl_long
        # USDJPY 1 lot, $10 profit at ask=150.00
        # TP = (1 + 10/100000) * 150 = 150.015
        fn = lambda c: 1.0 / 150.0 if c == "JPY" else 1.0
        tp = tp_long("USDJPY", 1.0, 10.0, 150.00, usd_quote_fn=fn)
        self.assertAlmostEqual(tp, 150.015, places=4)
        sl = sl_long("USDJPY", 1.0, 10.0, 150.00, usd_quote_fn=fn)
        self.assertAlmostEqual(sl, 149.985, places=4)

    def test_eurgbp_cross(self):
        from risk.usd_tp_sl_calculator import tp_long
        # EURGBP 1 lot, $10 profit at ask=0.8500, GBPUSD=1.2500
        # TP = (0.8500/1.2500 + 10/100000) * 1.2500 = 0.850125
        fn = lambda c: 1.2500 if c == "GBP" else 1.0
        tp = tp_long("EURGBP", 1.0, 10.0, 0.8500, usd_quote_fn=fn)
        self.assertAlmostEqual(tp, 0.850125, places=6)

    def test_buy_sell_symmetry(self):
        from risk.usd_tp_sl_calculator import tp_sl_for_trade
        tp_b, sl_b = tp_sl_for_trade("EURUSD", "BUY", 1.0, 10.0, 10.0, 1.1000)
        tp_s, sl_s = tp_sl_for_trade("EURUSD", "SELL", 1.0, 10.0, 10.0, 1.1000)
        self.assertAlmostEqual(tp_b, sl_s, places=9)
        self.assertAlmostEqual(sl_b, tp_s, places=9)

    def test_invalid_symbol_raises(self):
        from risk.usd_tp_sl_calculator import tp_long
        with self.assertRaises(ValueError):
            tp_long("EURUS", 1.0, 10.0, 1.1000)  # 5 chars, not 6
        with self.assertRaises(ValueError):
            tp_long("EURUSDD", 1.0, 10.0, 1.1000)  # 7 chars

    def test_invalid_side_raises(self):
        from risk.usd_tp_sl_calculator import tp_sl_for_trade
        with self.assertRaises(ValueError):
            tp_sl_for_trade("EURUSD", "LONG", 1.0, 10.0, 10.0, 1.1000)


# ── Magic Number ─────────────────────────────────────────────────────────────

class TestMagicNumber(unittest.TestCase):
    def test_no_args_returns_base(self):
        from broker.magic_number import magic_number, DEFAULT_BASE
        self.assertEqual(magic_number(), DEFAULT_BASE)

    def test_eurusd_h1(self):
        # 424242 + 60 + ord('E') + ord('U') = 424242 + 60 + 69 + 85 = 424456
        from broker.magic_number import magic_number
        self.assertEqual(magic_number("EURUSD", "H1"), 424456)

    def test_gbpjpy_m15(self):
        # 424242 + 15 + ord('G') + ord('J') = 424242 + 15 + 71 + 74 = 424402
        from broker.magic_number import magic_number
        self.assertEqual(magic_number("GBPJPY", "M15"), 424402)

    def test_deterministic(self):
        from broker.magic_number import magic_number
        self.assertEqual(
            magic_number("EURUSD", "H1"),
            magic_number("EURUSD", "H1"),
        )

    def test_different_pairs_differ(self):
        from broker.magic_number import magic_number
        self.assertNotEqual(
            magic_number("EURUSD", "H1"),
            magic_number("GBPUSD", "H1"),
        )
        self.assertNotEqual(
            magic_number("EURUSD", "H1"),
            magic_number("EURUSD", "M15"),
        )

    def test_symbol_normalization(self):
        from broker.magic_number import magic_number
        # EUR/USD, EUR_USD, eur_usd should all hash the same as EURUSD
        canonical = magic_number("EURUSD", "H1")
        self.assertEqual(magic_number("EUR/USD", "H1"), canonical)
        self.assertEqual(magic_number("EUR_USD", "H1"), canonical)
        self.assertEqual(magic_number("eur_usd", "h1"), canonical)

    def test_invalid_timeframe_raises(self):
        from broker.magic_number import magic_number
        with self.assertRaises(ValueError):
            magic_number("EURUSD", "H2")  # not a standard timeframe

    def test_universe(self):
        from broker.magic_number import magic_numbers_for_universe
        universe = magic_numbers_for_universe(
            ["EURUSD", "GBPUSD"], ["H1", "M15"]
        )
        self.assertEqual(len(universe), 4)
        # All magic numbers must be unique
        self.assertEqual(len(set(universe.values())), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

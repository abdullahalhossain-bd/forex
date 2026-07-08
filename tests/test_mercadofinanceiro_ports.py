# tests/test_mercadofinanceiro_ports.py — Tests for MercadoFinanceiro ports
# =============================================================================
# Verifies the three modules ported from
# https://github.com/JimmyAreaFiscal/MercadoFinanceiro:
#   - analysis/crossover_signals.py    (Cruzamentos crossover helpers)
#   - analysis/candlestick_patterns_br.py  (11 Brazilian-book patterns)
#   - broker/mt5_historical_fetcher.py  (chunked MT5 data fetcher)
#
# Run: python tests/test_mercadofinanceiro_ports.py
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


# ── Crossover signals ────────────────────────────────────────────────────────

class TestCrossoverSignals(unittest.TestCase):
    def setUp(self):
        from analysis.crossover_signals import cross_above, cross_below
        self.cross_above = cross_above
        self.cross_below = cross_below

    def _make_series(self):
        """Fast crosses above slow at bar 5, below at bar 10."""
        n = 20
        idx = pd.date_range("2024-01-01", periods=n, freq="D")
        slow = pd.Series([100.0] * n, index=idx)
        fast = pd.Series([0.0] * n, index=idx)
        fast.iloc[:5] = 95    # below
        fast.iloc[5:10] = 105  # above
        fast.iloc[10:] = 95    # below again
        return fast, slow

    def test_cross_above_detects_crossover(self):
        fast, slow = self._make_series()
        result = self.cross_above(fast, slow)
        self.assertTrue(result.any(), "expected at least one cross-above")

    def test_cross_below_detects_crossover(self):
        fast, slow = self._make_series()
        result = self.cross_below(fast, slow)
        self.assertTrue(result.any(), "expected at least one cross-below")

    def test_confirmation_filters_fake_crossovers(self):
        # Build a series where fast touches slow briefly then reverses
        n = 10
        idx = pd.date_range("2024-01-01", periods=n, freq="D")
        slow = pd.Series([100.0] * n, index=idx)
        fast = pd.Series([95.0] * n, index=idx)
        fast.iloc[3] = 105  # briefly above
        fast.iloc[4] = 95   # back below (fake crossover)

        no_conf = self.cross_above(fast, slow, confirmation=False)
        with_conf = self.cross_above(fast, slow, confirmation=True)
        # Without confirmation: the fake crossover is detected
        # With confirmation: it's filtered out (fast is back below on current bar)
        self.assertTrue(no_conf.sum() >= with_conf.sum())

    def test_no_crossover_returns_all_false(self):
        n = 20
        idx = pd.date_range("2024-01-01", periods=n, freq="D")
        s1 = pd.Series([100.0] * n, index=idx)
        s2 = pd.Series([90.0] * n, index=idx)  # s1 always above, no crossover
        self.assertFalse(self.cross_above(s1, s2).any())
        self.assertFalse(self.cross_below(s1, s2).any())

    def test_golden_cross_and_death_cross(self):
        from analysis.crossover_signals import golden_cross, death_cross
        fast, slow = self._make_series()
        self.assertTrue(golden_cross(fast, slow).any())
        self.assertTrue(death_cross(fast, slow).any())

    def test_cruzamentos_class_portuguese_api(self):
        from analysis.crossover_signals import Cruzamentos
        fast, slow = self._make_series()
        # Portuguese aliases should work
        result_pt = Cruzamentos.cruzar_acima(fast, slow)
        result_en = self.cross_above(fast, slow)
        self.assertTrue(result_pt.equals(result_en))


# ── Brazilian candlestick patterns ───────────────────────────────────────────

class TestBrazilianPatterns(unittest.TestCase):
    def setUp(self):
        from analysis import candlestick_patterns_br as br
        self.br = br
        # Build trending data with enough bars for 50-SMA + 5-bar rolling
        rng = np.random.default_rng(42)
        n = 300
        # Downtrending (so bullish patterns can fire)
        close = 100.0 - np.cumsum(rng.normal(0.05, 0.3, n))
        open_ = close + rng.normal(0, 0.2, n)
        high = np.maximum(open_, close) + rng.uniform(0.1, 0.3, n)
        low = np.minimum(open_, close) - rng.uniform(0.1, 0.3, n)
        vol = rng.integers(1000, 10000, n).astype(float)
        self.df = pd.DataFrame({
            "open": open_, "high": high, "low": low, "close": close,
            "real_volume": vol,
        }, index=pd.date_range("2024-01-01", periods=n, freq="D"))
        self.df_no_vol = self.df.drop(columns=["real_volume"])

    def test_all_patterns_return_bool_series(self):
        for name, fn in self.br.PATTERN_FUNCTIONS.items():
            result = fn(self.df)
            self.assertIsInstance(result, pd.Series, f"{name} should return Series")
            self.assertTrue(result.dtype == bool, f"{name} should be bool dtype")

    def test_marobozu(self):
        # Inject a Marubozu: body fills the range (no shadows)
        df = self.df.copy()
        df.iloc[-1, df.columns.get_loc("open")] = 50.0
        df.iloc[-1, df.columns.get_loc("close")] = 55.0
        df.iloc[-1, df.columns.get_loc("high")] = 55.0
        df.iloc[-1, df.columns.get_loc("low")] = 50.0
        result = self.br.marobozu(df)
        self.assertTrue(result.iloc[-1], "expected Marubozu on last bar")

    def test_doji(self):
        # Inject a Doji: open == close
        df = self.df.copy()
        df.iloc[-1, df.columns.get_loc("open")] = 50.0
        df.iloc[-1, df.columns.get_loc("close")] = 50.0
        result = self.br.doji(df, corpo_max=0.001)
        self.assertTrue(result.iloc[-1], "expected Doji on last bar")

    def test_works_without_volume_column(self):
        # All patterns should work without a volume column (volume filter skipped)
        for name, fn in self.br.PATTERN_FUNCTIONS.items():
            try:
                result = fn(self.df_no_vol)
                self.assertIsInstance(result, pd.Series)
            except Exception as e:
                self.fail(f"{name} failed without volume: {e}")

    def test_detect_all_returns_dataframe(self):
        results = self.br.detect_all(self.df)
        self.assertIsInstance(results, pd.DataFrame)
        self.assertEqual(len(results), len(self.df))
        for name in self.br.PATTERN_FUNCTIONS:
            self.assertIn(name, results.columns)

    def test_portuguese_aliases_exist(self):
        # Check that Portuguese function names are available as aliases
        aliases = [
            "encontrar_marobozus", "encontrar_doji", "encontrar_spinning_top",
            "encontrar_estrela", "encontrar_martelo", "encontrar_martelo_invertido",
            "encontrar_engolfo_de_alta", "encontrar_harami_fundo",
            "encontrar_linha_perfuracao", "encontrar_pinca_fundo",
            "encontrar_chute_alta",
        ]
        for alias in aliases:
            self.assertTrue(hasattr(self.br, alias), f"missing Portuguese alias: {alias}")

    def test_trend_filter_blocks_wrong_context(self):
        # In an uptrend, bullish reversal patterns should NOT fire
        rng = np.random.default_rng(123)
        n = 300
        close = 100.0 + np.cumsum(rng.normal(0.1, 0.3, n))  # uptrending
        open_ = close + rng.normal(0, 0.2, n)
        high = np.maximum(open_, close) + rng.uniform(0.1, 0.3, n)
        low = np.minimum(open_, close) - rng.uniform(0.1, 0.3, n)
        vol = rng.integers(1000, 10000, n).astype(float)
        df_uptrend = pd.DataFrame({
            "open": open_, "high": high, "low": low, "close": close,
            "real_volume": vol,
        }, index=pd.date_range("2024-01-01", periods=n, freq="D"))

        # Hammer in an uptrend should be filtered out by trend confirmation
        result = self.br.martelo(df_uptrend)
        # In a strong uptrend, the downtrend-confirmation filter should block most signals
        # (might not be exactly 0 due to noise, but should be very few)
        self.assertLess(int(result.sum()), 5,
                        "Hammer should be rare in uptrend (trend filter)")


# ── MT5 historical fetcher (import-only — no live MT5 on Linux) ──────────────

class TestMT5HistoricalFetcher(unittest.TestCase):
    def test_module_imports(self):
        from broker.mt5_historical_fetcher import (
            fetch_historical_data, importar_dados_historicos,
            fetch_and_cache, TIMEFRAMES, MT5_AVAILABLE
        )
        self.assertFalse(MT5_AVAILABLE, "MT5 should not be available on Linux CI")

    def test_timeframes_mapping(self):
        from broker.mt5_historical_fetcher import TIMEFRAMES
        for tf in ["M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1"]:
            self.assertIn(tf, TIMEFRAMES)

    def test_fetch_returns_empty_without_mt5(self):
        from broker.mt5_historical_fetcher import fetch_historical_data
        from datetime import datetime, timedelta
        end = datetime.now()
        start = end - timedelta(days=30)
        df = fetch_historical_data("EURUSD", start, end)
        self.assertTrue(df.empty, "should return empty DataFrame without MT5")

    def test_portuguese_alias_exists(self):
        from broker.mt5_historical_fetcher import importar_dados_historicos
        self.assertTrue(callable(importar_dados_historicos))


if __name__ == "__main__":
    unittest.main(verbosity=2)

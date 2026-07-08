# tests/test_ported_indicators.py — Smoke tests for indicators ported from MQL5
# =============================================================================
# Verifies the ported indicators from geraked/metatrader5 produce sane output
# shapes, warmup behavior, and signal properties. Run with:
#
#   python tests/test_ported_indicators.py
#
# Or via pytest (after installing it):
#
#   pytest tests/test_ported_indicators.py -v
#
# Each test is self-contained — no fixtures, no shared state. Failures print
# the indicator name and the assertion that failed.
# =============================================================================

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Make the project importable when run directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.supertrend import compute as supertrend_compute
from analysis.utbot_alerts import compute as utbot_compute
from analysis.andean_oscillator import compute as andean_compute
from analysis.nadaraya_watson_envelope import compute as nwe_compute
from analysis.daily_high_low import compute as dhl_compute
from analysis.chandelier_exit import compute as chandelier_compute
from analysis.atr_sl_finder import compute as asf_compute


def _synthetic_ohlc(n=300, seed=42):
    """Synthetic OHLC series with a sine + trend + noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    close = 1.0850 + 0.0050 * np.sin(t / 15.0) + 0.00002 * t + rng.normal(0, 0.0002, n)
    high = close + 0.0005
    low = close - 0.0005
    open_ = close + rng.normal(0, 0.0001, n)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def _square_wave_ohlc(n=300, seed=42):
    """Sharp square-wave price for testing signal-flip detection."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    sig = np.where(np.sin(t / 20.0) > 0, 1.0900, 1.0800)
    close = sig + rng.normal(0, 0.0002, n)
    high = close + 0.0005
    low = close - 0.0005
    open_ = close - 0.0001
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


# ── SuperTrend ───────────────────────────────────────────────────────────────

class TestSuperTrend(unittest.TestCase):
    def test_columns_added(self):
        out = supertrend_compute(_synthetic_ohlc(), period=10, multiplier=3.0)
        for col in ("supertrend", "st_trend", "st_color"):
            self.assertIn(col, out.columns, f"missing {col}")

    def test_warmup_nan(self):
        out = supertrend_compute(_synthetic_ohlc(), period=10, multiplier=3.0)
        # First 10 rows should be NaN (ATR warmup)
        self.assertEqual(out["supertrend"].isna().sum(), 10,
                         f"expected 10 warmup NaNs, got {out['supertrend'].isna().sum()}")

    def test_trend_values(self):
        out = supertrend_compute(_synthetic_ohlc(), period=10, multiplier=3.0)
        valid = out["st_trend"].unique()
        for v in (-1, 0, 1):
            self.assertIn(v, valid, f"expected trend value {v} in {valid}")

    def test_color_consistency(self):
        out = supertrend_compute(_synthetic_ohlc(), period=10, multiplier=3.0)
        valid = out.dropna(subset=["supertrend"])
        for _, row in valid.iterrows():
            expected = "green" if row["st_trend"] == 1 else "red"
            self.assertEqual(row["st_color"], expected)


# ── UTBot Alerts ─────────────────────────────────────────────────────────────

class TestUTBotAlerts(unittest.TestCase):
    def test_columns_added(self):
        out = utbot_compute(_synthetic_ohlc(), atr_coef=2.0, atr_len=1)
        for col in ("ut_trail", "ut_bull_arrow", "ut_bear_arrow", "ut_signal"):
            self.assertIn(col, out.columns)

    def test_signals_on_oscillation(self):
        out = utbot_compute(_synthetic_ohlc(), atr_coef=2.0, atr_len=1)
        total_signals = int((out["ut_signal"] != 0).sum())
        self.assertGreater(total_signals, 0, "expected at least one signal on oscillating data")

    def test_arrow_magnitude(self):
        out = utbot_compute(_synthetic_ohlc(), atr_coef=2.0, atr_len=1)
        # Bull arrows should be below low; bear arrows should be above high
        bull_bars = out[out["ut_bull_arrow"] != 0]
        for _, row in bull_bars.iterrows():
            self.assertLess(row["ut_bull_arrow"], row["low"],
                            "bull arrow should plot below low")
        bear_bars = out[out["ut_bear_arrow"] != 0]
        for _, row in bear_bars.iterrows():
            self.assertGreater(row["ut_bear_arrow"], row["high"],
                               "bear arrow should plot above high")


# ── Andean Oscillator ────────────────────────────────────────────────────────

class TestAndeanOscillator(unittest.TestCase):
    def test_columns_added(self):
        out = andean_compute(_synthetic_ohlc(), length=50, signal_length=9)
        for col in ("ao_bull", "ao_bear", "ao_signal", "ao_phase"):
            self.assertIn(col, out.columns)

    def test_warmup_length(self):
        out = andean_compute(_synthetic_ohlc(), length=50, signal_length=9)
        self.assertEqual(out["ao_bull"].isna().sum(), 50,
                         "expected 50 warmup rows")

    def test_phase_values(self):
        out = andean_compute(_synthetic_ohlc(), length=50, signal_length=9)
        valid = set(out["ao_phase"].unique())
        self.assertTrue(valid.issubset({-1, 0, 1}),
                        f"phase values must be -1/0/1, got {valid}")


# ── Nadaraya-Watson Envelope ─────────────────────────────────────────────────

class TestNadarayaWatsonEnvelope(unittest.TestCase):
    def test_columns_added(self):
        out = nwe_compute(_synthetic_ohlc(), band_width=8.0, multiplier=3.0, window_size=50)
        for col in ("nwe_mid", "nwe_upper", "nwe_lower", "nwe_pos"):
            self.assertIn(col, out.columns)

    def test_band_ordering(self):
        out = nwe_compute(_synthetic_ohlc(), band_width=8.0, multiplier=3.0, window_size=50)
        valid = out.dropna(subset=["nwe_upper", "nwe_lower"])
        self.assertTrue((valid["nwe_upper"] >= valid["nwe_mid"]).all(),
                        "upper must be >= mid")
        self.assertTrue((valid["nwe_lower"] <= valid["nwe_mid"]).all(),
                        "lower must be <= mid")

    def test_mid_tracks_close(self):
        out = nwe_compute(_synthetic_ohlc(), band_width=8.0, multiplier=3.0, window_size=50)
        valid = out.dropna(subset=["nwe_mid"])
        corr = float(np.corrcoef(valid["nwe_mid"], valid["close"])[0, 1])
        self.assertGreater(corr, 0.5, f"mid should track close, corr={corr}")

    def test_position_values(self):
        out = nwe_compute(_synthetic_ohlc(), band_width=8.0, multiplier=3.0, window_size=50)
        valid = set(out["nwe_pos"].unique())
        self.assertTrue(valid.issubset({-1, 0, 1}),
                        f"position values must be -1/0/1, got {valid}")


# ── Daily High/Low ───────────────────────────────────────────────────────────

class TestDailyHighLow(unittest.TestCase):
    def test_columns_added(self):
        out = dhl_compute(_synthetic_ohlc(72), previous=True, price_mode="lowhigh")
        for col in ("dhl_high", "dhl_low"):
            self.assertIn(col, out.columns)

    def test_first_day_nan(self):
        # With previous=True, the first day has no previous → NaN
        df = _synthetic_ohlc(72)  # 3 days of hourly bars
        out = dhl_compute(df, previous=True, price_mode="lowhigh")
        day1 = out.loc["2024-01-01"]
        self.assertTrue(day1["dhl_high"].isna().all(),
                        "day 1 should be NaN with previous=True")

    def test_day2_constant_level(self):
        df = _synthetic_ohlc(72)
        out = dhl_compute(df, previous=True, price_mode="lowhigh")
        day2 = out.loc["2024-01-02"]
        self.assertEqual(day2["dhl_high"].nunique(), 1,
                         "day 2 should have constant level (previous day's high)")


# ── Chandelier Exit ──────────────────────────────────────────────────────────

class TestChandelierExit(unittest.TestCase):
    def test_columns_added(self):
        out = chandelier_compute(_square_wave_ohlc(), atr_period=1, atr_mult=0.75)
        for col in ("ce_long_stop", "ce_short_stop", "ce_dir",
                    "ce_buy_signal", "ce_sell_signal"):
            self.assertIn(col, out.columns)

    def test_signal_flips_on_square_wave(self):
        out = chandelier_compute(_square_wave_ohlc(), atr_period=1, atr_mult=0.75)
        total_signals = int((out["ce_buy_signal"] != 0).sum() +
                            (out["ce_sell_signal"] != 0).sum())
        self.assertGreater(total_signals, 0,
                           "square wave should produce at least one flip")

    def test_dir_values(self):
        out = chandelier_compute(_square_wave_ohlc(), atr_period=1, atr_mult=0.75)
        valid = set(out["ce_dir"].unique())
        self.assertTrue(valid.issubset({-1, 0, 1}))


# ── ATR SL Finder ────────────────────────────────────────────────────────────

class TestAtrSlFinder(unittest.TestCase):
    def test_columns_added(self):
        out = asf_compute(_synthetic_ohlc(), length=14, multiplier=1.5)
        for col in ("atr_sl_upper", "atr_sl_lower", "atr_sl_ma"):
            self.assertIn(col, out.columns)

    def test_causal_warmup(self):
        out = asf_compute(_synthetic_ohlc(), length=14, multiplier=1.5, causal=True)
        # First 13 rows should be NaN (warmup for SMA-14)
        self.assertEqual(out["atr_sl_upper"].isna().sum(), 13,
                         "expected 13 warmup rows in causal mode")

    def test_band_placement(self):
        out = asf_compute(_synthetic_ohlc(), length=14, multiplier=1.5, causal=True)
        valid = out.dropna(subset=["atr_sl_upper", "atr_sl_lower"])
        self.assertTrue((valid["atr_sl_upper"] > valid["high"]).all(),
                        "upper must be above high")
        self.assertTrue((valid["atr_sl_lower"] < valid["low"]).all(),
                        "lower must be below low")


# ── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main(verbosity=2)

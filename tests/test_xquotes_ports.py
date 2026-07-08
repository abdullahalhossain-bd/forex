# tests/test_xquotes_ports.py — Tests for xquotes_history ports
# =============================================================================
# Verifies the compressed storage module ported from
# https://github.com/NewYaroslav/xquotes_history (C++ header-only library).
#
# Run: python tests/test_xquotes_ports.py
# =============================================================================

import sys
import unittest
from pathlib import Path
import tempfile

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


def _make_day_candles(day_timestamp, n_minutes=1440, seed=42):
    """Generate synthetic candle data for one day."""
    rng = np.random.default_rng(seed)
    timestamps = [day_timestamp + m * 60 for m in range(n_minutes)]
    closes = 1.0850 + rng.normal(0, 0.0005, n_minutes)
    opens = closes + rng.normal(0, 0.0001, n_minutes)
    highs = np.maximum(opens, closes) + rng.uniform(0.0001, 0.0003, n_minutes)
    lows = np.minimum(opens, closes) - rng.uniform(0.0001, 0.0003, n_minutes)
    volumes = rng.integers(100, 10000, n_minutes)
    df = pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": volumes,
    }, index=pd.to_datetime(timestamps, unit='s', utc=True))
    return df, closes


# ── Price conversion helpers ─────────────────────────────────────────────────

class TestPriceConversion(unittest.TestCase):
    def test_price_to_uint_round_trip(self):
        from data.compressed_storage import _price_to_uint, _uint_to_price
        for price in [1.08500, 1.08501, 150.123, 0.99999, 1.00000]:
            uint_val = _price_to_uint(price)
            restored = _uint_to_price(uint_val)
            self.assertAlmostEqual(price, restored, places=5)

    def test_zero_price_means_missing(self):
        from data.compressed_storage import _price_to_uint
        self.assertEqual(_price_to_uint(0.0), 0)


# ── Timestamp helpers ────────────────────────────────────────────────────────

class TestTimestampHelpers(unittest.TestCase):
    def test_day_key_round_trip(self):
        from data.compressed_storage import _timestamp_to_day_key, _day_key_to_timestamp
        ts = 1705276800  # 2024-01-15 00:00 UTC
        day_key = _timestamp_to_day_key(ts)
        self.assertEqual(_day_key_to_timestamp(day_key), ts)

    def test_minute_of_day(self):
        from data.compressed_storage import _timestamp_to_minute_of_day
        # 00:00 → minute 0
        self.assertEqual(_timestamp_to_minute_of_day(1705276800), 0)
        # 01:00 → minute 60
        self.assertEqual(_timestamp_to_minute_of_day(1705276800 + 3600), 60)
        # 23:59 → minute 1439
        self.assertEqual(_timestamp_to_minute_of_day(1705276800 + 86340), 1439)


# ── CompressedQuoteStorage ───────────────────────────────────────────────────

class TestCompressedQuoteStorage(unittest.TestCase):
    def setUp(self):
        from data.compressed_storage import CompressedQuoteStorage, PRICE_OHLC, USE_COMPRESSION
        self.StorageClass = CompressedQuoteStorage
        self.PRICE_OHLC = PRICE_OHLC
        self.USE_COMPRESSION = USE_COMPRESSION
        self.day_ts = 1705276800  # 2024-01-15 00:00 UTC
        self.df, self.closes = _make_day_candles(self.day_ts)

    def test_write_and_read_single_candle(self):
        with tempfile.TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "EURUSD.qhs4"
            storage = self.StorageClass(filepath, self.PRICE_OHLC, self.USE_COMPRESSION)
            storage.write_day(self.day_ts, self.df)

            # Read candle at noon (minute 720)
            noon_ts = self.day_ts + 720 * 60
            candle = storage.get_candle(noon_ts)
            self.assertIsNotNone(candle)
            self.assertIn("open", candle)
            self.assertIn("close", candle)
            self.assertAlmostEqual(candle["close"], self.closes[720], places=5)

    def test_write_and_read_full_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "EURUSD.qhs4"
            storage = self.StorageClass(filepath, self.PRICE_OHLC, self.USE_COMPRESSION)
            storage.write_day(self.day_ts, self.df)

            day_df = storage.get_day(self.day_ts)
            self.assertIsNotNone(day_df)
            self.assertGreater(len(day_df), 0)
            self.assertIn("close", day_df.columns)

    def test_missing_day_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "EURUSD.qhs4"
            storage = self.StorageClass(filepath, self.PRICE_OHLC, self.USE_COMPRESSION)
            storage.write_day(self.day_ts, self.df)

            # Query a different day
            other_day = self.day_ts + 86400
            self.assertIsNone(storage.get_candle(other_day + 3600))
            self.assertIsNone(storage.get_day(other_day))

    def test_get_num_days(self):
        with tempfile.TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "EURUSD.qhs4"
            storage = self.StorageClass(filepath, self.PRICE_OHLC, self.USE_COMPRESSION)
            self.assertEqual(storage.get_num_days(), 0)
            storage.write_day(self.day_ts, self.df)
            self.assertEqual(storage.get_num_days(), 1)

    def test_get_min_max_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "EURUSD.qhs4"
            storage = self.StorageClass(filepath, self.PRICE_OHLC, self.USE_COMPRESSION)
            storage.write_day(self.day_ts, self.df)
            # Write a second day
            day2_ts = self.day_ts + 86400
            df2, _ = _make_day_candles(day2_ts, seed=99)
            storage.write_day(day2_ts, df2)

            mn, mx = storage.get_min_max_day_timestamp()
            self.assertEqual(mn, self.day_ts)
            self.assertEqual(mx, day2_ts)

    def test_file_size_is_reasonable(self):
        """Compressed file should be much smaller than raw CSV."""
        with tempfile.TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "EURUSD.qhs4"
            storage = self.StorageClass(filepath, self.PRICE_OHLC, self.USE_COMPRESSION)
            storage.write_day(self.day_ts, self.df)
            file_size = storage.get_file_size()
            # 1440 candles × 4 prices × 4 bytes = 23040 bytes raw
            # Compressed should be smaller
            self.assertGreater(file_size, 0)
            self.assertLess(file_size, 23040)  # compressed < raw

    def test_no_compression_mode(self):
        """Storage should work without compression too."""
        from data.compressed_storage import NO_COMPRESSION
        with tempfile.TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "EURUSD.qhs4"
            storage = self.StorageClass(filepath, self.PRICE_OHLC, NO_COMPRESSION)
            storage.write_day(self.day_ts, self.df)
            candle = storage.get_candle(self.day_ts + 3600)
            self.assertIsNotNone(candle)


# ── MultiSymbolStorage ───────────────────────────────────────────────────────

class TestMultiSymbolStorage(unittest.TestCase):
    def setUp(self):
        from data.compressed_storage import MultiSymbolStorage, PRICE_OHLC, USE_COMPRESSION
        self.MultiClass = MultiSymbolStorage
        self.PRICE_OHLC = PRICE_OHLC
        self.USE_COMPRESSION = USE_COMPRESSION
        self.day_ts = 1705276800
        self.df, _ = _make_day_candles(self.day_ts)

    def test_multi_symbol_write_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            multi = self.MultiClass(Path(tmp), self.PRICE_OHLC, self.USE_COMPRESSION)
            multi.write_day("EURUSD", self.day_ts, self.df)
            multi.write_day("GBPUSD", self.day_ts, self.df * 1.2)

            c1 = multi.get_candle("EURUSD", self.day_ts + 3600)
            c2 = multi.get_candle("GBPUSD", self.day_ts + 3600)
            self.assertIsNotNone(c1)
            self.assertIsNotNone(c2)
            self.assertNotEqual(c1["close"], c2["close"])

    def test_get_symbols(self):
        with tempfile.TemporaryDirectory() as tmp:
            multi = self.MultiClass(Path(tmp), self.PRICE_OHLC, self.USE_COMPRESSION)
            multi.write_day("EURUSD", self.day_ts, self.df)
            multi.write_day("GBPUSD", self.day_ts, self.df)
            symbols = multi.get_symbols()
            self.assertIn("EURUSD", symbols)
            self.assertIn("GBPUSD", symbols)

    def test_get_min_max_across_symbols(self):
        with tempfile.TemporaryDirectory() as tmp:
            multi = self.MultiClass(Path(tmp), self.PRICE_OHLC, self.USE_COMPRESSION)
            multi.write_day("EURUSD", self.day_ts, self.df)
            day2 = self.day_ts + 86400
            df2, _ = _make_day_candles(day2, seed=99)
            multi.write_day("GBPUSD", day2, df2)

            mn, mx = multi.get_min_max_day_timestamp()
            self.assertEqual(mn, self.day_ts)
            self.assertEqual(mx, day2)


# ── Constants ────────────────────────────────────────────────────────────────

class TestConstants(unittest.TestCase):
    def test_price_modes(self):
        from data.compressed_storage import PRICE_CLOSE, PRICE_OHLC, PRICE_OHLCV
        self.assertEqual(PRICE_CLOSE, 1)
        self.assertEqual(PRICE_OHLC, 4)
        self.assertEqual(PRICE_OHLCV, 5)

    def test_compression_modes(self):
        from data.compressed_storage import NO_COMPRESSION, USE_COMPRESSION
        self.assertEqual(NO_COMPRESSION, 0)
        self.assertEqual(USE_COMPRESSION, 1)

    def test_constants_match_cpp_original(self):
        from data.compressed_storage import PRICE_MULTIPLIER, MINUTES_IN_DAY
        self.assertEqual(PRICE_MULTIPLIER, 100000.0)
        self.assertEqual(MINUTES_IN_DAY, 1440)


if __name__ == "__main__":
    unittest.main(verbosity=2)

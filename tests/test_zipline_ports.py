# tests/test_zipline_ports.py — Tests for zipline ports
# =============================================================================
# Verifies the trading controls module ported from
# https://github.com/quantopian/zipline
#
# Run: python tests/test_zipline_ports.py
# =============================================================================

import sys
import unittest
from pathlib import Path
from datetime import datetime, timezone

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


class TestMaxOrderCount(unittest.TestCase):
    def setUp(self):
        from risk.trading_controls import MaxOrderCount, PortfolioState, TradingControlViolation
        self.Control = MaxOrderCount
        self.Portfolio = PortfolioState
        self.Violation = TradingControlViolation
        self.now = datetime.now(timezone.utc)

    def test_allows_under_limit(self):
        c = self.Control(max_count=5)
        p = self.Portfolio()
        for i in range(5):
            self.assertTrue(c.validate("EURUSD", 100, p, current_time=self.now))

    def test_blocks_over_limit(self):
        c = self.Control(max_count=3)
        p = self.Portfolio()
        for i in range(3):
            c.validate("EURUSD", 100, p, current_time=self.now)
        with self.assertRaises(self.Violation):
            c.validate("EURUSD", 100, p, current_time=self.now)

    def test_resets_daily(self):
        c = self.Control(max_count=2)
        p = self.Portfolio()
        day1 = datetime(2024, 1, 15, 10, 0, tzinfo=timezone.utc)
        day2 = datetime(2024, 1, 16, 10, 0, tzinfo=timezone.utc)
        c.validate("EURUSD", 100, p, current_time=day1)
        c.validate("EURUSD", 100, p, current_time=day1)
        # Next day — counter resets
        c.validate("EURUSD", 100, p, current_time=day2)
        self.assertTrue(True)  # no exception


class TestMaxOrderSize(unittest.TestCase):
    def setUp(self):
        from risk.trading_controls import MaxOrderSize, PortfolioState, TradingControlViolation
        self.Control = MaxOrderSize
        self.Portfolio = PortfolioState
        self.Violation = TradingControlViolation

    def test_allows_within_shares(self):
        c = self.Control(max_shares=1000)
        self.assertTrue(c.validate("EURUSD", 500, self.Portfolio()))

    def test_blocks_over_shares(self):
        c = self.Control(max_shares=1000)
        with self.assertRaises(self.Violation):
            c.validate("EURUSD", 1500, self.Portfolio())

    def test_blocks_over_notional(self):
        c = self.Control(max_notional=50000)
        with self.assertRaises(self.Violation):
            c.validate("EURUSD", 100000, self.Portfolio(), current_price=1.085)

    def test_allows_within_notional(self):
        c = self.Control(max_notional=50000)
        self.assertTrue(c.validate("EURUSD", 1000, self.Portfolio(), current_price=1.085))

    def test_requires_at_least_one_param(self):
        with self.assertRaises(ValueError):
            self.Control()


class TestMaxPositionSize(unittest.TestCase):
    def setUp(self):
        from risk.trading_controls import MaxPositionSize, PortfolioState, TradingControlViolation
        self.Control = MaxPositionSize
        self.Portfolio = PortfolioState
        self.Violation = TradingControlViolation

    def test_allows_within_limit(self):
        c = self.Control(max_shares=1000)
        p = self.Portfolio(positions={"EURUSD": 500})
        self.assertTrue(c.validate("EURUSD", 200, p))

    def test_blocks_over_limit(self):
        c = self.Control(max_shares=1000)
        p = self.Portfolio(positions={"EURUSD": 800})
        with self.assertRaises(self.Violation):
            c.validate("EURUSD", 300, p)

    def test_notional_check(self):
        c = self.Control(max_notional=10000)
        p = self.Portfolio(positions={"EURUSD": 5000})
        with self.assertRaises(self.Violation):
            c.validate("EURUSD", 5000, p, current_price=1.085)


class TestLongOnly(unittest.TestCase):
    def setUp(self):
        from risk.trading_controls import LongOnly, PortfolioState, TradingControlViolation
        self.Control = LongOnly
        self.Portfolio = PortfolioState
        self.Violation = TradingControlViolation

    def test_allows_buy(self):
        c = self.Control()
        self.assertTrue(c.validate("EURUSD", 100, self.Portfolio()))

    def test_blocks_short(self):
        c = self.Control()
        p = self.Portfolio(positions={"EURUSD": 500})
        with self.assertRaises(self.Violation):
            c.validate("EURUSD", -600, p)

    def test_allows_partial_sell(self):
        c = self.Control()
        p = self.Portfolio(positions={"EURUSD": 500})
        self.assertTrue(c.validate("EURUSD", -300, p))


class TestTradingControlsContainer(unittest.TestCase):
    def setUp(self):
        from risk.trading_controls import (TradingControls, MaxOrderCount,
                                           MaxPositionSize, LongOnly, PortfolioState)
        self.Controls = TradingControls
        self.MaxOrderCount = MaxOrderCount
        self.MaxPositionSize = MaxPositionSize
        self.LongOnly = LongOnly
        self.Portfolio = PortfolioState

    def test_multiple_controls(self):
        controls = self.Controls()
        controls.add(self.MaxPositionSize(max_shares=1000))
        controls.add(self.LongOnly())
        p = self.Portfolio(positions={"EURUSD": 500})
        self.assertTrue(controls.validate("EURUSD", 200, p))

    def test_violation_stops_execution(self):
        controls = self.Controls()
        controls.add(self.LongOnly())
        p = self.Portfolio(positions={"EURUSD": 500})
        from risk.trading_controls import TradingControlViolation
        with self.assertRaises(TradingControlViolation):
            controls.validate("EURUSD", -600, p)

    def test_list_controls(self):
        controls = self.Controls()
        controls.add(self.MaxOrderCount(max_count=10))
        controls.add(self.LongOnly())
        names = controls.list_controls()
        self.assertIn("MaxOrderCount", names)
        self.assertIn("LongOnly", names)

    def test_log_mode_no_exception(self):
        controls = self.Controls()
        controls.add(self.LongOnly(on_error="log"))
        p = self.Portfolio(positions={"EURUSD": 500})
        # Should not raise — just log and return
        result = controls.validate("EURUSD", -600, p)
        # In log mode, the control returns False but the container
        # continues to the next control. If all use log mode, returns True.
        self.assertTrue(result)


if __name__ == "__main__":
    unittest.main(verbosity=2)

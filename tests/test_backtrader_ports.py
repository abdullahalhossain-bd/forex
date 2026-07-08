# tests/test_backtrader_ports.py — Tests for backtrader ports
# =============================================================================
# Verifies the trade analyzer module ported from
# https://github.com/mementum/backtrader
#
# Run: python tests/test_backtrader_ports.py
# =============================================================================

import sys
import unittest
from pathlib import Path

import numpy as np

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


class TestTradeAnalyzer(unittest.TestCase):
    def setUp(self):
        from backtest.trade_analyzer import TradeAnalyzer, TradeRecord
        self.Analyzer = TradeAnalyzer
        self.Record = TradeRecord
        self.trades = [
            TradeRecord(pnl=50, direction="long", holding_bars=5),
            TradeRecord(pnl=-30, direction="short", holding_bars=3),
            TradeRecord(pnl=80, direction="long", holding_bars=8),
            TradeRecord(pnl=20, direction="long", holding_bars=2),
            TradeRecord(pnl=-15, direction="short", holding_bars=4),
            TradeRecord(pnl=60, direction="long", holding_bars=6),
        ]

    def test_total_closed(self):
        a = self.Analyzer()
        for t in self.trades:
            a.add_trade(t)
        s = a.get_analysis()
        self.assertEqual(s["total"]["closed"], 6)

    def test_won_lost_count(self):
        a = self.Analyzer()
        for t in self.trades:
            a.add_trade(t)
        s = a.get_analysis()
        self.assertEqual(s["won"]["count"], 4)
        self.assertEqual(s["lost"]["count"], 2)

    def test_net_pnl(self):
        a = self.Analyzer()
        for t in self.trades:
            a.add_trade(t)
        s = a.get_analysis()
        self.assertAlmostEqual(s["pnl"]["net"]["total"], 165.0, places=2)

    def test_streaks(self):
        a = self.Analyzer()
        for t in self.trades:
            a.add_trade(t)
        s = a.get_analysis()
        self.assertGreater(s["streak"]["won"]["longest"], 0)

    def test_long_short_breakdown(self):
        a = self.Analyzer()
        for t in self.trades:
            a.add_trade(t)
        s = a.get_analysis()
        self.assertEqual(s["long"]["count"], 4)
        self.assertEqual(s["short"]["count"], 2)
        self.assertEqual(s["long"]["won"], 4)
        self.assertEqual(s["short"]["lost"], 2)

    def test_holding_length(self):
        a = self.Analyzer()
        for t in self.trades:
            a.add_trade(t)
        s = a.get_analysis()
        self.assertEqual(s["length"]["max"], 8)
        self.assertEqual(s["length"]["min"], 2)
        self.assertAlmostEqual(s["length"]["average"], 28/6, places=1)

    def test_won_max(self):
        a = self.Analyzer()
        for t in self.trades:
            a.add_trade(t)
        s = a.get_analysis()
        self.assertEqual(s["won"]["max"], 80.0)

    def test_lost_max(self):
        a = self.Analyzer()
        for t in self.trades:
            a.add_trade(t)
        s = a.get_analysis()
        self.assertEqual(s["lost"]["max"], -30.0)

    def test_empty_analyzer(self):
        a = self.Analyzer()
        s = a.get_analysis()
        self.assertEqual(s["total"]["closed"], 0)
        self.assertEqual(s["won"]["count"], 0)
        self.assertEqual(s["lost"]["count"], 0)

    def test_from_list(self):
        trade_dicts = [
            {"pnl": 10, "direction": "long", "holding_bars": 3},
            {"pnl": -5, "direction": "short", "holding_bars": 2},
        ]
        a = self.Analyzer.from_list(trade_dicts)
        s = a.get_analysis()
        self.assertEqual(s["total"]["closed"], 2)
        self.assertEqual(s["won"]["count"], 1)
        self.assertEqual(s["lost"]["count"], 1)

    def test_summary_string(self):
        a = self.Analyzer()
        for t in self.trades:
            a.add_trade(t)
        summary = a.summary()
        self.assertIsInstance(summary, str)
        self.assertIn("TRADE ANALYSIS", summary)
        self.assertIn("Win Rate", summary)

    def test_single_trade(self):
        a = self.Analyzer()
        a.add_trade(self.Record(pnl=100, direction="long", holding_bars=1))
        s = a.get_analysis()
        self.assertEqual(s["total"]["closed"], 1)
        self.assertEqual(s["won"]["count"], 1)
        self.assertEqual(s["won"]["max"], 100.0)

    def test_all_losses(self):
        a = self.Analyzer()
        for _ in range(5):
            a.add_trade(self.Record(pnl=-10, direction="short", holding_bars=2))
        s = a.get_analysis()
        self.assertEqual(s["won"]["count"], 0)
        self.assertEqual(s["lost"]["count"], 5)
        self.assertEqual(s["streak"]["lost"]["longest"], 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)

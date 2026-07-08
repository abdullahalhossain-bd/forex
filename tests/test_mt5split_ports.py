# tests/test_mt5split_ports.py — Tests for mt5-trade-split-manager ports
# =============================================================================
# Verifies the order split manager ported from
# https://github.com/codedpro/mt5-trade-split-manager
#
# Run: python tests/test_mt5split_ports.py
# =============================================================================

import sys
import unittest
from pathlib import Path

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


class TestDefaultVolumeSplit(unittest.TestCase):
    def test_single_level(self):
        from risk.order_split_manager import default_volume_split
        self.assertEqual(default_volume_split(1), [1.0])

    def test_five_levels(self):
        from risk.order_split_manager import default_volume_split
        split = default_volume_split(5)
        self.assertEqual(split[0], 0.60)
        self.assertTrue(all(s == 0.10 for s in split[1:]))
        self.assertAlmostEqual(sum(split), 1.0)

    def test_three_levels(self):
        from risk.order_split_manager import default_volume_split
        split = default_volume_split(3)
        self.assertEqual(split[0], 0.60)
        self.assertEqual(split[1], 0.20)
        self.assertEqual(split[2], 0.20)

    def test_zero_returns_empty(self):
        from risk.order_split_manager import default_volume_split
        self.assertEqual(default_volume_split(0), [])


class TestValidateVolumeSplit(unittest.TestCase):
    def test_valid_split(self):
        from risk.order_split_manager import validate_volume_split
        self.assertTrue(validate_volume_split([0.6, 0.2, 0.2], 3))

    def test_wrong_length(self):
        from risk.order_split_manager import validate_volume_split
        self.assertFalse(validate_volume_split([0.5, 0.5], 3))

    def test_negative_entry(self):
        from risk.order_split_manager import validate_volume_split
        self.assertFalse(validate_volume_split([1.5, -0.5], 2))

    def test_all_zero(self):
        from risk.order_split_manager import validate_volume_split
        self.assertFalse(validate_volume_split([0, 0], 2))

    def test_sum_not_one(self):
        from risk.order_split_manager import validate_volume_split
        self.assertFalse(validate_volume_split([0.5, 0.3], 2))  # sum=0.8


class TestOrderSplitManager(unittest.TestCase):
    def setUp(self):
        from risk.order_split_manager import OrderSplitManager
        self.Manager = OrderSplitManager
        self.manager = OrderSplitManager()

    def test_create_split_order(self):
        group = self.manager.create_split_order(
            symbol="EURUSD", direction="BUY", entry_price=1.085,
            stop_loss=1.082, lot_size=1.0,
            tp_levels=[1.088, 1.091, 1.094, 1.097, 1.100],
        )
        self.assertEqual(len(group.positions), 5)
        self.assertEqual(group.direction, "BUY")
        self.assertAlmostEqual(group.positions[0].volume, 0.60, places=2)

    def test_custom_volume_split(self):
        group = self.manager.create_split_order(
            symbol="XAUUSD", direction="SELL", entry_price=4100,
            stop_loss=4150, lot_size=2.0,
            tp_levels=[4080, 4060, 4040],
            volume_split=[0.5, 0.3, 0.2],
        )
        self.assertAlmostEqual(group.positions[0].volume, 1.0, places=2)
        self.assertAlmostEqual(group.positions[1].volume, 0.6, places=2)
        self.assertAlmostEqual(group.positions[2].volume, 0.4, places=2)

    def test_single_tp(self):
        group = self.manager.create_split_order(
            symbol="GBPUSD", direction="BUY", entry_price=1.27,
            stop_loss=1.265, lot_size=0.5,
            tp_levels=[1.275],
        )
        self.assertEqual(len(group.positions), 1)
        self.assertAlmostEqual(group.positions[0].volume, 0.5, places=2)

    def test_invalid_direction(self):
        with self.assertRaises(ValueError):
            self.manager.create_split_order(
                "EURUSD", "LONG", 1.0, 0.9, 1.0, [1.01]
            )

    def test_too_many_tps(self):
        with self.assertRaises(ValueError):
            self.manager.create_split_order(
                "EURUSD", "BUY", 1.0, 0.9, 1.0,
                [1.01]*11
            )

    def test_invalid_volume_split(self):
        with self.assertRaises(ValueError):
            self.manager.create_split_order(
                "EURUSD", "BUY", 1.0, 0.9, 1.0,
                [1.01, 1.02],
                volume_split=[0.3, 0.3],  # sum=0.6, not ~1.0
            )

    def test_mark_filled_and_closed(self):
        group = self.manager.create_split_order(
            "EURUSD", "BUY", 1.085, 1.082, 1.0,
            [1.088, 1.091, 1.094],
        )
        self.manager.mark_position_filled(group.group_id, 1, ticket=1001)
        pos = group.get_position_by_tp(1)
        self.assertEqual(pos.ticket, 1001)
        self.assertTrue(pos.is_filled)
        self.assertFalse(pos.is_closed)

        self.manager.mark_position_closed(group.group_id, 1)
        self.assertTrue(pos.is_closed)

    def test_tp2_triggers_trailing(self):
        group = self.manager.create_split_order(
            "EURUSD", "BUY", 1.085, 1.082, 1.0,
            [1.088, 1.091, 1.094, 1.097, 1.100],
        )
        for i in range(1, 6):
            self.manager.mark_position_filled(group.group_id, i, ticket=1000+i)

        # Close TP1 — no trailing
        self.manager.mark_position_closed(group.group_id, 1)
        self.assertFalse(group.tp2_reached)

        # Close TP2 — trailing triggers
        actions = self.manager.mark_position_closed(group.group_id, 2)
        self.assertTrue(group.tp2_reached)
        self.assertEqual(len(actions), 3)  # TP3, TP4, TP5
        self.assertAlmostEqual(actions[0]["new_sl"], 1.088, places=5)

    def test_trailing_uses_entry_when_tp1_unknown(self):
        group = self.manager.create_split_order(
            "EURUSD", "BUY", 1.085, 1.082, 1.0,
            [0, 1.091, 1.094],  # TP1 = 0 (unknown)
        )
        for i in range(1, 4):
            self.manager.mark_position_filled(group.group_id, i, ticket=1000+i)
        self.manager.mark_position_closed(group.group_id, 1)
        actions = self.manager.mark_position_closed(group.group_id, 2)
        # Should use entry_price as fallback
        self.assertAlmostEqual(actions[0]["new_sl"], 1.085, places=5)

    def test_get_active_groups(self):
        g1 = self.manager.create_split_order(
            "EURUSD", "BUY", 1.0, 0.9, 1.0, [1.01, 1.02])
        g2 = self.manager.create_split_order(
            "GBPUSD", "SELL", 1.27, 1.28, 1.0, [1.26, 1.25])
        self.assertEqual(len(self.manager.get_all_groups()), 2)
        # No positions filled → no active groups
        self.assertEqual(len(self.manager.get_active_groups()), 0)
        # Fill one
        self.manager.mark_position_filled(g1.group_id, 1, ticket=2001)
        self.assertEqual(len(self.manager.get_active_groups()), 1)

    def test_persistence(self):
        import tempfile, json
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "groups.json")
            m1 = self.Manager(persist_path=path)
            g = m1.create_split_order(
                "EURUSD", "BUY", 1.085, 1.082, 1.0,
                [1.088, 1.091, 1.094])
            m1.mark_position_filled(g.group_id, 1, ticket=1001)
            m1.save()

            # Load into new manager
            m2 = self.Manager(persist_path=path)
            loaded = m2.get_group(g.group_id)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.symbol, "EURUSD")
            self.assertEqual(len(loaded.positions), 3)
            self.assertTrue(loaded.positions[0].is_filled)
            self.assertEqual(loaded.positions[0].ticket, 1001)


if __name__ == "__main__":
    unittest.main(verbosity=2)

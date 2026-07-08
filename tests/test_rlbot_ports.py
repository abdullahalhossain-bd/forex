# tests/test_rlbot_ports.py — Tests for Seanman519/RLBOT ports
# =============================================================================
# Verifies the action masking module ported from
# https://github.com/Seanman519/RLBOT
#
# Run: python tests/test_rlbot_ports.py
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


class TestActionMap(unittest.TestCase):
    def test_hold_is_index_0(self):
        from rl.action_masking import build_action_map
        amap = build_action_map(max_short=1, max_long=1)
        self.assertEqual(amap[0, 1], 0)  # direction=0 (hold)
        self.assertEqual(amap[0, 2], 0)  # operation=0 (hold)

    def test_action_count(self):
        from rl.action_masking import build_action_map
        # 1 hold + 2*max_short + 2*max_long per symbol
        amap = build_action_map(max_short=2, max_long=1, num_symbols=1)
        self.assertEqual(len(amap), 1 + 2*2 + 2*1)  # 1+4+2=7

    def test_multi_symbol(self):
        from rl.action_masking import build_action_map
        amap = build_action_map(max_short=1, max_long=1, num_symbols=3)
        # 1 hold + 3 symbols × (2 short + 2 long) = 1 + 12 = 13
        self.assertEqual(len(amap), 13)


class TestPortfolio(unittest.TestCase):
    def test_shape(self):
        from rl.action_masking import build_portfolio
        port = build_portfolio(num_symbols=3, max_short=2, max_long=1)
        self.assertEqual(port.shape, (3, 7))

    def test_max_values(self):
        from rl.action_masking import build_portfolio
        port = build_portfolio(num_symbols=1, max_short=3, max_long=2)
        self.assertEqual(port[0, 3], 3)  # max_short
        self.assertEqual(port[0, 4], 2)  # max_long

    def test_initial_flat(self):
        from rl.action_masking import build_portfolio
        port = build_portfolio(num_symbols=1)
        self.assertEqual(port[0, 5], 0)  # pos_size = 0 (flat)
        self.assertEqual(port[0, 6], 0)  # pos_dir = 0 (flat)


class TestActionMask(unittest.TestCase):
    def setUp(self):
        from rl.action_masking import build_action_map, build_portfolio
        self.amap = build_action_map(max_short=2, max_long=2, num_symbols=1)
        self.build_portfolio = build_portfolio

    def test_empty_portfolio_allows_open(self):
        from rl.action_masking import make_action_mask, get_valid_actions
        port = self.build_portfolio(1, 2, 2)
        mask = make_action_mask(self.amap, port)
        valid = get_valid_actions(self.amap, mask)
        self.assertIn("HOLD", valid)
        self.assertTrue(any("OPEN" in v for v in valid))
        self.assertFalse(any("CLOSE" in v for v in valid))

    def test_open_position_blocks_new_open(self):
        from rl.action_masking import make_action_mask, get_valid_actions
        port = self.build_portfolio(1, 2, 2)
        port[0, 5] = 1  # pos_size = 1
        port[0, 6] = 1  # long
        mask = make_action_mask(self.amap, port)
        valid = get_valid_actions(self.amap, mask)
        self.assertTrue(any("CLOSE LONG" in v for v in valid))
        self.assertFalse(any("OPEN" in v for v in valid))

    def test_must_hold_blocks_everything(self):
        from rl.action_masking import make_action_mask, get_valid_actions
        port = self.build_portfolio(1, 2, 2)
        mask = make_action_mask(self.amap, port, must_hold=True)
        valid = get_valid_actions(self.amap, mask)
        self.assertEqual(valid, ["HOLD"])

    def test_hold_always_available(self):
        from rl.action_masking import make_action_mask
        port = self.build_portfolio(1, 2, 2)
        mask = make_action_mask(self.amap, port)
        self.assertEqual(mask[0], 1.0)  # HOLD always available

    def test_mask_is_binary(self):
        from rl.action_masking import make_action_mask
        port = self.build_portfolio(1, 2, 2)
        mask = make_action_mask(self.amap, port)
        self.assertTrue(np.all((mask == 0) | (mask == 1)))


class TestApplyMask(unittest.TestCase):
    def test_blocked_actions_are_neg_inf(self):
        from rl.action_masking import apply_mask
        logits = np.array([1.0, 2.0, 3.0, 4.0])
        mask = np.array([1, 0, 0, 0], dtype=np.float32)
        masked = apply_mask(logits, mask)
        self.assertEqual(masked[0], 1.0)
        self.assertTrue(np.isinf(masked[1]))
        self.assertTrue(np.isinf(masked[2]))
        self.assertTrue(np.isinf(masked[3]))

    def test_all_allowed_unchanged(self):
        from rl.action_masking import apply_mask
        logits = np.array([1.0, 2.0, 3.0])
        mask = np.array([1, 1, 1], dtype=np.float32)
        masked = apply_mask(logits, mask)
        np.testing.assert_array_equal(masked, logits)


class TestGetValidActions(unittest.TestCase):
    def test_readable_labels(self):
        from rl.action_masking import build_action_map, build_portfolio, make_action_mask, get_valid_actions
        amap = build_action_map(max_short=1, max_long=1, num_symbols=1)
        port = build_portfolio(1, 1, 1)
        mask = make_action_mask(amap, port)
        valid = get_valid_actions(amap, mask)
        # Should include HOLD and OPEN actions
        self.assertTrue(all(isinstance(v, str) for v in valid))
        self.assertGreater(len(valid), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

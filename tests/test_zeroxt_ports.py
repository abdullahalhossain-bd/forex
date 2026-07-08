# tests/test_zeroxt_ports.py — Tests for zeroxt32/Forex-Expert-Advisor-Python ports
# =============================================================================
# Verifies the three modules ported from
# https://github.com/zeroxt32/Forex-Expert-Advisor-Python:
#   - rl/reward_functions.py           (softplus + asymmetric + sharpe rewards)
#   - ml/timesformer_block.py          (TimeSformer transformer block)
#   - visualization/chart_decorator.py (visual trade overlay on chart images)
#
# Run: python tests/test_zeroxt_ports.py
# =============================================================================

import sys
import unittest
from pathlib import Path

import numpy as np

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


# ── Reward Functions ─────────────────────────────────────────────────────────

class TestRewardFunctions(unittest.TestCase):
    def setUp(self):
        from rl.reward_functions import softplus_reward, simple_pnl_reward, asymmetric_reward, sharpe_reward
        self.softplus = softplus_reward
        self.simple = simple_pnl_reward
        self.asymmetric = asymmetric_reward
        self.sharpe = sharpe_reward

    def test_softplus_win_positive(self):
        r = self.softplus(profit=5.0, time_step=2, max_profit=5.0, position="buy")
        self.assertGreater(r, 0)

    def test_softplus_loss_negative(self):
        r = self.softplus(profit=-5.0, time_step=2, max_profit=0.0, position="buy")
        self.assertLess(r, 0)

    def test_softplus_asymmetric(self):
        """Loss should hurt more than win helps (10× amplification)."""
        r_win = self.softplus(profit=5.0, time_step=2, max_profit=5.0, position="buy")
        r_loss = self.softplus(profit=-5.0, time_step=2, max_profit=0.0, position="buy")
        self.assertGreater(abs(r_loss), r_win)

    def test_softplus_time_decay(self):
        """Longer hold → lower reward for same profit."""
        r_short = self.softplus(profit=5.0, time_step=2, max_profit=5.0, position="buy")
        r_long = self.softplus(profit=5.0, time_step=50, max_profit=5.0, position="buy")
        self.assertGreater(r_short, r_long)

    def test_softplus_early_trade_bonus(self):
        """Very young profitable trade should get boosted."""
        r_normal = self.softplus(profit=4.0, time_step=10, max_profit=4.0, position="buy")
        r_early = self.softplus(profit=4.0, time_step=1, max_profit=4.0, position="buy")
        # Early trade should not be worse than normal
        self.assertGreaterEqual(r_early, r_normal - 0.1)

    def test_simple_pnl(self):
        self.assertEqual(self.simple(5.0), 5.0)
        self.assertEqual(self.simple(-3.0), -3.0)
        self.assertEqual(self.simple(0.0), 0.0)

    def test_asymmetric_default(self):
        self.assertEqual(self.asymmetric(5.0), 5.0)     # 1× win
        self.assertEqual(self.asymmetric(-5.0), -10.0)  # 2× loss

    def test_asymmetric_custom_multipliers(self):
        self.assertEqual(self.asymmetric(10.0, win_multiplier=2.0), 20.0)
        self.assertEqual(self.asymmetric(-10.0, loss_multiplier=3.0), -30.0)

    def test_sharpe_sufficient_data(self):
        r = self.sharpe([1, 2, 3, 4, 5])
        self.assertGreater(r, 0)

    def test_sharpe_insufficient_data(self):
        self.assertEqual(self.sharpe([1]), 0.0)
        self.assertEqual(self.sharpe([]), 0.0)

    def test_sharpe_zero_std(self):
        self.assertEqual(self.sharpe([5, 5, 5]), 0.0)

    def test_trade_state_and_get_reward(self):
        from rl.reward_functions import TradeState, get_reward
        trade = TradeState(profit=3.0, time_step=5, max_profit=3.0, position="buy")
        r = get_reward(trade)
        self.assertGreater(r, 0)

    def test_get_reward_with_simple_func(self):
        from rl.reward_functions import TradeState, get_reward, simple_pnl_reward
        trade = TradeState(profit=5.0, time_step=1)
        r = get_reward(trade, func=simple_pnl_reward)
        self.assertEqual(r, 5.0)


# ── TimeSformerBlock ─────────────────────────────────────────────────────────

class TestTimeSformerBlock(unittest.TestCase):
    def setUp(self):
        try:
            import tensorflow  # noqa: F401
            self.has_tf = True
        except ImportError:
            self.has_tf = False

    def test_block_preserves_shape(self):
        if not self.has_tf:
            self.skipTest("TensorFlow not installed")
        import tensorflow as tf
        from ml.timesformer_block import TimeSformerBlock

        block = TimeSformerBlock(hidden_dim=64, num_heads=4)
        x = tf.random.normal((2, 4, 64))  # (batch, seq_len, hidden_dim)
        y = block(x)
        self.assertEqual(x.shape, y.shape)

    def test_build_actor_model(self):
        if not self.has_tf:
            self.skipTest("TensorFlow not installed")
        from ml.timesformer_block import build_visual_actor
        import tensorflow as tf

        actor = build_visual_actor(
            state_size=(4, 32, 32, 3), action_size=3,
            hidden_dim=32, num_heads=4,
        )
        dummy = tf.random.normal((1, 4, 32, 32, 3))
        pred = actor(dummy)
        self.assertEqual(pred.shape[-1], 3)  # 3 actions

    def test_build_critic_model(self):
        if not self.has_tf:
            self.skipTest("TensorFlow not installed")
        from ml.timesformer_block import build_visual_critic
        import tensorflow as tf

        critic = build_visual_critic(
            state_size=(4, 32, 32, 3), action_size=3,
            hidden_dim=32, num_heads=4,
        )
        dummy = tf.random.normal((1, 4, 32, 32, 3))
        value = critic(dummy)
        self.assertEqual(value.shape[-1], 1)  # single value output

    def test_stub_without_tf(self):
        if self.has_tf:
            self.skipTest("TF is installed — can't test stub")
        from ml.timesformer_block import TimeSformerBlock
        with self.assertRaises(ImportError):
            TimeSformerBlock()


# ── ChartDecorator ───────────────────────────────────────────────────────────

class TestChartDecorator(unittest.TestCase):
    def setUp(self):
        try:
            from PIL import Image  # noqa: F401
            self.has_pil = True
        except ImportError:
            self.has_pil = False

    def test_create_blank_chart(self):
        if not self.has_pil:
            self.skipTest("Pillow not installed")
        from visualization.chart_decorator import ChartDecorator
        img = ChartDecorator.create_blank_chart()
        self.assertEqual(img.size, (224, 224))

    def test_decorate_buy(self):
        if not self.has_pil:
            self.skipTest("Pillow not installed")
        from visualization.chart_decorator import ChartDecorator
        decorator = ChartDecorator()
        img = ChartDecorator.create_blank_chart()
        result = decorator.decorate(
            img, account_balance=1200, position="buy", profit=25,
            start_lines={"ask_line": 100, "bid_line": 110},
            end_lines={"ask_line": 80, "bid_line": 90},
        )
        self.assertEqual(result.size, (224, 224))

    def test_decorate_sell_with_loss(self):
        if not self.has_pil:
            self.skipTest("Pillow not installed")
        from visualization.chart_decorator import ChartDecorator
        decorator = ChartDecorator()
        img = ChartDecorator.create_blank_chart()
        result = decorator.decorate(
            img, account_balance=250, position="sell", profit=-30,
            start_lines={"ask_line": 80, "bid_line": 90},
            end_lines={"ask_line": 100, "bid_line": 110},
        )
        self.assertEqual(result.size, (224, 224))

    def test_decorate_close(self):
        if not self.has_pil:
            self.skipTest("Pillow not installed")
        from visualization.chart_decorator import ChartDecorator
        decorator = ChartDecorator()
        img = ChartDecorator.create_blank_chart()
        result = decorator.decorate(
            img, account_balance=1000, position="close", profit=0,
        )
        self.assertEqual(result.size, (224, 224))

    def test_decorate_without_trade_lines(self):
        if not self.has_pil:
            self.skipTest("Pillow not installed")
        from visualization.chart_decorator import ChartDecorator
        decorator = ChartDecorator()
        img = ChartDecorator.create_blank_chart()
        result = decorator.decorate(img)  # no start/end lines
        self.assertEqual(result.size, (224, 224))

    def test_negative_balance_no_crash(self):
        """Balance below 0 should not crash (edge case)."""
        if not self.has_pil:
            self.skipTest("Pillow not installed")
        from visualization.chart_decorator import ChartDecorator
        decorator = ChartDecorator()
        img = ChartDecorator.create_blank_chart()
        result = decorator.decorate(img, account_balance=-100, profit=-50)
        self.assertEqual(result.size, (224, 224))


if __name__ == "__main__":
    unittest.main(verbosity=2)

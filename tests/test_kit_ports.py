# tests/test_kit_ports.py — Tests for K.I.T. forex-trading-ai-agent ports
# =============================================================================
# Verifies the retry + failover module ported from
# https://github.com/Signal-Execution-Labs/forex-trading-ai-agent
#
# Run: python tests/test_kit_ports.py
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


class TestRetryPolicy(unittest.TestCase):
    def test_default_values(self):
        from core.retry_with_failover import RetryPolicy, DEFAULT_RETRY
        self.assertEqual(DEFAULT_RETRY.attempts, 3)
        self.assertEqual(DEFAULT_RETRY.min_delay_ms, 1000)
        self.assertEqual(DEFAULT_RETRY.base, 2.0)

    def test_custom_policy(self):
        from core.retry_with_failover import RetryPolicy
        p = RetryPolicy(attempts=5, min_delay_ms=500, max_delay_ms=10000)
        self.assertEqual(p.attempts, 5)
        self.assertEqual(p.min_delay_ms, 500)

    def test_preset_policies(self):
        from core.retry_with_failover import TELEGRAM_RETRY, EXCHANGE_RETRY, MT5_RETRY
        self.assertEqual(TELEGRAM_RETRY.max_delay_ms, 60000)
        self.assertEqual(EXCHANGE_RETRY.attempts, 5)
        self.assertLess(MT5_RETRY.min_delay_ms, TELEGRAM_RETRY.min_delay_ms)


class TestRetryDelay(unittest.TestCase):
    def test_exponential_increase(self):
        from core.retry_with_failover import calculate_retry_delay, RetryPolicy
        p = RetryPolicy(min_delay_ms=1000, max_delay_ms=60000, jitter=0, base=2)
        d0 = calculate_retry_delay(0, p)
        d1 = calculate_retry_delay(1, p)
        d2 = calculate_retry_delay(2, p)
        self.assertGreater(d1, d0)
        self.assertGreater(d2, d1)

    def test_max_delay_cap(self):
        from core.retry_with_failover import calculate_retry_delay, RetryPolicy
        p = RetryPolicy(min_delay_ms=1000, max_delay_ms=5000, jitter=0, base=2)
        d = calculate_retry_delay(10, p)  # very high attempt
        self.assertLessEqual(d, 5000)


class TestIsRetryable(unittest.TestCase):
    def test_connection_error(self):
        from core.retry_with_failover import is_retryable_error, DEFAULT_RETRY
        self.assertTrue(is_retryable_error(ConnectionError("net"), DEFAULT_RETRY))

    def test_timeout_error(self):
        from core.retry_with_failover import is_retryable_error, DEFAULT_RETRY
        self.assertTrue(is_retryable_error(TimeoutError("timeout"), DEFAULT_RETRY))

    def test_rate_limit(self):
        from core.retry_with_failover import is_retryable_error, DEFAULT_RETRY
        class RateLimitErr(Exception):
            status = 429
        self.assertTrue(is_retryable_error(RateLimitErr("rate"), DEFAULT_RETRY))

    def test_non_retryable(self):
        from core.retry_with_failover import is_retryable_error, DEFAULT_RETRY
        self.assertFalse(is_retryable_error(ValueError("bad"), DEFAULT_RETRY))


class TestRetrySync(unittest.TestCase):
    def test_succeeds_first_try(self):
        from core.retry_with_failover import retry_sync, RetryPolicy
        result = retry_sync(lambda: "ok", RetryPolicy(attempts=3, min_delay_ms=10))
        self.assertEqual(result, "ok")

    def test_retries_then_succeeds(self):
        from core.retry_with_failover import retry_sync, RetryPolicy
        counter = {"n": 0}
        def fn():
            counter["n"] += 1
            if counter["n"] < 3:
                raise ConnectionError("fail")
            return "success"
        result = retry_sync(fn, RetryPolicy(attempts=5, min_delay_ms=10), "test")
        self.assertEqual(result, "success")
        self.assertEqual(counter["n"], 3)

    def test_fails_after_max_attempts(self):
        from core.retry_with_failover import retry_sync, RetryPolicy
        def fn():
            raise ConnectionError("always fail")
        with self.assertRaises(ConnectionError):
            retry_sync(fn, RetryPolicy(attempts=2, min_delay_ms=10), "always-fail")

    def test_non_retryable_no_retry(self):
        from core.retry_with_failover import retry_sync, RetryPolicy
        counter = {"n": 0}
        def fn():
            counter["n"] += 1
            raise ValueError("not retryable")
        with self.assertRaises(ValueError):
            retry_sync(fn, RetryPolicy(attempts=5, min_delay_ms=10), "val-error")
        self.assertEqual(counter["n"], 1)  # no retries


class TestModelFailover(unittest.TestCase):
    def setUp(self):
        from core.retry_with_failover import ModelFailoverService, AuthProfile
        self.Service = ModelFailoverService
        self.Profile = AuthProfile
        self.failover = ModelFailoverService()
        self.failover.register_profiles("openai", [
            AuthProfile(id="k1", provider="openai", key="sk-1"),
            AuthProfile(id="k2", provider="openai", key="sk-2"),
            AuthProfile(id="k3", provider="openai", key="sk-3"),
        ])

    def test_round_robin(self):
        p1 = self.failover.get_next_profile("openai")
        p2 = self.failover.get_next_profile("openai")
        p3 = self.failover.get_next_profile("openai")
        ids = {p1.id, p2.id, p3.id}
        self.assertEqual(len(ids), 3)

    def test_cooldown_removes_from_available(self):
        self.failover.cooldown("k2")
        available = self.failover.get_available_profiles("openai")
        ids = [p.id for p in available]
        self.assertNotIn("k2", ids)
        self.assertIn("k1", ids)
        self.assertIn("k3", ids)

    def test_mark_used(self):
        self.failover.mark_used("k1")
        status = self.failover.get_status()
        profiles = status["openai"]
        k1 = [p for p in profiles if p["id"] == "k1"][0]
        self.assertEqual(k1["requests"], 1)

    def test_disable(self):
        self.failover.disable("k3")
        available = self.failover.get_available_profiles("openai")
        ids = [p.id for p in available]
        self.assertNotIn("k3", ids)

    def test_no_profiles_returns_none(self):
        failover = self.Service()
        self.assertIsNone(failover.get_next_profile("unknown"))

    def test_session_pinning(self):
        p1 = self.failover.get_next_profile("openai", session_id="sess1")
        p2 = self.failover.get_next_profile("openai", session_id="sess1")
        self.assertEqual(p1.id, p2.id)

    def test_status(self):
        status = self.failover.get_status()
        self.assertIn("openai", status)
        self.assertEqual(len(status["openai"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)

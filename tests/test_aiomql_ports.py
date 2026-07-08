# tests/test_aiomql_ports.py — Tests for Ichinga-Samuel/aiomql ports
# =============================================================================
# Verifies the trading sessions module ported from
# https://github.com/Ichinga-Samuel/aiomql
#
# Run: python tests/test_aiomql_ports.py
# =============================================================================

import sys
import unittest
from pathlib import Path
from datetime import time, timezone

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


class TestSession(unittest.TestCase):
    def setUp(self):
        from orchestrator.trading_sessions import Session
        self.Session = Session

    def test_int_hour_input(self):
        s = self.Session(start=8, end=16)
        self.assertEqual(s.start.hour, 8)
        self.assertEqual(s.end.hour, 16)

    def test_time_input(self):
        s = self.Session(start=time(8, 0, tzinfo=timezone.utc),
                         end=time(16, 0, tzinfo=timezone.utc))
        self.assertEqual(s.start.hour, 8)

    def test_duration(self):
        s = self.Session(start=8, end=16)
        dur = s.duration()
        self.assertEqual(dur.hours, 8)
        self.assertEqual(dur.minutes, 0)

    def test_in_session(self):
        s = self.Session(start=0, end=23)
        self.assertTrue(s.in_session())  # 24-hour session always in

    def test_not_in_session(self):
        # Session from 1am to 2am — likely not current time
        s = self.Session(start=1, end=2)
        # Can't assert False because it might be 1-2am, but can check method works
        self.assertIsInstance(s.in_session(), bool)

    def test_contains(self):
        s = self.Session(start=8, end=16)
        # 10:00 should be in session
        self.assertTrue(time(10, 0, tzinfo=timezone.utc) in s)
        # 7:00 should NOT be in session
        self.assertFalse(time(7, 0, tzinfo=timezone.utc) in s)

    def test_until_start(self):
        s = self.Session(start=0, end=1)
        # Session starts at midnight — until_start could be negative (already started)
        self.assertIsInstance(s.until_start(), int)

    def test_until_end(self):
        s = self.Session(start=0, end=23)
        self.assertIsInstance(s.until_end(), int)

    def test_auto_name(self):
        s = self.Session(start=8, end=16)
        self.assertIn("08", s.name)
        self.assertIn("16", s.name)

    def test_custom_name(self):
        s = self.Session(start=8, end=16, name="London")
        self.assertEqual(s.name, "London")

    def test_should_trigger(self):
        s = self.Session(start=0, end=23, on_start="close_all", on_end="close_loss")
        # In session → should_trigger_start is True (on_start set)
        self.assertTrue(s.should_trigger_start())
        # In session → should_trigger_end is False
        self.assertFalse(s.should_trigger_end())

    def test_no_action_when_none(self):
        s = self.Session(start=0, end=23)
        self.assertFalse(s.should_trigger_start())
        self.assertFalse(s.should_trigger_end())


class TestSessions(unittest.TestCase):
    def setUp(self):
        from orchestrator.trading_sessions import Sessions, Session
        self.Sessions = Sessions
        self.Session = Session

    def test_add_session(self):
        sessions = self.Sessions()
        sessions.add(self.Session(start=8, end=16, name="London"))
        self.assertEqual(len(sessions), 1)

    def test_find_current(self):
        sessions = self.Sessions()
        sessions.add(self.Session(start=0, end=23, name="AllDay"))
        current = sessions.find_current()
        self.assertIsNotNone(current)
        self.assertEqual(current.name, "AllDay")

    def test_find_current_none(self):
        # Create sessions that don't cover current time (hard to guarantee)
        sessions = self.Sessions()
        # No sessions → None
        self.assertIsNone(sessions.find_current())

    def test_find_next(self):
        sessions = self.Sessions([
            self.Session(start=8, end=16, name="London"),
            self.Session(start=13, end=21, name="NY"),
        ])
        nxt = sessions.find_next()
        self.assertIsNotNone(nxt)

    def test_find_next_empty(self):
        sessions = self.Sessions()
        self.assertIsNone(sessions.find_next())

    def test_is_trading_time(self):
        sessions = self.Sessions()
        sessions.add(self.Session(start=0, end=23, name="AllDay"))
        self.assertTrue(sessions.is_trading_time())

    def test_is_trading_time_false(self):
        sessions = self.Sessions()
        self.assertFalse(sessions.is_trading_time())

    def test_sorted_by_start(self):
        sessions = self.Sessions([
            self.Session(start=13, end=21, name="NY"),
            self.Session(start=8, end=16, name="London"),
        ])
        self.assertEqual(sessions.sessions[0].name, "London")
        self.assertEqual(sessions.sessions[1].name, "NY")

    def test_pending_actions_initial(self):
        sessions = self.Sessions()
        sessions.add(self.Session(start=0, end=23, on_start="close_all",
                                   on_end="close_loss", name="AllDay"))
        # First call initializes state — may detect "start" transition
        # because was_in defaults to False but session is active
        actions = sessions.get_pending_actions()
        # Second call should have no transitions (state is now stable)
        actions2 = sessions.get_pending_actions()
        self.assertEqual(len(actions2), 0)

    def test_pending_actions_no_change(self):
        sessions = self.Sessions()
        sessions.add(self.Session(start=0, end=23, name="AllDay"))
        sessions.get_pending_actions()  # init
        actions = sessions.get_pending_actions()
        self.assertEqual(len(actions), 0)

    def test_list_sessions(self):
        sessions = self.Sessions([
            self.Session(start=8, end=16, name="London", on_end="close_all"),
        ])
        lst = sessions.list_sessions()
        self.assertEqual(len(lst), 1)
        self.assertEqual(lst[0]["name"], "London")
        self.assertIn("start", lst[0])
        self.assertIn("end", lst[0])
        self.assertIn("duration", lst[0])

    def test_contains(self):
        s = self.Session(start=8, end=16, name="London")
        sessions = self.Sessions([s])
        self.assertIn(s, sessions)


class TestForexSessions(unittest.TestCase):
    def test_preset_sessions(self):
        from orchestrator.trading_sessions import forex_sessions
        fx = forex_sessions()
        self.assertEqual(len(fx), 4)
        names = [s.name for s in fx.sessions]
        self.assertIn("Tokyo", names)
        self.assertIn("London", names)
        self.assertIn("New York", names)
        self.assertIn("Sydney", names)

    def test_london_has_close_all(self):
        from orchestrator.trading_sessions import forex_sessions
        fx = forex_sessions()
        london = [s for s in fx.sessions if s.name == "London"][0]
        self.assertEqual(london.on_end, "close_all")

    def test_ny_has_close_loss(self):
        from orchestrator.trading_sessions import forex_sessions
        fx = forex_sessions()
        ny = [s for s in fx.sessions if s.name == "New York"][0]
        self.assertEqual(ny.on_end, "close_loss")


if __name__ == "__main__":
    unittest.main(verbosity=2)

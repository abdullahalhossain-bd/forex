"""
tests/test_cci_state_machine.py — Book 5 Chapter 11 CCI State Machine
====================================================================

Covers:
  • Long entry at demand zone with CCI < -100
  • Short entry at supply zone with CCI > +100
  • Exit long when CCI retraces below +100
  • Exit short when CCI retraces above -100
  • Add-to-long only if CCI > 0
  • Add-to-short only if CCI < 0
  • Ambiguous zone (|CCI| < 20) → HOLD
  • No entry without zone context (CCI is confluence, not standalone)
  • Confluence scoring (trend + zone + CCI = 0-3)
  • Zone failure diagnostic (Book P122)

Run:
    cd /home/z/my-project/forex_ai && python tests/test_cci_state_machine.py
"""

import sys
sys.path.insert(0, "/home/z/my-project/forex_ai")

import warnings
warnings.filterwarnings("ignore")

from analysis.cci_state_machine import (
    CCIStateMachine, CCISignal,
    CCI_LONG_ENTRY_MAX, CCI_SHORT_ENTRY_MIN,
    CCI_LONG_EXIT_BELOW, CCI_SHORT_EXIT_ABOVE,
    CCI_ADD_LONG_MIN, CCI_ADD_SHORT_MAX,
    CCI_AMBIGUOUS_BAND,
)


# ════════════════════════════════════════════════════════════════
#  TEST 1: Long entry at demand zone with CCI < -100
# ════════════════════════════════════════════════════════════════

def test_long_entry_at_demand_zone():
    """Book P120: CCI < -100 at demand zone → ENTER long."""
    sm = CCIStateMachine()
    sig = sm.evaluate(cci_value=-150, zone_type="demand", position=None,
                      trend_align=True, at_zone=True)
    assert sig.action == "ENTER"
    assert sig.direction == "long"
    assert sig.confluence_score == 3  # trend + zone + CCI extreme
    print(f"✓ test_long_entry_at_demand_zone PASSED — CCI=-150 → ENTER long (conf 3/3)")


# ════════════════════════════════════════════════════════════════
#  TEST 2: Short entry at supply zone with CCI > +100
# ════════════════════════════════════════════════════════════════

def test_short_entry_at_supply_zone():
    """Book P120/P123: CCI > +100 (e.g. +200) at supply zone → ENTER short."""
    sm = CCIStateMachine()
    sig = sm.evaluate(cci_value=200, zone_type="supply", position=None,
                      trend_align=True, at_zone=True)
    assert sig.action == "ENTER"
    assert sig.direction == "short"
    assert sig.confluence_score == 3
    print(f"✓ test_short_entry_at_supply_zone PASSED — CCI=+200 → ENTER short (conf 3/3)")


# ════════════════════════════════════════════════════════════════
#  TEST 3: No entry without zone context (CCI is confluence only)
# ════════════════════════════════════════════════════════════════

def test_no_entry_without_zone():
    """Book P125: CCI is NOT a standalone signal — needs zone context."""
    sm = CCIStateMachine()
    # CCI extreme but no zone → HOLD
    sig = sm.evaluate(cci_value=-150, zone_type=None, position=None)
    assert sig.action == "HOLD"
    assert sig.direction == "neutral"

    # CCI extreme at wrong zone type → HOLD
    sig2 = sm.evaluate(cci_value=-150, zone_type="supply", position=None)
    assert sig2.action == "HOLD"

    # CCI extreme at demand zone but at_zone=False → HOLD
    sig3 = sm.evaluate(cci_value=-150, zone_type="demand", position=None, at_zone=False)
    assert sig3.action == "HOLD"
    print("✓ test_no_entry_without_zone PASSED — CCI alone = no entry (confluence required)")


# ════════════════════════════════════════════════════════════════
#  TEST 4: Exit long when CCI retraces below +100
# ════════════════════════════════════════════════════════════════

def test_exit_long_on_cci_retrace():
    """Book P125: exit long when CCI drops back below +100."""
    sm = CCIStateMachine()
    # CCI was high (entry zone), now retraced to +50
    sig = sm.evaluate(cci_value=50, zone_type="demand", position="long")
    assert sig.action == "EXIT"
    assert sig.direction == "long"
    print(f"✓ test_exit_long_on_cci_retrace PASSED — CCI=+50 with long → EXIT")


# ════════════════════════════════════════════════════════════════
#  TEST 5: Exit short when CCI retraces above -100
# ════════════════════════════════════════════════════════════════

def test_exit_short_on_cci_retrace():
    """Book P125: exit short when CCI rises back above -100."""
    sm = CCIStateMachine()
    sig = sm.evaluate(cci_value=-50, zone_type="supply", position="short")
    assert sig.action == "EXIT"
    assert sig.direction == "short"
    print(f"✓ test_exit_short_on_cci_retrace PASSED — CCI=-50 with short → EXIT")


# ════════════════════════════════════════════════════════════════
#  TEST 6: Add-to-long only if CCI > 0
# ════════════════════════════════════════════════════════════════

def test_add_to_long_requires_positive_cci():
    """Book P125: add to long only if CCI > 0."""
    sm = CCIStateMachine()
    # CCI > 0 → ADD
    # Note: CCI=80 < +100, so EXIT would fire first.
    # To test ADD in isolation, use CCI > +100 (still in momentum zone).
    sig = sm.evaluate(cci_value=150, zone_type="demand", position="long",
                      trend_align=True, at_zone=True)
    # CCI=150 > +100 → no exit. CCI > 0 → ADD
    assert sig.action == "ADD"
    assert sig.direction == "long"
    print(f"✓ test_add_to_long_requires_positive_cci PASSED — CCI=+150 with long → ADD")


# ════════════════════════════════════════════════════════════════
#  TEST 7: Add-to-short only if CCI < 0
# ════════════════════════════════════════════════════════════════

def test_add_to_short_requires_negative_cci():
    """Book P125: add to short only if CCI < 0."""
    sm = CCIStateMachine()
    sig = sm.evaluate(cci_value=-150, zone_type="supply", position="short",
                      trend_align=True, at_zone=True)
    assert sig.action == "ADD"
    assert sig.direction == "short"
    print(f"✓ test_add_to_short_requires_negative_cci PASSED — CCI=-150 with short → ADD")


# ════════════════════════════════════════════════════════════════
#  TEST 8: Ambiguous zone (|CCI| < 20) → HOLD
# ════════════════════════════════════════════════════════════════

def test_ambiguous_zone_hold():
    """Book P125: |CCI| < 20 = uncertain → HOLD."""
    sm = CCIStateMachine()
    sig = sm.evaluate(cci_value=10, zone_type="demand", position=None)
    assert sig.action == "HOLD"
    assert sig.ambiguous is True

    sig2 = sm.evaluate(cci_value=-15, zone_type="supply", position=None)
    assert sig2.action == "HOLD"
    assert sig2.ambiguous is True
    print("✓ test_ambiguous_zone_hold PASSED — |CCI|<20 → HOLD (ambiguous)")


# ════════════════════════════════════════════════════════════════
#  TEST 9: Confluence scoring (0-3)
# ════════════════════════════════════════════════════════════════

def test_confluence_scoring():
    """Book P124: 3 components (trend+zone+CCI) each contribute 1 point."""
    sm = CCIStateMachine()
    # All 3 present → 3/3
    sig = sm.evaluate(cci_value=-150, zone_type="demand", position=None,
                      trend_align=True, at_zone=True)
    assert sig.confluence_score == 3

    # Missing trend alignment → 2/3
    sig = sm.evaluate(cci_value=-150, zone_type="demand", position=None,
                      trend_align=False, at_zone=True)
    assert sig.confluence_score == 2

    # Missing zone → no entry at all (HOLD), but confluence is irrelevant
    # Test with the static method directly:
    score = CCIStateMachine._score_confluence(trend_align=True, at_zone=False, cci_extreme=True)
    assert score == 2

    score = CCIStateMachine._score_confluence(trend_align=False, at_zone=False, cci_extreme=False)
    assert score == 0
    print("✓ test_confluence_scoring PASSED — 0-3 confluence scoring correct")


# ════════════════════════════════════════════════════════════════
#  TEST 10: Zone failure diagnostic (Book P122)
# ════════════════════════════════════════════════════════════════

def test_zone_failure_diagnostic():
    """Book P122: failed zones diagnosed via same enhancers."""
    # High-severity failure: stale + broken trend + weak departure + CCI conflict
    diag = CCIStateMachine.diagnose_zone_failure(
        test_count=2, trend_line_broken=True,
        departure_strength="weak", cci_at_retest=50,
    )
    assert diag["severity"] == "high"
    assert diag["reason_count"] == 4
    assert any("fresh" in r.lower() for r in diag["failure_reasons"])
    assert any("trend" in r.lower() for r in diag["failure_reasons"])
    assert any("weak" in r.lower() for r in diag["failure_reasons"])

    # Low-severity: only 1 reason
    diag2 = CCIStateMachine.diagnose_zone_failure(
        test_count=0, trend_line_broken=True,
        departure_strength="strong", cci_at_retest=None,
    )
    assert diag2["severity"] == "low"
    assert diag2["reason_count"] == 1

    # No reasons
    diag3 = CCIStateMachine.diagnose_zone_failure(
        test_count=0, trend_line_broken=False,
        departure_strength="strong", cci_at_retest=None,
    )
    assert diag3["severity"] == "low"
    assert diag3["reason_count"] == 0
    print(f"✓ test_zone_failure_diagnostic PASSED — severity high/low/none correct")


# ════════════════════════════════════════════════════════════════
#  TEST 11: Entry threshold boundary conditions
# ════════════════════════════════════════════════════════════════

def test_entry_threshold_boundaries():
    """Verify exact threshold values (CCI = -100 should NOT trigger long)."""
    sm = CCIStateMachine()
    # CCI exactly at -100 → NOT < -100 → no entry
    sig = sm.evaluate(cci_value=-100, zone_type="demand", position=None)
    assert sig.action == "HOLD"

    # CCI = -101 → entry
    sig = sm.evaluate(cci_value=-101, zone_type="demand", position=None)
    assert sig.action == "ENTER"

    # CCI exactly at +100 → NOT > +100 → no entry
    sig = sm.evaluate(cci_value=100, zone_type="supply", position=None)
    assert sig.action == "HOLD"

    # CCI = +101 → entry
    sig = sm.evaluate(cci_value=101, zone_type="supply", position=None)
    assert sig.action == "ENTER"
    print("✓ test_entry_threshold_boundaries PASSED — strict < / > comparisons")


# ════════════════════════════════════════════════════════════════
#  TEST 12: Exit takes priority over add
# ════════════════════════════════════════════════════════════════

def test_exit_priority_over_add():
    """If both exit and add conditions are met, exit wins."""
    sm = CCIStateMachine()
    # Long position, CCI=+50: exit condition (CCI<+100) is met,
    # AND add condition (CCI>0) is also met. Exit should fire.
    sig = sm.evaluate(cci_value=50, zone_type="demand", position="long")
    assert sig.action == "EXIT", f"Expected EXIT, got {sig.action}"
    print("✓ test_exit_priority_over_add PASSED — exit fires before add")


# ════════════════════════════════════════════════════════════════
#  TEST RUNNER
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    tests = [
        test_long_entry_at_demand_zone,
        test_short_entry_at_supply_zone,
        test_no_entry_without_zone,
        test_exit_long_on_cci_retrace,
        test_exit_short_on_cci_retrace,
        test_add_to_long_requires_positive_cci,
        test_add_to_short_requires_negative_cci,
        test_ambiguous_zone_hold,
        test_confluence_scoring,
        test_zone_failure_diagnostic,
        test_entry_threshold_boundaries,
        test_exit_priority_over_add,
    ]

    print("=" * 64)
    print(f"  CCI STATE MACHINE TEST SUITE — {len(tests)} tests")
    print("=" * 64)

    passed, failed = 0, 0
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ {test.__name__} FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test.__name__} ERROR: {type(e).__name__}: {e}")
            failed += 1

    print("\n" + "=" * 64)
    print(f"  RESULT: {passed} passed, {failed} failed ({len(tests)} total)")
    print("=" * 64)
    sys.exit(0 if failed == 0 else 1)

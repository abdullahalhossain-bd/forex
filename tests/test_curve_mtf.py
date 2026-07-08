"""
tests/test_curve_mtf.py — Book 5 Chapter 12 Curve MTF Methodology
==================================================================

Covers:
  • Curve construction from nearest demand/supply zones (Book P130)
  • Curve split into thirds — Book P131 worked example ($10/$13)
  • All 5 curve positions (Very Low / Low / Equilibrium / High / Very High)
  • Directional bias mapping (Book P133)
  • Trading style → timeframe triplet lookup (Book P129)
  • HTF override hierarchy (Book P135) — "longer frame always wins"
  • Fibonacci 33%/66% alternative (Book P132)
  • Conflict resolution when LTF disagrees with HTF
  • Equilibrium zone handling

Run:
    cd /home/z/my-project/forex_ai && python tests/test_curve_mtf.py
"""

import sys
sys.path.insert(0, "/home/z/my-project/forex_ai")

import warnings
warnings.filterwarnings("ignore")

from analysis.curve_mtf import (
    CurveMTF, Curve, TradingStyle,
    CurvePosition, DirectionalBias,
    TIMEFRAME_TRIPLET, TRADE_FREQUENCY_PER_DAY,
    get_timeframe_triplet,
)


# ════════════════════════════════════════════════════════════════
#  FIXTURES
# ════════════════════════════════════════════════════════════════

def make_book_p131_curve() -> Curve:
    """Book P131 worked example: proximal lines at $10 (demand) and $13 (supply)."""
    return CurveMTF.from_zones(
        nearest_demand={"proximal": 10.0, "zone_low": 9.5, "zone_high": 10.0},
        nearest_supply={"proximal": 13.0, "zone_low": 13.0, "zone_high": 13.5},
        current_price=11.5,
        timeframe="1M",
    )


# ════════════════════════════════════════════════════════════════
#  TEST 1: Book P131 worked example — exact numeric match
# ════════════════════════════════════════════════════════════════

def test_book_p131_worked_example():
    """Book P131: proximal lines at $10 and $13 → sub-zone width = $1, boundaries at $11 and $12."""
    curve = make_book_p131_curve()
    assert curve.subzone_width == 1.0, f"Expected 1.0, got {curve.subzone_width}"
    assert curve.curve_width == 3.0
    assert curve.low_top == 11.0, f"Expected 11.0, got {curve.low_top}"
    assert curve.equilibrium_top == 12.0, f"Expected 12.0, got {curve.equilibrium_top}"
    assert curve.demand_proximal == 10.0
    assert curve.supply_proximal == 13.0
    print(f"✓ test_book_p131_worked_example PASSED — sub={curve.subzone_width}, "
          f"boundaries at {curve.low_top}/{curve.equilibrium_top}")


# ════════════════════════════════════════════════════════════════
#  TEST 2: All 5 curve positions (Book P131)
# ════════════════════════════════════════════════════════════════

def test_all_5_positions():
    """Book P131: 5 zone areas — Very Low / Low / Equilibrium / High / Very High."""
    curve = make_book_p131_curve()

    # Very Low: below demand_proximal (10.0)
    assert curve.position_of(9.0) == CurvePosition.VERY_LOW
    assert curve.position_of(9.9) == CurvePosition.VERY_LOW

    # Low: [10.0, 11.0)
    assert curve.position_of(10.0) == CurvePosition.LOW
    assert curve.position_of(10.5) == CurvePosition.LOW
    assert curve.position_of(10.99) == CurvePosition.LOW

    # Equilibrium: [11.0, 12.0)
    assert curve.position_of(11.0) == CurvePosition.EQUILIBRIUM
    assert curve.position_of(11.5) == CurvePosition.EQUILIBRIUM
    assert curve.position_of(11.99) == CurvePosition.EQUILIBRIUM

    # High: [12.0, 13.0)
    assert curve.position_of(12.0) == CurvePosition.HIGH
    assert curve.position_of(12.5) == CurvePosition.HIGH
    assert curve.position_of(12.99) == CurvePosition.HIGH

    # Very High: >= supply_proximal (13.0)
    assert curve.position_of(13.0) == CurvePosition.VERY_HIGH
    assert curve.position_of(14.0) == CurvePosition.VERY_HIGH
    print("✓ test_all_5_positions PASSED — 5 zone areas detected correctly")


# ════════════════════════════════════════════════════════════════
#  TEST 3: Directional bias mapping (Book P133)
# ════════════════════════════════════════════════════════════════

def test_directional_bias_mapping():
    """Book P133: High/Very High=SELL_ONLY; Low/Very Low=BUY_ONLY; Equilibrium=TREND_FOLLOW."""
    curve = make_book_p131_curve()

    assert curve.bias_for(9.5) == DirectionalBias.BUY_ONLY    # Very Low
    assert curve.bias_for(10.5) == DirectionalBias.BUY_ONLY   # Low
    assert curve.bias_for(11.5) == DirectionalBias.TREND_FOLLOW_OR_NO_TRADE  # Equilibrium
    assert curve.bias_for(12.5) == DirectionalBias.SELL_ONLY  # High
    assert curve.bias_for(13.5) == DirectionalBias.SELL_ONLY  # Very High
    print("✓ test_directional_bias_mapping PASSED — bias mapping correct per Book P133")


# ════════════════════════════════════════════════════════════════
#  TEST 4: Trading style → timeframe triplet (Book P129)
# ════════════════════════════════════════════════════════════════

def test_timeframe_triplet_lookup():
    """Book P129: each style maps to a specific (long, medium, short) triplet."""
    assert get_timeframe_triplet(TradingStyle.SCALPER) == ("15m", "5m", "1m")
    assert get_timeframe_triplet(TradingStyle.DAY) == ("1d", "4h", "1h")
    assert get_timeframe_triplet(TradingStyle.SWING) == ("1w", "1d", "4h")
    assert get_timeframe_triplet(TradingStyle.POSITION) == ("1M", "1w", "1d")

    # Verify all 4 styles are in the lookup table
    assert len(TIMEFRAME_TRIPLET) == 4
    # Verify trade frequency table also has all 4
    assert len(TRADE_FREQUENCY_PER_DAY) == 4
    print("✓ test_timeframe_triplet_lookup PASSED — 4 styles → triplets correct")


# ════════════════════════════════════════════════════════════════
#  TEST 5: HTF override — LTF conflicts with HTF → WAIT (Book P135)
# ════════════════════════════════════════════════════════════════

def test_htf_override_conflict_waits():
    """Book P135: 'longer frame always wins' — conflicting LTF signal → WAIT."""
    htf_bias = DirectionalBias.BUY_ONLY
    ltf_signals = [("1w", "short"), ("1d", "long")]
    result = CurveMTF.resolve_conflict(htf_bias, ltf_signals)

    assert result["final_bias"] == DirectionalBias.BUY_ONLY
    assert result["decision"] == "wait"
    assert ("1w", "short") in result["conflicting_signals"]
    assert ("1d", "long") in result["actionable_signals"]
    assert "Book P135" in result["reason"] or "longer frame" in result["reason"].lower()
    print(f"✓ test_htf_override_conflict_waits PASSED — HTF=BUY_ONLY, LTF=short → WAIT")


# ════════════════════════════════════════════════════════════════
#  TEST 6: HTF + LTF aligned → TRADE
# ════════════════════════════════════════════════════════════════

def test_htf_ltf_aligned_trades():
    """When LTF signals agree with HTF bias → TRADE."""
    htf_bias = DirectionalBias.BUY_ONLY
    ltf_signals = [("1w", "long"), ("1d", "long")]
    result = CurveMTF.resolve_conflict(htf_bias, ltf_signals)

    assert result["decision"] == "trade"
    assert len(result["conflicting_signals"]) == 0
    assert len(result["actionable_signals"]) == 2
    print("✓ test_htf_ltf_aligned_trades PASSED — HTF=BUY_ONLY, LTF=long → TRADE")


# ════════════════════════════════════════════════════════════════
#  TEST 7: Equilibrium zone — mixed LTF signals → WAIT
# ════════════════════════════════════════════════════════════════

def test_equilibrium_mixed_signals_waits():
    """Book P133: Equilibrium = TREND_FOLLOW_OR_NO_TRADE. Mixed LTF → WAIT."""
    htf_bias = DirectionalBias.TREND_FOLLOW_OR_NO_TRADE
    ltf_signals = [("1d", "long"), ("4h", "short")]
    result = CurveMTF.resolve_conflict(htf_bias, ltf_signals)

    assert result["decision"] == "wait"
    assert "Equilibrium" in result["reason"]
    print("✓ test_equilibrium_mixed_signals_waits PASSED — Eq zone + mixed LTF → WAIT")


# ════════════════════════════════════════════════════════════════
#  TEST 8: Equilibrium zone — all LTF aligned → TRADE
# ════════════════════════════════════════════════════════════════

def test_equilibrium_aligned_trades():
    """Book P133: in Equilibrium, if all LTF signals agree → TRADE with trend."""
    htf_bias = DirectionalBias.TREND_FOLLOW_OR_NO_TRADE
    ltf_signals = [("1d", "long"), ("4h", "long")]
    result = CurveMTF.resolve_conflict(htf_bias, ltf_signals)

    assert result["decision"] == "trade"
    print("✓ test_equilibrium_aligned_trades PASSED — Eq zone + aligned LTF → TRADE")


# ════════════════════════════════════════════════════════════════
#  TEST 9: Fibonacci 33%/66% alternative (Book P132)
# ════════════════════════════════════════════════════════════════

def test_fibonacci_alternative():
    """Book P132: Fib tool at 33% and 66% = same as equal-thirds split."""
    curve = make_book_p131_curve()
    fib = CurveMTF.fib_levels_for_curve(curve)

    assert fib["33%"] == curve.low_top == 11.0
    assert fib["66%"] == curve.equilibrium_top == 12.0
    print("✓ test_fibonacci_alternative PASSED — Fib 33%/66% = thirds boundaries")


# ════════════════════════════════════════════════════════════════
#  TEST 10: SELL_ONLY bias with LTF long → conflict
# ════════════════════════════════════════════════════════════════

def test_sell_only_with_long_ltf_conflicts():
    """HTF=SELL_ONLY, LTF=long → conflict → WAIT."""
    htf_bias = DirectionalBias.SELL_ONLY
    ltf_signals = [("4h", "long"), ("1h", "short")]
    result = CurveMTF.resolve_conflict(htf_bias, ltf_signals)

    assert result["decision"] == "wait"
    assert ("4h", "long") in result["conflicting_signals"]
    assert ("1h", "short") in result["actionable_signals"]
    print("✓ test_sell_only_with_long_ltf_conflicts PASSED — SELL_ONLY vs long → WAIT")


# ════════════════════════════════════════════════════════════════
#  TEST 11: check_alignment helper
# ════════════════════════════════════════════════════════════════

def test_check_alignment_helper():
    """Direct test of the check_alignment helper."""
    assert CurveMTF.check_alignment(DirectionalBias.BUY_ONLY, "long") is True
    assert CurveMTF.check_alignment(DirectionalBias.BUY_ONLY, "short") is False
    assert CurveMTF.check_alignment(DirectionalBias.BUY_ONLY, "neutral") is True

    assert CurveMTF.check_alignment(DirectionalBias.SELL_ONLY, "short") is True
    assert CurveMTF.check_alignment(DirectionalBias.SELL_ONLY, "long") is False

    # Equilibrium permits either direction
    assert CurveMTF.check_alignment(DirectionalBias.TREND_FOLLOW_OR_NO_TRADE, "long") is True
    assert CurveMTF.check_alignment(DirectionalBias.TREND_FOLLOW_OR_NO_TRADE, "short") is True
    print("✓ test_check_alignment_helper PASSED — alignment logic correct")


# ════════════════════════════════════════════════════════════════
#  TEST 12: Curve with forex-style prices (5-decimal)
# ════════════════════════════════════════════════════════════════

def test_forex_style_curve():
    """Verify curve works with typical forex prices (e.g. EURUSD 1.0800-1.0900)."""
    curve = CurveMTF.from_zones(
        nearest_demand={"proximal": 1.0800, "zone_low": 1.0790, "zone_high": 1.0810},
        nearest_supply={"proximal": 1.0900, "zone_low": 1.0890, "zone_high": 1.0910},
        current_price=1.0850,
        timeframe="1d",
    )
    assert abs(curve.curve_width - 0.01) < 1e-9
    assert abs(curve.subzone_width - 0.003333) < 0.0001
    # 1.0850 is in the Equilibrium zone (between 1.0833 and 1.0867)
    assert curve.position_of(1.0850) == CurvePosition.EQUILIBRIUM
    # 1.0810 is in Low zone
    assert curve.position_of(1.0810) == CurvePosition.LOW
    # 1.0890 is in High zone
    assert curve.position_of(1.0890) == CurvePosition.HIGH
    print("✓ test_forex_style_curve PASSED — forex prices work correctly")


# ════════════════════════════════════════════════════════════════
#  TEST 13: Trade frequency benchmarks (Book P127-128)
# ════════════════════════════════════════════════════════════════

def test_trade_frequency_benchmarks():
    """Book P127-128: scalper 10-30/day, day <10/day, swing/position rare."""
    assert TRADE_FREQUENCY_PER_DAY[TradingStyle.SCALPER] == (10, 30)
    assert TRADE_FREQUENCY_PER_DAY[TradingStyle.DAY] == (1, 10)
    # Swing and Position should have low frequency
    assert TRADE_FREQUENCY_PER_DAY[TradingStyle.SWING][1] <= 1
    assert TRADE_FREQUENCY_PER_DAY[TradingStyle.POSITION][1] <= 1
    print("✓ test_trade_frequency_benchmarks PASSED — frequency benchmarks match Book P127-128")


# ════════════════════════════════════════════════════════════════
#  TEST 14: Curve describe() method
# ════════════════════════════════════════════════════════════════

def test_curve_describe():
    """Curve.describe() should produce a human-readable string with all key values."""
    curve = make_book_p131_curve()
    desc = curve.describe()
    assert "Curve" in desc
    assert "10.00000" in desc
    assert "13.00000" in desc
    assert "width" in desc
    print(f"✓ test_curve_describe PASSED — describe() output: '{desc}'")


# ════════════════════════════════════════════════════════════════
#  TEST 15: Single-LTF conflict scenario (Book P135 worked example)
# ════════════════════════════════════════════════════════════════

def test_book_p135_worked_example():
    """
    Book P135: monthly curve = BUY_ONLY (price in low zone),
    weekly forms supply zone + breaks trend (would suggest short),
    but weekly demand zone overlaps monthly demand zone.
    Decision: WAIT for price to reach overlapping demand zone for long entry.
    """
    htf_bias = DirectionalBias.BUY_ONLY  # monthly curve says buy
    # Weekly signals: short setup at supply zone (conflicts with HTF)
    ltf_signals = [("1w", "short")]
    result = CurveMTF.resolve_conflict(htf_bias, ltf_signals)

    assert result["decision"] == "wait"
    assert len(result["conflicting_signals"]) == 1
    assert "longer frame" in result["reason"].lower() or "Book P135" in result["reason"]
    print(f"✓ test_book_p135_worked_example PASSED — HTF=BUY_ONLY vs LTF=short → WAIT")


# ════════════════════════════════════════════════════════════════
#  TEST RUNNER
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    tests = [
        test_book_p131_worked_example,
        test_all_5_positions,
        test_directional_bias_mapping,
        test_timeframe_triplet_lookup,
        test_htf_override_conflict_waits,
        test_htf_ltf_aligned_trades,
        test_equilibrium_mixed_signals_waits,
        test_equilibrium_aligned_trades,
        test_fibonacci_alternative,
        test_sell_only_with_long_ltf_conflicts,
        test_check_alignment_helper,
        test_forex_style_curve,
        test_trade_frequency_benchmarks,
        test_curve_describe,
        test_book_p135_worked_example,
    ]

    print("=" * 64)
    print(f"  CURVE MTF TEST SUITE — {len(tests)} tests")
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

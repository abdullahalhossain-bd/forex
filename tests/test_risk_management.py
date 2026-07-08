"""
tests/test_risk_management.py — Book 5 Chapter 14 Risk Management
=================================================================

Covers:
  • Risk per trade: 2% experienced, 1% beginner (Book P154)
  • Beginner graduation: 3x account growth → experienced (Book P154)
  • Position sizing master formula (Book P155)
  • Forex sizing: Case A (quote=account ccy) and Case B (quote≠account ccy)
  • Margin call detection (Book P154) — all 3 book examples
  • Drawdown circuit breaker: ≥20% → halt for month (Book P157)
  • Drawdown risk reduction: 25% reduction during any drawdown (Book P157)
  • Risk restore on new equity high (Book P157)
  • Compounding drawdown math (Book P155)

Run:
    cd /home/z/my-project/forex_ai && python tests/test_risk_management.py
"""

import sys
sys.path.insert(0, "/home/z/my-project/forex_ai")

import warnings
warnings.filterwarnings("ignore")

# FIX: risk_management moved to legacy/ — import from there
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'legacy'))
from risk_management_book5 import (
    RiskManager, PositionSizer, MarginCallDetector, DrawdownSimulator,
    RiskState, PositionSizeResult,
    RISK_EXPERIENCED_PCT, RISK_BEGINNER_PCT,
    BEGINNER_GRADUATION_MULT,
    DRAWDOWN_STOP_PCT, DRAWDOWN_RISK_REDUCTION, DRAWDOWN_RISK_MULTIPLIER,
    MARGIN_CALL_THRESHOLD,
)


# ════════════════════════════════════════════════════════════════
#  TEST 1: Risk per trade — 2% experienced, 1% beginner (Book P154)
# ════════════════════════════════════════════════════════════════

def test_risk_per_trade_tiers():
    """Book P154: experienced=2%, beginner=1%."""
    rm_exp = RiskManager(account_equity=10_000, is_beginner=False)
    assert rm_exp.base_risk_pct == 2.0
    assert rm_exp.get_risk_amount() == 200.0

    rm_beg = RiskManager(account_equity=10_000, is_beginner=True)
    assert rm_beg.base_risk_pct == 1.0
    assert rm_beg.get_risk_amount() == 100.0
    print("✓ test_risk_per_trade_tiers PASSED — 2% experienced, 1% beginner")


# ════════════════════════════════════════════════════════════════
#  TEST 2: Beginner graduation at 3x account growth (Book P154)
# ════════════════════════════════════════════════════════════════

def test_beginner_graduation():
    """Book P154: beginner graduates to experienced when account triples."""
    rm = RiskManager(account_equity=1_000, initial_equity=1_000, is_beginner=True)
    assert rm.is_beginner is True
    assert rm.base_risk_pct == 1.0

    # At 2x — still beginner
    rm.update(2_000)
    assert rm.graduate_to_experienced() is False
    assert rm.is_beginner is True

    # At 3x — graduate
    rm.update(3_000)
    assert rm.graduate_to_experienced() is True
    assert rm.is_beginner is False
    assert rm.base_risk_pct == 2.0
    print("✓ test_beginner_graduation PASSED — 3x growth → experienced (2% risk)")


# ════════════════════════════════════════════════════════════════
#  TEST 3: Position sizing master formula (Book P155)
# ════════════════════════════════════════════════════════════════

def test_position_sizing_stock():
    """Book P155: $1,000 × 2% = $20 risk; entry $10, stop $8 → 10 shares."""
    rm = RiskManager(account_equity=1_000, is_beginner=False)
    ps = PositionSizer(rm)
    result = ps.size_for_stock(entry=10.0, stop=8.0)
    assert result.position_size == 10.0, f"Expected 10 shares, got {result.position_size}"
    assert result.risk_amount == 20.0
    assert result.method == "stock"
    print(f"✓ test_position_sizing_stock PASSED — 10 shares (risk $20 / $2 diff)")


# ════════════════════════════════════════════════════════════════
#  TEST 4: Forex sizing — Case A (quote=account ccy) (Book P155)
# ════════════════════════════════════════════════════════════════

def test_forex_sizing_case_a():
    """Book P155-156 AUD/USD: quote (USD) = account (USD) → Case A."""
    rm = RiskManager(account_equity=100_000, is_beginner=False)
    ps = PositionSizer(rm)
    # $100,000 × 2% = $2,000 risk; AUD/USD entry 0.6900, stop 0.6200 (700 pips)
    result = ps.size_for_forex(entry=0.6900, stop=0.6200, pair="AUD/USD",
                                account_currency="USD")
    assert result.method == "forex_same_ccy"
    assert abs(result.pip_distance - 700.0) < 0.1  # 700 pips (with float tolerance)
    # position_size = risk_amount / |entry - stop| = 2000 / 0.07 = 28,571 units
    # In standard lots: 28,571 / 100,000 = 0.2857
    expected_lots = 2000.0 / abs(0.6900 - 0.6200) / 100_000
    assert abs(result.position_size - expected_lots) < 1e-9
    print(f"✓ test_forex_sizing_case_a PASSED — AUD/USD Case A: {result.position_size:.4f} lots")


# ════════════════════════════════════════════════════════════════
#  TEST 5: Forex sizing — Case B (quote≠account ccy) (Book P156)
# ════════════════════════════════════════════════════════════════

def test_forex_sizing_case_b():
    """Book P156 USD/JPY: quote (JPY) ≠ account (USD) → Case B."""
    rm = RiskManager(account_equity=100_000, is_beginner=False)
    ps = PositionSizer(rm)
    # $100,000 × 2% = $2,000 risk; USD/JPY entry 119.00, stop 124.00 (500 pips)
    result = ps.size_for_forex(entry=119.00, stop=124.00, pair="USD/JPY",
                                account_currency="USD")
    assert result.method == "forex_diff_ccy"
    assert result.pip_distance == 500.0
    # risk_in_quote = 2000 × 119 = 238,000 JPY
    # position_units = 238,000 / 5.00 (price diff) = 47,600 units
    # In standard lots: 47,600 / 100,000 = 0.476
    expected_lots = (2000.0 * 119.0) / abs(119.0 - 124.0) / 100_000
    assert abs(result.position_size - expected_lots) < 1e-9
    print(f"✓ test_forex_sizing_case_b PASSED — USD/JPY Case B: {result.position_size:.4f} lots")


# ════════════════════════════════════════════════════════════════
#  TEST 6: Margin call detection (Book P154 — all 3 examples)
# ════════════════════════════════════════════════════════════════

def test_margin_call_detection():
    """Book P154: ×10+10%, ×5+20%, ×100+1% all → margin call."""
    # ×10 leverage + 10% loss → margin call
    assert MarginCallDetector.is_margin_call(10, 10) is True
    # ×5 leverage + 20% loss → margin call
    assert MarginCallDetector.is_margin_call(20, 5) is True
    # ×100 leverage + 1% loss → margin call
    assert MarginCallDetector.is_margin_call(1, 100) is True
    # ×10 leverage + 5% loss → NO margin call
    assert MarginCallDetector.is_margin_call(5, 10) is False
    # ×5 leverage + 15% loss → NO margin call
    assert MarginCallDetector.is_margin_call(15, 5) is False
    print("✓ test_margin_call_detection PASSED — all 3 book examples match")


# ════════════════════════════════════════════════════════════════
#  TEST 7: Max loss before margin call (Book P154)
# ════════════════════════════════════════════════════════════════

def test_max_loss_before_margin_call():
    """Book P154: max loss % = 100% / leverage."""
    assert MarginCallDetector.max_loss_before_margin_call(10) == 10.0
    assert MarginCallDetector.max_loss_before_margin_call(5) == 20.0
    assert MarginCallDetector.max_loss_before_margin_call(100) == 1.0
    assert MarginCallDetector.max_loss_before_margin_call(50) == 2.0
    print("✓ test_max_loss_before_margin_call PASSED — 100/leverage formula")


# ════════════════════════════════════════════════════════════════
#  TEST 8: Drawdown circuit breaker — 20% triggers halt (Book P157)
# ════════════════════════════════════════════════════════════════

def test_drawdown_circuit_breaker():
    """Book P157: ≥20% drawdown → halt trading for month."""
    rm = RiskManager(account_equity=10_000, is_beginner=False)
    # 19% drawdown — no halt
    rm.update(8_100)  # 19% drawdown
    assert rm.drawdown_pct == 19.0
    assert rm.trading_halted is False
    assert rm.can_trade() is True

    # Reset and test 20% drawdown — halt triggers
    rm2 = RiskManager(account_equity=10_000, is_beginner=False)
    rm2.update(8_000)  # 20% drawdown
    assert rm2.drawdown_pct == 20.0
    assert rm2.trading_halted is True
    assert rm2.can_trade() is False
    assert "20%" in rm2.halt_reason

    # 25% drawdown — still halted
    rm3 = RiskManager(account_equity=10_000, is_beginner=False)
    rm3.update(7_500)  # 25% drawdown
    assert rm3.trading_halted is True
    print("✓ test_drawdown_circuit_breaker PASSED — 20% drawdown → halt for month")


# ════════════════════════════════════════════════════════════════
#  TEST 9: Drawdown risk reduction — 25% reduction (Book P157)
# ════════════════════════════════════════════════════════════════

def test_drawdown_risk_reduction():
    """Book P157: during any drawdown, reduce risk_per_trade by 25%."""
    rm = RiskManager(account_equity=10_000, is_beginner=False)
    # No drawdown → 2% risk
    assert rm.current_risk_pct == 2.0
    assert rm.in_drawdown is False

    # 5% drawdown → risk reduced to 1.5%
    rm.update(9_500)
    assert rm.in_drawdown is True
    assert rm.current_risk_pct == 1.5  # 2% × 0.75
    assert rm.get_risk_amount() == 9_500 * 0.015  # = 142.5

    # Beginner in drawdown: 1% → 0.75%
    rm2 = RiskManager(account_equity=10_000, is_beginner=True)
    rm2.update(9_000)
    assert rm2.current_risk_pct == 0.75  # 1% × 0.75
    print("✓ test_drawdown_risk_reduction PASSED — 2%→1.5%, 1%→0.75% in drawdown")


# ════════════════════════════════════════════════════════════════
#  TEST 10: Risk restore on new equity high (Book P157)
# ════════════════════════════════════════════════════════════════

def test_risk_restore_on_new_high():
    """Book P157: restore original risk_pct only when equity makes new high."""
    rm = RiskManager(account_equity=10_000, is_beginner=False)
    # Drawdown → reduced risk
    rm.update(9_000)
    assert rm.current_risk_pct == 1.5
    assert rm.in_drawdown is True

    # Partial recovery — still in drawdown, risk still reduced
    rm.update(9_500)
    assert rm.in_drawdown is True
    assert rm.current_risk_pct == 1.5

    # New high → risk restored to 2%
    rm.update(10_500)
    assert rm.in_drawdown is False
    assert rm.current_risk_pct == 2.0
    assert rm.peak_equity == 10_500
    print("✓ test_risk_restore_on_new_high PASSED — risk restored at new equity high")


# ════════════════════════════════════════════════════════════════
#  TEST 11: Monthly reset clears halt (Book P157)
# ════════════════════════════════════════════════════════════════

def test_monthly_reset_clears_halt():
    """Book P157: halt is for the rest of the month — clears on new month."""
    rm = RiskManager(account_equity=10_000, is_beginner=False)
    rm.update(7_000)  # 30% drawdown → halt
    assert rm.trading_halted is True
    assert rm.can_trade() is False

    # Monthly reset
    rm.reset_month()
    assert rm.trading_halted is False
    assert rm.can_trade() is True
    assert rm.halt_reason == ""
    print("✓ test_monthly_reset_clears_halt PASSED — reset clears halt")


# ════════════════════════════════════════════════════════════════
#  TEST 12: Compounding drawdown math (Book P155)
# ════════════════════════════════════════════════════════════════

def test_compounding_drawdown_math():
    """Book P155: remaining_equity = initial × (1 - risk%)^n_losses."""
    # $1,000 + 10 losses @ 2% → 1000 × (0.98)^10 ≈ 817.07
    result = DrawdownSimulator.simulate_losing_streak(1_000, 2.0, 10)
    assert abs(result["final_equity"] - 817.07) < 0.1, \
        f"Expected ~817.07, got {result['final_equity']}"
    assert abs(result["total_loss_pct"] - 18.3) < 0.05

    # $1,000 + 10 losses @ 5% → 1000 × (0.95)^10 ≈ 598.74
    result2 = DrawdownSimulator.simulate_losing_streak(1_000, 5.0, 10)
    assert abs(result2["final_equity"] - 598.74) < 0.1, \
        f"Expected ~598.74, got {result2['final_equity']}"
    assert abs(result2["total_loss_pct"] - 40.1) < 0.05

    # 0 losses → no change
    result3 = DrawdownSimulator.simulate_losing_streak(1_000, 2.0, 0)
    assert result3["final_equity"] == 1_000.0
    print("✓ test_compounding_drawdown_math PASSED — (1-r)^n formula verified")


# ════════════════════════════════════════════════════════════════
#  TEST 13: Compare risk levels (Book P155 comparison table)
# ════════════════════════════════════════════════════════════════

def test_compare_risk_levels():
    """Book P155: compare 2% vs 5% over 10 losses — 5% loses more."""
    comparison = DrawdownSimulator.compare_risk_levels(1_000, [2.0, 5.0], 10)
    assert 2.0 in comparison
    assert 5.0 in comparison
    # 5% risk should leave less equity than 2%
    assert comparison[5.0]["final_equity"] < comparison[2.0]["final_equity"]
    # 5% should have a higher total_loss_pct
    assert comparison[5.0]["total_loss_pct"] > comparison[2.0]["total_loss_pct"]
    print("✓ test_compare_risk_levels PASSED — 5% loses more than 2% over 10 trades")


# ════════════════════════════════════════════════════════════════
#  TEST 14: Margin call exposure calculation
# ════════════════════════════════════════════════════════════════

def test_margin_call_exposure():
    """Book P154: $1,000 at 100:1 leverage → $100,000 exposure."""
    exposure = MarginCallDetector.exposure(1_000, 100)
    assert exposure == 100_000
    exposure2 = MarginCallDetector.exposure(1_000, 10)
    assert exposure2 == 10_000
    print("✓ test_margin_call_exposure PASSED — $1,000 × 100x = $100,000 exposure")


# ════════════════════════════════════════════════════════════════
#  TEST 15: Invalid inputs — zero/negative stop distance
# ════════════════════════════════════════════════════════════════

def test_invalid_inputs():
    """Verify graceful handling of zero/negative stop distances."""
    rm = RiskManager(account_equity=1_000, is_beginner=False)
    ps = PositionSizer(rm)
    # entry == stop → zero position size
    result = ps.size_for_stock(entry=10.0, stop=10.0)
    assert result.position_size == 0.0

    # Negative leverage → no margin call
    assert MarginCallDetector.is_margin_call(50, 0) is False
    assert MarginCallDetector.is_margin_call(50, -5) is False
    print("✓ test_invalid_inputs PASSED — graceful handling of edge cases")


# ════════════════════════════════════════════════════════════════
#  TEST RUNNER
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    tests = [
        test_risk_per_trade_tiers,
        test_beginner_graduation,
        test_position_sizing_stock,
        test_forex_sizing_case_a,
        test_forex_sizing_case_b,
        test_margin_call_detection,
        test_max_loss_before_margin_call,
        test_drawdown_circuit_breaker,
        test_drawdown_risk_reduction,
        test_risk_restore_on_new_high,
        test_monthly_reset_clears_halt,
        test_compounding_drawdown_math,
        test_compare_risk_levels,
        test_margin_call_exposure,
        test_invalid_inputs,
    ]

    print("=" * 64)
    print(f"  RISK MANAGEMENT TEST SUITE — {len(tests)} tests")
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

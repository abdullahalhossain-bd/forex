"""
tests/test_odd_enhancers.py — Book 5 Chapter 6 Odd Enhancers Scoring System
==========================================================================

Covers:
  • Each of 4 compulsory enhancers in isolation
  • Each of 2 optional enhancers
  • Tier A / Tier B / SKIP decisions
  • Tier-B state machine: market-order + confirmation-order entries
  • Hard-gate rule: any compulsory enhancer = 0 → SKIP
  • HTF dominance for Enhancer 6

Run:
    cd /home/z/my-project/forex_ai && python -m pytest tests/test_odd_enhancers.py -v
or
    python tests/test_odd_enhancers.py
"""

import sys
sys.path.insert(0, "/home/z/my-project/forex_ai")

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from analysis.odd_enhancers import (
    OddEnhancerScorer,
    TierBEntryStateMachine,
    EnhancerScore,
    ZoneScoreResult,
)


# ════════════════════════════════════════════════════════════════
#  FIXTURES
# ════════════════════════════════════════════════════════════════

def make_erc_candle(open_p: float, close_p: float, wick: float = 0.0002) -> dict:
    """Build a candle with a large body (ERC)."""
    body = abs(close_p - open_p)
    if close_p > open_p:  # bullish
        high = close_p + wick
        low = open_p - wick
    else:  # bearish
        high = open_p + wick
        low = close_p - wick
    return {"open": open_p, "high": high, "low": low, "close": close_p}


def make_indecision_candle(mid: float, size: float = 0.0010) -> dict:
    """Build a doji-like candle (small body, large wicks)."""
    return {
        "open": mid + 0.0001,
        "high": mid + size,
        "low": mid - size,
        "close": mid - 0.0001,
    }


def make_df(candles: list, periods: int = None) -> pd.DataFrame:
    """Convert list of candle dicts to a DataFrame."""
    n = periods or len(candles)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    while len(candles) < n:
        candles.append(candles[-1])
    return pd.DataFrame(candles[:n], index=dates[:n])


def make_perfect_demand_zone() -> dict:
    """A perfect Tier-A demand zone (Drop-Base-Rally, fresh, 2-candle base)."""
    return {
        "zone_low": 1.0800,
        "zone_high": 1.0810,
        "distal": 1.0800,
        "proximal": 1.0810,
        "sd_pattern": "Drop-Base-Rally",
        "sd_pattern_type": "Reversal",
        "test_count": 0,
        "base_idx_start": 5,
        "base_idx_end": 7,    # 2-candle base
        "opposing_zone_proximal": 1.0900,  # for R:R calc → reward = 90 pips
    }


def make_perfect_supply_zone() -> dict:
    """A perfect Tier-A supply zone (Rally-Base-Drop, fresh, 2-candle base)."""
    return {
        "zone_low": 1.0900,
        "zone_high": 1.0910,
        "distal": 1.0910,
        "proximal": 1.0900,
        "sd_pattern": "Rally-Base-Drop",
        "sd_pattern_type": "Reversal",
        "test_count": 0,
        "base_idx_start": 5,
        "base_idx_end": 7,
        "opposing_zone_proximal": 1.0800,  # reward = 100 pips
    }


# ════════════════════════════════════════════════════════════════
#  TEST 1: Perfect Tier-A demand zone scores 10/10 (Book P77: 2+2+3+3=10)
# ════════════════════════════════════════════════════════════════

def test_tier_a_demand_zone_perfect():
    """All 4 compulsory enhancers at max → Tier A, limit entry."""
    # Build a df with 5 strong ERCs after the base
    candles = []
    # Pre-base (5 candles, irrelevant)
    for i in range(5):
        candles.append(make_erc_candle(1.0820 + i*0.0005, 1.0825 + i*0.0005))
    # Base (2 candles at 1.0800-1.0810)
    candles.append(make_erc_candle(1.0810, 1.0800))
    candles.append(make_erc_candle(1.0800, 1.0810))
    # Strong rally: 5 large bullish ERCs
    for i in range(5):
        candles.append(make_erc_candle(1.0810 + i*0.0020, 1.0830 + i*0.0020))
    # Padding
    for i in range(10):
        candles.append(make_erc_candle(1.0900 + i*0.0001, 1.0901 + i*0.0001))

    df = make_df(candles)
    zone = make_perfect_demand_zone()
    # Override base_idx_end to match our candle layout
    zone["base_idx_start"] = 5
    zone["base_idx_end"] = 7

    scorer = OddEnhancerScorer()
    result = scorer.score_zone(zone, df, current_price=1.0900)

    assert result.tier == "A", f"Expected Tier A, got {result.tier} ({result.reason})"
    assert result.entry_method == "limit"
    assert result.total_score == 10.0, f"Expected 10/10, got {result.total_score}"
    assert result.max_score == 10.0
    assert all(e.passed for e in result.compulsory.values())
    print("✓ test_tier_a_demand_zone_perfect PASSED — 10/10, Tier A, limit entry")


# ════════════════════════════════════════════════════════════════
#  TEST 2: Stale zone (≥2 retests) → SKIP via Enhancer 3 hard gate
# ════════════════════════════════════════════════════════════════

def test_stale_zone_skipped():
    """Book P68: ≥2 retests → score 0 → SKIP (hard gate)."""
    candles = []
    for i in range(5):
        candles.append(make_erc_candle(1.0820 + i*0.0005, 1.0825 + i*0.0005))
    candles.append(make_erc_candle(1.0810, 1.0800))
    candles.append(make_erc_candle(1.0800, 1.0810))
    for i in range(5):
        candles.append(make_erc_candle(1.0810 + i*0.0020, 1.0830 + i*0.0020))
    for i in range(10):
        candles.append(make_erc_candle(1.0900 + i*0.0001, 1.0901 + i*0.0001))

    df = make_df(candles)
    zone = make_perfect_demand_zone()
    zone["test_count"] = 3   # stale
    zone["base_idx_start"] = 5
    zone["base_idx_end"] = 7

    scorer = OddEnhancerScorer()
    result = scorer.score_zone(zone, df, current_price=1.0900)

    assert result.tier == "SKIP", f"Expected SKIP, got {result.tier}"
    assert result.compulsory[3].score == 0.0
    assert "enhancer(s)" in result.reason and "3" in result.reason
    print("✓ test_stale_zone_skipped PASSED — 3 retests → SKIP via enhancer #3")


# ════════════════════════════════════════════════════════════════
#  TEST 3: Base too long (≥6 candles) → SKIP via Enhancer 2
# ════════════════════════════════════════════════════════════════

def test_base_too_long_skipped():
    """Book P66: ≥6 candles in base → SKIP."""
    candles = []
    for i in range(5):
        candles.append(make_erc_candle(1.0820 + i*0.0005, 1.0825 + i*0.0005))
    # 7-candle base (too long)
    for i in range(7):
        candles.append(make_erc_candle(1.0810, 1.0800))
    for i in range(5):
        candles.append(make_erc_candle(1.0810 + i*0.0020, 1.0830 + i*0.0020))
    for i in range(10):
        candles.append(make_erc_candle(1.0900 + i*0.0001, 1.0901 + i*0.0001))

    df = make_df(candles)
    zone = make_perfect_demand_zone()
    zone["base_idx_start"] = 5
    zone["base_idx_end"] = 12  # 7-candle base

    scorer = OddEnhancerScorer()
    result = scorer.score_zone(zone, df, current_price=1.0900)

    assert result.tier == "SKIP", f"Expected SKIP, got {result.tier}"
    assert result.compulsory[2].score == 0.0
    assert "2" in result.reason
    print("✓ test_base_too_long_skipped PASSED — 7-candle base → SKIP via enhancer #2")


# ════════════════════════════════════════════════════════════════
#  TEST 4: Weak departure (0 ERCs) → SKIP via Enhancer 1
# ════════════════════════════════════════════════════════════════

def test_weak_departure_skipped():
    """Book P65: indecision-candle-dominated departure → SKIP."""
    candles = []
    for i in range(5):
        candles.append(make_erc_candle(1.0820 + i*0.0005, 1.0825 + i*0.0005))
    candles.append(make_erc_candle(1.0810, 1.0800))
    candles.append(make_erc_candle(1.0800, 1.0810))
    # 5 indecision candles (dojis) instead of ERCs
    for i in range(5):
        candles.append(make_indecision_candle(1.0810 + i*0.0003, size=0.0015))
    for i in range(10):
        candles.append(make_erc_candle(1.0900 + i*0.0001, 1.0901 + i*0.0001))

    df = make_df(candles)
    zone = make_perfect_demand_zone()
    zone["base_idx_start"] = 5
    zone["base_idx_end"] = 7

    scorer = OddEnhancerScorer()
    result = scorer.score_zone(zone, df, current_price=1.0900)

    assert result.tier == "SKIP", f"Expected SKIP, got {result.tier}"
    assert result.compulsory[1].score == 0.0
    assert "1" in result.reason
    print("✓ test_weak_departure_skipped PASSED — 0 ERCs → SKIP via enhancer #1")


# ════════════════════════════════════════════════════════════════
#  TEST 5: Poor R:R (<1:1.5) → SKIP via Enhancer 4
# ════════════════════════════════════════════════════════════════

def test_poor_rr_skipped():
    """Book P69: R:R <1:1.5 → SKIP."""
    candles = []
    for i in range(5):
        candles.append(make_erc_candle(1.0820 + i*0.0005, 1.0825 + i*0.0005))
    candles.append(make_erc_candle(1.0810, 1.0800))
    candles.append(make_erc_candle(1.0800, 1.0810))
    for i in range(5):
        candles.append(make_erc_candle(1.0810 + i*0.0020, 1.0830 + i*0.0020))
    for i in range(10):
        candles.append(make_erc_candle(1.0900 + i*0.0001, 1.0901 + i*0.0001))

    df = make_df(candles)
    zone = make_perfect_demand_zone()
    zone["base_idx_start"] = 5
    zone["base_idx_end"] = 7
    # Make R:R terrible: opposing zone only 5 pips away (reward = 5 pips,
    # risk = 10 pips → R:R = 0.5)
    zone["opposing_zone_proximal"] = 1.0815

    scorer = OddEnhancerScorer()
    result = scorer.score_zone(zone, df, current_price=1.0900)

    assert result.tier == "SKIP", f"Expected SKIP, got {result.tier}"
    assert result.compulsory[4].score == 0.0
    assert "4" in result.reason
    print("✓ test_poor_rr_skipped PASSED — R:R 0.5 → SKIP via enhancer #4")


# ════════════════════════════════════════════════════════════════
#  TEST 6: Tier B (score 7-9, no zero) → confirmation entry
# ════════════════════════════════════════════════════════════════

def test_tier_b_confirmation_entry():
    """Score in 7-9 range with no enhancer = 0 → Tier B, confirmation entry."""
    # New weights per Page 77: 2+2+3+3=10
    # strength=1.0 (1 ERC), time=1.0 (4-candle base), fresh=3.0, RR=3.0 = 8.0 → Tier B
    candles = []
    for i in range(5):
        candles.append(make_erc_candle(1.0820 + i*0.0005, 1.0825 + i*0.0005))
    # 4-candle base (marginal, time=1.0)
    for i in range(4):
        candles.append(make_erc_candle(1.0810, 1.0800))
    # 1 ERC (moderate strength, strength=1.0)
    candles.append(make_erc_candle(1.0810, 1.0830))
    # 4 indecision candles
    for i in range(4):
        candles.append(make_indecision_candle(1.0840 + i*0.0001, size=0.0008))
    for i in range(10):
        candles.append(make_erc_candle(1.0900 + i*0.0001, 1.0901 + i*0.0001))

    df = make_df(candles)
    zone = make_perfect_demand_zone()
    zone["test_count"] = 0  # fresh, enhancer 3 = 3
    zone["base_idx_start"] = 5
    zone["base_idx_end"] = 9  # 4-candle base → time = 1.0
    # R:R = 3:1 (entry=1.0810, stop=1.0800, TP=1.0840)
    zone["opposing_zone_proximal"] = 1.0840

    scorer = OddEnhancerScorer()
    result = scorer.score_zone(zone, df, current_price=1.0900)

    # strength: only 1 ERC in first 5 after base → 1.0
    # time: 4-candle base → 1.0
    # fresh: 0 retests → 3.0
    # RR: 3:1 → 3.0
    # Total: 8.0 → Tier B
    assert result.tier == "B", f"Expected Tier B, got {result.tier} ({result.reason})"
    assert result.entry_method == "confirmation"
    assert 7.0 <= result.total_score <= 9.0
    assert all(e.passed for e in result.compulsory.values())
    print(f"✓ test_tier_b_confirmation_entry PASSED — score {result.total_score}/10, Tier B, confirmation")


# ════════════════════════════════════════════════════════════════
#  TEST 7: Enhancer 3 tiered scoring (3 / 1.5 / 0)
# ════════════════════════════════════════════════════════════════

def test_freshness_tiered_scoring():
    """Book P68: 0 retests → 3, 1 retest → 1.5, ≥2 retests → 0."""
    scorer = OddEnhancerScorer()

    for retests, expected_score in [(0, 3.0), (1, 1.5), (2, 0.0), (5, 0.0)]:
        zone = {"test_count": retests}
        score = scorer._score_freshness(zone)
        assert score.score == expected_score, \
            f"retests={retests}: expected {expected_score}, got {score.score}"
    print("✓ test_freshness_tiered_scoring PASSED — 0/1/2+ retests → 3/1.5/0")


# ════════════════════════════════════════════════════════════════
#  TEST 8: Enhancer 4 R:R tiered scoring (3 / 1.5 / 0)
# ════════════════════════════════════════════════════════════════

def test_rr_tiered_scoring():
    """Book P69: R:R ≥3 → 3.0, 1.5-2 → 1.5, <1.5 → 0."""
    scorer = OddEnhancerScorer()

    # Demand zone: entry=1.0810, stop=1.0800 → risk = 10 pips
    base_zone = {
        "proximal": 1.0810,
        "distal": 1.0800,
        "sd_pattern": "Drop-Base-Rally",
    }

    # R:R = 3:1 (TP = 1.0840, reward = 30 pips)
    z = dict(base_zone); z["opposing_zone_proximal"] = 1.0840
    s = scorer._score_risk_reward(z, current_price=1.0820)
    assert s.score == 3.0, f"R:R=3 → expected 3.0, got {s.score}"

    # R:R = 2:1 (TP = 1.0830)
    z = dict(base_zone); z["opposing_zone_proximal"] = 1.0830
    s = scorer._score_risk_reward(z, current_price=1.0820)
    assert s.score == 1.5, f"R:R=2 → expected 1.5, got {s.score}"

    # R:R = 1:1 (TP = 1.0820)
    z = dict(base_zone); z["opposing_zone_proximal"] = 1.0820
    s = scorer._score_risk_reward(z, current_price=1.0820)
    assert s.score == 0.0, f"R:R=1 → expected 0.0, got {s.score}"

    print("✓ test_rr_tiered_scoring PASSED — R:R 3/2/1 → 3.0/1.5/0.0")


# ════════════════════════════════════════════════════════════════
#  TEST 9: Supply vs demand pattern detection
# ════════════════════════════════════════════════════════════════

def test_supply_demand_pattern_detection():
    """Ensure Drop-Base-Rally is demand, Rally-Base-Drop is supply."""
    assert OddEnhancerScorer._is_supply_zone({"sd_pattern": "Drop-Base-Rally"}) is False
    assert OddEnhancerScorer._is_supply_zone({"sd_pattern": "Rally-Base-Rally"}) is False
    assert OddEnhancerScorer._is_supply_zone({"sd_pattern": "Rally-Base-Drop"}) is True
    assert OddEnhancerScorer._is_supply_zone({"sd_pattern": "Drop-Base-Drop"}) is True
    assert OddEnhancerScorer._is_supply_zone({"type": "supply"}) is True
    assert OddEnhancerScorer._is_supply_zone({"type": "demand"}) is False
    print("✓ test_supply_demand_pattern_detection PASSED — DBR/RBR=demand, RBD/DBD=supply")


# ════════════════════════════════════════════════════════════════
#  TEST 10: Enhancer 6 — Overlapping zones + HTF dominance
# ════════════════════════════════════════════════════════════════

def test_overlapping_zones_htf_dominance():
    """Book P73-74: overlapping zones + HTF stronger than LTF."""
    scorer = OddEnhancerScorer()

    zone = {"zone_low": 1.0800, "zone_high": 1.0810}
    # HTF zone overlaps + higher timeframe
    htf_zone = {"zone_low": 1.0795, "zone_high": 1.0815, "timeframe": "D1"}
    overlap, htf_dominates = scorer._check_overlapping(zone, htf_zone, timeframe="H1")
    assert overlap is True
    assert htf_dominates is True, "D1 should dominate H1"

    # HTF zone doesn't overlap
    htf_no_overlap = {"zone_low": 1.0700, "zone_high": 1.0750, "timeframe": "D1"}
    overlap, htf_dominates = scorer._check_overlapping(zone, htf_no_overlap, timeframe="H1")
    assert overlap is False
    assert htf_dominates is False

    # Same timeframe — no dominance
    htf_same = {"zone_low": 1.0795, "zone_high": 1.0815, "timeframe": "H1"}
    overlap, htf_dominates = scorer._check_overlapping(zone, htf_same, timeframe="H1")
    assert overlap is True
    assert htf_dominates is False, "Same TF should not dominate"

    # LTF — current dominates
    htf_ltf = {"zone_low": 1.0795, "zone_high": 1.0815, "timeframe": "M15"}
    overlap, htf_dominates = scorer._check_overlapping(zone, htf_ltf, timeframe="H1")
    assert overlap is True
    assert htf_dominates is False, "M15 should NOT dominate H1"

    print("✓ test_overlapping_zones_htf_dominance PASSED — overlap + TF hierarchy correct")


# ════════════════════════════════════════════════════════════════
#  TEST 11: Tier-B market-order entry (Book P74)
# ════════════════════════════════════════════════════════════════

def test_market_order_entry_triggers():
    """Book P74: pierce zone with close → enter at close."""
    # Build df where last candle closes inside the demand zone
    candles = []
    for i in range(10):
        candles.append(make_erc_candle(1.0850 + i*0.0001, 1.0851 + i*0.0001))
    # Last candle closes inside the zone (1.0800-1.0810)
    candles.append(make_erc_candle(1.0850, 1.0805))

    df = make_df(candles)
    zone = {
        "zone_low": 1.0800,
        "zone_high": 1.0810,
        "distal": 1.0800,
        "proximal": 1.0810,
        "sd_pattern": "Drop-Base-Rally",
    }

    sm = TierBEntryStateMachine()
    sig = sm.check_market_order_entry(zone, df)

    assert sig.triggered is True, f"Expected trigger, got: {sig.reason}"
    assert sig.entry_price == 1.0805
    assert sig.stop_loss == 1.0800  # distal
    assert sig.method == "market"
    print("✓ test_market_order_entry_triggers PASSED — pierce → entry at close")


# ════════════════════════════════════════════════════════════════
#  TEST 12: Tier-B confirmation entry (Book P75)
# ════════════════════════════════════════════════════════════════

def test_confirmation_entry_demand_zone():
    """Book P75: pierce + bullish momentum candle closing back above proximal."""
    # Demand zone 1.0800-1.0810. Last two candles:
    # - 2nd-to-last: pierce (close inside zone)
    # - last: bullish momentum candle closing back above proximal (1.0810)
    candles = []
    for i in range(8):
        candles.append(make_erc_candle(1.0850 + i*0.0001, 1.0851 + i*0.0001))
    # Pierce candle: closes at 1.0805 (inside zone)
    candles.append({
        "open": 1.0820, "high": 1.0822, "low": 1.0803, "close": 1.0805
    })
    # Bullish momentum candle: open=1.0805, close=1.0830, body=25, range=27 → strong
    candles.append({
        "open": 1.0805, "high": 1.0832, "low": 1.0803, "close": 1.0830
    })

    df = make_df(candles)
    zone = {
        "zone_low": 1.0800,
        "zone_high": 1.0810,
        "distal": 1.0800,
        "proximal": 1.0810,
        "sd_pattern": "Drop-Base-Rally",
    }

    sm = TierBEntryStateMachine()
    sig = sm.check_confirmation_entry(zone, df)

    assert sig.triggered is True, f"Expected trigger, got: {sig.reason}"
    assert sig.entry_price == 1.0830
    assert sig.stop_loss == 1.0800
    assert sig.method == "confirmation"
    assert sig.piercing_idx == 8
    assert sig.momentum_idx == 9
    print("✓ test_confirmation_entry_demand_zone PASSED — pierce + bullish momentum → entry")


# ════════════════════════════════════════════════════════════════
#  TEST 13: Confirmation entry on supply zone (bearish momentum)
# ════════════════════════════════════════════════════════════════

def test_confirmation_entry_supply_zone():
    """Book P75 mirror: supply zone + bearish momentum candle."""
    candles = []
    for i in range(8):
        candles.append(make_erc_candle(1.0850 + i*0.0001, 1.0851 + i*0.0001))
    # Pierce candle: closes at 1.0855 (inside supply zone 1.0850-1.0860)
    candles.append({
        "open": 1.0840, "high": 1.0858, "low": 1.0838, "close": 1.0855
    })
    # Bearish momentum candle: open=1.0855, close=1.0830, body=25, range=27
    candles.append({
        "open": 1.0855, "high": 1.0857, "low": 1.0828, "close": 1.0830
    })

    df = make_df(candles)
    zone = {
        "zone_low": 1.0850,
        "zone_high": 1.0860,
        "distal": 1.0860,
        "proximal": 1.0850,
        "sd_pattern": "Rally-Base-Drop",
    }

    sm = TierBEntryStateMachine()
    sig = sm.check_confirmation_entry(zone, df)

    assert sig.triggered is True, f"Expected trigger, got: {sig.reason}"
    assert sig.entry_price == 1.0830
    assert sig.stop_loss == 1.0860  # distal (above for supply)
    assert sig.method == "confirmation"
    print("✓ test_confirmation_entry_supply_zone PASSED — pierce + bearish momentum → entry")


# ════════════════════════════════════════════════════════════════
#  TEST 14: Confirmation entry — no momentum candle → no trigger
# ════════════════════════════════════════════════════════════════

def test_confirmation_no_momentum_no_trigger():
    """If pierce happens but no momentum candle follows, do not enter."""
    candles = []
    for i in range(8):
        candles.append(make_erc_candle(1.0850 + i*0.0001, 1.0851 + i*0.0001))
    # Pierce
    candles.append({
        "open": 1.0820, "high": 1.0822, "low": 1.0803, "close": 1.0805
    })
    # Indecision (doji) candle — NOT a momentum candle
    candles.append(make_indecision_candle(1.0805, size=0.0010))

    df = make_df(candles)
    zone = {
        "zone_low": 1.0800, "zone_high": 1.0810,
        "distal": 1.0800, "proximal": 1.0810,
        "sd_pattern": "Drop-Base-Rally",
    }

    sm = TierBEntryStateMachine()
    sig = sm.check_confirmation_entry(zone, df)

    assert sig.triggered is False
    assert "no momentum" in sig.reason.lower() or "momentum" in sig.reason.lower()
    print("✓ test_confirmation_no_momentum_no_trigger PASSED — doji → no trigger")


# ════════════════════════════════════════════════════════════════
#  TEST 15: No piercing candle → no market-order trigger
# ════════════════════════════════════════════════════════════════

def test_market_order_no_pierce_no_trigger():
    """If no candle closes inside the zone, do not enter."""
    candles = []
    for i in range(10):
        candles.append(make_erc_candle(1.0850 + i*0.0001, 1.0851 + i*0.0001))

    df = make_df(candles)
    zone = {
        "zone_low": 1.0800, "zone_high": 1.0810,
        "distal": 1.0800, "proximal": 1.0810,
        "sd_pattern": "Drop-Base-Rally",
    }

    sm = TierBEntryStateMachine()
    sig = sm.check_market_order_entry(zone, df)

    assert sig.triggered is False
    assert "no piercing" in sig.reason.lower() or "piercing" in sig.reason.lower()
    print("✓ test_market_order_no_pierce_no_trigger PASSED — no pierce → no trigger")


# ════════════════════════════════════════════════════════════════
#  TEST 16: Per-enhancer max scores reflect Book P77 (2/2/3/3)
# ════════════════════════════════════════════════════════════════

def test_per_enhancer_maxima():
    """Book P77: Enhancer 1 max=2, Enhancer 2 max=2, Enhancer 3 max=3, Enhancer 4 max=3."""
    scorer = OddEnhancerScorer()
    assert scorer.ENH1_MAX == 2.0, f"Enhancer 1 max should be 2, got {scorer.ENH1_MAX}"
    assert scorer.ENH2_MAX == 2.0, f"Enhancer 2 max should be 2, got {scorer.ENH2_MAX}"
    assert scorer.ENH3_MAX == 3.0, f"Enhancer 3 max should be 3, got {scorer.ENH3_MAX}"
    assert scorer.ENH4_MAX == 3.0, f"Enhancer 4 max should be 3, got {scorer.ENH4_MAX}"
    assert scorer.TOTAL_MAX == 10.0, f"Total max should be 10, got {scorer.TOTAL_MAX}"
    print("✓ test_per_enhancer_maxima PASSED — weights 2+2+3+3=10 (Book P77)")


# ════════════════════════════════════════════════════════════════
#  TEST 17: Strength of Move scoring tiers (0/1/2) per Book P77
# ════════════════════════════════════════════════════════════════

def test_strength_tiered_scoring():
    """Book P77: Strength enhancer scores 0/1/2 (not 0/1.5/3)."""
    scorer = OddEnhancerScorer()

    # Perfect demand zone with 2+ ERCs in departure → score 2.0
    candles = []
    for i in range(5):
        candles.append(make_erc_candle(1.0820 + i*0.0005, 1.0825 + i*0.0005))
    candles.append(make_erc_candle(1.0810, 1.0800))
    candles.append(make_erc_candle(1.0800, 1.0810))
    # 5 strong ERCs
    for i in range(5):
        candles.append(make_erc_candle(1.0810 + i*0.0020, 1.0830 + i*0.0020))
    for i in range(5):
        candles.append(make_erc_candle(1.0900 + i*0.0001, 1.0901 + i*0.0001))
    df = make_df(candles)
    zone = {"base_idx_start": 5, "base_idx_end": 7, "sd_pattern": "Drop-Base-Rally"}
    s = scorer._score_strength_of_move(zone, df)
    assert s.score == 2.0, f"Strong (5 ERCs) → expected 2.0, got {s.score}"

    # 1 ERC → score 1.0
    candles2 = []
    for i in range(5):
        candles2.append(make_erc_candle(1.0820 + i*0.0005, 1.0825 + i*0.0005))
    candles2.append(make_erc_candle(1.0810, 1.0800))
    candles2.append(make_erc_candle(1.0800, 1.0810))
    candles2.append(make_erc_candle(1.0810, 1.0830))  # 1 ERC
    for i in range(4):
        candles2.append(make_indecision_candle(1.0840 + i*0.0001, size=0.0008))
    for i in range(5):
        candles2.append(make_erc_candle(1.0900 + i*0.0001, 1.0901 + i*0.0001))
    df2 = make_df(candles2)
    s2 = scorer._score_strength_of_move(zone, df2)
    assert s2.score == 1.0, f"Moderate (1 ERC) → expected 1.0, got {s2.score}"

    # 0 ERCs → score 0.0
    candles3 = []
    for i in range(5):
        candles3.append(make_erc_candle(1.0820 + i*0.0005, 1.0825 + i*0.0005))
    candles3.append(make_erc_candle(1.0810, 1.0800))
    candles3.append(make_erc_candle(1.0800, 1.0810))
    for i in range(5):
        candles3.append(make_indecision_candle(1.0810 + i*0.0003, size=0.0015))
    for i in range(5):
        candles3.append(make_erc_candle(1.0900 + i*0.0001, 1.0901 + i*0.0001))
    df3 = make_df(candles3)
    s3 = scorer._score_strength_of_move(zone, df3)
    assert s3.score == 0.0, f"Weak (0 ERCs) → expected 0.0, got {s3.score}"

    print("✓ test_strength_tiered_scoring PASSED — 2/1/0 ERC tiers (Book P77)")


# ════════════════════════════════════════════════════════════════
#  TEST 18: Time at Zone scoring tiers (0/1/2) per Book P77
# ════════════════════════════════════════════════════════════════

def test_time_at_zone_tiered_scoring():
    """Book P77: Time-at-Zone enhancer scores 0/1/2 (not 0/1.5/3)."""
    scorer = OddEnhancerScorer()

    # 2-candle base → score 2.0
    s = scorer._score_time_at_zone({"base_idx_start": 0, "base_idx_end": 2}, pd.DataFrame())
    assert s.score == 2.0, f"2-candle base → expected 2.0, got {s.score}"

    # 3-candle base → score 2.0 (≤3 threshold)
    s = scorer._score_time_at_zone({"base_idx_start": 0, "base_idx_end": 3}, pd.DataFrame())
    assert s.score == 2.0, f"3-candle base → expected 2.0, got {s.score}"

    # 4-candle base → score 1.0 (4-5 range)
    s = scorer._score_time_at_zone({"base_idx_start": 0, "base_idx_end": 4}, pd.DataFrame())
    assert s.score == 1.0, f"4-candle base → expected 1.0, got {s.score}"

    # 5-candle base → score 1.0 (still in 4-5 range)
    s = scorer._score_time_at_zone({"base_idx_start": 0, "base_idx_end": 5}, pd.DataFrame())
    assert s.score == 1.0, f"5-candle base → expected 1.0, got {s.score}"

    # 6-candle base → score 0.0 (≥6)
    s = scorer._score_time_at_zone({"base_idx_start": 0, "base_idx_end": 6}, pd.DataFrame())
    assert s.score == 0.0, f"6-candle base → expected 0.0, got {s.score}"

    print("✓ test_time_at_zone_tiered_scoring PASSED — 2/1/0 candle tiers (Book P77)")


# ════════════════════════════════════════════════════════════════
#  TEST 19: PA confluence detection (Book Chapter 7)
# ════════════════════════════════════════════════════════════════

def test_pa_confluence_detection():
    """Book P80-88: PA pattern firing near zone → pa_confluence=True."""
    from analysis.high_reliability_patterns import DetectedPattern

    # Build df with last candle at index 19 (close to zone 1.0800-1.0810)
    candles = []
    for i in range(20):
        candles.append(make_erc_candle(1.0850 + i*0.0001, 1.0851 + i*0.0001))
    # Last candle's range overlaps the zone
    candles[19] = {"open": 1.0815, "high": 1.0818, "low": 1.0805, "close": 1.0810}
    df = make_df(candles)

    zone = {
        "zone_low": 1.0800, "zone_high": 1.0810,
        "distal": 1.0800, "proximal": 1.0810,
        "sd_pattern": "Drop-Base-Rally",
    }

    scorer = OddEnhancerScorer()

    # Case 1: pattern at last candle (idx 19) → confluence
    pat = DetectedPattern(
        pattern_name="Bullish Engulfing",
        type="Reversal",
        candle_index_or_time="19",
        near_zone=True,
        zone_type="Demand",
        reliability="High",
        direction="bullish",
        candle_index=19,
    )
    result = scorer.score_zone(zone, df, current_price=1.0810, pa_patterns=[pat])
    assert result.pa_confluence is True, "Pattern at zone → confluence should be True"
    assert result.pa_pattern == "Bullish Engulfing"
    print("✓ test_pa_confluence_detection PASSED — PA pattern at zone → confluence=True")

    # Case 2: pattern at old candle (idx 5) → NOT in lookback → no confluence
    pat_old = DetectedPattern(
        pattern_name="Pin Bar",
        type="Reversal",
        candle_index_or_time="5",
        near_zone=False,
        zone_type="None",
        reliability="Low",
        direction="bullish",
        candle_index=5,
    )
    result2 = scorer.score_zone(zone, df, current_price=1.0810, pa_patterns=[pat_old])
    assert result2.pa_confluence is False, "Pattern at old candle → no confluence"
    print("✓ test_pa_confluence_detection PASSED — old pattern → confluence=False")


# ════════════════════════════════════════════════════════════════
#  TEST 20: Score 5.5 example from Book P78
# ════════════════════════════════════════════════════════════════

def test_book_p78_score_5_5_skip():
    """
    Book P78 worked example: weak departure (1pt) + 6-candle base (0pt) +
    fresh (3pt) + R:R≈2 (1.5pt) = 5.5 → SKIP.
    """
    candles = []
    for i in range(5):
        candles.append(make_erc_candle(1.0820 + i*0.0005, 1.0825 + i*0.0005))
    # 6-candle base (≥6 → time = 0)
    for i in range(6):
        candles.append(make_erc_candle(1.0810, 1.0800))
    # 1 ERC + 4 indecision (1 ERC → strength = 1.0)
    candles.append(make_erc_candle(1.0810, 1.0830))
    for i in range(4):
        candles.append(make_indecision_candle(1.0840 + i*0.0001, size=0.0008))
    for i in range(10):
        candles.append(make_erc_candle(1.0900 + i*0.0001, 1.0901 + i*0.0001))

    df = make_df(candles)
    zone = make_perfect_demand_zone()
    zone["test_count"] = 0  # fresh = 3.0
    zone["base_idx_start"] = 5
    zone["base_idx_end"] = 11  # 6-candle base → time = 0.0
    # R:R ≈ 2 (entry=1.0810, stop=1.0800, TP=1.0830, reward=20, risk=10 → R:R=2)
    zone["opposing_zone_proximal"] = 1.0830

    scorer = OddEnhancerScorer()
    result = scorer.score_zone(zone, df, current_price=1.0900)

    # Expected: strength=1.0, time=0.0, fresh=3.0, RR=1.5 = 5.5
    # But time=0 triggers the hard gate, so SKIP
    assert result.tier == "SKIP", f"Expected SKIP, got {result.tier}"
    assert result.compulsory[1].score == 1.0  # 1 ERC
    assert result.compulsory[2].score == 0.0  # 6-candle base
    assert result.compulsory[3].score == 3.0  # fresh
    assert result.compulsory[4].score == 1.5  # R:R = 2
    assert result.total_score == 5.5, f"Expected 5.5, got {result.total_score}"
    print(f"✓ test_book_p78_score_5_5_skip PASSED — score 5.5/10 → SKIP (matches Book P78)")


# ════════════════════════════════════════════════════════════════
#  TEST RUNNER
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    tests = [
        test_tier_a_demand_zone_perfect,
        test_stale_zone_skipped,
        test_base_too_long_skipped,
        test_weak_departure_skipped,
        test_poor_rr_skipped,
        test_tier_b_confirmation_entry,
        test_freshness_tiered_scoring,
        test_rr_tiered_scoring,
        test_supply_demand_pattern_detection,
        test_overlapping_zones_htf_dominance,
        test_market_order_entry_triggers,
        test_confirmation_entry_demand_zone,
        test_confirmation_entry_supply_zone,
        test_confirmation_no_momentum_no_trigger,
        test_market_order_no_pierce_no_trigger,
        test_per_enhancer_maxima,
        test_strength_tiered_scoring,
        test_time_at_zone_tiered_scoring,
        test_pa_confluence_detection,
        test_book_p78_score_5_5_skip,
    ]

    print("=" * 64)
    print(f"  ODD ENHANCERS TEST SUITE — {len(tests)} tests")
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

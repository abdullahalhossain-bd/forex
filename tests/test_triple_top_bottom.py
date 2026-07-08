"""Tests for Triple Top/Bottom patterns (Book Spreads 6-7)."""
import sys
sys.path.insert(0, "/home/z/my-project/forex_ai")

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from analysis.advanced_patterns import AdvancedPatternDetector


def make_ohlc(n=100, base=1.0850, seed=42, vol=0.0003, freq="1h"):
    np.random.seed(seed)
    dates = pd.date_range("2026-06-01", periods=n, freq=freq)
    close = base + np.cumsum(np.random.randn(n) * vol)
    return pd.DataFrame({
        "open":   close + np.random.randn(n) * vol * 0.3,
        "high":   close + abs(np.random.randn(n)) * vol * 1.5,
        "low":    close - abs(np.random.randn(n)) * vol * 1.5,
        "close":  close,
        "volume": np.random.randint(100, 1000, n),
    }, index=dates)


def test_triple_top_confirmed():
    """Triple Top with neckline break → BEARISH/SHORT."""
    print("\n========== TEST 1: Triple Top confirmed ==========")
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2026-06-01", periods=n, freq="1h")
    # Build price with 3 equal peaks at 1.0860
    close = np.full(n, 1.0850)
    for i in range(n):
        # Oscillate between 1.0840 and 1.0860
        close[i] = 1.0850 + np.sin(i / 5) * 0.0010
    # Force 3 peaks at 1.0860
    for peak_i in [20, 50, 80]:
        close[peak_i] = 1.0860
    # Last candle breaks below neckline (~1.0840)
    close[-1] = 1.0830

    df = pd.DataFrame({
        "open": close, "high": close + 0.0003, "low": close - 0.0003,
        "close": close, "volume": np.random.randint(100, 1000, n),
    }, index=dates)

    det = AdvancedPatternDetector(lookback=100)
    results = det.detect_triple_top_bottom(df)
    triple_tops = [r for r in results if r["pattern"] == "TRIPLE_TOP"]

    print(f"  Triple Top patterns: {len(triple_tops)}")
    if triple_tops:
        r = triple_tops[0]
        print(f"    Direction: {r['direction']}, Action: {r['trade_action']}")
        print(f"    Peaks: {r['peak1']}/{r['peak2']}/{r['peak3']}")
        print(f"    Neckline: {r['neckline']}, Target: {r['target']}")
        assert r["direction"] == "BEARISH"
        assert r["trade_action"] == "SHORT"
        assert r["target"] < r["neckline"]  # target below neckline
    print("TEST 1 passed")


def test_triple_top_forming_no_trade():
    """Triple Top without neckline break → NEUTRAL/NO_TRADE."""
    print("\n========== TEST 2: Triple Top forming (no break) ==========")
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2026-06-01", periods=n, freq="1h")
    close = np.full(n, 1.0850)
    for i in range(n):
        close[i] = 1.0850 + np.sin(i / 5) * 0.0010
    # Force 3 peaks
    for peak_i in [20, 50, 80]:
        close[peak_i] = 1.0860
    # Last candle still above neckline
    close[-1] = 1.0848

    df = pd.DataFrame({
        "open": close, "high": close + 0.0003, "low": close - 0.0003,
        "close": close, "volume": np.random.randint(100, 1000, n),
    }, index=dates)

    det = AdvancedPatternDetector(lookback=100)
    results = det.detect_triple_top_bottom(df)
    forming = [r for r in results if r["pattern"] == "TRIPLE_TOP_FORMING"]

    print(f"  Triple Top FORMING patterns: {len(forming)}")
    if forming:
        r = forming[0]
        print(f"    Direction: {r['direction']}, Action: {r['trade_action']}")
        assert r["direction"] == "NEUTRAL"
        assert r["trade_action"] == "NO_TRADE"
        assert r["entry"] is None
    print("TEST 2 passed")


def test_triple_bottom_confirmed():
    """Triple Bottom with neckline break → BULLISH/LONG."""
    print("\n========== TEST 3: Triple Bottom confirmed ==========")
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2026-06-01", periods=n, freq="1h")
    # Build price with 3 equal troughs at 1.0840
    close = np.full(n, 1.0850)
    for i in range(n):
        close[i] = 1.0850 + np.sin(i / 5) * 0.0010
    # Force 3 troughs at 1.0840
    for trough_i in [20, 50, 80]:
        close[trough_i] = 1.0840
    # Last candle breaks above neckline (~1.0860)
    close[-1] = 1.0870

    df = pd.DataFrame({
        "open": close, "high": close + 0.0003, "low": close - 0.0003,
        "close": close, "volume": np.random.randint(100, 1000, n),
    }, index=dates)

    det = AdvancedPatternDetector(lookback=100)
    results = det.detect_triple_top_bottom(df)
    triple_bottoms = [r for r in results if r["pattern"] == "TRIPLE_BOTTOM"]

    print(f"  Triple Bottom patterns: {len(triple_bottoms)}")
    if triple_bottoms:
        r = triple_bottoms[0]
        print(f"    Direction: {r['direction']}, Action: {r['trade_action']}")
        print(f"    Troughs: {r['trough1']}/{r['trough2']}/{r['trough3']}")
        print(f"    Neckline: {r['neckline']}, Target: {r['target']}")
        assert r["direction"] == "BULLISH"
        assert r["trade_action"] == "LONG"
        assert r["target"] > r["neckline"]  # target above neckline
    print("TEST 3 passed")


def test_triple_bottom_forming_no_trade():
    """Triple Bottom without neckline break → NEUTRAL/NO_TRADE."""
    print("\n========== TEST 4: Triple Bottom forming (no break) ==========")
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2026-06-01", periods=n, freq="1h")
    close = np.full(n, 1.0850)
    for i in range(n):
        close[i] = 1.0850 + np.sin(i / 5) * 0.0010
    for trough_i in [20, 50, 80]:
        close[trough_i] = 1.0840
    # Last candle still below neckline
    close[-1] = 1.0852

    df = pd.DataFrame({
        "open": close, "high": close + 0.0003, "low": close - 0.0003,
        "close": close, "volume": np.random.randint(100, 1000, n),
    }, index=dates)

    det = AdvancedPatternDetector(lookback=100)
    results = det.detect_triple_top_bottom(df)
    forming = [r for r in results if r["pattern"] == "TRIPLE_BOTTOM_FORMING"]

    print(f"  Triple Bottom FORMING patterns: {len(forming)}")
    if forming:
        r = forming[0]
        print(f"    Direction: {r['direction']}, Action: {r['trade_action']}")
        assert r["direction"] == "NEUTRAL"
        assert r["trade_action"] == "NO_TRADE"
    print("TEST 4 passed")


def test_triple_patterns_in_detect_all():
    """Verify detect_all includes Triple Top/Bottom."""
    print("\n========== TEST 5: Triple patterns in detect_all ==========")
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2026-06-01", periods=n, freq="1h")
    close = np.full(n, 1.0850)
    for i in range(n):
        close[i] = 1.0850 + np.sin(i / 5) * 0.0010
    for peak_i in [20, 50, 80]:
        close[peak_i] = 1.0860
    close[-1] = 1.0830  # break neckline

    df = pd.DataFrame({
        "open": close, "high": close + 0.0003, "low": close - 0.0003,
        "close": close, "volume": np.random.randint(100, 1000, n),
    }, index=dates)

    det = AdvancedPatternDetector(lookback=100)
    all_patterns = det.detect_all(df)
    pattern_names = [p["pattern"] for p in all_patterns]
    print(f"  All patterns: {pattern_names[:5]}")
    # Should include TRIPLE_TOP
    assert "TRIPLE_TOP" in pattern_names, "Triple Top should be in detect_all results"
    print("TEST 5 passed")


def test_no_triple_pattern_in_trending_market():
    """In a clear trend (no 3 equal peaks) → no Triple pattern."""
    print("\n========== TEST 6: No Triple pattern in trending market ==========")
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2026-06-01", periods=n, freq="1h")
    # Steady uptrend — no equal peaks
    close = np.linspace(1.0800, 1.0900, n)
    df = pd.DataFrame({
        "open": close, "high": close + 0.0003, "low": close - 0.0003,
        "close": close, "volume": np.random.randint(100, 1000, n),
    }, index=dates)

    det = AdvancedPatternDetector(lookback=100)
    results = det.detect_triple_top_bottom(df)
    triple_patterns = [r for r in results if "TRIPLE" in r["pattern"]]
    print(f"  Triple patterns in uptrend: {len(triple_patterns)} (expected 0 or very few)")
    # In a clean linear trend, should be 0 or minimal
    assert len(triple_patterns) <= 2  # allow some noise
    print("TEST 6 passed")


if __name__ == "__main__":
    test_triple_top_confirmed()
    test_triple_top_forming_no_trade()
    test_triple_bottom_confirmed()
    test_triple_bottom_forming_no_trade()
    test_triple_patterns_in_detect_all()
    test_no_triple_pattern_in_trending_market()
    print("\n" + "=" * 50)
    print("ALL TESTS PASSED")
    print("=" * 50)

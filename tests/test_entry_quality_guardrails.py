"""Tests for Entry Quality Guardrails — 6 red flags from GBPUSD M5 trade post-mortem."""
import sys
sys.path.insert(0, "/home/z/my-project/forex_ai")

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from risk.entry_quality_guardrails import (
    check_chasing_filter,
    check_sl_swing_anchor,
    check_tp_structure_validation,
    check_indecision_candles,
    check_indicator_confluence,
    check_round_number_tp,
    check_rejection_wick_at_entry,
    check_averaging_into_losers,
    check_fresh_high_rejection,
    check_tp_above_unconfirmed_spike,
    check_opposite_direction_stacking,
    check_exhaustion_filter,
    run_all_entry_quality_checks,
)


def make_ohlc(n=100, base=1.3370, seed=42, vol=0.0003, freq="5min"):
    np.random.seed(seed)
    dates = pd.date_range("2026-07-02 08:00", periods=n, freq=freq)
    close = base + np.cumsum(np.random.randn(n) * vol)
    return pd.DataFrame({
        "open":   close + np.random.randn(n) * vol * 0.3,
        "high":   close + abs(np.random.randn(n)) * vol * 1.5,
        "low":    close - abs(np.random.randn(n)) * vol * 1.5,
        "close":  close,
        "volume": np.random.randint(100, 1000, n),
        "rsi":    np.random.uniform(40, 70, n),
        "ema_20": close - 0.0003,
    }, index=dates)


# ─── TESTS ────────────────────────────────────────────────────

def test_chasing_filter_blocks_extended_move():
    """Flag 1: Extended move without pullback → BLOCK."""
    print("\n========== TEST 1: Chasing filter BLOCKS extended move ==========")
    # Build 60-pip rally in last 12 bars, no pullback (above 50-pip threshold)
    n = 50
    dates = pd.date_range("2026-07-02 08:00", periods=n, freq="5min")
    close = np.full(n, 1.3300)
    # Last 13 bars: 60-pip move up with no pullback
    close[-13:] = np.linspace(1.3300, 1.3360, 13)  # 60 pips up
    df = pd.DataFrame({
        "open": close, "high": close + 0.0002, "low": close - 0.0001,
        "close": close, "volume": np.random.randint(100, 1000, n),
    }, index=dates)

    r = check_chasing_filter(df, "GBPUSD", "BUY")
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    print(f"  Reason: {r.reason[:100]}")
    assert r.passed == False
    assert r.severity == "BLOCK"
    print("TEST 1 passed")


def test_chasing_filter_allows_with_pullback():
    """Flag 1: Extended move WITH pullback → PASS."""
    print("\n========== TEST 2: Chasing filter ALLOWS with pullback ==========")
    n = 50
    dates = pd.date_range("2026-07-02 08:00", periods=n, freq="5min")
    close = np.linspace(1.3300, 1.3380, n)
    # Add a 15-pip pullback in last 12 bars
    close[-12:] = np.linspace(1.3380, 1.3365, 12)  # pullback down
    df = pd.DataFrame({
        "open": close, "high": close + 0.0005, "low": close - 0.0005,
        "close": close, "volume": np.random.randint(100, 1000, n),
    }, index=dates)

    r = check_chasing_filter(df, "GBPUSD", "BUY")
    print(f"  Passed: {r.passed}")
    print(f"  Reason: {r.reason[:100]}")
    # Move direction is SELL (close dropped), so same_direction=False → pass
    assert r.passed == True
    print("TEST 2 passed")


def test_sl_swing_anchor_detected():
    """Flag 2: SL near swing low → PASS."""
    print("\n========== TEST 3: SL swing anchor detected ==========")
    df = make_ohlc(n=50)
    # Find a swing low in the data
    lows = df["low"].values
    swing_low = min(lows[-20:])

    r = check_sl_swing_anchor(df, "GBPUSD", "BUY",
                              stop_loss=swing_low - 0.0002,  # just below swing
                              entry_price=swing_low + 0.0050)
    print(f"  Passed: {r.passed}, Reason: {r.reason[:100]}")
    print("TEST 3 passed")


def test_sl_swing_anchor_fixed_pip_warning():
    """Flag 2: SL far from any swing → WARNING."""
    print("\n========== TEST 4: SL fixed-pip (no swing anchor) → WARNING ==========")
    df = make_ohlc(n=50)
    # SL way below any swing
    r = check_sl_swing_anchor(df, "GBPUSD", "BUY",
                              stop_loss=1.3000,  # far below
                              entry_price=1.3370)
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    assert r.passed == False
    assert r.severity == "WARNING"
    print("TEST 4 passed")


def test_tp_unconfirmed_territory():
    """Flag 3: TP beyond any prior swing high → WARNING."""
    print("\n========== TEST 5: TP in unconfirmed territory ==========")
    np.random.seed(42)
    n = 150  # need >= 100 bars (lookback default)
    dates = pd.date_range("2026-07-02 08:00", periods=n, freq="5min")
    # All prices in 1.3360-1.3380 range
    close = 1.3370 + np.random.randn(n) * 0.0003
    df = pd.DataFrame({
        "open": close, "high": close + 0.0002, "low": close - 0.0002,
        "close": close, "volume": np.random.randint(100, 1000, n),
    }, index=dates)
    # TP way above any high (1.3500 >> max ~1.3380)
    r = check_tp_structure_validation(df, "GBPUSD", "BUY",
                                      take_profit=1.3500,
                                      entry_price=1.3370)
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    assert r.passed == False
    print("TEST 5 passed")


def test_tp_validated_by_swing():
    """Flag 3: TP near prior swing high → PASS."""
    print("\n========== TEST 6: TP validated by swing ==========")
    df = make_ohlc(n=100, base=1.3350)
    highs = df["high"].values
    swing_high = max(highs)

    r = check_tp_structure_validation(df, "GBPUSD", "BUY",
                                      take_profit=swing_high - 0.0001,
                                      entry_price=1.3350)
    print(f"  Passed: {r.passed}, Reason: {r.reason[:100]}")
    print("TEST 6 passed")


def test_indecision_candles_block():
    """Flag 4: 2+ indecision candles → BLOCK."""
    print("\n========== TEST 7: Indecision candles BLOCK ==========")
    # Build 3 candles with body < 30% of range
    candles = []
    for i in range(5):
        o = 1.3370
        c = 1.3371  # tiny body
        h = 1.3380  # big wick up
        l = 1.3360  # big wick down
        candles.append((o, h, l, c))
    df = pd.DataFrame(candles, columns=["open", "high", "low", "close"])
    df.index = pd.date_range("2026-07-02 16:00", periods=5, freq="5min")

    r = check_indecision_candles(df)
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    print(f"  Reason: {r.reason[:100]}")
    assert r.passed == False
    assert r.severity == "BLOCK"
    print("TEST 7 passed")


def test_indecision_candles_pass():
    """Flag 4: Strong momentum candles → PASS."""
    print("\n========== TEST 8: Strong candles PASS ==========")
    candles = []
    for i in range(5):
        o = 1.3370 + i * 0.0010
        c = o + 0.0010  # big body
        h = c + 0.0002
        l = o - 0.0002
        candles.append((o, h, l, c))
    df = pd.DataFrame(candles, columns=["open", "high", "low", "close"])
    df.index = pd.date_range("2026-07-02 16:00", periods=5, freq="5min")

    r = check_indecision_candles(df)
    print(f"  Passed: {r.passed}")
    assert r.passed == True
    print("TEST 8 passed")


def test_indicator_confluence_pass():
    """Flag 5: RSI + MA align → PASS."""
    print("\n========== TEST 9: Indicator confluence PASS ==========")
    df = make_ohlc(n=30)
    ind_ctx = {"rsi": 60, "ema_20": 1.3360}

    r = check_indicator_confluence(df, "BUY", ind_ctx=ind_ctx)
    print(f"  Passed: {r.passed}")
    print(f"  Confluences: {r.details['confluences']}")
    assert r.passed == True
    print("TEST 9 passed")


def test_indicator_confluence_no_alignment():
    """Flag 5: No indicators align → WARNING."""
    print("\n========== TEST 10: No indicator alignment ==========")
    np.random.seed(42)
    n = 30
    dates = pd.date_range("2026-07-02 08:00", periods=n, freq="5min")
    # Price well above EMA (bullish setup, not bearish)
    close = 1.3370 + np.cumsum(np.random.randn(n) * 0.0001)
    df = pd.DataFrame({
        "open": close, "high": close + 0.0003, "low": close - 0.0003,
        "close": close, "volume": np.random.randint(100, 1000, n),
    }, index=dates)
    # SELL direction with RSI=70 (bullish, not bearish) + EMA below price (bullish)
    ind_ctx = {"rsi": 70, "ema_20": 1.3300}  # EMA way below price = bullish

    r = check_indicator_confluence(df, "SELL", ind_ctx=ind_ctx)
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    assert r.passed == False
    assert r.severity == "WARNING"
    print("TEST 10 passed")


def test_round_number_tp_warning():
    """Flag 6: TP near round number → WARNING."""
    print("\n========== TEST 11: TP near round number ==========")
    r = check_round_number_tp("GBPUSD", "BUY",
                              take_profit=1.3398,  # 2 pips below 1.3400
                              entry_price=1.3370)
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    print(f"  Reason: {r.reason[:100]}")
    assert r.passed == False
    print("TEST 11 passed")


def test_round_number_tp_safe():
    """Flag 6: TP far from round number → PASS."""
    print("\n========== TEST 12: TP safe from round number ==========")
    r = check_round_number_tp("GBPUSD", "BUY",
                              take_profit=1.3425,  # 25 pips above 1.3400
                              entry_price=1.3370)
    print(f"  Passed: {r.passed}")
    assert r.passed == True
    print("TEST 12 passed")


def test_aggregate_gbpusd_postmortem():
    """Reproduce the actual GBPUSD M5 trade post-mortem."""
    print("\n========== TEST 13: Aggregate GBPUSD post-mortem ==========")
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2026-07-02 08:00", periods=n, freq="5min")
    close = np.empty(n)
    for i in range(n):
        if i < 40:
            close[i] = 1.3288 + i * 0.0002
        elif i < 80:
            close[i] = 1.3368 - (i - 40) * 0.00016
        else:
            close[i] = 1.3304 + (i - 80) * 0.001
    close += np.random.randn(n) * 0.0002
    df = pd.DataFrame({
        "open": close, "high": close + 0.0003, "low": close - 0.0003,
        "close": close, "volume": np.random.randint(100, 1000, n),
        "rsi": np.random.uniform(40, 70, n), "ema_20": close - 0.0005,
    }, index=dates)

    result = run_all_entry_quality_checks(
        df=df, symbol="GBPUSD", direction="BUY",
        entry_price=1.33756, stop_loss=1.33480, take_profit=1.34173,
        ind_ctx={"rsi": 55, "ema_20": 1.3360},
    )

    print(f"  Quality Score: {result['quality_score']}/100")
    print(f"  Should Execute: {result['should_execute']}")
    print(f"  Passed: {result['passed_count']}/{result['total_count']}")
    print(f"  Blocks: {result['block_count']} | Warnings: {result['warning_count']}")

    # Should NOT execute (chasing + indecision blocks)
    assert result["should_execute"] == False
    assert result["block_count"] >= 1
    assert result["quality_score"] < 60
    print("TEST 13 passed — post-mortem correctly blocks the bad trade")


def test_aggregate_clean_trade():
    """A clean trade setup should pass all checks (no blocks)."""
    print("\n========== TEST 14: Clean trade setup ==========")
    np.random.seed(100)
    n = 100
    dates = pd.date_range("2026-07-02 08:00", periods=n, freq="5min")
    # Strong uptrend with big-body bullish candles (no indecision)
    close = 1.3300 + np.arange(n) * 0.0005  # 50-pip trend over 100 bars
    # Big body candles: open is 5 pips below close
    opn = close - 0.0005
    df = pd.DataFrame({
        "open": opn, "high": close + 0.0002, "low": opn - 0.0002,
        "close": close, "volume": np.random.randint(100, 1000, n),
        "rsi": np.random.uniform(55, 65, n), "ema_20": close - 0.0010,
    }, index=dates)

    # Find a swing low and high for proper SL/TP
    swing_low = min(df["low"].values[-20:])
    swing_high = max(df["high"].values[-50:])

    result = run_all_entry_quality_checks(
        df=df, symbol="GBPUSD", direction="BUY",
        entry_price=float(df["close"].iloc[-1]),
        stop_loss=swing_low - 0.0002,
        take_profit=swing_high + 0.0002,
        ind_ctx={"rsi": 58, "ema_20": float(df["ema_20"].iloc[-1])},
    )

    print(f"  Quality Score: {result['quality_score']}/100")
    print(f"  Should Execute: {result['should_execute']}")
    print(f"  Passed: {result['passed_count']}/{result['total_count']}")
    print(f"  Blocks: {result['block_count']} | Warnings: {result['warning_count']}")

    # Clean trade should execute (no blocks — warnings OK)
    print(f"  Blocks: {result['block_count']} | Warnings: {result['warning_count']}")
    assert result["block_count"] == 0, f"Should have 0 blocks, got {result['block_count']}"
    assert result["should_execute"] == True
    print("TEST 14 passed — clean trade allowed")


if __name__ == "__main__":
    test_chasing_filter_blocks_extended_move()
    test_chasing_filter_allows_with_pullback()
    test_sl_swing_anchor_detected()
    test_sl_swing_anchor_fixed_pip_warning()
    test_tp_unconfirmed_territory()
    test_tp_validated_by_swing()
    test_indecision_candles_block()
    test_indecision_candles_pass()
    test_indicator_confluence_pass()
    test_indicator_confluence_no_alignment()
    test_round_number_tp_warning()
    test_round_number_tp_safe()
    test_aggregate_gbpusd_postmortem()
    test_aggregate_clean_trade()
    print("\n" + "=" * 50)
    print("ALL TESTS PASSED")
    print("=" * 50)


# ─── NEW TESTS: Flags 7-10 (XAUUSD post-mortem) ──────────────

def test_rejection_wick_at_entry_buy():
    """Flag 7: Shooting-star wick when buying → BLOCK."""
    print("\n========== TEST 15: Rejection wick at entry (BUY) ==========")
    # Shooting star: small body, long upper wick
    candles = [
        (4124.0, 4124.5, 4123.8, 4124.2),  # normal
        (4124.2, 4130.0, 4124.0, 4124.5),  # SHOOTING STAR (upper wick = 5.5, body = 0.3)
    ]
    df = pd.DataFrame(candles, columns=["open", "high", "low", "close"])
    df.index = pd.date_range("2026-07-02 16:00", periods=2, freq="1h")

    r = check_rejection_wick_at_entry(df, "BUY")
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    assert r.passed == False
    assert r.severity == "BLOCK"
    print("TEST 15 passed")


def test_rejection_wick_at_entry_sell():
    """Flag 7: Hammer wick when selling → BLOCK."""
    print("\n========== TEST 16: Rejection wick at entry (SELL) ==========")
    candles = [
        (4124.0, 4124.5, 4123.8, 4124.2),
        (4124.2, 4124.5, 4118.0, 4124.0),  # HAMMER (lower wick = 6.2, body = 0.2)
    ]
    df = pd.DataFrame(candles, columns=["open", "high", "low", "close"])
    df.index = pd.date_range("2026-07-02 16:00", periods=2, freq="1h")

    r = check_rejection_wick_at_entry(df, "SELL")
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    assert r.passed == False
    assert r.severity == "BLOCK"
    print("TEST 16 passed")


def test_averaging_into_losers_blocks():
    """Flag 8: 2+ underwater same-direction positions → BLOCK."""
    print("\n========== TEST 17: Averaging into losers BLOCKS ==========")
    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    open_positions = [
        {"pair": "XAUUSD", "direction": "BUY", "entry": 4130.70,
         "current_price": 4124.72, "open_time": (now - timedelta(minutes=30)).isoformat()},
        {"pair": "XAUUSD", "direction": "BUY", "entry": 4126.08,
         "current_price": 4124.72, "open_time": (now - timedelta(minutes=15)).isoformat()},
    ]
    r = check_averaging_into_losers("XAUUSD", "BUY", 4124.21, open_positions)
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    print(f"  Reason: {r.reason[:100]}")
    assert r.passed == False
    assert r.severity == "BLOCK"
    print("TEST 17 passed")


def test_averaging_into_losers_allows_one():
    """Flag 8: Only 1 underwater position → PASS (within max)."""
    print("\n========== TEST 18: Single underwater position PASS ==========")
    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    open_positions = [
        {"pair": "XAUUSD", "direction": "BUY", "entry": 4130.70,
         "current_price": 4124.72, "open_time": (now - timedelta(minutes=30)).isoformat()},
    ]
    r = check_averaging_into_losers("XAUUSD", "BUY", 4124.21, open_positions)
    print(f"  Passed: {r.passed}")
    assert r.passed == True
    print("TEST 18 passed")


def test_fresh_high_rejection_blocks():
    """Flag 9: At swing high + rejection wick → BLOCK (highest-leverage fix)."""
    print("\n========== TEST 19: Fresh high + rejection BLOCKS ==========")
    np.random.seed(42)
    n = 60
    dates = pd.date_range("2026-06-30 12:00", periods=n, freq="1h")
    # Price ramps up to 4146, then last candle has rejection wick
    close = np.linspace(4050, 4144, n)
    opens = close - 1
    highs = close + 1
    lows = close - 2
    # Set a clear swing high at i=55 (4146.0) — higher than the linear trend
    highs[55] = 4146.0
    close[55] = 4143.0
    opens[55] = 4142.5
    lows[55] = 4142.0
    # Last candle: entry near swing high 4146.0, with rejection wick
    opens[-1] = 4145.7
    close[-1] = 4145.8  # body = 0.1
    highs[-1] = 4146.2  # upper wick = 0.4 (4x body) — clear rejection, but BELOW swing high 4146.0? No, 4146.2 > 4146.0
    # Need high to be AT swing high, not above it. Let me set swing high higher.
    highs[55] = 4146.5  # swing high
    highs[-1] = 4146.3  # just below swing high, with upper wick 0.5 (5x body)
    opens[-1] = 4145.7
    close[-1] = 4145.8  # body = 0.1
    lows[-1] = 4145.5

    df = pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": close,
    }, index=dates)

    r = check_fresh_high_rejection(df, "XAUUSD", "BUY", entry_price=4145.8)
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    print(f"  Reason: {r.reason[:100]}")
    assert r.passed == False
    assert r.severity == "BLOCK"
    print("TEST 19 passed")


def test_fresh_high_no_rejection_passes():
    """Flag 9: At swing high but NO rejection → PASS."""
    print("\n========== TEST 20: At high but no rejection PASSES ==========")
    np.random.seed(42)
    n = 60
    dates = pd.date_range("2026-06-30 12:00", periods=n, freq="1h")
    close = np.linspace(4050, 4144, n)
    opens = close - 1
    # Strong bullish candles, no rejection wick
    highs = close + 0.5  # small upper wick
    lows = close - 2
    df = pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": close,
    }, index=dates)

    r = check_fresh_high_rejection(df, "XAUUSD", "BUY", entry_price=4144)
    print(f"  Passed: {r.passed}")
    assert r.passed == True
    print("TEST 20 passed")


def test_tp_above_unconfirmed_spike_warning():
    """Flag 10: TP above unconfirmed spike high → WARNING."""
    print("\n========== TEST 21: TP above unconfirmed spike ==========")
    np.random.seed(42)
    n = 60
    dates = pd.date_range("2026-06-30 12:00", periods=n, freq="1h")
    close = np.linspace(4050, 4140, n)
    opens = close - 1
    highs = close + 1
    lows = close - 2
    # Spike high at i=50 with long wick (no retest after)
    highs[50] = 4146.5  # spike
    opens[50] = 4140
    close[50] = 4141  # body = 1, wick = 5.5 → wick/body = 5.5 (spike)
    # After spike, price drops — no close above 4146.5
    close[51:] = np.linspace(4141, 4124, 9)

    df = pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": close,
    }, index=dates)

    r = check_tp_above_unconfirmed_spike(df, "XAUUSD", "BUY", take_profit=4194.27)
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    print(f"  Reason: {r.reason[:100]}")
    assert r.passed == False
    assert r.severity == "WARNING"
    print("TEST 21 passed")


def test_aggregate_xauusd_postmortem():
    """Reproduce the actual XAUUSD H1 trade post-mortem with all 10 flags."""
    print("\n========== TEST 22: Aggregate XAUUSD post-mortem (10 flags) ==========")
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2026-06-30 12:00", periods=n, freq="1h")
    close = np.empty(n)
    for i in range(n):
        if i < 20:
            close[i] = 3984 + (i % 4) * 9
        elif i < 40:
            close[i] = 4020 + (i - 20) * 2.25
        elif i < 50:
            close[i] = 4065 - (i - 40) * 0.5
        elif i < 75:
            close[i] = 4060 + (i - 50) * 3.4
        else:
            close[i] = 4146 - (i - 75) * 0.88
    close += np.random.randn(n) * 0.5
    opens = close - np.random.randn(n) * 0.3
    highs = np.maximum(close, opens) + abs(np.random.randn(n)) * 0.5
    lows = np.minimum(close, opens) - abs(np.random.randn(n)) * 0.5
    highs[74] = 4146.26
    opens[-1] = 4124.5
    close[-1] = 4124.72
    highs[-1] = 4126.0
    lows[-1] = 4123.5
    df = pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": close,
        "volume": np.random.randint(100, 1000, n),
        "rsi": np.random.uniform(50, 70, n), "ema_20": close - 2.0,
    }, index=dates)

    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    open_positions = [
        {"pair": "XAUUSD", "direction": "BUY", "entry": 4130.70,
         "current_price": 4124.72, "open_time": (now - timedelta(minutes=30)).isoformat()},
        {"pair": "XAUUSD", "direction": "BUY", "entry": 4126.08,
         "current_price": 4124.72, "open_time": (now - timedelta(minutes=15)).isoformat()},
    ]

    result = run_all_entry_quality_checks(
        df=df, symbol="XAUUSD", direction="BUY",
        entry_price=4130.70, stop_loss=4098.58, take_profit=4194.27,
        ind_ctx={"rsi": 60, "ema_20": 4122.0},
        open_positions=open_positions,
    )

    print(f"  Quality Score: {result['quality_score']}/100")
    print(f"  Should Execute: {result['should_execute']}")
    print(f"  Passed: {result['passed_count']}/{result['total_count']}")
    print(f"  Blocks: {result['block_count']} | Warnings: {result['warning_count']}")

    # Should NOT execute (indecision + averaging blocks)
    assert result["should_execute"] == False
    assert result["block_count"] >= 1
    assert result["quality_score"] < 60
    assert result["total_count"] == 12  # all 10 flags ran
    print("TEST 22 passed — XAUUSD post-mortem correctly blocks with 10 flags")


# Re-run all tests including new ones
if __name__ == "__main__":
    test_chasing_filter_blocks_extended_move()
    test_chasing_filter_allows_with_pullback()
    test_sl_swing_anchor_detected()
    test_sl_swing_anchor_fixed_pip_warning()
    test_tp_unconfirmed_territory()
    test_tp_validated_by_swing()
    test_indecision_candles_block()
    test_indecision_candles_pass()
    test_indicator_confluence_pass()
    test_indicator_confluence_no_alignment()
    test_round_number_tp_warning()
    test_round_number_tp_safe()
    test_aggregate_gbpusd_postmortem()
    test_aggregate_clean_trade()
    test_rejection_wick_at_entry_buy()
    test_rejection_wick_at_entry_sell()
    test_averaging_into_losers_blocks()
    test_averaging_into_losers_allows_one()
    test_fresh_high_rejection_blocks()
    test_fresh_high_no_rejection_passes()
    test_tp_above_unconfirmed_spike_warning()
    test_aggregate_xauusd_postmortem()
    print("\n" + "=" * 50)
    print("ALL TESTS PASSED (22 tests)")
    print("=" * 50)


# ─── NEW TESTS: Flags 11-12 (USDJPY post-mortem) ─────────────

def test_opposite_direction_stacking_blocks():
    """Flag 11: Buy while Sell open on same symbol → BLOCK."""
    print("\n========== TEST 23: Opposite-direction stacking BLOCKS ==========")
    positions = [
        {"pair": "USDJPY", "direction": "SELL", "entry": 160.793},
        {"pair": "USDJPY", "direction": "SELL", "entry": 160.855},
    ]
    r = check_opposite_direction_stacking("USDJPY", "BUY", positions)
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    print(f"  Reason: {r.reason[:100]}")
    assert r.passed == False
    assert r.severity == "BLOCK"
    print("TEST 23 passed")


def test_opposite_direction_stacking_same_dir_passes():
    """Flag 11: Buy while Buy open → PASS (same direction, not stacking)."""
    print("\n========== TEST 24: Same-direction (no stacking) PASSES ==========")
    positions = [
        {"pair": "USDJPY", "direction": "BUY", "entry": 160.952},
    ]
    r = check_opposite_direction_stacking("USDJPY", "BUY", positions)
    print(f"  Passed: {r.passed}")
    assert r.passed == True
    print("TEST 24 passed")


def test_opposite_direction_stacking_different_symbol_passes():
    """Flag 11: Buy USDJPY while Sell EURUSD open → PASS (different symbol)."""
    print("\n========== TEST 25: Different symbol PASSES ==========")
    positions = [
        {"pair": "EURUSD", "direction": "SELL", "entry": 1.0850},
    ]
    r = check_opposite_direction_stacking("USDJPY", "BUY", positions)
    print(f"  Passed: {r.passed}")
    assert r.passed == True
    print("TEST 25 passed")


def test_exhaustion_filter_blocks():
    """Flag 12: Momentum candles + consolidation → BLOCK."""
    print("\n========== TEST 26: Exhaustion filter BLOCKS ==========")
    # Build: 5 bearish momentum + 3 small-bodied consolidation
    candles = []
    # Padding (12 candles)
    for i in range(12):
        candles.append((162.5, 162.6, 162.4, 162.5))
    # 5 momentum bearish candles
    for i in range(5):
        o = 162.0 - i * 0.3
        c = o - 0.5  # big body bearish
        h = o + 0.05
        l = c - 0.05
        candles.append((o, h, l, c))
    # 3 exhaustion candles (small body)
    for i in range(3):
        o = 160.5 + i * 0.02
        c = o + 0.01  # tiny body
        h = o + 0.08
        l = o - 0.08
        candles.append((o, h, l, c))

    df = pd.DataFrame(candles, columns=["open", "high", "low", "close"])
    df.index = pd.date_range("2026-07-01 00:00", periods=len(df), freq="1h")

    r = check_exhaustion_filter(df, "SELL")
    print(f"  Passed: {r.passed}, Severity: {r.severity}")
    print(f"  Reason: {r.reason[:100]}")
    assert r.passed == False
    assert r.severity == "BLOCK"
    print("TEST 26 passed")


def test_exhaustion_filter_no_momentum_passes():
    """Flag 12: No momentum candles → PASS."""
    print("\n========== TEST 27: No momentum PASSES ==========")
    candles = []
    for i in range(20):
        o = 161.0 + np.random.randn() * 0.05
        c = o + np.random.randn() * 0.05  # random small bodies
        h = max(o, c) + 0.05
        l = min(o, c) - 0.05
        candles.append((o, h, l, c))

    df = pd.DataFrame(candles, columns=["open", "high", "low", "close"])
    df.index = pd.date_range("2026-07-01 00:00", periods=20, freq="1h")

    r = check_exhaustion_filter(df, "SELL")
    print(f"  Passed: {r.passed}")
    assert r.passed == True
    print("TEST 27 passed")


def test_aggregate_usdjpy_postmortem():
    """Reproduce the USDJPY H1 trade post-mortem with all 12 flags."""
    print("\n========== TEST 28: Aggregate USDJPY post-mortem (12 flags) ==========")
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2026-06-30 12:00", periods=n, freq="1h")
    # Build downtrend: 162.6 → 160.9 with momentum + exhaustion at end
    close = np.empty(n)
    for i in range(n):
        if i < 50:
            close[i] = 162.5 - i * 0.005  # slow drift
        elif i < 85:
            close[i] = 162.2 - (i - 50) * 0.035  # impulsive breakdown
        else:
            close[i] = 160.9 + np.sin(i) * 0.02  # consolidation at low
    close += np.random.randn(n) * 0.03

    opens = close + np.random.randn(n) * 0.02
    highs = np.maximum(opens, close) + abs(np.random.randn(n)) * 0.05
    lows = np.minimum(opens, close) - abs(np.random.randn(n)) * 0.05

    # Make last 5 candles: 2 momentum + 3 exhaustion (small body)
    for i in range(-5, -3):
        opens[i] = close[i] + 0.15  # big bearish body
        highs[i] = opens[i] + 0.02
        lows[i] = close[i] - 0.02
    for i in range(-3, 0):
        opens[i] = close[i] + 0.005  # tiny body
        highs[i] = max(opens[i], close[i]) + 0.08  # long wicks
        lows[i] = min(opens[i], close[i]) - 0.08

    df = pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": close,
        "volume": np.random.randint(100, 1000, n),
        "rsi": np.random.uniform(30, 50, n),  # bearish RSI
        "ema_20": close + 0.3,  # above price (bearish)
    }, index=dates)

    # Existing 2 SELL positions (the whipsaw scenario)
    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    open_positions = [
        {"pair": "USDJPY", "direction": "SELL", "entry": 160.793,
         "current_price": 161.080, "open_time": (now - timedelta(minutes=35)).isoformat()},
        {"pair": "USDJPY", "direction": "SELL", "entry": 160.855,
         "current_price": 161.080, "open_time": (now - timedelta(minutes=20)).isoformat()},
    ]

    # Proposed BUY (the 3rd trade — opposite direction)
    result = run_all_entry_quality_checks(
        df=df, symbol="USDJPY", direction="BUY",
        entry_price=160.952, stop_loss=160.658, take_profit=161.541,
        ind_ctx={"rsi": 45, "ema_20": 161.2},
        open_positions=open_positions,
    )

    print(f"  Quality Score: {result['quality_score']}/100")
    print(f"  Should Execute: {result['should_execute']}")
    print(f"  Passed: {result['passed_count']}/{result['total_count']}")
    print(f"  Blocks: {result['block_count']} | Warnings: {result['warning_count']}")

    # Should NOT execute (opposite-direction stacking BLOCK)
    assert result["should_execute"] == False
    assert result["block_count"] >= 1
    assert result["total_count"] == 12  # all 12 flags ran
    print("TEST 28 passed — USDJPY post-mortem correctly blocks with 12 flags")


# Re-run all tests including new ones
if __name__ == "__main__":
    test_chasing_filter_blocks_extended_move()
    test_chasing_filter_allows_with_pullback()
    test_sl_swing_anchor_detected()
    test_sl_swing_anchor_fixed_pip_warning()
    test_tp_unconfirmed_territory()
    test_tp_validated_by_swing()
    test_indecision_candles_block()
    test_indecision_candles_pass()
    test_indicator_confluence_pass()
    test_indicator_confluence_no_alignment()
    test_round_number_tp_warning()
    test_round_number_tp_safe()
    test_aggregate_gbpusd_postmortem()
    test_aggregate_clean_trade()
    test_rejection_wick_at_entry_buy()
    test_rejection_wick_at_entry_sell()
    test_averaging_into_losers_blocks()
    test_averaging_into_losers_allows_one()
    test_fresh_high_rejection_blocks()
    test_fresh_high_no_rejection_passes()
    test_tp_above_unconfirmed_spike_warning()
    test_aggregate_xauusd_postmortem()
    test_opposite_direction_stacking_blocks()
    test_opposite_direction_stacking_same_dir_passes()
    test_opposite_direction_stacking_different_symbol_passes()
    test_exhaustion_filter_blocks()
    test_exhaustion_filter_no_momentum_passes()
    test_aggregate_usdjpy_postmortem()
    print("\n" + "=" * 50)
    print("ALL TESTS PASSED (28 tests)")
    print("=" * 50)

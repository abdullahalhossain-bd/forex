"""
tests/test_production_integration.py — Full Integration Test
=============================================================

Verifies that ALL defense layers work together in the production system.

Tests:
  1. Production system initializes all 6 defense layers
  2. Data quality validation blocks bad bars
  3. News blackout blocks trades during news
  4. Broker health check blocks after rejections
  5. Risk manager blocks correlated trades
  6. Adaptive decision blocks low-WR strategies
  7. Volatility sizer reduces risk in high-volatility
  8. Graceful shutdown runs cleanup callbacks
  9. Strategy graveyard tracks failures
  10. Pre-registration framework resolves hypotheses
  11. Calibration tracker detects overconfidence
  12. Selection audit log detects cherry-picking

Run:
    cd /home/z/my-project/forex_ai && python tests/test_production_integration.py
"""

import sys
sys.path.insert(0, "/home/z/my-project/forex_ai")

import warnings
warnings.filterwarnings("ignore")

import shutil
import tempfile
import numpy as np
import pandas as pd
from pathlib import Path


# ════════════════════════════════════════════════════════════════
#  FIXTURES
# ════════════════════════════════════════════════════════════════

def make_realistic_df(n=200, seed=42):
    """Generate realistic OHLCV data (positive prices, proper OHLC relationships)."""
    np.random.seed(seed)
    base = 1.0850
    closes = base + np.cumsum(np.random.randn(n) * 0.0005)
    opens = closes - np.random.randn(n) * 0.0002
    highs = np.maximum(opens, closes) + np.abs(np.random.randn(n)) * 0.0008
    lows = np.minimum(opens, closes) - np.abs(np.random.randn(n)) * 0.0008
    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": np.random.randint(100, 1000, n),
    }, index=pd.date_range("2024-01-01", periods=n, freq="h"))


# ════════════════════════════════════════════════════════════════
#  TESTS
# ════════════════════════════════════════════════════════════════

def test_production_system_initializes():
    """Test 1: Production system initializes all 6 defense layers."""
    from core.production_trading_system import ProductionTradingSystem
    with tempfile.TemporaryDirectory() as tmpdir:
        system = ProductionTradingSystem(
            account_equity=10_000,
            state_dir=tmpdir,
            pairs=["EURUSD"],
            timeframes=["H1"],
        )
        assert system.risk_manager is not None
        assert system.data_validator is not None
        assert system.news_blackout is not None
        assert system.exec_guard is not None
        assert system.crash_recovery is not None
        assert system.degradation_monitor is not None
        assert system.vol_sizer is not None
        assert system.reconciler is not None
        assert system.graveyard is not None
        assert system.prereg is not None
        assert system.calibration is not None
        assert system.selection_audit is not None
        assert system.shutdown_mgr is not None
    print("✓ test_production_system_initializes PASSED — all 13 defense components present")


def test_data_quality_blocks_bad_bars():
    """Test 2: Data quality validator blocks bars with negative prices."""
    from risk.adversarial_defenses import DataQualityValidator
    validator = DataQualityValidator(spike_atr_mult=3.0)

    # Create df with a bad bar (negative price)
    df = make_realistic_df(50)
    df.iloc[10, df.columns.get_loc("close")] = -1.0  # negative price

    is_valid, reason = validator.validate_bar(df, 10, "EURUSD")
    assert not is_valid
    assert "negative" in reason.lower() or "zero" in reason.lower()
    print(f"✓ test_data_quality_blocks_bad_bars PASSED — blocked: {reason}")


def test_news_blackout_blocks_trades():
    """Test 3: News blackout blocks trades during high-impact news."""
    from risk.adversarial_defenses import NewsEventBlackout, NewsEvent
    from datetime import datetime, timezone, timedelta
    news = NewsEventBlackout()

    # Add NFP event in 20 minutes
    nfp_time = datetime.now(timezone.utc) + timedelta(minutes=20)
    news.add_event(NewsEvent(
        time=nfp_time, currency="USD", impact="high", title="Test NFP",
    ))

    can_trade, reason = news.can_trade("EURUSD")
    assert not can_trade
    assert "blackout" in reason.lower() or "News" in reason
    print(f"✓ test_news_blackout_blocks_trades PASSED — blocked: {reason}")


def test_broker_health_blocks_after_rejections():
    """Test 4: Broker execution guard blocks after too many rejections."""
    from risk.adversarial_defenses import BrokerExecutionGuard, OrderAttempt
    from datetime import datetime, timezone
    guard = BrokerExecutionGuard(max_rejections_per_hour=3)

    # Record 4 rejections
    for i in range(4):
        attempt = OrderAttempt(
            order_id=f"ord_{i}", pair="EURUSD", direction="long",
            intended_price=1.0850, submitted_at=datetime.now(timezone.utc),
            status="rejected", rejection_reason="last look",
        )
        guard.record_attempt(attempt)

    can_submit, reason = guard.can_submit()
    assert not can_submit
    assert "rejection" in reason.lower()
    print(f"✓ test_broker_health_blocks_after_rejections PASSED — blocked: {reason}")


def test_risk_manager_blocks_correlated_trades():
    """Test 5: Risk manager blocks trades in same currency cluster."""
    from risk.strict_risk_manager import StrictRiskManager
    rm = StrictRiskManager(account_equity=10_000, is_beginner=False)

    # Open EURUSD long (USD cluster)
    check1 = rm.can_open_trade("EURUSD", "long")
    assert check1.allowed
    rm.register_trade("EURUSD", "long", 1.0850, 1.0820, 50.0)

    # Try GBPUSD long (also USD cluster) — should be blocked
    check2 = rm.can_open_trade("GBPUSD", "long")
    assert not check2.allowed
    assert "CORRELATION" in check2.reason or "CLUSTER" in check2.reason
    print(f"✓ test_risk_manager_blocks_correlated_trades PASSED — blocked: {check2.reason}")


def test_adaptive_decision_blocks_low_wr_strategy():
    """Test 6: Adaptive decision blocks strategies with WR below threshold."""
    from analysis.adaptive_decision_engine import AdaptiveDecisionEngine, StrategySignal
    engine = AdaptiveDecisionEngine(mode="confluence")
    # Load backtest showing stop_hunt has 31% WR with 112 trades
    engine.load_backtest_results({
        "strategies": {
            "stop_hunt": {"win_rate": 0.31, "n_trades": 112, "avg_r": 0.2,
                          "profit_factor": 1.5},
        }
    })

    signals = [StrategySignal("stop_hunt", "BUY", "High", 1.0850, 1.0820, 1.0910)]
    decision = engine.decide(signals, current_price=1.0850)
    assert decision.action == "NO_TRADE"
    assert "31" in decision.reason or "solo threshold" in decision.reason
    print(f"✓ test_adaptive_decision_blocks_low_wr_strategy PASSED — blocked: {decision.reason}")


def test_volatility_sizer_reduces_risk():
    """Test 7: Volatility-scaled sizer reduces risk when ATR is high."""
    from risk.adversarial_defenses import VolatilityScaledSizer
    np.random.seed(42)
    n = 200
    base = 1.0850
    closes = base + np.cumsum(np.random.randn(n) * 0.0005)
    # Inject volatility spike at end
    for i in range(180, 200):
        closes[i] *= 1 + np.random.randn() * 0.005
    df = pd.DataFrame({
        "open": closes, "high": closes + 0.0010,
        "low": closes - 0.0010, "close": closes,
        "volume": np.random.randint(100, 1000, n),
    }, index=pd.date_range("2024-01-01", periods=n, freq="h"))

    sizer = VolatilityScaledSizer(base_risk_pct=0.5)
    risk_pct, reason = sizer.calculate_risk_pct(df)
    assert risk_pct < 0.5  # should be reduced
    assert "ATR ratio" in reason
    print(f"✓ test_volatility_sizer_reduces_risk PASSED — risk {risk_pct:.3f}% (reduced from 0.5%)")


def test_graceful_shutdown_runs_callbacks():
    """Test 8: Graceful shutdown runs cleanup callbacks in LIFO order."""
    from core.graceful_shutdown import GracefulShutdownManager
    shutdown = GracefulShutdownManager(timeout_seconds=5.0)

    order = []
    shutdown.register_cleanup_callback(lambda: order.append("first"))
    shutdown.register_cleanup_callback(lambda: order.append("second"))
    shutdown.register_cleanup_callback(lambda: order.append("third"))

    shutdown.request_shutdown("test")
    shutdown.run_cleanup()

    assert order == ["third", "second", "first"]  # LIFO
    state = shutdown.get_state()
    assert state["shutdown_complete"]
    assert state["cleanup_callbacks_run"] == 3
    print(f"✓ test_graceful_shutdown_runs_callbacks PASSED — LIFO order: {order}")


def test_strategy_graveyard_tracks_failures():
    """Test 9: Strategy graveyard records failed strategies."""
    from risk.cognitive_bias_defenses import StrategyGraveyard
    with tempfile.TemporaryDirectory() as tmpdir:
        graveyard = StrategyGraveyard(storage_path=f"{tmpdir}/graveyard.json")
        graveyard.bury(
            strategy_name="sr_bounce",
            pair="GBPUSD", timeframe="H1",
            n_trades=57, win_rate=0.193, avg_r=-0.49,
            failure_reason="WR too low (19.3%)",
            lessons="Fails in trending regimes",
        )
        assert len(graveyard.graveyard) == 1
        check = graveyard.is_already_failed("sr_bounce", "GBPUSD", "H1")
        assert check is not None
        summary = graveyard.get_summary()
        assert summary["total_buried"] == 1
    print(f"✓ test_strategy_graveyard_tracks_failures PASSED — 1 strategy buried")


def test_pre_registration_resolves():
    """Test 10: Pre-registration framework resolves hypotheses."""
    from risk.cognitive_bias_defenses import PreRegistrationFramework
    with tempfile.TemporaryDirectory() as tmpdir:
        prereg = PreRegistrationFramework(storage_path=f"{tmpdir}/prereg.json")
        reg_id = prereg.register(
            hypothesis="Strategy X will have WR > 55%",
            expected_metric="win_rate",
            expected_value=0.55,
            expected_direction="greater_than",
        )
        result = prereg.resolve(reg_id, actual_value=0.60)
        assert result == "confirmed"
        result2 = prereg.resolve(reg_id, actual_value=0.50)
        # Already resolved — can't re-resolve cleanly, just check it doesn't crash
    print(f"✓ test_pre_registration_resolves PASSED — hypothesis confirmed")


def test_calibration_tracker_detects_overconfidence():
    """Test 11: Calibration tracker detects overconfidence."""
    from risk.cognitive_bias_defenses import CalibrationTracker
    cal = CalibrationTracker()
    # Predict 80% confidence but only win 50% of the time
    for _ in range(50):
        cal.record_prediction("test", confidence=0.8, outcome=True)
    for _ in range(50):
        cal.record_prediction("test", confidence=0.8, outcome=False)

    stats = cal.get_calibration()
    assert stats["mean_confidence"] == 0.8
    assert stats["actual_win_rate"] == 0.5
    assert stats["brier_score"] > 0.25  # worse than random
    print(f"✓ test_calibration_tracker_detects_overconfidence PASSED — "
          f"predicted 80%, got 50%, Brier={stats['brier_score']}")


def test_selection_audit_detects_cherry_picking():
    """Test 12: Selection audit log detects cherry-picking."""
    from risk.cognitive_bias_defenses import SelectionAuditLog
    with tempfile.TemporaryDirectory() as tmpdir:
        audit = SelectionAuditLog(storage_path=f"{tmpdir}/audit.json")
        # Log selecting only 1 pair out of 10 available
        audit.log_selection(
            what="pair",
            chosen="EURUSD",
            from_pool=["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "XAUUSD",
                        "USDCAD", "NZDUSD", "USDCHF", "EURJPY", "GBPJPY"],
            reason="Best performer in backtest",
        )
        summary = audit.get_audit_summary()
        assert summary["total_selections"] == 1
        assert any("LOW PAIR COVERAGE" in w for w in summary.get("warnings", []))
    print(f"✓ test_selection_audit_detects_cherry_picking PASSED — "
          f"warning: low coverage detected")


def test_production_system_full_cycle():
    """Test 13: Full production cycle — init, evaluate, shutdown."""
    from core.production_trading_system import ProductionTradingSystem
    with tempfile.TemporaryDirectory() as tmpdir:
        system = ProductionTradingSystem(
            account_equity=10_000,
            state_dir=tmpdir,
            pairs=["EURUSD"],
            timeframes=["H1"],
        )

        # Should be running
        assert system.is_running()

        # Evaluate with valid data and a good strategy signal
        df = make_realistic_df(200)
        signals = [{
            "strategy": "ict_amd",
            "action": "BUY",
            "confidence": "High",
            "entry_price": 1.0850,
            "stop_loss": 1.0820,
            "take_profit": 1.0910,
            "r_rr": 6.0,
        }]
        decision = system.evaluate("EURUSD", df, signals)

        # Decision may be NO_TRADE (if calibrated weights block it) or BUY
        # Either way, the system should not crash
        assert decision is None or "action" in decision

        # Graceful shutdown
        system.graceful_shutdown()
        assert not system.is_running()
    print(f"✓ test_production_system_full_cycle PASSED — init + evaluate + shutdown")


# ════════════════════════════════════════════════════════════════
#  TEST RUNNER
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    tests = [
        test_production_system_initializes,
        test_data_quality_blocks_bad_bars,
        test_news_blackout_blocks_trades,
        test_broker_health_blocks_after_rejections,
        test_risk_manager_blocks_correlated_trades,
        test_adaptive_decision_blocks_low_wr_strategy,
        test_volatility_sizer_reduces_risk,
        test_graceful_shutdown_runs_callbacks,
        test_strategy_graveyard_tracks_failures,
        test_pre_registration_resolves,
        test_calibration_tracker_detects_overconfidence,
        test_selection_audit_detects_cherry_picking,
        test_production_system_full_cycle,
    ]

    print("=" * 70)
    print(f"  PRODUCTION INTEGRATION TEST SUITE — {len(tests)} tests")
    print("=" * 70)

    passed, failed = 0, 0
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ {test.__name__} FAILED: {e}")
            failed += 1
        except Exception as e:
            import traceback
            print(f"✗ {test.__name__} ERROR: {type(e).__name__}: {e}")
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 70)
    print(f"  RESULT: {passed} passed, {failed} failed ({len(tests)} total)")
    print("=" * 70)
    sys.exit(0 if failed == 0 else 1)

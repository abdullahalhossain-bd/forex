"""
tests/test_adaptive_backtest_system.py — Test the new adaptive backtest system
==============================================================================

Tests:
  • MT5BulkFetcher — pair discovery + synthetic fallback
  • PerStrategyTester — independent strategy testing
  • AdaptiveDecisionEngine — three modes (single/confluence/strict)
  • DecisionBridge — unified → adaptive conversion
  • Solves the "multiple mandatory = no trades" problem

Run:
    cd /home/z/my-project/forex_ai && python tests/test_adaptive_backtest_system.py
"""

import sys
sys.path.insert(0, "/home/z/my-project/forex_ai")

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from backtest.mt5_bulk_fetcher import MT5BulkFetcher, PairInfo
from backtest.per_strategy_tester import PerStrategyTester, TradeSimulator, Trade
from analysis.adaptive_decision_engine import (
    AdaptiveDecisionEngine, StrategySignal, Decision,
    MIN_WIN_RATE_SOLO, CONFIDENCE_HIGH_MIN, CONFIDENCE_MED_MIN,
)
from analysis.decision_bridge import UnifiedToAdaptiveBridge, make_adaptive_decision


# ════════════════════════════════════════════════════════════════
#  FIXTURES
# ════════════════════════════════════════════════════════════════

def make_synthetic_df(n=500, seed=42):
    """Generate synthetic OHLCV for testing."""
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    base = 1.0850
    returns = np.random.randn(n) * 0.0005
    closes = base * np.exp(np.cumsum(returns))
    highs = closes + np.abs(np.random.randn(n)) * 0.0008
    lows = closes - np.abs(np.random.randn(n)) * 0.0008
    opens = closes + np.random.randn(n) * 0.0003
    return pd.DataFrame({"open": opens, "high": highs, "low": lows,
                         "close": closes, "volume": np.random.randint(100, 1000, n)},
                        index=dates)


# ════════════════════════════════════════════════════════════════
#  TEST 1: MT5BulkFetcher — pair discovery (synthetic fallback)
# ════════════════════════════════════════════════════════════════

def test_mt5_fetcher_pair_discovery():
    """Fetcher discovers pairs (or falls back to defaults if MT5 unavailable)."""
    fetcher = MT5BulkFetcher()
    pairs = fetcher.discover_pairs()
    assert len(pairs) > 0, "Should discover at least some pairs"
    # Default pairs include EURUSD
    symbols = [p.symbol for p in pairs]
    assert "EURUSD" in symbols, "EURUSD should be in discovered pairs"
    # Each pair has required fields
    for p in pairs:
        assert isinstance(p, PairInfo)
        assert p.symbol
        assert p.category in ("forex_majors", "forex_crosses", "metals",
                              "indices", "crypto", "energy", "other")
    print(f"✓ test_mt5_fetcher_pair_discovery PASSED — {len(pairs)} pairs discovered")


# ════════════════════════════════════════════════════════════════
#  TEST 2: MT5BulkFetcher — synthetic data generation
# ════════════════════════════════════════════════════════════════

def test_mt5_fetcher_synthetic_data():
    """Fetcher generates synthetic data when MT5 unavailable."""
    fetcher = MT5BulkFetcher()
    result = fetcher.fetch("EURUSD", "H1", n_candles=200, use_cache=False)
    assert result.df is not None
    assert len(result.df) == 200
    assert result.source in ("mt5", "cache", "synthetic")
    # Verify OHLCV columns
    for col in ("open", "high", "low", "close"):
        assert col in result.df.columns
    # High ≥ max(open, close) and Low ≤ min(open, close) for each bar
    df = result.df
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    print(f"✓ test_mt5_fetcher_synthetic_data PASSED — 200 candles, source={result.source}")


# ════════════════════════════════════════════════════════════════
#  TEST 3: TradeSimulator — long trade hits TP
# ════════════════════════════════════════════════════════════════

def test_trade_simulator_long_tp():
    """Long trade hits TP when price rises."""
    n = 50
    np.random.seed(123)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    # Build a clear uptrend: 1.0850 → 1.1000
    closes = np.linspace(1.0850, 1.1000, n)
    opens = closes - 0.0005
    highs = closes + 0.0010
    lows = closes - 0.0010
    df = pd.DataFrame({"open": opens, "high": highs, "low": lows,
                       "close": closes, "volume": 1000}, index=dates)

    sim = TradeSimulator(spread_pips=0.0, slippage_pips=0.0, max_hold_bars=20)
    # Entry at bar 5, stop below, TP above — uptrend will hit TP
    exit_idx, exit_price, reason = sim.simulate(
        df, entry_idx=5, direction="long",
        entry_price=float(closes[5]), stop_loss=float(closes[5]) - 0.0050,
        take_profit=float(closes[5]) + 0.0050,
        pip_size=0.0001,
    )
    assert reason == "TP", f"Expected TP, got {reason}"
    print(f"✓ test_trade_simulator_long_tp PASSED — TP hit at idx {exit_idx}")


# ════════════════════════════════════════════════════════════════
#  TEST 4: TradeSimulator — short trade hits SL
# ════════════════════════════════════════════════════════════════

def test_trade_simulator_short_sl():
    """Short trade hits SL when price rises."""
    n = 50
    np.random.seed(456)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    # Build a clear uptrend: 1.0850 → 1.1000
    closes = np.linspace(1.0850, 1.1000, n)
    opens = closes - 0.0005
    highs = closes + 0.0010
    lows = closes - 0.0010
    df = pd.DataFrame({"open": opens, "high": highs, "low": lows,
                       "close": closes, "volume": 1000}, index=dates)

    sim = TradeSimulator(spread_pips=0.0, slippage_pips=0.0, max_hold_bars=20)
    # Short entry at bar 5, stop above, TP below — uptrend will hit SL
    exit_idx, exit_price, reason = sim.simulate(
        df, entry_idx=5, direction="short",
        entry_price=float(closes[5]), stop_loss=float(closes[5]) + 0.0050,
        take_profit=float(closes[5]) - 0.0050,
        pip_size=0.0001,
    )
    assert reason == "SL", f"Expected SL, got {reason}"
    print(f"✓ test_trade_simulator_short_sl PASSED — SL hit at idx {exit_idx}")


# ════════════════════════════════════════════════════════════════
#  TEST 5: PerStrategyTester — runs all strategies independently
# ════════════════════════════════════════════════════════════════

def test_per_strategy_tester_runs():
    """PerStrategyTester runs all strategies on synthetic data."""
    df = make_synthetic_df(n=500)
    tester = PerStrategyTester(max_hold_bars=50)
    results = tester.run_all(df, pair="EURUSD", timeframe="H1")

    assert "strategies" in results
    assert "summary" in results
    assert results["summary"]["total_strategies"] >= 7  # at least 7 strategies tested
    # At least one strategy should produce trades on this data
    total_trades = sum(r.n_trades for r in results["strategies"].values())
    assert total_trades > 0, "Expected at least some trades"

    # Verify each result has correct structure
    for name, result in results["strategies"].items():
        assert hasattr(result, "n_trades")
        assert hasattr(result, "win_rate")
        assert hasattr(result, "by_confidence")
        assert hasattr(result, "by_tactic")
        assert hasattr(result, "trades")
    print(f"✓ test_per_strategy_tester_runs PASSED — {total_trades} total trades across strategies")


# ════════════════════════════════════════════════════════════════
#  TEST 6: AdaptiveDecisionEngine — single mode allows solo trades
# ════════════════════════════════════════════════════════════════

def test_adaptive_single_mode_allows_solo():
    """Single mode: one strategy with good WR can trade alone."""
    engine = AdaptiveDecisionEngine(mode="single")
    # Simulate backtest with good WR for pin_bar
    engine.load_backtest_results({
        "strategies": {
            "pin_bar": {"win_rate": 0.55, "n_trades": 20, "avg_r": 0.4, "profit_factor": 1.8},
        }
    })

    # Single signal — should be allowed
    signals = [StrategySignal("pin_bar", "BUY", "Medium", 1.0850, 1.0820, 1.0910)]
    decision = engine.decide(signals, current_price=1.0850)
    assert decision.action == "BUY", f"Single mode should allow solo: {decision.reason}"
    print(f"✓ test_adaptive_single_mode_allows_solo PASSED — solo BUY allowed")


# ════════════════════════════════════════════════════════════════
#  TEST 7: AdaptiveDecisionEngine — strict mode requires 2+ strategies
# ════════════════════════════════════════════════════════════════

def test_adaptive_strict_mode_blocks_solo():
    """Strict mode: single strategy cannot trade alone (legacy behavior)."""
    engine = AdaptiveDecisionEngine(mode="strict")
    engine.load_backtest_results({
        "strategies": {
            "pin_bar": {"win_rate": 0.60, "n_trades": 20, "avg_r": 0.5, "profit_factor": 2.0},
        }
    })

    signals = [StrategySignal("pin_bar", "BUY", "Medium", 1.0850, 1.0820, 1.0910)]
    decision = engine.decide(signals, current_price=1.0850)
    assert decision.action == "NO_TRADE", f"Strict mode should block solo: {decision.reason}"
    assert "need ≥2" in decision.reason or "Strict" in decision.reason
    print(f"✓ test_adaptive_strict_mode_blocks_solo PASSED — strict blocks solo")


# ════════════════════════════════════════════════════════════════
#  TEST 8: AdaptiveDecisionEngine — low WR strategy blocked in single mode
# ════════════════════════════════════════════════════════════════

def test_adaptive_blocks_low_wr_strategy():
    """Single mode: strategy with WR < 45% should be blocked (with enough data)."""
    engine = AdaptiveDecisionEngine(mode="single")
    engine.load_backtest_results({
        "strategies": {
            "bad_strategy": {"win_rate": 0.30, "n_trades": 50, "avg_r": -0.5, "profit_factor": 0.5},
        }
    })

    signals = [StrategySignal("bad_strategy", "BUY", "Medium", 1.0850, 1.0820, 1.0910)]
    decision = engine.decide(signals, current_price=1.0850)
    assert decision.action == "NO_TRADE", f"Low-WR strategy should be blocked: {decision.reason}"
    assert "30.0%" in decision.reason
    print(f"✓ test_adaptive_blocks_low_wr_strategy PASSED — 30% WR blocked")


# ════════════════════════════════════════════════════════════════
#  TEST 9: AdaptiveDecisionEngine — uncalibrated strategy allowed
# ════════════════════════════════════════════════════════════════

def test_adaptive_allows_uncalibrated():
    """Uncalibrated strategy (n=0) gets benefit of the doubt."""
    engine = AdaptiveDecisionEngine(mode="single")
    # Load calibration data that DOESN'T include this strategy
    engine.load_backtest_results({
        "strategies": {
            "other_strategy": {"win_rate": 0.55, "n_trades": 30, "avg_r": 0.4, "profit_factor": 1.8},
        }
    })

    # New strategy that wasn't in backtest
    signals = [StrategySignal("new_strategy", "BUY", "Medium", 1.0850, 1.0820, 1.0910)]
    decision = engine.decide(signals, current_price=1.0850)
    assert decision.action == "BUY", f"Uncalibrated should be allowed: {decision.reason}"
    print(f"✓ test_adaptive_allows_uncalibrated PASSED — new strategy allowed")


# ════════════════════════════════════════════════════════════════
#  TEST 10: AdaptiveDecisionEngine — confluence mode (2 strategies agreeing)
# ════════════════════════════════════════════════════════════════

def test_adaptive_confluence_two_agreeing():
    """Confluence mode: 2 strategies agreeing → trade, higher confidence."""
    engine = AdaptiveDecisionEngine(mode="confluence")
    engine.load_backtest_results({
        "strategies": {
            "pin_bar":     {"win_rate": 0.55, "n_trades": 20, "avg_r": 0.4, "profit_factor": 1.8},
            "stop_hunt":   {"win_rate": 0.60, "n_trades": 15, "avg_r": 0.5, "profit_factor": 2.2},
        }
    })

    signals = [
        StrategySignal("pin_bar", "BUY", "Medium", 1.0850, 1.0820, 1.0910),
        StrategySignal("stop_hunt", "BUY", "High", 1.0850, 1.0825, 1.0905),
    ]
    decision = engine.decide(signals, current_price=1.0850)
    assert decision.action == "BUY"
    assert decision.confidence == "High"  # 2 agreeing with good scores
    assert len(decision.agreeing_strategies) == 2
    print(f"✓ test_adaptive_confluence_two_agreeing PASSED — 2 agree → High confidence")


# ════════════════════════════════════════════════════════════════
#  TEST 11: AdaptiveDecisionEngine — disagreement handling
# ════════════════════════════════════════════════════════════════

def test_adaptive_disagreement():
    """When strategies disagree, the higher-scored direction wins."""
    engine = AdaptiveDecisionEngine(mode="confluence")
    engine.load_backtest_results({
        "strategies": {
            "pin_bar":     {"win_rate": 0.55, "n_trades": 20, "avg_r": 0.4, "profit_factor": 1.8},
            "ict_amd":     {"win_rate": 0.58, "n_trades": 10, "avg_r": 0.6, "profit_factor": 2.5},
        }
    })

    # pin_bar BUY (weight 1.5 × 1.1 = 1.65) vs ict_amd SELL (weight 3.0 × 1.16 = 3.48)
    signals = [
        StrategySignal("pin_bar", "BUY", "Medium", 1.0850, 1.0820, 1.0910),
        StrategySignal("ict_amd", "SELL", "High", 1.0850, 1.0880, 1.0790),
    ]
    decision = engine.decide(signals, current_price=1.0850)
    assert decision.action == "SELL", f"ict_amd (higher weight) should win: {decision.reason}"
    assert "ict_amd" in decision.agreeing_strategies
    assert "pin_bar" in decision.disagreeing_strategies
    print(f"✓ test_adaptive_disagreement PASSED — SELL wins (ict_amd higher weight)")


# ════════════════════════════════════════════════════════════════
#  TEST 12: DecisionBridge — extracts signals from unified result
# ════════════════════════════════════════════════════════════════

def test_decision_bridge_extracts_signals():
    """Bridge extracts StrategySignals from unified result dict."""
    bridge = UnifiedToAdaptiveBridge(mode="confluence")

    fake_unified = {
        "stop_hunt_result": {"signal": {"action": "BUY", "confidence": "High",
                                         "entry_price": 1.0850, "stop_loss": 1.0820,
                                         "take_profit": 1.0910, "r_rr": 2.0}},
        "ict_result": {"signal": {"action": "BUY", "confidence": "Medium",
                                   "entry_price": 1.0850, "stop_loss": 1.0830,
                                   "take_profit": 1.0970, "r_rr": 6.0}},
        "pa_result": {"signal": {"action": "NO_TRADE"}},
        "detected_patterns": [],
        "consensus": {"action": "BUY"},
    }

    signals = bridge.extract_signals(fake_unified)
    assert len(signals) == 2  # stop_hunt + ict_amd
    strategies = [s.strategy for s in signals]
    assert "stop_hunt" in strategies
    assert "ict_amd" in strategies
    print(f"✓ test_decision_bridge_extracts_signals PASSED — {len(signals)} signals extracted")


# ════════════════════════════════════════════════════════════════
#  TEST 13: DecisionBridge — full decide() flow
# ════════════════════════════════════════════════════════════════

def test_decision_bridge_decide():
    """Bridge.decide() returns a complete decision dict."""
    fake_unified = {
        "stop_hunt_result": {"signal": {"action": "BUY", "confidence": "High",
                                         "entry_price": 1.0850, "stop_loss": 1.0820,
                                         "take_profit": 1.0910, "r_rr": 2.0}},
        "ict_result": {"signal": {"action": "BUY", "confidence": "Medium",
                                   "entry_price": 1.0850, "stop_loss": 1.0830,
                                   "take_profit": 1.0970, "r_rr": 6.0}},
        "pa_result": {"signal": {"action": "NO_TRADE"}},
        "detected_patterns": [],
        "consensus": {"action": "BUY", "buy_score": 5.0, "sell_score": 0.0},
    }

    decision = make_adaptive_decision(fake_unified, current_price=1.0850,
                                       mode="confluence")
    assert decision["action"] == "BUY"
    assert decision["source"] == "adaptive"
    assert "agreeing_strategies" in decision
    assert len(decision["agreeing_strategies"]) == 2
    assert "legacy_consensus" in decision  # preserved for reference
    print(f"✓ test_decision_bridge_decide PASSED — BUY decision, score={decision['score']:.2f}")


# ════════════════════════════════════════════════════════════════
#  TEST 14: AdaptiveDecisionEngine — export weights
# ════════════════════════════════════════════════════════════════

def test_adaptive_export_weights(tmp_path="/tmp"):
    """Engine exports calibrated weights to JSON."""
    import json, os
    engine = AdaptiveDecisionEngine(mode="confluence")
    engine.load_backtest_results({
        "strategies": {
            "pin_bar": {"win_rate": 0.55, "n_trades": 20, "avg_r": 0.4, "profit_factor": 1.8},
        }
    })

    path = os.path.join(tmp_path, "test_weights.json")
    engine.export_weights(path)

    with open(path) as f:
        data = json.load(f)
    assert data["mode"] == "confluence"
    assert "pin_bar" in data["strategies"]
    assert data["strategies"]["pin_bar"]["win_rate"] == 0.55
    os.remove(path)
    print(f"✓ test_adaptive_export_weights PASSED — weights exported correctly")


# ════════════════════════════════════════════════════════════════
#  TEST 15: Solve the "no trades" problem — single strategy CAN trade
# ════════════════════════════════════════════════════════════════

def test_solves_no_trades_problem():
    """
    THE KEY TEST: a single strategy with decent WR can take a trade,
    without requiring 2+ strategies to agree.
    """
    engine = AdaptiveDecisionEngine(mode="confluence")  # default mode
    engine.load_backtest_results({
        "strategies": {
            "pin_bar": {"win_rate": 0.55, "n_trades": 20, "avg_r": 0.4, "profit_factor": 1.8},
        }
    })

    # Only ONE strategy fires
    signals = [StrategySignal("pin_bar", "BUY", "Medium", 1.0850, 1.0820, 1.0910)]
    decision = engine.decide(signals, current_price=1.0850)
    assert decision.action == "BUY", \
        f"KEY: Single strategy should be able to trade! Got: {decision.action} ({decision.reason})"

    # In strict mode, this would be blocked — verify
    engine_strict = AdaptiveDecisionEngine(mode="strict")
    engine_strict.load_backtest_results({
        "strategies": {
            "pin_bar": {"win_rate": 0.55, "n_trades": 20, "avg_r": 0.4, "profit_factor": 1.8},
        }
    })
    strict_decision = engine_strict.decide(signals, current_price=1.0850)
    assert strict_decision.action == "NO_TRADE", "Strict mode should block solo"

    print(f"✓ test_solves_no_trades_problem PASSED — single strategy can trade in confluence mode")


# ════════════════════════════════════════════════════════════════
#  TEST RUNNER
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    tests = [
        test_mt5_fetcher_pair_discovery,
        test_mt5_fetcher_synthetic_data,
        test_trade_simulator_long_tp,
        test_trade_simulator_short_sl,
        test_per_strategy_tester_runs,
        test_adaptive_single_mode_allows_solo,
        test_adaptive_strict_mode_blocks_solo,
        test_adaptive_blocks_low_wr_strategy,
        test_adaptive_allows_uncalibrated,
        test_adaptive_confluence_two_agreeing,
        test_adaptive_disagreement,
        test_decision_bridge_extracts_signals,
        test_decision_bridge_decide,
        test_adaptive_export_weights,
        test_solves_no_trades_problem,
    ]

    print("=" * 64)
    print(f"  ADAPTIVE BACKTEST SYSTEM TEST SUITE — {len(tests)} tests")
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
            import traceback
            print(f"✗ {test.__name__} ERROR: {type(e).__name__}: {e}")
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 64)
    print(f"  RESULT: {passed} passed, {failed} failed ({len(tests)} total)")
    print("=" * 64)
    sys.exit(0 if failed == 0 else 1)

# Changelog

All notable changes to Forex AI are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added — Retry + Model Failover (from Signal-Execution-Labs/forex-trading-ai-agent)

Retry utility + model failover service ported from [K.I.T.](https://github.com/Signal-Execution-Labs/forex-trading-ai-agent)
— an AI trading agent framework (TypeScript → Python port).

**Module**:
- `core/retry_with_failover.py`:
  - `RetryPolicy` + `retry_sync()` / `retry_async()` — exponential backoff with jitter
  - 5 preset policies: DEFAULT, TELEGRAM, DISCORD, EXCHANGE, MT5
  - `ModelFailoverService` — rotate API keys on failure, cooldown, round-robin, session pinning
  - `AuthProfile` — per-key usage tracking (requests, failures, cooldown state)

**Docs + tests**:
- `docs/kit_ports.md` — guide with examples.
- `tests/test_kit_ports.py` — **20 tests**, all passing.

### Added — Trading Sessions (from Ichinga-Samuel/aiomql)

Trading session management ported from [Ichinga-Samuel/aiomql](https://github.com/Ichinga-Samuel/aiomql)
— an async MT5 trading library.

**Module**:
- `orchestrator/trading_sessions.py` — `Session` + `Sessions` + `forex_sessions()`:
  - Time-based trading windows with UTC start/end
  - Auto-actions at session boundaries: close_all, close_win, close_loss
  - Boundary transition detection via `get_pending_actions()`
  - Preset: `forex_sessions()` → Tokyo/London/NY/Sydney with sensible defaults
  - `find_current()`, `find_next()`, `is_trading_time()`, `until_start()`, `until_end()`

**Docs + tests**:
- `docs/aiomql_ports.md` — guide with examples.
- `tests/test_aiomql_ports.py` — **27 tests**, all passing.

### Added — Order Split Manager (from codedpro/mt5-trade-split-manager)

Order splitting + TP2 trailing stop manager ported from
[codedpro/mt5-trade-split-manager](https://github.com/codedpro/mt5-trade-split-manager).

**Module**:
- `risk/order_split_manager.py` — `OrderSplitManager` that splits a single
  trade signal into 1-10 positions with configurable volume distribution
  (default: 60/10/10/10/10 for 5 TPs). When TP2 closes, automatically moves
  SL to TP1 (breakeven) for all remaining positions. Includes JSON persistence
  for restart recovery.

**Docs + tests**:
- `docs/mt5split_ports.md` — guide with examples.
- `tests/test_mt5split_ports.py` — **20 tests**, all passing.

### Added — Trading Controls (from quantopian/zipline)

Pre-trade guard rails ported from [quantopian/zipline](https://github.com/quantopian/zipline)
— the institutional-grade backtesting framework by Quantopian.

**Module**:
- `risk/trading_controls.py` — `TradingControls` container + 4 controls:
  - `MaxOrderCount` — limit orders per day
  - `MaxOrderSize` — limit single order size (shares or notional)
  - `MaxPositionSize` — limit post-fill position size
  - `LongOnly` — prohibit short positions
  - Configurable `on_error`: "fail" (raise) or "log" (warn + block)

**Docs + tests**:
- `docs/zipline_ports.md` — guide with examples.
- `tests/test_zipline_ports.py` — **18 tests**, all passing.

### Added — Trade Analyzer (from mementum/backtrader)

Trade statistics analyzer ported from [mementum/backtrader](https://github.com/mementum/backtrader)
— the most popular Python backtesting framework.

**Module**:
- `backtest/trade_analyzer.py` — `TradeAnalyzer` + `TradeRecord` for
  comprehensive trade statistics: win/loss counts, streaks, PNL breakdown,
  long/short analysis, holding length stats. Self-contained (no backtrader
  dependency needed).

**Docs + tests**:
- `docs/backtrader_ports.md` — guide with examples.
- `tests/test_backtrader_ports.py` — **13 tests**, all passing.

### Added — Action Masking (from Seanman519/RLBOT)

Action masking module ported from [Seanman519/RLBOT](https://github.com/Seanman519/RLBOT)
— prevents RL agents from taking invalid trading actions.

**Module**:
- `rl/action_masking.py` — action map builder, portfolio state, mask computation,
  logit masking, and human-readable action labels. Prevents the agent from
  closing non-existent positions, exceeding max size, or opening during
  must-hold periods (news, session close, min hold time).

**Docs + tests**:
- `docs/rlbot_ports.md` — guide with examples.
- `tests/test_rlbot_ports.py` — **14 tests**, all passing.

### Added — Triple-Barrier Labeling (from stefan-jansen/machine-learning-for-trading)

Triple-barrier labeling + MFE/MAE excursion analysis ported from the book
*"Machine Learning for Trading, 3rd Edition"* by Stefan Jansen.

**Module**:
- `ml/triple_barrier_labels.py` — the gold standard for ML trade labeling:
  - `triple_barrier_labels()` — path-dependent labels via TP/SL/timeout barriers
    with ATR-adaptive widths (from López de Prado's AFML)
  - `fixed_horizon_labels()` — simple forward-return labels for comparison
  - `meta_labels()` — secondary model labels (bet size / signal confidence)
  - `compute_label_uniqueness()` — sample weights for overlapping labels
  - `mfe_mae()` — Maximum Favorable/Adverse Excursion for empirical barrier calibration

**Docs + tests**:
- `docs/ml4trading_ports.md` — guide with examples.
- `tests/test_ml4trading_ports.py` — **12 tests**, all passing.

### Added — Target & Backtest Utils (from sallamy2580/forex-trading-bot)

7 utility functions ported from [sallamy2580/forex-trading-bot](https://github.com/sallamy2580/forex-trading-bot).

**Module**:
- `ml/target_and_backtest_utils.py` — pure numpy/pandas utilities:
  - `price_to_binary_target()` — 3-class UP/DOWN/FLAT target with auto-threshold for 1/3 split
  - `portfolio_value()` — backtest P&L with transaction costs
  - `get_market_session_dummies()` — London/NY/Sydney/Tokyo binary indicators
  - `train_test_cv_split()` — 3-way time-series split (no shuffling)
  - `min_max_scale_outlier_aware()` — outlier removal + MinMax scaling
  - `get_pca_features()` — PCA dimensionality reduction
  - `get_polynomial_features()` — polynomial feature expansion

**Docs + tests**:
- `docs/sallamy_ports.md` — quick guide.
- `tests/test_sallamy_ports.py` — **17 tests**, all passing.

### Added — Compressed Quote Storage (from NewYaroslav/xquotes_history)

Python port of [NewYaroslav/xquotes_history](https://github.com/NewYaroslav/xquotes_history)
— a C++ header-only library for storing forex quotes in a compressed binary
format (12-43× compression vs CSV).

**Module**:
- `data/compressed_storage.py` — `CompressedQuoteStorage` (single-symbol) +
  `MultiSymbolStorage` (multi-pair). Day-partitioned binary format with:
  - Integer price encoding (`price × 100000` → `uint32`, 5-digit precision)
  - O(1) timestamp-based bar lookup (direct file offset)
  - Optional zstd compression (~8-10× compression)
  - Three price modes: PRICE_CLOSE (1 value), PRICE_OHLC (4), PRICE_OHLCV (5)
  - Day-keyed blocks (1,440 minutes per day)

**Docs + tests**:
- `docs/compressed_storage.md` — full guide with file format spec.
- `tests/test_xquotes_ports.py` — **17 tests**, all passing.

### Added — Visual RL Ports (from zeroxt32/Forex-Expert-Advisor-Python)

3 modules ported from [zeroxt32/Forex-Expert-Advisor-Python](https://github.com/zeroxt32/Forex-Expert-Advisor-Python)
— a deep RL forex trading system that reads MT5 chart screenshots as observations.

**Modules**:
- `rl/reward_functions.py` — Trading reward functions for RL. The key
  innovation is the **softplus reward** with asymmetric scaling (losses
  hurt 10× more than wins help), time decay (encourages prompt exits),
  threshold adaptation (compares against best-so-far profit), and early
  trade bonus. Also includes `simple_pnl_reward`, `asymmetric_reward`,
  `sharpe_reward`, and a `TradeState` dataclass.
- `ml/timesformer_block.py` — TimeSformer (spatiotemporal transformer)
  block for processing sequences of chart images. Pre-norm architecture
  with multi-head self-attention + feedforward + residual connections.
  Includes `build_visual_actor()` and `build_visual_critic()` factory
  functions that build full 3D-CNN + TimeSformer models.
- `visualization/chart_decorator.py` — Draws trade overlay on chart
  screenshots: account balance health bar (green/red/blue), position
  indicator (BUY/SELL/CLOSE), profit/loss segments, and trade entry/exit
  lines on the price axis.

**Docs + tests**:
- `docs/zeroxt_visual_rl.md` — full guide with examples.
- `tests/test_zeroxt_ports.py` — **23 tests** (3 skipped without TF), all passing.

### Added — Forex Bot Ports (from bruh7463/forex_bot)

5 modules ported from [bruh7463/forex_bot](https://github.com/bruh7463/forex_bot)
— a clean AI forex trading bot with dual-binary XGBoost models.

**Modules**:
- `features/indicators_v5.py` — 28-feature indicator set organized into 8
  categories. Key innovation: **cyclical time encoding** (sin/cos for hour
  and day-of-week) so ML models can learn session effects.
- `ml/dual_binary_model.py` — Dual binary XGBoost (separate BUY + SELL
  classifiers). Each outputs absolute probability (sigmoid). When both fire
  → HOLD (conflict = uncertainty). Independent thresholds per direction.
- `analysis/adx_trend_filter.py` — ADX trend strength filter. Only trades
  when ADX ≥ 20 (trending markets). Categories: weak/forming/strong/very_strong/extreme.
- `risk/atr_risk_manager.py` — ATR-based SL/TP + position sizing. SL = 2×ATR,
  TP = 3×ATR (1:1.5 R:R). Position size from risk % + pip distance. JPY-aware.
- `broker/broker_factory.py` — Abstract `BrokerBase` + factory pattern.
  Built-in `PaperBroker`. `register_broker()` for custom brokers. Switch
  brokers by changing one string.

**Docs + tests**:
- `docs/forex_bot_ports.md` — full guide with examples.
- `tests/test_forex_bot_ports.py` — **28 tests**, all passing.

### Added — SmartEdge-Inspired Architecture Modules

Five modules inspired by [smartedgetrading/SmartEdge-EA](https://github.com/smartedgetrading/SmartEdge-EA)
documentation. SmartEdge EA is closed-source (server-side strategy), so these
are **original implementations** of the architectural patterns described in
the public docs — not code ports.

**Modules**:
- `analysis/vw_macd.py` — Volume-Weighted MACD. Replaces EMA smoothing with
  VWMA so high-volume bars have more influence. Output: `vwmacd`,
  `vwmacd_signal`, `vwmacd_hist`, `vwmacd_cross` (+1/-1/0).
- `risk/symbol_lock.py` — One-direction-per-symbol guard. Prevents conflicting
  trades on the same symbol. Supports stacking mode (multiple same-direction
  positions) and strict mode (one position total).
- `risk/controlled_grid_scaler.py` — Non-martingale grid scaling. Adds
  positions as price moves against entry, with strict limits: max levels,
  min spacing, max basket loss, lot multiplier capped at 1.5.
- `risk/basket_exit.py` — Average-price basket exit. Computes volume-weighted
  average entry, then checks basket-level TP/SL. Works for BUY and SELL
  baskets, supports JPY pairs (configurable pip_size).
- `strategy/multi_strategy_set.py` — Multi-strategy set registry (Set1–Set11
  pattern). Each set has independent indicator configs. Six signal combination
  methods: majority_vote, weighted_vote, unanimous_buy/sell, any, all.

**Docs + tests**:
- `docs/smartedge_inspired.md` — full guide with end-to-end integration example.
- `tests/test_smartedge_inspired_ports.py` — **44 tests**, all passing.

### Added — Brazilian-Book Candlestick Patterns (from JimmyAreaFiscal/MercadoFinanceiro)

11 candlestick patterns + crossover helpers + MT5 data fetcher ported from
[JimmyAreaFiscal/MercadoFinanceiro](https://github.com/JimmyAreaFiscal/MercadoFinanceiro),
based on the Brazilian book *"Candlestick: um método para ampliar lucros na
bolsa de valores"*.

**Unique feature**: every pattern applies a **triple filter** — trend
confirmation (9-EMA vs 50-SMA with rolling % threshold), volume confirmation
(volume must exceed recent max), and next-bar confirmation (some patterns
wait 1 bar for confirmation). This significantly reduces false signals
compared to raw boolean detectors.

**Modules**:
- `analysis/crossover_signals.py` — vectorized crossover helpers
  (`cross_above`, `cross_below`, `golden_cross`, `death_cross`) with optional
  confirmation flag. Portuguese class `Cruzamentos` for backwards compat.
- `analysis/candlestick_patterns_br.py` — 11 patterns: Marubozu, Doji,
  Spinning Top, Star, Hammer, Inverted Hammer, Bullish Engulfing, Bullish
  Harami, Piercing Line, Tweezer Bottom, Bullish Kicking. All with triple
  filtering. English names + Portuguese aliases (`encontrar_*`).
- `broker/mt5_historical_fetcher.py` — chunked MT5 historical data fetcher
  (fetches month-by-month to avoid MT5's single-call bar limit). Includes
  parquet caching via `fetch_and_cache()`.

**Docs + tests**:
- `docs/candlestick_patterns_br.md` — full guide with triple-filter methodology.
- `tests/test_mercadofinanceiro_ports.py` — **17 tests**, all passing.

### Added — ML-Optimized TP Workflow (from MaxwellMendenhall/ml_backtest)

A complete ML-optimized take-profit pipeline ported from
[MaxwellMendenhall/ml_backtest](https://github.com/MaxwellMendenhall/ml_backtest).
Trains a RandomForestRegressor on past trade outcomes to predict the optimal
TP distance for each new candlestick-pattern entry — instead of using a fixed
pip-based or USD-based TP.

**Modules**:
- `analysis/candlestick_patterns_ml.py` — 8 boolean candlestick pattern
  detectors (Hammer, Inverted Hammer, Dragonfly Doji, Bullish Engulfing,
  Bullish Harami, Piercing Line, Morning Star, Morning Doji Star).
- `ml/pattern_features.py` — 8 pattern-specific feature calculators that
  extract geometry-aware numeric features (engulfing ratio, lower-to-body
  ratio, body-length ratio, etc.). Registry maps pattern name → calculator.
- `backtest/ml_engine.py` — event-driven backtest engine with ML integration.
  Includes `Strategy` base class with `buy()/sell()/predict()/trading_hours()`
  API. Tracks win rate, profit factor, max drawdown, per-direction stats.
- `ml/optimal_tp_predictor.py` — `OptimalTPPredictor` class: train/predict/
  save/load a RandomForestRegressor on pattern features → favorable excursion.
  Includes `train_tp_predictor_from_trades()` convenience helper.
- `strategies/pattern_strategies_ml.py` — 8 ready-to-use pattern strategies
  that auto-switch between fixed TP (no model) and ML-predicted TP (model loaded).

**Pipeline**: baseline backtest (fixed TP=50) → train ML model on trades →
re-backtest with per-trade ML-predicted TP → compare results.

**Docs + tests**:
- `docs/ml_optimized_tp.md` — full pipeline guide with examples.
- `tests/test_ml_backtest_ports.py` — **30 tests**, all passing.

### Added — MotiveWave Candlestick Scanner (from RauchenwaldC/motivewave-candlestick-pattern-study)

A 33-pattern candlestick scanner ported from the MotiveWave Java study.
Faithful Python port — same patterns, same defaults, same trend-filter logic.

**Scanner**:
- `analysis/candlestick_patterns_mw.py` — detects 33 patterns across three
  categories:
  - **1-bar (11)**: Hammer, Inverted Hammer, Dragonfly Doji, Bullish Marubozu,
    Shooting Star, Hanging Man, Gravestone Doji, Bearish Marubozu, Doji,
    Long-Legged Doji, Spinning Top
  - **2-bar (10)**: Bullish/Bearish Engulfing, Bullish/Bearish Harami,
    Piercing Line, Dark Cloud Cover, Tweezer Bottom/Top, Bullish/Bearish Kicker
  - **3-bar (12)**: Morning/Evening Star, Morning/Evening Doji Star,
    Bullish/Bearish Abandoned Baby, Three White Soldiers, Three Black Crows,
    Three Inside Up/Down, Three Outside Up/Down

**Trend-aware filtering** (dual 50/200 MA system):
- Bullish reversals only show in downtrends
- Bearish reversals only show in uptrends
- Neutral patterns show in any trend
- Continuation patterns (Marubozu) show in any trend

**Complement to existing pattern modules**: this is a broad *scanner*; the
existing `analysis/patterns.py`, `engulfing_bar_strategy.py`,
`pin_bar_strategy.py`, `advanced_patterns.py` are book-based single-strategy
modules. Both layers can coexist; the confluence engine can fuse outputs.

**Docs + tests**:
- `docs/candlestick_patterns_mw.md` — full guide with pattern list and examples.
- `tests/test_candlestick_patterns_mw.py` — **34 tests** (1 skipped), all passing.

### Added — SuperMao Ports (from tanvird3/TradingRobot)

Three strategies + two utilities ported from
[tanvird3/TradingRobot](https://github.com/tanvird3/TradingRobot) (MQL4
source). Faithful Python ports — same defaults, same algorithm shape.

**Strategies**:
- `analysis/supermao_bands.py` — multi-band Bollinger + MACD mean-reversion.
  Uses THREE BBands (1σ for TP, 2σ for entry trigger, 6σ for catastrophic
  SL) instead of the usual two. Plus MACD confirmation. Original:
  `SuperMao.mq4`.
- `analysis/supermao_ichimoku.py` — Ichimoku cloud crossover with auto-exit
  on Tenkan/Kijun cross reversal. Original: `SuperMaoIchiMoku.mq4`.

**Utilities**:
- `risk/usd_tp_sl_calculator.py` — cross-currency USD-denominated TP/SL
  calculator. Correctly handles USD-quoted (EURUSD), USD-base (USDJPY), and
  cross (EURGBP) pairs by converting "$X profit/loss" into a price level
  via a pluggable `usd_quote_fn`. Original: `TakeProfitStopLoss.mqh`.
- `broker/magic_number.py` — per-(symbol, timeframe) magic number hashing.
  Deterministic, matches MT4's 32-bit signed int range. Original: inline
  in `SuperMao.mq4`.

**Docs + tests**:
- `docs/supermao_ports.md` — full strategy guide with examples.
- `tests/test_supermao_ports.py` — **25 tests**, all passing.

### Added — FXBot Ports (from trentstauff/FXBot)

Vectorized backtesting framework + optimal-trading-time helper, ported
from [FXBot](https://github.com/trentstauff/FXBot).

> **Note on OANDA**: FXBot uses OANDA via the tpqoa wrapper. We did NOT
> port the OANDA broker integration — this project is MT5-only by
> design. The vectorized backtesting framework works with MT5-cached
> data (or any DataFrame you pass in).

**Vectorized backtesting framework** (new — fast parameter optimization):
- `backtest/vectorized_base.py` — `VectorizedBacktester` base class
  with pluggable data source (defaults to MT5 backtest cache).
- `backtest/vectorized_strategies.py` — SMA, BollingerBands, Momentum,
  Contrarian backtests with `.test()`, `.optimize()`, `.plot_results()`.
- `backtest/ml_backtest_vectorized.py` — MLClassificationBacktest
  (LogisticRegression on lagged returns), MLRegressionBacktest
  (LinearRegression + sign).

**Analytics helper**:
- `analysis/optimal_trading_time.py` — `find_optimal_trading_time(df)`
  computes the % of bars where |price_change| > spread, grouped by UTC
  hour. Returns a DataFrame + optional bar chart. Useful for picking
  the best trading session for a strategy.

**Tests**:
- `tests/test_fxbot_ports.py` — 13 tests covering vectorized strategies,
  ML backtests, and optimal-trading-time. All passing.

### Added — Ported MQL5 Indicators (from geraked/metatrader5)

Seven indicators ported from the [geraked/metatrader5](https://github.com/geraked/metatrader5)
MQL5 source to Python/pandas/numpy. The math is faithful to the
originals; the API follows our `analysis/` module convention
(`compute(df) -> DataFrame` with new columns). All ship with smoke
tests in `tests/test_ported_indicators.py` (23 tests, all passing).

- **`analysis/supertrend.py`** — SuperTrend ATR-based trend-following
  indicator. Outputs: `supertrend`, `st_trend` (+1/-1), `st_color`.
- **`analysis/utbot_alerts.py`** — UT Bot Alerts ATR-trailing-stop
  breakout signals. Outputs: `ut_trail`, `ut_bull_arrow`,
  `ut_bear_arrow`, `ut_signal` (+1/-1/0).
- **`analysis/andean_oscillator.py`** — Volatility-aware oscillator
  using price-variance relationship. Outputs: `ao_bull`, `ao_bear`,
  `ao_signal`, `ao_phase` (+1 uptrend / -1 downtrend).
- **`analysis/nadaraya_watson_envelope.py`** — Non-parametric
  Gaussian-kernel regression envelope. Outputs: `nwe_mid`,
  `nwe_upper`, `nwe_lower`, `nwe_pos` (+1 above upper / -1 below lower).
  ⚠️ Non-causal (repaints) — faithful to original.
- **`analysis/daily_high_low.py`** — Previous-day (or current-day)
  high/low levels. Outputs: `dhl_high`, `dhl_low`.
- **`analysis/chandelier_exit.py`** — Heikin-Ashi + ATR trailing exit.
  Outputs: `ce_long_stop`, `ce_short_stop`, `ce_dir`, `ce_buy_signal`,
  `ce_sell_signal`.
- **`analysis/atr_sl_finder.py`** — Suggested SL levels above high /
  below low based on smoothed TR × multiplier. Outputs: `atr_sl_upper`,
  `atr_sl_lower`, `atr_sl_ma`. Includes a `causal=True` mode for
  live trading (the MQL5 original is non-causal).
- **`intelligence/ported_indicators_registry.py`** — Registry of all
  ported indicators with `compute_all(df)` and `directional_signals(df)`
  helpers. Non-invasive integration path for the confluence engine.
- **`docs/ported_indicators.md`** — porting guide, faithful-to-original
  rules, API convention, credits.
- **`docs/strategy_catalog.md`** — catalog of the 11 EA strategies
  from the upstream repo, with suggested confluence weights for each
  and notes on which indicators are ported vs. pending.
- **`tests/test_ported_indicators.py`** — 23 smoke tests covering
  column presence, warmup behavior, signal generation, and band
  ordering. Added to CI matrix.

### Added — OpenAlice-inspired project structure (previous release)

- **Trading-as-Git workflow** (`orchestrator/trading_as_git.py`) —
  approval-gated trading with STAGE → COMMIT → PUSH phases and human
  REJECT at any pre-push step. Inspired by OpenAlice's Trading-as-Git
  pattern. See `docs/trading-as-git.md`.
- **`AGENTS.md`** — top-level guide for AI coding agents working on this
  repository. Module map, load-bearing wiring, common pitfalls.
- **`CONTRIBUTING.md`** — contributor guide with pre-commit checklist,
  commit conventions, review criteria, and recipes for adding new
  analysis / risk / broker modules.
- **`CHANGELOG.md`** — this file.
- **`CONTRIBUTORS.md`** — contributor recognition.
- **`SECURITY.md`** — vulnerability disclosure policy.
- **`CODE_OF_CONDUCT.md`** — community code of conduct.
- **`.dockerignore`** — keeps Docker build contexts small and prevents
  secret / VCS / runtime files from leaking into images.
- **`.mcp.json`** — Model Context Protocol config for AI agents that
  support MCP (Cursor, Claude Code, etc.).
- **`docs/architecture.md`** — system architecture overview with data
  flow diagram and failure mode table.
- **`docs/agent-workflow.md`** — how the multi-agent layer and
  intelligence layer collaborate.
- **`docs/security.md`** — threat model, secrets handling, trading safety.
- **`docs/runbook.md`** — daily / weekly / monthly operational checks
  and incident response procedures.
- **GitHub Issue Templates** — bug report, feature request, risk-review
  templates under `.github/ISSUE_TEMPLATE/`.
- **PR Template** — `.github/PULL_REQUEST_TEMPLATE.md` with risk/test/
  rollback prompts.
- **CI: dependency audit** — `pip-audit` step added to `.github/workflows/ci.yml`.
- **CI: Python matrix** — tests now run on Python 3.11 and 3.12.
- **CI: security workflow** — `.github/workflows/security.yml` runs
  `pip-audit` + Trivy filesystem scan on every push.
- **Config**: `JOURNAL_ENABLED`, `JOURNAL_STAGED_TTL_SECONDS`,
  `JOURNAL_COMMITTED_TTL_SECONDS` env vars for the new journal.

### Changed
- **Fixed malformed `.gitignore`** — the previous `.gitignore` was
  wrapped in markdown backticks (```` ```gitignore ... ``` ````),
  which made git silently ignore the directives. Merged with
  `.gitignore.txt` into a single well-formed file. Removed the
  redundant `.gitignore.txt`.
- **`core/constants.py`** — added `TRADING_JOURNAL_DIR`,
  `JOURNAL_STAGED_DIR`, `JOURNAL_COMMITTED_DIR`, `JOURNAL_PUSHED_DIR`,
  `JOURNAL_REJECTED_DIR` path constants for the new journal.
- **README.md** — added "Quick Start", "Documentation" section
  pointing to the new `docs/` folder and top-level guides
  (`AGENTS.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, etc.).

### Deprecated
- Inline `# TODO` comments in non-legacy code — open a GitHub issue
  instead. Existing TODOs in `legacy/` are frozen.

### Removed
- `.gitignore.txt` — merged into `.gitignore`.

### Security
- Added `pip-audit` to CI to fail on high-severity CVEs in pinned deps.
- Added `.dockerignore` to prevent `.env` from being baked into Docker
  images.

---

## Pre-port history

The project history before this changelog was initiated is preserved in
the `backups/` directory and in the original README.md module-by-module
documentation. The port of OpenAlice patterns (Trading-as-Git, AGENTS.md,
contributor docs, .dockerignore, .mcp.json) marks the start of formal
changelog tracking.

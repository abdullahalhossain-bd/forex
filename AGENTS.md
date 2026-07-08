# AGENTS.md — Forex AI Trading System

> Guide for AI coding agents (Claude Code, Codex, Cursor, etc.) working on this
> repository. Port of OpenAlice's AGENTS.md concept, adapted for a Python
> forex-trading system. Read this BEFORE making changes.

## TL;DR

Forex AI is a Python 3.12 trading system that runs an autonomous loop:

```
data → analysis → agents → orchestrator → risk gate → execution → memory
                              ↑                              │
                              └────── feedback / learning ────┘
```

It trades forex via **MetaTrader 5** (live or demo) or a **paper simulator**.
State lives on disk under `memory/` — there is **no database**. Logs under
`logs/`. Reports under `reports/`. Backups under `backups/`. Treat all four
directories as runtime artifacts, not source.

## Quick Start

```bash
# 1) Create venv
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Configure
cp .env.example .env                                   # then fill in values

# 4) Run (paper mode by default)
python main.py --mode paper

# 5) Run the Streamlit dashboard
streamlit run dashboard/app.py
```

For MT5 (live or demo), set `EXECUTION_MODE=mt5_demo` and confirm MetaTrader 5
terminal is running on the same Windows host (MT5 does NOT work on Linux/Wine
for live trading — use `paper` mode on Linux).

## Pre-commit verification

```bash
# Lint (lenient — non-blocking)
ruff check --select=E,F,W --ignore=E501,F841,F401 .

# Type-check (mypy is optional — codebase is not fully typed yet)
mypy risk/ orchestrator/ broker/ --ignore-missing-imports

# Run the test suites that mirror CI
python tests/test_odd_enhancers.py
python tests/test_flip_zones.py
python tests/test_cci_state_machine.py
python tests/test_curve_mtf.py
python tests/test_risk_management.py
python tests/test_adaptive_backtest_system.py
python tests/test_production_integration.py
```

CI runs the same commands in `.github/workflows/ci.yml`. Do not mark a fix as
done if any of those scripts error.

## Module map — read before editing

| Path | Purpose | Notes for agents |
| --- | --- | --- |
| `main.py` | Entry point, CLI parsing, mode bootstrap | Mode flags: `paper`, `mt5_demo`, `mt5_live`. Do NOT add new top-level flags — extend `config.py` instead. |
| `config.py` | Central config object (`Config` class) | Single source of truth for env vars. New env vars MUST be added here with a default. |
| `core/` | Constants, paths, enums, base classes | `core/constants.py` defines `MEMORY_DIR`, `LOG_DIR`, etc. Use these — never hardcode paths. |
| `data/` | Market data acquisition & caching | MT5 ticks/bars + economic calendar. Cache hits under `data/backtest_cache/`. |
| `analysis/` | Technical analysis (ODD enhancers, flip zones, CCI state machine, curve MTF) | Each file is a self-contained indicator module with a `compute(df) -> DataFrame` signature. Also hosts 7 indicators ported from MQL5 (`supertrend.py`, `utbot_alerts.py`, `andean_oscillator.py`, `nadaraya_watson_envelope.py`, `daily_high_low.py`, `chandelier_exit.py`, `atr_sl_finder.py`) — see `docs/ported_indicators.md`. Plus 2 strategies ported from MQL4 (`supermao_bands.py`, `supermao_ichimoku.py`) — see `docs/supermao_ports.md`. |
| `agents/` | Analysis / Decision / Risk / Learning / Market / Chart / Master agents | Multi-agent layer. Communication goes through `orchestrator/communication_bus.py`. Do NOT call agents directly from `main.py`. |
| `orchestrator/` | Scheduler, communication bus, system state, audit trail, human override, trading-as-git | The conductor. All trade decisions MUST go through `trading_orchestrator.py`. |
| `risk/` | 28 risk modules — position sizing, drawdown, kill switch, circuit breaker, Kelly, Monte Carlo. Plus `usd_tp_sl_calculator.py` (cross-currency USD-denominated TP/SL). | The gate between signal and order. Adding a new risk check = subclass of `RiskCheck` in `risk/risk_engine.py`. |
| `broker/` | MT5 connection, order management, positions, spread monitor, safety guard. Plus `magic_number.py` (per-(symbol,tf) hashing). | The only place that talks to MT5. Anything else calling MT5 directly is a bug. |
| `execution/` | Execution router + paper trader + simulated executor | `execution_router.py` chooses paper vs MT5 based on `EXECUTION_MODE`. |
| `alerts/` | Telegram bot + MT5 alert engine | Telegram commands: `/stop`, `/close`, `/pause`, `/resume`, `/status`. |
| `ai/` | AI analyst (LLM integration), automated retraining, model versioning | OpenAI / OpenRouter / Ollama via `LLMProvider` abstraction. |
| `intelligence/` | Confluence engine, confidence calibrator, news AI, sentiment, event classifier, ported-indicators registry | The "brain" layer between raw analysis and the decision agent. `ported_indicators_registry.py` exposes `compute_all(df)` and `directional_signals(df)` for the 7 ported MQL5 indicators. |
| `learning/` | Reinforcement learning feedback, pattern memory | Writes to `memory/trade_vectors/`. |
| `ml/` | Feature engineering, training pipelines | Models under `models/`. |
| `memory/` | Runtime state — JSON, npy, trade vectors, daily reviews | DO NOT commit (gitignored). |
| `dashboard/` | Streamlit UI | `dashboard/app.py` is the entry. Pages under `dashboard/pages/`. |
| `monitoring/` | Prometheus metrics, cost analysis, execution quality, signal debugger | Prometheus config at `monitoring/prometheus.yml`. |
| `backtest/` | Backtesting engine (event-driven) + vectorized framework | `engine.py` is event-driven (uses `strategies/`). `vectorized_base.py` + `vectorized_strategies.py` + `ml_backtest_vectorized.py` are vectorized (faster, for parameter optimization). See `docs/vectorized_backtesting.md`. |
| `legacy/` | Deprecated code kept for reference | DO NOT extend. New work goes in the relevant top-level module. |
| `tests/` | Test suites (one file per analysis / risk module) | See CI workflow for the canonical list. |

## Load-bearing wiring (don't break these)

1. **`core/constants.py` → `MEMORY_DIR` / `LOG_DIR`** — every module imports
   these. Hardcoding `Path("memory")` anywhere will break in Docker (where it
   becomes `/app/memory`).

2. **`orchestrator/communication_bus.py`** — `AgentMessageBus` is how agents
   talk. Bypassing it (direct imports between agents) creates circular deps.

3. **`orchestrator/human_override.py`** — file-based command polling at
   `memory/human_override_cmd.json`. Telegram `/stop` writes the same JSON.
   Both paths MUST stay in sync.

4. **`risk/risk_engine.py` → `RiskCheck` ABC** — every risk module subclasses
   this and is registered in `RISK_CHECKS`. Adding a risk module without
   registering it = silently skipped.

5. **`broker/mt5_connection.py`** — singleton. Multiple `MT5Connection`
   instances will fight over the same terminal session.

6. **`config.py:Config.TEST_MODE`** — when True, the system runs without
   MT5 / Telegram / broker. CI sets `TEST_MODE=false` and `EXECUTION_MODE=paper`.

## Trading-as-Git (approval-gated trading)

Inspired by OpenAlice's "Trading as Git" pattern. We ported it as
`orchestrator/trading_as_git.py`. Trade intentions go through three phases:

1. **STAGE** — write to `memory/trading_journal/staged/<id>.json`
2. **COMMIT** — promote to `memory/trading_journal/committed/<id>.json`
3. **PUSH** — execute via `execution_router`

Any committed trade can be **REJECTED** by a human (Telegram or file) before
PUSH. The orchestrator checks for rejections every poll cycle. See
[`docs/trading-as-git.md`](docs/trading-as-git.md) for the full protocol.

## Surfacing future work — issues, not TODO comments

When you notice something worth fixing later but **out of scope for the current
change**, open a GitHub issue. Do NOT add TODO comments inline — they
accumulate and no one reads them. The old `# TODO` comments in `legacy/` are
explicitly frozen; new ones in non-legacy code will be flagged in review.

## Common pitfalls

- **MT5 on Linux** — `MetaTrader5` pip package only imports on Windows. On
  Linux, gate the import: `if platform.system() == "Windows": import MetaTrader5 as mt5`.
  The codebase already does this; don't break it.

- **Path mutations** — `memory/`, `logs/`, `reports/`, `backups/` are
  gitignored. If a test needs to write there, use `tmp_path` fixture and write
  under it, not under the real `memory/`.

- **Timezone** — all timestamps are UTC. Display layer converts to local.
  Do NOT use `datetime.now()` without tz; use `datetime.now(timezone.utc)`.

- **Env var fallbacks** — `config.py` has a default for every env var. If you
  add a new env var without a default, `Config()` will raise on import in CI.

- **Async vs sync** — `alerts/telegram_bot.py` is async; everything else is
  sync. Do NOT `asyncio.run()` from inside the trading loop — schedule it via
  `asyncio.get_event_loop().create_task()` or use the bus.

## When in doubt

1. Read `core/constants.py` and `config.py` — most "where does X live"
   questions are answered there.
2. Read `orchestrator/trading_orchestrator.py` — most "how does X get called"
   questions are answered there.
3. Read the relevant module's `__init__.py` — most modules re-export their
   public API there.
4. Read the test file for the module you're editing — it shows the intended
  usage shape.

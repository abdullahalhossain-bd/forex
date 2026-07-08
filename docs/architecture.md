# Architecture

> High-level map of the Forex AI Trading System. For the per-module agent
> guide, see [`../AGENTS.md`](../AGENTS.md).

## System at a glance

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              main.py (CLI)                              │
│                  --mode paper | mt5_demo | mt5_live                     │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        orchestrator/                                    │
│   ┌──────────────┐   ┌────────────────┐   ┌─────────────────────────┐  │
│   │  scheduler   │──▶│ trading_orch-  │──▶│ trading_as_git (NEW)    │  │
│   │              │   │ estrator       │   │  STAGE → COMMIT → PUSH  │  │
│   └──────────────┘   └───────┬────────┘   └──────────┬──────────────┘  │
│                              │                       │                  │
│   ┌──────────────────────────┴───────────┐           │                  │
│   │ communication_bus (AgentMessageBus)  │           │                  │
│   └──────────────────────────────────────┘           │                  │
└─────────────────────────────┬─────────────────────────┼─────────────────┘
                              │                         │
       ┌──────────────────────┴────────┐                │
       ▼             ▼         ▼       ▼                ▼
   ┌────────┐  ┌─────────┐ ┌──────┐ ┌──────┐   ┌─────────────────┐
   │ data/  │  │analysis/│ │ ai/  │ │intel-│   │   execution/    │
   │ MT5    │  │ ODD,    │ │ LLM  │ │ligence│   │  paper_trader   │
   │ ticks  │  │ flip,   │ │ anal │ │ conf, │   │  or             │
   │ econ   │  │ CCI,    │ │ yst  │ │ sent, │   │  broker/MT5     │
   │        │  │ curve   │ │      │ │ news  │   └─────────────────┘
   └────────┘  └─────────┘ └──────┘ └──────┘           │
       ▲                                                ▼
       │              ┌──────────────────────────────────┐
       │              │           risk/                   │
       │              │  28 modules — kill switch, draw-  │
       │              │  down, Kelly, Monte Carlo, etc.   │
       │              └──────────────────────────────────┘
       │                                                │
       │              ┌──────────────────────────────────┐
       └──────────────│         memory/                   │
                      │  JSON state, npy arrays, trade    │
                      │  vectors, daily reviews, journal  │
                      └──────────────────────────────────┘
```

## Layers (top to bottom)

1. **Entry** — `main.py` parses CLI flags, builds `Config`, boots the orchestrator.
2. **Orchestration** — `orchestrator/` schedules cycles, brokers messages
   between agents, persists audit trail, exposes human override, and now
   runs the Trading-as-Git approval gate.
3. **Intelligence** — `agents/` (analysis, decision, risk, learning, market,
   chart, master) plus `intelligence/` (confluence, calibrator, news AI,
   sentiment, event classifier) and `ai/` (LLM analyst, automated
   retraining, model versioning).
4. **Risk** — `risk/` is the gate. 28 modules covering position sizing,
   drawdown, kill switch, circuit breaker, Kelly, Monte Carlo, volatility
   adjuster, correlation, exposure, cognitive bias defenses, etc.
5. **Execution** — `execution/execution_router.py` chooses paper vs MT5
   based on `EXECUTION_MODE`. `broker/` is the only place that talks to MT5.
6. **Persistence** — `memory/` (JSON + npy), `logs/`, `reports/`,
   `backups/`. No database by default (optional SQLite at
   `database/trader.db` for some legacy paths).

## Data flow for a single trade decision

1. `scheduler` fires the analysis tick (default: every 60s).
2. `data/` fetches ticks/bars for the configured symbol universe.
3. `analysis/` computes ODD enhancers, flip zones, CCI state, curve MTF.
4. `intelligence/confluence_engine` fuses the analyses into a signal.
5. `agents/decision_agent` decides BUY / SELL / WAIT, with confidence.
6. `agents/risk_agent` computes risk_score; the orchestrator runs all
   `risk/risk_engine.py` checks.
7. **NEW**: `orchestrator/trading_as_git` STAGES the intention. If risk
   checks pass, COMMIT. If auto-push is on, PUSH via execution_router.
8. `execution_router` calls `broker/order_manager` (MT5) or
   `execution/paper_trader` (paper mode).
9. `audit_trail` logs every step; `learning/` records the outcome for
   reinforcement feedback once the trade closes.

## Mode matrix

| `EXECUTION_MODE` | `TEST_MODE` | MT5 | Telegram | Paper sim | Journal |
| --- | --- | --- | --- | --- | --- |
| `paper` | `false` | off | on | on | optional |
| `paper` | `true` | off | off | on | optional |
| `mt5_demo` | `false` | demo account | on | off | recommended |
| `mt5_live` | `false` | live account | on | off | **always on** |

## Configuration

Single source of truth: `config.py`. Env vars with defaults:

- `EXECUTION_MODE` — `paper` | `mt5_demo` | `mt5_live` (default: `paper`)
- `TEST_MODE` — `true` disables side effects (default: `false`)
- `LOG_LEVEL` — `DEBUG` | `INFO` | `WARNING` | `ERROR` (default: `INFO`)
- `TELEGRAM_BOT_TOKEN` — required if `TEST_MODE=false`
- `ALLOWED_USER_IDS` — comma-separated Telegram user IDs
- `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER` — required for `mt5_*` modes
- `JOURNAL_ENABLED` — `true` enables Trading-as-Git (default: `false` in paper, `true` in mt5_live)
- `JOURNAL_STAGED_TTL_SECONDS` — auto-reject staged entries older than this (default: `300`)
- `JOURNAL_COMMITTED_TTL_SECONDS` — auto-reject committed entries older than this (default: `120`)

See `.env.example` for the full list.

## Operational directories

| Path | Purpose | Backed up? |
| --- | --- | --- |
| `memory/` | Runtime JSON state, trade vectors, journal | yes (daily) |
| `logs/` | Structured logs (rotated) | yes (weekly) |
| `reports/` | Generated analysis reports | no (regenerable) |
| `backups/` | Auto-backups of memory/ + database/ | yes |
| `data/backtest_cache/` | Cached MT5 bars for backtests | no (regenerable) |
| `database/` | Optional SQLite | yes (daily) |

## Failure modes & mitigations

| Failure | Mitigation |
| --- | --- |
| MT5 terminal crash | `broker/health_monitor.py` detects, `human_override` auto-pauses |
| Telegram bot down | Alerts fall back to log; trading continues |
| Risk module raises | `risk_engine` catches, logs to audit trail, skips that check |
| Journal disk full | `trading_as_git._write` raises; orchestrator halts new STAGEs |
| Config import error | `Config()` raises on import; main.py exits before any side effect |
| Process crash mid-trade | On restart, `trading_orchestrator` reconciles open positions vs `memory/trade_memory.json` |

## Extension points

- **New analysis module** → drop file in `analysis/`, expose `compute(df)`,
  register in `intelligence/confluence_engine.py`.
- **New risk check** → subclass `RiskCheck` in `risk/risk_engine.py`, add to
  `RISK_CHECKS` registry.
- **New broker** → implement the `Broker` protocol (currently implicit in
  `broker/mt5_connection.py`); add a branch in `execution/execution_router.py`.
- **New agent** → subclass `BaseAgent` (in `core/`), subscribe to the bus in
  `orchestrator/communication_bus.py`.
- **New alert channel** → implement `AlertChannel` protocol, register in
  `alerts/__init__.py`.

For step-by-step recipes, see the per-module tests under `tests/` — they
double as usage examples.

# Trading-as-Git — Approval-gated trading for Forex AI

> Inspired by OpenAlice's [Trading as Git](https://openalice.ai/docs/core-concepts/trading-as-git)
> pattern, adapted to our Python forex-trading system.

## Why

The default Forex AI loop is autonomous: signal → risk gate → execution.
That's great when the system is well-tuned, but dangerous when:

- A new strategy is being validated
- A live broker account is connected for the first time
- Market regime has shifted and signals look off
- You're demonstrating the system to a stakeholder

Trading-as-Git inserts a **reviewable, reversible checkpoint** between
"risk says OK" and "broker receives the order". Every trade intention is a
file you can `cat`, `jq`, diff, or revert. Nothing reaches the broker
without an explicit PUSH step.

## The three phases

```
   STAGE          COMMIT          PUSH
   ─────          ──────          ────
   draft          approved        executed
     │              │                │
     └── REJECT ────┘                │
                                     │
                              broker ticket returned
```

| Phase | File location | Meaning |
| --- | --- | --- |
| STAGED | `memory/trading_journal/staged/<id>.json` | Intention recorded. Risk checks not yet passed. |
| COMMITTED | `memory/trading_journal/committed/<id>.json` | Risk checks passed. Awaiting human approval (or auto-push if configured). |
| PUSHED | `memory/trading_journal/pushed/<id>.json` | Broker accepted the order. Ticket recorded. |
| REJECTED | `memory/trading_journal/rejected/<id>.json` | Human (or override rule) killed the trade. Terminal. |

## Anatomy of a journal entry

```json
{
  "id": "20260706-081234-a1b2c3d4",
  "symbol": "EURUSD",
  "side": "BUY",
  "lot_size": 0.10,
  "entry_price": 1.0850,
  "stop_loss": 1.0820,
  "take_profit": 1.0920,
  "strategy": "cci_state_machine+flip_zone",
  "confidence": 0.72,
  "risk_score": 0.31,
  "rationale": "CCI state flipped bullish at 1.0848, flip-zone confluence at 1.0850-1.0855, news calendar clear for next 45min.",
  "metadata": { "agent": "decision_agent", "session": "abc123" },
  "state": "committed",
  "created_at": "2026-07-06T08:12:34+00:00",
  "committed_at": "2026-07-06T08:12:35+00:00",
  "pushed_at": null,
  "rejected_at": null,
  "rejection_reason": null,
  "pushed_broker_ticket": null
}
```

## How to use it

### From the orchestrator

```python
from orchestrator.trading_as_git import TradingJournal

journal = TradingJournal()

# 1) Stage
intention = journal.stage(
    symbol="EURUSD",
    side="BUY",
    lot_size=0.10,
    entry_price=1.0850,
    stop_loss=1.0820,
    take_profit=1.0920,
    strategy="cci_state_machine+flip_zone",
    confidence=0.72,
    risk_score=0.31,
    rationale="CCI state flipped bullish at 1.0848, flip-zone confluence at 1.0850-1.0855",
)

# 2) Run risk checks; on pass:
journal.commit(intention.id)

# 3a) Auto-push (default):
result = journal.push(intention.id, executor=execution_router.send_order_intention)

# 3b) OR wait for human approval (Telegram /stop, /approve, /reject)
#     The orchestrator polls pending committed/ entries on each cycle.
```

### From the CLI

```bash
# Inspect journal state
python -m orchestrator.trading_as_git status

# Show a single entry
python -m orchestrator.trading_as_git show 20260706-081234-a1b2c3d4

# Reject a pending trade
python -m orchestrator.trading_as_git reject 20260706-081234-a1b2c3d4 "spread too wide"
```

### From Telegram

The existing Telegram bot commands are extended:

- `/journal` — show current staged + committed intentions
- `/approve <id>` — push a committed intention to the broker
- `/reject <id> <reason>` — reject any pre-push intention

(These wire into `alerts/telegram_bot.py` and call `TradingJournal` methods
directly — no orchestrator round-trip required.)

## Atomicity and crash safety

All state transitions use `os.replace()` (POSIX atomic rename) on the same
filesystem. The journal lives under `memory/`, which is a single directory
tree on the host. If the process crashes mid-transition, you end up with
either the old file or the new file — never both, never neither.

If the process crashes between COMMIT and PUSH, the intention sits in
`committed/` indefinitely. On next startup, the orchestrator resumes from
there (it sees a committed intention and either pushes it or expires it
based on `created_at` age).

## Expiry

Stale staged/committed intentions are expired by the orchestrator's
`daily_routine.py`:

- Staged entries older than 5 minutes → auto-rejected with reason
  `"staged_too_long"`. The market moved on; signal is stale.
- Committed entries older than 2 minutes → auto-rejected with reason
  `"committed_too_long"`. If a human didn't approve in 2 min, default to
  safety.

Both thresholds are configurable via `JOURNAL_STAGED_TTL_SECONDS` and
`JOURNAL_COMMITTED_TTL_SECONDS` env vars.

## What Trading-as-Git is NOT

- **Not a strategy backtest log.** Use `reports/` and the backtest engine
  for that. The journal records real-trade intentions only.
- **Not a substitute for the audit trail.** `orchestrator/audit_trail.py`
  records every system event (risk rejection, strategy change, override).
  The journal records only trade intentions.
- **Not for paper mode by default.** Paper mode can run without the journal
  (no real money at risk). Enable with `JOURNAL_ENABLED=true` to test the
  workflow end-to-end without a broker.

# Agent Workflow

> How the multi-agent layer (`agents/`) and intelligence layer
> (`intelligence/`) collaborate to produce a trade decision.

## Agents

| Agent | File | Role |
| --- | --- | --- |
| `MarketAgent` | `agents/market_agent.py` | Watches the symbol universe; emits "market open / close / news blackout" events. |
| `AnalysisAgent` | `agents/analysis_agent.py` | Runs technical analysis modules (ODD enhancers, flip zones, CCI state machine, curve MTF). |
| `ChartAgent` | `agents/chart_agent.py` | Renders chart snapshots for the audit trail and Telegram. |
| `DecisionAgent` | `agents/decision_agent.py` | Fuses analyses + intelligence into BUY / SELL / WAIT. |
| `RiskAgent` | `agents/risk_agent.py` | Computes risk_score; coordinates with `risk/` modules. |
| `LearningAgent` | `agents/learning_agent.py` | Records trade outcomes; updates pattern memory. |
| `MasterAnalyst` | `agents/master_analyst.py` | High-level orchestrator for LLM-driven narrative analysis. |

## Communication

All inter-agent communication goes through `AgentMessageBus`
(`orchestrator/communication_bus.py`). Direct imports between agents are
forbidden — they create circular deps and bypass the audit trail.

```python
from orchestrator.communication_bus import AgentMessageBus, AgentMessage

bus = AgentMessageBus()

bus.publish(AgentMessage(
    source="analysis_agent",
    msg_type="signal",
    data={"symbol": "EURUSD", "direction": "BULLISH", "confidence": 0.72},
    priority="normal",
))

# In another agent:
msg = bus.consume(filter_type="signal")
```

Messages are persisted to `memory/agent_messages.jsonl` for audit.

## Intelligence layer

The `intelligence/` modules sit between raw analysis and the decision
agent. They don't emit trade decisions — they enrich the signal:

- `confluence_engine.py` — weights multiple analysis modules into a single
  confidence score.
- `confidence_calibrator.py` — adjusts confidence based on historical
  accuracy per strategy.
- `news_ai.py` + `news_sources.py` — scrapes news, runs NLP sentiment,
  emits "news blackout" signals before high-impact events.
- `event_classifier.py` — classifies economic calendar events into
  tradeable / wait-and-see / blackout.
- `currency_impact.py` — maps events to affected currency pairs.
- `signal_validator.py` — final sanity check (spread, liquidity, news
  proximity) before the decision agent sees the signal.

## Decision lifecycle

```
   ┌───────────────┐
   │  scheduler    │   every 60s (default)
   └───────┬───────┘
           │ tick
           ▼
   ┌───────────────┐
   │ market_agent  │   is market open? news blackout?
   └───────┬───────┘
           │ market_ok
           ▼
   ┌───────────────┐
   │analysis_agent │   compute ODD, flip, CCI, curve
   └───────┬───────┘
           │ analyses
           ▼
   ┌───────────────┐
   │  intelligence │   confluence, calibrator, news, validator
   └───────┬───────┘
           │ enriched signal
           ▼
   ┌───────────────┐
   │decision_agent │   BUY / SELL / WAIT + confidence
   └───────┬───────┘
           │ decision
           ▼
   ┌───────────────┐
   │  risk_agent   │   risk_score, all risk/ checks
   └───────┬───────┘
           │ approved
           ▼
   ┌───────────────┐
   │ trading_as_git│   STAGE → COMMIT → PUSH
   └───────┬───────┘
           │
           ▼
   ┌───────────────┐
   │  execution    │   paper or MT5
   └───────────────┘
           │
           │ on close:
           ▼
   ┌───────────────┐
   │learning_agent │   update pattern memory, retrain
   └───────────────┘
```

## Failures and timeouts

Each agent runs in its own thread with a per-cycle timeout (default 30s).
A timeout counts as "no signal this cycle" — it does NOT abort the loop.
Three consecutive timeouts from the same agent triggers a `self_healing.py`
restart of that agent (max 3 restarts per hour).

Audit trail records every agent invocation, timeout, and error. Use
`orchestrator/audit_trail.py:Tail` to live-tail events:

```bash
python -c "from orchestrator.audit_trail import AuditTrail; AuditTrail().tail()"
```

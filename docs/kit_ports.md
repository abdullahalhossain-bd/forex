# K.I.T. Ports (Signal-Execution-Labs)

> Retry utility + model failover service ported from
> [Signal-Execution-Labs/forex-trading-ai-agent](https://github.com/Signal-Execution-Labs/forex-trading-ai-agent)
> (K.I.T. — Knight Industries Trading), an AI trading agent framework.

## Why

K.I.T. is a TypeScript-based AI trading agent. Two of its core utilities are
valuable for any trading system:

1. **Retry utility** — exponential backoff with jitter for reliable API calls
   (broker, Telegram, exchange). Preset policies for different services.
2. **Model failover service** — rotate between multiple API keys when one fails.
   Round-robin, cooldown, session pinning, and model fallback support.

## Module layout

```
core/retry_with_failover.py    RetryPolicy + retry_sync/retry_async + ModelFailoverService
```

## Quick start

### Retry utility

```python
from core.retry_with_failover import retry_sync, retry_async, RetryPolicy, EXCHANGE_RETRY

# Synchronous retry
result = retry_sync(
    lambda: broker.place_order(...),
    policy=EXCHANGE_RETRY,
    label="place_order",
)

# Async retry
result = await retry_async(
    lambda: broker.place_order_async(...),
    policy=RetryPolicy(attempts=5, min_delay_ms=2000),
    label="place_order",
)

# Custom policy
custom = RetryPolicy(
    attempts=10, min_delay_ms=500, max_delay_ms=30000,
    jitter=0.3, retry_status_codes=[429, 503],
)
```

### Model failover

```python
from core.retry_with_failover import ModelFailoverService, AuthProfile

failover = ModelFailoverService()
failover.register_profiles("groq", [
    AuthProfile(id="key1", provider="groq", key="gsk_..."),
    AuthProfile(id="key2", provider="groq", key="gsk_..."),
])

# Get next available profile (round-robin)
profile = failover.get_next_profile("groq")
try:
    result = call_llm(profile.key)
    failover.mark_used(profile.id)
except RateLimitError:
    failover.cooldown(profile.id)  # this key won't be used for 60s
    # Next call will use a different key
```

## Preset retry policies

| Policy | Attempts | Min delay | Max delay | Jitter | Use case |
| --- | --- | --- | --- | --- | --- |
| `DEFAULT_RETRY` | 3 | 1000ms | 30s | 0.2 | General |
| `TELEGRAM_RETRY` | 3 | 1000ms | 60s | 0.25 | Telegram API |
| `DISCORD_RETRY` | 3 | 1000ms | 30s | 0.2 | Discord API |
| `EXCHANGE_RETRY` | 5 | 2000ms | 60s | 0.3 | Exchange/broker APIs |
| `MT5_RETRY` | 3 | 500ms | 10s | 0.15 | MT5 terminal calls |

## Tests

`tests/test_kit_ports.py` — **20 tests**, all passing.

## Credits

- **Original author**: [Signal-Execution-Labs (K.I.T. Team)](https://github.com/Signal-Execution-Labs) — MIT license.
- **Port author**: Forex AI project contributors.

# aiomql Ports (Ichinga-Samuel)

> Trading sessions module ported from [Ichinga-Samuel/aiomql](https://github.com/Ichinga-Samuel/aiomql)
> — an async MT5 trading library with strategy orchestration, session management,
> and built-in technical analysis.

## Why

The aiomql library has a clean, well-documented trading session system that
defines time windows when trading is allowed, with automatic actions at session
boundaries (close all, close winners, close losers). This is a fundamental
trading concept that was missing from the project.

## Module layout

```
orchestrator/trading_sessions.py    Session + Sessions + forex_sessions() preset
```

## Quick start

```python
from orchestrator.trading_sessions import Session, Sessions, forex_sessions

# Use preset forex sessions
fx = forex_sessions()
# → Tokyo (00:00-08:00), London (08:00-16:00, close_all on end),
#   NY (13:00-21:00, close_loss on end), Sydney (21:00-23:59)

# Or create custom sessions
sessions = Sessions()
sessions.add(Session(start=8, end=16, on_end="close_all", name="London"))
sessions.add(Session(start=13, end=21, on_end="close_loss", name="NY"))

# Check if trading is allowed
if sessions.is_trading_time():
    # Execute trades
    pass
else:
    next_session = sessions.find_next()
    print(f"Next: {next_session.name} in {next_session.until_start()}s")

# Check for session boundary transitions (poll each cycle)
actions = sessions.get_pending_actions()
for session, action_type in actions:
    if action_type == "end" and session.on_end == "close_all":
        # Close all positions
        broker.close_all_positions()
    elif action_type == "end" and session.on_end == "close_loss":
        # Close only losing positions
        broker.close_losing_positions()

# Get session summary
for s in sessions.list_sessions():
    print(f"{s['name']}: {s['start']}→{s['end']} in_session={s['in_session']}")
```

## Features

- **Session**: time window with start/end, on_start/on_end actions
- **Sessions**: container with find_current(), find_next(), is_trading_time()
- **Boundary detection**: `get_pending_actions()` detects session transitions
- **Preset**: `forex_sessions()` creates Tokyo/London/NY/Sydney sessions
- **Duration**: `session.duration()` → (hours, minutes, seconds)
- **Time until**: `session.until_start()` / `session.until_end()`

## Tests

`tests/test_aiomql_ports.py` — **27 tests**, all passing.

## Credits

- **Original author**: [Ichinga-Samuel](https://github.com/Ichinga-Samuel) — MIT license.
- **Port author**: Forex AI project contributors.

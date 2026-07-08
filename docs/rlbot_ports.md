# RLBot Ports (Seanman519)

> Action masking module ported from [Seanman519/RLBOT](https://github.com/Seanman519/RLBOT)
> — a reinforcement learning trading bot using MT5 + TensorFlow + Ray.

## Why

Action masking is essential for RL trading environments. It prevents the agent
from taking **invalid actions** (e.g., closing a position that doesn't exist,
or opening a second position when one is already open). Without masking, the
agent wastes training time exploring impossible actions and may learn to
exploit them.

## Module layout

```
rl/action_masking.py    Action map + portfolio + mask + logit masking
```

## Quick start

```python
from rl.action_masking import (
    build_action_map, build_portfolio, make_action_mask, apply_mask, get_valid_actions
)
import numpy as np

# 1. Build the action map (discrete RL actions → trading operations)
action_map = build_action_map(max_short=2, max_long=2, num_symbols=1)
# Action 0: HOLD
# Action 1: OPEN SHORT lot=1
# Action 2: CLOSE SHORT lot=1
# Action 3: OPEN SHORT lot=2
# ... etc

# 2. Build the portfolio state (gym representation)
portfolio = build_portfolio(num_symbols=1, max_short=2, max_long=2)

# 3. Compute which actions are currently valid
mask = make_action_mask(action_map, portfolio)
# → [1, 1, 0, 1, 0, 1, 0, 1, 0]  (HOLD + all OPENs allowed, no CLOSEs)

# 4. Apply mask to RL agent logits (blocked → -inf before softmax)
logits = agent.predict(state)
masked_logits = apply_mask(logits, mask)
action = np.argmax(masked_logits)  # will never select a blocked action

# 5. (Optional) See what actions are valid in human-readable form
valid = get_valid_actions(action_map, mask)
# → ['HOLD', 'OPEN SHORT lot=1 sym=0', 'OPEN SHORT lot=2 sym=0', ...]
```

## Features

- **Action map**: translates discrete RL actions (integers) to trading operations
  (open/close, long/short, lot size, symbol index)
- **Portfolio state**: tracks open positions (size, direction, max allowed)
- **Mask computation**: binary mask based on current portfolio state
- **must_hold flag**: forces HOLD during news blackout, session close, weekends,
  or minimum hold time after opening
- **Logit masking**: sets blocked action logits to -inf (safe before softmax)
- **Human-readable labels**: `get_valid_actions()` for debugging

## Tests

`tests/test_rlbot_ports.py` — **14 tests**, all passing.

## Credits

- **Original author**: [Seanman519](https://github.com/Seanman519) — MIT license.
- **Port author**: Forex AI project contributors.

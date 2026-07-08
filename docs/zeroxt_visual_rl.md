# ZeroXT Visual RL Ports

> 3 modules ported from [zeroxt32/Forex-Expert-Advisor-Python](https://github.com/zeroxt32/Forex-Expert-Advisor-Python)
> — a deep RL forex trading system that reads MT5 chart screenshots as observations.

## Why

The ZeroXT repo takes a fundamentally different approach to forex trading:
instead of numerical indicators, the RL agent reads **chart screenshots**
(224×224 pixel images) as its observation. The agent learns to identify
visual patterns directly from the chart images, including trade entry/exit
markers overlaid by the ChartDecorator.

Three portable concepts:

1. **Softplus reward function** — asymmetric reward shaping where losses
   hurt 10× more than wins help, with time decay and threshold adaptation
2. **TimeSformer block** — spatiotemporal transformer for processing
   sequences of chart images (multi-frame observations)
3. **ChartDecorator** — draws account balance bars, trade markers, and
   profit indicators directly onto chart images for visual RL

## Module layout

```
rl/reward_functions.py              Softplus + asymmetric + sharpe rewards
ml/timesformer_block.py             TimeSformer transformer + actor/critic builders
visualization/chart_decorator.py    Visual trade overlay on chart screenshots
```

## 1. Reward Functions

```python
from rl.reward_functions import softplus_reward, TradeState, get_reward

# Direct call
r = softplus_reward(profit=5.0, time_step=2, max_profit=5.0, position="buy")
# → 0.072 (small positive — win)

r = softplus_reward(profit=-5.0, time_step=2, max_profit=0.0, position="buy")
# → -0.202 (large negative — loss hurts 10× more)

# Via TradeState (for RL environments)
trade = TradeState(profit=3.0, time_step=5, max_profit=3.0, position="buy")
r = get_reward(trade)
```

The softplus reward has four key features:
- **Asymmetric scaling**: `reward/10` for wins, `reward*10` for losses
- **Time decay**: `log(1 + exp(-time_step/40))` — encourages prompt exits
- **Threshold adaptation**: compares against best-so-far profit (watermark)
- **Early trade bonus**: young profitable trades get boosted

Also includes `simple_pnl_reward`, `asymmetric_reward`, and `sharpe_reward`.

## 2. TimeSformer Block

```python
from ml.timesformer_block import TimeSformerBlock, build_visual_actor, build_visual_critic

# Standalone block
block = TimeSformerBlock(hidden_dim=256, num_heads=8)
output = block(input_tensor)  # (batch, seq_len, hidden_dim) → same shape

# Full actor model (3D CNN → TimeSformer → Dense → softmax)
actor = build_visual_actor(
    state_size=(4, 224, 224, 3),  # 4 frames of 224×224 RGB
    action_size=3,                 # BUY/SELL/HOLD
    hidden_dim=256,
    num_heads=8,
)

# Critic model (same architecture, single value output)
critic = build_visual_critic(
    state_size=(4, 224, 224, 3), action_size=3,
)
```

The TimeSformer block implements:
- Pre-norm multi-head self-attention
- Feedforward network (2-layer MLP with ReLU)
- Layer normalization + residual connections

Requires TensorFlow/Keras. Gracefully degrades to a stub if TF is not installed.

## 3. ChartDecorator

```python
from visualization.chart_decorator import ChartDecorator

decorator = ChartDecorator()

# Create a blank chart (or load an MT5 screenshot)
img = ChartDecorator.create_blank_chart()  # 224×224 dark background

# Overlay trade information
img = decorator.decorate(
    img,
    account_balance=1200,   # above standard → blue profit bar
    position="buy",         # green position indicator
    profit=25,              # positive → cyan profit segments
    start_lines={"ask_line": 100, "bid_line": 110},  # entry price
    end_lines={"ask_line": 80, "bid_line": 90},       # current price
)

img.save("decorated_chart.png")
```

The decorator draws:
- **Top bar**: profit/loss segments (cyan=profit, red=loss) + balance progress
- **Bottom bar**: account health (green=healthy, red=depleted, blue=profit) + position indicator
- **Trade lines**: entry (full width) and exit (right side) markers on the price axis

Requires Pillow. Tested with 224×224 images (matching the original).

## Tests

`tests/test_zeroxt_ports.py` — **23 tests** (3 skipped if TF not installed):
- 12 reward function tests (softplus win/loss, asymmetry, time decay, early bonus, simple PnL, asymmetric, sharpe, TradeState)
- 4 TimeSformer tests (shape preservation, actor/critic model building, stub without TF)
- 6 ChartDecorator tests (blank chart, BUY/SELL/CLOSE decoration, no trade lines, negative balance edge case)

All passing.

## What was NOT ported

- **ForexCustomEnv** — the full RL environment. It depends on chart image
  files on disk, pixel-level ask/bid line detection, and specific dataset
  directories. Too tightly coupled to the original's data pipeline.
- **Ray RLlib + CfC RNN** (Liquids.py) — requires `ray[rllib]`, `ncps`,
  `gym`, `ale_py` — very heavy dependencies. The TimeSformer block achieves
  the same spatiotemporal attention without RLlib.
- **Expert advice training** — depends on pre-recorded expert decision CSVs
  that are not in the repo.

## Credits

- **Original author**: [zeroxt32](https://github.com/zeroxt32) — MIT license.
- **Source**: T32_v5.py (1376 lines), forex_utils.py, Liquids.py.
- **Port author**: Forex AI project contributors.

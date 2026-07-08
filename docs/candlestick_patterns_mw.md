# Candlestick Patterns Scanner (MotiveWave Port)

> 33-pattern candlestick scanner ported from
> [RauchenwaldC/motivewave-candlestick-pattern-study](https://github.com/RauchenwaldC/motivewave-candlestick-pattern-study)
> (Java MotiveWave study). Faithful Python port — same patterns, same defaults,
> same trend-filter logic.

## Why a second pattern module?

The project already has `analysis/patterns.py`, `analysis/engulfing_bar_strategy.py`,
`analysis/pin_bar_strategy.py`, and `analysis/advanced_patterns.py`. Those are
**book-based single-strategy modules** — each implements one pattern deeply with
confluence rules, entry tactics, SL/TP logic.

This new module (`analysis/candlestick_patterns_mw.py`) is a **broad scanner**
that detects 33+ patterns in a single pass:

- Use it for **screening**: "show me every Morning Star in EURUSD H1 over the
  last 6 months."
- Use it for **confluence**: when another strategy fires, check if a confirming
  candlestick pattern also fired on the same bar.
- Use it for **alerts**: scan a universe of pairs every cycle and alert when
  a high-probability 3-bar pattern (e.g., Morning Star, Three White Soldiers)
  appears in the correct trend context.

The two layers complement each other. The confluence engine can fuse outputs.

## Patterns detected

### 1-bar patterns (11)

| Bullish | Bearish | Neutral |
| --- | --- | --- |
| Hammer | Shooting Star | Doji |
| Inverted Hammer | Hanging Man | Long-Legged Doji |
| Dragonfly Doji | Gravestone Doji | Spinning Top |
| Bullish Marubozu | Bearish Marubozu | |

### 2-bar patterns (10)

| Bullish | Bearish |
| --- | --- |
| Bullish Engulfing | Bearish Engulfing |
| Bullish Harami | Bearish Harami |
| Piercing Line | Dark Cloud Cover |
| Tweezer Bottom | Tweezer Top |
| Bullish Kicker | Bearish Kicker |

### 3-bar patterns (12)

| Bullish | Bearish |
| --- | --- |
| Morning Star | Evening Star |
| Morning Doji Star | Evening Doji Star |
| Bullish Abandoned Baby | Bearish Abandoned Baby |
| Three White Soldiers | Three Black Crows |
| Three Inside Up | Three Inside Down |
| Three Outside Up | Three Outside Down |

## Trend-aware filtering

Inspired by the MotiveWave study's "Require Correct Trend Context" option.
Uses a dual 50/200 MA system:

- **UPTREND**: price > 200MA by > threshold%, 200MA rising, 50MA > 200MA
- **DOWNTREND**: price < 200MA by > threshold%, 200MA falling, 50MA < 200MA
- **SIDEWAYS**: otherwise

When `trend_filter=True`:
- **Bullish reversal patterns** (Hammer, Morning Star, etc.) only show in **downtrends**
- **Bearish reversal patterns** (Shooting Star, Evening Star, etc.) only show in **uptrends**
- **Neutral patterns** (Doji, Spinning Top) show in any trend
- **Continuation patterns** (Marubozu) show in any trend

This significantly improves signal quality — a Hammer in an uptrend is not a
reversal signal, so it's suppressed.

## Quick example

```python
from analysis.candlestick_patterns_mw import compute

# Scan MT5-cached data
import pandas as pd
df = pd.read_parquet("data/backtest_cache/EURUSD_H1_3000.parquet")
out = compute(df, trend_filter=True, fast_ma_period=50, slow_ma_period=200,
              trend_threshold_pct=0.5)

# Show all 3-bar patterns detected
three_bar = out[out["csp_bars"] == 3]
print(three_bar[["csp_pattern", "csp_category", "csp_trend"]].dropna())

# Latest bar signal
last = out.iloc[-1]
if last["csp_pattern"]:
    print(f"Pattern: {last['csp_pattern']} ({last['csp_category']}) in {last['csp_trend']}")
```

## API

```python
compute(
    df,
    *,
    detect_1bar=True,           # enable 1-bar patterns
    detect_2bar=True,           # enable 2-bar patterns
    detect_3bar=True,           # enable 3-bar patterns
    detect_bullish=True,        # enable bullish patterns
    detect_bearish=True,        # enable bearish patterns
    detect_neutral=True,        # enable neutral patterns
    trend_filter=False,         # enable trend-aware filtering
    fast_ma_period=50,          # fast MA for trend detection
    slow_ma_period=200,         # slow MA for trend detection
    trend_threshold_pct=0.5,    # % deviation from slow MA to confirm trend
) -> DataFrame
```

## Output columns

| Column | Type | Description |
| --- | --- | --- |
| `csp_pattern` | str / NaN | Pattern name (e.g., "Morning Star") or NaN if no pattern |
| `csp_category` | str / NaN | "bullish", "bearish", "neutral", or NaN |
| `csp_bars` | int | 1, 2, or 3 (pattern length) |
| `csp_signal` | int | +1 (bullish), -1 (bearish), 0 (neutral/none) |
| `csp_trend` | str | "uptrend" / "downtrend" / "sideways" (only when `trend_filter=True`) |

## Pattern priority

When multiple patterns match the same bar, more-specific patterns are checked
first (faithful to the Java source's check order):

1. Long-Legged Doji (specific) before Doji (generic)
2. Dragonfly Doji before Doji
3. Gravestone Doji before Doji
4. Morning Doji Star before Morning Star
5. Evening Doji Star before Evening Star
6. Bullish/Bearish Abandoned Baby before Morning/Evening Star

Only ONE pattern is reported per bar (the first match wins).

## Differences from the MotiveWave original

| Aspect | MotiveWave Java | This Python port |
| --- | --- | --- |
| Language | Java (MotiveWave SDK) | Python (pandas/numpy) |
| Pattern detection | Per-bar via `checkXxx(int, DataSeries)` | Per-bar via detector functions |
| Trend detection | 50/200 SMA with slope over 10 bars | Same (faithful port) |
| Output | Visual markers on chart + signals | DataFrame columns |
| Signals | `BULLISH_PATTERN` / `BEARISH_PATTERN` | `csp_signal` column (+1/-1/0) |
| Tests | None in upstream | 34 unit tests (1 skipped) |
| Empty/single-bar edge cases | Not handled | Handled explicitly |

## Integration with confluence engine

```python
from intelligence.ported_indicators_registry import register, PortedIndicator
from analysis.candlestick_patterns_mw import compute as csp_compute

register(PortedIndicator(
    name="candlestick_patterns_mw",
    display_name="Candlestick Patterns (MotiveWave)",
    source_mql4="motivewave-candlestick-pattern-study (Java)",
    compute_fn=csp_compute,
    default_params={"trend_filter": True, "fast_ma_period": 50, "slow_ma_period": 200},
    output_columns=["csp_pattern", "csp_category", "csp_bars", "csp_signal", "csp_trend"],
    confluence_signal_column="csp_signal",
    description="33-pattern candlestick scanner with trend-aware filtering.",
))
```

## Tests

`tests/test_candlestick_patterns_mw.py` — **34 tests**:
- 11 one-bar pattern tests (Hammer, Shooting Star, Marubozu, etc.)
- 8 two-bar pattern tests (Engulfing, Harami, Piercing, Kicker, etc.)
- 2 three-bar pattern tests (Three White Soldiers, Three Black Crows)
- 3 trend-filter tests (uptrend blocks bullish, downtrend blocks bearish, neutral in any)
- 3 category toggle tests (disable bullish/bearish/neutral)
- 4 output shape tests (columns, signal values, pattern-length consistency, edge cases)
- 2 random-walk integration tests

All passing (1 skipped — plain Doji is hard to trigger in isolation because
Long-Legged/Dragonfly/Gravestone are checked first).

## Credits

- **Original author**: [RauchenwaldC](https://github.com/RauchenwaldC) — MIT license.
- **Source**: `src/CandlestickPatterns.java` (1304 lines, MotiveWave Java study).
- **Port author**: Forex AI project contributors.
- The original copyright notice is preserved in the ported module's header.

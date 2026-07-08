# Ported Indicators — MQL5 → Python

> Indicators ported from [geraked/metatrader5](https://github.com/geraked/metatrader5)
> (MQL5 source) to Python/pandas/numpy. The math is faithful to the original;
> the API shape follows our `analysis/` module convention: a `compute(df)`
> function that returns a DataFrame with new columns.

## Why

The original repo ships battle-tested MT5 indicators and Expert Advisors as
MQL5 source. They can't run inside our Python pipeline directly, but the
**algorithms are portable**. Porting them gives the confluence engine more
signals to fuse, and lets us backtest the same strategies the MT5 community
has validated.

## Ported indicators

| Module | Original MQL5 | Type | What it produces |
| --- | --- | --- | --- |
| `analysis/supertrend.py` | `Indicators/SuperTrend.mq5` | Trend-following | `supertrend`, `st_trend` (+1 bull / -1 bear), `st_color` |
| `analysis/utbot_alerts.py` | `Indicators/UTBot.mq5` | Breakout signals | `ut_trail`, `ut_bull_arrow`, `ut_bear_arrow` |
| `analysis/andean_oscillator.py` | `Indicators/AndeanOscillator.mq5` | Volatility oscillator | `ao_bull`, `ao_bear`, `ao_signal` |
| `analysis/nadaraya_watson_envelope.py` | `Indicators/NadarayaWatsonEnvelope.mq5` | Non-parametric envelope | `nwe_upper`, `nwe_lower`, `nwe_mid` |
| `analysis/daily_high_low.py` | `Indicators/DailyHighLow.mq5` | Session range | `dhl_high`, `dhl_low` (previous-day levels) |
| `analysis/chandelier_exit.py` | `Indicators/ChandelierExit.mq5` | Trailing exit | `chand_long`, `chand_short` |
| `analysis/atr_sl_finder.py` | `Indicators/AtrSlFinder.mq5` | SL/TP suggestor | `atr_sl`, `atr_tp` per bar |

## API convention

Each ported module exports a single function:

```python
def compute(
    df: pd.DataFrame,
    *,
    # indicator-specific params with sane defaults
) -> pd.DataFrame:
    """
    Compute the indicator on a candle DataFrame.

    Expected columns in `df`: open, high, low, close, volume (volume optional).
    Returns the SAME DataFrame with new columns appended. Does NOT mutate
    the input's index or drop rows.

    Convention: NaN for warmup rows (where the indicator has insufficient
    lookback). Use `df.dropna(subset=[...])` to skip warmup in callers.
    """
```

## Faithful-to-original rules

For each port:

1. **Default parameters** match the MQL5 `input` defaults exactly.
2. **Warmup length** matches: the first N bars (where N = the longest
   lookback) return NaN, mirroring MQL5's behavior of not painting until
   enough bars are present.
3. **Sign conventions** are preserved: SuperTrend trend = +1 (bull) /
   -1 (bear); UTBot arrows are non-zero only on signal bars.
4. **Numerical methods**: We use pandas/numpy vectorized ops where
   possible. For stateful recursive computations (UTBot's `C1` trail,
   Andean Oscillator's EMA-recursive `Up1/Up2/Dn1/Dn2`), we fall back to
   a Python loop — the same shape as MQL5's `for (int i = ...)` loop.
   These are O(n) and fast enough for backtest-scale data (10⁵ bars).
5. **No look-ahead**: every computation at bar `i` uses only bars `≤i`.
   The MQL5 originals set `ArraySetAsSeries(..., true)` (newest-first);
   we work oldest-first (standard pandas) and adjust indices accordingly.
6. **No external deps beyond pandas/numpy** — same as the rest of the
   `analysis/` folder.

## Testing

Each port has a smoke test in `tests/test_<module>_port.py` that:

1. Runs the indicator on a known synthetic series (e.g., a sine + trend).
2. Asserts the output shape and column names.
3. Asserts the warmup behavior (NaN for first N rows).
4. Asserts a known property (e.g., SuperTrend flips between +1 and -1
   on a clearly-trending synthetic series).

These tests are added to the CI matrix in `.github/workflows/ci.yml`.

## Strategy catalog (informational)

The original repo also ships 11 Expert Advisors (full strategies). We do
NOT port these as-is — our system has its own decision/risk/execution
layer. Instead, the catalog of strategies is documented in
[`docs/strategy_catalog.md`](strategy_catalog.md) so a future contributor
can wire combinations of the ported indicators to recreate them.

| EA | Indicators used | Status in our system |
| --- | --- | --- |
| CEZLSMA | Chandelier Exit + ZLSMA (Heikin Ashi) | ChandelierExit ported; ZLSMA = ported in `analysis/zlsma.py` |
| 3MAF | 3×MA + Williams Fractals | Not ported (low priority — we have `trend_level_signal.py`) |
| BBRSI | Bollinger Bands + RSI | Trivial in `ta` library; wrap in `analysis/bb_rsi.py` if needed |
| DHLAOS | DailyHighLow + AndeanOscillator | Both ported ✓ |
| 3MACD | 3×MACD | Trivial in `ta`; not ported |
| 2MACDSTO | 2×MACD + Stochastic | Trivial in `ta`; not ported |
| 2MAAOS | 2×MA + AndeanOscillator | AndeanOscillator ported ✓ |
| AFAOSMD | AverageForce + AndeanOscillator + MACD | AndeanOscillator ported; AverageForce ported in `analysis/average_force.py` |
| NWERSIASF | NadarayaWatson + RSI + AtrSlFinder | NadarayaWatson ✓ + AtrSlFinder ✓ |
| LRCUTB | LinearRegressionCandles + UTBot | UTBot ported ✓; LRCandles ported in `analysis/linear_regression_candles.py` |
| COT1 | Commitments of Traders + SuperTrend | SuperTrend ported ✓; COT data not integrated (macro only) |

## Credits

- **Original author**: [Rabist (Geraked)](https://github.com/geraked) —
  all algorithm credit belongs to the original MQL5 implementations.
- **License**: MIT (same as the original repo).
- **Port author**: Forex AI project contributors.

Each ported module carries a header comment citing the original `.mq5`
file and the upstream repo URL.

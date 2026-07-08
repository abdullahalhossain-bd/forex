# Strategy Catalog — Ported EA Strategies from geraked/metatrader5

> Reference catalog of the 11 Expert Advisors from
> [geraked/metatrader5](https://github.com/geraked/metatrader5). For each, we
> list the indicators used, the entry/exit logic, and how to recreate it
> inside our system using the ported Python indicators.

## How to use this catalog

Each strategy is a **recipe**, not a runnable module. To actually trade one:

1. Wire the listed indicators into `intelligence/confluence_engine.py`
   with the suggested weights.
2. Add a strategy tag (e.g., `strategy="DHLAOS"`) to the
   `TradeIntention.metadata` field when staging via Trading-as-Git.
3. Backtest with `python run_backtest.py --strategy DHLAOS --since 90d`.
4. Track per-strategy P&L in `reports/strategy_performance_<tag>.json`.

The confluence engine already supports multiple "strategy profiles"; this
catalog just documents which indicators + weights correspond to each EA.

---

## 1. CEZLSMA — Chandelier Exit + ZLSMA (Heikin Ashi)

**Indicators:**
- `analysis/chandelier_exit.py` (ChandelierExit)
- `analysis/zlsma.py` (ZLSMA — Zero Lag LSMA, ported in this update)

**Entry:**
- BUY when `ce_dir == 1` (Chandelier flips long) AND `close > zlsma`.
- SELL when `ce_dir == -1` AND `close < zlsma`.

**Exit:**
- Chandelier Exit's `ce_long_stop` / `ce_short_stop` is the trailing SL.

**Notes:** The original uses Heikin-Ashi candles; our Chandelier Exit
implementation already applies HA smoothing internally.

**Suggested confluence weights:**
- ChandelierExit direction: 0.6
- ZLSMA slope: 0.4

---

## 2. 3MAF — 3 Moving Averages + Williams Fractals

**Indicators:**
- 3× EMA (fast / mid / slow) — use `ta` library.
- Williams Fractals — not yet ported. Trivial to add to `analysis/`
  as `analysis/williams_fractals.py` if needed.

**Entry:**
- BUY when fast > mid > slow (stacked bullish) AND a down-fractal is
  broken upward.
- SELL when fast < mid < slow AND an up-fractal is broken downward.

**Notes:** We already have `analysis/trend_level_signal.py` covering
multi-MA stacking. The Williams Fractals are the unique piece.

**Suggested confluence weights:**
- MA stack direction: 0.5
- Fractal breakout: 0.5

---

## 3. BBRSI — Bollinger Bands + RSI

**Indicators:**
- Bollinger Bands (period 20, σ 2)
- RSI (period 14)

**Entry:**
- BUY when close touches lower band AND RSI < 30 (oversold reversal).
- SELL when close touches upper band AND RSI > 70 (overbought reversal).

**Notes:** Both indicators are in the `ta` library. Wrap them in
`analysis/bb_rsi.py` if you want a single module with the canonical
entry logic baked in.

**Suggested confluence weights:**
- BB touch: 0.5
- RSI extreme: 0.5

---

## 4. DHLAOS — DailyHighLow + AndeanOscillator (scalping)

**Indicators:**
- `analysis/daily_high_low.py` (DailyHighLow)
- `analysis/andean_oscillator.py` (AndeanOscillator)

**Entry:**
- BUY when close breaks above `dhl_high` AND `ao_phase == 1`
  (upside vol dominates).
- SELL when close breaks below `dhl_low` AND `ao_phase == -1`.

**Notes:** Default `previous=True` for DailyHighLow (no repaint).
AndeanOscillator has a 50-bar warmup; for M1 scalping that's ~50 min
of warmup before signals fire.

**Suggested confluence weights:**
- DailyHighLow breakout: 0.6
- AndeanOscillator phase: 0.4

---

## 5. 3MACD — Triple MACD (scalping)

**Indicators:**
- 3× MACD with different fast/slow lengths (e.g., 3/10, 5/20, 8/30)

**Entry:**
- BUY when all three MACDs are above their signal lines (or all
  histogram bars positive).
- SELL when all three below.

**Notes:** Trivial in `ta`. Could be added as
`analysis/triple_macd.py` if we want it; not a high priority.

**Suggested confluence weights:**
- MACD-1 alignment: 0.33
- MACD-2 alignment: 0.33
- MACD-3 alignment: 0.34

---

## 6. 2MACDSTO — 2 MACDs + Stochastic

**Indicators:**
- 2× MACD (fast / slow)
- Stochastic Oscillator (%K, %D)

**Entry:**
- BUY when fast MACD > signal AND slow MACD > signal AND Stoch %K
  crosses above %D from below 20.
- SELL when both MACDs < signal AND Stoch %K crosses below %D from
  above 80.

**Notes:** Trivial in `ta`.

---

## 7. 2MAAOS — 2 Moving Averages + AndeanOscillator

**Indicators:**
- 2× MA (fast / slow)
- `analysis/andean_oscillator.py`

**Entry:**
- BUY when fast MA > slow MA AND `ao_phase == 1`.
- SELL when fast MA < slow MA AND `ao_phase == -1`.

**Notes:** AndeanOscillator already ported ✓.

---

## 8. AFAOSMD — AverageForce + AndeanOscillator + MACD

**Indicators:**
- Average Force (ported in `analysis/average_force.py`)
- `analysis/andean_oscillator.py`
- MACD

**Entry:**
- BUY when AverageForce > threshold AND `ao_phase == 1` AND MACD
  histogram > 0.
- SELL symmetric.

---

## 9. NWERSIASF — NadarayaWatson + RSI + AtrSlFinder

**Indicators:**
- `analysis/nadaraya_watson_envelope.py`
- RSI (period 14)
- `analysis/atr_sl_finder.py`

**Entry:**
- BUY when close touches `nwe_lower` AND RSI < 35 (reversal from
  oversold). SL = `atr_sl_lower`. TP = `nwe_mid`.
- SELL when close touches `nwe_upper` AND RSI > 65. SL =
  `atr_sl_upper`. TP = `nwe_mid`.

**Notes:** All three indicators ported (RSI via `ta`).

**Suggested confluence weights:**
- NWE touch: 0.4
- RSI extreme: 0.3
- AtrSlFinder for SL/TP only (not for signal)

---

## 10. LRCUTB — LinearRegressionCandles + UTBot

**Indicators:**
- `analysis/linear_regression_candles.py`
- `analysis/utbot_alerts.py`

**Entry:**
- BUY when `ut_signal == +1` AND LRCandle is bullish (close > open).
- SELL when `ut_signal == -1` AND LRCandle is bearish.

**Notes:** UTBot ported ✓. LRCandles not yet ported — straightforward
extension if needed.

---

## 11. COT1 — Commitments of Traders + SuperTrend

**Indicators:**
- Commitments of Traders (COT) data — not integrated; we have
  `analysis/macro_data.py` for macro but no COT feed.
- `analysis/supertrend.py`

**Entry:**
- BUY when SuperTrend flips bull AND net non-commercial positioning
  is long (COT).
- SELL when SuperTrend flips bear AND net non-commercial positioning
  is short.

**Notes:** COT data is weekly and US-futures-only; for forex spot it
indirectly reflects speculator positioning. Skip this strategy unless
you have a COT data feed.

---

## Common risk parameters across all strategies

The original MQL5 EAs share a common risk-management block (defined in
`Include/EAUtils.mqh`). The Python equivalents (already in `risk/`):

| MQL5 input | Python equivalent | Default |
| --- | --- | --- |
| `Risk` (% of equity) | `RISK_PER_TRADE` env | 0.5% |
| `RiskMode` (fixed vol / % equity / etc.) | `risk/position_sizer.py` modes | equity % |
| `SLCoef` / `TPCoef` | strategy-specific (set per TradeIntention) | 1.0 / 1.0 |
| `Trail` / `TrailingStopLevel` | `risk/risk_engine.py` trailing check | disabled |
| `EquityDrawdownLimit` | `MAX_DAILY_DRAWDOWN_PCT` env | 3% |
| `Grid` (grid trading) | NOT IMPLEMENTED — high risk, deliberately omitted | n/a |
| `News` / `NewsMinsBefore` / `NewsMinsAfter` | `intelligence/news_ai.py` + `event_classifier.py` | 60/60 min |
| `OpenNewPos` / `MultipleOpenPos` | `MAX_OPEN_TRADES` / `MAX_POSITIONS` env | 6 / 8 |
| `MarginLimit` | `risk/exposure_manager.py` | 300% |
| `SpreadLimit` | `broker/spread_monitor.py` | broker-default |
| `MagicNumber` | `core/constants.py:MT5_MAGIC_NUMBER` | 424242 |

## Grid trading — deliberately NOT ported

The original repo's EAs support a "Grid" mode that opens additional
positions at fixed intervals as price moves against you. This is
deliberately NOT ported because:

1. Grid trading is the #1 cause of blown retail forex accounts.
2. It interacts badly with our kill switch (kill switch closes one
   position; grid reopens more).
3. The original README itself warns: *"some Expert Advisors have been
   combined with the Grid technique to forcefully enhance
   profitability, but this approach also introduces significant risk."*

If you really want grid behavior, implement it as a separate strategy
module under `analysis/grid_strategy.py` and gate it behind an explicit
`GRID_ENABLED=true` env var with a separate capital allocation pool.

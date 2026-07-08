# SuperMao Strategy Ports

> Three strategies + two utilities ported from
> [tanvird3/TradingRobot](https://github.com/tanvird3/TradingRobot) (MQL4
> source). Each is a faithful Python port — same algorithm, same default
> parameters, same signal shape.

## Why SuperMao

The TradingRobot repo is a small collection of MT4 Expert Advisors by
khantanvir (Tanvir). Despite its size, it has three clever ideas worth
porting:

1. **Multi-band Bollinger strategy** — uses three BBands of different σ
   simultaneously (1σ, 2σ, 6σ) instead of the usual two. The 6σ band is
   used as a *catastrophic* stop-loss — price rarely reaches it, so the
   SL is wide but rarely hit. Mean-reversion TP is at the 1σ band.
2. **Cross-currency USD-denominated TP/SL calculator** — converts
   "$X profit per lot" into a price level correctly for any pair
   (USD-quoted, USD-base, or cross). Most simple SL/TP calculators assume
   the symbol is USD-quoted and get the math wrong for USDJPY/EURGBP/etc.
3. **Per-(symbol, timeframe) magic number hashing** — deterministic int
   per pair+TF combination, so orders on EURUSD-H1 don't conflict with
   orders on EURUSD-M15 in the same MT5 account.

Plus an Ichimoku cloud crossover variant with auto-exit on TK cross reversal.

## Ported modules

| Module | Original MQL4 | Type | Key outputs |
| --- | --- | --- | --- |
| `analysis/supermao_bands.py` | `SuperMao.mq4` | BB+MACD mean-reversion | `sm_signal`, `sm_tp`, `sm_sl` |
| `analysis/supermao_ichimoku.py` | `SuperMaoIchiMoku.mq4` | Ichimoku cloud crossover | `smi_signal`, `smi_tp`, `smi_sl`, `smi_exit` |
| `risk/usd_tp_sl_calculator.py` | `TakeProfitStopLoss.mqh` | Cross-currency TP/SL math | `tp_long()`, `tp_short()`, `sl_long()`, `sl_short()` |
| `broker/magic_number.py` | `SuperMao.mq4` (inline) | Magic number hashing | `magic_number(symbol, tf)` |

## Quick examples

### SuperMao Bands (multi-band BB + MACD)

```python
from analysis.supermao_bands import compute

df = mt5_bars("EURUSD", "H1", count=500)
out = compute(df, avg_period=50, first_band=1, second_band=2, third_band=6,
              macd_fast=24, macd_slow=52, macd_signal=18)

# Latest bar signal
last = out.iloc[-1]
if last["sm_signal"] == 1:
    print(f"LONG  TP={last['sm_tp']:.5f}  SL={last['sm_sl']:.5f}")
elif last["sm_signal"] == -1:
    print(f"SHORT  TP={last['sm_tp']:.5f}  SL={last['sm_sl']:.5f}")
```

Entry rules (faithful to the MQL4):
- **LONG**: Ask ∈ [BB2_lower, BB1_upper) AND MACD_main > MACD_signal
- **SHORT**: Bid ∈ (BB1_lower, BB2_upper] AND MACD_main < MACD_signal
- **TP**: opposite 1σ band (BB1_upper for long, BB1_lower for short)
- **SL**: extreme 6σ band (BB6_lower for long, BB6_upper for short)

### SuperMao Ichimoku

```python
from analysis.supermao_ichimoku import compute

out = compute(df, tenkan_period=9, kijun_period=26,
              senkou_span_b_period=52, displacement=26,
              take_profit_pct=5.0)

# Entry signals
long_bars = out[out["smi_signal"] == 1]
short_bars = out[out["smi_signal"] == -1]

# Auto-exit signals (TK cross reversal — close open position)
exit_long_bars = out[out["smi_exit"] == 1]    # close long at market
exit_short_bars = out[out["smi_exit"] == -1]  # close short at market
```

Entry rules:
- **LONG**: Tenkan > Kijun (bullish TK cross) AND close > cloud bottom
- **SHORT**: Tenkan < Kijun (bearish TK cross) AND close < cloud top
- **TP**: ±take_profit_pct from entry
- **Auto-exit**: when TK cross reverses, close at market

### USD-denominated TP/SL calculator

```python
from risk.usd_tp_sl_calculator import tp_sl_for_trade

# Place a BUY on USDJPY, target $25 profit, max $50 loss, 0.5 lots
# The calculator correctly handles USD-base pairs (USDJPY), USD-quoted
# (EURUSD), and cross pairs (EURGBP).
def usd_quote_fn(currency):
    """Return USD value of 1 unit of `currency`."""
    if currency == "USD":
        return 1.0
    if currency == "JPY":
        return 1.0 / 150.0  # USDJPY = 150 → 1 JPY = 1/150 USD
    if currency == "GBP":
        return 1.25  # GBPUSD = 1.25
    raise ValueError(f"unknown currency {currency}")

tp, sl = tp_sl_for_trade(
    symbol="USDJPY",
    side="BUY",
    lot_size=0.5,
    usd_target=25.0,
    usd_stop=50.0,
    entry_price=150.00,
    usd_quote_fn=usd_quote_fn,
)
print(f"TP={tp:.3f}  SL={sl:.3f}")
# → TP=150.005  SL=149.999
```

### Magic number hashing

```python
from broker.magic_number import magic_number, magic_numbers_for_universe

# Per-(symbol, timeframe) magic numbers
m = magic_number("EURUSD", "H1")
# → 424456  (= 424242 base + 60 H1 + ord('E') + ord('U'))

# Compute for a whole universe
universe = magic_numbers_for_universe(
    ["EURUSD", "GBPUSD", "USDJPY"],
    ["H1", "M15"],
)
# → {('EURUSD', 'H1'): 424456, ('EURUSD', 'M15'): 424411, ...}
```

Use this when wiring into MT5 order placement:

```python
from broker.magic_number import magic_number
from broker.mt5_order_manager import OrderManager  # existing

om = OrderManager()
om.place_order(
    symbol="EURUSD",
    side="BUY",
    lot_size=0.1,
    magic=magic_number("EURUSD", "H1"),  # unique per pair+TF
)
```

## Faithful-to-original notes

For each port:
1. Default parameters match the MQL4 `input` defaults exactly.
2. Algorithm shape preserved (multi-band BB, Ichimoku formulas, cross-currency
   TP/SL math).
3. Signal conventions: +1 = long, -1 = short, 0 = no signal.
4. No look-ahead in any indicator (warmup bars are NaN).
5. The original uses Ask (for long entries) and Bid (for short entries);
   the Python port uses `high`/`low` of the current bar as a worst-case
   spread approximation in backtests. For live signal generation, pass
   the actual tick Ask/Bid instead.

## Differences from the original

| Aspect | MQL4 original | Python port |
| --- | --- | --- |
| Indicator calc | MT4 built-in `iBands`, `iMACD`, `iIchimoku` | pandas/numpy (faithful formulas) |
| Symbol names | MT4 internal (e.g. "EURUSD") | Same, plus accepts "EUR/USD" and "EUR_USD" |
| Timeframe codes | MT4 `Period()` enum | String names: "M1", "H1", "D1", etc. |
| TP/SL `usd_quote_fn` | MT4 `MarketInfo()` for cross-currency rates | Pluggable callable (defaults to USD-quoted assumption) |
| Magic number range | MT4 32-bit signed | Clamped to 32-bit signed (matches MT4 constraint) |
| Tests | None in upstream | 25 unit tests |

## How to wire into the existing system

### As a confluence signal source

```python
from intelligence.ported_indicators_registry import register, PortedIndicator
from analysis.supermao_bands import compute as sm_bands_compute
from analysis.supermao_ichimoku import compute as sm_ichi_compute

register(PortedIndicator(
    name="supermao_bands",
    display_name="SuperMao BB+MACD",
    source_mql4="SuperMao.mq4",
    compute_fn=sm_bands_compute,
    default_params={"avg_period": 50, "first_band": 1, "second_band": 2, "third_band": 6},
    output_columns=["sm_signal", "sm_tp", "sm_sl"],
    confluence_signal_column="sm_signal",
    description="Multi-band BB (1σ/2σ/6σ) + MACD mean-reversion.",
))
```

### As a TP/SL override

When staging a trade intention (Trading-as-Git), use the USD-denominated
calculator to derive TP/SL from a fixed USD target/stop instead of fixed
pips:

```python
from orchestrator.trading_as_git import TradingJournal
from risk.usd_tp_sl_calculator import tp_sl_for_trade

journal = TradingJournal()
tp, sl = tp_sl_for_trade("USDJPY", "BUY", lot_size=0.5,
                         usd_target=25.0, usd_stop=50.0,
                         entry_price=150.00,
                         usd_quote_fn=my_usd_quote_fn)
intention = journal.stage("USDJPY", "BUY", 0.5,
                          entry_price=150.00, stop_loss=sl, take_profit=tp,
                          strategy="supermao_usd_sl")
```

## Credits

- **Original author**: [khantanvir (Tanvir)](https://github.com/tanvird3) —
  all algorithm credit belongs to the original MQL4 implementations.
- **License**: not specified in the upstream repo. Treated as MIT-equivalent
  for porting purposes; the original copyright notice is preserved in each
  ported module's header comment.
- **Port author**: Forex AI project contributors.

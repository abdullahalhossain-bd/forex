# Compressed Quote Storage (xquotes_history port)

> Python port of [NewYaroslav/xquotes_history](https://github.com/NewYaroslav/xquotes_history)
> — a C++ header-only library for storing forex quotes in a compressed binary
> format. The original achieves 12-43× compression vs CSV.

## Why

The original C++ library compresses 20+ currency pairs with deep history from
**10.9 GB (CSV) → 932 MB (compressed binary)** — a 12× reduction. This Python
port implements the same architecture:

- **Day-partitioned binary format**: each trading day = 1,440 minutes = 1 block
- **Integer price encoding**: `price × 100000` → `uint32` (5-digit precision)
- **zstd compression**: optional, gives ~8-10× compression
- **O(1) timestamp lookup**: any bar by Unix timestamp → direct file offset
- **Multi-symbol support**: manage multiple pairs in one storage directory

## Module layout

```
data/compressed_storage.py    CompressedQuoteStorage + MultiSymbolStorage
```

## Quick start

```python
from data.compressed_storage import (
    CompressedQuoteStorage, MultiSymbolStorage,
    PRICE_OHLC, USE_COMPRESSION,
)

# ── Single symbol ──
storage = CompressedQuoteStorage("EURUSD.qhs4", PRICE_OHLC, USE_COMPRESSION)

# Write one day of M1 candles
storage.write_day(day_timestamp, candles_df)

# Read a single candle by timestamp (O(1) lookup)
candle = storage.get_candle(timestamp)
# → {"open": 1.08500, "high": 1.08530, "low": 1.08480, "close": 1.08510, "timestamp": ...}

# Read all candles for a day
day_df = storage.get_day(day_timestamp)

# ── Multi-symbol ──
multi = MultiSymbolStorage("storage_dir/", PRICE_OHLC, USE_COMPRESSION)
multi.write_day("EURUSD", day_ts, eurusd_df)
multi.write_day("GBPUSD", day_ts, gbpusd_df)

c1 = multi.get_candle("EURUSD", timestamp)
c2 = multi.get_candle("GBPUSD", timestamp)
```

## File format

```
[4 bytes]     offset to header
[N blocks]    day blocks (1440 min × values_per_bar × 4 bytes each)
[header]      num_days, day_keys[], block_sizes[], block_offsets[]
```

- **Day key** = days since Unix epoch (Jan 1, 1970)
- **Zero price** = missing data (no bar at that minute)
- **Price encoding**: `uint32_t(price × 100000)` — supports 4- and 5-digit quotes

## Price modes

| Mode | Values per bar | Block size | Extension |
| --- | --- | --- | --- |
| `PRICE_CLOSE` | 1 (close only) | 5,760 bytes | `.qhs` |
| `PRICE_OHLC` | 4 (open, high, low, close) | 23,040 bytes | `.qhs4` |
| `PRICE_OHLCV` | 5 (OHLC + volume) | 28,800 bytes | `.qhs5` |

## Compression

The C++ original uses zstd **dictionaries** (per-symbol trained dictionaries)
for maximum compression. This Python port uses zstd directly (without
dictionaries) which still gives ~8-10× compression. For dictionary-based
compression, train a zstd dictionary:

```bash
# Train a dictionary on your binary day files
zstd --train day_*.bin -o forex_dictionary

# Compress with the dictionary
zstd -D forex_dictionary EURUSD.qhs4
```

## Comparison with existing parquet storage

| Aspect | Parquet (existing) | Compressed binary (this port) |
| --- | --- | --- |
| Compression | Snappy/ZSTD (built-in) | ZSTD (explicit) |
| Random access by timestamp | Requires row scan or index | O(1) — direct file offset |
| Multi-symbol | One file per symbol | One file per symbol (same) |
| Day partitioning | No (single file) | Yes (day-keyed blocks) |
| Python dependency | pyarrow/fastparquet | zstandard (lighter) |
| Best for | Analytical queries | Tick-level backtesting |

## Tests

`tests/test_xquotes_ports.py` — **17 tests**:
- 2 price conversion tests (round-trip, zero=missing)
- 2 timestamp helper tests (day key, minute-of-day)
- 7 storage tests (write+read single candle, full day, missing day, num days, min/max, file size, no-compression)
- 3 multi-symbol tests (write+read, get symbols, min/max across symbols)
- 3 constants tests (price modes, compression modes, C++ match)

All passing.

## Credits

- **Original author**: [NewYaroslav (Elektro Yar)](https://github.com/NewYaroslav) — MIT license.
- **Source**: C++ header-only library (`include/xquotes_*.hpp`).
- **Port author**: Forex AI project contributors.

# Swing highs and swing lows

Implemented in [src/smc/features/swings.py](../src/smc/features/swings.py). This is the only
feature in Phase 2. BOS, CHoCH, liquidity sweeps, FVG and order blocks are not implemented.

## Definition

Let `L = left_bars` and `R = right_bars`, and let `i` be a candle on one timeframe.

Candle `i` is **evaluated** only if all `L + R + 1` candles from `i-L` to `i+R` exist, are
closed, and are consecutive on the timeframe grid (each opens exactly one timeframe after the
previous one).

An evaluated candle `i` is a **swing high** when

```
high[i] >  high[j]   for every j in i-L .. i-1     (strictly above every left candle)
high[i] >= high[j]   for every j in i+1 .. i+R     (not below any right candle)
```

and a **swing low** when

```
low[i]  <  low[j]    for every j in i-L .. i-1
low[i]  <= low[j]    for every j in i+1 .. i+R
```

Only `high` and `low` are used. A candle can be both a swing high and a swing low.

### Equal highs and equal lows

The comparison is strict on the left and non-strict on the right. This settles ties without
any randomness:

- Two equal highs within `L` candles of each other: the **earlier** one is the swing, the
  later one is not (it is not strictly above its left window).
- Two equal highs more than `L` candles apart: both can be swings.
- A completely flat stretch produces no swings.

## When a swing becomes available

| Field | Value |
|---|---|
| `formation_time` | open time of candle `i`, the candle that made the extreme |
| `confirmation_time` | close time of candle `i+R` = `open_time[i+R] + timeframe` = `formation_time + (R+1) x timeframe` |
| `timestamp` | equal to `confirmation_time` |

**A swing does not exist before `confirmation_time`.** Any decision made at time `t` may only
use swings with `confirmation_time <= t`. With the default `R = 3`:

| Timeframe | Delay from the formation candle's open to confirmation |
|---|---|
| 5m | 20 minutes |
| 15m | 1 hour |
| 1h | 4 hours |
| 4h | 16 hours |

The same rule applies across timeframes: a 4h swing may be used on the 5m chart only from 5m
candles that open at or after the 4h swing's `confirmation_time`.

Use `read_swings(..., as_of_ms=t)` to get exactly the swings known at instant `t`.

## How look-ahead is prevented

1. **Fixed window.** Detection reads candles `i-L .. i+R` and nothing later.
2. **Backward-only strength.** `strength` looks only at candles before `i`.
3. **Closed candles only.** The candle store holds closed candles only; `detect_swings` also
   accepts `as_of_ms` and ignores any candle not closed by then.
4. **Final once emitted.** Later candles never change, move or remove an emitted swing. Swings
   are never "repainted".

These are tested, not just stated. For every prefix of a candle series, the engine's output on
that prefix must equal the full-history output cut at the prefix's last close; and replacing
all later candles with extreme prices must leave earlier swings unchanged.

## Output columns

| Column | Type | Meaning |
|---|---|---|
| `timestamp` | UTC datetime | when the swing became known (= `confirmation_time`) |
| `formation_time` | UTC datetime | open time of the swing candle |
| `confirmation_time` | UTC datetime | close time of the confirming candle |
| `timeframe` | string | `5m`, `15m`, `1h` or `4h` |
| `type` | string | `HIGH` or `LOW` |
| `price` | float | the swing candle's high (HIGH) or low (LOW) |
| `strength` | int | see below |
| `left_bars`, `right_bars` | int | the window used |
| `confirmed` | bool | always `True`; unconfirmed candidates are never emitted |

Rows are ordered by `confirmation_time`, then `formation_time`, then `HIGH` before `LOW`.

### Strength

`strength` is the number of consecutive candles immediately before the swing candle whose high
is strictly below the swing high (for a low: whose low is strictly above the swing low). It
looks backwards only, stops at a gap or the start of the data, and is capped at
`max_strength_lookback` (default 200). It is always at least `left_bars`. A strength equal to
the cap means "at least that many".

## Missing and bad data

Nothing is filled or interpolated. A candle is treated as missing when it is absent, off the
timeframe grid, still open, has a non-finite high or low, appears twice with different values,
or is a derived candle built from fewer 1m candles than it should contain (`base_count` below
the full count). Exact duplicate rows are collapsed to one.

Any candle whose window touches a missing candle, the start of the data or the end of the data
is not evaluated, so no swing is reported there. After a gap, the first possible swing is `L`
candles later. The counts are returned in `SwingDiagnostics` and printed by the CLI.

## Determinism

The output depends only on the candles and the settings. There is no randomness, no clock
access and no dependence on input row order. Running twice gives identical rows.

## Settings

[config/settings.yaml](../config/settings.yaml):

```yaml
features:
  swings:
    left_bars: 3
    right_bars: 3
    max_strength_lookback: 200
    overrides: {}          # e.g. {4h: {left_bars: 5, right_bars: 5}}
```

## Command

```powershell
smc features swings                                   # all four timeframes, full history
smc features swings --timeframe 4h --timeframe 1h     # selected timeframes
smc features swings -t 15m --start 2024-01-01 --end 2024-03-31
smc features swings -t 5m --left 5 --right 5 --dry-run
```

`--start` / `--end` (UTC, end inclusive) select swings by the candle that confirmed them. A
ranged run gives exactly the rows a full run would give for that range. The stored file reflects
the last run, so a ranged run replaces the file with that range only; use `--dry-run` to look
at a range without overwriting.

## Storage

```
data/features/swings/symbol=BTCUSDT/timeframe=<tf>/swings.parquet
```

One file per timeframe, separate from `data/candles/`, which is only read. The file's metadata
records the definition version, window, range, row count and diagnostics.

```python
from smc.config import load_settings
from smc.features.swings import read_swings

settings = load_settings()
swings = read_swings(settings.paths.features_dir, settings.symbol, "1h")
```

## Limitations

- These are fixed-window pivots, not a market-structure model. They do not alternate
  high/low, and they do not label HH/HL/LH/LL or trend.
- Results depend on `left_bars` / `right_bars`. Larger windows give fewer, more significant
  swings and a longer confirmation delay.
- Stored swings are not updated automatically when new candles arrive; re-run the command
  after `smc data update`. Existing rows will not change, new ones are appended.
- Changing the window or the definition makes old files incomparable; the metadata records
  which settings produced a file.

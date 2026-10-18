# Fair value gaps (FVG)

Implemented in [src/smc/features/fvg.py](../src/smc/features/fvg.py). The engine uses candle data
only. It does not read swings, structure or liquidity, and none of them reads it; later phases
can join them by timestamp. Order blocks, premium/discount and trade setups are not implemented.

The engine runs on one timeframe at a time (5m, 15m, 1h, 4h). Timeframes are never mixed.

An FVG here is a feature, not a signal. "Bullish" and "bearish" describe which way price moved
when the gap was left. They are not a trading bias.

## Definition

Take three consecutive, trusted, closed candles `a = i-2`, `b = i-1`, `c = i`.

```
bullish FVG:  high[a] < low[c]     lower = high[a]   upper = low[c]
bearish FVG:  low[a]  > high[c]    lower = high[c]   upper = low[a]
```

```
bullish                                  bearish

            | c                          a |
            |  low[c]  = upper   ----      |  low[a]  = upper   ----
        | b                gap                  | b               gap
  a |   |      high[a] = lower   ----           |   | c high[c] = lower ----
    |                                               |
```

- **Wicks define the gap.** Highs and lows are compared; candle bodies are not used.
- **Strict inequality.** `high[a] == low[c]` is a zero-size gap and is not an FVG.
- **No middle-candle filter.** The middle candle's direction and size are not checked.
- **One per triple.** Three candles cannot satisfy both conditions at once.
- **Near edge and far edge.** The near edge is the boundary price returns to first (`upper` for
  bullish, `lower` for bearish). The far edge is the other boundary.

### Size

```
gap_size     = upper - lower                     (always > 0)
gap_size_bps = gap_size / close[c] * 10000       (basis points of the third candle's close)
```

`gap_size_bps` is the size relative to price. No ATR or other indicator is used.

`min_gap_bps` in [config/settings.yaml](../config/settings.yaml) drops FVGs smaller than the
given size at creation. The default is 0, which records every gap; filter afterwards with
`gap_size_bps` instead.

## Creation timing

An FVG is known at the **close of candle `c`**:

```
creation_time = open_time[c] + timeframe
```

It cannot exist earlier, because `low[c]` (or `high[c]`) is not final until `c` closes. The
creating candle never interacts with its own FVG: by definition its low (or high) is the near
edge. The first candle that can touch the FVG is `c+1`.

## Fill rules

Only wicks matter: a fill is about which prices traded. The candle's close does not decide
whether price entered the gap.

| Bullish FVG, candle with low `L` | Bearish FVG, candle with high `H` | Result |
|---|---|---|
| `L >= upper` | `H <= lower` | no interaction |
| `lower < L < upper` | `lower < H < upper` | partial fill |
| `L <= lower` | `H >= upper` | full fill |

```
penetration (bullish) = upper - lowest low since creation
penetration (bearish) = highest high since creation - lower
max_penetration       = penetration, limited to the range 0 .. gap_size
fill_percentage       = max_penetration / gap_size * 100
```

- **First touch** is the first candle that trades inside the gap (`L < upper`, or
  `H > lower`). `first_touch_time` is that candle's close.
- **Partial fills only deepen.** A later candle changes the FVG only if it goes deeper than
  every candle before it. `fill_percentage` never decreases.
- **Full fill** happens the moment the far edge trades. The FVG becomes `FILLED` and is not
  tracked any further.
- **`filled_by_close`** is true when the candle that completed the fill also **closed** beyond
  the far edge (`close < lower` for bullish, `close > upper` for bearish). It distinguishes a
  wick through the gap from a close through it. A close exactly at the far edge is not beyond.

## Equality

| Case | Rule |
|---|---|
| `high[a] == low[c]` (or `low[a] == high[c]`) | not an FVG |
| candle touches the near edge exactly (`L == upper` / `H == lower`) | not an interaction; nothing changes; not a first touch |
| candle reaches the far edge exactly (`L == lower` / `H == upper`) | full fill, exactly 100% |
| close exactly at the far edge on the fill candle | `filled_by_close` is false |

## Lifecycle

```
              first candle that trades inside the gap
   ACTIVE ---------------------------------------------> PARTIALLY_FILLED
     |                                                        |
     |   a candle reaches the far edge                        |  a candle reaches the far edge
     +-----------------------> FILLED <-----------------------+
     |                                                        |
     +--------------- missing candle: INVALIDATED (GAP) ------+
```

| Status | Meaning |
|---|---|
| `ACTIVE` | created and never traded into |
| `PARTIALLY_FILLED` | traded into, far edge not reached |
| `FILLED` | far edge reached. Terminal. |
| `INVALIDATED` | ended by a data gap. Terminal. `end_reason = GAP` |

- Creation produces `ACTIVE`.
- A filled FVG never becomes active again, and an invalidated one never returns.
- There is no expiry by age.
- There is no price-based invalidation. Any close beyond the far edge means the far edge has
  already traded, so that FVG is `FILLED`; `filled_by_close` records the close.

## Overlapping and nested FVGs

Every FVG is independent and is never merged. FVGs created on consecutive candles, overlapping
or nested zones, zones with identical boundaries, and bullish and bearish zones that overlap
each get their own `fvg_id` and their own lifecycle. One candle can change any number of them;
each is updated on its own.

## Same-candle ordering

At the close of candle `c`, in this fixed order:

1. **Gap.** If `c` does not open exactly one timeframe after the previous candle, every open
   FVG is invalidated, in creation order.
2. **Update** the FVGs created at earlier closes, in creation order (`fvg_id` ascending). Each
   yields at most one event: `PARTIAL_FILL` or `FULL_FILL`.
3. **Create.** If the three candles ending at `c` form an FVG, it is created. It is not tested
   against `c`.

So a candle can fill an old FVG and create a new one; the fill is logged first.

## Gaps and bad data

Nothing is filled or bridged. A candle is untrusted, and treated as missing, when it is absent,
off the timeframe grid, still open, has a non-finite high, low or close, appears twice with
different values, or is a derived candle built from fewer 1m candles than it should contain.

- **Pattern.** The three candles must be consecutive and trusted. A triple that spans a hole is
  not evaluated.
- **Lifecycle.** At the first candle after a hole, every `ACTIVE` or `PARTIALLY_FILLED` FVG
  becomes `INVALIDATED` with `end_reason = GAP` and `end_time` equal to that candle's close.
  Price may have filled it unseen. The first FVG after a hole needs three new candles.

## Output

Two files per timeframe.

### fvg.parquet: one row per FVG

| Column | Meaning |
|---|---|
| `fvg_id` | id, counting up in creation order; the join key to the event log |
| `timestamp`, `creation_time` | when the FVG became known (equal): the third candle's close |
| `timeframe` | `5m`, `15m`, `1h` or `4h` |
| `direction` | `BULLISH` or `BEARISH` |
| `lower_price`, `upper_price` | the zone |
| `gap_size`, `gap_size_bps` | size in price and in basis points |
| `source_candle_1_time`, `_2_time`, `_3_time` | open times of the three candles |
| `status` | `ACTIVE`, `PARTIALLY_FILLED`, `FILLED` or `INVALIDATED` |
| `first_touch_time` | close of the first candle inside the gap; empty if untouched |
| `bars_to_first_touch` | candles from the third candle to the first touch (1 = the next candle) |
| `full_fill_time` | close of the candle that reached the far edge; empty if not filled |
| `bars_to_full_fill` | candles from the third candle to the full fill |
| `filled_by_close` | see above; false unless `FILLED` |
| `max_penetration`, `fill_percentage` | deepest fill so far |
| `end_time`, `end_reason` | set when `FILLED` (`FILLED`) or `INVALIDATED` (`GAP`) |

The lifecycle columns describe the state at the end of the stored history. To see the state at
an earlier time, use the as-of reader below.

### events.parquet: append-only log

One row per state change: `timestamp`, `fvg_id`, `timeframe`, `direction`, `event`,
`extreme_price`, `max_penetration`, `fill_percentage`.

| `event` | Written when | `extreme_price` |
|---|---|---|
| `CREATED` | the FVG becomes known | empty |
| `PARTIAL_FILL` | a candle goes deeper than any before it, short of the far edge | that candle's low (bullish) or high (bearish) |
| `FULL_FILL` | a candle reaches the far edge | that candle's low or high |
| `INVALIDATED` | a data gap ends the FVG | empty |

`max_penetration` and `fill_percentage` are the values after the event. A candle that touches
an FVG without going deeper writes nothing. Every `timestamp` is the close of the candle that
caused the event. All times are UTC.

## As-of reconstruction

```python
from smc.config import load_settings
from smc.features.fvg import read_fvg, read_fvg_events

settings = load_settings()
now = read_fvg(settings.paths.features_dir, settings.symbol, "1h")
then = read_fvg(settings.paths.features_dir, settings.symbol, "1h", as_of_ms=t)
```

`read_fvg(..., as_of_ms=t)` rebuilds the table exactly as it was known at `t`: FVGs created
after `t` are removed, and status, first touch, full fill, penetration, fill percentage and end
are derived only from events with `timestamp <= t`. `fvg_as_of(fvg, events, t)` does the same
for tables already in memory. This is what historical datasets should use; the plain table
contains each FVG's latest state.

## No look-ahead

1. **Closed, trusted candles only**; `as_of_ms` additionally drops any candle not closed by a
   given instant.
2. **An FVG exists only from its third candle's close.** Whether it exists is decided by those
   three candles alone, so a later candle can never create, remove or reshape it.
3. **One pass, forward in time.** Each candle updates only FVGs created at earlier closes.
4. **The event log is append-only.** Later candles add events; they never change earlier ones.
5. **Lifecycle fields change over time**, as they must, but the state at any earlier instant
   is reproducible from the log.

Tests cover this: for every prefix of a candle series, the event log equals the full-history
log cut at that prefix and the table equals the as-of reconstruction; replacing all later
candles with extreme prices leaves the earlier log and as-of table unchanged; no FVG appears
before its third candle has closed; and no FVG is ever touched by its own creating candle. An
independent plain-loop reference model, which scans every open FVG at every candle, reproduces
the engine's output on random data, across gaps and on the hand-designed cases.

## Command

```powershell
smc features fvg                                # all four timeframes, full history
smc features fvg --timeframe 4h --timeframe 1h  # selected timeframes
smc features fvg -t 15m --start 2024-01-01 --end 2024-03-31
smc features fvg -t 5m --dry-run
```

`--start` / `--end` (UTC, end inclusive) select FVGs by their third candle and events by their
candle. An FVG can stay open for years, so the engine always runs from the first stored candle
and then cuts the output to the range; a ranged run equals the full run cut to that range (its
log can include fills of FVGs created before the range). The stored files reflect the last run;
use `--dry-run` to look at a range without overwriting.

## Storage

```
data/features/fvg/symbol=BTCUSDT/timeframe=<tf>/fvg.parquet
data/features/fvg/symbol=BTCUSDT/timeframe=<tf>/events.parquet
```

Only `data/candles/` is read. No other store is read or written.

## Limitations

- **FVGs are very common and almost all fill.** About one candle in five creates one, most are
  touched within two candles, and well over 99% are eventually filled. On 5m, about 15% are
  smaller than 1 basis point. Nothing is filtered by default; `gap_size_bps` is there for that.
- **One definition.** Body-based gaps, inversion FVGs and the 50% (consequent encroachment)
  level are not modelled. The 50% level can be derived from the boundaries.
- **A close through the far edge after a wick fill is not tracked.** `filled_by_close` looks
  only at the candle that completed the fill.
- **Fills are measured from candle highs and lows.** Which price traded first inside a candle
  is not known at this timeframe.
- **A data gap discards every open FVG.**
- **Timeframes are independent.** A 4h FVG is not visible to the 5m run.
- **Not updated automatically.** Re-run the command after `smc data update`.

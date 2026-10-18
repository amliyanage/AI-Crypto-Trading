# Market structure: BOS, CHoCH and internal breaks

Implemented in [src/smc/features/structure.py](../src/smc/features/structure.py). It builds on
the swing engine described in [swings.md](swings.md), which is unchanged. Liquidity sweeps, FVG,
order blocks, premium/discount and trade setups are not implemented.

This is the locked specification (definition version 2, the protected-structure model). The
engine runs on one timeframe at a time (5m, 15m, 1h, 4h). Timeframes are never mixed.

## Inputs

- The closed candles of one timeframe from the candle store: `close` for breaks, `high` and
  `low` for protected levels.
- The confirmed swings of the same timeframe, detected from those same candles by the Phase 2
  engine. The structure engine recomputes them from the candles it is given rather than reading
  the stored swing file, so swings and structure can never be out of step. (Tests check that
  the swings it uses are exactly the stored ones.)

## State

| Name | Meaning |
|---|---|
| `trend` | `NONE`, `BULLISH` or `BEARISH`. Starts as `NONE`. |
| `ref_high` | the most recently confirmed swing high, plus a flag: used or not |
| `ref_low` | the most recently confirmed swing low, plus a flag: used or not |
| `protected` | while a trend exists: the protected low (bullish) or protected high (bearish) |

Every newly confirmed swing high replaces `ref_high`, whether it is higher or lower than the
old one and whether or not the old one was used. The same holds for lows. A swing is "used" the
first time a candle closes beyond it.

## Event types

| Type | Meaning |
|---|---|
| `BOS` | a close beyond the latest confirmed swing, in the direction of the trend (or with no trend yet) |
| `CHOCH` | a close beyond the protected level, against the trend. The trend reverses. |
| `INTERNAL_BREAK` | a close beyond the latest confirmed swing, against the trend, while the protected level holds. Nothing else changes. |

## Rules

At the close of every candle `c`, at time `T = open_time[c] + timeframe`, in this order:

1. **Gap.** If `c` does not open exactly one timeframe after the previous candle, reset
   everything: `trend = NONE`, no references, no protected level, nothing remembered as used.
2. **Bullish side.**
   - *swing break:* `ref_high` exists, is unused, and `close[c] > ref_high.price`
   - *protected break:* `trend` is `BEARISH` and `close[c] > protected_high.price`

   | Condition | Event | Effect |
   |---|---|---|
   | protected break (with or without a swing break) | bullish `CHOCH` | trend becomes `BULLISH`, new protected low |
   | swing break only, trend `BEARISH` | bullish `INTERNAL_BREAK` | none |
   | swing break, trend `NONE` or `BULLISH` | bullish `BOS` | trend becomes `BULLISH`, new protected low |

   Whenever there is a swing break, `ref_high` is marked used.
3. **Bearish side.** The mirror image, with `ref_low`, `protected_low`, `<` and `BULLISH`.
4. **Swing update.** Every swing with `confirmation_time <= T` becomes the new reference of
   its kind, unused. It is used from the next candle on.

### BOS

- **Bullish BOS:** `close > ` latest unused confirmed swing high, while the trend is `BULLISH`
  or `NONE`.
- **Bearish BOS:** `close < ` latest unused confirmed swing low, while the trend is `BEARISH`
  or `NONE`.

### Protected level

A BOS or CHoCH at candle `c` breaks a level that was formed at some earlier candle `x` (the
swing candle, or the candle of the protected level). The new protected level is then:

- after a **bullish** BOS or CHoCH: the **lowest candle low** among the candles after `x` up to
  and including `c`
- after a **bearish** BOS or CHoCH: the **highest candle high** among the same candles

It is the extreme of the pullback that came before the break. Candle `x` itself and everything
before it are excluded; candle `c` is included, so the window is never empty. If several candles
share the extreme, the level's time is the latest of them. The level is known at `T`, the close
of candle `c`, and never moves afterwards: later candles cannot change it, only a new BOS or
CHoCH replaces it. It need not be a confirmed swing.

```
bullish BOS at candle 5: close 107 > swing high 105 (candle 1)

candle     0     1     2     3     4     5
close    100   104   102   101   103   107
low       99   103   101   100   102   106
               ^swing high 105         ^BOS
                     |<--- window --->|       lowest low = 100 (candle 3) = protected low
```

### CHoCH

- **Bullish CHoCH:** the trend is `BEARISH` and a candle closes strictly above the protected
  high.
- **Bearish CHoCH:** the trend is `BULLISH` and a candle closes strictly below the protected
  low.

A protected level is broken once: the CHoCH reverses the trend and replaces it with a new
protected level on the other side, by the rule above. From then on, closes beyond the latest
swing in the new direction are BOS events.

### Internal break

When the trend is `BULLISH` and a candle closes below the latest confirmed swing low, but not
below the protected low, the event is a bearish `INTERNAL_BREAK`. The mirror image applies in a
bearish trend. An internal break changes neither the trend nor the protected level. It can only
occur while a trend exists.

```
protected low 100 ------------------------------------------------------------
                                  swing low 107
                                 /
close   107   110   108   109   106   105    99
        BOS               ^     ^            ^
        up                |     INTERNAL     CHoCH down (close < 100)
                          |     (close < 107, still above 100)
                          swing low 107 confirmed
```

### State machine

```
                           +--------------------+
                           |        NONE        |  start, and after every gap
                           +--------------------+
            close > ref_high |                | close < ref_low
                   BOS up    v                v    BOS down
  close > ref_high  +---------------+   +---------------+  close < ref_low
  BOS up, moves --> |    BULLISH    |   |    BEARISH    | <-- BOS down, moves
  protected low     | protected low |   | protected high|     protected high
                    +---------------+   +---------------+
  close < ref_low,     |         ^         |         ^     close > ref_high,
  protected holds:     |         |         |         |     protected holds:
  INTERNAL_BREAK       |         +---------+---------+     INTERNAL_BREAK
  (stay BULLISH)       |   close > protected high: CHoCH up  (stay BEARISH)
                       |                   ^
                       +-------------------+
                         close < protected low: CHoCH down
```

## Event priority

One close can satisfy more than one condition. The order is fixed:

1. **Within one side, the protected level outranks the swing.** If the same close is beyond
   both the latest swing and the protected level, exactly one event is emitted, a `CHOCH`. The
   swing is marked used without an event of its own. It can therefore never produce a later
   `INTERNAL_BREAK`, nor a BOS in the new trend from a level price has already closed beyond.
   This is common: the protected level is often the same price as a swing.
2. **A protected break without a swing break** is a `CHOCH` and leaves the swing unused. If
   price later closes beyond that swing, it is a BOS in the new trend.
3. **The bullish side is evaluated before the bearish side**, and the bearish side then sees
   the updated state. Within one unbroken stretch of candles a single close can never produce
   an event on both sides; the order is fixed for completeness.
4. **Swings confirmed by this close are applied last.** The candle is tested against the
   references that were in force while it traded.

So each candle emits at most one event per direction.

## Break confirmation: wick vs close

Only the candle **close** is compared with a swing or a protected level. A candle whose low goes
below the protected low but which closes at or above it does nothing.

```
protected low 100 --------------------------------
                    |                       _
                    |  wick to 97          | |
                   _|_ close 100.5         |_| close 99.9
               no event                  bearish CHoCH
```

## Equality

All comparisons are strict. `close == level` is **not** a break, for swings and for protected
levels, in either direction.

## Repeated tests and duplicate breaks

- A swing can be used once. The first candle that closes beyond it produces at most one event
  (`BOS` or `INTERNAL_BREAK`, or none if absorbed by a `CHOCH`); later closes beyond it produce
  nothing.
- A protected level is broken once, by the `CHOCH` that replaces it.
- Wicks through a level, however many, produce nothing.

## Equal highs and equal lows

- Equal swing highs within `left_bars` of each other: the swing engine reports only the
  earliest, so there is one reference and at most one break.
- Equal swing highs further apart: the later one replaces the earlier as reference, so there is
  still at most one break, pointing at the later one.
- Equal candle lows inside a pullback window: the protected level has that price, and its time
  is the latest candle at that price.

## Relationship to swing confirmation

A swing has no effect before its `confirmation_time`. A swing confirmed by the close of candle
`c` becomes a reference for candle `c+1` onward, so for every event:

```
time the broken level became known <= break_time (open of the break candle) < timestamp
```

For a swing, "became known" is its `confirmation_time`. For a protected level it is the close of
the BOS or CHoCH candle that created it.

## Gaps and bad data

Nothing is filled or bridged. A candle is treated as missing when it is absent, off the
timeframe grid, still open, has a non-finite high, low or close, appears twice with different
values, or is a derived candle built from fewer 1m candles than it should contain.

At the first candle after missing data the state is reset completely: trend, references,
protected level and used flags. A level from before the hole cannot be broken after it, and a
pullback window never reaches back across it. The first break afterwards is a BOS with
`prior_trend = NONE`. The number of resets is reported.

## No look-ahead

1. **Closed candles only.** The store holds only closed candles; `as_of_ms` additionally drops
   any candle not closed by a given instant.
2. **Confirmed swings only**, and only from the candle after their confirmation.
3. **Protected levels use candles up to the break candle only**, and are fixed from then on.
4. **One pass, forward in time.** Each candle is processed with only the state built from
   earlier candles. Nothing after `T` is read.
5. **Final once emitted.** Later candles never alter, move, remove or re-label an event. An
   `INTERNAL_BREAK` stays an `INTERNAL_BREAK` even if the protected level breaks later; that
   later break is a separate `CHOCH` with its own timestamp.

The event `timestamp` is the close of the break candle, the first instant the event could be
known. Any decision at time `t` may use events with `timestamp <= t`;
`read_structure(..., as_of_ms=t)` returns exactly those.

Tests cover each of these: every prefix of a candle series yields exactly the full-history
events cut at the prefix's last close; replacing all later candles with extreme prices leaves
known events unchanged; a protected level is identical whether or not later candles exist, and
ignores a later deeper wick; a hand-made swing with a late confirmation is not broken by earlier
closes; and an internal break is not re-labelled when the protected level later breaks.

## Example

Swing window 1/1 for brevity; each candle has high = close + 1 and low = close - 1.

```
candle   0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18
close  100 104 102 101 103 107 110 108 109 106 105  99 101  97  95  97  96  99 103
swing high  105                 111     110             102          98
swing low           100             107              98          94      95
event                   BOS             INT      CHoCH    BOS             INT CHoCH
                        up              down     down     down            up  up
```

| Break candle | Event | Why | Protected level afterwards |
|---|---|---|---|
| 5 | bullish BOS | close 107 > swing high 105; no trend yet | low 100 (candle 3) |
| 9 | bearish INTERNAL_BREAK | close 106 < swing low 107, but above 100 | low 100, unchanged |
| 11 | bearish CHoCH | close 99 < protected low 100 | high 111 (candle 6) |
| 13 | bearish BOS | close 97 < swing low 98; trend is bearish | high 102 (candle 12) |
| 17 | bullish INTERNAL_BREAK | close 99 > swing high 98, but below 102 | high 102, unchanged |
| 18 | bullish CHoCH | close 103 > protected high 102 | low 94 (candle 14) |

## Output columns

| Column | Meaning |
|---|---|
| `timestamp` | close time of the break candle: when the event became known |
| `break_time` | open time of the break candle |
| `confirmation_time` | equal to `timestamp` |
| `timeframe` | `5m`, `15m`, `1h` or `4h` |
| `type` | `BOS`, `CHOCH` or `INTERNAL_BREAK` |
| `direction` | `BULLISH` or `BEARISH` |
| `prior_trend` | trend before the event: `NONE`, `BULLISH` or `BEARISH` |
| `broken_level` | `SWING` (BOS, INTERNAL_BREAK) or `PROTECTED` (CHOCH) |
| `broken_swing_time` | open time of the candle that formed the broken level |
| `broken_swing_confirmation_time` | when the broken level became known (see above) |
| `broken_swing_price` | price of the broken level |
| `break_price` | close of the break candle |
| `protected_time` | candle of the protected level in force after the event |
| `protected_price` | price of the protected level in force after the event |
| `distance` | absolute difference between `break_price` and `broken_swing_price` |
| `bars_since_swing` | candles from the broken level's candle to the break candle |
| `confirmed` | always `True`; an event exists only once its candle has closed |

For a CHoCH the `broken_swing_*` columns describe the protected level that was broken, which
need not be a swing. For a BOS or CHoCH, `protected_*` is the newly created level; for an
internal break it is the existing level, which held. All times are UTC. Rows are in time order.

## Command

```powershell
smc features structure                                # all four timeframes, full history
smc features structure --timeframe 4h --timeframe 1h  # selected timeframes
smc features structure -t 15m --start 2024-01-01 --end 2024-03-31
smc features structure -t 5m --dry-run
```

`--start` / `--end` (UTC, end inclusive) select events by their break candle. Structure depends
on everything before it, so the engine always runs from the first stored candle and then cuts
the events to the range; a ranged run equals the full run cut to that range. The stored file
reflects the last run; use `--dry-run` to look at a range without overwriting.

The swing window comes from `features.swings` in
[config/settings.yaml](../config/settings.yaml).

## Storage

```
data/features/structure/symbol=BTCUSDT/timeframe=<tf>/structure.parquet
```

One file per timeframe. `data/candles/` and `data/features/swings/` are only read. The file's
metadata records the definition versions, swing window, range, counts, final state and
diagnostics.

```python
from smc.config import load_settings
from smc.features.structure import read_structure

settings = load_settings()
events = read_structure(settings.paths.features_dir, settings.symbol, "1h")
```

## Limitations

- **BOS references are still 3/3 swings**, so structure is fine-grained and CHoCH remains fairly
  frequent. A wider swing window on the higher timeframes is the lever for that.
- **The protected level is a candle extreme, not necessarily a confirmed swing**, and can be
  the break candle itself when that candle makes the extreme.
- **The first break after the start or after a gap is a BOS**, because there is no trend to
  change. `prior_trend = NONE` identifies these.
- **A swing replaced before it was used is never reported as broken**, even if price closes
  beyond it later.
- **No significance filter.** A close 0.1 beyond a level counts the same as a close 500 beyond;
  `distance` is provided so later phases can filter.
- **Timeframes are independent.** There is no higher-timeframe bias or alignment yet.
- **Not updated automatically.** Re-run the command after `smc data update`; existing rows do
  not change, new ones are added.
- **Files written under definition version 1 are superseded.** Re-run the command to replace
  them; the version is recorded in each file's metadata.

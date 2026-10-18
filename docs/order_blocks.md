# Order blocks (OB)

Implemented in [src/smc/features/ob.py](../src/smc/features/ob.py). The engine uses candle data
only. It imports nothing from the swing, structure, liquidity or FVG engines and none of them
reads it; later phases can join them by timestamp. Premium/discount and trade setups are not
implemented.

The engine runs on one timeframe at a time (5m, 15m, 1h, 4h). Timeframes are never mixed.

An order block here is a feature, not a signal. "Bullish" and "bearish" describe which way price
moved away from the source candle. They are not a trading bias. The definition has no
parameters and no filters, so order blocks are frequent by design.

## Definition

Every trusted closed candle is one of:

| Kind | Condition |
|---|---|
| DOWN | `close < open` |
| UP | `close > open` |
| FLAT | `close == open` |

```
bullish OB:  source s is a DOWN candle
             trigger t > s is the first candle with  close[t] > high[s]
             and no candle in s+1 .. t is a DOWN candle

bearish OB:  source s is an UP candle
             trigger t > s is the first candle with  close[t] < low[s]
             and no candle in s+1 .. t is an UP candle
```

In words: an order block is the last opposing candle before an unbroken run that **closes**
beyond that candle's range.

```
bullish                                   bearish
                    | t                   high[s] --+-- upper
                    |  close[t] > high[s]           | s (UP)
  high[s] --+-- upper                               |
            | s (DOWN)                    low[s]  --+-- lower
            |                                           | t
  low[s]  --+-- lower                                   |  close[t] < low[s]
```

### Trigger

- **The close decides.** `close[t] > high[s]` for bullish, `close[t] < low[s]` for bearish.
- **Strict.** A close equal to the source high (or low) is not a trigger.
- **Wicks do not trigger.** A candle whose high passes the source high but closes at or below it
  does nothing.
- **Nothing else is required.** There is no minimum displacement, no body or range ratio, no
  comparison with earlier candles and no limit on how many candles the run may take. The size
  of the move is recorded instead:

  ```
  displacement     = close[t] - high[s]      (bullish)      low[s] - close[t]   (bearish)
  displacement_bps = displacement / close[t] * 10000
  bars_to_trigger  = t - s
  ```

### Source candle

The engine keeps one candidate per direction: the most recent DOWN candle (bullish) and the most
recent UP candle (bearish).

- **Nearest wins.** A newer DOWN candle replaces the bullish candidate. In "DOWN, DOWN, up
  move" the second DOWN candle is the source.
- **Replacement comes before triggering.** A DOWN candle can never be a bullish trigger, even
  if it closes above the candidate's high; it becomes the new candidate.
- **One OB per source.** Once a candidate triggers it is used up.
- **One source per OB.** Candles are never combined. `source_run_length` records how many
  consecutive opposing candles ended at the source.
- **No expiry.** A candidate lasts until a newer opposing candle replaces it or a data gap
  clears it.
- **FLAT candles** can be part of the run and can be the trigger. They are never a source.

### Zone

The zone is the whole source candle, wicks included:

```
lower = low[s]        upper = high[s]
zone_size     = upper - lower
zone_size_bps = zone_size / close[t] * 10000
```

`source_open` and `source_close` are stored as well, so the candle's body is available.

The **near edge** is the boundary price returns to first (`upper` for bullish, `lower` for
bearish). The **far edge** is the other one.

## Creation timing

```
source_candle_time  = open_time[s]
trigger_candle_time = open_time[t]
creation_time       = open_time[t] + timeframe        (the close of the trigger candle)
```

An OB does not exist before `creation_time`: until the trigger candle closes, nobody can know
that the source candle is an order block. The trigger candle never interacts with the OB it
creates, whatever its own high and low were. The first candle that can is `t+1`.

## Lifecycle

```
            first candle trading inside the zone
  ACTIVE ---------------------------------------> MITIGATED
     |                                                |
     |  close beyond the far edge                     |  close beyond the far edge
     +------------------> INVALIDATED <---------------+
     |                    (CLOSED_THROUGH)            |
     +------------- missing candle: INVALIDATED (GAP) +
```

| Status | Meaning |
|---|---|
| `ACTIVE` | created and never traded into |
| `MITIGATED` | price has traded inside the zone; depth is tracked up to 100% |
| `INVALIDATED` | ended, by a close through the far edge or by a data gap. Terminal. |

A mitigated OB never becomes active again. There is no expiry by age.

## Mitigation

Mitigation is about which prices traded, so it uses wicks: the candle's low for a bullish OB,
its high for a bearish one.

| Bullish OB, candle low `L` | Bearish OB, candle high `H` | Result |
|---|---|---|
| `L >= upper` | `H <= lower` | no interaction |
| `lower < L < upper` | `lower < H < upper` | mitigated, partly |
| `L <= lower` | `H >= upper` | mitigated, 100% |

```
max_penetration        = how far into the zone price has traded, limited to 0 .. zone_size
penetration_percentage = max_penetration / zone_size * 100
```

- Only the deepest penetration is tracked. A candle that touches the zone without going deeper
  than before changes nothing.
- **Reaching or passing the far edge is 100% penetration, and is not the end of the OB.** It
  stays `MITIGATED` until a candle closes beyond the far edge.

## Invalidation

```
bullish OB:  close < lower        bearish OB:  close > upper
```

- **Close-based and strict.** A wick beyond the far edge does not invalidate, and neither does
  a close exactly at it.
- A data gap also invalidates every open OB (reason `GAP`).

So a wick through and a close through are different things:

```
far edge 99 -------------------------------------------
                 |                    _
                 | low 97            | | close 98
                _|_ close 104        |_|
           100% penetration,      INVALIDATED
           still MITIGATED        (CLOSED_THROUGH)
```

## Equality

| Case | Rule |
|---|---|
| `close[t] == high[s]` (or `== low[s]`) | not a trigger |
| candle touches the near edge exactly | not an interaction |
| candle reaches the far edge exactly | 100% penetration, still `MITIGATED` |
| candle closes exactly at the far edge | not invalidated |

## Overlapping and nested order blocks

Every OB is independent and is never merged. OBs created close together, overlapping or nested
zones, identical zones, and bullish and bearish zones that overlap each keep their own `ob_id`
and lifecycle. One candle can change any number of them.

## Same-candle ordering

At the close of candle `c`, in this fixed order:

1. **Gap.** If `c` does not open exactly one timeframe after the previous candle, every open OB
   is invalidated (in creation order) and both candidates are cleared.
2. **Update** the OBs created at earlier closes, in creation order. Each gets at most one event:
   `INVALIDATED` if `c` closed through it, otherwise `MITIGATION` if `c` went deeper.
3. **Trigger.** If `c` is not DOWN, test the bullish candidate. If `c` is not UP, test the
   bearish candidate.
4. **Candidates.** If `c` is DOWN it becomes the bullish candidate; if UP, the bearish one.
5. **Create** the OB triggered in step 3.

So one candle can mitigate or invalidate older OBs, trigger a new OB, and then become the
candidate for the opposite direction. The new OB is logged after the updates.

## Gaps and bad data

Nothing is filled or bridged. A candle is untrusted, and treated as missing, when it is absent,
off the timeframe grid, still open, has a non-finite open, high, low or close, appears twice
with different values, or is a derived candle built from fewer 1m candles than it should
contain.

- **Pattern.** The source, the trigger and every candle between them must be consecutive and
  trusted. Both candidates are cleared at a hole, so no OB spans one.
- **Lifecycle.** At the first candle after a hole every open OB becomes `INVALIDATED` with
  `end_reason = GAP` and `end_time` equal to that candle's close. Price may have traded or
  closed through it unseen.

## Relationship to the other engines

| Engine | Relationship |
|---|---|
| Structure | None. An OB does not need a BOS or CHoCH. To study structure-confirmed OBs, join on `trigger_candle_time` and direction. |
| FVG | None. An OB does not need an FVG. To find OBs whose move left an FVG, join the FVG's candles against `source_candle_time` .. `trigger_candle_time`. |
| Liquidity | None. An OB does not need a sweep. |
| Swings | None. |

The module imports only the settings, the candle reader and the time helpers. A test checks its
imports, and another builds OBs in a store that contains nothing but candles.

## Output

Two files per timeframe.

### ob.parquet: one row per order block

| Column | Meaning |
|---|---|
| `ob_id` | id, counting up in creation order; the join key to the event log |
| `timestamp`, `creation_time` | when the OB became known (equal): the trigger candle's close |
| `timeframe` | `5m`, `15m`, `1h` or `4h` |
| `direction` | `BULLISH` or `BEARISH` |
| `source_candle_time`, `trigger_candle_time` | open times of the source and trigger candles |
| `lower_price`, `upper_price` | the zone: the source candle's low and high |
| `zone_size`, `zone_size_bps` | size in price and in basis points of the trigger close |
| `source_open`, `source_close` | the source candle's body |
| `source_run_length` | consecutive opposing candles ending at the source (1 = it stood alone) |
| `bars_to_trigger` | candles from the source to the trigger (1 = the next candle) |
| `displacement`, `displacement_bps` | how far beyond the source the trigger closed |
| `status` | `ACTIVE`, `MITIGATED` or `INVALIDATED` |
| `first_touch_time`, `bars_to_first_touch` | first candle inside the zone (1 = the candle after the trigger) |
| `full_penetration_time` | first candle that reached the far edge |
| `max_penetration`, `penetration_percentage` | deepest penetration so far |
| `end_time`, `end_reason`, `bars_to_end` | set when `INVALIDATED`: `CLOSED_THROUGH` or `GAP` |

The lifecycle columns describe the state at the end of the stored history.

### events.parquet: append-only log

One row per state change: `timestamp`, `ob_id`, `timeframe`, `direction`, `event`,
`extreme_price`, `close_price`, `max_penetration`, `penetration_percentage`, `end_reason`.

| `event` | Written when | `extreme_price` | `close_price` |
|---|---|---|---|
| `CREATED` | the trigger candle closes | empty | the trigger close |
| `MITIGATION` | a candle goes deeper than any before it | that candle's low or high | that candle's close |
| `INVALIDATED` (`CLOSED_THROUGH`) | a candle closes beyond the far edge | that candle's low or high | that candle's close |
| `INVALIDATED` (`GAP`) | a data gap ends the OB | empty | empty |

`max_penetration` and `penetration_percentage` are the values after the event. An untouched OB
that is closed through in one candle gets a single `INVALIDATED` event at 100%. Every
`timestamp` is the close of the candle that caused the event. All times are UTC.

## As-of reconstruction

```python
from smc.config import load_settings
from smc.features.ob import read_ob, read_ob_events

settings = load_settings()
now = read_ob(settings.paths.features_dir, settings.symbol, "1h")
then = read_ob(settings.paths.features_dir, settings.symbol, "1h", as_of_ms=t)
```

`read_ob(..., as_of_ms=t)` rebuilds the table exactly as it was known at `t`: OBs created after
`t` are removed, and status, first touch, full penetration, penetration and end are derived only
from events with `timestamp <= t`. `ob_as_of(ob, events, t)` does the same for tables in memory.
Historical datasets should use this; the plain table holds each OB's latest state.

## No look-ahead

1. **Closed, trusted candles only**; `as_of_ms` additionally drops any candle not closed by a
   given instant.
2. **An OB exists only from its trigger candle's close.** Its existence, source, trigger, zone
   and creation time are fixed by the candles up to the trigger, so no later candle can create,
   remove or reshape it.
3. **The source is chosen forward in time.** It is whatever the latest opposing candle was when
   the trigger closed. It is never picked afterwards for how price reacted.
4. **One pass.** Each candle updates only OBs created at earlier closes.
5. **The event log is append-only.** Lifecycle fields change as candles arrive, and the state
   at any earlier instant is reproducible from the log.

Tests cover this: for every prefix of a candle series the log equals the full-history log cut at
that prefix and the table equals the as-of reconstruction; replacing all later candles with
extreme prices leaves the earlier log, the as-of table and every earlier OB's source, trigger,
zone and creation time unchanged; no OB appears before its trigger candle has closed; and no OB
is touched by its own trigger candle. An independent plain-loop reference model, which scans
every open OB at every candle, reproduces the engine on random data, across gaps and on the
hand-designed cases.

## Command

```powershell
smc features ob                                # all four timeframes, full history
smc features ob --timeframe 4h --timeframe 1h  # selected timeframes
smc features ob -t 15m --start 2024-01-01 --end 2024-03-31
smc features ob -t 5m --dry-run
```

`--start` / `--end` (UTC, end inclusive) select OBs by their trigger candle and events by their
candle. An OB can stay open for years, so the engine always runs from the first stored candle
and then cuts the output to the range; a ranged run equals the full run cut to that range (its
log can include events of OBs created before the range). The stored files reflect the last run;
use `--dry-run` to look at a range without overwriting. There is no configuration.

## Storage

```
data/features/ob/symbol=BTCUSDT/timeframe=<tf>/ob.parquet
data/features/ob/symbol=BTCUSDT/timeframe=<tf>/events.parquet
```

Only `data/candles/` is read. No other store is read or written.

## Limitations

- **Order blocks are very frequent.** About one candle in four triggers one, and more than half
  are touched by the very next candle, because the trigger only has to close just beyond the
  source and the near edge is that same level. This is an accepted property of the definition.
  `displacement_bps`, `bars_to_trigger`, `zone_size_bps` and `source_run_length` are stored so
  later phases can select.
- **Displacement is minimal by design.** A close one tick beyond the source qualifies.
- **The zone is the source candle only.** If a candle between source and trigger made a lower
  low (higher high for bearish), the zone's far edge is not the extreme of the move.
- **Single-candle source.** Runs of opposing candles are not merged into one zone.
- **Mitigation is measured from candle highs and lows.** Which price traded first inside a
  candle is not known at this timeframe.
- **A data gap discards every open OB and both candidates.**
- **Timeframes are independent.** A 4h OB is not visible to the 5m run.
- **Not updated automatically.** Re-run the command after `smc data update`.

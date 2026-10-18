# Setup candidates

Implemented in [src/smc/features/setups.py](../src/smc/features/setups.py). This phase combines
the locked features from Phases 2-6 into deterministic setup candidates. It does not score,
filter, backtest or execute anything.

Three words are kept apart throughout:

| Term | Meaning |
|---|---|
| Feature | an observed event or zone from one engine: a structure break, a sweep, an FVG, an order block |
| Setup | a combination of features that were already known, satisfying explicit rules |
| Trade | a later decision about fills and outcomes. Not part of this phase. |

A setup never claims a fill, a stop hit, a target hit or a result.

The engine runs on one timeframe at a time (5m, 15m, 1h, 4h). No higher-timeframe context is
used.

## Inputs

The engine runs the locked Phase 2-6 detectors on the same trusted candles in one pass and builds
setups from their output: structure events, liquidity levels and sweeps, FVGs with their event
log, and order blocks with their event log. It does not read the stored feature files, so the
features and the setups cannot be out of step. A test and the real-data audit confirm that the
recomputed tables equal the stored Phase 2-6 files exactly.

## Family: STRUCTURE_LEG

There is one setup family.

### Anchor

A setup is anchored by a structure event of type `BOS` or `CHOCH`. `INTERNAL_BREAK` is never an
anchor. The anchor is known at `T`, the close of its break candle `c`.

| Anchor | Direction |
|---|---|
| bullish BOS or CHoCH | `LONG` |
| bearish BOS or CHoCH | `SHORT` |

### Leg

The leg is the run of candles **from the broken level's formation candle through the break
candle, both included**. For a BOS the broken level is a swing; for a CHoCH it is the protected
level. `leg_start_time` is that first candle's open time. A leg never contains a data gap,
because the structure engine resets at gaps.

```
        broken level                       break candle c
        formed here                        closes beyond it
            |                                    |
candles:    x    .    .    .    .    .    .      c
            |<------------- leg ---------------->|       setup known at close of c  (= T)
```

### Zones

A zone qualifies for an anchor when all of the following hold. For a `LONG`:

1. It is a **bullish** FVG or a **bullish** order block.
2. **Every candle that defines it lies inside the leg**: all three FVG candles, or the order
   block's source candle through its trigger candle.
3. Its own creation time is at or before `T`.
4. It is **still open as known at `T`**: an FVG that is `ACTIVE` or `PARTIALLY_FILLED`, an
   order block that is `ACTIVE` or `MITIGATED`. A zone filled or invalidated at or before `T`
   is excluded.
5. Its near edge is **not beyond the anchor close**: `upper <= close[c]`. Otherwise price has
   already closed inside or through the zone.
6. It leaves **strictly positive risk**: `entry - sl > 0` (see below).

`SHORT` is the mirror image: bearish zones, near edge `lower >= close[c]`, `sl - entry > 0`.

### Rows

- **One row per anchor and qualifying zone.** Zones are never ranked, merged or reduced to a
  "best" one. Overlapping, nested and identical zones each get their own row.
- **An anchor with no qualifying zone gives exactly one row** with `zone_type = NONE`. It keeps
  the structure-only candidate visible; it has no entry, risk or R:R.
- Rows of one anchor share `anchor_id`. FVG rows come first, then order-block rows, each in
  creation order.
- `fvg_count` and `ob_count` give the number of qualifying zones of each kind for the anchor.

### Sweep metadata

Sweeps do not create or remove setups. For a `LONG`, the engine counts **sell-side** sweeps
whose sweep candle lies in the leg; for a `SHORT`, **buy-side** sweeps.

| Field | Meaning |
|---|---|
| `has_sweep`, `sweep_count` | whether and how many such sweeps there were |
| `sweep_time`, `sweep_level_price`, `sweep_level_id` | the most recent one: its sweep candle, the level's price and id. If that candle swept several levels, the first one listed by the liquidity engine. |

## Entry, stop, target

### Entry: LIMIT_NEAR_EDGE

```
LONG:   entry_price = zone upper          SHORT:  entry_price = zone lower
```

This is a **hypothetical limit price**. Nothing is assumed to have filled. `reference_price`
holds `close[c]`, the price at which the setup became known.

### Stop: the anchor's protected level

`sl_price` is the protected level created by the anchor event, taken unchanged: no buffer, no
ATR, no adjustment.

```
LONG:   risk = entry_price - sl_price          SHORT:  risk = sl_price - entry_price
```

Risk must be strictly positive. A zone whose near edge is at or beyond the protected level
(`risk <= 0`) does **not** become a setup row; it is counted in the run's diagnostics
(`zones_rejected_risk`). If that leaves the anchor with no zone, the anchor gets its `NONE` row.

This geometry is unusual but possible. The protected level is the extreme of the candles
*after* the broken level's candle, while a zone may be defined by that first candle itself. If
price gaps away from it, the zone can sit at or beyond the protected level. It did not occur in
the stored BTCUSDT data, and a test constructs it explicitly.

### Target: nearest active liquidity, as metadata

`target_price` is the nearest liquidity level that is `ACTIVE` as known at `T`, on the profit
side and strictly beyond `close[c]` (buy-side levels above for `LONG`, sell-side below for
`SHORT`). On a price tie the lowest `level_id` wins. If there is none, `target_price`,
`target_level_id` and `rr` are empty and the setup is otherwise unaffected.

```
LONG:   rr = (target_price - entry_price) / (entry_price - sl_price)
SHORT:  rr = (entry_price - target_price) / (sl_price - entry_price)
```

Both are reward divided by risk, and positive. The target is a reference point, not a
take-profit claim, and it is not chosen for any outcome.

## Creation and immutability

A setup is created at `T`, the close of the anchor's break candle. Everything in the row except
the lifecycle columns is a snapshot of what was known at `T`:

- The zone's boundaries, its status (`zone_status_at_creation`) and how far it had been
  penetrated (`zone_penetration_at_creation`) are those known at `T`.
- The target is the level that was active at `T`.
- Later changes to the FVG, the order block or the liquidity level never alter the row. The
  setup's own lifecycle is driven by candles only.

Zones and sweeps that became known before `T` are used, but no setup exists before `T`.

## Lifecycle

```
PENDING --- a later candle trades at the entry price ---> ENTRY_TOUCHED
   |
   +--- next BOS / CHoCH on this timeframe --------------> CANCELLED (SUPERSEDED)
   +--- missing candle ----------------------------------> CANCELLED (GAP)

NO_ZONE     rows with zone_type = NONE; nothing further happens to them
```

| Status | Meaning |
|---|---|
| `PENDING` | created; no later candle has traded at the entry price |
| `ENTRY_TOUCHED` | a later candle traded at the entry price. **Not a fill.** |
| `CANCELLED` | ended while still pending; `end_reason` is `SUPERSEDED` or `GAP` |
| `NO_ZONE` | a structure-only row with no entry model |

### Entry evidence

| Field | LONG | SHORT |
|---|---|---|
| `entry_touch_time` | first later candle with `low <= entry_price` | `high >= entry_price` |
| `entry_through_time` | first later candle with `low < entry_price` | `high > entry_price` |

A touch at exactly the entry price shows the price traded; it does not show a resting limit
order was filled. A trade-through is stronger evidence. Both are recorded and neither is called
a fill. `bars_to_entry` counts candles from the anchor candle to the touch (1 = the next candle).

`ENTRY_TOUCHED` is the last status this phase assigns. A touched setup keeps being watched for
a trade-through until the next anchor or a gap, after which nothing more is recorded for it.

### Same-candle ambiguity

If the candle that touches the entry also reaches the stop level (`low <= sl_price` for `LONG`),
`sl_reached_on_entry_candle` is set. The order of trades inside one candle cannot be known from
OHLC data, so the engine records the fact and decides nothing. The status is still
`ENTRY_TOUCHED`.

### Cancellation, expiry, invalidation

- **Superseded.** The next BOS or CHoCH on the same timeframe, in either direction, cancels
  every setup still `PENDING`. All pending setups therefore belong to the latest anchor, and
  pending `LONG` and `SHORT` setups never coexist on one timeframe.
- **Gap.** A missing candle cancels every pending setup.
- **No time expiry** and **no reactivation**.
- **No separate price invalidation.** The entry lies between price and the stop, so price
  reaches the entry no later than the stop; the same-candle flag covers that case.

Stop hits, target hits, wins, losses and PnL are not modelled.

## Same-candle ordering

At the close of each candle:

1. **Gap.** If this candle does not directly follow the previous one, cancel every pending
   setup (`GAP`) and stop watching touched ones.
2. **Update** setups created at earlier closes, in `setup_id` order: entry touch, then entry
   trade-through, with the stop flag set on the touch.
3. **If this candle is a BOS or CHoCH:** cancel every setup still pending (`SUPERSEDED`), then
   create the new anchor's rows.

A setup is never tested against its own anchor candle. If an old setup is touched by the very
candle that becomes a new anchor, the touch is recorded first and only the setups still pending
are superseded.

## Gaps

- A gap cancels all pending setups.
- A leg cannot cross a gap, so no setup spans one.
- Evidence cannot cross a gap either: FVGs and order blocks are invalidated at gaps and their
  defining candles must lie in the leg; sweeps must lie in the leg.

## Output

### setups.parquet: one row per setup

| Column | Meaning |
|---|---|
| `setup_id` | id, counting up in creation order |
| `anchor_id` | index of the anchor among all BOS / CHoCH events; shared by rows of one anchor |
| `timestamp`, `creation_time` | `T`, the close of the anchor's break candle |
| `timeframe`, `direction`, `setup_family` | `LONG` / `SHORT`; `STRUCTURE_LEG` |
| `confirmation_event` | `BOS` or `CHOCH` |
| `anchor_break_time` | open time of the break candle |
| `prior_trend` | trend before the anchor event |
| `leg_start_time` | open time of the leg's first candle |
| `has_sweep`, `sweep_count`, `sweep_time`, `sweep_level_price`, `sweep_level_id` | sweep metadata |
| `fvg_count`, `ob_count` | qualifying zones of the anchor |
| `zone_type` | `FVG`, `OB` or `NONE` |
| `zone_source_id` | `fvg_id` or `ob_id` in that engine's output |
| `zone_creation_time` | when the zone became known |
| `zone_lower`, `zone_upper` | the zone |
| `zone_status_at_creation`, `zone_penetration_at_creation` | the zone's state and fill / penetration percentage as known at `T` |
| `entry_model` | `LIMIT_NEAR_EDGE` or `NONE` |
| `entry_price` | hypothetical limit price |
| `reference_price` | `close[c]` |
| `sl_price`, `risk` | protected level; distance from entry to it |
| `target_price`, `target_level_id`, `rr` | target metadata |
| `status` | see above |
| `entry_touch_time`, `entry_through_time`, `bars_to_entry` | entry evidence |
| `sl_reached_on_entry_candle` | ambiguity flag |
| `end_time`, `end_reason` | set when `CANCELLED` |

The lifecycle columns (from `status` on) describe the state at the end of the stored history.

### events.parquet: append-only log

| `event` | Written when |
|---|---|
| `CREATED` | the anchor candle closes |
| `ENTRY_TOUCHED` | a later candle trades at the entry price |
| `ENTRY_THROUGH` | a later candle trades strictly beyond it |
| `CANCELLED` | a pending setup is superseded or hits a gap |

Columns: `timestamp`, `setup_id`, `event`, `price` (the candle's low or high for the two entry
events), `sl_reached` (on `ENTRY_TOUCHED`), `end_reason` (on `CANCELLED`), followed by **every
immutable setup column**. Those are filled on the `CREATED` row and empty on the others.

Because each `CREATED` row carries the complete snapshot, the setup table can be rebuilt from
the event log alone.

## As-of reconstruction

```python
from smc.config import load_settings
from smc.features.setups import read_setups

settings = load_settings()
now = read_setups(settings.paths.features_dir, settings.symbol, "1h")
then = read_setups(settings.paths.features_dir, settings.symbol, "1h", as_of_ms=t)
```

`read_setups(..., as_of_ms=t)` rebuilds the table as it was known at `t`, using only the event
log: setups created later are absent, and status, entry times and cancellation come only from
events with `timestamp <= t`. `setups_as_of(events, t)` does the same in memory.

## No look-ahead

1. **A setup exists only from its anchor candle's close.**
2. **Evidence is joined as of `T`.** Every zone and sweep in a row was itself known at or before
   `T`, and the zone's state and the target are those known at `T`.
3. **The snapshot is immutable.** No later candle or feature change alters it.
4. **One pass, forward in time.** Each candle updates only setups created at earlier closes.
5. **The event log is append-only**, and the state at any earlier instant is reproducible.

Tests cover this: for prefixes of a candle series the log equals the full-history log cut there
and the table equals the as-of rebuild; replacing later candles with extreme prices leaves the
earlier log and every earlier snapshot (zone, entry, stop, target) unchanged; no setup appears
before its anchor candle has closed; and an independent reference model, built from the locked
as-of readers of the FVG, order-block and liquidity engines, reproduces the engine on random
data, across gaps and on real 1h and 4h history.

## Command

```powershell
smc features setups                                # all four timeframes, full history
smc features setups --timeframe 4h --timeframe 1h  # selected timeframes
smc features setups -t 15m --start 2024-01-01 --end 2024-03-31
smc features setups -t 5m --dry-run
```

`--start` / `--end` (UTC, end inclusive) select setups by their anchor candle and events by
their candle. Everything is computed from the first stored candle and then cut to the range, so
a ranged run equals the full run cut to that range (its log can include events of setups created
before the range). The stored files reflect the last run; use `--dry-run` to look at a range
without overwriting. The swing, liquidity and FVG settings come from
[config/settings.yaml](../config/settings.yaml); the setup engine has no settings of its own.

## Storage

```
data/features/setups/symbol=BTCUSDT/timeframe=<tf>/setups.parquet
data/features/setups/symbol=BTCUSDT/timeframe=<tf>/events.parquet
```

Only `data/candles/` is read. No other store is read or written.

## Limitations

- **Setups are not trades.** An entry touch is not a fill, and nothing after it is tracked.
- **Many rows per anchor.** Zones are not ranked, so one anchor can produce dozens of rows.
- **Order-block evidence rarely discriminates.** Almost every leg contains an order block.
- **Roughly four in ten zone rows are never touched** before the next anchor supersedes them.
- **The target is often close**, because liquidity levels come from 3/3 swings.
- **Single timeframe.** No higher-timeframe bias or alignment.
- **Candle-level evidence.** The order of trades inside a candle is unknown.
- **No sweep-anchored setups.** Sweeps are metadata on structure-anchored setups only.
- **Not updated automatically.** Re-run the command after `smc data update`.

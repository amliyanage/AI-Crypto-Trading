# Liquidity levels and liquidity sweeps

Implemented in [src/smc/features/liquidity.py](../src/smc/features/liquidity.py). It builds on
the swing engine ([swings.md](swings.md)) and is independent of the structure engine
([structure.md](structure.md)): it neither reads nor writes BOS / CHoCH. FVG, order blocks,
premium/discount and trade setups are not implemented.

The engine runs on one timeframe at a time (5m, 15m, 1h, 4h). Timeframes are never mixed.

## Inputs

- The closed candles of one timeframe: `high`, `low` and `close`.
- The confirmed swings of the same timeframe, detected from those same candles by the Phase 2
  engine (recomputed from the candles it is given, so they cannot be out of step).

## Liquidity levels

A liquidity level is a price where resting orders are assumed to sit, taken **only from
confirmed swings**:

| Source | Side | Level price |
|---|---|---|
| `SWING_HIGH` | buy-side liquidity (`BSL`) | the high of one confirmed swing high |
| `SWING_LOW` | sell-side liquidity (`SSL`) | the low of one confirmed swing low |
| `EQUAL_HIGH` | `BSL` | the highest of two or more swing highs within tolerance |
| `EQUAL_LOW` | `SSL` | the lowest of two or more swing lows within tolerance |

- **Buy-side liquidity (BSL)** sits above highs: buy stops of shorts and breakout buys. It is
  taken when price trades **above** the level.
- **Sell-side liquidity (SSL)** sits below lows: sell stops of longs and breakout sells. It is
  taken when price trades **below** the level.

Every confirmed swing produces exactly one level: either its own `SWING_*` level or a new
`EQUAL_*` level that absorbs an existing one.

### Equal highs and equal lows

Two highs at a similar price are not automatically an equal-high level. The rule is:

> When a swing high is confirmed, look at the **active** buy-side levels. If the nearest one in
> price is within the tolerance of the new swing's price, the two form an equal-high level.

So the earlier level must still be untouched: if price has already traded through it, it is
gone and cannot be paired with a later high. When a pool forms:

- the existing level ends (`INVALIDATED`, reason `MERGED`);
- one new `EQUAL_HIGH` level is created, holding all source swings;
- its price is the most extreme source price (the highest high; the lowest low for
  `EQUAL_LOW`), so a sweep has to clear every high in the pool;
- a third equal high replaces the two-swing pool with a three-swing pool, and so on.

A pool is therefore one level and is swept once, not once per high. If two active levels are
equally close in price, the more recently created one is chosen.

```
105.00 ---+-----------------+----------------  EQUAL_HIGH level at 105.00
          |                 | 104.95                  (two sources, 0.05 apart)
        swing high        swing high
        00:05             00:15, confirmed 00:25  <- the pool exists from 00:25
```

### Tolerance

The tolerance is a **percentage of price**, expressed in basis points (1 bp = 0.01%):

```
|new swing price - level price| <= level price x equal_tolerance_bps / 10000
```

Why a percentage: BTCUSDT has traded from about 4,000 to over 100,000 in the stored history, so
a fixed dollar or tick distance would mean very different things in different years. A
percentage keeps the same meaning at any price. An ATR-based tolerance would also follow
volatility, but it adds a second indicator with its own lookback and warm-up; it is left as a
possible refinement.

The value is configurable, per timeframe, in [config/settings.yaml](../config/settings.yaml):

```yaml
features:
  liquidity:
    equal_tolerance_bps: 3.0     # any timeframe not listed below
    overrides: {5m: 1.5, 15m: 3.0, 1h: 6.0, 4h: 12.0}
```

The defaults are about a tenth of the median candle range on each timeframe (median ranges in
the stored data: about 17, 30, 64 and 136 bps). A tolerance of 0 means exactly equal prices
only.

## Lifecycle

| Status | Meaning |
|---|---|
| created | the instant the level becomes known: `creation_time` |
| `ACTIVE` | known and never traded through |
| `SWEPT` | traded through by a candle that closed back inside: a liquidity sweep |
| `INVALIDATED` | ended without a sweep; `end_reason` says why |

**Creation.** A `SWING_*` level is created at its swing's `confirmation_time`. An `EQUAL_*` level
is created at the `confirmation_time` of the swing that completed the pool. A level is active
from its creation and is first tested by the next candle.

**End.** At the close of every candle `c` (time `T`), in this order:

1. **Gap.** If `c` does not directly follow the previous candle, every active level is
   `INVALIDATED` with reason `GAP`.
2. **Test.** For each active level created at or before `c`'s open:

   | Side | Penetrated when | Swept when also | Otherwise |
   |---|---|---|---|
   | BSL | `high[c] > price` | `close[c] < price` | `INVALIDATED`, reason `CLOSED_THROUGH` |
   | SSL | `low[c] < price` | `close[c] > price` | `INVALIDATED`, reason `CLOSED_THROUGH` |

3. **Create.** Swings with `confirmation_time <= T` create or merge levels.

A level ends at its **first** penetration, one way or the other.

**Invalidation reasons.**

| `end_reason` | When |
|---|---|
| `CLOSED_THROUGH` | a candle traded through the level and closed at or beyond it |
| `MERGED` | the level was absorbed into an `EQUAL_*` level |
| `GAP` | a candle was missing; nothing is carried across missing data |

**Expiry.** Levels do not expire by age. An untouched high from years ago is still a level.

## Sweep definition

```
buy-side sweep   of level L at candle c:   high[c] > L   and   close[c] < L
sell-side sweep  of level L at candle c:   low[c]  < L   and   close[c] > L
```

with `L` active and created at or before `c`'s open. Both conditions refer to the same candle.

| What the candle does (BSL example) | Result |
|---|---|
| high below the level | nothing |
| high exactly at the level (touch) | nothing; the level stays active |
| high above, close below the level | **sweep** |
| high above, close exactly at the level | not a sweep; level `INVALIDATED` (`CLOSED_THROUGH`) |
| high above, close above the level | not a sweep; level `INVALIDATED` (`CLOSED_THROUGH`) |

```
level 105 -----------------------------------------------------------
              |               |                _
              | high 106      | high 105.0    | | close 107
             _|_ close 104   _|_ close 104    |_|
            sweep           touch: nothing   closed through: no sweep
```

Recorded for every sweep:

- `sweep_price`: the candle's high (BSL) or low (SSL)
- `close_price`: the candle's close
- `penetration`: how far the wick went beyond the level, `|sweep_price - level_price|` (> 0)
- `rejection`: how far back inside the candle closed, `|level_price - close_price|` (> 0)

## Break vs sweep

The same swing is read differently by the two engines, and neither feeds the other:

| Candle vs a swing high | Structure engine | Liquidity engine |
|---|---|---|
| wick above, close below | nothing (only closes break structure) | **sweep** |
| close above | **BOS / CHoCH / internal break** | level invalidated, no sweep |
| touch | nothing | nothing |

A liquidity sweep never becomes a BOS or CHoCH, and a structure break never becomes a sweep.

## Protected levels

Protected highs and lows belong to the structure engine and are **structure-only**. The
liquidity engine does not read them, and they are not liquidity levels.

A protected level is often the same price as a confirmed swing. That swing has its own
liquidity level with its own identity. So when price wicks through such a price and closes back:

- the structure engine records nothing, and the protected level is still protected;
- the liquidity engine records a sweep of the **swing** level (`SWING_LOW` / `SWING_HIGH`).

When price closes through it instead, the structure engine records the CHoCH and the liquidity
level is invalidated without a sweep. A protected level that is a plain candle extreme and not a
confirmed swing has no liquidity level at all.

## Duplicates, repeated tests, multiple levels

- **One sweep per level.** The first penetration ends the level, so later wicks through the
  same price produce nothing.
- **A level that was closed through is gone.** A later wick-and-reject at that price is not a
  sweep of it.
- **Equal highs / lows** are one level and give one sweep.
- **One candle, several levels.** A candle can trade through several active levels. Each is
  judged on its own against the same close: one sweep per level that the candle closed back
  inside of. They share a timestamp and are listed nearest-level-first, buy-side before
  sell-side.
- **Nested levels.** With levels at 104 and 105, a candle with high 106 and close 104.5 closes
  through 104 (invalidated) and sweeps 105.
- **Both sides.** One candle can sweep a buy-side and a sell-side level.

## Gaps and bad data

Nothing is filled or bridged. A candle is treated as missing when it is absent, off the
timeframe grid, still open, has a non-finite high, low or close, appears twice with different
values, or is a derived candle built from fewer 1m candles than it should contain.

At the first candle after missing data every active level is invalidated (`GAP`), with
`end_time` equal to that candle's close. Price may have traded through a level while data was
missing, so no level is trusted across a hole. Levels then build up again from new swings.

## No look-ahead

1. **Closed candles only**; `as_of_ms` additionally drops any candle not closed by a given
   instant.
2. **Levels come from confirmed swings**, at their confirmation time, and are tested only by
   later candles.
3. **Equal levels exist only from the confirmation of the swing that completes them.** Before
   that, only the single-swing level exists. A level that was already swept or invalidated is
   never revived or re-labelled because a later high happens to match its price.
4. **One pass, forward in time.** Nothing after `T` is read.
5. **Final once emitted.** Later candles never alter or remove a sweep.

A sweep's `timestamp` is the close of the sweep candle, and its level's `creation_time` is at
or before the sweep candle's open. Any decision at time `t` may use sweeps with
`timestamp <= t`; `read_sweeps(..., as_of_ms=t)` returns exactly those, and
`read_levels(..., as_of_ms=t)` returns the level table as it stood then (levels created later
removed, levels that ended later shown as still active).

Tests prove these: every prefix of a candle series yields exactly the full-history sweeps and
level table cut at the prefix's last close; replacing all later candles with extreme prices
leaves both unchanged; a hand-made swing with a late confirmation is not swept by an earlier
wick; and a sweep that happened before a pool formed keeps its single-swing source.

## Output

Two files per timeframe.

### sweeps.parquet

| Column | Meaning |
|---|---|
| `timestamp` | close time of the sweep candle: when the sweep became known |
| `sweep_time` | open time of the sweep candle |
| `confirmation_time` | equal to `timestamp` |
| `timeframe` | `5m`, `15m`, `1h` or `4h` |
| `type` | always `SWEEP` |
| `side` | `BSL` or `SSL` |
| `source` | `SWING_HIGH`, `SWING_LOW`, `EQUAL_HIGH` or `EQUAL_LOW` |
| `level_id` | id of the level in levels.parquet |
| `level_price` | price of the level |
| `level_time` | open time of the swing candle that set the level price |
| `creation_time` | when the level became known |
| `source_count` | number of swings behind the level (1 for `SWING_*`) |
| `source_times` | formation times of those swings, `|`-separated, oldest first |
| `sweep_price`, `close_price`, `penetration`, `rejection` | see above |
| `bars_since_level` | candles from `level_time` to the sweep candle |
| `status` | always `SWEPT` |
| `confirmed` | always `True` |

### levels.parquet

One row per level: `level_id`, `timeframe`, `side`, `source`, `level_price`, `level_time`,
`creation_time`, `source_count`, `source_times`, `status`, `end_time`, `end_reason`.
`end_time` is empty while the level is active. Level ids count up in creation order.

`parse_source_times(text)` turns a `source_times` value into timestamps. All times are UTC.

## Command

```powershell
smc features liquidity                                # all four timeframes, full history
smc features liquidity --timeframe 4h --timeframe 1h  # selected timeframes
smc features liquidity -t 15m --start 2024-01-01 --end 2024-03-31
smc features liquidity -t 5m --dry-run
```

`--start` / `--end` (UTC, end inclusive) select sweeps by their sweep candle and levels by
their creation. Levels can stay active for a long time, so the engine always runs from the
first stored candle and then cuts the output to the range; a ranged run equals the full run cut
to that range. The stored files reflect the last run; use `--dry-run` to look at a range
without overwriting.

## Storage

```
data/features/liquidity/symbol=BTCUSDT/timeframe=<tf>/levels.parquet
data/features/liquidity/symbol=BTCUSDT/timeframe=<tf>/sweeps.parquet
```

`data/candles/`, `data/features/swings/` and `data/features/structure/` are only read.

```python
from smc.config import load_settings
from smc.features.liquidity import read_levels, read_sweeps

settings = load_settings()
sweeps = read_sweeps(settings.paths.features_dir, settings.symbol, "1h")
active = read_levels(settings.paths.features_dir, settings.symbol, "1h")
active = active[active["status"] == "ACTIVE"]
```

## Not included: internal vs external liquidity

Internal and external liquidity are defined relative to a dealing range (roughly: external is
at the range's extremes, internal is inside it). The current model has no single, objective
dealing range: the structure engine has a protected level on one side only, and a 3/3 swing
window gives many small ranges. Rather than label levels by a rule that would really be a
judgement call, the distinction is left out. It can be added once a range definition is locked;
`level_price`, `level_time` and the structure events are enough to derive it later.

## Limitations

- **Single-candle sweeps only.** A candle that closes beyond a level followed by a candle that
  closes back is not a sweep here; the level is invalidated by the first candle.
- **Sweeps are frequent.** With a 3/3 swing window nearly half of all levels end in a sweep.
  There is no significance filter; `penetration`, `rejection`, `source` and `bars_since_level`
  are provided so later phases can filter.
- **Levels come from confirmed swings only.** Session highs/lows, daily or weekly extremes and
  unconfirmed highs are not levels.
- **The tolerance is a fixed percentage per timeframe.** It does not follow volatility, which
  varied by about 2.5x between years in the stored data.
- **A gap discards every active level**, including long-standing ones.
- **Timeframes are independent.** A 4h level is not visible to the 5m run.
- **Not updated automatically.** Re-run the command after `smc data update`.

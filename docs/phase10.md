# Phase 10: setup-time context and setup-quality features

**Status: NOT LOCKED. Stages 10A (feature register and anti-look-ahead tests), 10B (setup-feature
dataset), and 10C (exploration analysis) are implemented.** Exploration analysis is completed
on setup_time < 2023-01-01 UTC. No Development, Confirmation, or Forward Holdout outcomes have been
exposed. Stage 10D (preregistration and development evaluation) has not started.

Phase 10 asks whether facts known when a Phase 7 setup is created explain differences in its
Phase 8 outcome. It is research. It changes no Phase 1-9 rule, adds no filter, trains no model
and selects no strategy. **A feature that is associated with past outcomes is not a tradable
edge**, and nothing here is a recommendation to trade.

Code: [src/smc/datasets/](../src/smc/datasets/) (register and feature formulas) and
[src/smc/analysis/phase10.py](../src/smc/analysis/phase10.py) (protocol rules).

## Notation

| Symbol | Meaning |
|---|---|
| T | the setup's `creation_time`: the close of the anchor break candle |
| P | the close of that candle (`reference_price`) |
| d | +1 for LONG, -1 for SHORT |
| step | one candle of the setup's timeframe |

## Approved conventions

| Convention | Value |
|---|---|
| Exploration | `setup_time` before 2023-01-01 UTC |
| Development | 2023-01-01 through 2024-12-31 |
| Confirmation | 2025-01-01 through 2026-10-03 |
| Forward holdout | after the 2026-10-03 freeze; the only data the project has never seen |
| Windows | 20 and 100 candles, never tuned |
| Volume | excluded |
| Development control | Benjamini-Hochberg, 10% false-discovery rate |
| Confirmation control | Holm, 5% |
| Minimum sample | 300 resolved trades per test |
| Minimum effect | top-minus-bottom quintile spread of 0.10 R |
| Bootstrap | 95% interval, 1,000 resamples, seed 20250101, whole anchors resampled |
| 4h | descriptive only; never counts for or against a feature |
| Gross and net R | always reported separately |
| Cost sensitivity | 0, 2, 5, 10 bps round trip |
| Slippage sensitivity | 1 and 2 bps per side |
| Fill rule | THROUGH is the baseline; TOUCH is a sensitivity |

The confirmation segment is unseen at feature level but was already exposed at group level by
the Phase 8 and Phase 9 reports. It is not an untouched holdout.

## Feature register

48 candidates, fixed before any outcome is joined. The register is frozen: a test
pins its hash (`bffdda60e5de647b...`), so no feature can be added, removed or redefined
unnoticed. Every entry records its formula, source columns, as-of rule, availability time,
normalisation, missing-value behaviour, direction handling, `eligible_timeframes`,
`timeframe_scope`, `direction_scope`, a written rationale for each scope, and an explicit
statement of why the value is knowable at T. `register_frame()` returns the full table.

All 48 entries are declared `CROSS_TIMEFRAME` and `DIRECTION_AGNOSTIC`. No entry is
declared `TIMEFRAME_SPECIFIC` or `DIRECTION_SPECIFIC`, because there was no reason, before
seeing outcomes, to expect a relationship on one timeframe or one direction only.

### Structure

| Feature | Formula | Empty when | Eligible timeframes |
|---|---|---|---|
| `is_choch` | 1 if the anchor is a CHoCH, 0 if a BOS | Never empty. | 5m, 15m, 1h |
| `leg_range_bps` | (max high - min low over the leg candles) / P * 10000; the leg is every trusted candle from leg_start_time through the anchor break candle | Never empty. | 5m, 15m, 1h |
| `leg_bars` | number of trusted candles from leg_start_time through the anchor break candle | Never empty. | 5m, 15m, 1h |
| `break_distance_bps` | structure.distance of the anchor event (how far the break candle closed beyond the broken level) / P * 10000 | Never empty. | 5m, 15m, 1h |
| `bars_since_prev_structure` | (T - confirmation_time of the previous BOS / CHoCH) / step | Empty when no BOS / CHoCH was confirmed before the anchor. | 5m, 15m, 1h |
| `bos_run_length` | number of BOS events confirmed before the anchor in the trend the anchor continues or ends; the count restarts after a CHoCH and when prior_trend is NONE | Never empty. | 5m, 15m, 1h |
| `internal_breaks_since_prev` | number of INTERNAL_BREAK events with confirmation_time after the previous BOS / CHoCH and at or before T | Empty when no BOS / CHoCH was confirmed before the anchor. | 5m, 15m, 1h |

### Liquidity

| Feature | Formula | Empty when | Eligible timeframes |
|---|---|---|---|
| `has_sweep` | 1 if setups.has_sweep, else 0 | Never empty. | 5m, 15m, 1h |
| `sweep_count` | setups.sweep_count | Never empty. | 5m, 15m, 1h |
| `sweep_age_bars` | (T - confirmation_time of the setup's sweep) / step; the setup's sweep is the latest one in the leg | Empty when the setup has no sweep in its leg. | 5m, 15m, 1h |
| `sweep_penetration_bps` | sweeps.penetration / sweeps.level_price * 10000 for the setup's sweep | Empty when the setup has no sweep in its leg. | 5m, 15m, 1h |
| `sweep_is_equal_pool` | 1 if the swept level is an equal-high / equal-low pool, 0 if a single swing | Empty when the setup has no sweep in its leg. | 5m, 15m, 1h |
| `sweep_source_count` | sweeps.source_count for the setup's sweep (swings merged into the swept level) | Empty when the setup has no sweep in its leg. | 5m, 15m, 1h |
| `opposing_liquidity_distance_r` | distance from entry_price to the nearest level ACTIVE at T on the stop side (LONG: sell-side below entry; SHORT: buy-side above entry), divided by risk | Empty for a setup without a zone (zone_type NONE). Empty when no such level is active at T. | 5m, 15m, 1h |
| `profit_side_levels_within_leg` | number of levels ACTIVE at T on the profit side within one leg range beyond P (LONG: buy-side with P < price <= P + leg range; SHORT: sell-side with P - leg range <= price < P) | Never empty. Zero when there is none. | 5m, 15m, 1h |

### Zone (FVG and OB)

| Feature | Formula | Empty when | Eligible timeframes |
|---|---|---|---|
| `zone_width_bps` | (zone_upper - zone_lower) / P * 10000 | Empty for a setup without a zone (zone_type NONE). | 5m, 15m, 1h |
| `zone_width_over_risk` | (zone_upper - zone_lower) / risk | Empty for a setup without a zone (zone_type NONE). | 5m, 15m, 1h |
| `zone_age_bars` | (T - zone_creation_time) / step | Empty for a setup without a zone (zone_type NONE). | 5m, 15m, 1h |
| `zone_position_in_leg` | position of the zone midpoint in the leg range, 0 at the leg origin and 1 at the break end (LONG: (mid - leg low) / leg range; SHORT: (leg high - mid) / leg range) | Empty for a setup without a zone (zone_type NONE). Empty when the leg range is zero. | 5m, 15m, 1h |
| `entry_retrace_bps` | d * (P - entry_price) / P * 10000 | Empty for a setup without a zone (zone_type NONE). | 5m, 15m, 1h |
| `entry_retrace_over_risk` | d * (P - entry_price) / risk | Empty for a setup without a zone (zone_type NONE). | 5m, 15m, 1h |
| `zone_penetration_at_creation` | setups.zone_penetration_at_creation (how far the zone had been entered by T) | Empty for a setup without a zone (zone_type NONE). | 5m, 15m, 1h |
| `fvg_count` | setups.fvg_count (qualifying FVGs of the anchor) | Never empty. | 5m, 15m, 1h |
| `ob_count` | setups.ob_count (qualifying OBs of the anchor) | Never empty. | 5m, 15m, 1h |

### Order block only

| Feature | Formula | Empty when | Eligible timeframes |
|---|---|---|---|
| `source_run_length` | ob.source_run_length of the setup's OB | Empty unless zone_type is OB. | 5m, 15m, 1h |
| `displacement_bps` | ob.displacement_bps of the setup's OB | Empty unless zone_type is OB. | 5m, 15m, 1h |
| `bars_to_trigger` | ob.bars_to_trigger of the setup's OB | Empty unless zone_type is OB. | 5m, 15m, 1h |

### Fair value gap only

| Feature | Formula | Empty when | Eligible timeframes |
|---|---|---|---|
| `gap_over_middle_candle_range` | fvg.gap_size / (high - low of the gap's middle candle, source_candle_2) | Empty unless zone_type is FVG. Empty when the middle candle has no range. | 5m, 15m, 1h |

### Risk geometry

| Feature | Formula | Empty when | Eligible timeframes |
|---|---|---|---|
| `risk_bps` | risk / entry_price * 10000 | Empty for a setup without a zone (zone_type NONE). | 5m, 15m, 1h |
| `rr` | setups.rr (planned reward / risk) | Empty for a setup without a zone (zone_type NONE). Empty when the setup has no target. | 5m, 15m, 1h |
| `has_target` | 1 if target_price is present, else 0 | Empty for a setup without a zone (zone_type NONE). | 5m, 15m, 1h |
| `protected_distance_bps` | d * (P - sl_price) / P * 10000 | Never empty. | 5m, 15m, 1h |

### Temporal

| Feature | Formula | Empty when | Eligible timeframes |
|---|---|---|---|
| `hour_utc` | hour of T in UTC, 0-23 | Never empty. | 5m, 15m, 1h |
| `day_of_week` | weekday of T in UTC, 0 = Monday ... 6 = Sunday | Never empty. | 5m, 15m, 1h |
| `month` | calendar month of T in UTC, 1-12 | Never empty. | 5m, 15m, 1h |

### Market state

| Feature | Formula | Empty when | Eligible timeframes |
|---|---|---|---|
| `range_20` | mean of (high - low) / close over the last 20 candles ending at the anchor candle | Empty unless the last 20 trusted candles ending at the anchor candle are gap-free. | 5m, 15m, 1h |
| `range_100` | mean of (high - low) / close over the last 100 candles ending at the anchor candle | Empty unless the last 100 trusted candles ending at the anchor candle are gap-free. | 5m, 15m, 1h |
| `range_ratio` | range_20 / range_100 | Empty unless the last 100 trusted candles ending at the anchor candle are gap-free. Empty when range_100 is zero. | 5m, 15m, 1h |
| `realized_vol_20` | sample standard deviation of the last 20 close-to-close log returns ending at the anchor candle | Empty unless the last 21 trusted candles ending at the anchor candle are gap-free. | 5m, 15m, 1h |
| `risk_over_range_20` | (risk / entry_price) / range_20 | Empty for a setup without a zone (zone_type NONE). Empty unless the last 20 trusted candles ending at the anchor candle are gap-free. Empty when range_20 is zero. | 5m, 15m, 1h |
| `directional_move_100` | d * (P - close 100 candles before the anchor candle) / P | Empty unless the last 101 trusted candles ending at the anchor candle are gap-free. | 5m, 15m, 1h |
| `efficiency_20` | abs(P - close 20 candles before) / sum of abs close-to-close changes over those 20 candles | Empty unless the last 21 trusted candles ending at the anchor candle are gap-free. Empty when price did not move. | 5m, 15m, 1h |

### Multi-timeframe

| Feature | Formula | Empty when | Eligible timeframes |
|---|---|---|---|
| `htf_1h_trend_aligned` | +1 if the latest 1h BOS / CHoCH confirmed at or before T has the setup's direction, -1 if the opposite | Empty when no 1h BOS / CHoCH was confirmed at or before T. Empty on 1h and above. | 5m, 15m |
| `htf_1h_bars_since_structure` | (T - confirmation_time of the latest 1h BOS / CHoCH) / 1h candle length | Empty when no 1h BOS / CHoCH was confirmed at or before T. Empty on 1h and above. | 5m, 15m |
| `htf_1h_range_position` | position of P in the high-low range of the last 20 closed 1h candles (LONG: (P - low) / range; SHORT: (high - P) / range) | Empty unless the 20 most recent 1h candles closed at or before T are gap-free and the newest closed within one candle of T. Empty when the range is zero. Empty on 1h and above. | 5m, 15m |
| `htf_4h_trend_aligned` | +1 if the latest 4h BOS / CHoCH confirmed at or before T has the setup's direction, -1 if the opposite | Empty when no 4h BOS / CHoCH was confirmed at or before T. Empty on 4h and above. | 5m, 15m, 1h |
| `htf_4h_bars_since_structure` | (T - confirmation_time of the latest 4h BOS / CHoCH) / 4h candle length | Empty when no 4h BOS / CHoCH was confirmed at or before T. Empty on 4h and above. | 5m, 15m, 1h |
| `htf_4h_range_position` | position of P in the high-low range of the last 20 closed 4h candles (LONG: (P - low) / range; SHORT: (high - P) / range) | Empty unless the 20 most recent 4h candles closed at or before T are gap-free and the newest closed within one candle of T. Empty when the range is zero. Empty on 4h and above. | 5m, 15m, 1h |

The two higher timeframes are registered as separate features, so each has its own eligible
timeframes: a feature built from 1h data cannot be judged on 1h itself.

## Scope declarations

### Timeframes

| `timeframe_scope` | Rule |
|---|---|
| `CROSS_TIMEFRAME` | needs at least two eligible timeframes; the declared relationship must be shown on at least two of them |
| `TIMEFRAME_SPECIFIC` | the declared relationship must be shown on **every** declared timeframe; "at least one" is not allowed |

- `eligible_timeframes` is a subset of 5m, 15m and 1h. 4h is never eligible.
- An ineligible timeframe is never used to reject a feature, and never to support it.
- A timeframe with fewer than 300 resolved trades is NOT_EVALUABLE: it neither supports nor
  rejects.

### Direction

| `direction_scope` | Rule |
|---|---|
| `DIRECTION_AGNOSTIC` | judged on LONG and SHORT pooled. Agreement between the two is reported as CONSISTENT (stronger evidence), MIXED (weaker) or OPPOSED. OPPOSED blocks the direction-agnostic reading |
| `DIRECTION_SPECIFIC` | judged within one declared direction only, with the 300-trade minimum applied inside that direction. The verdict carries the qualifier `DIRECTION_SPECIFIC` |

A relationship can be direction-specific in only two ways:

1. **Register.** It was declared so in the register, with direction and sign, before outcomes.
2. **Route 2.** A direction-agnostic feature shows the relationship in exploration **and** in
   development, each on its own, in the same direction and with the same sign, and that
   direction and sign are written into the preregistration before confirmation is opened.

Once confirmation is opened, scope, direction and sign cannot change and no new
direction-specific hypothesis can be created. A direction-specific finding must still pass
every chronological, multiple-testing, cost, stability and confirmation requirement. No
separate LONG or SHORT filter is created from any result.

### Multiple-testing family

Every direction-agnostic feature is measured pooled, LONG only and SHORT only on each eligible
timeframe; a feature declared direction-specific is measured in its declared direction only.
That is 423 tests for the current register, and nothing else is in the
family.

## As-of rules and look-ahead protection

- A candle is used only if its close time is at or before T. A higher-timeframe candle is used
  only once it has closed; the newest one must have closed within one candle of T.
- A structure event, sweep, gap or order block is used only through rows fixed at or before T.
- Stored tables pass through `feature_view`, which removes every column that describes what
  happened after the row was created. Those columns are not present when a formula runs:

| Table | Removed columns |
|---|---|
| setups | `status`, `entry_touch_time`, `entry_through_time`, `bars_to_entry`, `sl_reached_on_entry_candle`, `end_time`, `end_reason` |
| fvg | `status`, `first_touch_time`, `bars_to_first_touch`, `full_fill_time`, `bars_to_full_fill`, `filled_by_close`, `max_penetration`, `fill_percentage`, `end_time`, `end_reason` |
| ob | `status`, `first_touch_time`, `bars_to_first_touch`, `full_penetration_time`, `max_penetration`, `penetration_percentage`, `end_time`, `end_reason`, `bars_to_end` |
| liquidity levels | `status`, `end_time`, `end_reason` |
| Phase 8 trades | the whole table; it is not a feature source |

- **Liquidity levels as of T.** The level state comes from the locked Phase 4 function
  `levels_as_of(levels, T)`, which rebuilds the table as it was known at T. The formulas read
  only that as-of state and never the final end of a level. A level that ends after T is
  indistinguishable from one that never ends.
- The feature builder takes no trade table and imports nothing from the backtest package.

## Setup-feature dataset (stage 10B)

Built by `smc datasets setup-features` into `data/datasets/setup_features/symbol=BTCUSDT/`:

| File | Content |
|---|---|
| `timeframe=<tf>/features.parquet` | one row per Phase 7 setup: identity columns and the 48 features |
| `coverage.csv` | filled and empty counts per feature and timeframe |
| `feature_register.csv` | the register the dataset was built with |
| `manifest.json` | register hash, columns, counts, source fingerprints, file and value hashes |
| `build.json` | when it was built; kept out of every hash so a rebuild is byte-identical |

Identity columns: `setup_key` (`<symbol>:<timeframe>:<setup_id>`), `symbol`, `timeframe`,
`setup_id`, `anchor_id`, `setup_time`, `direction`, `zone_type`, `segment`. The later join to
Phase 8 outcomes is on `timeframe` and `setup_id`. **The dataset holds no outcome column**, and
the builder reads nothing from the backtest package or from `data/backtests`.

- The setups are rebuilt by the locked setup engine and must equal the stored Phase 7 setups;
  otherwise the build is refused.
- All four timeframes are stored. 4h rows are there for description only; the register keeps
  4h ineligible for every feature.
- An empty value is stored as empty. Nothing is zero-filled, imputed or scaled, and no value
  depends on any other row's future.
- `segment` is derived from `setup_time` alone.

**Freeze.** The manifest records a hash of every file and of every column's values.
`smc datasets verify` (`validate_setup_features`) recomputes them and also checks the register
hash. Later stages must validate the dataset before any outcome is introduced; a dataset or
register that changed after the freeze is refused.

**Audit on stored data.** `smc datasets audit` recomputes real rows and requires all 48 values
to equal the stored row when:

1. every candle after T is removed (truncation);
2. every candle not closed at T is replaced by different prices;
3. every later event and every lifecycle column is rewritten;
4. the setup is created exactly at, just before or just after a higher-timeframe close: the
   stored value equals an independent calculation from candles closed by T, and rewriting the
   candles still open at T changes nothing.

## Exploration analysis (stage 10C)

Run by `smc analysis phase10-exploration` into `data/analysis/phase10/symbol=BTCUSDT/exploration/`:

| File | Content |
|---|---|
| `exploration_features.csv` | all 576 evaluated tests (423 primary multiple-testing family + 4h descriptive) with sample sizes, rank correlations, quintile spreads, 95% whole-anchor bootstrap intervals, and sensitivity stability flags |
| `exploration_quintiles.csv` | per-quintile statistics (mean net R, gross R, median net R, win rate, trade count, lower/upper quantile edges) |
| `exploration_evidence.json` | serialized `Evidence` objects tagged strictly with `segment="EXPLORATION"` |
| `manifest.json` | frozen dataset & register SHA-256 hashes, protocol parameters, setup & test counts, file hashes |
| `report.md` | Markdown summary of exploration findings, candidate features, cross-timeframe consistency, Route 2 candidates, and limitations |

- **Strict chronological isolation.** Only setups with `setup_time < 2023-01-01 UTC` are loaded.
  No outcome from Development, Confirmation, or Forward Holdout is read or joined.
- **Freeze validation.** The dataset and register hashes are validated before backtest outcomes
  are introduced. If either hash differs from the frozen values, execution aborts.
- **Minimum sample.** 300 resolved trades per test required to be evaluable.
- **Whole-anchor bootstrap.** 1,000 resamples with protocol seed 20250101, resampling clusters
  of setups sharing the same anchor event.
- **Sensitivities.** Spread sign stability evaluated across 0, 2, 5, 10 bps fees and 1, 2 bps
  slippage per side.

## Verdict rules (used from stage 10D on)

| Label | Requirement |
|---|---|
| INTERESTING | exploration agrees in sign and development passes its criteria, on the timeframes the scope requires |
| ROBUST | INTERESTING, and the confirmation segment confirms it on those timeframes; for a direction-agnostic feature, LONG and SHORT must not be OPPOSED |
| NOT_SUPPORTED | the declared relationship is not shown where the scope requires it |
| NOT_EVALUABLE | too few resolved trades on the eligible timeframes to decide |

ROBUST describes history only. A verdict is issued only for a relationship in the frozen
preregistration.

## Preregistration and the confirmation guard

- Confirmation cannot be opened without a preregistration, and it can be opened once.
- After it is opened, the preregistration file is frozen: any change to an entry's feature,
  scope, direction or sign, or any added entry, is detected and refused.
- If the feature register changes after the preregistration is written, confirmation is
  refused.

## Tests

| Test (approved list) | Where |
|---|---|
| 1 truncation at T, 2 future tampering, 3 banned columns, 4 higher-timeframe close boundary, 5 hand-built formula cases, 6 missing values | `tests/phase10/test_phase10_features.py` |
| 7 segment boundaries and anchor clustering, 8 exploration-only quantile edges, 9 outcome shuffle, 10 planted effect, 11 preregistration guard, 14 ineligible timeframe and outcome tampering, 15 cross-timeframe, 16 timeframe-specific, 17 fewer than 300 trades, 18 OPPOSED, 19 direction-specific samples, 20 family definition, 21 scope and sign freeze, 22 route protection | `tests/phase10/test_phase10_protocol.py` |
| 12 Phase 1-9 fingerprints | `tests/phase10/test_phase10_locked.py` |
| 13 register completeness and scope validation | `tests/phase10/test_phase10_register.py` |
| stage 10B: dataset contents, missing values, reproducibility, freeze validation, no outcome read, audit, command line | `tests/phase10/test_phase10_dataset.py` |
| stage 10C: exploration analysis, freeze validation, chronological isolation, bootstrap determinism, minimum sample, sensitivities, CLI | `tests/phase10/test_phase10_exploration.py` |

The statistical tools (rank correlation, quantile spread, outcome shuffle, Benjamini-Hochberg,
Holm) exist so that tests 9 and 10 can prove the contracts on synthetic numbers. They have not
been run on any stored outcome.

## Limitations

- No unseen holdout exists in the stored data; only data after the freeze is unseen.
- Fees in R depend on the stop distance, so a feature tied to stop distance can appear to
  predict net R through cost alone. Gross and net R are kept apart for that reason.
- Setups of one anchor overlap; they are kept in one cluster and one segment.
- One symbol, one history, one execution model. Association is not causation and not an edge.

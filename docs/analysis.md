# Phase 9: setup performance analysis

Implemented in [src/smc/analysis/](../src/smc/analysis/). This phase is descriptive research. It
asks which characteristics that a Phase 7 setup already has went with better or worse historical
outcomes in Phase 8.

It changes no rule, adds no filter, optimises nothing and fits no model. It does not build a
strategy. **No group it reports is a validated edge, and nothing in it is a recommendation to
trade or a forecast.**

**Status: LOCKED.** The research conventions below (sample classes, label rules, the 2025-01-01
holdout, the bootstrap, the cost and fill sensitivities) were reviewed and fixed by the human
reviewer. They and the reported results are not to be changed.

## Inputs

Only the stored Phase 8 trade tables under `data/backtests/`. Each row already carries the
Phase 7 facts needed for grouping, so no feature is recalculated:

| Used for | Column (Phase 8 trade table) | Known when |
|---|---|---|
| structure | `confirmation_event` (BOS / CHOCH) | setup creation |
| zone | `zone_type` (FVG / OB / NONE) | setup creation |
| sweep | `has_sweep` | setup creation |
| direction | `direction` | setup creation |
| period, segment | `setup_time` | setup creation |
| target present | `target_price` | setup creation |
| resampling unit | `anchor_id` | setup creation |
| outcome and R | `outcome`, `gross_r`, `net_r`, `fees_r` | after the trade (measured only) |

The run refuses to proceed unless every stored backtest was produced with the locked Phase 8
baseline (`THROUGH` fills, 2 / 5 bps maker / taker, no slippage) over the full history.

## Groups

Four dimensions, each either fixed or left open:

| Dimension | Values |
|---|---|
| structure | BOS, CHOCH |
| zone | FVG, OB, NONE |
| sweep | SWEEP, NO_SWEEP |
| direction | LONG, SHORT |

That gives 108 groups, the complete cube: every single dimension, every pair, every triple and
the full four-way cells. Each is computed for 5m, 15m, 1h and 4h separately, and for a pooled
`ALL` row. A group is named by its fixed values, for example `BOS + SWEEP + FVG`, with the
direction in its own column (`ALL`, `LONG`, `SHORT`).

Nothing beyond these Phase 7 fields is used. A setup with `zone_type = NONE` has no entry and
never becomes a trade; it is counted as a setup.

## Metrics

Every row reports its sample sizes with its rates.

| Column | Meaning |
|---|---|
| `setups` | Phase 7 setups in the group |
| `filled` | setups whose entry was filled |
| `resolved` | filled trades with a definite result: TP, SL or gap exit |
| `tp`, `sl`, `gap_exit` | by outcome |
| `ambiguous` | trades whose intrabar order is unknown |
| `unresolved` | still open at the end of the data, or ended by a data gap |
| `win_rate` | `tp / resolved` |
| `ambiguous_rate` | `ambiguous / filled` |
| `avg_gross_r`, `avg_net_r`, `median_net_r` | over resolved trades |
| `profit_factor` | sum of positive net R / sum of negative net R (absolute) |
| `total_gross_r`, `total_net_r`, `total_fees_r` | over resolved trades |
| `max_drawdown_r` | largest fall of cumulative net R below its running peak, in exit order |
| `no_target_resolved` | resolved trades that had no target |
| `sample_class` | see below |

Ambiguous, still-open and data-gap trades have no R. They are counted in every row and left out
of every R statistic, exactly as in Phase 8. A rate with nothing to divide by is empty, not
zero. Gross and net are always shown side by side, because fees are large in R terms on short
timeframes.

### Sample classes

By resolved trades. These are reporting categories, not tests of significance.

| Resolved trades | Class |
|---|---|
| under 30 | INSUFFICIENT SAMPLE |
| 30 to 99 | LOW SAMPLE |
| 100 to 499 | MODERATE SAMPLE |
| 500 or more | LARGE SAMPLE |

Small groups stay in the tables; they are never deleted.

## Time periods

A period is the **calendar year (UTC) of `setup_time`**, the moment the setup became known. The
exit time is never used to assign a period, so a result cannot move a trade between periods.

## Discovery and holdout

| Segment | Setups |
|---|---|
| DISCOVERY | created before 2025-01-01 |
| HOLDOUT | created on or after 2025-01-01 |
| FULL | all of them |

The boundary is 2025-01-01 00:00 UTC, fixed in `Phase9Config.holdout_start`. It is a
deterministic chronological split and is not tuned.

The holdout is never used to select, rank or label a group. Labels and the ranking are computed
from the discovery segment; the holdout results are reported next to them afterwards. A test
removes every holdout row and checks that no label, rank or discovery value changes.

Where a group has few holdout trades, the available sample is reported as it is, with its
sample class.

**What "unseen" means here.** The holdout is unseen by the Phase 9 discovery, labelling and
ranking process. It is **not** historically unseen by the project as a whole: the earlier
Phase 8 full-history reports already included 2025-2026 data. A holdout result is therefore
weaker evidence than a result on data nobody had looked at.

## Research labels

Assigned per group and timeframe from the **discovery** segment, by fixed rules. They are
descriptive research labels only: not strategy recommendations and not proof of an edge.

A positive result alone never earns INTERESTING or PROMISING. A group gets one of those two
labels only if it meets all five conditions, each measured on the discovery segment:

1. At least 3 calendar years have 30 or more resolved trades.
2. At least two thirds of those years have positive average net R.
3. Total net R stays positive after removing the single best calendar year.
4. Average net R over the whole discovery history is positive.
5. The 95% bootstrap interval for average net R is not entirely below zero.

| Label | Rule |
|---|---|
| INSUFFICIENT SAMPLE | fewer than 30 resolved trades |
| NEGATIVE | average net R is not above zero |
| UNSTABLE | average net R is positive, but any of conditions 1, 2, 3 or 5 fails |
| PROMISING | all five conditions, plus at least 100 resolved trades and the lower end of the bootstrap interval above zero |
| INTERESTING | all five conditions, but short of the two extra PROMISING conditions |

There are no other criteria. The two extra PROMISING conditions are the only difference between
INTERESTING and PROMISING. The distinction is an explicit research convention, not a claim of
profitability.

In condition 4, "full history" means the discovery history only (`setup_time` before
2025-01-01 UTC). The holdout never influences a label, the ranking or any discovery selection.

A group with a positive historical mean that fails condition 5 is labelled UNSTABLE. This does
not occur in the current data, but the rule is fixed so the labelling stays deterministic.

With 108 groups per timeframe examined, some will look good by chance. A PROMISING label means
"worth testing properly later", nothing more.

The stability columns behind the label are kept in the output: `periods_eligible`,
`periods_positive`, `worst_period_avg_net_r`, `best_period_avg_net_r`,
`net_r_without_best_period`.

## Ranking

There is no composite score. `candidates.csv` is sorted by, in order: label (PROMISING first),
discovery sample class (LARGE first), discovery average net R (high first), profit factor (high
first), max drawdown (small first), ambiguous rate (small first). Every one of those values is
in the table.

## Uncertainty

For groups with at least 30 resolved trades, a 95% percentile bootstrap interval for average net
R: 1,000 resamples, seed 20250101, computed for the discovery and full segments.

Whole anchors are resampled, not single rows. Several setups share one BOS / CHoCH and overlap
in time and price, so treating rows as independent would make the interval too narrow.

The interval quantifies historical sampling uncertainty. It does not prove future profitability.

## Baseline comparison

`baseline_comparison.csv` puts each group's full-history average net R next to:

| Baseline | Meaning |
|---|---|
| `all_setups` | every setup, all timeframes pooled |
| `timeframe` | every setup on the same timeframe |
| `direction` | same timeframe and direction (when the group fixes a direction) |
| `structure`, `zone`, `sweep` | same timeframe, only that one dimension fixed |

`vs_<baseline>` is the group's average net R minus the baseline's. It shows whether a
combination did better than its parts, or simply inherited their result.

## Sensitivities (not the baseline)

Both are research scenarios. They are reported apart, change nothing in the baseline tables and
are never used to modify the locked Phase 8 baseline.

**Cost.** Average and total net R at a total round-trip cost of 0, 2, 5 and 10 bps, half charged
on each side, with no slippage. Outcomes do not depend on fees, so this is recomputed from the
stored trades. Its purpose is to show how sensitive a group is to costs, not to pick a
favourable assumption. The locked baseline (2 bps maker, 5 bps taker) is not one of these rows;
it is what every other table uses.

**Fill rule.** The locked Phase 8 engine is re-run in memory with the `TOUCH` rule, and fill
count, expectancy, profit factor and net R are shown next to the locked `THROUGH` values.
Nothing under `data/backtests/` is written.

## Setups without a target

Under the locked stop-only policy a setup without a target cannot win. These setups are included
in every table. `target_summary.csv` shows them apart, by timeframe and direction, and every row
of the main tables carries `no_target_resolved`.

## Not included

- **Market regime (bull / bear / sideways).** The only trend state in the existing data is the
  structure trend before the anchor, which is the same information as BOS / CHoCH plus
  direction. No regime detector exists and none was created.
- **Plots.** The project has no plotting dependency or convention. Tables only.
- **Any strategy, filter, parameter search or model.**

## Output

Stored under `data/analysis/phase9/symbol=BTCUSDT/`:

| File | Content |
|---|---|
| `report.md` | the human-readable report |
| `combination_summary.csv` | every group x timeframe x segment (FULL, DISCOVERY, HOLDOUT), with the bootstrap interval |
| `direction_summary.csv` | the full-history rows arranged as LONG, SHORT, ALL per group |
| `period_summary.csv` | every group x timeframe x calendar year |
| `baseline_comparison.csv` | each group against its baselines |
| `cost_sensitivity.csv` | each group at each round-trip cost |
| `fill_sensitivity.csv` | each group under THROUGH and TOUCH |
| `target_summary.csv` | with and without a target |
| `candidates.csv` | label, discovery metrics, stability, interval, holdout metrics, rank |
| `meta.json` | settings, baseline, counts |

Running twice on the same Phase 8 outputs writes byte-identical files.

## Command

```powershell
smc backtest run                       # Phase 8 first, with the locked baseline
smc analysis phase9                    # all four timeframes
smc analysis phase9 -t 1h -t 4h
smc analysis phase9 --start 2021-01-01 --end 2023-12-31
smc analysis phase9 --skip-fill-sensitivity --output results/phase9
smc analysis phase9 --dry-run
```

| Option | Meaning |
|---|---|
| `--symbol` | must be the configured symbol |
| `--timeframe`, `-t` | repeatable |
| `--start`, `--end` | analyse setups created in the range (UTC, end inclusive) |
| `--output` | output folder (default `data/analysis/phase9`) |
| `--skip-fill-sensitivity` | skip the TOUCH re-run, which replays the whole history |
| `--dry-run` | report without storing |

## No look-ahead and no leakage

- Groups, periods and segments are decided only by facts fixed at setup creation. A test
  rewrites every outcome and exit time and checks that group membership and periods do not
  change.
- Labels use the discovery segment only. A test replaces every holdout outcome and checks that
  the discovery numbers and labels are unchanged.
- The analysis reads stored results and re-runs only the locked Phase 8 engine for the fill
  sensitivity. It recalculates no feature and no setup rule.

## Limitations

- **Many comparisons.** 108 groups per timeframe: apparent winners are expected by chance.
- **Rows are not independent.** Setups of one anchor overlap; totals and drawdowns are sums of
  independent 1R results, not an account.
- **Calendar years are coarse**, and the first (2019) and last years are partial.
- **Thresholds are conventions.** The sample classes, the two-thirds stability share, the
  three-year minimum and the 2025-01-01 holdout boundary are fixed research conventions set by
  the reviewer, not statistical tests.
- **No strategy selection.** Even a group with positive historical expectancy is not a
  validated strategy. Phase 9 creates no entry filter, no stop or target rule and no model
  feature, tunes no parameter and changes nothing in Phase 7 or Phase 8.
- **One symbol, one history, one set of execution assumptions.**
- **Descriptive only.** Nothing here has been validated out of sample.

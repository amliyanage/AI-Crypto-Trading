"""Phase 9: which existing setup characteristics went with better or worse historical outcomes.

Descriptive research only. It reads the stored Phase 8 trade tables, groups them by facts that
were fixed when each setup was created, and measures what happened. It changes no rule, adds no
filter, fits no model and selects no strategy.

Grouping uses only Phase 7 facts known at setup time:

    structure   BOS / CHOCH              (confirmation_event)
    zone        FVG / OB / NONE          (zone_type)
    sweep       SWEEP / NO_SWEEP         (has_sweep)
    direction   LONG / SHORT
    timeframe   5m / 15m / 1h / 4h, plus a pooled "ALL" row
    period      calendar year (UTC) of setup_time
    segment     DISCOVERY before the holdout date, HOLDOUT from it on

Outcomes (TP, SL, R, ...) come from Phase 8 and are only ever measured, never used to group.

Many groups are examined, so some will look good by chance. Research labels (NEGATIVE,
INTERESTING, PROMISING, UNSTABLE, INSUFFICIENT SAMPLE) are assigned from the DISCOVERY segment
only, by the rules in `research_label`. They are not a validation and not a recommendation.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from smc.backtest.engine import compute_backtest, read_summary, read_trades
from smc.backtest.models import (
    AMBIGUOUS_INTRABAR,
    DATA_GAP,
    END_OF_DATA,
    FILL_THROUGH,
    FILL_TOUCH,
    FILLED,
    GAP_EXIT,
    LONG,
    RESOLVED,
    SHORT,
    SL,
    TP,
    BacktestConfig,
    backtests_dir,
)
from smc.config import Settings
from smc.timeutils import parse_date_bound, to_ms

ANY = "ANY"
ALL = "ALL"
BOS, CHOCH = "BOS", "CHOCH"
FVG, OB, NONE = "FVG", "OB", "NONE"
SWEEP, NO_SWEEP = "SWEEP", "NO_SWEEP"

STRUCTURES = (ANY, BOS, CHOCH)
ZONES = (ANY, FVG, OB, NONE)
SWEEPS = (ANY, SWEEP, NO_SWEEP)
DIRECTIONS = (ALL, LONG, SHORT)

FULL, DISCOVERY, HOLDOUT = "FULL", "DISCOVERY", "HOLDOUT"
SEGMENTS = (FULL, DISCOVERY, HOLDOUT)

INSUFFICIENT_SAMPLE = "INSUFFICIENT SAMPLE"
LOW_SAMPLE = "LOW SAMPLE"
MODERATE_SAMPLE = "MODERATE SAMPLE"
LARGE_SAMPLE = "LARGE SAMPLE"

NEGATIVE = "NEGATIVE"
INTERESTING = "INTERESTING"
PROMISING = "PROMISING"
UNSTABLE = "UNSTABLE"
LABEL_ORDER = (PROMISING, INTERESTING, UNSTABLE, NEGATIVE, INSUFFICIENT_SAMPLE)
SAMPLE_ORDER = (LARGE_SAMPLE, MODERATE_SAMPLE, LOW_SAMPLE, INSUFFICIENT_SAMPLE)

# The locked Phase 8 baseline. Phase 9 refuses to analyse results produced with anything else.
BASELINE = BacktestConfig(FILL_THROUGH, 2.0, 5.0, 0.0, 0.0)

KEY_COLUMNS = ["timeframe", "group", "structure", "zone", "sweep", "direction", "level"]
METRIC_COLUMNS = [
    "setups",
    "filled",
    "resolved",
    "tp",
    "sl",
    "gap_exit",
    "ambiguous",
    "unresolved",
    "win_rate",
    "ambiguous_rate",
    "avg_gross_r",
    "avg_net_r",
    "median_net_r",
    "profit_factor",
    "total_gross_r",
    "total_net_r",
    "total_fees_r",
    "max_drawdown_r",
    "no_target_resolved",
    "sample_class",
]


@dataclass(frozen=True)
class Phase9Config:
    """Reporting conventions. None of them changes a setup, a trade or a Phase 8 result.

    holdout_start            setups created on or after this UTC date form the HOLDOUT segment
    bootstrap_resamples      resamples for the expectancy interval
    bootstrap_seed           fixed seed, so the interval is reproducible
    cost_levels_bps          total round-trip cost levels for the cost sensitivity (half per side)
    min_resolved             below this a group is INSUFFICIENT SAMPLE
    moderate_resolved        from here MODERATE SAMPLE
    large_resolved           from here LARGE SAMPLE
    min_stable_periods       years with min_resolved+ trades needed to judge stability
    stable_positive_share    share of those years that must be positive
    """

    holdout_start: str = "2025-01-01"
    bootstrap_resamples: int = 1000
    bootstrap_seed: int = 20250101
    cost_levels_bps: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0)
    min_resolved: int = 30
    moderate_resolved: int = 100
    large_resolved: int = 500
    min_stable_periods: int = 3
    stable_positive_share: float = 2 / 3

    @property
    def holdout_start_ms(self) -> int:
        return parse_date_bound(self.holdout_start)


def sample_class(resolved: int, config: Phase9Config | None = None) -> str:
    """Reporting category by number of resolved trades. Not a test of significance."""
    config = config or Phase9Config()
    if resolved < config.min_resolved:
        return INSUFFICIENT_SAMPLE
    if resolved < config.moderate_resolved:
        return LOW_SAMPLE
    if resolved < config.large_resolved:
        return MODERATE_SAMPLE
    return LARGE_SAMPLE


def period_segment(year: int, config: Phase9Config | None = None) -> str:
    """Which segment a calendar year belongs to: DISCOVERY, HOLDOUT, or MIXED if it spans both."""
    config = config or Phase9Config()
    cut = config.holdout_start_ms
    if parse_date_bound(f"{year}-01") >= cut:
        return HOLDOUT
    if parse_date_bound(f"{year}-12", end=True) <= cut:
        return DISCOVERY
    return "MIXED"


def group_name(structure: str, zone: str, sweep: str) -> str:
    """'BOS + SWEEP + FVG', 'CHOCH + OB', 'NO_SWEEP', ... or 'ALL' when nothing is fixed."""
    parts = [value for value in (structure, sweep, zone) if value != ANY]
    return " + ".join(parts) if parts else ALL


def group_keys() -> list[tuple[str, str, str, str]]:
    """Every (structure, zone, sweep, direction) combination, in a fixed order."""
    return list(product(STRUCTURES, ZONES, SWEEPS, DIRECTIONS))


class Trades:
    """Stored Phase 8 trades as arrays, ordered by exit time so subsets keep that order."""

    def __init__(self, trades: pd.DataFrame, timeframes: list[str], config: Phase9Config) -> None:
        self.timeframes = list(timeframes)
        codes = {name: index for index, name in enumerate(self.timeframes)}
        tf_code = trades["timeframe"].map(codes).to_numpy(dtype="int64")
        exit_ms = np.where(
            trades["exit_time"].isna(),
            np.iinfo("int64").max,
            to_ms(trades["exit_time"].fillna(pd.Timestamp(0, tz="UTC"))),
        )
        order = np.lexsort((trades["setup_id"].to_numpy(), tf_code, exit_ms))
        trades = trades.iloc[order].reset_index(drop=True)
        self.frame = trades
        self.count = len(trades)
        self.tf_code = tf_code[order]
        outcome = trades["outcome"].to_numpy(dtype=object)
        self.filled = np.isin(outcome, FILLED)
        self.resolved = np.isin(outcome, RESOLVED)
        self.tp = outcome == TP
        self.sl = outcome == SL
        self.gap_exit = outcome == GAP_EXIT
        self.ambiguous = outcome == AMBIGUOUS_INTRABAR
        self.unresolved = np.isin(outcome, (END_OF_DATA, DATA_GAP))
        self.gross = trades["gross_r"].to_numpy(dtype="float64")
        self.net = trades["net_r"].to_numpy(dtype="float64")
        self.fees = trades["fees_r"].to_numpy(dtype="float64")
        self.no_target = trades["target_price"].isna().to_numpy()
        # cost per basis point of round-trip cost, in R (half charged on each side)
        notional = trades["entry_price"].to_numpy() + trades["exit_price"].to_numpy()
        self.cost_per_bp = notional / 2 / 10_000 / trades["risk"].to_numpy()
        # setup-time facts used for grouping
        self.structure = trades["confirmation_event"].to_numpy(dtype=object)
        self.zone = trades["zone_type"].to_numpy(dtype=object)
        self.sweep = np.where(trades["has_sweep"].to_numpy(dtype=bool), SWEEP, NO_SWEEP)
        self.direction = trades["direction"].to_numpy(dtype=object)
        setup_ms = to_ms(trades["setup_time"])
        self.year = trades["setup_time"].dt.year.to_numpy(dtype="int64")
        self.holdout = setup_ms >= config.holdout_start_ms
        # rows of one anchor are not independent: the anchor is the resampling unit
        self.cluster = self.tf_code * 10_000_000 + trades["anchor_id"].to_numpy(dtype="int64")

    def mask(self, timeframe: str, structure: str, zone: str, sweep: str, direction: str):
        keep = np.ones(self.count, dtype=bool)
        if timeframe != ALL:
            keep &= self.tf_code == self.timeframes.index(timeframe)
        if structure != ANY:
            keep &= self.structure == structure
        if zone != ANY:
            keep &= self.zone == zone
        if sweep != ANY:
            keep &= self.sweep == sweep
        if direction != ALL:
            keep &= self.direction == direction
        return keep

    def segment(self, name: str) -> np.ndarray:
        if name == DISCOVERY:
            return ~self.holdout
        if name == HOLDOUT:
            return self.holdout
        return np.ones(self.count, dtype=bool)


def _drawdown(net: np.ndarray) -> float:
    """Largest distance below the running peak of cumulative R, the curve starting at zero."""
    if len(net) == 0:
        return 0.0
    cumulative = np.cumsum(net)
    peak = np.maximum(np.maximum.accumulate(cumulative), 0.0)
    return float((peak - cumulative).max())


def metrics(
    data: Trades, keep: np.ndarray, config: Phase9Config, net: np.ndarray | None = None
) -> dict:
    """Counts and R statistics of the selected rows.

    Ambiguous, still-open and data-gap trades have no R: they are counted, and left out of every
    R statistic, exactly as in Phase 8. A rate is None, not zero, when there is nothing to
    divide by. `net` replaces the stored net R (used for the cost sensitivity).
    """
    net = data.net if net is None else net
    done = keep & data.resolved
    resolved = int(done.sum())
    filled = int((keep & data.filled).sum())
    ambiguous = int((keep & data.ambiguous).sum())
    tp = int((keep & data.tp).sum())
    result = {
        "setups": int(keep.sum()),
        "filled": filled,
        "resolved": resolved,
        "tp": tp,
        "sl": int((keep & data.sl).sum()),
        "gap_exit": int((keep & data.gap_exit).sum()),
        "ambiguous": ambiguous,
        "unresolved": int((keep & data.unresolved).sum()),
        "win_rate": tp / resolved if resolved else None,
        "ambiguous_rate": ambiguous / filled if filled else None,
        "avg_gross_r": None,
        "avg_net_r": None,
        "median_net_r": None,
        "profit_factor": None,
        "total_gross_r": 0.0,
        "total_net_r": 0.0,
        "total_fees_r": 0.0,
        "max_drawdown_r": 0.0,
        "no_target_resolved": int((done & data.no_target).sum()),
        "sample_class": sample_class(resolved, config),
    }
    if resolved:
        values = net[done]
        gains, losses = float(values[values > 0].sum()), float(-values[values < 0].sum())
        result.update(
            avg_gross_r=float(data.gross[done].mean()),
            avg_net_r=float(values.mean()),
            median_net_r=float(np.median(values)),
            profit_factor=gains / losses if losses > 0 else None,
            total_gross_r=float(data.gross[done].sum()),
            total_net_r=float(values.sum()),
            total_fees_r=float(data.fees[done].sum()),
            max_drawdown_r=_drawdown(values),
        )
    return result


def bootstrap_interval(
    net: np.ndarray, cluster: np.ndarray, resamples: int, seed: list[int]
) -> tuple[float, float] | tuple[None, None]:
    """95% percentile interval for mean net R, resampling whole anchors with replacement.

    Rows that share an anchor (the same BOS / CHoCH) overlap in time and price, so they are
    resampled together. The seed is fixed, so the interval is reproducible. It describes
    sampling variation in this history; it says nothing about the future.
    """
    if len(net) == 0:
        return None, None
    _, inverse = np.unique(cluster, return_inverse=True)
    sums = np.bincount(inverse, weights=net)
    counts = np.bincount(inverse).astype("float64")
    size = len(sums)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    means = []
    chunk = max(1, 2_000_000 // size)
    for start in range(0, resamples, chunk):
        picks = rng.integers(0, size, size=(min(chunk, resamples - start), size))
        means.append(sums[picks].sum(axis=1) / counts[picks].sum(axis=1))
    low, high = np.percentile(np.concatenate(means), [2.5, 97.5])
    return float(low), float(high)


def research_label(discovery: dict, stability: dict, ci_low: float | None,
                   ci_high: float | None, config: Phase9Config | None = None) -> str:
    """Research label from the DISCOVERY segment only. A description, not a validation.

    Every input is a discovery-segment value; no holdout value is passed in.

    INSUFFICIENT SAMPLE  fewer than min_resolved resolved trades
    NEGATIVE             average net R is not above zero
    INTERESTING or PROMISING only when all five conditions hold:
        1. at least min_stable_periods calendar years have min_resolved+ resolved trades
        2. at least stable_positive_share of those years have positive average net R
        3. total net R stays positive without the single best calendar year
        4. average net R over the whole discovery history is positive
        5. the 95% bootstrap interval for average net R is not entirely below zero
    UNSTABLE             positive overall, but one of the conditions above fails
    PROMISING            all five, plus at least moderate_resolved resolved trades and the lower
                         end of the bootstrap interval above zero
    INTERESTING          all five, but short of the two extra PROMISING conditions
    """
    config = config or Phase9Config()
    if discovery["resolved"] < config.min_resolved:
        return INSUFFICIENT_SAMPLE
    if not (discovery["avg_net_r"] is not None and discovery["avg_net_r"] > 0):
        return NEGATIVE
    eligible, positive = stability["periods_eligible"], stability["periods_positive"]
    if (
        eligible < config.min_stable_periods
        or positive / eligible < config.stable_positive_share
        or stability["net_r_without_best_period"] <= 0
        or ci_high is None
        or ci_high < 0
    ):
        return UNSTABLE
    if (
        discovery["resolved"] >= config.moderate_resolved
        and ci_low is not None
        and ci_low > 0
    ):
        return PROMISING
    return INTERESTING


@dataclass
class Phase9Result:
    combination_summary: pd.DataFrame
    period_summary: pd.DataFrame
    baseline_comparison: pd.DataFrame
    cost_sensitivity: pd.DataFrame
    fill_sensitivity: pd.DataFrame
    target_summary: pd.DataFrame
    candidates: pd.DataFrame
    meta: dict

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "combination_summary": self.combination_summary,
            "direction_summary": direction_summary(self.combination_summary),
            "period_summary": self.period_summary,
            "baseline_comparison": self.baseline_comparison,
            "cost_sensitivity": self.cost_sensitivity,
            "fill_sensitivity": self.fill_sensitivity,
            "target_summary": self.target_summary,
            "candidates": self.candidates,
        }


def direction_summary(combination_summary: pd.DataFrame) -> pd.DataFrame:
    """Full-history rows arranged so LONG, SHORT and ALL of one group sit together."""
    full = combination_summary[combination_summary["segment"] == FULL]
    order = {name: index for index, name in enumerate((LONG, SHORT, ALL))}
    full = full.assign(_order=full["direction"].map(order), _row=np.arange(len(full)))
    keys = ["timeframe", "structure", "zone", "sweep"]
    first = full.groupby(keys, sort=False)["_row"].transform("min")
    full = full.assign(_first=first).sort_values(["_first", "_order"], kind="stable")
    return full.drop(columns=["_order", "_row", "_first", "segment"]).reset_index(drop=True)


def _keys(timeframe: str, structure: str, zone: str, sweep: str, direction: str) -> dict:
    level = sum(value != ANY for value in (structure, zone, sweep)) + (direction != ALL)
    return {
        "timeframe": timeframe,
        "group": group_name(structure, zone, sweep),
        "structure": structure,
        "zone": zone,
        "sweep": sweep,
        "direction": direction,
        "level": level,
    }


def analyse(
    trades: pd.DataFrame,
    timeframes: list[str],
    config: Phase9Config | None = None,
    *,
    touch_trades: pd.DataFrame | None = None,
) -> Phase9Result:
    """Build every Phase 9 table from Phase 8 trade tables.

    trades: stored Phase 8 trades of the listed timeframes, under the locked baseline.
    touch_trades: the same setups backtested with the TOUCH fill rule, for the fill sensitivity
        (omit to skip it).
    """
    config = config or Phase9Config()
    data = Trades(trades, timeframes, config)
    scopes = [*timeframes, ALL] if len(timeframes) > 1 else list(timeframes)
    combos = group_keys()
    years = sorted(set(data.year.tolist()))

    summary_rows, period_rows, cost_rows, candidate_rows = [], [], [], []
    full_metrics: dict[tuple, dict] = {}
    for scope_index, timeframe in enumerate(scopes):
        for combo_index, (structure, zone, sweep, direction) in enumerate(combos):
            keys = _keys(timeframe, structure, zone, sweep, direction)
            keep = data.mask(timeframe, structure, zone, sweep, direction)
            by_segment, intervals = {}, {}
            for segment_index, segment in enumerate(SEGMENTS):
                part = keep & data.segment(segment)
                by_segment[segment] = metrics(data, part, config)
                low = high = None
                if segment != HOLDOUT and by_segment[segment]["resolved"] >= config.min_resolved:
                    done = part & data.resolved
                    low, high = bootstrap_interval(
                        data.net[done],
                        data.cluster[done],
                        config.bootstrap_resamples,
                        [config.bootstrap_seed, scope_index, combo_index, segment_index],
                    )
                intervals[segment] = (low, high)
                summary_rows.append(
                    {**keys, "segment": segment, **by_segment[segment],
                     "avg_net_r_ci_low": low, "avg_net_r_ci_high": high}
                )
            full_metrics[(timeframe, structure, zone, sweep, direction)] = by_segment[FULL]

            # calendar years of setup_time
            eligible = positive = 0
            best_total, yearly_avgs = None, []
            for year in years:
                in_year = keep & (data.year == year)
                row = metrics(data, in_year, config)
                period_rows.append(
                    {**keys, "period": year, "segment": period_segment(year, config), **row}
                )
                in_discovery = metrics(data, in_year & ~data.holdout, config)
                if in_discovery["resolved"] >= config.min_resolved:
                    eligible += 1
                    positive += int(in_discovery["avg_net_r"] > 0)
                    yearly_avgs.append(in_discovery["avg_net_r"])
                if in_discovery["resolved"]:
                    total = in_discovery["total_net_r"]
                    best_total = total if best_total is None else max(best_total, total)
            discovery = by_segment[DISCOVERY]
            stability = {
                "periods_eligible": eligible,
                "periods_positive": positive,
                "worst_period_avg_net_r": min(yearly_avgs) if yearly_avgs else None,
                "best_period_avg_net_r": max(yearly_avgs) if yearly_avgs else None,
                "net_r_without_best_period": discovery["total_net_r"] - (best_total or 0.0),
            }
            label = research_label(discovery, stability, *intervals[DISCOVERY], config)
            holdout, full = by_segment[HOLDOUT], by_segment[FULL]
            candidate_rows.append(
                {
                    **keys,
                    "label": label,
                    **{f"discovery_{name}": discovery[name] for name in (
                        "setups", "resolved", "sample_class", "win_rate", "avg_gross_r",
                        "avg_net_r", "median_net_r", "profit_factor", "total_net_r",
                        "max_drawdown_r", "ambiguous_rate")},
                    "discovery_ci_low": intervals[DISCOVERY][0],
                    "discovery_ci_high": intervals[DISCOVERY][1],
                    **stability,
                    **{f"holdout_{name}": holdout[name] for name in (
                        "resolved", "sample_class", "win_rate", "avg_gross_r", "avg_net_r",
                        "profit_factor", "total_net_r")},
                    **{f"full_{name}": full[name] for name in (
                        "resolved", "avg_net_r", "profit_factor", "total_net_r")},
                }
            )

            # cost sensitivity: a round-trip cost in bps, half on each side, slippage 0
            for cost in config.cost_levels_bps:
                net = data.gross - cost * data.cost_per_bp
                row = metrics(data, keep, config, net=net)
                cost_rows.append(
                    {**keys, "round_trip_cost_bps": cost,
                     **{name: row[name] for name in (
                         "resolved", "sample_class", "win_rate", "avg_gross_r", "avg_net_r",
                         "profit_factor", "total_net_r", "max_drawdown_r")}}
                )

    combination_summary = _frame(summary_rows)
    candidates = _rank(_frame(candidate_rows))
    result = Phase9Result(
        combination_summary=combination_summary,
        period_summary=_frame(period_rows),
        baseline_comparison=_baselines(full_metrics, scopes, combos),
        cost_sensitivity=_frame(cost_rows),
        fill_sensitivity=_fill_sensitivity(data, touch_trades, timeframes, scopes, combos, config),
        target_summary=_target_summary(data, scopes, config),
        candidates=candidates,
        meta={
            "config": asdict(config),
            "baseline": asdict(BASELINE),
            "timeframes": list(timeframes),
            "setups": int(data.count),
            "groups_per_timeframe": len(combos),
            "groups_examined": len(combos) * len(scopes),
            "periods": years,
            "holdout_start": config.holdout_start,
            "label_counts": {
                str(label): int(count)
                for label, count in candidates["label"].value_counts().sort_index().items()
            },
        },
    )
    return result


def _frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for name in frame.columns:
        if frame[name].dtype == object and name not in (
            "timeframe", "group", "structure", "zone", "sweep", "direction", "segment",
            "sample_class", "label", "fill_rule", "has_target", "baseline",
            "discovery_sample_class", "holdout_sample_class",
        ):
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


def _rank(candidates: pd.DataFrame) -> pd.DataFrame:
    """Order candidates by a documented sort, not a score. Every raw metric stays visible.

    Sort keys, in order: research label (PROMISING first), discovery sample class (LARGE first),
    discovery expectancy (high first), profit factor (high first), max drawdown (small first),
    ambiguous rate (small first). Ties keep the fixed group order.
    """
    frame = candidates.copy()
    frame["_label"] = frame["label"].map({name: i for i, name in enumerate(LABEL_ORDER)})
    frame["_sample"] = frame["discovery_sample_class"].map(
        {name: i for i, name in enumerate(SAMPLE_ORDER)}
    )
    frame["_expectancy"] = -frame["discovery_avg_net_r"].fillna(-np.inf)
    frame["_factor"] = -frame["discovery_profit_factor"].fillna(-np.inf)
    frame = frame.sort_values(
        ["_label", "_sample", "_expectancy", "_factor", "discovery_max_drawdown_r",
         "discovery_ambiguous_rate"],
        kind="stable",
    ).reset_index(drop=True)
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    return frame.drop(columns=["_label", "_sample", "_expectancy", "_factor"])


def _baselines(full_metrics: dict, scopes: list[str], combos: list[tuple]) -> pd.DataFrame:
    """Each group's full-history expectancy next to the baselines it should be judged against."""

    def of(timeframe, structure=ANY, zone=ANY, sweep=ANY, direction=ALL):
        return full_metrics.get((timeframe, structure, zone, sweep, direction))

    pooled = scopes[-1]  # ALL when several timeframes are analysed, else the only timeframe
    rows = []
    for timeframe in scopes:
        for structure, zone, sweep, direction in combos:
            own = of(timeframe, structure, zone, sweep, direction)
            references = {
                "all_setups": of(pooled),
                "timeframe": of(timeframe),
                "direction": of(timeframe, direction=direction) if direction != ALL else None,
                "structure": of(timeframe, structure=structure) if structure != ANY else None,
                "zone": of(timeframe, zone=zone) if zone != ANY else None,
                "sweep": of(timeframe, sweep=sweep) if sweep != ANY else None,
            }
            row = {
                **_keys(timeframe, structure, zone, sweep, direction),
                "resolved": own["resolved"],
                "sample_class": own["sample_class"],
                "avg_net_r": own["avg_net_r"],
                "avg_gross_r": own["avg_gross_r"],
            }
            for name, reference in references.items():
                value = None if reference is None else reference["avg_net_r"]
                row[f"{name}_resolved"] = None if reference is None else reference["resolved"]
                row[f"{name}_avg_net_r"] = value
                row[f"vs_{name}"] = (
                    None if value is None or own["avg_net_r"] is None
                    else own["avg_net_r"] - value
                )
            rows.append(row)
    return _frame(rows)


def _fill_sensitivity(data, touch_trades, timeframes, scopes, combos, config) -> pd.DataFrame:
    columns = ("setups", "filled", "resolved", "sample_class", "win_rate", "avg_gross_r",
               "avg_net_r", "profit_factor", "total_net_r", "ambiguous")
    if touch_trades is None:
        return pd.DataFrame(columns=[*KEY_COLUMNS, "fill_rule", *columns])
    touch = Trades(touch_trades, timeframes, config)
    rows = []
    for timeframe in scopes:
        for structure, zone, sweep, direction in combos:
            keys = _keys(timeframe, structure, zone, sweep, direction)
            for rule, source in ((FILL_THROUGH, data), (FILL_TOUCH, touch)):
                row = metrics(source, source.mask(timeframe, structure, zone, sweep, direction),
                              config)
                rows.append({**keys, "fill_rule": rule, **{name: row[name] for name in columns}})
    return _frame(rows)


def _target_summary(data: Trades, scopes: list[str], config: Phase9Config) -> pd.DataFrame:
    """Setups with and without a target, per timeframe and direction (Phase 8 stop-only policy)."""
    rows = []
    for timeframe in scopes:
        for direction in DIRECTIONS:
            keep = data.mask(timeframe, ANY, ANY, ANY, direction) & (data.zone != NONE)
            for label, part in (("yes", keep & ~data.no_target), ("no", keep & data.no_target)):
                rows.append(
                    {"timeframe": timeframe, "direction": direction, "has_target": label,
                     **metrics(data, part, config)}
                )
    return _frame(rows)


# --- reading Phase 8 outputs, running the fill sensitivity, storing the analysis ---------------


class BaselineMismatch(RuntimeError):
    """The stored Phase 8 results were not produced with the locked baseline assumptions."""


def load_baseline_trades(
    settings: Settings, timeframes: list[str], backtest_root: Path | None = None
) -> pd.DataFrame:
    """Read the stored Phase 8 trade tables, checking they were made with the locked baseline."""
    root = backtest_root or backtests_dir(settings)
    frames = []
    for timeframe in timeframes:
        summary = read_summary(root, settings.symbol, timeframe)
        if summary is None:
            raise FileNotFoundError(
                f"No stored backtest for {settings.symbol} {timeframe} under {root}. "
                "Run `smc backtest run` first."
            )
        if summary["config"] != asdict(BASELINE):
            raise BaselineMismatch(
                f"The stored {timeframe} backtest used {summary['config']}, not the locked "
                f"baseline {asdict(BASELINE)}. Re-run `smc backtest run` with the baseline."
            )
        if summary.get("range_start_ms") is not None or summary.get("range_end_ms") is not None:
            raise BaselineMismatch(
                f"The stored {timeframe} backtest covers a date range only. Phase 9 needs the "
                "full history; re-run `smc backtest run` without --start / --end."
            )
        frames.append(read_trades(root, settings.symbol, timeframe))
    return pd.concat(frames, ignore_index=True)


def _in_range(trades: pd.DataFrame, start_ms: int | None, end_ms: int | None) -> pd.DataFrame:
    """Keep setups created in [start, end). Selection is by setup time, never by outcome."""
    created = to_ms(trades["setup_time"])
    keep = np.ones(len(trades), dtype=bool)
    if start_ms is not None:
        keep &= created >= start_ms
    if end_ms is not None:
        keep &= created < end_ms
    return trades.loc[keep].reset_index(drop=True)


def compute_phase9(
    settings: Settings,
    timeframes: list[str],
    config: Phase9Config | None = None,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    fill_sensitivity: bool = True,
    backtest_root: Path | None = None,
) -> Phase9Result:
    """Run the Phase 9 analysis on the stored Phase 8 results.

    The fill sensitivity re-runs the locked Phase 8 engine in memory with the TOUCH rule; nothing
    under data/backtests is written. A date range selects setups by their creation time.
    """
    config = config or Phase9Config()
    trades = _in_range(load_baseline_trades(settings, timeframes, backtest_root), start_ms, end_ms)
    touch = None
    if fill_sensitivity:
        touch_config = BacktestConfig(
            FILL_TOUCH, BASELINE.maker_fee_bps, BASELINE.taker_fee_bps, 0.0, 0.0
        )
        touch = pd.concat(
            [compute_backtest(settings, name, touch_config).trades for name in timeframes],
            ignore_index=True,
        )
        touch = _in_range(touch, start_ms, end_ms)
    result = analyse(trades, timeframes, config, touch_trades=touch)
    result.meta.update(
        symbol=settings.symbol, range_start_ms=start_ms, range_end_ms=end_ms,
        fill_sensitivity=fill_sensitivity,
    )
    return result


def analysis_dir(settings: Settings, output_dir: Path | None = None) -> Path:
    root = output_dir or Path(settings.paths.features_dir).parent / "analysis" / "phase9"
    return Path(root) / f"symbol={settings.symbol}"


def write_phase9(result: Phase9Result, directory: Path, report: str) -> None:
    """Write the tables as CSV, the report as Markdown and the run details as JSON."""
    directory.mkdir(parents=True, exist_ok=True)

    def write(name: str, text: str) -> None:
        tmp = directory / (name + ".tmp")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, directory / name)

    for name, table in result.tables().items():
        write(f"{name}.csv", table.to_csv(index=False, float_format="%.10g", lineterminator="\n"))
    write("report.md", report)
    write("meta.json", json.dumps(result.meta, indent=2, sort_keys=True) + "\n")

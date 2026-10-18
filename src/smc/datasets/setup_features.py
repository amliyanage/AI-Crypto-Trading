"""Phase 10 setup-time features: the registered formulas, computed as of setup creation.

One row per Phase 7 setup, one column per registered feature. Every value uses only facts known
at T, the setup's creation_time (see `smc.datasets.register` for the definitions).

How look-ahead is kept out
--------------------------
* Stored tables pass through `feature_view` first, so columns that describe what happened after
  a row was created (statuses, touch and fill times, end times) are not present at all.
* Candles are used only up to the anchor break candle, whose close is T.
* Structure events, sweeps, gaps and order blocks are read through rows fixed at or before T.
* Liquidity levels are taken from the locked `levels_as_of(levels, T)`, which rebuilds the level
  table as it was known at T. The formulas read only that as-of state; nothing here reads the
  final end of a level.
* A higher-timeframe candle is used only if it closed at or before T.

Nothing here reads an outcome. The function takes no trade table.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from smc.datasets.register import FEATURE_NAMES, HIGHER_TIMEFRAMES, feature_view
from smc.features.liquidity import ACTIVE, BSL, EQUAL_HIGH, EQUAL_LOW, SSL, levels_as_of
from smc.features.ob import prepare_ob_candles
from smc.features.setups import LONG, ZONE_FVG, ZONE_NONE, ZONE_OB
from smc.features.structure import BOS, BULLISH, CHOCH, INTERNAL_BREAK, detect_structure
from smc.features.structure import NONE as NO_TREND
from smc.features.swings import SwingConfig
from smc.timeutils import from_ms, interval_ms

KEY_COLUMNS = ["setup_id", "anchor_id", "timeframe", "direction", "zone_type", "creation_time"]
SHORT_WINDOW, LONG_WINDOW = 20, 100
_LEVEL_BATCH = 400  # setup instants handled per pool of candidate levels
_NAN = float("nan")


@dataclass(frozen=True)
class HigherTimeframe:
    """Candles and structure events of one higher timeframe."""

    timeframe: str
    candles: pd.DataFrame
    structure: pd.DataFrame


def higher_timeframe(
    candles: pd.DataFrame,
    timeframe: str,
    swing_config: SwingConfig | None = None,
    *,
    as_of_ms: int | None = None,
) -> HigherTimeframe:
    """Trusted candles of a higher timeframe and the locked structure engine's events on them."""
    open_ms, open_, high, low, close, _ = prepare_ob_candles(candles, timeframe, as_of_ms=as_of_ms)
    trusted = pd.DataFrame(
        {"open_time": from_ms(open_ms), "open": open_, "high": high, "low": low, "close": close}
    )
    return HigherTimeframe(timeframe, trusted, detect_structure(trusted, timeframe,
                                                                swing_config).events)


def _ms(values: pd.Series) -> np.ndarray:
    """Timestamps -> float epoch milliseconds, NaN where missing."""
    stamps = pd.DatetimeIndex(values)
    stamps = stamps.tz_localize("UTC") if stamps.tz is None else stamps.tz_convert("UTC")
    out = stamps.as_unit("ms").asi8.astype("float64")
    out[np.asarray(stamps.isna())] = np.nan
    return out


def _run_lengths(open_ms: np.ndarray, step: int) -> np.ndarray:
    """run[k] = number of consecutive candles (no missing timestamp) ending at k, including k."""
    run = np.ones(len(open_ms), dtype="int64")
    for k in range(1, len(open_ms)):
        if open_ms[k] - open_ms[k - 1] == step:
            run[k] = run[k - 1] + 1
    return run


class LevelsAsOf:
    """Prices of the liquidity levels ACTIVE at T, from the locked `levels_as_of`.

    Every answer is `levels_as_of(pool, T)` cut to its ACTIVE rows. The pool is the level table
    minus rows that cannot matter for the current batch of instants: levels the locked function
    already reports as ended at the first instant of the batch (an ended level never returns),
    and levels created after its last instant. Dropping them changes no answer; it only keeps
    the tables small. Instants must be asked for in non-decreasing order.
    """

    def __init__(self, levels: pd.DataFrame, instants: np.ndarray) -> None:
        self._levels = levels.reset_index(drop=True)
        self._levels["_row"] = np.arange(len(self._levels))
        self._created = _ms(self._levels["creation_time"])
        self._instants = np.unique(instants)
        self._batch_end = -np.inf
        self._pool = self._levels.iloc[:0]
        self._answer: tuple[float, np.ndarray, np.ndarray] | None = None

    def _new_pool(self, as_of_ms: float) -> None:
        position = int(np.searchsorted(self._instants, as_of_ms, side="left"))
        last = self._instants[min(position + _LEVEL_BATCH, len(self._instants)) - 1]
        self._batch_end = max(float(last), as_of_ms)
        known = levels_as_of(self._levels, int(as_of_ms))
        still_active = known.loc[known["status"] == ACTIVE, "_row"].to_numpy()
        created_later = np.nonzero(
            (self._created > as_of_ms) & (self._created <= self._batch_end)
        )[0]
        rows = np.sort(np.concatenate([still_active, created_later]))
        self._pool = self._levels.iloc[rows].reset_index(drop=True)

    def active(self, as_of_ms: float) -> tuple[np.ndarray, np.ndarray]:
        """(buy-side prices, sell-side prices) of the levels ACTIVE at `as_of_ms`, ascending."""
        if self._answer is not None and self._answer[0] == as_of_ms:
            return self._answer[1], self._answer[2]
        if as_of_ms > self._batch_end:
            self._new_pool(as_of_ms)
        known = levels_as_of(self._pool, int(as_of_ms))
        known = known[known["status"] == ACTIVE]
        side = known["side"].to_numpy()
        price = known["level_price"].to_numpy(dtype="float64")
        self._answer = (as_of_ms, np.sort(price[side == BSL]), np.sort(price[side == SSL]))
        return self._answer[1], self._answer[2]


def _anchor_facts(structure: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per anchor (BOS / CHoCH, in table order): facts fixed when the anchor is confirmed."""
    kinds = structure["type"].to_numpy()
    confirmed = _ms(structure["confirmation_time"])
    is_anchor = np.isin(kinds, (BOS, CHOCH))
    anchor_kind = kinds[is_anchor]
    anchor_prior = structure["prior_trend"].to_numpy()[is_anchor]
    anchor_confirmed = confirmed[is_anchor]

    previous = np.concatenate([[np.nan], anchor_confirmed[:-1]])
    internal = np.sort(confirmed[kinds == INTERNAL_BREAK])
    internal_count = (
        np.searchsorted(internal, anchor_confirmed, side="right")
        - np.searchsorted(internal, np.nan_to_num(previous, nan=-np.inf), side="right")
    ).astype("float64")
    internal_count[np.isnan(previous)] = np.nan

    run, bos_run = 0, np.zeros(len(anchor_kind))
    for i, kind in enumerate(anchor_kind):
        if anchor_prior[i] == NO_TREND:
            run = 0
        bos_run[i] = run
        run = run + 1 if kind == BOS else 0
    return {
        "distance": structure["distance"].to_numpy(dtype="float64")[is_anchor],
        "previous": previous,
        "internal": internal_count,
        "bos_run": bos_run,
    }


def _higher_columns(
    higher: HigherTimeframe, created: np.ndarray, sign: np.ndarray, price: np.ndarray
) -> dict[str, np.ndarray]:
    """The three higher-timeframe features of one higher timeframe, as of each setup's T."""
    name, step = higher.timeframe, interval_ms(higher.timeframe)
    count = len(created)
    aligned, since, position = (np.full(count, _NAN) for _ in range(3))

    events = feature_view("htf_structure", higher.structure)
    events = events[events["type"].isin([BOS, CHOCH])]
    confirmed = _ms(events["confirmation_time"])
    bullish = (events["direction"] == BULLISH).to_numpy()
    latest = np.searchsorted(confirmed, created, side="right") - 1
    known = latest >= 0
    event_sign = np.where(bullish[latest[known]], 1.0, -1.0)
    aligned[known] = event_sign * sign[known]
    since[known] = (created[known] - confirmed[latest[known]]) / step

    candles = feature_view("htf_candles", higher.candles)
    open_ms, _, high, low, _, _ = prepare_ob_candles(candles, name)
    run = _run_lengths(open_ms, step)
    closed = np.searchsorted(open_ms + step, created, side="right") - 1  # last candle closed by T
    for row in range(count):
        last = int(closed[row])
        fresh = last >= 0 and open_ms[last] + 2 * step > created[row]
        if not fresh or run[last] < SHORT_WINDOW:
            continue
        top = high[last - SHORT_WINDOW + 1 : last + 1].max()
        bottom = low[last - SHORT_WINDOW + 1 : last + 1].min()
        if top > bottom:
            offset = price[row] - bottom if sign[row] > 0 else top - price[row]
            position[row] = offset / (top - bottom)
    return {
        f"htf_{name}_trend_aligned": aligned,
        f"htf_{name}_bars_since_structure": since,
        f"htf_{name}_range_position": position,
    }


def build_setup_features(
    candles: pd.DataFrame,
    timeframe: str,
    setups: pd.DataFrame,
    features: dict[str, pd.DataFrame],
    higher: Sequence[HigherTimeframe] = (),
) -> pd.DataFrame:
    """Registered features for every setup of one timeframe, as of each setup's creation.

    candles: candles of `timeframe` (open_time, open, high, low, close).
    setups, features: one run of the locked setup engine on those candles (`SetupResult.setups`
        and `SetupResult.features`: structure, sweeps, levels, fvg, ob).
    higher: higher timeframes for the multi-timeframe features. A feature of a timeframe that
        is not above `timeframe` stays empty.

    Returns the key columns plus one float column per registered feature; NaN means empty.
    """
    step = interval_ms(timeframe)
    setups = feature_view("setups", setups).reset_index(drop=True)
    structure = feature_view("structure", features["structure"])
    sweeps = feature_view("sweeps", features["sweeps"])
    gaps = feature_view("fvg", features["fvg"])
    blocks = feature_view("ob", features["ob"])
    # the level table goes to the locked levels_as_of unchanged; see LevelsAsOf
    levels = features["levels"]
    open_ms, _, high, low, close, _ = prepare_ob_candles(feature_view("candles", candles),
                                                        timeframe)
    run = _run_lengths(open_ms, step)

    count = len(setups)
    out = {name: np.full(count, _NAN) for name in FEATURE_NAMES}
    created = _ms(setups["creation_time"])
    sign = np.where(setups["direction"].to_numpy() == LONG, 1.0, -1.0)
    price = setups["reference_price"].to_numpy(dtype="float64")
    entry = setups["entry_price"].to_numpy(dtype="float64")
    stop = setups["sl_price"].to_numpy(dtype="float64")
    risk = setups["risk"].to_numpy(dtype="float64")
    lower = setups["zone_lower"].to_numpy(dtype="float64")
    upper = setups["zone_upper"].to_numpy(dtype="float64")
    zone_type = setups["zone_type"].to_numpy()
    has_zone = zone_type != ZONE_NONE
    anchor_id = setups["anchor_id"].to_numpy(dtype="int64")
    zone_id = setups["zone_source_id"].to_numpy(dtype="float64", na_value=np.nan)

    anchor_at = np.searchsorted(open_ms, _ms(setups["anchor_break_time"]))
    leg_from = np.searchsorted(open_ms, _ms(setups["leg_start_time"]), side="left")
    if count and not (
        np.array_equal(open_ms[anchor_at] + step, created)
        and np.array_equal(close[anchor_at], price)
    ):
        raise ValueError("setups were not built from these candles")

    # structure
    anchors = _anchor_facts(structure)
    out["is_choch"] = (setups["confirmation_event"].to_numpy() == CHOCH).astype("float64")
    out["break_distance_bps"] = anchors["distance"][anchor_id] / price * 1e4
    out["bars_since_prev_structure"] = (created - anchors["previous"][anchor_id]) / step
    out["bos_run_length"] = anchors["bos_run"][anchor_id]
    out["internal_breaks_since_prev"] = anchors["internal"][anchor_id]

    # sweeps: the setup's sweep is identified by its level, which is swept at most once
    sweep_row = pd.Series(np.arange(len(sweeps)), index=sweeps["level_id"].to_numpy())
    swept = setups["sweep_level_id"].to_numpy(dtype="float64", na_value=np.nan)
    with_sweep = ~np.isnan(swept)
    rows = sweep_row.reindex(swept[with_sweep].astype("int64")).to_numpy(dtype="int64")
    out["has_sweep"] = setups["has_sweep"].to_numpy().astype("float64")
    out["sweep_count"] = setups["sweep_count"].to_numpy(dtype="float64")
    out["sweep_age_bars"][with_sweep] = (
        created[with_sweep] - _ms(sweeps["confirmation_time"])[rows]
    ) / step
    out["sweep_penetration_bps"][with_sweep] = (
        sweeps["penetration"].to_numpy()[rows] / sweeps["level_price"].to_numpy()[rows] * 1e4
    )
    out["sweep_is_equal_pool"][with_sweep] = np.isin(
        sweeps["source"].to_numpy()[rows], (EQUAL_HIGH, EQUAL_LOW)
    ).astype("float64")
    out["sweep_source_count"][with_sweep] = sweeps["source_count"].to_numpy()[rows]

    # zone and risk geometry
    width = upper - lower
    out["zone_width_bps"] = width / price * 1e4
    out["zone_width_over_risk"] = width / risk
    out["zone_age_bars"] = (created - _ms(setups["zone_creation_time"])) / step
    out["entry_retrace_bps"] = sign * (price - entry) / price * 1e4
    out["entry_retrace_over_risk"] = sign * (price - entry) / risk
    out["zone_penetration_at_creation"] = np.where(
        has_zone, setups["zone_penetration_at_creation"].to_numpy(dtype="float64"), np.nan
    )
    out["fvg_count"] = setups["fvg_count"].to_numpy(dtype="float64")
    out["ob_count"] = setups["ob_count"].to_numpy(dtype="float64")
    out["risk_bps"] = risk / entry * 1e4
    out["rr"] = np.where(has_zone, setups["rr"].to_numpy(dtype="float64"), np.nan)
    out["has_target"] = np.where(has_zone, setups["target_price"].notna().to_numpy(), np.nan)
    out["protected_distance_bps"] = sign * (price - stop) / price * 1e4

    # order-block and gap attributes, fixed when the zone was created
    block_row = pd.Series(np.arange(len(blocks)), index=blocks["ob_id"].to_numpy())
    is_block = zone_type == ZONE_OB
    rows = block_row.reindex(zone_id[is_block].astype("int64")).to_numpy(dtype="int64")
    for name in ("source_run_length", "displacement_bps", "bars_to_trigger"):
        out[name][is_block] = blocks[name].to_numpy(dtype="float64")[rows]
    gap_row = pd.Series(np.arange(len(gaps)), index=gaps["fvg_id"].to_numpy())
    is_gap = zone_type == ZONE_FVG
    rows = gap_row.reindex(zone_id[is_gap].astype("int64")).to_numpy(dtype="int64")
    middle = np.searchsorted(open_ms, _ms(gaps["source_candle_2_time"])[rows])
    middle_range = high[middle] - low[middle]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = gaps["gap_size"].to_numpy(dtype="float64")[rows] / middle_range
    out["gap_over_middle_candle_range"][is_gap] = np.where(middle_range > 0, ratio, np.nan)

    # clock
    stamps = pd.DatetimeIndex(setups["creation_time"])
    out["hour_utc"] = stamps.hour.to_numpy(dtype="float64")
    out["day_of_week"] = stamps.dayofweek.to_numpy(dtype="float64")
    out["month"] = stamps.month.to_numpy(dtype="float64")

    # candle windows ending at the anchor candle, the leg, and liquidity as known at T
    relative_range = (high - low) / close
    log_close = np.log(close)
    book = LevelsAsOf(levels, created)
    for row in np.argsort(created, kind="stable").tolist():
        last, first = int(anchor_at[row]), int(leg_from[row])
        top, bottom = high[first : last + 1].max(), low[first : last + 1].min()
        leg_range = top - bottom
        out["leg_range_bps"][row] = leg_range / price[row] * 1e4
        out["leg_bars"][row] = last - first + 1
        if has_zone[row] and leg_range > 0:
            middle_price = (lower[row] + upper[row]) / 2
            offset = middle_price - bottom if sign[row] > 0 else top - middle_price
            out["zone_position_in_leg"][row] = offset / leg_range

        if run[last] >= SHORT_WINDOW:
            out["range_20"][row] = relative_range[last - SHORT_WINDOW + 1 : last + 1].mean()
        if run[last] >= LONG_WINDOW:
            out["range_100"][row] = relative_range[last - LONG_WINDOW + 1 : last + 1].mean()
            if out["range_100"][row] > 0:
                out["range_ratio"][row] = out["range_20"][row] / out["range_100"][row]
        if run[last] >= SHORT_WINDOW + 1:
            steps = np.diff(log_close[last - SHORT_WINDOW : last + 1])
            out["realized_vol_20"][row] = steps.std(ddof=1)
            path = np.abs(np.diff(close[last - SHORT_WINDOW : last + 1])).sum()
            if path > 0:
                out["efficiency_20"][row] = abs(close[last] - close[last - SHORT_WINDOW]) / path
        if run[last] >= LONG_WINDOW + 1:
            out["directional_move_100"][row] = (
                sign[row] * (price[row] - close[last - LONG_WINDOW]) / price[row]
            )
        if has_zone[row] and out["range_20"][row] > 0:
            out["risk_over_range_20"][row] = risk[row] / entry[row] / out["range_20"][row]

        above, below = book.active(created[row])
        if sign[row] > 0:
            out["profit_side_levels_within_leg"][row] = np.searchsorted(
                above, price[row] + leg_range, side="right"
            ) - np.searchsorted(above, price[row], side="right")
            nearest = int(np.searchsorted(below, entry[row], side="left")) - 1
            if has_zone[row] and nearest >= 0:
                out["opposing_liquidity_distance_r"][row] = (
                    entry[row] - below[nearest]
                ) / risk[row]
        else:
            out["profit_side_levels_within_leg"][row] = np.searchsorted(
                below, price[row], side="left"
            ) - np.searchsorted(below, price[row] - leg_range, side="left")
            nearest = int(np.searchsorted(above, entry[row], side="right"))
            if has_zone[row] and nearest < len(above):
                out["opposing_liquidity_distance_r"][row] = (
                    above[nearest] - entry[row]
                ) / risk[row]

    for context in higher:
        if context.timeframe not in HIGHER_TIMEFRAMES:
            raise ValueError(f"{context.timeframe} is not a registered higher timeframe")
        if interval_ms(context.timeframe) > step:
            out.update(_higher_columns(context, created, sign, price))

    table = setups[KEY_COLUMNS].copy()
    for name in FEATURE_NAMES:
        table[name] = np.asarray(out[name], dtype="float64")
    return table

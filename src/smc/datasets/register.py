"""Phase 10 feature register: every candidate setup-time feature, declared before any outcome.

A feature describes a Phase 7 setup using only facts known at T, the setup's creation_time (the
close of the anchor break candle). Notation used in the formulas:

    T      setup creation_time
    P      close of the anchor break candle (setups.reference_price)
    d      +1 for LONG, -1 for SHORT
    step   length of one candle of the setup's timeframe

The register is data, not analysis. It joins no outcome and measures nothing. It is frozen: its
hash is pinned by a test, so a feature cannot be added, removed or redefined unnoticed.

Each entry declares, before outcomes are seen, where the feature may be judged:

    eligible_timeframes   subset of 5m, 15m, 1h. 4h is descriptive only and never eligible.
    timeframe_scope       CROSS_TIMEFRAME (at least two eligible timeframes) or TIMEFRAME_SPECIFIC
    direction_scope       DIRECTION_AGNOSTIC or DIRECTION_SPECIFIC (then with direction and sign)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import pandas as pd

from smc.features.fvg import FVG_COLUMNS
from smc.features.liquidity import LEVEL_COLUMNS, SWEEP_COLUMNS
from smc.features.ob import OB_COLUMNS
from smc.features.setups import IMMUTABLE_DTYPES, LIFECYCLE_DTYPES
from smc.features.structure import STRUCTURE_COLUMNS

LONG, SHORT = "LONG", "SHORT"

PRIMARY_TIMEFRAMES = ("5m", "15m", "1h")  # the only timeframes a feature can be judged on
DESCRIPTIVE_TIMEFRAMES = ("4h",)  # reported, never counted for or against a feature
HIGHER_TIMEFRAMES = ("1h", "4h")
WINDOWS = (20, 100)  # fixed look-back lengths in candles; never tuned

CROSS_TIMEFRAME = "CROSS_TIMEFRAME"
TIMEFRAME_SPECIFIC = "TIMEFRAME_SPECIFIC"
DIRECTION_AGNOSTIC = "DIRECTION_AGNOSTIC"
DIRECTION_SPECIFIC = "DIRECTION_SPECIFIC"

CONTINUOUS, BINARY, COUNT, CATEGORICAL = "CONTINUOUS", "BINARY", "COUNT", "CATEGORICAL"
KINDS = (CONTINUOUS, BINARY, COUNT, CATEGORICAL)

STRUCTURE, LIQUIDITY, ZONE, OB_ONLY, FVG_ONLY = "STRUCTURE", "LIQUIDITY", "ZONE", "OB", "FVG"
RISK, TEMPORAL, MARKET, MULTI_TIMEFRAME = "RISK", "TEMPORAL", "MARKET_STATE", "MULTI_TIMEFRAME"
FAMILIES = (STRUCTURE, LIQUIDITY, ZONE, OB_ONLY, FVG_ONLY, RISK, TEMPORAL, MARKET,
            MULTI_TIMEFRAME)

# --- which stored columns a feature may read ----------------------------------------------------

_CANDLE_COLUMNS = ("open_time", "open", "high", "low", "close", "base_count")
_LEVEL_STATIC = ("level_id", "side", "source", "level_price", "level_time", "creation_time",
                 "source_count")
_FVG_STATIC = ("fvg_id", "creation_time", "direction", "lower_price", "upper_price", "gap_size",
               "gap_size_bps", "source_candle_1_time", "source_candle_2_time",
               "source_candle_3_time")
_OB_STATIC = ("ob_id", "creation_time", "direction", "source_candle_time", "trigger_candle_time",
              "lower_price", "upper_price", "zone_size", "zone_size_bps", "source_open",
              "source_close", "source_run_length", "bars_to_trigger", "displacement",
              "displacement_bps")

# Columns fixed when the row was created. Only these reach the feature formulas.
ALLOWED_COLUMNS: dict[str, tuple[str, ...]] = {
    "setups": tuple(IMMUTABLE_DTYPES),
    "structure": tuple(STRUCTURE_COLUMNS),
    "sweeps": tuple(name for name in SWEEP_COLUMNS if name != "status"),
    "levels": _LEVEL_STATIC,
    "fvg": _FVG_STATIC,
    "ob": _OB_STATIC,
    "candles": _CANDLE_COLUMNS,
    "htf_candles": _CANDLE_COLUMNS,
    "htf_structure": tuple(STRUCTURE_COLUMNS),
}

# Columns that describe what happened after the row was created. Never a feature source.
BANNED_COLUMNS: dict[str, tuple[str, ...]] = {
    "setups": tuple(LIFECYCLE_DTYPES),
    "fvg": tuple(name for name in FVG_COLUMNS if name not in (*_FVG_STATIC, "timestamp",
                                                              "timeframe")),
    "ob": tuple(name for name in OB_COLUMNS if name not in (*_OB_STATIC, "timestamp",
                                                            "timeframe")),
    "levels": ("status", "end_time", "end_reason"),
    "sweeps": ("status",),
}
# Phase 8 trade tables are outcomes. No column of them is a feature source.
BANNED_TABLES = ("trades", "backtest_events", "equity")

# The one lifecycle column that may be read, and only to answer "had this level ended by T?".
# It is the rule of the locked `levels_as_of`: a level that ended after T is still ACTIVE at T.
AS_OF_ONLY_COLUMNS: dict[str, tuple[str, ...]] = {"levels": ("end_time",)}

assert set(LEVEL_COLUMNS) >= set(_LEVEL_STATIC) | set(BANNED_COLUMNS["levels"])


class RegisterError(ValueError):
    """The feature register breaks one of its own rules."""


def feature_view(table: str, frame: pd.DataFrame) -> pd.DataFrame:
    """The columns of a stored table that a feature formula is allowed to see."""
    if table in BANNED_TABLES or table not in ALLOWED_COLUMNS:
        raise RegisterError(f"table {table!r} is not a feature source")
    return frame[[name for name in ALLOWED_COLUMNS[table] if name in frame.columns]]


# --- the register entry -------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSpec:
    """One candidate feature. Every field is fixed before outcomes are joined."""

    name: str
    family: str
    kind: str
    formula: str
    sources: tuple[str, ...]  # "table.column"
    as_of_rule: str
    availability: str
    normalization: str
    missing: str
    direction_handling: str
    eligible_timeframes: tuple[str, ...]
    timeframe_scope: str
    direction_scope: str
    declared_direction: str  # LONG or SHORT for a direction-specific feature, else ""
    declared_sign: int  # +1 or -1 for a direction-specific feature, else 0
    timeframe_rationale: str
    direction_rationale: str
    knowable_at_t: bool
    knowable_because: str
    windows: tuple[int, ...] = ()


_SNAPSHOT = "Phase 7 snapshot column, written once at T and never changed."
_EVENTS = "Only rows whose confirmation_time or creation_time is at or before T."
_CANDLES = ("Trusted candles of the setup's timeframe whose close time is at or before T; the "
            "last one is the anchor break candle.")
_LEVELS = ("Level state as known at T (rule of levels_as_of): created at or before T and not "
           "ended by T.")
_HTF = ("Higher-timeframe candles whose close time is at or before T, and higher-timeframe "
        "structure events whose confirmation_time is at or before T. A candle still open at T "
        "is never used.")
_CLOCK = "T itself."

_SAME_EVERYWHERE = ("Defined identically on every timeframe from that timeframe's own data; "
                    "there is no prior reason to expect it on one timeframe only.")
_NEEDS_HIGHER = ("Needs a higher timeframe than the setup's own, so it exists only below that "
                 "timeframe.")
_SIGNED = ("Measured relative to the trade direction, so one relationship is expected for LONG "
           "and SHORT.")
_SYMMETRIC = ("A magnitude, count or flag with no direction in it, so one relationship is "
              "expected for LONG and SHORT.")
_NONE_ZONE = "Empty for a setup without a zone (zone_type NONE)."
_ALWAYS = "Never empty."


def _spec(name, family, kind, formula, sources, *, as_of=_SNAPSHOT, normalization, missing,
          direction, because, signed=False, eligible=PRIMARY_TIMEFRAMES,
          timeframe_rationale=_SAME_EVERYWHERE, windows=()) -> FeatureSpec:
    return FeatureSpec(
        name=name, family=family, kind=kind, formula=formula, sources=tuple(sources),
        as_of_rule=as_of, availability="T (setup creation_time)", normalization=normalization,
        missing=missing, direction_handling=direction, eligible_timeframes=tuple(eligible),
        timeframe_scope=CROSS_TIMEFRAME, direction_scope=DIRECTION_AGNOSTIC,
        declared_direction="", declared_sign=0, timeframe_rationale=timeframe_rationale,
        direction_rationale=_SIGNED if signed else _SYMMETRIC, knowable_at_t=True,
        knowable_because=because, windows=tuple(windows),
    )


_SNAP_OK = "It is part of the setup row written at T."
_PAST_OK = "It uses only candles and events completed at or before T."


def _structure() -> list[FeatureSpec]:
    prev = "Empty when no BOS / CHoCH was confirmed before the anchor."
    return [
        _spec("is_choch", STRUCTURE, BINARY, "1 if the anchor is a CHoCH, 0 if a BOS",
              ["setups.confirmation_event"], normalization="0 / 1", missing=_ALWAYS,
              direction="None; the anchor type is the same fact for LONG and SHORT.",
              because=_SNAP_OK),
        _spec("leg_range_bps", STRUCTURE, CONTINUOUS,
              "(max high - min low over the leg candles) / P * 10000; the leg is every trusted "
              "candle from leg_start_time through the anchor break candle",
              ["setups.leg_start_time", "setups.anchor_break_time", "setups.reference_price",
               "candles.high", "candles.low"], as_of=_CANDLES, normalization="bps of P",
              missing=_ALWAYS, direction="None; a range.", because=_PAST_OK),
        _spec("leg_bars", STRUCTURE, COUNT,
              "number of trusted candles from leg_start_time through the anchor break candle",
              ["setups.leg_start_time", "setups.anchor_break_time", "candles.open_time"],
              as_of=_CANDLES, normalization="candles", missing=_ALWAYS,
              direction="None; a count.", because=_PAST_OK),
        _spec("break_distance_bps", STRUCTURE, CONTINUOUS,
              "structure.distance of the anchor event (how far the break candle closed beyond "
              "the broken level) / P * 10000",
              ["structure.distance", "setups.anchor_id", "setups.reference_price"],
              as_of=_EVENTS, normalization="bps of P", missing=_ALWAYS,
              direction="Unsigned distance beyond the level, in the break direction.",
              because="The anchor event is confirmed at T."),
        _spec("bars_since_prev_structure", STRUCTURE, CONTINUOUS,
              "(T - confirmation_time of the previous BOS / CHoCH) / step",
              ["structure.confirmation_time", "structure.type", "setups.anchor_id"],
              as_of=_EVENTS, normalization="candles of the setup's timeframe", missing=prev,
              direction="None; elapsed time.", because=_PAST_OK),
        _spec("bos_run_length", STRUCTURE, COUNT,
              "number of BOS events confirmed before the anchor in the trend the anchor "
              "continues or ends; the count restarts after a CHoCH and when prior_trend is NONE",
              ["structure.type", "structure.prior_trend", "setups.anchor_id"], as_of=_EVENTS,
              normalization="events", missing=_ALWAYS, direction="None; a count.",
              because=_PAST_OK),
        _spec("internal_breaks_since_prev", STRUCTURE, COUNT,
              "number of INTERNAL_BREAK events with confirmation_time after the previous "
              "BOS / CHoCH and at or before T",
              ["structure.confirmation_time", "structure.type", "setups.anchor_id"],
              as_of=_EVENTS, normalization="events", missing=prev, direction="None; a count.",
              because=_PAST_OK),
    ]


def _liquidity() -> list[FeatureSpec]:
    no_sweep = "Empty when the setup has no sweep in its leg."
    sweep = ["setups.sweep_level_id", "sweeps.level_id"]
    return [
        _spec("has_sweep", LIQUIDITY, BINARY, "1 if setups.has_sweep, else 0",
              ["setups.has_sweep"], normalization="0 / 1", missing=_ALWAYS,
              direction="Phase 7 already takes the opposite-side sweep for the direction.",
              because=_SNAP_OK),
        _spec("sweep_count", LIQUIDITY, COUNT, "setups.sweep_count", ["setups.sweep_count"],
              normalization="sweeps", missing=_ALWAYS,
              direction="Phase 7 already takes the opposite-side sweeps for the direction.",
              because=_SNAP_OK),
        _spec("sweep_age_bars", LIQUIDITY, CONTINUOUS,
              "(T - confirmation_time of the setup's sweep) / step; the setup's sweep is the "
              "latest one in the leg",
              [*sweep, "sweeps.confirmation_time"], as_of=_EVENTS,
              normalization="candles of the setup's timeframe", missing=no_sweep,
              direction="None; elapsed time.", because="The sweep candle is inside the leg."),
        _spec("sweep_penetration_bps", LIQUIDITY, CONTINUOUS,
              "sweeps.penetration / sweeps.level_price * 10000 for the setup's sweep",
              [*sweep, "sweeps.penetration", "sweeps.level_price"], as_of=_EVENTS,
              normalization="bps of the swept level", missing=no_sweep,
              direction="Unsigned depth of the wick beyond the level.",
              because="The sweep candle is inside the leg."),
        _spec("sweep_is_equal_pool", LIQUIDITY, BINARY,
              "1 if the swept level is an equal-high / equal-low pool, 0 if a single swing",
              [*sweep, "sweeps.source"], as_of=_EVENTS, normalization="0 / 1", missing=no_sweep,
              direction="EQUAL_HIGH and EQUAL_LOW are treated alike.",
              because="The level's source is fixed when the level is created."),
        _spec("sweep_source_count", LIQUIDITY, COUNT,
              "sweeps.source_count for the setup's sweep (swings merged into the swept level)",
              [*sweep, "sweeps.source_count"], as_of=_EVENTS, normalization="swings",
              missing=no_sweep, direction="None; a count.",
              because="It is the level's size at the sweep, before T."),
        _spec("opposing_liquidity_distance_r", LIQUIDITY, CONTINUOUS,
              "distance from entry_price to the nearest level ACTIVE at T on the stop side "
              "(LONG: sell-side below entry; SHORT: buy-side above entry), divided by risk",
              ["setups.entry_price", "setups.risk", "levels.side", "levels.level_price",
               "levels.creation_time"], as_of=_LEVELS, normalization="units of risk (R)",
              missing=_NONE_ZONE + " Empty when no such level is active at T.",
              direction="The side is chosen by d; the distance is positive.", signed=True,
              because="Level state is rebuilt as of T."),
        _spec("profit_side_levels_within_leg", LIQUIDITY, COUNT,
              "number of levels ACTIVE at T on the profit side within one leg range beyond P "
              "(LONG: buy-side with P < price <= P + leg range; SHORT: sell-side with "
              "P - leg range <= price < P)",
              ["setups.reference_price", "levels.side", "levels.level_price",
               "levels.creation_time", "candles.high", "candles.low"], as_of=_LEVELS,
              normalization="levels", missing=_ALWAYS + " Zero when there is none.",
              direction="The side and the price band are chosen by d.", signed=True,
              because="Level state is rebuilt as of T."),
    ]


def _zone() -> list[FeatureSpec]:
    bounds = ["setups.zone_lower", "setups.zone_upper"]
    return [
        _spec("zone_width_bps", ZONE, CONTINUOUS, "(zone_upper - zone_lower) / P * 10000",
              [*bounds, "setups.reference_price"], normalization="bps of P", missing=_NONE_ZONE,
              direction="None; a width.", because=_SNAP_OK),
        _spec("zone_width_over_risk", ZONE, CONTINUOUS, "(zone_upper - zone_lower) / risk",
              [*bounds, "setups.risk"], normalization="units of risk (R)", missing=_NONE_ZONE,
              direction="None; a width.", because=_SNAP_OK),
        _spec("zone_age_bars", ZONE, CONTINUOUS, "(T - zone_creation_time) / step",
              ["setups.zone_creation_time", "setups.creation_time"],
              normalization="candles of the setup's timeframe", missing=_NONE_ZONE,
              direction="None; elapsed time.", because=_SNAP_OK),
        _spec("zone_position_in_leg", ZONE, CONTINUOUS,
              "position of the zone midpoint in the leg range, 0 at the leg origin and 1 at the "
              "break end (LONG: (mid - leg low) / leg range; SHORT: (leg high - mid) / leg "
              "range)",
              [*bounds, "setups.leg_start_time", "setups.anchor_break_time", "candles.high",
               "candles.low"], as_of=_CANDLES, normalization="fraction of the leg range",
              missing=_NONE_ZONE + " Empty when the leg range is zero.",
              direction="Mirrored by d so 0 is always the leg origin.", signed=True,
              because=_PAST_OK),
        _spec("entry_retrace_bps", ZONE, CONTINUOUS, "d * (P - entry_price) / P * 10000",
              ["setups.entry_price", "setups.reference_price", "setups.direction"],
              normalization="bps of P", missing=_NONE_ZONE,
              direction="Signed by d: how far price must come back to reach the entry.",
              signed=True, because=_SNAP_OK),
        _spec("entry_retrace_over_risk", ZONE, CONTINUOUS, "d * (P - entry_price) / risk",
              ["setups.entry_price", "setups.reference_price", "setups.risk",
               "setups.direction"], normalization="units of risk (R)", missing=_NONE_ZONE,
              direction="Signed by d.", signed=True, because=_SNAP_OK),
        _spec("zone_penetration_at_creation", ZONE, CONTINUOUS,
              "setups.zone_penetration_at_creation (how far the zone had been entered by T)",
              ["setups.zone_penetration_at_creation"],
              normalization="percent of the zone width, as stored by Phase 7",
              missing=_NONE_ZONE,
              direction="Phase 7 measures it from the zone's near edge for the direction.",
              signed=True, because=_SNAP_OK),
        _spec("fvg_count", ZONE, COUNT, "setups.fvg_count (qualifying FVGs of the anchor)",
              ["setups.fvg_count"], normalization="zones", missing=_ALWAYS,
              direction="None; a count.", because=_SNAP_OK),
        _spec("ob_count", ZONE, COUNT, "setups.ob_count (qualifying OBs of the anchor)",
              ["setups.ob_count"], normalization="zones", missing=_ALWAYS,
              direction="None; a count.", because=_SNAP_OK),
    ]


def _zone_specific() -> list[FeatureSpec]:
    not_ob = "Empty unless zone_type is OB."
    made = "It is fixed when the order block is created, at or before T."
    ob_id = ["setups.zone_source_id", "ob.ob_id"]
    return [
        _spec("source_run_length", OB_ONLY, COUNT, "ob.source_run_length of the setup's OB",
              [*ob_id, "ob.source_run_length"], as_of=_EVENTS, normalization="candles",
              missing=not_ob, direction="None; a count.", because=made),
        _spec("displacement_bps", OB_ONLY, CONTINUOUS, "ob.displacement_bps of the setup's OB",
              [*ob_id, "ob.displacement_bps"], as_of=_EVENTS,
              normalization="bps, as stored by Phase 6", missing=not_ob,
              direction="Phase 6 measures it in the block's own direction.", signed=True,
              because=made),
        _spec("bars_to_trigger", OB_ONLY, COUNT, "ob.bars_to_trigger of the setup's OB",
              [*ob_id, "ob.bars_to_trigger"], as_of=_EVENTS, normalization="candles",
              missing=not_ob, direction="None; a count.", because=made),
        _spec("gap_over_middle_candle_range", FVG_ONLY, CONTINUOUS,
              "fvg.gap_size / (high - low of the gap's middle candle, source_candle_2)",
              ["setups.zone_source_id", "fvg.fvg_id", "fvg.gap_size",
               "fvg.source_candle_2_time", "candles.high", "candles.low"], as_of=_CANDLES,
              normalization="fraction of the middle candle's range",
              missing="Empty unless zone_type is FVG. Empty when the middle candle has no "
                      "range.",
              direction="None; a ratio of sizes.",
              because="All three gap candles are closed when the gap is created."),
    ]


def _risk() -> list[FeatureSpec]:
    return [
        _spec("risk_bps", RISK, CONTINUOUS, "risk / entry_price * 10000",
              ["setups.risk", "setups.entry_price"], normalization="bps of the entry price",
              missing=_NONE_ZONE, direction="None; risk is positive for both directions.",
              because=_SNAP_OK),
        _spec("rr", RISK, CONTINUOUS, "setups.rr (planned reward / risk)", ["setups.rr"],
              normalization="units of risk (R)",
              missing=_NONE_ZONE + " Empty when the setup has no target.",
              direction="Phase 7 computes it for the direction.", signed=True,
              because=_SNAP_OK),
        _spec("has_target", RISK, BINARY, "1 if target_price is present, else 0",
              ["setups.target_price"], normalization="0 / 1", missing=_NONE_ZONE,
              direction="None; a flag.", because=_SNAP_OK),
        _spec("protected_distance_bps", RISK, CONTINUOUS, "d * (P - sl_price) / P * 10000",
              ["setups.sl_price", "setups.reference_price", "setups.direction"],
              normalization="bps of P", missing=_ALWAYS,
              direction="Signed by d: the protected level's distance on the stop side.",
              signed=True, because=_SNAP_OK),
    ]


def _temporal() -> list[FeatureSpec]:
    whole = "Categorical. Tested once as a whole, never value by value."
    return [
        _spec(name, TEMPORAL, CATEGORICAL, formula, ["setups.creation_time"], as_of=_CLOCK,
              normalization=whole, missing=_ALWAYS, direction="None; a clock value.",
              because="It is the timestamp of T.")
        for name, formula in (
            ("hour_utc", "hour of T in UTC, 0-23"),
            ("day_of_week", "weekday of T in UTC, 0 = Monday ... 6 = Sunday"),
            ("month", "calendar month of T in UTC, 1-12"),
        )
    ]


def _market() -> list[FeatureSpec]:
    short = "Empty unless the last 20 trusted candles ending at the anchor candle are gap-free."
    long_ = "Empty unless the last 100 trusted candles ending at the anchor candle are gap-free."
    prices = ["candles.high", "candles.low", "candles.close"]
    return [
        _spec("range_20", MARKET, CONTINUOUS,
              "mean of (high - low) / close over the last 20 candles ending at the anchor "
              "candle", prices, as_of=_CANDLES, normalization="fraction of price", missing=short,
              direction="None; a range.", because=_PAST_OK, windows=(20,)),
        _spec("range_100", MARKET, CONTINUOUS,
              "mean of (high - low) / close over the last 100 candles ending at the anchor "
              "candle", prices, as_of=_CANDLES, normalization="fraction of price", missing=long_,
              direction="None; a range.", because=_PAST_OK, windows=(100,)),
        _spec("range_ratio", MARKET, CONTINUOUS, "range_20 / range_100", prices, as_of=_CANDLES,
              normalization="ratio; above 1 is expansion, below 1 contraction",
              missing=long_ + " Empty when range_100 is zero.", direction="None; a ratio.",
              because=_PAST_OK, windows=(20, 100)),
        _spec("realized_vol_20", MARKET, CONTINUOUS,
              "sample standard deviation of the last 20 close-to-close log returns ending at "
              "the anchor candle", ["candles.close"], as_of=_CANDLES,
              normalization="per-candle log return",
              missing="Empty unless the last 21 trusted candles ending at the anchor candle are "
                      "gap-free.",
              direction="None; a dispersion.", because=_PAST_OK, windows=(20,)),
        _spec("risk_over_range_20", MARKET, CONTINUOUS, "(risk / entry_price) / range_20",
              ["setups.risk", "setups.entry_price", *prices], as_of=_CANDLES,
              normalization="stop distance in units of the recent candle range",
              missing=_NONE_ZONE + " " + short + " Empty when range_20 is zero.",
              direction="None; a ratio of sizes.", because=_PAST_OK, windows=(20,)),
        _spec("directional_move_100", MARKET, CONTINUOUS,
              "d * (P - close 100 candles before the anchor candle) / P", ["candles.close",
              "setups.reference_price", "setups.direction"], as_of=_CANDLES,
              normalization="fraction of P",
              missing="Empty unless the last 101 trusted candles ending at the anchor candle are "
                      "gap-free.",
              direction="Signed by d: positive when the prior move is in the trade direction.",
              signed=True, because=_PAST_OK, windows=(100,)),
        _spec("efficiency_20", MARKET, CONTINUOUS,
              "abs(P - close 20 candles before) / sum of abs close-to-close changes over those "
              "20 candles", ["candles.close"], as_of=_CANDLES, normalization="ratio in 0..1",
              missing="Empty unless the last 21 trusted candles ending at the anchor candle are "
                      "gap-free. Empty when price did not move.",
              direction="None; unsigned.", because=_PAST_OK, windows=(20,)),
    ]


def _multi_timeframe() -> list[FeatureSpec]:
    specs = []
    for higher in HIGHER_TIMEFRAMES:
        eligible = tuple(name for name in PRIMARY_TIMEFRAMES if name != higher)
        common = {"as_of": _HTF, "eligible": eligible, "timeframe_rationale": _NEEDS_HIGHER,
                  "because": "Only closed higher-timeframe candles and confirmed events are "
                             "read."}
        none = f"Empty when no {higher} BOS / CHoCH was confirmed at or before T."
        own = f" Empty on {higher} and above."
        specs += [
            _spec(f"htf_{higher}_trend_aligned", MULTI_TIMEFRAME, BINARY,
                  f"+1 if the latest {higher} BOS / CHoCH confirmed at or before T has the "
                  "setup's direction, -1 if the opposite",
                  ["htf_structure.direction", "htf_structure.confirmation_time",
                   "htf_structure.type", "setups.direction"], normalization="+1 / -1",
                  missing=none + own, direction="Signed by d.", signed=True, **common),
            _spec(f"htf_{higher}_bars_since_structure", MULTI_TIMEFRAME, CONTINUOUS,
                  f"(T - confirmation_time of the latest {higher} BOS / CHoCH) / {higher} "
                  "candle length",
                  ["htf_structure.confirmation_time", "htf_structure.type"],
                  normalization=f"{higher} candles", missing=none + own,
                  direction="None; elapsed time.", **common),
            _spec(f"htf_{higher}_range_position", MULTI_TIMEFRAME, CONTINUOUS,
                  f"position of P in the high-low range of the last 20 closed {higher} candles "
                  "(LONG: (P - low) / range; SHORT: (high - P) / range)",
                  ["htf_candles.high", "htf_candles.low", "htf_candles.open_time",
                   "setups.reference_price", "setups.direction"],
                  normalization="fraction of the range; may leave 0..1",
                  missing=f"Empty unless the 20 most recent {higher} candles closed at or "
                          "before T are gap-free and the newest closed within one candle of T. "
                          "Empty when the range is zero." + own,
                  direction="Mirrored by d so 0 is the favourable end for the direction.",
                  signed=True, windows=(20,), **common),
        ]
    return specs


REGISTER: tuple[FeatureSpec, ...] = tuple(
    _structure() + _liquidity() + _zone() + _zone_specific() + _risk() + _temporal() + _market()
    + _multi_timeframe()
)
FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in REGISTER)

_TEXT_FIELDS = ("name", "formula", "as_of_rule", "availability", "normalization", "missing",
                "direction_handling", "timeframe_rationale", "direction_rationale",
                "knowable_because")


def validate_register(register: tuple[FeatureSpec, ...] = REGISTER) -> None:
    """Raise RegisterError unless every entry is complete and breaks no declared rule."""
    names = [spec.name for spec in register]
    if len(set(names)) != len(names):
        raise RegisterError("feature names must be unique")
    for spec in register:
        where = f"feature {spec.name!r}"
        for name in _TEXT_FIELDS:
            if not str(getattr(spec, name)).strip():
                raise RegisterError(f"{where}: {name} is empty")
        if spec.family not in FAMILIES or spec.kind not in KINDS:
            raise RegisterError(f"{where}: unknown family or kind")
        if not spec.knowable_at_t:
            raise RegisterError(f"{where}: not clearly knowable at T, so it cannot be registered")
        if not spec.sources:
            raise RegisterError(f"{where}: no source column")
        for source in spec.sources:
            table, _, column = source.partition(".")
            if table in BANNED_TABLES or table not in ALLOWED_COLUMNS:
                raise RegisterError(f"{where}: {source} is not a feature source")
            if column in BANNED_COLUMNS.get(table, ()) or column not in ALLOWED_COLUMNS[table]:
                raise RegisterError(f"{where}: {source} describes what happened after T")
        if not set(spec.windows) <= set(WINDOWS):
            raise RegisterError(f"{where}: windows must be 20 or 100 candles")

        eligible = spec.eligible_timeframes
        if not eligible or len(set(eligible)) != len(eligible):
            raise RegisterError(f"{where}: eligible_timeframes is empty or repeats a timeframe")
        if not set(eligible) <= set(PRIMARY_TIMEFRAMES):
            raise RegisterError(f"{where}: eligible timeframes must be among {PRIMARY_TIMEFRAMES}")
        if spec.timeframe_scope not in (CROSS_TIMEFRAME, TIMEFRAME_SPECIFIC):
            raise RegisterError(f"{where}: unknown timeframe_scope")
        if spec.timeframe_scope == CROSS_TIMEFRAME and len(eligible) < 2:
            raise RegisterError(f"{where}: a cross-timeframe feature needs two eligible timeframes")

        if spec.direction_scope == DIRECTION_SPECIFIC:
            if spec.declared_direction not in (LONG, SHORT) or spec.declared_sign not in (1, -1):
                raise RegisterError(f"{where}: a direction-specific feature declares a direction "
                                    "and a sign")
        elif spec.direction_scope == DIRECTION_AGNOSTIC:
            if spec.declared_direction or spec.declared_sign:
                raise RegisterError(f"{where}: a direction-agnostic feature declares no "
                                    "direction or sign")
        else:
            raise RegisterError(f"{where}: unknown direction_scope")


def register_frame(register: tuple[FeatureSpec, ...] = REGISTER) -> pd.DataFrame:
    """The register as a table, one row per feature."""
    rows = []
    for spec in register:
        row = asdict(spec)
        for name in ("sources", "eligible_timeframes", "windows"):
            row[name] = "|".join(str(value) for value in row[name])
        rows.append(row)
    return pd.DataFrame(rows)


def register_hash(register: tuple[FeatureSpec, ...] = REGISTER) -> str:
    """SHA-256 of the whole register. Any change to any field changes it."""
    text = json.dumps([asdict(spec) for spec in register], sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()


def spec_of(name: str, register: tuple[FeatureSpec, ...] = REGISTER) -> FeatureSpec:
    for spec in register:
        if spec.name == name:
            return spec
    raise RegisterError(f"{name!r} is not a registered feature")


validate_register()

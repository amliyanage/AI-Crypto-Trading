"""Phase 10 feature register: completeness, scope declarations and the freeze."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from smc.datasets.register import (
    BINARY,
    CATEGORICAL,
    CONTINUOUS,
    COUNT,
    CROSS_TIMEFRAME,
    DIRECTION_AGNOSTIC,
    DIRECTION_SPECIFIC,
    FAMILIES,
    FEATURE_NAMES,
    PRIMARY_TIMEFRAMES,
    REGISTER,
    TIMEFRAME_SPECIFIC,
    WINDOWS,
    RegisterError,
    register_frame,
    register_hash,
    spec_of,
    validate_register,
)

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
FROZEN = json.loads((HERE / "phase10_frozen.json").read_text(encoding="utf-8"))

APPROVED_FEATURES = {
    "STRUCTURE": ["is_choch", "leg_range_bps", "leg_bars", "break_distance_bps",
                  "bars_since_prev_structure", "bos_run_length", "internal_breaks_since_prev"],
    "LIQUIDITY": ["has_sweep", "sweep_count", "sweep_age_bars", "sweep_penetration_bps",
                  "sweep_is_equal_pool", "sweep_source_count", "opposing_liquidity_distance_r",
                  "profit_side_levels_within_leg"],
    "ZONE": ["zone_width_bps", "zone_width_over_risk", "zone_age_bars", "zone_position_in_leg",
             "entry_retrace_bps", "entry_retrace_over_risk", "zone_penetration_at_creation",
             "fvg_count", "ob_count"],
    "OB": ["source_run_length", "displacement_bps", "bars_to_trigger"],
    "FVG": ["gap_over_middle_candle_range"],
    "RISK": ["risk_bps", "rr", "has_target", "protected_distance_bps"],
    "TEMPORAL": ["hour_utc", "day_of_week", "month"],
    "MARKET_STATE": ["range_20", "range_100", "range_ratio", "realized_vol_20",
                     "risk_over_range_20", "directional_move_100", "efficiency_20"],
    "MULTI_TIMEFRAME": ["htf_1h_trend_aligned", "htf_1h_bars_since_structure",
                        "htf_1h_range_position", "htf_4h_trend_aligned",
                        "htf_4h_bars_since_structure", "htf_4h_range_position"],
}


def changed(name: str, **fields) -> tuple:
    """The register with one field of one feature altered."""
    return tuple(replace(spec, **fields) if spec.name == name else spec for spec in REGISTER)


def test_register_holds_exactly_the_approved_features():
    by_family = {family: [s.name for s in REGISTER if s.family == family] for family in FAMILIES}
    assert by_family == APPROVED_FEATURES
    assert len(REGISTER) == len(set(FEATURE_NAMES)) == 48
    # volume was excluded from Phase 10
    assert not any("volume" in " ".join(spec.sources) for spec in REGISTER)


def test_register_is_frozen():
    # Changing any field of any feature changes this hash. It may only be updated together
    # with a reviewed change of the register.
    assert register_hash() == FROZEN["register_sha256"]
    assert register_hash(changed("rr", formula="something else")) != FROZEN["register_sha256"]
    assert register_hash(REGISTER[:-1]) != FROZEN["register_sha256"]


def test_every_entry_is_complete():
    validate_register()
    frame = register_frame()
    assert len(frame) == 48
    for column in ("formula", "sources", "as_of_rule", "availability", "normalization",
                   "missing", "direction_handling", "eligible_timeframes", "timeframe_scope",
                   "direction_scope", "timeframe_rationale", "direction_rationale",
                   "knowable_because"):
        assert frame[column].astype(str).str.strip().ne("").all(), column
    assert frame["knowable_at_t"].all()
    assert set(frame["kind"]) == {CONTINUOUS, BINARY, COUNT, CATEGORICAL}
    assert spec_of("rr").family == "RISK"
    with pytest.raises(RegisterError):
        spec_of("not_a_feature")


def test_windows_are_fixed_at_20_and_100():
    assert WINDOWS == (20, 100)
    used = {window for spec in REGISTER for window in spec.windows}
    assert used == {20, 100}
    assert spec_of("range_20").windows == (20,) and spec_of("range_ratio").windows == (20, 100)
    with pytest.raises(RegisterError, match="20 or 100"):
        validate_register(changed("range_20", windows=(14,)))


@pytest.mark.parametrize(
    "field",
    ["formula", "as_of_rule", "availability", "normalization", "missing", "direction_handling",
     "timeframe_rationale", "direction_rationale", "knowable_because"],
)
def test_an_entry_missing_a_field_is_rejected(field):
    with pytest.raises(RegisterError, match=field):
        validate_register(changed("leg_bars", **{field: "  "}))


def test_an_entry_that_is_not_knowable_at_t_is_rejected():
    with pytest.raises(RegisterError, match="knowable"):
        validate_register(changed("leg_bars", knowable_at_t=False))


@pytest.mark.parametrize(
    "source",
    ["setups.bars_to_entry", "setups.status", "setups.entry_touch_time", "fvg.fill_percentage",
     "fvg.status", "ob.max_penetration", "ob.bars_to_end", "levels.end_time", "levels.status",
     "trades.net_r", "trades.outcome", "candles.volume", "nowhere.column"],
)
def test_a_source_that_describes_the_future_is_rejected(source):
    with pytest.raises(RegisterError):
        validate_register(changed("leg_bars", sources=("setups.leg_start_time", source)))
    with pytest.raises(RegisterError):
        validate_register(changed("leg_bars", sources=()))


def test_timeframe_scope_rules():
    for spec in REGISTER:
        assert set(spec.eligible_timeframes) <= set(PRIMARY_TIMEFRAMES)
        assert "4h" not in spec.eligible_timeframes  # 4h is descriptive only
        assert spec.timeframe_scope == CROSS_TIMEFRAME and len(spec.eligible_timeframes) >= 2
    # a feature that needs 1h data cannot be judged on 1h itself
    assert spec_of("htf_1h_trend_aligned").eligible_timeframes == ("5m", "15m")
    assert spec_of("htf_4h_trend_aligned").eligible_timeframes == ("5m", "15m", "1h")

    with pytest.raises(RegisterError, match="eligible"):
        validate_register(changed("rr", eligible_timeframes=()))
    with pytest.raises(RegisterError, match="eligible"):
        validate_register(changed("rr", eligible_timeframes=("5m", "4h")))
    with pytest.raises(RegisterError, match="eligible"):
        validate_register(changed("rr", eligible_timeframes=("5m", "5m")))
    with pytest.raises(RegisterError, match="two eligible"):
        validate_register(changed("rr", eligible_timeframes=("1h",)))
    with pytest.raises(RegisterError, match="timeframe_scope"):
        validate_register(changed("rr", timeframe_scope="ANY"))
    # a timeframe-specific feature may name a single timeframe
    validate_register(changed("rr", eligible_timeframes=("1h",),
                              timeframe_scope=TIMEFRAME_SPECIFIC))


def test_direction_scope_rules():
    for spec in REGISTER:
        assert spec.direction_scope == DIRECTION_AGNOSTIC
        assert spec.declared_direction == "" and spec.declared_sign == 0

    validate_register(changed("rr", direction_scope=DIRECTION_SPECIFIC,
                              declared_direction="LONG", declared_sign=-1))
    with pytest.raises(RegisterError, match="direction and a sign"):
        validate_register(changed("rr", direction_scope=DIRECTION_SPECIFIC))
    with pytest.raises(RegisterError, match="direction and a sign"):
        validate_register(changed("rr", direction_scope=DIRECTION_SPECIFIC,
                                  declared_direction="LONG", declared_sign=0))
    with pytest.raises(RegisterError, match="direction and a sign"):
        validate_register(changed("rr", direction_scope=DIRECTION_SPECIFIC,
                                  declared_direction="BOTH", declared_sign=1))
    with pytest.raises(RegisterError, match="no direction or sign"):
        validate_register(changed("rr", declared_direction="LONG"))
    with pytest.raises(RegisterError, match="direction_scope"):
        validate_register(changed("rr", direction_scope="EITHER"))


def test_names_are_unique():
    with pytest.raises(RegisterError, match="unique"):
        validate_register((*REGISTER, REGISTER[0]))


def test_the_documentation_lists_every_feature_and_scope():
    text = (ROOT / "docs" / "phase10.md").read_text(encoding="utf-8")
    for spec in REGISTER:
        assert f"`{spec.name}`" in text, spec.name
    for word in ("CROSS_TIMEFRAME", "TIMEFRAME_SPECIFIC", "DIRECTION_AGNOSTIC",
                 "DIRECTION_SPECIFIC", "eligible_timeframes", "NOT LOCKED"):
        assert word in text, word

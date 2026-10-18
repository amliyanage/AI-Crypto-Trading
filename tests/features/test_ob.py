"""Order Block engine unit tests on hand-designed candles (no store, no network).

Candles are given as (open, high, low, close). Candle k opens at 00:00 + 5k minutes and closes
five minutes later (scaled for other timeframes). Zone sizes are powers of two so that
penetration percentages are exact.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import smc.features.ob as ob_module
from helpers import ms, random_walk_candles
from smc.features.ob import (
    ACTIVE,
    BEARISH,
    BULLISH,
    CREATED,
    EVENT_COLUMNS,
    INVALIDATED,
    MITIGATED,
    MITIGATION,
    OB_COLUMNS,
    REASON_CLOSED_THROUGH,
    REASON_GAP,
    detect_ob,
    empty_events,
    empty_ob,
    ob_as_of,
)
from smc.timeutils import from_ms, interval_ms, to_ms

START = ms("2024-01-01 00:00")


def bars(rows, *, timeframe="5m", start=START) -> pd.DataFrame:
    data = np.asarray(rows, dtype="float64").reshape(-1, 4)
    open_ms = start + np.arange(len(data), dtype="int64") * interval_ms(timeframe)
    return pd.DataFrame(
        {
            "open_time": from_ms(open_ms),
            "open": data[:, 0],
            "high": data[:, 1],
            "low": data[:, 2],
            "close": data[:, 3],
        }
    )


def at(minutes: float, timeframe: str = "5m") -> pd.Timestamp:
    scale = interval_ms(timeframe) / interval_ms("5m")
    return pd.Timestamp(START, unit="ms", tz="UTC") + pd.Timedelta(minutes=minutes * scale)


def run(rows, **kwargs):
    return detect_ob(bars(rows, **kwargs), kwargs.get("timeframe", "5m"))


def zones(result) -> list[tuple]:
    """(direction, lower, upper, source time, creation time, status, penetration %)"""
    return [
        (
            r.direction,
            r.lower_price,
            r.upper_price,
            r.source_candle_time,
            r.creation_time,
            r.status,
            r.penetration_percentage,
        )
        for r in result.ob.itertuples(index=False)
    ]


def log(result) -> list[tuple]:
    """(timestamp, ob_id, event, extreme price or None, close or None, penetration, %, reason)"""

    def value(x):
        return None if math.isnan(x) else x

    return [
        (
            r.timestamp,
            r.ob_id,
            r.event,
            value(r.extreme_price),
            value(r.close_price),
            r.max_penetration,
            r.penetration_percentage,
            r.end_reason,
        )
        for r in result.events.itertuples(index=False)
    ]


def flat(low: float, high: float = 104.5) -> tuple:
    """A FLAT candle (open == close == 104) after the BULL pattern: changes no candidate."""
    return (104, high, low, 104)


DOWN = (102, 103, 99, 100)  # source: a DOWN candle with high 103 and low 99
# close 104 > high 103 -> bullish OB 99-103, known at 00:10
BULL = [DOWN, (100, 105, 100, 104)]
# source UP candle 99-103, then close 98 < low 99 -> bearish OB 99-103, known at 00:10
BEAR = [(100, 103, 99, 102), (102, 102, 96, 98)]
BULL_CREATED = (at(10), 0, CREATED, None, 104.0, 0.0, 0.0, "")


# --- definition and trigger ----------------------------------------------------------------


def test_bullish_ob():
    result = run(BULL)
    assert list(result.ob.columns) == OB_COLUMNS
    assert zones(result) == [(BULLISH, 99.0, 103.0, at(0), at(10), ACTIVE, 0.0)]
    row = result.ob.iloc[0]
    assert row["zone_size"] == 4.0
    assert row["zone_size_bps"] == pytest.approx(4.0 / 104.0 * 10_000)  # relative to close[t]
    assert (row["source_open"], row["source_close"]) == (102.0, 100.0)
    assert (row["source_run_length"], row["bars_to_trigger"]) == (1, 1)
    assert row["displacement"] == 1.0  # close 104 - high 103
    assert row["displacement_bps"] == pytest.approx(1.0 / 104.0 * 10_000)
    assert log(result) == [BULL_CREATED]


def test_bearish_ob():
    result = run(BEAR)
    assert zones(result) == [(BEARISH, 99.0, 103.0, at(0), at(10), ACTIVE, 0.0)]
    row = result.ob.iloc[0]
    assert (row["source_open"], row["source_close"]) == (100.0, 102.0)
    assert row["displacement"] == 1.0  # low 99 - close 98
    assert row["zone_size_bps"] == pytest.approx(4.0 / 98.0 * 10_000)


def test_creation_and_trigger_timing():
    row = run(BULL).ob.iloc[0]
    assert row["source_candle_time"] == at(0)
    assert row["trigger_candle_time"] == at(5)
    assert row["creation_time"] == row["timestamp"] == at(10)  # close of the trigger candle
    for column in ("creation_time", "source_candle_time", "first_touch_time", "end_time"):
        assert str(run(BULL).ob[column].dtype) == "datetime64[ms, UTC]"


def test_zone_is_the_full_source_range_not_its_body():
    row = run(BULL).ob.iloc[0]
    assert (row["lower_price"], row["upper_price"]) == (99.0, 103.0)  # low and high, with wicks
    assert (row["source_close"], row["source_open"]) == (100.0, 102.0)  # the body, kept separately


def test_close_equal_to_the_source_high_is_not_a_trigger():
    assert run([DOWN, (100, 105, 100, 103)]).ob.empty
    assert run([BEAR[0], (102, 102, 96, 99)]).ob.empty


def test_wick_beyond_the_source_without_a_close_beyond_is_not_a_trigger():
    assert run([DOWN, (100, 106, 100, 102.5)]).ob.empty
    assert run([BEAR[0], (102, 102, 95, 100)]).ob.empty


def test_large_displacement_is_recorded_not_filtered():
    row = run([DOWN, (100, 205, 100, 200)]).ob.iloc[0]
    assert (row["displacement"], row["upper_price"]) == (97.0, 103.0)
    tiny = run([DOWN, (100, 103.5, 100, 103.25)]).ob.iloc[0]
    assert tiny["displacement"] == 0.25  # a minimal close-through is still an OB


def test_trigger_can_come_several_candles_later():
    rows = [DOWN, (100, 101, 99.5, 100), (100, 102.5, 100, 102), (102, 106, 102, 105)]
    result = run(rows)
    assert zones(result) == [(BULLISH, 99.0, 103.0, at(0), at(20), ACTIVE, 0.0)]
    row = result.ob.iloc[0]
    assert (row["trigger_candle_time"], row["bars_to_trigger"], row["displacement"]) == (
        at(15), 3, 2.0,
    )


def test_no_ob_exists_before_the_trigger_candle_closes():
    rows = [DOWN, (100, 101, 99.5, 100), (100, 102.5, 100, 102), (102, 106, 102, 105)]
    candles = bars(rows)
    assert detect_ob(candles.iloc[:3], "5m").ob.empty  # source known, trigger not yet
    assert detect_ob(candles, "5m", as_of_ms=ms("2024-01-01 00:19")).ob.empty
    assert len(detect_ob(candles, "5m", as_of_ms=ms("2024-01-01 00:20")).ob) == 1


# --- source selection ----------------------------------------------------------------------


def test_nearest_down_candle_is_the_source():
    # two DOWN candles; the close (103.5) is above the second one's high but not the first one's
    result = run([(104, 105, 101, 102), (102, 103, 99, 100), (100, 104, 100, 103.5)])
    assert zones(result) == [(BULLISH, 99.0, 103.0, at(5), at(15), ACTIVE, 0.0)]
    assert result.ob.iloc[0]["source_run_length"] == 2


def test_source_run_length_counts_consecutive_opposing_candles():
    rows = [(110, 111, 107, 108), (108, 109, 105, 106), (106, 107, 103, 104), (104, 110, 104, 109)]
    row = run(rows).ob.iloc[0]
    assert (row["source_candle_time"], row["source_run_length"]) == (at(10), 3)
    assert (row["lower_price"], row["upper_price"]) == (103.0, 107.0)  # only the last DOWN candle


def test_a_newer_down_candle_replaces_the_candidate_before_it_can_trigger():
    rows = [
        DOWN,  # candidate A, high 103
        (100, 101, 100, 100.5),  # UP, no trigger
        (100.5, 100.75, 99.5, 100),  # DOWN: candidate B replaces A
        (100, 104, 100, 103.5),  # close 103.5 is above both highs: the OB comes from B
    ]
    result = run(rows)
    assert zones(result) == [(BULLISH, 99.5, 100.75, at(10), at(20), ACTIVE, 0.0)]
    assert result.ob.iloc[0]["source_run_length"] == 1


def test_a_down_candle_closing_above_the_candidate_does_not_trigger():
    # the second candle closes above 103 but is itself a DOWN candle: it becomes the candidate
    rows = [DOWN, (110, 111, 104, 105)]
    assert run(rows).ob.empty
    result = run([*rows, (105, 113, 105, 112)])
    assert zones(result) == [(BULLISH, 104.0, 111.0, at(5), at(15), ACTIVE, 0.0)]


def test_flat_candle_can_trigger_but_is_never_a_source():
    triggered = run([DOWN, (104, 105, 100, 104)])  # FLAT candle closing above 103
    assert zones(triggered) == [(BULLISH, 99.0, 103.0, at(0), at(10), ACTIVE, 0.0)]
    assert run([(100, 103, 99, 100), (100, 105, 100, 104)]).ob.empty  # FLAT first candle


def test_one_source_creates_at_most_one_ob():
    result = run([*BULL, (104, 110, 104, 109), (109, 115, 109, 114)])
    assert len(result.ob) == 1


# --- mitigation ----------------------------------------------------------------------------


def test_partial_mitigation():
    result = run([*BULL, flat(102.0)])
    assert zones(result) == [(BULLISH, 99.0, 103.0, at(0), at(10), MITIGATED, 25.0)]
    row = result.ob.iloc[0]
    assert (row["first_touch_time"], row["bars_to_first_touch"]) == (at(15), 1)
    assert row["max_penetration"] == 1.0
    assert pd.isna(row["full_penetration_time"]) and pd.isna(row["end_time"])
    assert log(result) == [BULL_CREATED, (at(15), 0, MITIGATION, 102.0, 104.0, 1.0, 25.0, "")]


def test_bearish_partial_mitigation():
    result = run([*BEAR, (98, 100, 97.5, 98)])  # high 100 is inside 99-103
    assert zones(result) == [(BEARISH, 99.0, 103.0, at(0), at(10), MITIGATED, 25.0)]
    assert log(result)[1] == (at(15), 0, MITIGATION, 100.0, 98.0, 1.0, 25.0, "")


def test_near_edge_touch_is_not_an_interaction():
    result = run([*BULL, flat(103.0)])  # low exactly at the upper boundary
    assert zones(result)[0][5:] == (ACTIVE, 0.0)
    assert pd.isna(result.ob.iloc[0]["first_touch_time"])
    assert log(result) == [BULL_CREATED]

    bearish = run([*BEAR, (98, 99, 97.5, 98)])  # high exactly at the lower boundary
    assert zones(bearish)[0][5:] == (ACTIVE, 0.0)


def test_only_deeper_penetration_is_logged():
    result = run([*BULL, flat(102.0), flat(102.5), flat(102.0), flat(101.0), flat(100.0)])
    assert log(result) == [
        BULL_CREATED,
        (at(15), 0, MITIGATION, 102.0, 104.0, 1.0, 25.0, ""),
        # the next candle is shallower (102.5) and the one after is equal (102.0): no event
        (at(30), 0, MITIGATION, 101.0, 104.0, 2.0, 50.0, ""),
        (at(35), 0, MITIGATION, 100.0, 104.0, 3.0, 75.0, ""),
    ]
    assert result.ob.iloc[0]["bars_to_first_touch"] == 1


def test_far_edge_equality_is_full_penetration_but_not_invalidation():
    result = run([*BULL, flat(99.0)])  # low exactly at the lower boundary
    assert zones(result)[0][5:] == (MITIGATED, 100.0)
    row = result.ob.iloc[0]
    assert row["full_penetration_time"] == row["first_touch_time"] == at(15)
    assert row["max_penetration"] == 4.0
    assert pd.isna(row["end_time"]) and row["end_reason"] == ""

    bearish = run([*BEAR, (98, 103, 97.5, 98)])  # high exactly at the upper boundary
    assert zones(bearish)[0][5:] == (MITIGATED, 100.0)


def test_wick_through_the_far_edge_does_not_invalidate():
    result = run([*BULL, flat(97.0)])  # trades 2 below the zone, closes back at 104
    assert zones(result)[0][5:] == (MITIGATED, 100.0)
    row = result.ob.iloc[0]
    assert row["max_penetration"] == 4.0  # limited to the zone size
    assert pd.isna(row["end_time"])
    assert log(result)[1] == (at(15), 0, MITIGATION, 97.0, 104.0, 4.0, 100.0, "")


def test_nothing_is_logged_after_full_penetration_until_a_close_through():
    result = run([*BULL, flat(97.0), flat(96.0), flat(98.0)])
    assert [event[2] for event in log(result)] == [CREATED, MITIGATION]
    assert zones(result)[0][5:] == (MITIGATED, 100.0)


# --- invalidation --------------------------------------------------------------------------


def test_close_beyond_the_far_edge_invalidates():
    result = run([*BULL, (104, 104.5, 97, 98)])  # close 98 < lower 99
    row = result.ob.iloc[0]
    assert (row["status"], row["end_reason"], row["end_time"]) == (
        INVALIDATED, REASON_CLOSED_THROUGH, at(15),
    )
    # an untouched OB closed through in one candle: touch, full penetration and end coincide
    assert row["first_touch_time"] == row["full_penetration_time"] == at(15)
    assert (row["bars_to_first_touch"], row["bars_to_end"]) == (1, 1)
    assert (row["max_penetration"], row["penetration_percentage"]) == (4.0, 100.0)
    # and it produced exactly one event
    assert [e for e in log(result) if e[1] == 0] == [
        BULL_CREATED,
        (at(15), 0, "INVALIDATED", 97.0, 98.0, 4.0, 100.0, REASON_CLOSED_THROUGH),
    ]


def test_close_exactly_at_the_far_edge_does_not_invalidate():
    result = run([*BULL, (104, 104.5, 97, 99)])  # close 99 == lower 99
    row = result.ob.iloc[0]
    assert (row["status"], row["penetration_percentage"]) == (MITIGATED, 100.0)
    assert pd.isna(row["end_time"])

    bearish = run([*BEAR, (98, 105, 97.5, 103)]).ob.iloc[0]  # close 103 == upper 103
    assert (bearish["status"], bearish["penetration_percentage"]) == (MITIGATED, 100.0)


def test_bearish_close_beyond_the_far_edge_invalidates():
    row = run([*BEAR, (98, 105, 97.5, 104)]).ob.iloc[0]  # close 104 > upper 103
    assert (row["status"], row["end_reason"], row["end_time"]) == (
        INVALIDATED, REASON_CLOSED_THROUGH, at(15),
    )


def test_wick_through_and_close_through_have_distinct_semantics():
    # a wick through first (still MITIGATED), a close through two candles later (INVALIDATED)
    result = run([*BULL, flat(97.0), flat(96.5), (104, 104.5, 97, 98)])
    assert [e for e in log(result) if e[1] == 0] == [
        BULL_CREATED,
        (at(15), 0, MITIGATION, 97.0, 104.0, 4.0, 100.0, ""),
        (at(25), 0, "INVALIDATED", 97.0, 98.0, 4.0, 100.0, REASON_CLOSED_THROUGH),
    ]
    row = result.ob.iloc[0]
    assert (row["full_penetration_time"], row["end_time"], row["bars_to_end"]) == (
        at(15), at(25), 3,
    )


def test_invalidated_ob_is_never_touched_again():
    result = run([*BULL, (104, 104.5, 97, 98), (98, 104, 97, 98), (98, 99, 90, 98)])
    assert [e[2] for e in log(result) if e[1] == 0] == [CREATED, "INVALIDATED"]


def test_trigger_candle_never_interacts_with_its_own_ob():
    # the trigger candle's low (98) is below the whole zone and still does nothing to it
    result = run([DOWN, (100, 105, 98, 104)])
    assert zones(result) == [(BULLISH, 99.0, 103.0, at(0), at(10), ACTIVE, 0.0)]
    assert log(result) == [BULL_CREATED]
    for seed in range(3):
        random = detect_ob(random_walk_candles(START, 1500, seed, "5m"), "5m")
        assert len(random.ob) > 100
        assert (random.ob["bars_to_first_touch"].dropna() >= 1).all()
        later = random.events[random.events["event"] != CREATED]
        created_at = random.ob.set_index("ob_id")["creation_time"]
        assert (later["timestamp"].to_numpy() > created_at.loc[later["ob_id"]].to_numpy()).all()


# --- several OBs ---------------------------------------------------------------------------

STAIRS = [
    (102, 103, 99, 100),  # DOWN
    (100, 105, 100, 104),  # 0: bullish 99-103, known 00:10
    (106, 107, 104, 105),  # DOWN
    (105, 110, 105, 109),  # 1: bullish 104-107, known 00:20
    (111, 112, 108, 110),  # DOWN
    (110, 115, 110, 114),  # 2: bullish 108-112, known 00:30
    (114, 114, 101, 114),  # FLAT wick down to 101 through all three
    (114, 114, 100, 103.5),  # DOWN close at 103.5: below 104 and 108, above 99
]


def test_one_candle_interacts_with_several_obs_independently():
    result = run(STAIRS[:7])
    assert zones(result) == [
        (BULLISH, 99.0, 103.0, at(0), at(10), MITIGATED, 50.0),
        (BULLISH, 104.0, 107.0, at(10), at(20), MITIGATED, 100.0),
        (BULLISH, 108.0, 112.0, at(20), at(30), MITIGATED, 100.0),
    ]
    # three updates share a timestamp and are logged in creation order
    assert log(result)[3:] == [
        (at(35), 0, MITIGATION, 101.0, 114.0, 2.0, 50.0, ""),
        (at(35), 1, MITIGATION, 101.0, 114.0, 3.0, 100.0, ""),
        (at(35), 2, MITIGATION, 101.0, 114.0, 4.0, 100.0, ""),
    ]


def test_one_candle_mitigates_invalidates_and_triggers_in_a_fixed_order():
    result = run(STAIRS)
    assert zones(result) == [
        (BULLISH, 99.0, 103.0, at(0), at(10), MITIGATED, 75.0),
        (BULLISH, 104.0, 107.0, at(10), at(20), INVALIDATED, 100.0),
        (BULLISH, 108.0, 112.0, at(20), at(30), INVALIDATED, 100.0),
        # the same close (103.5) is below the last UP candle's low (110): a bearish OB
        (BEARISH, 110.0, 115.0, at(25), at(40), ACTIVE, 0.0),
    ]
    assert log(result)[6:] == [
        (at(40), 0, MITIGATION, 100.0, 103.5, 3.0, 75.0, ""),
        (at(40), 1, "INVALIDATED", 100.0, 103.5, 3.0, 100.0, REASON_CLOSED_THROUGH),
        (at(40), 2, "INVALIDATED", 100.0, 103.5, 4.0, 100.0, REASON_CLOSED_THROUGH),
        (at(40), 3, CREATED, None, 103.5, 0.0, 0.0, ""),  # creation is logged after the updates
    ]


def test_a_trigger_candle_then_becomes_a_candidate_for_the_opposite_direction():
    # the UP candle that triggers the bullish OB is the source of the next bearish OB
    result = run([*BULL, (104, 104.5, 97, 98)])
    assert zones(result)[1] == (BEARISH, 100.0, 105.0, at(5), at(15), ACTIVE, 0.0)
    assert result.ob.iloc[1]["trigger_candle_time"] == at(10)


def test_identical_zones_in_opposite_directions_are_separate_obs():
    result = run([*BULL, (100, 103, 99, 102), (102, 102, 96, 98)])
    assert zones(result) == [
        (BULLISH, 99.0, 103.0, at(0), at(10), INVALIDATED, 100.0),
        (BEARISH, 99.0, 103.0, at(10), at(20), ACTIVE, 0.0),
    ]
    assert result.ob["ob_id"].tolist() == [0, 1]


NESTED = [
    (109, 110, 94, 95),  # DOWN
    (95, 112, 95, 111),  # 0: bullish 94-110, known 00:10
    (109, 109.5, 104, 105),  # DOWN inside the zone
    (105, 113, 105, 112),  # 1: bullish 104-109.5, nested inside 94-110, known 00:20
    (112, 112, 102, 112),  # FLAT wick to 102
]


def test_nested_obs_are_independent():
    result = run(NESTED)
    assert zones(result) == [
        (BULLISH, 94.0, 110.0, at(0), at(10), MITIGATED, 50.0),
        (BULLISH, 104.0, 109.5, at(10), at(20), MITIGATED, 100.0),
    ]
    assert log(result) == [
        (at(10), 0, CREATED, None, 111.0, 0.0, 0.0, ""),
        (at(15), 0, MITIGATION, 104.0, 105.0, 6.0, 37.5, ""),
        (at(20), 1, CREATED, None, 112.0, 0.0, 0.0, ""),
        (at(25), 0, MITIGATION, 102.0, 112.0, 8.0, 50.0, ""),
        (at(25), 1, MITIGATION, 102.0, 112.0, 5.5, 100.0, ""),
    ]


# --- insufficient data, gaps, bad data -----------------------------------------------------


@pytest.mark.parametrize("count", [0, 1])
def test_insufficient_candles_give_no_ob(count):
    result = run(BULL[:count])
    assert result.ob.empty and result.events.empty
    assert list(result.ob.columns) == OB_COLUMNS
    assert list(result.events.columns) == EVENT_COLUMNS
    assert result.ob.dtypes.equals(empty_ob().dtypes)
    assert result.events.dtypes.equals(empty_events().dtypes)


def test_missing_candle_between_source_and_trigger_gives_no_ob():
    gapped = bars([DOWN, (0, 0, 0, 0), (100, 105, 100, 104)]).drop(index=[1])
    assert detect_ob(gapped.reset_index(drop=True), "5m").ob.empty

    # with an intermediate candle present on one side of the hole
    rows = [DOWN, (100, 101, 99.5, 100), (0, 0, 0, 0), (100, 105, 100, 104)]
    gapped = bars(rows).drop(index=[2]).reset_index(drop=True)
    result = detect_ob(gapped, "5m")
    assert result.ob.empty and result.diagnostics.resets == 1


def test_candidates_restart_after_a_gap():
    # after the hole a new DOWN candle and its trigger form an OB of their own
    rows = [DOWN, (0, 0, 0, 0), (102, 103, 99, 100), (100, 105, 100, 104)]
    gapped = bars(rows).drop(index=[1]).reset_index(drop=True)
    assert zones(detect_ob(gapped, "5m")) == [(BULLISH, 99.0, 103.0, at(10), at(20), ACTIVE, 0.0)]


def test_gap_after_creation_invalidates_open_obs():
    rows = [*BULL, flat(102.0), (0, 0, 0, 0), (104, 104.5, 97, 98)]
    gapped = bars(rows).drop(index=[3]).reset_index(drop=True)
    result = detect_ob(gapped, "5m")

    assert zones(result) == [(BULLISH, 99.0, 103.0, at(0), at(10), INVALIDATED, 25.0)]
    row = result.ob.iloc[0]
    assert (row["end_reason"], row["end_time"], row["bars_to_end"]) == (REASON_GAP, at(25), 3)
    assert pd.isna(row["full_penetration_time"]) and row["max_penetration"] == 1.0
    assert log(result) == [
        BULL_CREATED,
        (at(15), 0, MITIGATION, 102.0, 104.0, 1.0, 25.0, ""),
        (at(25), 0, "INVALIDATED", None, None, 1.0, 25.0, REASON_GAP),
    ]
    assert result.diagnostics.resets == 1  # the candle after the hole creates nothing either


def test_incomplete_candle_is_treated_as_missing():
    candles = bars([DOWN, (100, 101, 99.5, 100), (100, 105, 100, 104)])
    candles["base_count"] = 5
    assert len(detect_ob(candles, "5m").ob) == 1
    candles.loc[1, "base_count"] = 4  # built over a hole in the 1m data
    result = detect_ob(candles, "5m")
    assert result.ob.empty and result.diagnostics.incomplete == 1


def test_non_finite_or_conflicting_candle_is_treated_as_missing():
    broken = bars([DOWN, (100, 101, 99.5, 100), (100, 105, 100, 104)])
    broken.loc[1, "open"] = float("nan")
    result = detect_ob(broken, "5m")
    assert result.ob.empty and result.diagnostics.invalid == 1

    candles = bars([DOWN, (100, 101, 99.5, 100), (100, 105, 100, 104)])
    conflict = candles.iloc[[1]].copy()
    conflict["close"] = 50.0
    result = detect_ob(pd.concat([candles, conflict], ignore_index=True), "5m")
    assert result.ob.empty and result.diagnostics.conflicting_duplicates == 2

    doubled = detect_ob(pd.concat([candles, candles.iloc[[1]]], ignore_index=True), "5m")
    assert len(doubled.ob) == 1 and doubled.diagnostics.duplicates_collapsed == 1


# --- determinism, ordering, timeframes, independence ---------------------------------------


def test_repeat_runs_are_identical():
    candles = random_walk_candles(START, 1500, 4, "5m")
    first, again = detect_ob(candles, "5m"), detect_ob(candles.copy(), "5m")
    pd.testing.assert_frame_equal(again.ob, first.ob)
    pd.testing.assert_frame_equal(again.events, first.events)


def test_shuffled_input_gives_identical_output():
    candles = random_walk_candles(START, 1500, 4, "5m")
    first = detect_ob(candles, "5m")
    shuffled = detect_ob(candles.sample(frac=1.0, random_state=9).reset_index(drop=True), "5m")
    pd.testing.assert_frame_equal(shuffled.ob, first.ob)
    pd.testing.assert_frame_equal(shuffled.events, first.events)


def test_event_ordering_is_deterministic():
    events = detect_ob(random_walk_candles(START, 3000, 6, "5m"), "5m").events
    assert events["timestamp"].is_monotonic_increasing
    for _, group in events.groupby("timestamp", sort=False):
        kinds = group["event"].tolist()
        first_created = kinds.index(CREATED) if CREATED in kinds else len(kinds)
        updates = group.iloc[:first_created]
        # updates of existing OBs first, in creation order; creations last
        assert all(kind == CREATED for kind in kinds[first_created:])
        assert updates["ob_id"].is_monotonic_increasing and updates["ob_id"].is_unique


def test_penetration_never_decreases_and_terminal_events_come_last():
    result = detect_ob(random_walk_candles(START, 3000, 7, "5m"), "5m")
    for _, group in result.events.groupby("ob_id"):
        assert group["penetration_percentage"].is_monotonic_increasing
        kinds = group["event"].tolist()
        assert kinds[0] == CREATED and kinds.count(CREATED) == 1
        assert all(kind == MITIGATION for kind in kinds[1:-1])
        assert kinds.count("INVALIDATED") <= 1
    closed = result.events[result.events["end_reason"] == REASON_CLOSED_THROUGH]
    assert (closed["penetration_percentage"] == 100.0).all()


@pytest.mark.parametrize("timeframe", ["5m", "15m", "1h", "4h"])
def test_same_obs_on_each_timeframe(timeframe):
    result = detect_ob(bars(STAIRS, timeframe=timeframe), timeframe)
    assert result.ob["creation_time"].tolist() == [
        at(minutes, timeframe) for minutes in (10, 20, 30, 40)
    ]
    assert result.ob["status"].tolist() == [MITIGATED, INVALIDATED, INVALIDATED, ACTIVE]
    assert (result.ob["timeframe"] == timeframe).all()


def test_engine_does_not_depend_on_the_other_feature_engines():
    tree = ast.parse(Path(ob_module.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    project = {name for name in imported if name and name.startswith("smc")}
    assert project == {"smc.config", "smc.store.parquet", "smc.timeutils"}
    # only candle columns are needed
    candles = bars(BULL)[["open_time", "open", "high", "low", "close"]]
    assert len(detect_ob(candles, "5m").ob) == 1


# --- independent plain-loop reference model ------------------------------------------------


def reference_model(candles: pd.DataFrame, step: int):
    """Scan every open OB at every candle. Slow and simple, written without the engine."""
    times = to_ms(candles["open_time"]).tolist()
    opens, high, low, close = (candles[name].tolist() for name in ("open", "high", "low", "close"))
    obs, events = [], []
    candidate = {BULLISH: None, BEARISH: None}
    for i, opened in enumerate(times):
        t = opened + step
        if i and opened - times[i - 1] != step:
            for ob in obs:
                if ob["status"] != INVALIDATED:
                    ob["status"], ob["end"], ob["reason"] = INVALIDATED, t, REASON_GAP
                    events.append((t, ob["id"], "INVALIDATED", ob["pen"], REASON_GAP))
            candidate = {BULLISH: None, BEARISH: None}
        for ob in obs:
            if ob["status"] == INVALIDATED:
                continue
            bullish = ob["direction"] == BULLISH
            size = ob["upper"] - ob["lower"]
            depth = min(ob["upper"] - low[i] if bullish else high[i] - ob["lower"], size)
            through = close[i] < ob["lower"] if bullish else close[i] > ob["upper"]
            deeper = depth > ob["pen"]
            if deeper:
                ob["pen"] = depth
                ob["first"] = ob["first"] or t
                if depth == size:
                    ob["full"] = ob["full"] or t
            if through:
                ob["status"], ob["end"], ob["reason"] = INVALIDATED, t, REASON_CLOSED_THROUGH
                events.append((t, ob["id"], "INVALIDATED", ob["pen"], REASON_CLOSED_THROUGH))
            elif deeper:
                ob["status"] = MITIGATED
                events.append((t, ob["id"], MITIGATION, ob["pen"], ""))
        down, up = close[i] < opens[i], close[i] > opens[i]
        new = []
        s = candidate[BULLISH]
        if not down and s is not None and close[i] > high[s]:
            new.append((BULLISH, s))
            candidate[BULLISH] = None
        s = candidate[BEARISH]
        if not up and s is not None and close[i] < low[s]:
            new.append((BEARISH, s))
            candidate[BEARISH] = None
        if down:
            candidate[BULLISH] = i
        if up:
            candidate[BEARISH] = i
        for direction, s in new:
            # consecutive opposing candles ending at the source, counted backwards
            run, j = 0, s
            while j >= 0 and (j == s or times[j + 1] - times[j] == step) and (
                close[j] < opens[j] if direction == BULLISH else close[j] > opens[j]
            ):
                run, j = run + 1, j - 1
            obs.append(
                {"id": len(obs), "direction": direction, "lower": low[s], "upper": high[s],
                 "source": times[s], "created": t, "run": run, "status": ACTIVE, "pen": 0.0,
                 "first": None, "full": None, "end": None, "reason": ""}
            )
            events.append((t, len(obs) - 1, CREATED, 0.0, ""))
    return obs, events


def assert_matches_reference(result, candles: pd.DataFrame, step: int) -> None:
    obs, events = reference_model(candles, step)
    table = result.ob
    assert len(table) == len(obs)
    for column, key in (
        ("direction", "direction"),
        ("lower_price", "lower"),
        ("upper_price", "upper"),
        ("source_run_length", "run"),
        ("status", "status"),
        ("max_penetration", "pen"),
        ("end_reason", "reason"),
    ):
        assert table[column].tolist() == [ob[key] for ob in obs], column
    for column, key in (("source_candle_time", "source"), ("creation_time", "created")):
        assert to_ms(table[column]).tolist() == [ob[key] for ob in obs]
    for column, key in (
        ("first_touch_time", "first"),
        ("full_penetration_time", "full"),
        ("end_time", "end"),
    ):
        got = [None if pd.isna(v) else int(to_ms([v])[0]) for v in table[column]]
        assert got == [ob[key] for ob in obs], column
    got_events = list(
        zip(
            to_ms(result.events["timestamp"]).tolist(),
            result.events["ob_id"],
            result.events["event"],
            result.events["max_penetration"],
            result.events["end_reason"],
            strict=True,
        )
    )
    assert got_events == events


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_engine_matches_the_reference_model(seed):
    candles = random_walk_candles(START, 3000, seed, "5m")
    result = detect_ob(candles, "5m")
    assert set(result.ob["status"]) == {ACTIVE, MITIGATED, INVALIDATED}
    assert set(result.ob["direction"]) == {BULLISH, BEARISH}
    assert_matches_reference(result, candles, interval_ms("5m"))


def test_engine_matches_the_reference_model_across_gaps():
    candles = random_walk_candles(START, 3000, 11, "5m")
    candles = candles.drop(index=[700, 701, 1500, 2400]).reset_index(drop=True)
    result = detect_ob(candles, "5m")
    assert result.diagnostics.resets == 3
    assert REASON_GAP in set(result.ob["end_reason"])
    assert_matches_reference(result, candles, interval_ms("5m"))


@pytest.mark.parametrize("rows", [STAIRS, NESTED, [*BULL, flat(97.0), (104, 104.5, 97, 98)]])
def test_hand_designed_fixtures_match_the_reference_model(rows):
    assert_matches_reference(run(rows), bars(rows), interval_ms("5m"))


# --- no look-ahead -------------------------------------------------------------------------


@pytest.mark.parametrize(("timeframe", "seed"), [("5m", 1), ("15m", 2), ("1h", 3), ("4h", 4)])
def test_prefix_consistency(timeframe, seed):
    """With candles 0..k the table and log equal the full-history output as known at k."""
    candles = random_walk_candles(START, 160, seed, timeframe)
    step = interval_ms(timeframe)
    full = detect_ob(candles, timeframe)
    assert len(full.ob) >= 10
    stamps = to_ms(full.events["timestamp"])
    open_ms = to_ms(candles["open_time"])

    for k in range(len(candles) + 1):
        known_at = int(open_ms[k - 1] + step if k else open_ms[0])
        prefix = detect_ob(candles.iloc[:k], timeframe)
        expected_events = full.events.loc[stamps <= known_at].reset_index(drop=True)
        pd.testing.assert_frame_equal(prefix.events, expected_events)
        pd.testing.assert_frame_equal(prefix.ob, ob_as_of(full.ob, full.events, known_at))
        as_of = detect_ob(candles, timeframe, as_of_ms=known_at)
        pd.testing.assert_frame_equal(as_of.ob, prefix.ob)


def test_as_of_reconstruction_on_a_hand_designed_series():
    full = run(STAIRS)
    # at 00:35 three OBs exist; none is invalidated yet and the bearish one is not created
    then = ob_as_of(full.ob, full.events, ms("2024-01-01 00:35"))
    assert [(r.ob_id, r.status, r.penetration_percentage) for r in then.itertuples()] == [
        (0, MITIGATED, 50.0),
        (1, MITIGATED, 100.0),
        (2, MITIGATED, 100.0),
    ]
    assert then["end_time"].isna().all() and (then["end_reason"] == "").all()
    assert then["full_penetration_time"].tolist() == [pd.NaT, at(35), at(35)]
    # reading as of the end reproduces the stored table
    at_the_end = ob_as_of(full.ob, full.events, ms("2024-01-02 00:00"))
    pd.testing.assert_frame_equal(at_the_end, full.ob)


def test_future_tampering_cannot_change_what_was_known():
    candles = random_walk_candles(START, 400, 8, "5m")
    cutoff = 250
    before = detect_ob(candles.iloc[:cutoff], "5m")
    assert len(before.ob) > 10

    tampered = candles.copy()
    for column, value in (("high", 1e6), ("low", 1.0), ("close", 500_000.0), ("open", 500_000.0)):
        tampered.loc[cutoff:, column] = value
    after = detect_ob(tampered, "5m")

    known_at = int(to_ms(candles["open_time"])[cutoff - 1]) + interval_ms("5m")
    pd.testing.assert_frame_equal(after.events.iloc[: len(before.events)], before.events)
    assert (to_ms(after.events["timestamp"])[len(before.events) :] > known_at).all()
    pd.testing.assert_frame_equal(ob_as_of(after.ob, after.events, known_at), before.ob)
    # existence, source, trigger, zone and creation time of every earlier OB are unchanged
    static = [
        "ob_id", "direction", "source_candle_time", "trigger_candle_time", "creation_time",
        "lower_price", "upper_price", "source_run_length", "displacement",
    ]
    pd.testing.assert_frame_equal(after.ob.iloc[: len(before.ob)][static], before.ob[static])

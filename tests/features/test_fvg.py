"""FVG engine unit tests on hand-designed candles (no store, no network).

Candles are given as (open, high, low, close). Candle k opens at 00:00 + 5k minutes and closes
five minutes later (scaled for other timeframes). Prices use halves and quarters so that fill
percentages are exact.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from helpers import ms, random_walk_candles
from smc.features.fvg import (
    ACTIVE,
    BEARISH,
    BULLISH,
    CREATED,
    EVENT_COLUMNS,
    FILLED,
    FULL_FILL,
    FVG_COLUMNS,
    INVALIDATED,
    PARTIAL_FILL,
    PARTIALLY_FILLED,
    FvgConfig,
    detect_fvg,
    empty_events,
    empty_fvg,
    fvg_as_of,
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


def run(rows, config=None, **kwargs):
    return detect_fvg(bars(rows, **kwargs), kwargs.get("timeframe", "5m"), config)


def zones(result) -> list[tuple]:
    """(direction, lower, upper, creation time, status, fill %)"""
    return [
        (r.direction, r.lower_price, r.upper_price, r.creation_time, r.status, r.fill_percentage)
        for r in result.fvg.itertuples(index=False)
    ]


def log(result) -> list[tuple]:
    """(timestamp, fvg_id, event, extreme price or None, max penetration, fill %)"""
    return [
        (
            r.timestamp,
            r.fvg_id,
            r.event,
            None if math.isnan(r.extreme_price) else r.extreme_price,
            r.max_penetration,
            r.fill_percentage,
        )
        for r in result.events.itertuples(index=False)
    ]


def later(low: float, close: float = 106.0) -> tuple:
    """A candle after the BULL pattern that creates no new FVG: open 106, high 107."""
    return (106, 107, low, close)


# high[a] = 101 < low[c] = 103  ->  bullish FVG 101-103, known at 00:15
BULL = [(100, 101, 99, 100), (100, 106, 100, 105), (105, 107, 103, 106)]
# low[a] = 99 > high[c] = 97    ->  bearish FVG 97-99, known at 00:15
BEAR = [(100, 101, 99, 100), (100, 100, 94, 95), (95, 97, 93, 94)]


# --- definition ----------------------------------------------------------------------------


def test_bullish_fvg():
    result = run(BULL)
    assert list(result.fvg.columns) == FVG_COLUMNS
    assert zones(result) == [(BULLISH, 101.0, 103.0, at(15), ACTIVE, 0.0)]
    row = result.fvg.iloc[0]
    assert row["gap_size"] == 2.0
    assert row["gap_size_bps"] == pytest.approx(2.0 / 106.0 * 10_000)  # relative to close[c]
    assert row["fvg_id"] == 0 and row["timeframe"] == "5m"


def test_bearish_fvg():
    result = run(BEAR)
    assert zones(result) == [(BEARISH, 97.0, 99.0, at(15), ACTIVE, 0.0)]
    row = result.fvg.iloc[0]
    assert row["gap_size"] == 2.0
    assert row["gap_size_bps"] == pytest.approx(2.0 / 94.0 * 10_000)


def test_creation_timestamp_and_source_candles():
    row = run(BULL).fvg.iloc[0]
    assert row["creation_time"] == row["timestamp"] == at(15)  # close of the third candle
    assert row["source_candle_1_time"] == at(0)
    assert row["source_candle_2_time"] == at(5)
    assert row["source_candle_3_time"] == at(10)
    for column in ("creation_time", "source_candle_1_time", "first_touch_time", "end_time"):
        assert str(run(BULL).fvg[column].dtype) == "datetime64[ms, UTC]"


def test_zero_gap_is_not_an_fvg():
    # high[a] == low[c] exactly, and low[a] == high[c] exactly
    assert run([BULL[0], BULL[1], (105, 107, 101, 106)]).fvg.empty
    assert run([BEAR[0], BEAR[1], (95, 99, 93, 94)]).fvg.empty


def test_overlapping_candles_are_not_an_fvg():
    assert run([BULL[0], BULL[1], (105, 107, 100.5, 106)]).fvg.empty


def test_wicks_define_the_gap_not_bodies():
    # bodies are far apart (100 vs 105-106) but the first candle's wick reaches 104 > low[c]
    assert run([(100, 104, 99, 100), BULL[1], BULL[2]]).fvg.empty
    # the third candle's lower wick, not its body, is the upper boundary
    result = run([BULL[0], BULL[1], (110, 111, 103, 110)])
    assert zones(result) == [(BULLISH, 101.0, 103.0, at(15), ACTIVE, 0.0)]


@pytest.mark.parametrize(
    "middle",
    [
        (100, 106, 100, 105),  # bullish middle candle
        (104, 105, 101.5, 102),  # bearish middle candle
        (102, 102, 102, 102),  # tiny middle candle with no range at all
        (100, 150, 50, 140),  # huge middle candle
    ],
)
def test_middle_candle_is_not_filtered(middle):
    result = run([BULL[0], middle, BULL[2]])
    assert zones(result) == [(BULLISH, 101.0, 103.0, at(15), ACTIVE, 0.0)]


def test_min_gap_bps_filter():
    size_bps = 2.0 / 106.0 * 10_000  # about 188.7
    assert len(run(BULL, FvgConfig(min_gap_bps=188.0)).fvg) == 1
    assert run(BULL, FvgConfig(min_gap_bps=189.0)).fvg.empty
    assert len(run(BULL, FvgConfig(min_gap_bps=size_bps)).fvg) == 1  # the threshold is inclusive
    with pytest.raises(ValueError):
        FvgConfig(min_gap_bps=-1.0)


# --- fills ---------------------------------------------------------------------------------


def test_partial_fill():
    result = run([*BULL, later(102.0)])
    assert zones(result) == [(BULLISH, 101.0, 103.0, at(15), PARTIALLY_FILLED, 50.0)]
    row = result.fvg.iloc[0]
    assert row["first_touch_time"] == at(20)  # close of the first candle inside the gap
    assert row["bars_to_first_touch"] == 1
    assert row["max_penetration"] == 1.0
    assert pd.isna(row["full_fill_time"]) and pd.isna(row["end_time"])
    assert log(result) == [
        (at(15), 0, CREATED, None, 0.0, 0.0),
        (at(20), 0, PARTIAL_FILL, 102.0, 1.0, 50.0),
    ]


def test_bearish_partial_fill():
    result = run([*BEAR, (94, 98.5, 93, 94)])  # high 98.5 inside 97-99
    assert zones(result) == [(BEARISH, 97.0, 99.0, at(15), PARTIALLY_FILLED, 75.0)]
    assert log(result)[1] == (at(20), 0, PARTIAL_FILL, 98.5, 1.5, 75.0)


def test_near_edge_equality_is_not_an_interaction():
    result = run([*BULL, later(103.0)])  # low exactly at the upper boundary
    assert zones(result) == [(BULLISH, 101.0, 103.0, at(15), ACTIVE, 0.0)]
    assert pd.isna(result.fvg.iloc[0]["first_touch_time"])
    assert [event[2] for event in log(result)] == [CREATED]

    bearish = run([*BEAR, (94, 97.0, 93, 94)])  # high exactly at the lower boundary
    assert zones(bearish) == [(BEARISH, 97.0, 99.0, at(15), ACTIVE, 0.0)]
    assert pd.isna(bearish.fvg.iloc[0]["first_touch_time"])


def test_first_touch_is_the_first_candle_inside_the_gap():
    # k3 only touches the edge; k4 is the first candle inside
    result = run([*BULL, later(103.0), later(102.5)])
    row = result.fvg.iloc[0]
    assert (row["first_touch_time"], row["bars_to_first_touch"]) == (at(25), 2)


def test_far_edge_equality_is_a_full_fill():
    result = run([*BULL, later(101.0)])  # low exactly at the lower boundary
    assert zones(result) == [(BULLISH, 101.0, 103.0, at(15), FILLED, 100.0)]
    row = result.fvg.iloc[0]
    assert row["full_fill_time"] == row["end_time"] == row["first_touch_time"] == at(20)
    assert (row["bars_to_full_fill"], row["max_penetration"]) == (1, 2.0)
    assert (row["end_reason"], bool(row["filled_by_close"])) == ("FILLED", False)
    assert log(result)[1] == (at(20), 0, FULL_FILL, 101.0, 2.0, 100.0)

    bearish = run([*BEAR, (94, 99.0, 93, 94)])  # high exactly at the upper boundary
    assert zones(bearish) == [(BEARISH, 97.0, 99.0, at(15), FILLED, 100.0)]


def test_wick_beyond_the_far_edge_with_close_back_inside():
    result = run([*BULL, later(99.0, close=102.0)])
    row = result.fvg.iloc[0]
    assert (row["status"], row["fill_percentage"], row["max_penetration"]) == (FILLED, 100.0, 2.0)
    assert bool(row["filled_by_close"]) is False  # penetration is capped at the gap size
    assert log(result)[1] == (at(20), 0, FULL_FILL, 99.0, 2.0, 100.0)


def test_close_beyond_the_far_edge_sets_filled_by_close():
    result = run([*BULL, later(99.0, close=100.0)])
    row = result.fvg.iloc[0]
    assert (row["status"], bool(row["filled_by_close"])) == (FILLED, True)
    # a close exactly at the far edge is not beyond it
    assert bool(run([*BULL, later(99.0, close=101.0)]).fvg.iloc[0]["filled_by_close"]) is False

    bearish = run([*BEAR, (94, 101, 93, 100)])  # close 100 > upper 99
    assert bool(bearish.fvg.iloc[0]["filled_by_close"]) is True


def test_repeated_touches_log_only_deeper_penetration():
    result = run(
        [*BULL, later(102.5), later(102.75), later(102.5), later(101.5), later(101.0)]
    )
    assert log(result) == [
        (at(15), 0, CREATED, None, 0.0, 0.0),
        (at(20), 0, PARTIAL_FILL, 102.5, 0.5, 25.0),
        # 00:25 is shallower (102.75) and 00:30 is equal (102.5): no event
        (at(35), 0, PARTIAL_FILL, 101.5, 1.5, 75.0),
        (at(40), 0, FULL_FILL, 101.0, 2.0, 100.0),
    ]
    row = result.fvg.iloc[0]
    assert (row["bars_to_first_touch"], row["bars_to_full_fill"]) == (1, 5)


def test_filled_fvg_is_never_touched_again():
    result = run([*BULL, later(100.0), later(102.0), later(100.0)])
    assert [event[2] for event in log(result)] == [CREATED, FULL_FILL]
    assert result.fvg.iloc[0]["end_time"] == at(20)


def test_creating_candle_never_interacts_with_its_own_fvg():
    result = run(BULL)
    assert log(result) == [(at(15), 0, CREATED, None, 0.0, 0.0)]
    for seed in range(3):
        random = detect_fvg(random_walk_candles(START, 1500, seed, "5m"), "5m")
        assert len(random.fvg) > 100
        assert (random.fvg["bars_to_first_touch"].dropna() >= 1).all()
        fills = random.events[random.events["event"] != CREATED]
        created_at = random.fvg.set_index("fvg_id")["creation_time"]
        assert (fills["timestamp"].to_numpy() > created_at.loc[fills["fvg_id"]].to_numpy()).all()


# --- several FVGs --------------------------------------------------------------------------

CONSECUTIVE = [
    (100, 101, 99, 100),
    (100, 104, 100, 104),
    (104, 108, 103, 108),  # creates 101-103
    (108, 112, 106, 112),  # creates 104-106
    (112, 116, 110, 116),  # creates 108-110
]


def test_consecutive_candles_each_create_an_fvg():
    result = run(CONSECUTIVE)
    assert zones(result) == [
        (BULLISH, 101.0, 103.0, at(15), ACTIVE, 0.0),
        (BULLISH, 104.0, 106.0, at(20), ACTIVE, 0.0),
        (BULLISH, 108.0, 110.0, at(25), ACTIVE, 0.0),
    ]
    assert result.fvg["fvg_id"].tolist() == [0, 1, 2]


def test_one_candle_interacts_with_several_fvgs_independently():
    result = run([*CONSECUTIVE, (116, 116, 102, 103)])  # one candle falls through all three
    assert zones(result) == [
        (BULLISH, 101.0, 103.0, at(15), PARTIALLY_FILLED, 50.0),
        (BULLISH, 104.0, 106.0, at(20), FILLED, 100.0),
        (BULLISH, 108.0, 110.0, at(25), FILLED, 100.0),
    ]
    # the three updates share a timestamp and are logged in creation order
    assert log(result)[3:] == [
        (at(30), 0, PARTIAL_FILL, 102.0, 1.0, 50.0),
        (at(30), 1, FULL_FILL, 102.0, 2.0, 100.0),
        (at(30), 2, FULL_FILL, 102.0, 2.0, 100.0),
    ]
    assert result.fvg["filled_by_close"].tolist() == [False, True, True]
    assert result.fvg["bars_to_full_fill"].tolist() == [pd.NA, 2, 1]


OVERLAP = [
    *BULL,  # 0: bullish 101-103, known 00:15
    (106, 106, 101.5, 101.75),
    (101.75, 102, 101.25, 101.5),  # 1: bearish 102-103 (low[k2] 103 > high 102), known 00:25
    (101.5, 108, 101.5, 107),
    (107, 109, 104, 108),  # 2: bullish 102-104 (high[k4] 102 < low 104), known 00:35
    (108, 109, 102.5, 108),
    (108, 109, 100, 108),
]


def test_overlapping_bullish_and_bearish_fvgs_are_independent():
    result = run(OVERLAP)
    assert zones(result) == [
        (BULLISH, 101.0, 103.0, at(15), FILLED, 100.0),
        (BEARISH, 102.0, 103.0, at(25), FILLED, 100.0),  # overlaps the bullish 101-103
        (BULLISH, 102.0, 104.0, at(35), FILLED, 100.0),  # overlaps the bullish 101-103
    ]
    assert log(result) == [
        (at(15), 0, CREATED, None, 0.0, 0.0),
        (at(20), 0, PARTIAL_FILL, 101.5, 1.5, 75.0),
        (at(25), 0, PARTIAL_FILL, 101.25, 1.75, 87.5),
        (at(25), 1, CREATED, None, 0.0, 0.0),
        (at(30), 1, FULL_FILL, 108.0, 1.0, 100.0),
        (at(35), 2, CREATED, None, 0.0, 0.0),
        # 102.5 is inside both bullish zones, but only deeper for the newer one
        (at(40), 2, PARTIAL_FILL, 102.5, 1.5, 75.0),
        (at(45), 0, FULL_FILL, 100.0, 2.0, 100.0),
        (at(45), 2, FULL_FILL, 100.0, 2.0, 100.0),
    ]


NESTED = [
    (100, 101, 99, 100),
    (100, 115, 100, 114),
    (114, 116, 109, 115),  # 0: bullish 101-109, known 00:15
    (115, 115, 104, 104.5),
    (104.5, 105, 104, 104.5),  # 1: bearish 105-109, inside the bullish zone, known 00:25
    (104.5, 108, 104.5, 107.5),
    (107.5, 108.5, 107, 108),  # 2: bullish 105-107, inside the bullish zone, known 00:35
    (108, 108.5, 103, 103.5),
]


def test_nested_fvgs_are_independent():
    result = run(NESTED)
    assert zones(result) == [
        (BULLISH, 101.0, 109.0, at(15), PARTIALLY_FILLED, 75.0),
        (BEARISH, 105.0, 109.0, at(25), PARTIALLY_FILLED, 87.5),
        (BULLISH, 105.0, 107.0, at(35), FILLED, 100.0),
    ]
    assert log(result) == [
        (at(15), 0, CREATED, None, 0.0, 0.0),
        (at(20), 0, PARTIAL_FILL, 104.0, 5.0, 62.5),
        (at(25), 1, CREATED, None, 0.0, 0.0),
        (at(30), 1, PARTIAL_FILL, 108.0, 3.0, 75.0),
        (at(35), 1, PARTIAL_FILL, 108.5, 3.5, 87.5),
        (at(35), 2, CREATED, None, 0.0, 0.0),
        (at(40), 0, PARTIAL_FILL, 103.0, 6.0, 75.0),
        (at(40), 2, FULL_FILL, 103.0, 2.0, 100.0),
    ]


def test_identical_boundaries_are_separate_fvgs():
    result = run(
        [
            *BULL,  # 0: bullish 101-103
            (106, 106, 99, 100),  # fills it
            (100, 101, 99, 100),  # 1: bearish 101-103 (low[k2] 103 > high 101)
            (100, 106, 100, 105),  # fills that
            (105, 107, 103, 106),  # 2: bullish 101-103 again
        ]
    )
    assert zones(result) == [
        (BULLISH, 101.0, 103.0, at(15), FILLED, 100.0),
        (BEARISH, 101.0, 103.0, at(25), FILLED, 100.0),
        (BULLISH, 101.0, 103.0, at(35), ACTIVE, 0.0),
    ]
    assert result.fvg["fvg_id"].tolist() == [0, 1, 2]


def test_one_candle_fills_an_old_fvg_and_then_creates_a_new_one():
    result = run(
        [
            *BEAR,  # 0: bearish 97-99
            (94, 95, 93, 94.5),
            (94.5, 96.5, 94, 96),
            (96, 100, 96, 99.5),  # high 100 fills 97-99; low 96 > high[k3] 95 creates 95-96
        ]
    )
    assert zones(result) == [
        (BEARISH, 97.0, 99.0, at(15), FILLED, 100.0),
        (BULLISH, 95.0, 96.0, at(30), ACTIVE, 0.0),
    ]
    # same timestamp: the update of the old FVG is logged before the creation of the new one
    assert log(result)[1:] == [
        (at(30), 0, FULL_FILL, 100.0, 2.0, 100.0),
        (at(30), 1, CREATED, None, 0.0, 0.0),
    ]
    assert bool(result.fvg.iloc[0]["filled_by_close"]) is True


def test_one_triple_cannot_be_both_bullish_and_bearish():
    for seed in range(3):
        fvg = detect_fvg(random_walk_candles(START, 2000, seed, "5m"), "5m").fvg
        assert not fvg["creation_time"].duplicated().any()


# --- insufficient data, gaps, bad data -----------------------------------------------------


@pytest.mark.parametrize("count", [0, 1, 2])
def test_insufficient_candles_give_no_fvg(count):
    result = run(BULL[:count])
    assert result.fvg.empty and result.events.empty
    assert list(result.fvg.columns) == FVG_COLUMNS
    assert list(result.events.columns) == EVENT_COLUMNS
    assert result.fvg.dtypes.equals(empty_fvg().dtypes)
    assert result.events.dtypes.equals(empty_events().dtypes)


def test_no_fvg_before_the_third_candle_has_closed():
    candles = bars(BULL)
    assert detect_fvg(candles.iloc[:2], "5m").fvg.empty
    still_open = ms("2024-01-01 00:14")  # the third candle (00:10) has not closed
    assert detect_fvg(candles, "5m", as_of_ms=still_open).fvg.empty
    assert len(detect_fvg(candles, "5m", as_of_ms=ms("2024-01-01 00:15")).fvg) == 1


def test_missing_candle_inside_the_pattern_gives_no_fvg():
    candles = bars(BULL).drop(index=[1]).reset_index(drop=True)  # first and third only
    assert detect_fvg(candles, "5m").fvg.empty

    # two candles before the hole and two after: no triple may bridge it
    rows = [BULL[0], BULL[1], (0, 0, 0, 0), BULL[2], (106, 110, 105, 109)]
    gapped = bars(rows).drop(index=[2]).reset_index(drop=True)
    assert detect_fvg(gapped, "5m").fvg.empty


def test_missing_candle_after_creation_invalidates_open_fvgs():
    rows = [*BULL, later(102.5), later(102.75), (106, 107, 90, 91)]
    assert zones(run(rows))[0][4] == FILLED  # without a gap the last candle fills it

    gapped = bars(rows).drop(index=[4]).reset_index(drop=True)
    result = detect_fvg(gapped, "5m")

    assert zones(result) == [(BULLISH, 101.0, 103.0, at(15), INVALIDATED, 25.0)]
    row = result.fvg.iloc[0]
    assert (row["end_reason"], row["end_time"]) == ("GAP", at(30))
    assert pd.isna(row["full_fill_time"]) and row["max_penetration"] == 0.5
    assert log(result) == [
        (at(15), 0, CREATED, None, 0.0, 0.0),
        (at(20), 0, PARTIAL_FILL, 102.5, 0.5, 25.0),
        (at(30), 0, "INVALIDATED", None, 0.5, 25.0),
    ]
    assert result.diagnostics.resets == 1


def test_incomplete_candle_is_treated_as_missing():
    candles = bars(BULL)
    candles["base_count"] = 5
    assert len(detect_fvg(candles, "5m").fvg) == 1
    candles.loc[1, "base_count"] = 4  # middle candle built over a hole in the 1m data
    assert detect_fvg(candles, "5m").fvg.empty


def test_non_finite_or_conflicting_candle_is_treated_as_missing():
    broken = bars(BULL)
    broken.loc[1, "close"] = float("nan")
    result = detect_fvg(broken, "5m")
    assert result.fvg.empty and result.diagnostics.invalid_close == 1

    candles = bars(BULL)
    conflict = candles.iloc[[1]].copy()
    conflict["high"] = 500.0
    assert detect_fvg(pd.concat([candles, conflict], ignore_index=True), "5m").fvg.empty


# --- determinism, ordering, timeframes -----------------------------------------------------


def test_repeat_runs_are_identical():
    candles = random_walk_candles(START, 1500, 4, "5m")
    first, again = detect_fvg(candles, "5m"), detect_fvg(candles.copy(), "5m")
    pd.testing.assert_frame_equal(again.fvg, first.fvg)
    pd.testing.assert_frame_equal(again.events, first.events)


def test_shuffled_input_gives_identical_output():
    candles = random_walk_candles(START, 1500, 4, "5m")
    first = detect_fvg(candles, "5m")
    shuffled = detect_fvg(candles.sample(frac=1.0, random_state=9).reset_index(drop=True), "5m")
    pd.testing.assert_frame_equal(shuffled.fvg, first.fvg)
    pd.testing.assert_frame_equal(shuffled.events, first.events)


def test_event_ordering_is_deterministic():
    events = detect_fvg(random_walk_candles(START, 3000, 6, "5m"), "5m").events
    assert events["timestamp"].is_monotonic_increasing
    for _, group in events.groupby("timestamp", sort=False):
        kinds = group["event"].tolist()
        updates = group[group["event"] != CREATED]
        # updates of existing FVGs come first, in creation order; a creation is always last
        assert kinds.count(CREATED) <= 1
        assert CREATED not in kinds[:-1]
        assert updates["fvg_id"].is_monotonic_increasing and updates["fvg_id"].is_unique


def test_fill_percentage_never_decreases_in_the_log():
    result = detect_fvg(random_walk_candles(START, 3000, 7, "5m"), "5m")
    for _, group in result.events.groupby("fvg_id"):
        assert group["fill_percentage"].is_monotonic_increasing
        assert group["max_penetration"].is_monotonic_increasing
        kinds = group["event"].tolist()
        assert kinds[0] == CREATED and kinds.count(CREATED) == 1
        assert all(kind == PARTIAL_FILL for kind in kinds[1:-1])  # terminal events come last
    partial = result.events[result.events["event"] == PARTIAL_FILL]
    assert ((partial["fill_percentage"] > 0) & (partial["fill_percentage"] < 100)).all()


@pytest.mark.parametrize("timeframe", ["5m", "15m", "1h", "4h"])
def test_same_fvgs_on_each_timeframe(timeframe):
    result = detect_fvg(bars(NESTED, timeframe=timeframe), timeframe)
    expected = [at(minutes, timeframe) for minutes in (15, 25, 35)]
    assert result.fvg["creation_time"].tolist() == expected
    assert result.fvg["status"].tolist() == [PARTIALLY_FILLED, PARTIALLY_FILLED, FILLED]
    assert (result.fvg["timeframe"] == timeframe).all()


# --- independent plain-loop reference model ------------------------------------------------


def reference_model(candles: pd.DataFrame, step: int):
    """Scan every open FVG at every candle. Slow and simple, written without the engine."""
    opens = to_ms(candles["open_time"]).tolist()
    high, low, close = (candles[name].tolist() for name in ("high", "low", "close"))
    fvgs, events = [], []
    for i, opened in enumerate(opens):
        t = opened + step
        if i and opened - opens[i - 1] != step:
            for f in fvgs:
                if f["status"] in (ACTIVE, PARTIALLY_FILLED):
                    f["status"], f["end"] = INVALIDATED, t
                    events.append((t, f["id"], "INVALIDATED", f["pen"]))
        for f in fvgs:
            if f["status"] not in (ACTIVE, PARTIALLY_FILLED):
                continue
            size = f["upper"] - f["lower"]
            if f["direction"] == BULLISH:
                reached_far, depth = low[i] <= f["lower"], f["upper"] - low[i]
            else:
                reached_far, depth = high[i] >= f["upper"], high[i] - f["lower"]
            if reached_far:
                f["status"], f["end"], f["pen"] = FILLED, t, size
                f["first"] = f["first"] or t
                events.append((t, f["id"], FULL_FILL, size))
            elif depth > f["pen"]:
                f["status"], f["pen"] = PARTIALLY_FILLED, depth
                f["first"] = f["first"] or t
                events.append((t, f["id"], PARTIAL_FILL, depth))
        consecutive = i >= 2 and opens[i] - opens[i - 2] == 2 * step
        if consecutive and high[i - 2] < low[i]:
            new = (BULLISH, high[i - 2], low[i])
        elif consecutive and low[i - 2] > high[i]:
            new = (BEARISH, high[i], low[i - 2])
        else:
            continue
        fvgs.append(
            {"id": len(fvgs), "direction": new[0], "lower": new[1], "upper": new[2],
             "created": t, "status": ACTIVE, "pen": 0.0, "first": None, "end": None}
        )
        events.append((t, len(fvgs) - 1, CREATED, 0.0))
    return fvgs, events


def assert_matches_reference(result, candles: pd.DataFrame, step: int) -> None:
    fvgs, events = reference_model(candles, step)
    table = result.fvg
    assert len(table) == len(fvgs)
    assert table["direction"].tolist() == [f["direction"] for f in fvgs]
    assert table["lower_price"].tolist() == [f["lower"] for f in fvgs]
    assert table["upper_price"].tolist() == [f["upper"] for f in fvgs]
    assert to_ms(table["creation_time"]).tolist() == [f["created"] for f in fvgs]
    assert table["status"].tolist() == [f["status"] for f in fvgs]
    assert table["max_penetration"].tolist() == [f["pen"] for f in fvgs]
    for column, key in (("first_touch_time", "first"), ("end_time", "end")):
        got = [None if pd.isna(v) else int(to_ms([v])[0]) for v in table[column]]
        assert got == [f[key] for f in fvgs]
    got_events = list(
        zip(
            to_ms(result.events["timestamp"]).tolist(),
            result.events["fvg_id"],
            result.events["event"],
            result.events["max_penetration"],
            strict=True,
        )
    )
    assert got_events == events


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_engine_matches_the_reference_model(seed):
    candles = random_walk_candles(START, 3000, seed, "5m")
    result = detect_fvg(candles, "5m")
    assert set(result.fvg["status"]) == {ACTIVE, PARTIALLY_FILLED, FILLED}
    assert_matches_reference(result, candles, interval_ms("5m"))


def test_engine_matches_the_reference_model_across_gaps():
    candles = random_walk_candles(START, 3000, 11, "5m")
    candles = candles.drop(index=[700, 701, 1500, 2400]).reset_index(drop=True)
    result = detect_fvg(candles, "5m")
    assert result.diagnostics.resets == 3
    assert INVALIDATED in set(result.fvg["status"])
    assert_matches_reference(result, candles, interval_ms("5m"))


@pytest.mark.parametrize("rows", [OVERLAP, NESTED, CONSECUTIVE])
def test_hand_designed_fixtures_match_the_reference_model(rows):
    assert_matches_reference(run(rows), bars(rows), interval_ms("5m"))


# --- no look-ahead -------------------------------------------------------------------------


@pytest.mark.parametrize(("timeframe", "seed"), [("5m", 1), ("15m", 2), ("1h", 3), ("4h", 4)])
def test_prefix_consistency(timeframe, seed):
    """With candles 0..k the table and log equal the full-history output as known at k."""
    candles = random_walk_candles(START, 160, seed, timeframe)
    step = interval_ms(timeframe)
    full = detect_fvg(candles, timeframe)
    assert len(full.fvg) >= 10
    stamps = to_ms(full.events["timestamp"])
    open_ms = to_ms(candles["open_time"])

    for k in range(len(candles) + 1):
        known_at = int(open_ms[k - 1] + step if k else open_ms[0])
        prefix = detect_fvg(candles.iloc[:k], timeframe)
        expected_events = full.events.loc[stamps <= known_at].reset_index(drop=True)
        pd.testing.assert_frame_equal(prefix.events, expected_events)
        pd.testing.assert_frame_equal(prefix.fvg, fvg_as_of(full.fvg, full.events, known_at))
        as_of = detect_fvg(candles, timeframe, as_of_ms=known_at)
        pd.testing.assert_frame_equal(as_of.fvg, prefix.fvg)


def test_as_of_reconstruction_on_a_hand_designed_series():
    full = run(OVERLAP)
    # at 00:25 only the first two FVGs exist; the first is 87.5% filled, the second untouched
    then = fvg_as_of(full.fvg, full.events, ms("2024-01-01 00:25"))
    assert [(r.fvg_id, r.status, r.fill_percentage) for r in then.itertuples()] == [
        (0, PARTIALLY_FILLED, 87.5),
        (1, ACTIVE, 0.0),
    ]
    assert then["full_fill_time"].isna().all() and then["end_time"].isna().all()
    assert then["filled_by_close"].tolist() == [False, False]  # the later fill is not visible
    assert then.iloc[0]["first_touch_time"] == at(20)
    # reading as of the end reproduces the stored table
    at_the_end = fvg_as_of(full.fvg, full.events, ms("2024-01-02 00:00"))
    pd.testing.assert_frame_equal(at_the_end, full.fvg)


def test_future_tampering_cannot_change_what_was_known():
    candles = random_walk_candles(START, 400, 8, "5m")
    cutoff = 250
    before = detect_fvg(candles.iloc[:cutoff], "5m")
    assert len(before.fvg) > 10

    tampered = candles.copy()
    for column, value in (("high", 1e6), ("low", 1.0), ("close", 500_000.0), ("open", 500_000.0)):
        tampered.loc[cutoff:, column] = value
    after = detect_fvg(tampered, "5m")

    known_at = int(to_ms(candles["open_time"])[cutoff - 1]) + interval_ms("5m")
    pd.testing.assert_frame_equal(after.events.iloc[: len(before.events)], before.events)
    assert (to_ms(after.events["timestamp"])[len(before.events) :] > known_at).all()
    pd.testing.assert_frame_equal(fvg_as_of(after.fvg, after.events, known_at), before.fvg)
    # an FVG that existed at the cutoff still exists, with the same boundaries
    static = ["fvg_id", "direction", "lower_price", "upper_price", "creation_time", "gap_size_bps"]
    pd.testing.assert_frame_equal(after.fvg.iloc[: len(before.fvg)][static], before.fvg[static])

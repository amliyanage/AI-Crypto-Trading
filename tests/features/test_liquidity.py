"""Liquidity engine unit tests on hand-designed candle series (no store, no network).

Fixtures use left_bars = right_bars = 1 and an equal tolerance of 10 bps (0.1%). Unless a test
overrides them, every candle has high = close + 1 and low = close - 1. Candle k opens at
00:00 + 5k minutes and closes five minutes later (scaled for other timeframes).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import ms, random_walk_candles
from smc.features.liquidity import (
    ACTIVE,
    BSL,
    EQUAL_HIGH,
    EQUAL_LOW,
    INVALIDATED,
    LEVEL_COLUMNS,
    REASON_CLOSED_THROUGH,
    REASON_GAP,
    REASON_MERGED,
    SSL,
    SWEEP_COLUMNS,
    SWEPT,
    SWING_HIGH,
    SWING_LOW,
    LiquidityConfig,
    detect_liquidity,
    empty_levels,
    empty_sweeps,
    levels_as_of,
    parse_source_times,
    run_liquidity,
)
from smc.features.structure import BOS, CHOCH, detect_structure
from smc.features.swings import HIGH, LOW, SwingConfig
from smc.timeutils import from_ms, interval_ms, to_ms

START = ms("2024-01-01 00:00")
CFG1 = SwingConfig(left_bars=1, right_bars=1)
CFG3 = SwingConfig(left_bars=3, right_bars=3)
TOL10 = LiquidityConfig(equal_tolerance_bps=10.0)


def series(closes, *, highs=None, lows=None, timeframe="5m", start=START) -> pd.DataFrame:
    """Candles from closes; `highs` / `lows` are {index: value} overrides for wicks."""
    close = np.asarray(closes, dtype="float64")
    high, low = close + 1.0, close - 1.0
    for index, value in (highs or {}).items():
        high[index] = value
    for index, value in (lows or {}).items():
        low[index] = value
    open_ms = start + np.arange(len(close), dtype="int64") * interval_ms(timeframe)
    return pd.DataFrame(
        {"open_time": from_ms(open_ms), "open": close, "high": high, "low": low, "close": close}
    )


def at(minutes: float, timeframe: str = "5m") -> pd.Timestamp:
    """Time `minutes` after START on the 5m scale, stretched for other timeframes."""
    scale = interval_ms(timeframe) / interval_ms("5m")
    return pd.Timestamp(START, unit="ms", tz="UTC") + pd.Timedelta(minutes=minutes * scale)


def run(closes, *, config=TOL10, swing_config=CFG1, **kwargs):
    return detect_liquidity(series(closes, **kwargs), "5m", swing_config, config)


def sweeps_of(result) -> list[tuple]:
    """(timestamp, side, source, level price, level time, creation time, sweep price, close,
    penetration, rejection)"""
    return [
        (
            row.timestamp,
            row.side,
            row.source,
            row.level_price,
            row.level_time,
            row.creation_time,
            row.sweep_price,
            row.close_price,
            row.penetration,
            row.rejection,
        )
        for row in result.sweeps.itertuples(index=False)
    ]


def levels_of(result) -> list[tuple]:
    """(side, source, level price, level time, creation time, status, end reason, end time)"""
    return [
        (
            row.side,
            row.source,
            row.level_price,
            row.level_time,
            row.creation_time,
            row.status,
            row.end_reason,
            None if pd.isna(row.end_time) else row.end_time,
        )
        for row in result.levels.itertuples(index=False)
    ]


# Swing high 105 at 00:05 (confirmed 00:15) and swing low 100 at 00:15 (confirmed 00:25).
BASE = [100, 104, 102, 101, 103]
BSL_105 = (BSL, SWING_HIGH, 105.0, at(5), at(15))
SSL_100 = (SSL, SWING_LOW, 100.0, at(15), at(25))


# --- levels --------------------------------------------------------------------------------


def test_confirmed_swings_create_liquidity_levels():
    result = run(BASE)
    assert list(result.levels.columns) == LEVEL_COLUMNS
    assert levels_of(result) == [
        (*BSL_105, ACTIVE, "", None),  # buy-side liquidity above the swing high
        (*SSL_100, ACTIVE, "", None),  # sell-side liquidity below the swing low
    ]
    assert result.levels["level_id"].tolist() == [0, 1]
    assert result.levels["source_count"].tolist() == [1, 1]
    assert result.levels["source_times"].tolist() == [
        "2024-01-01T00:05:00Z",
        "2024-01-01T00:15:00Z",
    ]
    assert result.sweeps.empty


def test_level_creation_time_is_the_swing_confirmation_time():
    result = run(BASE)
    swings = result.swings
    assert result.levels["creation_time"].tolist() == swings["confirmation_time"].tolist()
    assert result.levels["level_time"].tolist() == swings["formation_time"].tolist()
    for column in ("level_time", "creation_time", "end_time"):
        assert str(result.levels[column].dtype) == "datetime64[ms, UTC]"


# --- sweeps: wick through and close back ---------------------------------------------------


def test_buy_side_sweep_wick_above_high_and_close_below():
    result = run(BASE + [104], highs={5: 106.0})
    assert list(result.sweeps.columns) == SWEEP_COLUMNS
    assert sweeps_of(result) == [(at(30), *BSL_105, 106.0, 104.0, 1.0, 1.0)]
    assert levels_of(result)[0] == (*BSL_105, SWEPT, "SWEPT", at(30))
    assert levels_of(result)[1] == (*SSL_100, ACTIVE, "", None)


def test_sell_side_sweep_wick_below_low_and_close_above():
    result = run(BASE + [101], lows={5: 98.0})
    assert sweeps_of(result) == [(at(30), *SSL_100, 98.0, 101.0, 2.0, 1.0)]
    assert levels_of(result)[1] == (*SSL_100, SWEPT, "SWEPT", at(30))


def test_sweep_fields():
    sweep = run(BASE + [104], highs={5: 106.0}).sweeps.iloc[0]
    assert sweep["timestamp"] == at(30)  # close of the sweep candle
    assert sweep["confirmation_time"] == sweep["timestamp"]
    assert sweep["sweep_time"] == at(25)  # open of the sweep candle
    assert (sweep["timeframe"], sweep["type"], sweep["status"]) == ("5m", "SWEEP", SWEPT)
    assert (sweep["level_id"], sweep["source_count"]) == (0, 1)
    assert sweep["source_times"] == "2024-01-01T00:05:00Z"
    assert sweep["bars_since_level"] == 4
    assert bool(sweep["confirmed"]) is True
    for column in ("timestamp", "sweep_time", "level_time", "creation_time"):
        assert str(run(BASE + [104], highs={5: 106.0}).sweeps[column].dtype) == (
            "datetime64[ms, UTC]"
        )


# --- not a sweep ---------------------------------------------------------------------------


def test_close_beyond_high_is_not_a_sweep():
    result = run(BASE + [107])
    assert result.sweeps.empty
    assert levels_of(result)[0] == (*BSL_105, INVALIDATED, REASON_CLOSED_THROUGH, at(30))


def test_close_beyond_low_is_not_a_sweep():
    result = run(BASE + [99.5])
    assert result.sweeps.empty
    assert levels_of(result)[1] == (*SSL_100, INVALIDATED, REASON_CLOSED_THROUGH, at(30))


def test_touch_without_penetration_does_nothing():
    high_touch = run(BASE + [104], highs={5: 105.0})  # high exactly at the level
    assert high_touch.sweeps.empty
    assert levels_of(high_touch)[0] == (*BSL_105, ACTIVE, "", None)

    low_touch = run(BASE + [101], lows={5: 100.0})  # low exactly at the level
    assert low_touch.sweeps.empty
    assert levels_of(low_touch)[1] == (*SSL_100, ACTIVE, "", None)


def test_wick_through_with_close_exactly_at_the_level_is_not_a_sweep():
    above = run(BASE + [105.0], highs={5: 106.0})
    assert above.sweeps.empty
    assert levels_of(above)[0] == (*BSL_105, INVALIDATED, REASON_CLOSED_THROUGH, at(30))

    below = run(BASE + [100.0], lows={5: 99.0})
    assert below.sweeps.empty
    assert levels_of(below)[1] == (*SSL_100, INVALIDATED, REASON_CLOSED_THROUGH, at(30))


# --- break vs sweep: the structure and liquidity engines stay separate ---------------------


def test_wick_is_a_sweep_but_not_a_structure_break():
    candles = series(BASE + [104], highs={5: 106.0})
    assert len(detect_liquidity(candles, "5m", CFG1, TOL10).sweeps) == 1
    assert detect_structure(candles, "5m", CFG1).events.empty


def test_close_beyond_is_a_structure_break_but_not_a_sweep():
    candles = series(BASE + [107])
    assert detect_structure(candles, "5m", CFG1).events["type"].tolist() == [BOS]
    assert detect_liquidity(candles, "5m", CFG1, TOL10).sweeps.empty


def test_wick_through_a_protected_level_is_a_sweep_of_the_swing_not_a_choch():
    # after the BOS the protected low is 100, which is also the swing low at 00:15.
    # k6 wicks to 99 and closes at 101.
    candles = series(BASE + [107, 101], lows={6: 99.0})
    structure = detect_structure(candles, "5m", CFG1)
    assert structure.events["type"].tolist() == [BOS]  # no CHoCH, no internal break
    assert structure.state.protected.price == 100.0  # the protected level is untouched

    liquidity = detect_liquidity(candles, "5m", CFG1, TOL10)
    # the sweep is of the swing-low liquidity level, with its own identity
    assert sweeps_of(liquidity) == [(at(35), *SSL_100, 99.0, 101.0, 1.0, 1.0)]


def test_close_through_a_protected_level_is_a_choch_not_a_sweep():
    candles = series(BASE + [107, 99.9])
    assert detect_structure(candles, "5m", CFG1).events["type"].tolist() == [BOS, CHOCH]
    liquidity = detect_liquidity(candles, "5m", CFG1, TOL10)
    assert liquidity.sweeps.empty
    assert levels_of(liquidity)[1] == (*SSL_100, INVALIDATED, REASON_CLOSED_THROUGH, at(35))


def test_liquidity_output_contains_no_structure_events():
    result = detect_liquidity(random_walk_candles(START, 800, 3, "5m"), "5m", CFG1, TOL10)
    assert set(result.sweeps["type"]) == {"SWEEP"}
    assert set(result.sweeps["source"]) <= {SWING_HIGH, SWING_LOW, EQUAL_HIGH, EQUAL_LOW}


# --- duplicates and repeated tests ---------------------------------------------------------


def test_level_is_consumed_by_its_first_sweep():
    # three candles in a row wick above 105; only the first sweeps it
    result = run(BASE + [104, 104, 104], highs={5: 106.0, 6: 106.5, 7: 107.0})
    assert sweeps_of(result) == [(at(30), *BSL_105, 106.0, 104.0, 1.0, 1.0)]


def test_level_closed_through_cannot_be_swept_later():
    # k5 closes above 105 (invalidating it); k6 then wicks above 105 and closes below
    result = run(BASE + [106, 104], highs={6: 106.5})
    assert [s[3] for s in sweeps_of(result)] == []
    assert levels_of(result)[0][5:7] == (INVALIDATED, REASON_CLOSED_THROUGH)


def test_no_level_is_swept_twice_on_random_data():
    for seed in range(4):
        candles = random_walk_candles(START, 1500, seed, "5m")
        result = detect_liquidity(candles, "5m", CFG1, TOL10)
        assert len(result.sweeps) > 50
        assert not result.sweeps["level_id"].duplicated().any()
        assert (result.levels["status"] == SWEPT).sum() == len(result.sweeps)


# --- equal highs and equal lows ------------------------------------------------------------


def test_equal_highs_within_tolerance_form_one_pool():
    # swing highs 105 (00:05) and 104.95 (00:15): 0.05 apart, tolerance is 0.105
    result = run([100, 104, 102, 103.95, 102, 104], highs={5: 105.5})
    levels = levels_of(result)
    assert levels[0] == (*BSL_105, INVALIDATED, REASON_MERGED, at(25))
    # the pool keeps the higher price and is known when the second high is confirmed
    assert levels[2] == (BSL, EQUAL_HIGH, 105.0, at(5), at(25), SWEPT, "SWEPT", at(30))
    assert result.levels.loc[2, "source_count"] == 2
    assert result.levels.loc[2, "source_times"] == "2024-01-01T00:05:00Z|2024-01-01T00:15:00Z"
    # one sweep for the pool, not one per high
    assert sweeps_of(result) == [
        (at(30), BSL, EQUAL_HIGH, 105.0, at(5), at(25), 105.5, 104.0, 0.5, 1.0)
    ]
    assert list(parse_source_times(result.sweeps.loc[0, "source_times"])) == [at(5), at(15)]


def test_equal_lows_within_tolerance_form_one_pool():
    result = run([100, 96, 98, 96.05, 98, 96], lows={5: 94.5})
    levels = levels_of(result)
    assert levels[0] == (SSL, SWING_LOW, 95.0, at(5), at(15), INVALIDATED, REASON_MERGED, at(25))
    assert levels[2] == (SSL, EQUAL_LOW, 95.0, at(5), at(25), SWEPT, "SWEPT", at(30))
    assert sweeps_of(result) == [
        (at(30), SSL, EQUAL_LOW, 95.0, at(5), at(25), 94.5, 96.0, 0.5, 1.0)
    ]


def test_highs_outside_the_tolerance_stay_separate_levels():
    closes, wick = [100, 104, 102, 103.95, 102, 104], {5: 105.5}
    for config in (LiquidityConfig(equal_tolerance_bps=4.0), LiquidityConfig(0.0)):
        result = run(closes, highs=wick, config=config)  # 4 bps of 105 is 0.042 < 0.05
        assert EQUAL_HIGH not in set(result.levels["source"])
        # the wick takes both separate levels, nearest first
        assert [(s[2], s[3]) for s in sweeps_of(result)] == [
            (SWING_HIGH, 104.95),
            (SWING_HIGH, 105.0),
        ]


def test_exactly_equal_highs_merge_even_with_zero_tolerance():
    # k5 touches 105 exactly and becomes a second swing high at the same price
    result = run(
        BASE + [104, 104, 104], highs={5: 105.0, 6: 105.0, 7: 105.5}, config=LiquidityConfig(0.0)
    )
    assert sweeps_of(result) == [
        (at(40), BSL, EQUAL_HIGH, 105.0, at(5), at(35), 105.5, 104.0, 0.5, 1.0)
    ]
    assert result.sweeps.loc[0, "source_times"] == "2024-01-01T00:05:00Z|2024-01-01T00:25:00Z"


def test_three_equal_highs_make_one_pool_with_three_sources():
    closes = [100, 104, 102, 103.95, 102, 103.97, 102, 104]
    result = run(closes, highs={7: 105.5})
    pools = result.levels[result.levels["source"] == EQUAL_HIGH]
    assert pools["source_count"].tolist() == [2, 3]
    assert pools["status"].tolist() == [INVALIDATED, SWEPT]  # the 2-pool was replaced by the 3-pool
    assert len(result.sweeps) == 1
    sweep = result.sweeps.iloc[0]
    assert (sweep["source"], sweep["source_count"], sweep["level_price"]) == (EQUAL_HIGH, 3, 105.0)
    assert list(parse_source_times(sweep["source_times"])) == [at(5), at(15), at(25)]


def _manual_swings(rows) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["type", "price", "formation_time", "confirmation_time"]
    )


def _arrays(closes, highs=None, lows=None):
    candles = series(closes, highs=highs, lows=lows)
    return (
        to_ms(candles["open_time"]),
        candles["high"].to_numpy(),
        candles["low"].to_numpy(),
        candles["close"].to_numpy(),
    )


def test_pool_price_is_the_most_extreme_source():
    # hand-made swings: the later high (105.05) is slightly above the earlier one (105)
    swings = _manual_swings(
        [(HIGH, 105.0, at(5), at(15)), (HIGH, 105.05, at(20), at(30))]
    )
    arrays = _arrays([100] * 8)
    levels, _, _ = run_liquidity(*arrays, swings, "5m", TOL10)
    pool = levels.iloc[1]
    assert (pool["source"], pool["level_price"], pool["level_time"]) == (
        EQUAL_HIGH, 105.05, at(20),
    )

    low_swings = _manual_swings([(LOW, 95.0, at(5), at(15)), (LOW, 94.95, at(20), at(30))])
    levels, _, _ = run_liquidity(*arrays, low_swings, "5m", TOL10)
    assert (levels.iloc[1]["source"], levels.iloc[1]["level_price"]) == (EQUAL_LOW, 94.95)


# --- multiple and nested levels ------------------------------------------------------------

NESTED = [100, 104, 102, 103, 102]  # swing highs 105 (00:05) and 104 (00:15), both active
BSL_104 = (BSL, SWING_HIGH, 104.0, at(15), at(25))


def test_one_candle_sweeps_two_nested_levels():
    result = run(NESTED + [103], highs={5: 106.0})
    # one sweep per level, nearest level first
    assert sweeps_of(result) == [
        (at(30), *BSL_104, 106.0, 103.0, 2.0, 1.0),
        (at(30), *BSL_105, 106.0, 103.0, 1.0, 2.0),
    ]


def test_one_candle_closes_through_the_inner_level_and_sweeps_the_outer_one():
    result = run(NESTED + [104.5], highs={5: 106.0})
    assert sweeps_of(result) == [(at(30), *BSL_105, 106.0, 104.5, 1.0, 0.5)]
    inner = [level for level in levels_of(result) if level[:5] == BSL_104][0]
    assert inner[5:] == (INVALIDATED, REASON_CLOSED_THROUGH, at(30))


def test_candle_reaching_only_the_inner_level_leaves_the_outer_one_active():
    result = run(NESTED + [103], highs={5: 104.5})
    assert sweeps_of(result) == [(at(30), *BSL_104, 104.5, 103.0, 0.5, 1.0)]
    assert levels_of(result)[0] == (*BSL_105, ACTIVE, "", None)


def test_one_candle_can_sweep_both_sides():
    result = run(BASE + [102], highs={5: 106.0}, lows={5: 99.0})
    assert sweeps_of(result) == [
        (at(30), *BSL_105, 106.0, 102.0, 1.0, 3.0),
        (at(30), *SSL_100, 99.0, 102.0, 1.0, 2.0),
    ]


# --- swing confirmation and equal-level availability ---------------------------------------


def test_level_cannot_be_swept_before_its_swing_is_confirmed():
    # candle closing at 00:30 and candle closing at 00:45 both wick to 106 and close at 104
    arrays = _arrays([100, 100, 100, 100, 100, 104, 104, 104, 104], highs={5: 106.0, 8: 106.0})
    late = _manual_swings([(HIGH, 105.0, at(5), at(40))])  # confirmed only at 00:40

    levels, sweeps, _ = run_liquidity(*arrays, late, "5m", TOL10)
    assert sweeps["timestamp"].tolist() == [at(45)]  # the 00:30 wick came before the level existed
    assert sweeps.iloc[0]["creation_time"] == at(40)

    early = _manual_swings([(HIGH, 105.0, at(5), at(15))])
    _, sweeps, _ = run_liquidity(*arrays, early, "5m", TOL10)
    assert sweeps["timestamp"].tolist() == [at(30)]


def test_swing_confirmation_delay_sets_the_creation_time():
    closes, wick = BASE + [104], {5: 106.0}
    one = run(closes, highs=wick, swing_config=SwingConfig(1, 1)).sweeps.iloc[0]
    three = run(closes, highs=wick, swing_config=SwingConfig(1, 3)).sweeps.iloc[0]
    assert (one["creation_time"], three["creation_time"]) == (at(15), at(25))
    assert one["timestamp"] == three["timestamp"] == at(30)
    # a wick inside the three-candle right window means there is no swing, hence no level
    assert run(BASE[:4] + [104], highs={4: 106.0}, swing_config=SwingConfig(1, 3)).sweeps.empty


@pytest.mark.parametrize("config", [CFG1, CFG3])
def test_level_is_always_known_before_the_sweep_candle_opens(config):
    result = detect_liquidity(random_walk_candles(START, 2000, 21, "5m"), "5m", config, TOL10)
    sweeps = result.sweeps
    assert len(sweeps) > 20
    assert (sweeps["creation_time"] <= sweeps["sweep_time"]).all()
    assert (sweeps["level_time"] < sweeps["creation_time"]).all()
    assert (sweeps["timestamp"] == sweeps["sweep_time"] + pd.Timedelta(minutes=5)).all()


def test_equal_level_exists_only_from_the_second_swings_confirmation():
    result = run([100, 104, 102, 103.95, 102, 104], highs={5: 105.5})
    pool = result.levels.iloc[2]
    second_swing = result.swings[result.swings["formation_time"] == at(15)].iloc[0]
    assert pool["creation_time"] == second_swing["confirmation_time"] == at(25)

    # just before that moment the table holds the single swing level, still active
    before = levels_as_of(result.levels, ms("2024-01-01 00:24"))
    assert before["source"].tolist() == [SWING_HIGH, SWING_LOW]
    assert before["status"].tolist() == [ACTIVE, ACTIVE]
    assert before["end_time"].isna().all()


def test_a_later_equal_high_cannot_recreate_a_level_that_was_already_swept():
    # k5 sweeps the 105 level. k7 later makes another swing high at exactly 105.
    result = run(BASE + [104, 102, 104, 102], highs={5: 106.0, 7: 105.0})
    assert sweeps_of(result) == [(at(30), *BSL_105, 106.0, 104.0, 1.0, 1.0)]
    assert result.sweeps.iloc[0]["source_count"] == 1  # still a single-swing sweep
    assert EQUAL_HIGH not in set(result.levels["source"])
    # the new high is its own level, created at its own confirmation
    new = result.levels[result.levels["level_time"] == at(35)].iloc[0]
    assert (new["source"], new["level_price"], new["creation_time"]) == (SWING_HIGH, 105.0, at(45))


def test_a_sweep_before_the_pool_formed_keeps_its_single_swing_source():
    closes, wicks = BASE + [104, 102, 104, 102], {5: 106.0, 7: 105.0}
    early = run(closes[:6], highs={5: 106.0})
    full = run(closes, highs=wicks)
    pd.testing.assert_frame_equal(full.sweeps.iloc[:1], early.sweeps)


# --- insufficient data, gaps, bad data -----------------------------------------------------


@pytest.mark.parametrize("count", [0, 1, 2])
def test_insufficient_data_gives_no_levels(count):
    result = run(BASE[:count])
    assert result.levels.empty and result.sweeps.empty
    assert list(result.levels.columns) == LEVEL_COLUMNS
    assert list(result.sweeps.columns) == SWEEP_COLUMNS
    assert result.levels.dtypes.equals(empty_levels().dtypes)
    assert result.sweeps.dtypes.equals(empty_sweeps().dtypes)


def test_gap_invalidates_every_active_level():
    closes, wick = BASE + [103, 104], {6: 106.0}
    assert len(run(closes, highs=wick).sweeps) == 1  # without a gap, k6 sweeps the 105 level

    gapped = series(closes, highs=wick).drop(index=[5]).reset_index(drop=True)
    result = detect_liquidity(gapped, "5m", CFG1, TOL10)

    assert result.sweeps.empty  # the level did not survive the missing candle
    assert result.diagnostics.resets == 1
    assert levels_of(result) == [
        (*BSL_105, INVALIDATED, REASON_GAP, at(35)),
        (*SSL_100, INVALIDATED, REASON_GAP, at(35)),
    ]


def test_levels_restart_after_a_gap():
    next_day = ms("2024-01-02 00:00")
    closes, wick = BASE + [104], {5: 106.0}
    candles = pd.concat(
        [series(closes, highs=wick), series(closes, highs=wick, start=next_day)],
        ignore_index=True,
    )
    result = detect_liquidity(candles, "5m", CFG1, TOL10)
    day = pd.Timedelta(days=1)
    # each day sweeps its own level; nothing from day one is swept on day two
    assert [(s[0], s[4]) for s in sweeps_of(result)] == [
        (at(30), at(5)),
        (at(30) + day, at(5) + day),
    ]
    from_day_one = result.levels["level_time"] < at(0) + day
    assert not (from_day_one & (result.levels["status"] == ACTIVE)).any()


def test_incomplete_candle_is_treated_as_a_gap():
    candles = series(BASE + [103, 104], highs={6: 106.0})
    candles["base_count"] = 5
    assert len(detect_liquidity(candles, "5m", CFG1, TOL10).sweeps) == 1
    candles.loc[5, "base_count"] = 4  # built over a hole in the 1m data
    result = detect_liquidity(candles, "5m", CFG1, TOL10)
    assert result.sweeps.empty and result.diagnostics.resets == 1


def test_non_finite_or_conflicting_close_is_treated_as_missing():
    candles = series(BASE + [103, 104], highs={6: 106.0})
    broken = candles.copy()
    broken.loc[5, "close"] = float("nan")
    result = detect_liquidity(broken, "5m", CFG1, TOL10)
    assert result.sweeps.empty
    assert (result.diagnostics.invalid_close, result.diagnostics.resets) == (1, 1)


def test_open_candle_cannot_sweep():
    candles = series(BASE + [104], highs={5: 106.0})
    still_open = ms("2024-01-01 00:29")  # the 00:25 candle has not closed
    assert detect_liquidity(candles, "5m", CFG1, TOL10, as_of_ms=still_open).sweeps.empty
    closed = ms("2024-01-01 00:30")
    assert len(detect_liquidity(candles, "5m", CFG1, TOL10, as_of_ms=closed).sweeps) == 1


def test_negative_tolerance_is_rejected():
    with pytest.raises(ValueError):
        LiquidityConfig(equal_tolerance_bps=-1.0)


# --- determinism, timeframes ---------------------------------------------------------------


def test_output_is_deterministic():
    candles = random_walk_candles(START, 1000, 4, "5m")
    first = detect_liquidity(candles, "5m", CFG3, TOL10)
    again = detect_liquidity(candles.copy(), "5m", CFG3, TOL10)
    pd.testing.assert_frame_equal(again.sweeps, first.sweeps)
    pd.testing.assert_frame_equal(again.levels, first.levels)
    shuffled = candles.sample(frac=1.0, random_state=9).reset_index(drop=True)
    reordered = detect_liquidity(shuffled, "5m", CFG3, TOL10)
    pd.testing.assert_frame_equal(reordered.sweeps, first.sweeps)


@pytest.mark.parametrize("timeframe", ["5m", "15m", "1h", "4h"])
def test_same_sweeps_on_each_timeframe(timeframe):
    candles = series(NESTED + [103], highs={5: 106.0}, timeframe=timeframe)
    sweeps = detect_liquidity(candles, timeframe, CFG1, TOL10).sweeps
    assert sweeps["timestamp"].tolist() == [at(30, timeframe)] * 2
    assert sweeps["level_time"].tolist() == [at(15, timeframe), at(5, timeframe)]
    assert sweeps["creation_time"].tolist() == [at(25, timeframe), at(15, timeframe)]
    assert (sweeps["timeframe"] == timeframe).all()


# --- the written rules, checked by brute force ---------------------------------------------


def _reference(candles: pd.DataFrame, swings: pd.DataFrame, tolerance_bps: float, step: int):
    """Plain-loop implementation of the rules: scans every active level at every candle."""
    by_conf: dict[int, list] = {}
    for kind, formed, conf, price in zip(
        swings["type"],
        to_ms(swings["formation_time"]).tolist(),
        to_ms(swings["confirmation_time"]).tolist(),
        swings["price"].tolist(),
        strict=True,
    ):
        by_conf.setdefault(conf, []).append((kind, formed, price))
    levels, sweeps = [], []
    for o, h, lo, c in zip(
        to_ms(candles["open_time"]).tolist(),
        candles["high"].tolist(),
        candles["low"].tolist(),
        candles["close"].tolist(),
        strict=True,
    ):
        t = o + step
        hit = []
        for level in levels:
            if level["status"] != ACTIVE:
                continue
            up = level["side"] == BSL
            if (h > level["price"]) if up else (lo < level["price"]):
                rejected = (c < level["price"]) if up else (c > level["price"])
                level["status"] = SWEPT if rejected else INVALIDATED
                level["end"] = t
                if rejected:
                    hit.append((abs((h if up else lo) - level["price"]), level))
        for side in (BSL, SSL):
            # nearest level first: the level closest to price is the one penetrated deepest
            for _, level in sorted(
                ((d, lv) for d, lv in hit if lv["side"] == side), key=lambda item: -item[0]
            ):
                sweeps.append((t, side, level["source"], level["price"], level["id"]))
        for kind, _formed, price in by_conf.get(t, []):
            side = BSL if kind == HIGH else SSL
            near = [
                lv
                for lv in levels
                if lv["status"] == ACTIVE
                and lv["side"] == side
                and abs(lv["price"] - price) <= lv["price"] * tolerance_bps / 10_000
            ]
            source, count = (SWING_HIGH if kind == HIGH else SWING_LOW), 1
            if near:
                best = min(near, key=lambda lv: (abs(lv["price"] - price), -lv["id"]))
                best["status"], best["end"] = INVALIDATED, t
                source, count = (EQUAL_HIGH if kind == HIGH else EQUAL_LOW), best["count"] + 1
                price = max(price, best["price"]) if kind == HIGH else min(price, best["price"])
            levels.append(
                {"id": len(levels), "side": side, "source": source, "price": price,
                 "count": count, "status": ACTIVE, "end": None}
            )
    return levels, sweeps


@pytest.mark.parametrize(("config", "tolerance"), [(CFG1, 10.0), (CFG3, 10.0), (CFG1, 0.0)])
def test_engine_matches_a_brute_force_reference(config, tolerance):
    candles = random_walk_candles(START, 2500, 33, "5m")
    result = detect_liquidity(candles, "5m", config, LiquidityConfig(tolerance))
    levels, sweeps = _reference(candles, result.swings, tolerance, interval_ms("5m"))

    assert len(sweeps) > 50
    got = list(
        zip(
            to_ms(result.sweeps["timestamp"]).tolist(),
            result.sweeps["side"],
            result.sweeps["source"],
            result.sweeps["level_price"],
            result.sweeps["level_id"],
            strict=True,
        )
    )
    assert got == sweeps
    assert result.levels["status"].tolist() == [level["status"] for level in levels]
    assert result.levels["source"].tolist() == [level["source"] for level in levels]
    assert result.levels["level_price"].tolist() == [level["price"] for level in levels]
    assert result.levels["source_count"].tolist() == [level["count"] for level in levels]
    if tolerance:
        assert {EQUAL_HIGH, EQUAL_LOW} <= set(result.levels["source"])


@pytest.mark.parametrize("config", [CFG1, CFG3])
def test_every_sweep_satisfies_the_sweep_formula(config):
    candles = random_walk_candles(START, 2500, 5, "5m")
    step = interval_ms("5m")
    sweeps = detect_liquidity(candles, "5m", config, TOL10).sweeps
    by_open = candles.set_index("open_time")
    open_ms = to_ms(candles["open_time"])
    high, low = candles["high"].to_numpy(), candles["low"].to_numpy()
    index_of = {int(t): i for i, t in enumerate(open_ms)}

    for row in sweeps.itertuples(index=False):
        candle = by_open.loc[row.sweep_time]
        buy_side = row.side == BSL
        if buy_side:
            assert candle["high"] > row.level_price > candle["close"]
            assert row.sweep_price == candle["high"]
        else:
            assert candle["low"] < row.level_price < candle["close"]
            assert row.sweep_price == candle["low"]
        assert row.close_price == candle["close"]
        assert row.penetration == abs(row.sweep_price - row.level_price) > 0
        assert row.rejection == abs(row.level_price - row.close_price) > 0
        # it is the first penetration: no candle since the level's creation traded through it
        first = index_of[int(to_ms([row.creation_time])[0])]
        last = index_of[int(to_ms([row.sweep_time])[0])]
        between = (high if buy_side else low)[first:last]
        if buy_side:
            assert (between <= row.level_price).all()
        else:
            assert (between >= row.level_price).all()
        assert int(to_ms([row.timestamp])[0]) == open_ms[last] + step


# --- no look-ahead -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("left", "right", "timeframe"),
    [(1, 1, "5m"), (2, 2, "15m"), (3, 3, "5m"), (3, 3, "4h"), (5, 2, "1h")],
)
def test_no_lookahead_every_prefix_matches_the_full_run(left, right, timeframe):
    """Sweeps and levels known with candles 0..k equal the full-history output cut at k."""
    config = SwingConfig(left_bars=left, right_bars=right)
    candles = random_walk_candles(START, 150, left * 10 + right, timeframe)
    step = interval_ms(timeframe)
    full = detect_liquidity(candles, timeframe, config, TOL10)
    assert len(full.sweeps) >= 5
    stamps = to_ms(full.sweeps["timestamp"])
    open_ms = to_ms(candles["open_time"])

    for k in range(len(candles) + 1):
        known_at = int(open_ms[k - 1] + step if k else open_ms[0])
        expected = full.sweeps.loc[stamps <= known_at].reset_index(drop=True)
        prefix = detect_liquidity(candles.iloc[:k], timeframe, config, TOL10)
        pd.testing.assert_frame_equal(prefix.sweeps, expected)
        pd.testing.assert_frame_equal(prefix.levels, levels_as_of(full.levels, known_at))
        as_of = detect_liquidity(candles, timeframe, config, TOL10, as_of_ms=known_at)
        pd.testing.assert_frame_equal(as_of.sweeps, expected)


@pytest.mark.parametrize("config", [CFG1, CFG3])
def test_no_lookahead_future_tampering_cannot_change_known_sweeps(config):
    candles = random_walk_candles(START, 400, 8, "5m")
    cutoff = 250
    before = detect_liquidity(candles.iloc[:cutoff], "5m", config, TOL10)
    assert len(before.sweeps) > 5

    tampered = candles.copy()
    for column, value in (("high", 1e6), ("low", 1.0), ("close", 500_000.0), ("open", 500_000.0)):
        tampered.loc[cutoff:, column] = value
    after = detect_liquidity(tampered, "5m", config, TOL10)

    pd.testing.assert_frame_equal(after.sweeps.iloc[: len(before.sweeps)], before.sweeps)
    later = after.sweeps.iloc[len(before.sweeps) :]
    assert (later["timestamp"] > before.sweeps["timestamp"].max()).all()
    known_at = int(to_ms(candles["open_time"])[cutoff - 1]) + interval_ms("5m")
    pd.testing.assert_frame_equal(levels_as_of(after.levels, known_at), before.levels)

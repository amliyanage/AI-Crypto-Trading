"""Structure engine unit tests (BOS, CHoCH, INTERNAL_BREAK) on hand-designed candle series.

Fixtures use left_bars = right_bars = 1 so that a handful of candles is enough. Unless a test
overrides them, every candle has high = close + 1 and low = close - 1. Candle k opens at
00:00 + 5k minutes and closes five minutes later (scaled for other timeframes).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import ms, random_walk_candles
from smc.features.structure import (
    BEARISH,
    BOS,
    BULLISH,
    CHOCH,
    INTERNAL_BREAK,
    NONE,
    PROTECTED,
    STRUCTURE_COLUMNS,
    SWING,
    detect_structure,
    empty_structure,
    run_structure,
)
from smc.features.swings import HIGH, LOW, SwingConfig
from smc.timeutils import from_ms, interval_ms, to_ms

START = ms("2024-01-01 00:00")
CFG1 = SwingConfig(left_bars=1, right_bars=1)
CFG3 = SwingConfig(left_bars=3, right_bars=3)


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


def summary(events: pd.DataFrame) -> list[tuple]:
    """(timestamp, type, direction, prior trend, broken level time, broken level price,
    break close, protected level time, protected level price)"""
    return [
        (
            row.timestamp,
            row.type,
            row.direction,
            row.prior_trend,
            row.broken_swing_time,
            row.broken_swing_price,
            row.break_price,
            row.protected_time,
            row.protected_price,
        )
        for row in events.itertuples(index=False)
    ]


def kinds(events: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(events["type"], events["direction"], strict=True))


def run(closes, **kwargs) -> pd.DataFrame:
    return detect_structure(series(closes, **kwargs), "5m", CFG1).events


# Swing high 105 at 00:05 (confirmed 00:15) and swing low 100 at 00:15 (confirmed 00:25).
BASE = [100, 104, 102, 101, 103]

# One series walking through every event kind, in both directions.
#   k        0    1    2    3    4    5    6    7    8    9   10  11   12  13  14  15  16  17   18
JOURNEY = [100, 104, 102, 101, 103, 107, 110, 108, 109, 106, 105, 99, 101, 97, 95, 97, 96, 99, 103]
#   swing highs: k1=105, k6=111, k8=110, k12=102, k15=98
#   swing lows:  k3=100, k7=107, k11=98, k14=94, k16=95


def journey_events(timeframe: str = "5m") -> list[tuple]:
    def t(minutes):
        return at(minutes, timeframe)

    return [
        # k5 closes 107 > swing high 105: BOS. Lows after k1 through k5 are 101,100,102,106.
        (t(30), BOS, BULLISH, NONE, t(5), 105.0, 107.0, t(15), 100.0),
        # k9 closes 106 < swing low 107 but not below the protected low 100: internal only
        (t(50), INTERNAL_BREAK, BEARISH, BULLISH, t(35), 107.0, 106.0, t(15), 100.0),
        # k11 closes 99 < protected low 100: CHoCH. Highs after k3 through k11 peak at 111 (k6).
        (t(60), CHOCH, BEARISH, BULLISH, t(15), 100.0, 99.0, t(30), 111.0),
        # k13 closes 97 < swing low 98: BOS in the new trend. Highs after k11: 102 (k12), 98.
        (t(70), BOS, BEARISH, BEARISH, t(55), 98.0, 97.0, t(60), 102.0),
        # k17 closes 99 > swing high 98 but not above the protected high 102: internal only
        (t(90), INTERNAL_BREAK, BULLISH, BEARISH, t(75), 98.0, 99.0, t(60), 102.0),
        # k18 closes 103 > protected high 102: CHoCH. Lows after k12 through k18 bottom at 94 (k14).
        (t(95), CHOCH, BULLISH, BEARISH, t(60), 102.0, 103.0, t(70), 94.0),
    ]


def test_journey_through_every_event_kind():
    result = detect_structure(series(JOURNEY), "5m", CFG1)
    assert list(result.events.columns) == STRUCTURE_COLUMNS
    assert summary(result.events) == journey_events()
    assert result.events["broken_level"].tolist() == [
        SWING, SWING, PROTECTED, SWING, SWING, PROTECTED,
    ]


def test_event_fields():
    events = run(JOURNEY)
    bos, internal, choch = events.iloc[0], events.iloc[1], events.iloc[2]

    assert bos["timestamp"] == at(30)  # close of the break candle
    assert bos["confirmation_time"] == bos["timestamp"]
    assert bos["break_time"] == at(25)  # open of the break candle
    assert bos["timeframe"] == "5m"
    assert bos["broken_swing_confirmation_time"] == at(15)  # the swing's own confirmation
    assert (bos["distance"], bos["bars_since_swing"]) == (2.0, 4)
    assert bool(bos["confirmed"]) is True

    assert internal["broken_swing_confirmation_time"] == at(45)
    assert (internal["distance"], internal["bars_since_swing"]) == (1.0, 2)

    # for a CHoCH the broken level is the protected level; it became known at the BOS close
    assert choch["broken_level"] == PROTECTED
    assert choch["broken_swing_confirmation_time"] == at(30)
    assert (choch["distance"], choch["bars_since_swing"]) == (1.0, 8)

    for column in ("timestamp", "break_time", "broken_swing_time", "protected_time"):
        assert str(events[column].dtype) == "datetime64[ms, UTC]"


# --- BOS and protected-level creation ------------------------------------------------------


def test_bullish_bos_creates_protected_low():
    result = detect_structure(series(BASE + [107]), "5m", CFG1)
    assert summary(result.events) == [
        (at(30), BOS, BULLISH, NONE, at(5), 105.0, 107.0, at(15), 100.0)
    ]
    protected = result.state.protected
    assert (protected.kind, protected.price) == (LOW, 100.0)
    assert protected.time_ms == to_ms([at(15)])[0]
    assert protected.known_ms == to_ms([at(30)])[0]  # known at the BOS candle close
    assert result.state.trend == BULLISH


def test_bearish_bos_creates_protected_high():
    result = detect_structure(series(BASE + [99.5]), "5m", CFG1)
    # highs after the broken swing low (k3) through the BOS candle: 104 (k4), 100.5 (k5)
    assert summary(result.events) == [
        (at(30), BOS, BEARISH, NONE, at(15), 100.0, 99.5, at(20), 104.0)
    ]
    protected = result.state.protected
    assert (protected.kind, protected.price) == (HIGH, 104.0)
    assert protected.known_ms == to_ms([at(30)])[0]
    assert result.state.trend == BEARISH


# Flat highs (no new swing highs) with three wick lows: 98 at k3, 96 at k5, 99 at k7.
DEEP_LOW = [100, 104, 102, 102, 102, 102, 102, 102, 102, 106, 98.5, 95.5]
DEEP_LOW_WICKS = {3: 98.0, 5: 96.0, 7: 99.0}
# The mirror image: three wick highs of 102, 104 and 101.
DEEP_HIGH = [100, 96, 98, 98, 98, 98, 98, 98, 98, 94, 101.5, 104.5]
DEEP_HIGH_WICKS = {3: 102.0, 5: 104.0, 7: 101.0}


def test_protected_low_is_the_lowest_low_of_the_pullback_not_the_latest_swing_low():
    events = run(DEEP_LOW, lows=DEEP_LOW_WICKS)
    assert summary(events) == [
        # three swing lows formed before the break; the protected low is the deepest (96 at k5),
        # not the most recent one (99 at k7)
        (at(50), BOS, BULLISH, NONE, at(5), 105.0, 106.0, at(25), 96.0),
        # closing below the most recent swing low (99) is only an internal break
        (at(55), INTERNAL_BREAK, BEARISH, BULLISH, at(35), 99.0, 98.5, at(25), 96.0),
        # closing below 96 is the CHoCH
        (at(60), CHOCH, BEARISH, BULLISH, at(25), 96.0, 95.5, at(45), 107.0),
    ]


def test_protected_high_is_the_highest_high_of_the_pullback_not_the_latest_swing_high():
    events = run(DEEP_HIGH, highs=DEEP_HIGH_WICKS)
    assert summary(events) == [
        (at(50), BOS, BEARISH, NONE, at(5), 95.0, 94.0, at(25), 104.0),
        (at(55), INTERNAL_BREAK, BULLISH, BEARISH, at(35), 101.0, 101.5, at(25), 104.0),
        (at(60), CHOCH, BULLISH, BEARISH, at(25), 104.0, 104.5, at(45), 93.0),
    ]


def test_protected_level_can_be_the_bos_candle_itself():
    # the BOS candle dips to 95 before closing at 106: it holds the lowest low of the window
    events = run([100, 104, 102, 103, 106], lows={4: 95.0})
    assert summary(events) == [(at(25), BOS, BULLISH, NONE, at(5), 105.0, 106.0, at(20), 95.0)]


def test_protected_level_excludes_the_broken_swing_candle_and_earlier_candles():
    # k0 and the swing candle k1 have very low lows; neither may become the protected low
    events = run(BASE + [107], lows={0: 50.0, 1: 60.0})
    assert summary(events) == [(at(30), BOS, BULLISH, NONE, at(5), 105.0, 107.0, at(15), 100.0)]


def test_equal_lows_in_the_pullback_use_the_latest_candle():
    events = run([100, 104, 102, 102, 102, 106], lows={2: 98.0, 4: 98.0})
    assert summary(events) == [(at(30), BOS, BULLISH, NONE, at(5), 105.0, 106.0, at(20), 98.0)]


def test_equal_highs_in_the_pullback_use_the_latest_candle():
    events = run([100, 96, 98, 98, 98, 94], highs={2: 102.0, 4: 102.0})
    assert summary(events) == [(at(30), BOS, BEARISH, NONE, at(5), 95.0, 94.0, at(20), 102.0)]


def test_each_bos_moves_the_protected_level_to_its_own_pullback():
    # two bullish BOS: the first protects 100 (k3), the second protects 107 (k7)
    events = run(BASE + [107, 110, 108, 109, 112])
    assert summary(events) == [
        (at(30), BOS, BULLISH, NONE, at(5), 105.0, 107.0, at(15), 100.0),
        (at(50), BOS, BULLISH, BULLISH, at(30), 111.0, 112.0, at(35), 107.0),
    ]


# --- CHoCH ----------------------------------------------------------------------------------


def test_bearish_choch_then_bos_continues_the_new_trend():
    events = run(JOURNEY[:14])
    assert kinds(events) == [
        (BOS, BULLISH), (INTERNAL_BREAK, BEARISH), (CHOCH, BEARISH), (BOS, BEARISH),
    ]
    assert events.iloc[3]["prior_trend"] == BEARISH


def test_bullish_choch_after_bearish_structure():
    events = run(JOURNEY)
    choch = events.iloc[-1]
    assert (choch["type"], choch["direction"], choch["prior_trend"]) == (CHOCH, BULLISH, BEARISH)
    assert (choch["timestamp"], choch["broken_swing_price"]) == (at(95), 102.0)


def test_bullish_bos_after_bullish_choch():
    # after the bullish CHoCH at k18: swing high 104.5 (k19), pullback, then a close above it
    events = run(JOURNEY + [103.5, 102.5, 106])
    last = events.iloc[-1]
    assert kinds(events)[-2:] == [(CHOCH, BULLISH), (BOS, BULLISH)]
    assert (last["timestamp"], last["prior_trend"]) == (at(110), BULLISH)
    assert (last["broken_swing_time"], last["broken_swing_price"]) == (at(95), 104.5)
    assert (last["protected_time"], last["protected_price"]) == (at(100), 101.5)


def test_counter_trend_swing_break_is_internal_not_choch():
    events = run(JOURNEY[:10])
    assert kinds(events) == [(BOS, BULLISH), (INTERNAL_BREAK, BEARISH)]
    # the internal break changes neither the trend nor the protected level
    state = detect_structure(series(JOURNEY[:10]), "5m", CFG1).state
    assert state.trend == BULLISH
    assert (state.protected.kind, state.protected.price) == (LOW, 100.0)


# --- wick vs close, equality ---------------------------------------------------------------


def test_wick_through_a_swing_without_a_close_beyond_is_not_a_break():
    assert run(BASE + [104.5, 103], highs={5: 109.0}).empty
    assert run(BASE + [100.5, 102], lows={5: 95.0}).empty


def test_close_equal_to_a_swing_is_not_a_break():
    assert run(BASE + [105.0, 103]).empty
    assert run(BASE + [100.0, 102]).empty


def test_close_beyond_a_swing_is_a_break():
    assert kinds(run(BASE + [105.1])) == [(BOS, BULLISH)]
    assert kinds(run(BASE + [99.9])) == [(BOS, BEARISH)]


def test_wick_through_the_protected_level_without_a_close_beyond_is_not_a_choch():
    # protected low is 100; k6 wicks to 97 but closes at 100.5
    events = run(BASE + [107, 100.5], lows={6: 97.0})
    assert kinds(events) == [(BOS, BULLISH)]


def test_close_equal_to_the_protected_level_is_not_a_choch():
    assert kinds(run(BASE + [107, 100.0])) == [(BOS, BULLISH)]


def test_close_beyond_the_protected_level_is_a_choch():
    events = run(BASE + [107, 99.9])
    assert summary(events)[1] == (
        at(35), CHOCH, BEARISH, BULLISH, at(15), 100.0, 99.9, at(25), 108.0,
    )


# --- event priority ------------------------------------------------------------------------


def test_swing_and_protected_level_broken_by_the_same_close_give_one_choch():
    # the swing low at k3 (100) is also the protected low: one close below breaks both
    events = run(BASE + [107, 99.9, 98, 97])
    assert kinds(events) == [(BOS, BULLISH), (CHOCH, BEARISH)]
    assert events.iloc[1]["broken_level"] == PROTECTED
    # the absorbed swing is used up: later closes below it give neither INTERNAL_BREAK nor BOS
    state = detect_structure(series(BASE + [107, 99.9, 98, 97]), "5m", CFG1).state
    assert state.low.broken and state.low.price == 100.0


def test_protected_break_without_swing_break_leaves_the_swing_for_a_later_bos():
    # k6 wicks to 90 and becomes the latest swing low (90), below the protected low (100)
    events = run(BASE + [107, 106, 101, 99.5, 89], lows={6: 90.0})
    assert summary(events) == [
        (at(30), BOS, BULLISH, NONE, at(5), 105.0, 107.0, at(15), 100.0),
        # 99.5 is below the protected low but above the swing low: CHoCH only
        (at(45), CHOCH, BEARISH, BULLISH, at(15), 100.0, 99.5, at(25), 108.0),
        # the untouched swing low is then broken with the trend: BOS
        (at(50), BOS, BEARISH, BEARISH, at(30), 90.0, 89.0, at(35), 102.0),
    ]


def test_at_most_one_event_per_direction_per_candle():
    for seed in range(4):
        events = detect_structure(random_walk_candles(START, 800, seed, "5m"), "5m", CFG1).events
        assert not events.duplicated(["timestamp", "direction"]).any()
        assert not events.duplicated(["timestamp"]).any()


# --- repeated tests and duplicate breaks ---------------------------------------------------


def test_repeated_wick_tests_then_one_close_break():
    events = run(BASE + [104, 104, 104, 109], highs={5: 106.0, 6: 107.0, 7: 108.0})
    assert summary(events) == [(at(45), BOS, BULLISH, NONE, at(5), 105.0, 109.0, at(15), 100.0)]


def test_several_candles_closing_beyond_the_same_swing_give_one_bos():
    events = run(BASE + [106, 107, 108, 109])
    assert summary(events) == [(at(30), BOS, BULLISH, NONE, at(5), 105.0, 106.0, at(15), 100.0)]


def test_repeated_closes_beyond_the_same_swing_give_one_internal_break():
    # k9 (106) and k10 (105) both close below the swing low 107
    events = run(JOURNEY[:11])
    assert kinds(events) == [(BOS, BULLISH), (INTERNAL_BREAK, BEARISH)]


def test_repeated_closes_beyond_the_protected_level_give_one_choch():
    events = run(BASE + [107, 99.9, 98, 97])
    assert [kind for kind, _ in kinds(events)].count(CHOCH) == 1


@pytest.mark.parametrize("config", [CFG1, CFG3])
def test_no_level_is_broken_twice(config):
    for seed in range(4):
        candles = random_walk_candles(START, 1200, seed, "5m")
        events = detect_structure(candles, "5m", config).events
        assert len(events) > 20
        swing_events = events[events["broken_level"] == SWING]
        assert not swing_events.duplicated(["broken_swing_time", "direction"]).any()
        chochs = events[events["type"] == CHOCH]
        assert not chochs.duplicated(["broken_swing_confirmation_time"]).any()


# --- equal levels --------------------------------------------------------------------------


def test_adjacent_equal_highs_break_once_and_reference_the_earliest():
    events = run([100, 104, 104, 102, 101, 103, 106])
    assert summary(events) == [(at(35), BOS, BULLISH, NONE, at(5), 105.0, 106.0, at(20), 100.0)]


def test_separated_equal_highs_break_once_and_reference_the_latest():
    events = run([100, 104, 102, 104, 102, 106])
    assert summary(events) == [(at(30), BOS, BULLISH, NONE, at(15), 105.0, 106.0, at(20), 101.0)]


def test_adjacent_equal_lows_break_once_and_reference_the_earliest():
    events = run([100, 96, 96, 98, 99, 97, 94])
    assert summary(events) == [(at(35), BOS, BEARISH, NONE, at(5), 95.0, 94.0, at(20), 100.0)]


def test_separated_equal_lows_break_once_and_reference_the_latest():
    events = run([100, 96, 98, 96, 98, 94])
    assert summary(events) == [(at(30), BOS, BEARISH, NONE, at(15), 95.0, 94.0, at(20), 99.0)]


# --- multiple swings between BOS events ----------------------------------------------------


def test_swings_forming_between_breaks_only_replace_the_bos_reference():
    # after the BOS, swing highs form at 111 (k6) and 110 (k8); the later, lower one is the
    # reference, and the protected low stays at 100 until the next BOS
    candles = series(BASE + [107, 110, 108, 109, 106, 105])
    state = detect_structure(candles, "5m", CFG1).state
    assert (state.high.price, state.previous_high.price) == (110.0, 111.0)
    assert state.protected.price == 100.0

    events = run(BASE + [107, 110, 108, 109, 106, 105, 110.5])
    last = events.iloc[-1]
    # 110.5 is above the latest swing high (110) though below the earlier one (111)
    assert (last["type"], last["broken_swing_price"]) == (BOS, 110.0)
    assert (last["protected_time"], last["protected_price"]) == (at(50), 104.0)


# --- swing confirmation --------------------------------------------------------------------


def _manual_swings(kind, price, formation, confirmation) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "type": [kind],
            "price": [price],
            "formation_time": [formation],
            "confirmation_time": [confirmation],
        }
    )


def _arrays(closes):
    close = np.asarray(closes, dtype="float64")
    open_ms = START + np.arange(len(close), dtype="int64") * interval_ms("5m")
    return open_ms, close + 1.0, close - 1.0, close


def test_swing_is_not_usable_before_its_confirmation_time():
    # closes at:   00:05 00:10 00:15 00:20 00:25 00:30 00:35 00:40 00:45
    arrays = _arrays([100, 100, 100, 100, 100, 106, 104, 106, 107])
    swings = _manual_swings(HIGH, 105.0, at(5), at(40))  # confirmed only at 00:40

    events, _, _ = run_structure(*arrays, swings, "5m")

    # 00:30 closes above 105 but the swing is unknown; the 00:40 close is the very moment of
    # confirmation, so the swing is a reference only from the next candle
    assert summary(events)[0][:7] == (at(45), BOS, BULLISH, NONE, at(5), 105.0, 107.0)
    assert events.iloc[0]["broken_swing_confirmation_time"] == at(40)

    early, _, _ = run_structure(*arrays, _manual_swings(HIGH, 105.0, at(5), at(15)), "5m")
    assert summary(early)[0][:7] == (at(30), BOS, BULLISH, NONE, at(5), 105.0, 106.0)

    none, _, _ = run_structure(*arrays, _manual_swings(LOW, 101.0, at(5), at(40)), "5m")
    assert none.empty  # closes of 100 came before confirmation; nothing closes below afterwards


@pytest.mark.parametrize("config", [CFG1, CFG3])
def test_broken_level_is_always_known_before_the_break_candle_opens(config):
    events = detect_structure(random_walk_candles(START, 1500, 21, "5m"), "5m", config).events
    assert len(events) > 20
    assert (events["broken_swing_confirmation_time"] <= events["break_time"]).all()
    assert (events["broken_swing_time"] < events["break_time"]).all()
    assert (events["timestamp"] == events["break_time"] + pd.Timedelta(minutes=5)).all()


def test_swing_confirmation_delay():
    closes = [100, 104, 102, 101, 103, 107]
    one = detect_structure(series(closes), "5m", SwingConfig(1, 1)).events
    three = detect_structure(series(closes), "5m", SwingConfig(1, 3)).events
    assert one.iloc[0]["broken_swing_confirmation_time"] == at(15)
    assert three.iloc[0]["broken_swing_confirmation_time"] == at(25)
    assert three.iloc[0]["timestamp"] == at(30)
    assert detect_structure(series(closes[:5]), "5m", SwingConfig(1, 3)).events.empty


# --- insufficient data, gaps, bad data -----------------------------------------------------


@pytest.mark.parametrize("count", [0, 1, 3, 5])
def test_insufficient_data_gives_no_events(count):
    result = detect_structure(series(BASE[:count]), "5m", CFG1)
    assert result.events.empty
    assert list(result.events.columns) == STRUCTURE_COLUMNS
    assert result.events.dtypes.equals(empty_structure().dtypes)
    assert result.state.trend == NONE and result.state.protected is None


def test_swings_without_a_break_give_no_events_but_set_the_references():
    result = detect_structure(series(BASE), "5m", CFG1)
    assert result.events.empty
    assert (result.state.high.price, result.state.low.price) == (105.0, 100.0)
    assert not result.state.high.broken


def test_gap_resets_trend_references_and_protected_level():
    candles = series(BASE + [107, 106, 99])  # BOS, then a close below the protected low 100
    assert kinds(detect_structure(candles, "5m", CFG1).events) == [
        (BOS, BULLISH), (CHOCH, BEARISH),
    ]

    gapped = candles.drop(index=[6]).reset_index(drop=True)  # one candle missing before the CHoCH
    result = detect_structure(gapped, "5m", CFG1)

    assert kinds(result.events) == [(BOS, BULLISH)]  # the protected low does not survive the gap
    assert result.diagnostics.resets == 1
    state = result.state
    assert state.trend == NONE and state.protected is None
    assert state.high is None and state.low is None


def test_structure_restarts_from_scratch_after_a_gap():
    next_day = ms("2024-01-02 00:00")
    candles = pd.concat([series(JOURNEY), series(JOURNEY, start=next_day)], ignore_index=True)
    events = detect_structure(candles, "5m", CFG1).events

    day = pd.Timedelta(days=1)
    second = [
        (t + day, kind, direction, prior, level_t + day, level, close, prot_t + day, prot)
        for t, kind, direction, prior, level_t, level, close, prot_t, prot in journey_events()
    ]
    # the second day repeats the first exactly: its first break is a BOS from NONE, and no
    # protected level or pullback window reaches back across the gap
    assert summary(events) == journey_events() + second


def test_pullback_window_never_crosses_a_gap():
    # candles 0-3, one missing, then candles 5-8; before the gap the lows are far lower
    closes = np.array([100, 104, 102, 101, 103, 103, 107, 108], dtype="float64")
    open_ms = START + np.array([0, 1, 2, 3, 5, 6, 7, 8], dtype="int64") * interval_ms("5m")
    low = np.array([50, 50, 50, 50, 102, 102, 106, 107], dtype="float64")
    # a hand-made swing formed before the gap but confirmed after it
    swings = _manual_swings(HIGH, 105.0, at(5), at(30))

    events, state, resets = run_structure(open_ms, closes + 1, low, closes, swings, "5m")

    assert resets == 1
    assert summary(events) == [(at(40), BOS, BULLISH, NONE, at(5), 105.0, 107.0, at(30), 102.0)]
    assert state.protected.price == 102.0  # not 50: the window starts after the gap


def test_incomplete_candle_resets_structure():
    candles = series(BASE + [107, 106, 99])
    candles["base_count"] = 5
    assert len(detect_structure(candles, "5m", CFG1).events) == 2
    candles.loc[6, "base_count"] = 4  # built over a hole in the 1m data
    result = detect_structure(candles, "5m", CFG1)
    assert kinds(result.events) == [(BOS, BULLISH)] and result.diagnostics.resets == 1


def test_non_finite_or_conflicting_close_is_treated_as_missing():
    candles = series(BASE + [107, 106, 99])
    broken = candles.copy()
    broken.loc[6, "close"] = float("nan")
    result = detect_structure(broken, "5m", CFG1)
    assert kinds(result.events) == [(BOS, BULLISH)]
    assert (result.diagnostics.invalid_close, result.diagnostics.resets) == (1, 1)

    conflict = candles.iloc[[6]].copy()
    conflict["close"] = 90.0
    result = detect_structure(pd.concat([candles, conflict], ignore_index=True), "5m", CFG1)
    assert kinds(result.events) == [(BOS, BULLISH)]
    assert (result.diagnostics.invalid_close, result.diagnostics.resets) == (2, 1)


def test_open_candle_cannot_break_structure():
    candles = series(BASE + [107])
    still_open = ms("2024-01-01 00:29")  # the 00:25 candle has not closed
    assert detect_structure(candles, "5m", CFG1, as_of_ms=still_open).events.empty
    closed = ms("2024-01-01 00:30")
    assert len(detect_structure(candles, "5m", CFG1, as_of_ms=closed).events) == 1


# --- determinism, timeframes, state --------------------------------------------------------


def test_output_is_deterministic():
    candles = random_walk_candles(START, 800, 4, "5m")
    first = detect_structure(candles, "5m", CFG3).events
    pd.testing.assert_frame_equal(detect_structure(candles.copy(), "5m", CFG3).events, first)
    shuffled = candles.sample(frac=1.0, random_state=9).reset_index(drop=True)
    pd.testing.assert_frame_equal(detect_structure(shuffled, "5m", CFG3).events, first)


@pytest.mark.parametrize("timeframe", ["5m", "15m", "1h", "4h"])
def test_same_events_on_each_timeframe(timeframe):
    events = detect_structure(series(JOURNEY, timeframe=timeframe), timeframe, CFG1).events
    assert summary(events) == journey_events(timeframe)
    assert (events["timeframe"] == timeframe).all()


def test_final_state_exposes_structural_levels():
    state = detect_structure(series(JOURNEY), "5m", CFG1).state
    assert state.trend == BULLISH
    assert (state.high.price, state.high.broken) == (98.0, True)  # used by the internal break
    assert (state.previous_high.price, state.previous_high.broken) == (102.0, False)
    assert (state.low.price, state.low.broken) == (95.0, False)
    assert (state.previous_low.price, state.previous_low.broken) == (94.0, False)
    protected = state.protected
    assert (protected.kind, protected.price) == (LOW, 94.0)
    assert protected.time_ms == to_ms([at(70)])[0]
    assert protected.known_ms == to_ms([at(95)])[0]


@pytest.mark.parametrize("config", [CFG1, CFG3])
def test_events_follow_the_written_rules_on_random_data(config):
    """Check every event against the rules using plain loops over the candles."""
    candles = random_walk_candles(START, 2500, 33, "5m")
    step = interval_ms("5m")
    result = detect_structure(candles, "5m", config)
    events, swings = result.events, result.swings
    assert set(events["type"]) == {BOS, CHOCH, INTERNAL_BREAK}

    open_ms = to_ms(candles["open_time"])
    high, low = candles["high"].to_numpy(), candles["low"].to_numpy()
    close_at = dict(zip((open_ms + step).tolist(), candles["close"], strict=True))
    index_of = {int(t): i for i, t in enumerate(open_ms)}
    known_swings = {
        (kind, int(formed), int(confirmed), float(price))
        for kind, formed, confirmed, price in zip(
            swings["type"],
            to_ms(swings["formation_time"]),
            to_ms(swings["confirmation_time"]),
            swings["price"],
            strict=True,
        )
    }

    trend, protected = NONE, None  # protected: (time_ms, price, known_ms)
    for row in events.itertuples(index=False):
        bullish = row.direction == BULLISH
        opposite = BEARISH if bullish else BULLISH
        closed, level_time, level_known, prot_time = (
            int(to_ms([value])[0])
            for value in (
                row.timestamp,
                row.broken_swing_time,
                row.broken_swing_confirmation_time,
                row.protected_time,
            )
        )
        assert row.prior_trend == trend
        assert close_at[closed] == row.break_price
        if bullish:
            assert row.break_price > row.broken_swing_price
        else:
            assert row.break_price < row.broken_swing_price

        if row.type == CHOCH:
            # a CHoCH breaks exactly the protected level left by the last BOS / CHoCH
            assert trend == opposite and row.broken_level == PROTECTED
            assert (level_time, row.broken_swing_price, level_known) == protected
        else:
            # BOS and INTERNAL_BREAK break a real confirmed swing of the right kind
            assert row.broken_level == SWING
            swing = (HIGH if bullish else LOW, level_time, level_known, row.broken_swing_price)
            assert swing in known_swings
            assert row.type == (INTERNAL_BREAK if trend == opposite else BOS)
            if row.type == INTERNAL_BREAK:
                # internal means the protected level was not closed beyond
                if bullish:
                    assert row.break_price <= protected[1]
                else:
                    assert row.break_price >= protected[1]

        if row.type == INTERNAL_BREAK:
            assert (prot_time, row.protected_price) == protected[:2]  # unchanged
        else:
            # the new protected level is the extreme of the candles after the broken level's
            # candle through the break candle, taken from the candles themselves
            first, last = index_of[level_time] + 1, index_of[closed - step]
            window = (low if bullish else high)[first : last + 1]
            expected = window.min() if bullish else window.max()
            assert row.protected_price == expected
            latest = first + int(np.nonzero(window == expected)[0][-1])
            assert prot_time == open_ms[latest]
            protected = (prot_time, row.protected_price, closed)
            trend = row.direction
    assert result.state.trend == trend
    assert result.state.protected.price == protected[1]


# --- no look-ahead -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("left", "right", "timeframe"),
    [(1, 1, "5m"), (2, 2, "15m"), (3, 3, "5m"), (3, 3, "4h"), (5, 2, "1h")],
)
def test_no_lookahead_every_prefix_matches_the_full_run(left, right, timeframe):
    """Events known with candles 0..k must equal the full-history events cut at k's close."""
    config = SwingConfig(left_bars=left, right_bars=right)
    candles = random_walk_candles(START, 150, left * 10 + right, timeframe)
    step = interval_ms(timeframe)
    full = detect_structure(candles, timeframe, config).events
    assert len(full) >= 5
    stamps = to_ms(full["timestamp"])
    open_ms = to_ms(candles["open_time"])

    for k in range(len(candles) + 1):
        known_at = open_ms[k - 1] + step if k else open_ms[0]
        expected = full.loc[stamps <= known_at].reset_index(drop=True)
        prefix = detect_structure(candles.iloc[:k], timeframe, config).events
        pd.testing.assert_frame_equal(prefix, expected)
        as_of = detect_structure(candles, timeframe, config, as_of_ms=known_at).events
        pd.testing.assert_frame_equal(as_of, expected)


@pytest.mark.parametrize("config", [CFG1, CFG3])
def test_no_lookahead_future_tampering_cannot_change_known_events(config):
    candles = random_walk_candles(START, 400, 8, "5m")
    cutoff = 250
    before = detect_structure(candles.iloc[:cutoff], "5m", config).events
    assert len(before) > 5

    tampered = candles.copy()
    for column, value in (("high", 1e6), ("low", 1.0), ("close", 500_000.0), ("open", 500_000.0)):
        tampered.loc[cutoff:, column] = value
    after = detect_structure(tampered, "5m", config).events

    pd.testing.assert_frame_equal(after.iloc[: len(before)].reset_index(drop=True), before)
    assert (after.iloc[len(before) :]["timestamp"] > before["timestamp"].max()).all()


def test_protected_level_is_fixed_at_the_bos_close_and_ignores_later_candles():
    # after the BOS (protected low 100) a later candle wicks down to 90 but closes at 106
    candles = series(BASE + [107, 106, 105], lows={6: 90.0})
    result = detect_structure(candles, "5m", CFG1)
    assert kinds(result.events) == [(BOS, BULLISH)]
    assert result.events.iloc[0]["protected_price"] == 100.0
    assert result.state.protected.price == 100.0  # the deeper wick did not move it

    # the level is the same whether or not the later candles exist
    at_bos = detect_structure(candles.iloc[:6], "5m", CFG1)
    assert at_bos.state.protected == result.state.protected
    pd.testing.assert_frame_equal(at_bos.events, result.events)

    # so a close at 99.5 is a CHoCH of the 100 level, although the 90 wick was never closed below
    events = run(BASE + [107, 106, 99.5], lows={6: 90.0})
    assert summary(events)[1][:7] == (at(40), CHOCH, BEARISH, BULLISH, at(15), 100.0, 99.5)


def test_protected_level_window_ends_at_the_break_candle():
    for seed in range(3):
        candles = random_walk_candles(START, 1000, seed, "5m")
        events = detect_structure(candles, "5m", CFG1).events
        setters = events[events["type"] != INTERNAL_BREAK]
        assert (setters["protected_time"] <= setters["break_time"]).all()
        assert (setters["protected_time"] > setters["broken_swing_time"]).all()


def test_internal_break_is_never_relabelled_as_choch():
    at_internal = run(JOURNEY[:10])  # history up to the internal break at k9
    assert kinds(at_internal)[-1] == (INTERNAL_BREAK, BEARISH)

    full = run(JOURNEY)  # two candles later the protected low breaks
    pd.testing.assert_frame_equal(full.iloc[:2], at_internal)  # the earlier rows are unchanged
    assert kinds(full)[1] == (INTERNAL_BREAK, BEARISH)
    assert kinds(full)[2] == (CHOCH, BEARISH)
    assert full.iloc[2]["timestamp"] == at(60) > full.iloc[1]["timestamp"]

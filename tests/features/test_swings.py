"""Swing engine unit tests on small synthetic candle series (no store, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import ms
from smc.features.swings import (
    HIGH,
    LOW,
    SWING_COLUMNS,
    SwingConfig,
    detect_swings,
    empty_swings,
)
from smc.timeutils import from_ms, interval_ms, to_ms

START = ms("2024-01-01 00:00")
CFG3 = SwingConfig(left_bars=3, right_bars=3)
CFG2 = SwingConfig(left_bars=2, right_bars=2)


def bars(highs, lows=None, *, timeframe: str = "5m", start: int = START) -> pd.DataFrame:
    """Candles with the given highs and lows; lows default to 10 below the highs."""
    highs = np.asarray(highs, dtype="float64")
    lows = highs - 10.0 if lows is None else np.asarray(lows, dtype="float64")
    mid = (highs + lows) / 2
    open_ms = start + np.arange(len(highs), dtype="int64") * interval_ms(timeframe)
    return pd.DataFrame(
        {"open_time": from_ms(open_ms), "open": mid, "high": highs, "low": lows, "close": mid}
    )


def random_walk(count: int, seed: int, timeframe: str = "5m") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mid = 30_000 + np.cumsum(rng.normal(0, 20, count)).round(1)
    spread = rng.integers(1, 30, count).astype("float64")
    return bars(mid + spread, mid - spread, timeframe=timeframe)


def events(result) -> list[tuple[str, int, float]]:
    """(type, formation offset in candles, price) for compact assertions on 5m fixtures."""
    swings = result.swings
    offsets = (to_ms(swings["formation_time"]) - START) // interval_ms("5m")
    return list(zip(swings["type"], offsets.tolist(), swings["price"].tolist(), strict=True))


PEAK = [100, 101, 102, 110, 103, 102, 101]
TROUGH_LOWS = [50, 49, 48, 40, 47, 48, 49]


def test_obvious_swing_high():
    result = detect_swings(bars(PEAK), "5m", CFG3)
    swings = result.swings

    assert list(swings.columns) == SWING_COLUMNS
    assert events(result) == [(HIGH, 3, 110.0)]
    row = swings.iloc[0]
    assert row["formation_time"] == pd.Timestamp("2024-01-01 00:15", tz="UTC")
    # confirmed at the close of the third candle to the right (opens 00:30, closes 00:35)
    assert row["confirmation_time"] == pd.Timestamp("2024-01-01 00:35", tz="UTC")
    assert row["timestamp"] == row["confirmation_time"]
    assert row["timeframe"] == "5m"
    assert (row["left_bars"], row["right_bars"]) == (3, 3)
    assert row["strength"] == 3
    assert bool(row["confirmed"]) is True


def test_obvious_swing_low():
    highs = [60, 59, 58, 57, 58, 59, 60]
    result = detect_swings(bars(highs, TROUGH_LOWS), "5m", CFG3)
    assert events(result) == [(LOW, 3, 40.0)]
    assert result.swings.iloc[0]["confirmation_time"] == pd.Timestamp("2024-01-01 00:35", tz="UTC")


def test_timestamps_are_utc_milliseconds():
    swings = detect_swings(bars(PEAK), "5m", CFG3).swings
    for column in ("timestamp", "formation_time", "confirmation_time"):
        assert str(swings[column].dtype) == "datetime64[ms, UTC]"


def test_swing_is_not_reported_before_its_confirming_candle_closes():
    candles = bars(PEAK + [100, 99])
    # with only two candles to the right of the peak, nothing is knowable yet
    assert detect_swings(candles.iloc[:6], "5m", CFG3).swings.empty
    # the third right-side candle closes: the swing appears
    assert events(detect_swings(candles.iloc[:7], "5m", CFG3)) == [(HIGH, 3, 110.0)]

    confirmation = ms("2024-01-01 00:35")
    assert detect_swings(candles, "5m", CFG3, as_of_ms=confirmation - 1).swings.empty
    assert events(detect_swings(candles, "5m", CFG3, as_of_ms=confirmation)) == [(HIGH, 3, 110.0)]


@pytest.mark.parametrize("right", [1, 2, 5])
def test_confirmation_delay_equals_right_bars(right):
    highs = [100, 101, 102, 110, 103, 102, 101, 100, 99, 98]
    config = SwingConfig(left_bars=3, right_bars=right)
    swings = detect_swings(bars(highs), "5m", config).swings
    high = swings[swings["type"] == HIGH].iloc[0]
    delay = high["confirmation_time"] - high["formation_time"]
    assert delay == pd.Timedelta(minutes=5 * (right + 1))


@pytest.mark.parametrize(
    ("left", "right", "timeframe"),
    [(1, 1, "5m"), (2, 2, "15m"), (3, 3, "5m"), (3, 3, "4h"), (5, 2, "1h"), (2, 5, "5m")],
)
def test_no_lookahead_every_prefix_matches_the_full_run(left, right, timeframe):
    """What the engine reports with candles 0..k must equal the full-history result cut at k.

    If any swing depended on a candle after its confirmation, some prefix would disagree.
    """
    config = SwingConfig(left_bars=left, right_bars=right, max_strength_lookback=20)
    candles = random_walk(120, seed=left * 10 + right, timeframe=timeframe)
    step = interval_ms(timeframe)
    full = detect_swings(candles, timeframe, config).swings
    assert len(full) > 10
    confirmation = to_ms(full["confirmation_time"])
    open_ms = to_ms(candles["open_time"])

    for k in range(len(candles) + 1):
        known_at = open_ms[k - 1] + step if k else open_ms[0]
        expected = full.loc[confirmation <= known_at].reset_index(drop=True)
        prefix = detect_swings(candles.iloc[:k], timeframe, config).swings
        pd.testing.assert_frame_equal(prefix, expected)
        # the as_of filter is equivalent to physically removing the later candles
        as_of = detect_swings(candles, timeframe, config, as_of_ms=known_at).swings
        pd.testing.assert_frame_equal(as_of, expected)


def test_no_lookahead_later_candles_cannot_change_an_emitted_swing():
    candles = random_walk(120, seed=7)
    cutoff = 60
    before = detect_swings(candles.iloc[:cutoff], "5m", CFG3).swings
    assert len(before) > 3

    # replace everything after the cutoff with wildly different prices
    tampered = candles.copy()
    tampered.loc[cutoff:, "high"] = 1_000_000.0
    tampered.loc[cutoff:, "low"] = 1.0
    after = detect_swings(tampered, "5m", CFG3).swings

    pd.testing.assert_frame_equal(after.iloc[: len(before)].reset_index(drop=True), before)
    extra = after.iloc[len(before) :]
    assert (to_ms(extra["confirmation_time"]) > to_ms(before["confirmation_time"]).max()).all()


def test_every_swing_is_confirmed_strictly_after_it_forms():
    candles = random_walk(300, seed=3)
    swings = detect_swings(candles, "5m", CFG3).swings
    delay = to_ms(swings["confirmation_time"]) - to_ms(swings["formation_time"])
    assert (delay == (CFG3.right_bars + 1) * interval_ms("5m")).all()
    assert swings["confirmation_time"].is_monotonic_increasing


@pytest.mark.parametrize("count", [0, 1, 6])
def test_insufficient_history_returns_no_swings(count):
    result = detect_swings(bars(PEAK[:count]), "5m", CFG3)
    assert result.swings.empty
    assert list(result.swings.columns) == SWING_COLUMNS
    assert result.swings.dtypes.equals(empty_swings().dtypes)
    assert result.diagnostics.not_evaluated == count


def test_first_and_last_candles_are_never_swings():
    # the global extremes sit inside the first/last N candles, where a full window is impossible
    highs = [500, 100, 101, 102, 110, 103, 102, 101, 600]
    lows = [1, 90, 91, 92, 100, 93, 92, 91, 2]
    assert events(detect_swings(bars(highs, lows), "5m", CFG3)) == [(HIGH, 4, 110.0)]


def test_equal_highs_earliest_one_is_the_swing():
    highs = [100, 101, 110, 110, 101, 100, 99]
    assert events(detect_swings(bars(highs), "5m", CFG2)) == [(HIGH, 2, 110.0)]


def test_equal_lows_earliest_one_is_the_swing():
    highs = [60, 59, 58, 58, 59, 60, 61]
    lows = [50, 49, 40, 40, 49, 50, 51]
    assert events(detect_swings(bars(highs, lows), "5m", CFG2)) == [(LOW, 2, 40.0)]


def test_equal_highs_further_apart_than_the_window_are_both_swings():
    highs = [100, 101, 110, 101, 100, 101, 110, 101, 100]
    result = detect_swings(bars(highs), "5m", CFG2)
    assert [e for e in events(result) if e[0] == HIGH] == [(HIGH, 2, 110.0), (HIGH, 6, 110.0)]


def test_flat_market_has_no_swings():
    assert detect_swings(bars([100.0] * 30), "5m", CFG3).swings.empty


def test_multiple_swings_in_order():
    highs = [100, 102, 104, 106, 104, 102, 100, 102, 104, 108, 104, 102, 100]
    result = detect_swings(bars(highs), "5m", CFG2)
    assert events(result) == [(HIGH, 3, 106.0), (LOW, 6, 90.0), (HIGH, 9, 108.0)]
    assert result.swings["confirmation_time"].is_monotonic_increasing


def test_outside_candle_can_be_both_a_high_and_a_low():
    highs = [100, 100, 100, 120, 100, 100, 100]
    lows = [90, 90, 90, 70, 90, 90, 90]
    assert events(detect_swings(bars(highs, lows), "5m", CFG3)) == [
        (HIGH, 3, 120.0),
        (LOW, 3, 70.0),
    ]


def test_output_is_deterministic():
    candles = random_walk(400, seed=11)
    first = detect_swings(candles, "5m", CFG3).swings
    second = detect_swings(candles.copy(), "5m", CFG3).swings
    pd.testing.assert_frame_equal(first, second)

    # row order of the input does not matter
    shuffled = candles.sample(frac=1.0, random_state=5).reset_index(drop=True)
    pd.testing.assert_frame_equal(detect_swings(shuffled, "5m", CFG3).swings, first)


@pytest.mark.parametrize(
    ("timeframe", "minutes"), [("5m", 5), ("15m", 15), ("1h", 60), ("4h", 240)]
)
def test_same_shape_on_each_timeframe(timeframe, minutes):
    swings = detect_swings(bars(PEAK, timeframe=timeframe), timeframe, CFG3).swings
    assert len(swings) == 1
    row = swings.iloc[0]
    start = pd.Timestamp("2024-01-01 00:00", tz="UTC")
    assert row["timeframe"] == timeframe
    assert row["formation_time"] == start + pd.Timedelta(minutes=3 * minutes)
    assert row["confirmation_time"] == start + pd.Timedelta(minutes=7 * minutes)


def test_candles_from_the_wrong_timeframe_grid_are_ignored():
    result = detect_swings(bars(PEAK, timeframe="5m"), "15m", CFG3)
    assert result.swings.empty
    assert result.diagnostics.off_grid == 4  # 00:05, 00:10, 00:20, 00:25


def test_window_touching_a_gap_is_not_evaluated():
    highs = PEAK + [100, 99, 98, 99, 100, 101, 109, 102, 101, 100]
    candles = bars(highs)
    assert [e[:2] for e in events(detect_swings(candles, "5m", CFG3)) if e[0] == HIGH] == [
        (HIGH, 3),
        (HIGH, 13),
    ]

    # remove one candle from the right-hand window of the first peak
    gapped = candles.drop(index=[5]).reset_index(drop=True)
    result = detect_swings(gapped, "5m", CFG3)

    assert [e[:2] for e in events(result) if e[0] == HIGH] == [(HIGH, 13)]  # far peak unaffected
    assert result.diagnostics.gaps == 1
    assert len(gapped) == len(candles) - 1  # nothing was filled in


def test_neighbours_across_a_gap_are_not_compared():
    # positionally 110 looks like a peak, but its right-hand neighbours are 30 minutes away
    candles = bars(PEAK).drop(index=[4, 5]).reset_index(drop=True)
    candles = pd.concat([candles, bars([90, 89, 88], start=ms("2024-01-01 00:35"))])
    assert detect_swings(candles, "5m", CFG2).swings.empty


def test_swing_after_a_gap_needs_a_full_left_window_after_the_gap():
    highs = [100, 101, 102, 110, 103, 102, 101]
    late = bars(highs, start=ms("2024-01-02 00:00"))
    candles = pd.concat([bars([120, 119, 118]), late], ignore_index=True)
    result = detect_swings(candles, "5m", CFG3)
    assert len(result.swings) == 1
    row = result.swings.iloc[0]
    assert row["formation_time"] == pd.Timestamp("2024-01-02 00:15", tz="UTC")
    assert row["strength"] == 3  # strength does not reach back across the gap


def test_identical_duplicate_rows_are_collapsed():
    candles = bars(PEAK)
    doubled = pd.concat([candles, candles.iloc[[2, 3]]], ignore_index=True)
    result = detect_swings(doubled, "5m", CFG3)
    assert events(result) == [(HIGH, 3, 110.0)]
    assert result.diagnostics.duplicates_collapsed == 2


def test_conflicting_duplicate_timestamps_are_treated_as_missing():
    candles = bars(PEAK)
    conflict = candles.iloc[[4]].copy()
    conflict["high"] = 999.0
    result = detect_swings(pd.concat([candles, conflict], ignore_index=True), "5m", CFG3)
    assert result.swings.empty  # the peak's window now contains an untrustworthy timestamp
    assert result.diagnostics.conflicting_duplicates == 2
    assert result.diagnostics.gaps == 1


def test_incomplete_derived_candles_are_treated_as_missing():
    candles = bars(PEAK)
    candles["base_count"] = 5
    assert events(detect_swings(candles, "5m", CFG3)) == [(HIGH, 3, 110.0)]

    candles.loc[5, "base_count"] = 3  # built over a hole in the 1m data
    result = detect_swings(candles, "5m", CFG3)
    assert result.swings.empty
    assert result.diagnostics.incomplete == 1


def test_open_candle_is_ignored():
    candles = bars(PEAK)
    still_open = ms("2024-01-01 00:32")  # the 00:30 candle has not closed
    result = detect_swings(candles, "5m", CFG3, as_of_ms=still_open)
    assert result.swings.empty
    assert result.diagnostics.not_closed == 1


def test_non_finite_prices_are_treated_as_missing():
    candles = bars(PEAK)
    candles.loc[1, "high"] = float("nan")
    result = detect_swings(candles, "5m", CFG3)
    assert result.swings.empty
    assert result.diagnostics.invalid == 1


def test_strength_counts_lower_candles_to_the_left_and_is_capped():
    highs = [200, *range(100, 130), 150, 149, 148, 147]
    candles = bars(highs)
    peak = detect_swings(candles, "5m", SwingConfig(3, 3, max_strength_lookback=200)).swings
    peak = peak[peak["type"] == HIGH].iloc[0]
    assert peak["price"] == 150.0
    assert peak["strength"] == 30  # stopped by the 200 at the start

    capped = detect_swings(candles, "5m", SwingConfig(3, 3, max_strength_lookback=10)).swings
    assert capped[capped["type"] == HIGH].iloc[0]["strength"] == 10


def test_strength_is_at_least_left_bars():
    swings = detect_swings(random_walk(500, seed=2), "5m", CFG3).swings
    assert (swings["strength"] >= CFG3.left_bars).all()


@pytest.mark.parametrize(("left", "right"), [(0, 3), (3, 0), (-1, 2)])
def test_invalid_window_is_rejected(left, right):
    with pytest.raises(ValueError):
        SwingConfig(left_bars=left, right_bars=right)

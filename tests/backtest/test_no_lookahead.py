"""The backtest result at time T depends only on information available at or before T."""

from __future__ import annotations

import pandas as pd
import pytest

from backtest_helpers import START
from helpers import random_walk_candles
from smc.backtest.engine import (
    backtest_candles,
    backtest_frame,
    run_backtest,
    trades_from_events,
)
from smc.backtest.models import END_OF_DATA, PENDING_END_OF_DATA, BacktestConfig
from smc.features.setups import detect_setups
from smc.features.swings import SwingConfig
from smc.timeutils import interval_ms, to_ms

CONFIG = BacktestConfig(entry_slippage_bps=1.0, exit_slippage_bps=2.0)
SWING = {"swing_config": SwingConfig(1, 1)}


@pytest.mark.parametrize(
    ("timeframe", "seed", "stride"), [("5m", 1, 1), ("15m", 2, 3), ("1h", 3, 3), ("4h", 4, 3)]
)
def test_every_prefix_given_the_setups_known_then(timeframe, seed, stride):
    """Replaying candles 0..k with the setups known by then equals the full log cut at k.

    Every prefix is checked on 5m and every third on the other timeframes.

    Phase 7 guarantees that the setups known at k are the same rows in the full run, so this
    isolates the backtester: it must not let any later candle or later setup change the past.
    """
    candles = random_walk_candles(START, 300, seed, timeframe)
    step = interval_ms(timeframe)
    setups = detect_setups(candles, timeframe, **SWING).setups
    open_ms = to_ms(candles["open_time"])
    prices = [candles[name].to_numpy() for name in ("open", "high", "low")]

    def replay(count: int, known: pd.DataFrame) -> pd.DataFrame:
        cut = [values[:count] for values in prices]
        return run_backtest(open_ms[:count], *cut, known, timeframe, CONFIG)[0]

    full_events = replay(len(candles), setups)
    assert (full_events["event"] == "ENTRY_FILL").sum() > 20
    stamps = to_ms(full_events["timestamp"])
    created = to_ms(setups["creation_time"])

    for k in range(0, len(candles) + 1, stride):
        known_at = int(open_ms[k - 1] + step) if k else int(open_ms[0])
        events = replay(k, setups.loc[created <= known_at])
        expected = full_events.loc[stamps <= known_at].reset_index(drop=True)
        pd.testing.assert_frame_equal(events, expected)
        pd.testing.assert_frame_equal(
            trades_from_events(events, timeframe),
            trades_from_events(full_events, timeframe, as_of_ms=known_at),
        )


@pytest.mark.parametrize(("timeframe", "seed"), [("5m", 5), ("15m", 6), ("1h", 7), ("4h", 8)])
def test_historical_cuts_with_everything_recomputed(timeframe, seed):
    """Cut the history, rebuild the Phase 7 setups from the cut candles only, and backtest."""
    candles = random_walk_candles(START, 600, seed, timeframe)
    step = interval_ms(timeframe)
    full = backtest_candles(candles, timeframe, CONFIG, setup_kwargs=SWING)
    stamps = to_ms(full.events["timestamp"])
    open_ms = to_ms(candles["open_time"])
    for k in (60, 173, 299, 421, 588):
        known_at = int(open_ms[k - 1] + step)
        part = backtest_candles(candles.iloc[:k], timeframe, CONFIG, setup_kwargs=SWING)
        expected = full.events.loc[stamps <= known_at].reset_index(drop=True)
        pd.testing.assert_frame_equal(part.events, expected)
        as_of = trades_from_events(full.events, timeframe, as_of_ms=known_at)
        pd.testing.assert_frame_equal(part.trades, as_of)
        # the as-of switch on the full candles is the same as cutting them
        switched = backtest_candles(
            candles, timeframe, CONFIG, setup_kwargs=SWING, as_of_ms=known_at
        )
        pd.testing.assert_frame_equal(switched.trades, part.trades)


@pytest.mark.parametrize(("timeframe", "seed"), [("5m", 9), ("1h", 10)])
def test_future_tampering_cannot_change_earlier_results(timeframe, seed):
    candles = random_walk_candles(START, 600, seed, timeframe)
    cut = int(len(candles) * 0.6)  # the last 40% is replaced with extreme prices
    before = backtest_candles(candles.iloc[:cut], timeframe, CONFIG, setup_kwargs=SWING)
    assert len(before.trades) > 30

    tampered = candles.copy()
    for column, value in (("high", 1e6), ("low", 1.0), ("close", 500_000.0), ("open", 500_000.0)):
        tampered.loc[cut:, column] = value
    after = backtest_candles(tampered, timeframe, CONFIG, setup_kwargs=SWING)

    known_at = int(to_ms(candles["open_time"])[cut - 1]) + interval_ms(timeframe)
    pd.testing.assert_frame_equal(after.events.iloc[: len(before.events)], before.events)
    assert (to_ms(after.events["timestamp"])[len(before.events) :] > known_at).all()
    as_of = trades_from_events(after.events, timeframe, as_of_ms=known_at)
    pd.testing.assert_frame_equal(as_of, before.trades)

    # every trade that ended before the cut is identical, row for row
    ended = before.trades[~before.trades["outcome"].isin([END_OF_DATA, PENDING_END_OF_DATA])]
    later = after.trades.set_index("setup_id").loc[ended["setup_id"]].reset_index()
    pd.testing.assert_frame_equal(later, ended.reset_index(drop=True))


def test_the_backtest_does_not_read_phase_7_lifecycle_columns():
    candles = random_walk_candles(START, 800, 3, "5m")
    setups = detect_setups(candles, "5m", **SWING).setups
    expected = backtest_frame(candles, setups, "5m", CONFIG)

    scrambled = setups.copy()
    scrambled["status"] = "PENDING"
    for column in ("entry_touch_time", "entry_through_time", "end_time"):
        scrambled[column] = pd.NaT
    scrambled["bars_to_entry"] = pd.NA
    scrambled["sl_reached_on_entry_candle"] = True
    scrambled["end_reason"] = "nonsense"
    scrambled["rr"] = -123.0  # the stored R:R is not an input either
    result = backtest_frame(candles, scrambled, "5m", CONFIG)
    pd.testing.assert_frame_equal(result.trades, expected.trades)
    pd.testing.assert_frame_equal(result.events, expected.events)


def test_a_setup_is_never_filled_at_or_before_the_close_that_made_it_known():
    for seed in range(3):
        trades = backtest_candles(
            random_walk_candles(START, 1500, seed, "5m"), "5m", CONFIG, setup_kwargs=SWING
        ).trades
        touched = trades[trades["entry_touch_time"].notna()]
        filled = trades[trades["entry_fill_time"].notna()]
        assert len(filled) > 50
        assert (touched["entry_touch_time"] > touched["setup_time"]).all()
        assert (filled["entry_fill_time"] > filled["setup_time"]).all()
        exited = filled[filled["exit_time"].notna()]
        assert (exited["exit_time"] >= exited["entry_fill_time"]).all()


def test_targets_and_stops_are_exactly_the_phase_7_values():
    candles = random_walk_candles(START, 1500, 4, "5m")
    setups = detect_setups(candles, "5m", **SWING).setups
    trades = backtest_frame(candles, setups, "5m", CONFIG).trades
    by_id = setups.set_index("setup_id")
    tp = trades[trades["outcome"] == "TP"]
    sl = trades[trades["outcome"] == "SL"]
    assert len(tp) > 10 and len(sl) > 10
    # a target exit is at the target fixed when the setup was created, never a later level
    targets = by_id.loc[tp["setup_id"], "target_price"].to_numpy()
    stops = by_id.loc[sl["setup_id"], "sl_price"].to_numpy()
    assert (tp["exit_price"].to_numpy() == targets).all()
    assert (sl["exit_price"].to_numpy() == stops).all()
    assert (sl["gross_r"] == -1.0).all()

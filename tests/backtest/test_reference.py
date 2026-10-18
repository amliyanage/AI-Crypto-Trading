"""The production engine against the simple reference model, on all four timeframes."""

from __future__ import annotations

import pytest

from backtest_helpers import NO_FEES, START, Book, assert_matches_reference, reference_backtest
from helpers import random_walk_candles
from smc.backtest.engine import backtest_frame
from smc.backtest.models import (
    AMBIGUOUS_INTRABAR,
    FILL_TOUCH,
    SL,
    SUPERSEDED,
    TP,
    BacktestConfig,
)
from smc.features.setups import detect_setups
from smc.features.swings import SwingConfig

COSTS = BacktestConfig(
    maker_fee_bps=2.0, taker_fee_bps=5.0, entry_slippage_bps=1.0, exit_slippage_bps=3.0
)
TOUCH = BacktestConfig(fill_rule=FILL_TOUCH)


def run_both(candles, timeframe, config, swing=None):
    setups = detect_setups(candles, timeframe, swing or SwingConfig(1, 1)).setups
    ordered = candles.sort_values("open_time").reset_index(drop=True)
    result = backtest_frame(candles, setups, timeframe, config)
    return result, reference_backtest(ordered, setups, timeframe, config)


@pytest.mark.parametrize(
    ("timeframe", "seed"), [("5m", 1), ("15m", 2), ("1h", 3), ("4h", 4)]
)
def test_engine_matches_the_reference_on_every_timeframe(timeframe, seed):
    candles = random_walk_candles(START, 2500, seed, timeframe)
    result, reference = run_both(candles, timeframe, COSTS)
    outcomes = set(result.trades["outcome"])
    assert {TP, SL, SUPERSEDED, AMBIGUOUS_INTRABAR} <= outcomes
    assert len(result.trades) > 200
    assert_matches_reference(result.trades, reference)


@pytest.mark.parametrize("config", [NO_FEES, TOUCH, COSTS])
def test_engine_matches_the_reference_under_each_configuration(config):
    candles = random_walk_candles(START, 2000, 7, "5m")
    result, reference = run_both(candles, "5m", config)
    assert_matches_reference(result.trades, reference)


def test_engine_matches_the_reference_with_the_default_swing_window():
    candles = random_walk_candles(START, 3000, 9, "15m")
    result, reference = run_both(candles, "15m", COSTS, swing=SwingConfig(3, 3))
    assert len(result.trades) > 50
    assert_matches_reference(result.trades, reference)


def test_engine_matches_the_reference_across_data_gaps():
    candles = random_walk_candles(START, 2500, 11, "5m")
    candles = candles.drop(index=[600, 601, 1400, 2100]).reset_index(drop=True)
    result, reference = run_both(candles, "5m", COSTS)
    assert result.resets == 3
    assert_matches_reference(result.trades, reference)


def test_engine_matches_the_reference_on_hand_built_scenarios():
    book = Book(count=60)
    book.setup(known_at=2)
    book.setup(known_at=2, entry=102.0, zone="OB")
    book.setup(known_at=2, zone="NONE")
    book.candle(4, low=101.0)
    book.candle(6, open=99.0, low=94.0, high=99.5)  # opens beyond one entry, stops both out
    book.setup(known_at=12, direction="SHORT", entry=110.0, stop=120.0, target=85.0)
    book.candle(14, high=110.0)
    book.candle(16, high=112.0, low=84.0)  # entry and target on one candle
    book.setup(known_at=22, target=None)
    book.candle(25, low=99.0)
    book.drop(30)
    book.setup(known_at=35)
    book.candle(38, low=99.0)
    book.candle(40, open=112.0, high=113.0, low=111.0)
    book.setup(known_at=45)
    for config in (NO_FEES, TOUCH, COSTS):
        result = book.run(config)
        reference = reference_backtest(book.candles(), book.setups(), "5m", config)
        assert_matches_reference(result.trades, reference)

"""Backtest state machine on hand-built candles and setups.

A LONG setup here has entry 100, stop 95 (risk 5) and target 110 (+2R) and becomes known at the
close of candle 2. A SHORT setup has entry 110, stop 120 (risk 10) and target 85 (+2.5R).
"""

from __future__ import annotations

import pandas as pd
import pytest

from backtest_helpers import NO_FEES, START, Book
from helpers import random_walk_candles
from smc.backtest.engine import backtest_frame, trades_from_events
from smc.backtest.models import (
    AMBIGUOUS_INTRABAR,
    CANCELLED,
    CANCELLED_GAP,
    DATA_GAP,
    END_OF_DATA,
    ENTRY_AND_TARGET,
    ENTRY_FILL,
    ENTRY_TOUCH,
    EVENT_COLUMNS,
    EXIT,
    FILL_TOUCH,
    GAP_EXIT,
    NO_ENTRY,
    PENDING_END_OF_DATA,
    SETUP_NO_ENTRY,
    SETUP_PENDING,
    SL,
    STOP_AND_TARGET,
    SUPERSEDED,
    TP,
    TRADE_COLUMNS,
    TRADE_DTYPES,
    BacktestConfig,
    empty_frame,
)
from smc.features.setups import detect_setups
from smc.features.swings import SwingConfig
from smc.timeutils import to_ms

TOUCH = BacktestConfig(fill_rule=FILL_TOUCH, maker_fee_bps=0.0, taker_fee_bps=0.0)


def long_book(**kwargs) -> Book:
    book = Book(**kwargs)
    book.setup(known_at=2)
    return book


def short_book() -> Book:
    book = Book()
    book.setup(known_at=2, direction="SHORT", entry=110.0, stop=120.0, target=85.0)
    return book


def trade(result, setup_id: int = 0) -> pd.Series:
    return result.trades.set_index("setup_id").loc[setup_id]


def log(result) -> list[tuple]:
    events = result.events
    return list(zip(events["timestamp"], events["setup_id"], events["event"], strict=True))


# --- entry ---------------------------------------------------------------------------------


def test_untouched_setup_stays_pending():
    book = long_book()
    result = book.run()
    assert list(result.trades.columns) == TRADE_COLUMNS
    assert list(result.events.columns) == EVENT_COLUMNS
    row = trade(result)
    assert row["outcome"] == PENDING_END_OF_DATA
    assert pd.isna(row["entry_touch_time"]) and pd.isna(row["entry_fill_time"])
    assert pd.isna(row["trade_id"]) and pd.isna(row["net_r"])
    assert log(result) == [(book.close(2), 0, SETUP_PENDING)]


def test_long_entry_touch_is_recorded_but_not_a_fill():
    book = long_book()
    book.candle(5, low=100.0)  # trades exactly at the limit price
    row = trade(book.run())
    assert row["entry_touch_time"] == book.close(5)
    assert pd.isna(row["entry_fill_time"]) and row["outcome"] == PENDING_END_OF_DATA
    # under the TOUCH rule the same candle is a fill
    row = trade(book.run(TOUCH))
    assert row["entry_fill_time"] == book.close(5) and row["outcome"] == END_OF_DATA


def test_long_entry_through_fills_at_the_limit_price():
    book = long_book()
    book.candle(5, low=99.5)
    result = book.run()
    row = trade(result)
    assert row["entry_touch_time"] == row["entry_fill_time"] == book.close(5)
    assert (row["entry_fill_price"], row["trade_id"], row["outcome"]) == (100.0, 0, END_OF_DATA)
    assert pd.isna(row["exit_time"]) and pd.isna(row["net_r"])  # still open: no result
    assert log(result)[1:] == [(book.close(5), 0, ENTRY_TOUCH), (book.close(5), 0, ENTRY_FILL)]


def test_touch_first_and_fill_on_a_later_candle():
    book = long_book()
    book.candle(5, low=100.0)
    book.candle(8, low=99.0)
    row = trade(book.run())
    assert (row["entry_touch_time"], row["entry_fill_time"]) == (book.close(5), book.close(8))


def test_short_entry_touch_and_through():
    book = short_book()
    book.candle(5, high=110.0)
    book.candle(7, high=111.0)
    row = trade(book.run())
    assert (row["entry_touch_time"], row["entry_fill_time"]) == (book.close(5), book.close(7))
    assert row["entry_fill_price"] == 110.0


def test_the_candle_that_made_the_setup_known_cannot_fill_it():
    book = long_book()
    book.candle(2, low=50.0)  # the anchor candle itself traded far below entry and stop
    assert trade(book.run())["outcome"] == PENDING_END_OF_DATA
    book.candle(3, low=99.0)  # the first candle after it can
    assert trade(book.run())["entry_fill_time"] == book.close(3)


def test_candle_opening_beyond_the_entry_still_fills_at_the_limit_price():
    book = long_book()
    book.candle(5, open=98.0, low=97.0, high=99.0)
    row = trade(book.run())
    assert (row["entry_fill_price"], row["outcome"]) == (100.0, END_OF_DATA)  # no price improvement


# --- stop and target -----------------------------------------------------------------------


def filled_long() -> Book:
    book = long_book()
    book.candle(5, low=99.5)
    return book


def test_stop_hit():
    book = filled_long()
    book.candle(8, low=94.0)
    row = trade(book.run())
    assert (row["outcome"], row["exit_time"], row["exit_price"]) == (SL, book.close(8), 95.0)
    assert (row["gross_r"], row["net_r"]) == (-1.0, -1.0)
    assert (row["holding_bars"], row["holding_seconds"]) == (3, 900)
    assert bool(row["same_candle_exit"]) is False


def test_target_hit():
    book = filled_long()
    book.candle(8, high=111.0)
    row = trade(book.run())
    assert (row["outcome"], row["exit_price"], row["gross_r"]) == (TP, 110.0, 2.0)


def test_stop_and_target_on_one_later_candle_are_ambiguous():
    book = filled_long()
    book.candle(8, low=94.0, high=111.0)
    result = book.run()
    row = trade(result)
    assert (row["outcome"], row["ambiguity"]) == (AMBIGUOUS_INTRABAR, STOP_AND_TARGET)
    assert row["exit_time"] == book.close(8)
    assert pd.isna(row["exit_price"]) and pd.isna(row["gross_r"]) and pd.isna(row["net_r"])
    # it is neither a win nor a loss in the statistics
    assert (result.summary["tp"], result.summary["sl"], result.summary["ambiguous"]) == (0, 0, 1)
    assert result.summary["resolved"] == 0 and result.equity.empty


def test_entry_and_stop_on_one_candle_is_a_loss():
    book = long_book()
    book.candle(5, low=94.0)  # opens at 105, trades down through 100 and 95
    row = trade(book.run())
    assert (row["outcome"], row["gross_r"]) == (SL, -1.0)
    assert row["entry_fill_time"] == row["exit_time"] == book.close(5)
    assert bool(row["same_candle_exit"]) is True and row["holding_bars"] == 0


def test_entry_and_target_on_one_candle_is_ambiguous():
    book = long_book()
    book.candle(5, low=99.0, high=111.0)
    row = trade(book.run())
    assert (row["outcome"], row["ambiguity"]) == (AMBIGUOUS_INTRABAR, ENTRY_AND_TARGET)
    assert pd.isna(row["net_r"])


def test_fill_at_the_open_then_target_on_the_same_candle_is_a_win():
    book = long_book()
    book.candle(5, open=99.5, low=99.0, high=111.0)  # the open already traded through the limit
    row = trade(book.run())
    assert (row["outcome"], row["gross_r"]) == (TP, 2.0)
    assert bool(row["same_candle_exit"]) is True


def test_gap_through_the_stop_exits_at_the_open():
    book = filled_long()
    book.candle(8, open=93.0, low=92.0, high=94.0)
    row = trade(book.run())
    assert (row["outcome"], row["exit_price"]) == (GAP_EXIT, 93.0)  # not the stop price 95
    assert row["gross_r"] == pytest.approx(-1.4)


def test_gap_through_the_target_is_paid_at_the_target_only():
    book = filled_long()
    book.candle(8, open=112.0, low=111.0, high=113.0)
    row = trade(book.run())
    assert (row["outcome"], row["exit_price"], row["gross_r"]) == (TP, 110.0, 2.0)


def test_stop_and_target_never_move():
    book = filled_long()
    book.candle(7, high=109.9)  # almost at the target: no break-even, no trailing
    book.candle(9, low=95.0)
    row = trade(book.run())
    assert (row["outcome"], row["exit_price"], row["gross_r"]) == (SL, 95.0, -1.0)


def test_short_trade_results():
    book = short_book()
    book.candle(5, high=111.0)
    book.candle(8, low=84.0)
    row = trade(book.run())
    assert (row["outcome"], row["exit_price"], row["gross_r"]) == (TP, 85.0, 2.5)

    book = short_book()
    book.candle(5, high=111.0)
    book.candle(8, high=121.0)
    assert (trade(book.run())["outcome"], trade(book.run())["gross_r"]) == (SL, -1.0)

    book = short_book()
    book.candle(5, high=121.0)  # entry and stop on one candle
    assert trade(book.run())["outcome"] == SL


def test_setup_without_a_target_is_evaluated_with_the_stop_only():
    book = Book()
    book.setup(known_at=2, target=None)
    book.candle(5, low=99.5)
    book.candle(8, high=500.0)  # no target: nothing to hit
    assert trade(book.run())["outcome"] == END_OF_DATA
    book.candle(9, low=94.0)
    row = trade(book.run())
    assert (row["outcome"], row["gross_r"]) == (SL, -1.0)
    assert pd.isna(row["target_price"])


def test_setup_without_a_zone_is_reported_but_never_traded():
    book = Book()
    book.setup(known_at=2, zone="NONE")
    book.candle(5, low=50.0)
    result = book.run()
    row = trade(result)
    assert row["outcome"] == NO_ENTRY and pd.isna(row["entry_fill_time"])
    assert log(result) == [(book.close(2), 0, SETUP_NO_ENTRY)]
    assert (result.summary["no_entry"], result.summary["filled"]) == (1, 0)


def test_one_setup_gives_at_most_one_trade():
    book = filled_long()
    book.candle(8, low=94.0)  # stopped out
    book.candle(12, low=99.0)  # price returns to the entry: no second trade
    book.candle(15, high=111.0)
    result = book.run()
    assert [event for _, _, event in log(result)].count(ENTRY_FILL) == 1
    assert trade(result)["outcome"] == SL and len(result.trades) == 1


# --- supersession, gaps, end of data -------------------------------------------------------


def test_pending_order_is_superseded_by_the_next_anchor():
    book = long_book()
    second = book.setup(known_at=10, entry=101.0)
    result = book.run()
    assert trade(result, 0)["outcome"] == SUPERSEDED
    assert trade(result, second)["outcome"] == PENDING_END_OF_DATA
    assert log(result) == [
        (book.close(2), 0, SETUP_PENDING),
        (book.close(10), 0, CANCELLED),  # cancelled first, then the new setup is placed
        (book.close(10), 1, SETUP_PENDING),
    ]
    # the cancelled order cannot fill afterwards
    book.candle(14, low=99.0)
    assert trade(book.run(), 0)["outcome"] == SUPERSEDED


def test_order_filled_on_the_new_anchor_candle_is_not_superseded():
    book = long_book()
    book.setup(known_at=10, entry=101.0)
    book.candle(10, low=99.5)  # the candle that brings the new anchor also fills the old order
    row = trade(book.run(), 0)
    assert row["entry_fill_time"] == book.close(10) and row["outcome"] == END_OF_DATA


def test_touched_but_unfilled_order_is_superseded_too():
    book = long_book()
    book.candle(5, low=100.0)  # touch only
    book.setup(known_at=10, entry=101.0)
    row = trade(book.run(), 0)
    assert row["entry_touch_time"] == book.close(5) and row["outcome"] == SUPERSEDED


def test_open_trade_is_not_cancelled_by_a_later_anchor():
    book = filled_long()
    book.setup(known_at=10, entry=101.0)
    book.candle(15, high=111.0)
    row = trade(book.run(), 0)
    assert (row["outcome"], row["exit_time"]) == (TP, book.close(15))


def test_data_gap_before_entry_cancels_the_order():
    book = long_book()
    book.drop(6)
    book.candle(7, low=50.0)  # the first candle after the hole would otherwise fill and stop out
    result = book.run()
    row = trade(result)
    assert row["outcome"] == CANCELLED_GAP and pd.isna(row["entry_fill_time"])
    assert log(result)[-1] == (book.close(7), 0, CANCELLED)
    assert result.resets == 1


def test_data_gap_while_in_a_position_has_no_invented_exit():
    book = filled_long()
    book.drop(8)
    book.candle(9, high=111.0)  # the target is reached right after the hole: not credited
    result = book.run()
    row = trade(result)
    assert (row["outcome"], row["exit_time"]) == (DATA_GAP, book.close(9))
    assert pd.isna(row["exit_price"]) and pd.isna(row["net_r"])
    assert result.summary["data_gap"] == 1 and result.summary["resolved"] == 0


def test_end_of_data_while_pending_and_while_open():
    assert trade(long_book(count=6).run())["outcome"] == PENDING_END_OF_DATA
    book = long_book(count=7)
    book.candle(5, low=99.5)
    row = trade(book.run())
    assert row["outcome"] == END_OF_DATA and pd.isna(row["exit_time"])


def test_no_time_expiry():
    book = long_book(count=400)
    book.candle(390, low=99.0)  # filled 388 candles after it became known
    assert trade(book.run())["entry_fill_time"] == book.close(390)


# --- fees, slippage, holding, concurrency --------------------------------------------------


def test_fees_and_slippage_reach_the_trade_record():
    config = BacktestConfig(
        maker_fee_bps=2.0, taker_fee_bps=5.0, entry_slippage_bps=10.0, exit_slippage_bps=10.0
    )
    book = filled_long()
    book.candle(8, high=111.0)
    row = trade(book.run(config))
    assert row["entry_fill_price"] == pytest.approx(100.1)
    assert (row["exit_price"], row["exit_fill_price"]) == (110.0, pytest.approx(109.89))
    assert row["gross_r"] == 2.0  # the raw result is untouched by costs
    assert row["slippage_r"] == pytest.approx(0.042)
    assert row["fees_r"] == pytest.approx((100.1 + 109.89) * 0.0002 / 5)
    assert row["net_r"] == pytest.approx(row["gross_r"] - row["slippage_r"] - row["fees_r"])
    # the setup itself is unchanged
    assert (row["entry_price"], row["sl_price"], row["target_price"], row["risk"]) == (
        100.0, 95.0, 110.0, 5.0,
    )


def test_overlapping_trades_are_independent_and_counted():
    book = Book()
    a = book.setup(known_at=2, entry=100.0, stop=95.0, target=110.0)
    b = book.setup(known_at=2, entry=102.0, stop=95.0, target=110.0, zone="OB")
    book.candle(4, low=101.0)  # fills b only
    book.candle(6, low=99.0)  # fills a while b is open
    book.candle(9, high=111.0)  # both reach the target
    result = book.run()
    assert result.trades["anchor_id"].tolist() == [0, 0]
    assert (trade(result, a)["outcome"], trade(result, b)["outcome"]) == (TP, TP)
    assert (trade(result, b)["trade_id"], trade(result, a)["trade_id"]) == (0, 1)  # in fill order
    assert trade(result, b)["concurrent_at_entry"] == 0  # nothing else was open
    assert trade(result, a)["concurrent_at_entry"] == 1  # b was still open
    assert result.summary["max_concurrent_positions"] == 2
    assert trade(result, b)["gross_r"] == pytest.approx(8 / 7)  # each on its own entry and risk


def test_long_and_short_trades_can_be_open_together():
    book = Book()
    book.setup(known_at=2)
    book.candle(4, low=99.0)
    book.setup(known_at=6, direction="SHORT", entry=108.0, stop=118.0, target=85.0)
    book.candle(8, high=109.0)  # fills the short; the long's target at 110 is not reached
    result = book.run()
    assert result.trades["outcome"].tolist() == [END_OF_DATA, END_OF_DATA]
    assert result.trades["concurrent_at_entry"].tolist() == [0, 1]


# --- event log -----------------------------------------------------------------------------


def test_event_log_reproduces_the_trade_table():
    book = Book()
    book.setup(known_at=2)
    book.setup(known_at=2, entry=102.0, zone="OB")
    book.candle(4, low=101.0)
    book.candle(6, low=94.0)
    book.setup(known_at=10, direction="SHORT", entry=110.0, stop=120.0, target=85.0)
    result = book.run(BacktestConfig())
    pd.testing.assert_frame_equal(trades_from_events(result.events, "5m"), result.trades)
    # the first event of every setup carries its whole Phase 7 snapshot
    first = result.events[result.events["event"].isin([SETUP_PENDING, SETUP_NO_ENTRY])]
    assert first[["direction", "entry_price", "sl_price", "risk", "setup_time"]].notna().all().all()
    later = result.events[~result.events.index.isin(first.index)]
    assert later["direction"].isna().all()


def test_as_of_view_shows_only_what_was_known():
    book = filled_long()
    book.candle(8, high=111.0)
    result = book.run()

    def at(k):
        return trades_from_events(result.events, "5m", as_of_ms=int(to_ms([book.close(k)])[0]))

    assert at(1).empty  # the setup is not known yet
    assert at(2)["outcome"].tolist() == [PENDING_END_OF_DATA]
    assert at(5)["outcome"].tolist() == [END_OF_DATA]  # filled, result not known yet
    assert pd.isna(at(5).iloc[0]["net_r"])
    assert at(8)["outcome"].tolist() == [TP]


def test_exit_event_carries_the_result():
    book = filled_long()
    book.candle(8, low=94.0)
    events = book.run().events
    exit_event = events[events["event"] == EXIT].iloc[0]
    assert (exit_event["outcome"], exit_event["price"], exit_event["gross_r"]) == (SL, 95.0, -1.0)


def test_empty_input_gives_empty_output():
    result = Book().run()
    assert result.trades.empty and result.events.empty and result.equity.empty
    assert result.trades.dtypes.equals(empty_frame(TRADE_DTYPES).dtypes)
    assert result.summary["setups"] == 0 and result.summary["win_rate"] is None


def test_repeat_runs_are_identical():
    book = filled_long()
    book.candle(8, low=94.0)
    first, again = book.run(BacktestConfig()), book.run(BacktestConfig())
    pd.testing.assert_frame_equal(first.trades, again.trades)
    pd.testing.assert_frame_equal(first.events, again.events)
    assert first.summary == again.summary


@pytest.mark.parametrize("timeframe", ["5m", "15m", "1h", "4h"])
def test_same_rules_on_each_timeframe(timeframe):
    book = Book(timeframe=timeframe)
    book.setup(known_at=2)
    book.candle(5, low=99.5)
    book.candle(8, high=111.0)
    row = trade(book.run())
    step = book.step // 1000
    assert (row["outcome"], row["holding_bars"], row["holding_seconds"]) == (TP, 3, 3 * step)
    assert row["timeframe"] == timeframe


# --- consistency with the locked Phase 7 engine --------------------------------------------


@pytest.mark.parametrize("seed", [1, 2])
def test_backtest_agrees_with_phase_7_entry_evidence(seed):
    candles = random_walk_candles(START, 2000, seed, "5m")
    setups = detect_setups(candles, "5m", SwingConfig(1, 1)).setups
    through = backtest_frame(candles, setups, "5m", NO_FEES).trades
    touch = backtest_frame(candles, setups, "5m", TOUCH).trades
    assert through["setup_id"].tolist() == setups["setup_id"].tolist()  # one row per setup

    # Phase 7 fields are copied, never changed
    for ours, theirs in (("entry_price", "entry_price"), ("sl_price", "sl_price"),
                         ("target_price", "target_price"), ("risk", "risk"),
                         ("setup_time", "creation_time")):
        pd.testing.assert_series_equal(through[ours], setups[theirs], check_names=False)

    # the same first touch, and a THROUGH fill exactly when Phase 7 saw a trade-through
    pd.testing.assert_series_equal(
        through["entry_touch_time"], setups["entry_touch_time"], check_names=False
    )
    pd.testing.assert_series_equal(
        through["entry_fill_time"], setups["entry_through_time"], check_names=False
    )
    # under TOUCH, filled exactly when Phase 7 says ENTRY_TOUCHED
    pd.testing.assert_series_equal(
        touch["entry_fill_time"], setups["entry_touch_time"], check_names=False
    )
    # Phase 7 supersession and no-zone rows are respected
    cancelled = setups["end_reason"] == "SUPERSEDED"
    assert (through.loc[cancelled, "outcome"] == SUPERSEDED).all()
    assert (touch["outcome"] == SUPERSEDED).equals(cancelled)
    assert (through["outcome"] == NO_ENTRY).equals(setups["zone_type"] == "NONE")
    # an entry candle that also reached the stop is a loss here, never a win or ambiguous
    stopped = setups["sl_reached_on_entry_candle"] & (
        setups["entry_touch_time"] == setups["entry_through_time"]
    )
    same_candle = through.loc[stopped & through["same_candle_exit"], "outcome"]
    assert set(same_candle) <= {SL, GAP_EXIT, AMBIGUOUS_INTRABAR}
    assert not (through.loc[stopped & through["same_candle_exit"], "outcome"] == TP).any()

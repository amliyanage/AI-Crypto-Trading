"""Statistics and the cumulative-R equity curve."""

from __future__ import annotations

import pytest

from backtest_helpers import NO_FEES, Book
from smc.backtest.metrics import equity_curve, resolved_trades, summarize
from smc.backtest.models import EQUITY_COLUMNS, BacktestConfig


def sequence(outcomes: str) -> Book:
    """One LONG trade per letter, ten candles apart: W = target (+2R), L = stop (-1R),
    A = stop and target on one candle (ambiguous), O = filled and left open (use it last:
    every trade shares the same stop, so a later L would stop it out too)."""
    book = Book(count=10 * len(outcomes) + 10)
    for index, letter in enumerate(outcomes):
        base = 10 * index
        book.setup(known_at=base + 2)
        book.candle(base + 5, low=99.5)
        if letter == "W":
            book.candle(base + 7, high=111.0)
        elif letter == "L":
            book.candle(base + 7, low=94.0)
        elif letter == "A":
            book.candle(base + 7, low=94.0, high=111.0)
    return book


def test_equity_curve_and_drawdown():
    result = sequence("WLLLW").run()
    equity = result.equity
    assert list(equity.columns) == EQUITY_COLUMNS
    assert equity["trade_number"].tolist() == [1, 2, 3, 4, 5]
    assert equity["net_r"].tolist() == [2.0, -1.0, -1.0, -1.0, 2.0]
    assert equity["cumulative_net_r"].tolist() == [2.0, 1.0, 0.0, -1.0, 1.0]
    assert equity["peak_net_r"].tolist() == [2.0, 2.0, 2.0, 2.0, 2.0]
    assert equity["drawdown_r"].tolist() == [0.0, 1.0, 2.0, 3.0, 1.0]
    assert equity["timestamp"].is_monotonic_increasing
    assert result.summary["max_drawdown_r"] == 3.0


def test_drawdown_counts_from_zero_when_the_first_trades_lose():
    equity = sequence("LLW").run().equity
    assert equity["cumulative_net_r"].tolist() == [-1.0, -2.0, 0.0]
    assert equity["peak_net_r"].tolist() == [0.0, 0.0, 0.0]  # the starting point is the peak
    assert equity["drawdown_r"].tolist() == [1.0, 2.0, 0.0]


def test_summary_statistics():
    summary = sequence("WLLLW").run().summary
    assert (summary["setups"], summary["filled"], summary["resolved"]) == (5, 5, 5)
    assert (summary["tp"], summary["sl"], summary["gap_exit"]) == (2, 3, 0)
    assert summary["win_rate"] == 0.4 and summary["loss_rate"] == 0.6
    assert summary["average_net_r"] == summary["expectancy_r"] == pytest.approx(0.2)
    assert summary["median_net_r"] == -1.0
    assert summary["profit_factor"] == pytest.approx(4.0 / 3.0)
    assert summary["total_net_r"] == summary["total_gross_r"] == 1.0
    assert summary["total_fees_r"] == 0.0
    assert (summary["average_holding_bars"], summary["median_holding_bars"]) == (2.0, 2.0)
    assert summary["median_holding_seconds"] == 600.0
    assert summary["max_concurrent_positions"] == 1


def test_ambiguous_and_open_trades_are_left_out_of_r_statistics():
    result = sequence("WALO").run()
    summary = result.summary
    assert (summary["filled"], summary["resolved"]) == (4, 2)
    assert (summary["ambiguous"], summary["end_of_data"]) == (1, 1)
    assert summary["ambiguous_by_kind"] == {"STOP_AND_TARGET": 1}
    assert summary["ambiguous_rate"] == 0.25
    assert summary["win_rate"] == 0.5  # 1 of the 2 resolved trades, not 1 of 4
    assert summary["total_net_r"] == 1.0
    assert len(result.equity) == 2
    assert len(resolved_trades(result.trades)) == 2
    # the pessimistic total takes the ambiguous trade as a full stop-out
    assert summary["pessimistic_total_net_r"] == 0.0


def test_fees_reduce_net_but_not_gross():
    book = sequence("WL")
    free = book.run(NO_FEES).summary
    paid = book.run(BacktestConfig(maker_fee_bps=2.0, taker_fee_bps=5.0)).summary
    assert paid["total_gross_r"] == free["total_gross_r"] == 1.0
    assert paid["total_fees_r"] > 0
    assert paid["total_net_r"] == pytest.approx(paid["total_gross_r"] - paid["total_fees_r"])
    assert paid["win_rate"] == free["win_rate"]  # the outcome is decided by price, not by fees


def test_breakdowns_by_direction_zone_and_target():
    book = Book(count=60)
    book.setup(known_at=2, zone="FVG", sweep=True)
    book.candle(5, low=99.5)
    book.candle(7, high=111.0)  # LONG FVG win
    book.setup(known_at=12, direction="SHORT", entry=110.0, stop=120.0, target=85.0, zone="OB",
               event="CHOCH")
    book.candle(15, high=111.0)
    book.candle(17, high=121.0)  # SHORT OB loss
    book.setup(known_at=22, target=None, zone="OB")
    book.candle(25, low=99.5)
    book.candle(27, low=94.0)  # no-target LONG: can only lose
    summary = book.run().summary
    by = summary["by"]
    assert (by["direction"]["LONG"]["resolved"], by["direction"]["SHORT"]["resolved"]) == (2, 1)
    assert (by["zone_type"]["FVG"]["tp"], by["zone_type"]["OB"]["sl"]) == (1, 2)
    assert (by["has_target"]["yes"]["resolved"], by["has_target"]["no"]["resolved"]) == (2, 1)
    assert by["has_target"]["no"]["win_rate"] == 0.0
    assert by["confirmation_event"]["CHOCH"]["total_net_r"] == -1.0
    assert by["has_sweep"]["yes"]["tp"] == 1
    assert sum(group["setups"] for group in by["direction"].values()) == summary["setups"]


def test_empty_groups_report_none_not_zero():
    summary = sequence("O").run().summary
    assert summary["resolved"] == 0
    for key in ("win_rate", "loss_rate", "expectancy_r", "median_net_r", "profit_factor"):
        assert summary[key] is None
    assert summary["total_net_r"] == 0.0 and summary["max_drawdown_r"] == 0.0
    assert equity_curve(sequence("O").run().trades).empty
    assert summarize(Book().run().trades, NO_FEES)["setups"] == 0


def test_profit_factor_is_none_without_losses():
    summary = sequence("WW").run().summary
    assert summary["profit_factor"] is None and summary["win_rate"] == 1.0

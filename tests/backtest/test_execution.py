"""Single-candle execution rules: fills, exits, ambiguity, R, fees and slippage."""

from __future__ import annotations

import pytest

from smc.backtest.execution import entry_check, resolve_exit, trade_result
from smc.backtest.models import (
    AMBIGUOUS_INTRABAR,
    ENTRY_AND_TARGET,
    FILL_THROUGH,
    FILL_TOUCH,
    GAP_EXIT,
    SL,
    STOP_AND_TARGET,
    TP,
    BacktestConfig,
    load_backtest_config,
)

NO_COSTS = BacktestConfig(maker_fee_bps=0.0, taker_fee_bps=0.0)


# --- entry ---------------------------------------------------------------------------------


def test_long_entry_touch_and_through():
    # (open, high, low) against a buy limit at 100
    assert entry_check(True, FILL_THROUGH, 105, 106, 101, 100) == (False, False, False)
    assert entry_check(True, FILL_THROUGH, 105, 106, 100, 100) == (True, False, False)  # touch only
    assert entry_check(True, FILL_THROUGH, 105, 106, 99.9, 100) == (True, True, False)
    assert entry_check(True, FILL_THROUGH, 99, 106, 98, 100) == (True, True, True)  # opens beyond
    assert entry_check(True, FILL_THROUGH, 100, 106, 99, 100) == (True, True, False)  # opens at


def test_short_entry_touch_and_through():
    assert entry_check(False, FILL_THROUGH, 105, 109, 104, 110) == (False, False, False)
    assert entry_check(False, FILL_THROUGH, 105, 110, 104, 110) == (True, False, False)
    assert entry_check(False, FILL_THROUGH, 105, 110.1, 104, 110) == (True, True, False)
    assert entry_check(False, FILL_THROUGH, 111, 112, 104, 110) == (True, True, True)


def test_touch_rule_fills_at_the_price():
    assert entry_check(True, FILL_TOUCH, 105, 106, 100, 100) == (True, True, False)
    assert entry_check(True, FILL_TOUCH, 100, 106, 100, 100) == (True, True, True)
    assert entry_check(False, FILL_TOUCH, 105, 110, 104, 110) == (True, True, False)
    assert entry_check(True, FILL_TOUCH, 105, 106, 100.1, 100) == (False, False, False)


# --- exits on a later candle ---------------------------------------------------------------


def later(long, o, h, lo, stop, target):
    return resolve_exit(long, o, h, lo, stop, target, entered_this_candle=False)


def test_long_exits_on_a_later_candle():
    # long from 100, stop 95, target 110
    assert later(True, 102, 104, 96, 95, 110) is None
    assert later(True, 102, 104, 95, 95, 110) == (SL, 95, "")  # reaching the stop exactly counts
    assert later(True, 102, 110, 96, 95, 110) == (TP, 110, "")  # reaching the target exactly
    assert later(True, 102, 111, 94, 95, 110) == (AMBIGUOUS_INTRABAR, None, STOP_AND_TARGET)


def test_short_exits_on_a_later_candle():
    # short from 110, stop 120, target 85
    assert later(False, 108, 119, 90, 120, 85) is None
    assert later(False, 108, 120, 90, 120, 85) == (SL, 120, "")
    assert later(False, 108, 119, 85, 120, 85) == (TP, 85, "")
    assert later(False, 108, 121, 84, 120, 85) == (AMBIGUOUS_INTRABAR, None, STOP_AND_TARGET)


def test_candle_opening_beyond_the_stop_exits_at_the_open():
    # the stop price was never available: the first trade of the candle was already worse
    assert later(True, 93, 111, 92, 95, 110) == (GAP_EXIT, 93, "")  # even though 110 traded later
    assert later(True, 95, 96, 94, 95, 110) == (GAP_EXIT, 95, "")  # opening exactly at the stop
    assert later(False, 123, 124, 84, 120, 85) == (GAP_EXIT, 123, "")


def test_candle_opening_beyond_the_target_is_a_target_exit_without_price_improvement():
    assert later(True, 112, 113, 94, 95, 110) == (TP, 110, "")  # the open came first: no ambiguity
    assert later(False, 80, 121, 79, 120, 85) == (TP, 85, "")


def test_no_target_means_only_the_stop_can_end_the_trade():
    assert later(True, 102, 500, 96, 95, None) is None
    assert later(True, 102, 500, 94, 95, None) == (SL, 95, "")
    assert later(True, 90, 500, 89, 95, None) == (GAP_EXIT, 90, "")


# --- exits on the fill candle --------------------------------------------------------------


def same(long, o, h, lo, stop, target, at_open=False):
    return resolve_exit(
        long, o, h, lo, stop, target, entered_this_candle=True, filled_at_open=at_open
    )


def test_entry_and_stop_on_one_candle_is_a_loss():
    # price has to trade at the entry before it can reach the stop beyond it
    assert same(True, 105, 106, 94, 95, 110) == (SL, 95, "")
    assert same(False, 105, 121, 104, 120, 85) == (SL, 120, "")


def test_entry_and_target_on_one_candle_is_ambiguous_not_a_win():
    # the target may have traded before the order was filled
    assert same(True, 105, 111, 99, 95, 110) == (AMBIGUOUS_INTRABAR, None, ENTRY_AND_TARGET)
    assert same(False, 105, 111, 84, 120, 85) == (AMBIGUOUS_INTRABAR, None, ENTRY_AND_TARGET)
    # with the stop reached as well it is still ambiguous, never a win
    assert same(True, 105, 111, 94, 95, 110) == (AMBIGUOUS_INTRABAR, None, ENTRY_AND_TARGET)


def test_entry_candle_reaching_neither_level_leaves_the_position_open():
    assert same(True, 105, 106, 99, 95, 110) is None


def test_fill_at_the_open_makes_the_rest_of_the_candle_unambiguous():
    # the candle opened beyond the entry, so the fill is the first thing that happened
    assert same(True, 99, 111, 98, 95, 110, at_open=True) == (TP, 110, "")
    assert same(True, 99, 106, 94, 95, 110, at_open=True) == (SL, 95, "")
    assert same(True, 99, 111, 94, 95, 110, at_open=True) == (
        AMBIGUOUS_INTRABAR, None, STOP_AND_TARGET,
    )
    assert same(True, 94, 96, 93, 95, 110, at_open=True) == (GAP_EXIT, 94, "")
    assert same(True, 99, 106, 98, 95, 110, at_open=True) is None


# --- R, fees, slippage ---------------------------------------------------------------------


def test_long_r_multiple():
    # entry 100, stop 90: risk 10
    _, _, gross, slippage, fees, net = trade_result(True, 100, 10, 120, TP, NO_COSTS)
    assert (gross, slippage, fees, net) == (2.0, 0.0, 0.0, 2.0)
    assert trade_result(True, 100, 10, 90, SL, NO_COSTS)[2] == -1.0
    assert trade_result(True, 100, 10, 85, GAP_EXIT, NO_COSTS)[2] == -1.5


def test_short_r_multiple():
    # entry 110, stop 120: risk 10; target 85
    assert trade_result(False, 110, 10, 85, TP, NO_COSTS)[2] == 2.5
    assert trade_result(False, 110, 10, 120, SL, NO_COSTS)[2] == -1.0
    assert trade_result(False, 110, 10, 126, GAP_EXIT, NO_COSTS)[2] == -1.6


def test_fees_use_maker_for_limit_fills_and_taker_for_stop_fills():
    config = BacktestConfig(maker_fee_bps=2.0, taker_fee_bps=5.0)
    # target: maker on 100 and maker on 120 -> (0.02 + 0.024) / 10 R
    _, _, gross, slippage, fees, net = trade_result(True, 100, 10, 120, TP, config)
    assert gross == 2.0 and slippage == 0.0
    assert fees == pytest.approx(0.0044)
    assert net == pytest.approx(2.0 - 0.0044)
    # stop: maker on 100 and taker on 90 -> (0.02 + 0.045) / 10 R
    _, _, gross, _, fees, net = trade_result(True, 100, 10, 90, SL, config)
    assert gross == -1.0 and fees == pytest.approx(0.0065) and net == pytest.approx(-1.0065)
    # gap exit is a market fill too
    assert trade_result(True, 100, 10, 85, GAP_EXIT, config)[4] == pytest.approx(
        (0.02 + 85 * 0.0005) / 10
    )
    # fees never change the gross result
    assert trade_result(True, 100, 10, 120, TP, config)[2] == 2.0


def test_slippage_always_works_against_the_trade():
    config = BacktestConfig(
        maker_fee_bps=0.0, taker_fee_bps=0.0, entry_slippage_bps=10.0, exit_slippage_bps=10.0
    )
    entry_fill, exit_fill, gross, slippage, fees, net = trade_result(True, 100, 10, 120, TP, config)
    assert entry_fill == pytest.approx(100.1) and exit_fill == pytest.approx(119.88)  # both worse
    assert gross == 2.0 and fees == 0.0
    assert slippage == pytest.approx(0.022) and net == pytest.approx(1.978)

    entry_fill, exit_fill, gross, slippage, _, net = trade_result(False, 110, 10, 85, TP, config)
    assert entry_fill == pytest.approx(109.89) and exit_fill == pytest.approx(85.085)
    assert gross == 2.5 and slippage == pytest.approx(0.0195) and net == pytest.approx(2.4805)

    # a stop-out with slippage loses more than 1R
    assert trade_result(True, 100, 10, 90, SL, config)[5] < -1.0


def test_net_is_gross_minus_slippage_minus_fees():
    config = BacktestConfig(
        maker_fee_bps=2.0, taker_fee_bps=5.0, entry_slippage_bps=3.0, exit_slippage_bps=7.0
    )
    for long, entry, risk, exit_price, outcome in (
        (True, 100, 10, 120, TP), (True, 100, 10, 90, SL), (False, 110, 10, 85, TP),
        (False, 110, 10, 120, SL), (True, 100, 10, 80, GAP_EXIT),
    ):
        result = trade_result(long, entry, risk, exit_price, outcome, config)
        _, _, gross, slippage, fees, net = result
        assert net == pytest.approx(gross - slippage - fees)
        assert slippage > 0 and fees > 0


# --- settings ------------------------------------------------------------------------------


def test_default_settings_are_explicit():
    config = BacktestConfig()
    assert config.fill_rule == FILL_THROUGH
    assert (config.maker_fee_bps, config.taker_fee_bps) == (2.0, 5.0)
    assert (config.entry_slippage_bps, config.exit_slippage_bps) == (0.0, 0.0)


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        BacktestConfig(fill_rule="MARKET")
    with pytest.raises(ValueError):
        BacktestConfig(taker_fee_bps=-1.0)
    with pytest.raises(ValueError):
        BacktestConfig(exit_slippage_bps=-0.5)


def test_settings_file_and_overrides(tmp_path):
    path = tmp_path / "backtest.yaml"
    path.write_text(
        "fill_rule: TOUCH\nfees:\n  maker_bps: 1.0\n  taker_bps: 4.0\n"
        "slippage:\n  entry_bps: 0.5\n  exit_bps: 2.0\n"
    )
    config = load_backtest_config(path)
    assert config == BacktestConfig(FILL_TOUCH, 1.0, 4.0, 0.5, 2.0)
    # explicit overrides win; None means "not given"
    overridden = load_backtest_config(path, taker_fee_bps=6.0, fill_rule=None)
    assert (overridden.taker_fee_bps, overridden.fill_rule) == (6.0, FILL_TOUCH)
    with pytest.raises(FileNotFoundError):
        load_backtest_config(tmp_path / "missing.yaml")
    assert load_backtest_config(None, maker_fee_bps=0.0).maker_fee_bps == 0.0

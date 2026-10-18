"""Single-candle execution rules. Pure functions of one candle and one order or position.

Only OHLC is available, so the order of trades inside a candle is known in exactly two respects:
the open is the candle's first trade, and price cannot reach a level without first trading at
every level between it and where it started. Nothing else is assumed. Where the order of two
events cannot be established from that, the result is AMBIGUOUS_INTRABAR, never a win.
"""

from __future__ import annotations

from smc.backtest.models import (
    AMBIGUOUS_INTRABAR,
    ENTRY_AND_TARGET,
    FILL_TOUCH,
    GAP_EXIT,
    SL,
    STOP_AND_TARGET,
    TP,
    BacktestConfig,
)


def entry_check(
    long: bool, fill_rule: str, open_: float, high: float, low: float, entry: float
) -> tuple[bool, bool, bool]:
    """Return (touched, filled, filled_at_open) for a pending limit order on one candle.

    touched         the candle traded at the entry price (LONG: low <= entry)
    filled          per the fill rule: THROUGH needs a trade strictly beyond the entry price,
                    TOUCH accepts a trade at it
    filled_at_open  the open already satisfied the fill rule, so the fill is the first thing
                    that happened in this candle
    """
    extreme, at_open = (low, open_) if long else (high, open_)
    if long:
        touched, through = extreme <= entry, extreme < entry
        open_touch, open_through = at_open <= entry, at_open < entry
    else:
        touched, through = extreme >= entry, extreme > entry
        open_touch, open_through = at_open >= entry, at_open > entry
    if fill_rule == FILL_TOUCH:
        return touched, touched, open_touch
    return touched, through, open_through


def resolve_exit(
    long: bool,
    open_: float,
    high: float,
    low: float,
    stop: float,
    target: float | None,
    *,
    entered_this_candle: bool,
    filled_at_open: bool = False,
) -> tuple[str, float | None, str] | None:
    """Decide what one candle does to an open position.

    Returns (outcome, exit price, ambiguity) or None if the position stays open. The exit price
    is None for an ambiguous outcome.

    When the whole candle lies after the fill (a later candle, or a fill at the open):
        open at or beyond the stop     -> GAP_EXIT at the open (the stop price was not available)
        open at or beyond the target   -> TP at the target (no price improvement is credited)
        stop and target both reached   -> AMBIGUOUS_INTRABAR (STOP_AND_TARGET)
        stop reached                   -> SL at the stop
        target reached                 -> TP at the target
    When the fill happened at an unknown moment inside this candle:
        target reached                 -> AMBIGUOUS_INTRABAR (ENTRY_AND_TARGET): the target may
                                          have traded before the fill
        stop reached                   -> SL at the stop: price has to pass the entry to reach
                                          the stop, so the stop came after the fill
    """
    has_target = target is not None
    if long:
        stop_reached = low <= stop
        target_reached = has_target and high >= target
        opened_beyond_stop = open_ <= stop
        opened_beyond_target = has_target and open_ >= target
    else:
        stop_reached = high >= stop
        target_reached = has_target and low <= target
        opened_beyond_stop = open_ >= stop
        opened_beyond_target = has_target and open_ <= target

    if entered_this_candle and not filled_at_open:
        if target_reached:
            return AMBIGUOUS_INTRABAR, None, ENTRY_AND_TARGET
        if stop_reached:
            return SL, stop, ""
        return None

    if opened_beyond_stop:
        return GAP_EXIT, open_, ""
    if opened_beyond_target:
        return TP, target, ""
    if stop_reached and target_reached:
        return AMBIGUOUS_INTRABAR, None, STOP_AND_TARGET
    if stop_reached:
        return SL, stop, ""
    if target_reached:
        return TP, target, ""
    return None


def entry_fill_price(long: bool, entry: float, config: BacktestConfig) -> float:
    """The limit price, made worse by the configured entry slippage. Never better than the limit."""
    slip = config.entry_slippage_bps / 10_000
    return entry * (1 + slip) if long else entry * (1 - slip)


def exit_fill_price(long: bool, exit_price: float, config: BacktestConfig) -> float:
    """The exit price made worse by the configured exit slippage."""
    slip = config.exit_slippage_bps / 10_000
    return exit_price * (1 - slip) if long else exit_price * (1 + slip)


def trade_result(
    long: bool,
    entry: float,
    risk: float,
    exit_price: float,
    outcome: str,
    config: BacktestConfig,
) -> tuple[float, float, float, float, float, float]:
    """Return (entry fill, exit fill, gross R, slippage R, fees R, net R) for a resolved trade.

    gross R     from the raw entry and exit prices, in units of the Phase 7 risk
                (LONG: (exit - entry) / risk, SHORT: (entry - exit) / risk)
    slippage R  what the configured slippage costs, in R
    fees R      entry fee (maker) plus exit fee (maker for a target, taker for a stop or gap
                exit), each charged on its fill price, in R
    net R       gross R - slippage R - fees R
    """
    entry_fill = entry_fill_price(long, entry, config)
    exit_fill = exit_fill_price(long, exit_price, config)
    sign = 1.0 if long else -1.0
    gross = sign * (exit_price - entry) / risk
    after_slippage = sign * (exit_fill - entry_fill) / risk
    slippage = gross - after_slippage
    exit_fee_bps = config.maker_fee_bps if outcome == TP else config.taker_fee_bps
    fees = (entry_fill * config.maker_fee_bps + exit_fill * exit_fee_bps) / 10_000 / risk
    return entry_fill, exit_fill, gross, slippage, fees, gross - slippage - fees

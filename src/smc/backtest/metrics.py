"""Backtest statistics and the cumulative-R equity curve.

Everything here is a description of the past under stated execution assumptions. None of it is
a forecast. Win rate is never reported alone.

Units are R: one R is the Phase 7 risk of the setup (distance from entry to stop). Each trade is
counted as one independent unit of risk; there is no account, leverage or position sizing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from smc.backtest.execution import trade_result
from smc.backtest.models import (
    AMBIGUOUS_INTRABAR,
    CANCELLED_GAP,
    DATA_GAP,
    END_OF_DATA,
    EQUITY_COLUMNS,
    EQUITY_DTYPES,
    FILLED,
    GAP_EXIT,
    LONG,
    NO_ENTRY,
    PENDING_END_OF_DATA,
    RESOLVED,
    SHORT,
    SL,
    SUPERSEDED,
    TP,
    BacktestConfig,
    empty_frame,
)


def resolved_trades(trades: pd.DataFrame) -> pd.DataFrame:
    """Trades with a definite price result (TP, SL, GAP_EXIT), in the order they ended."""
    done = trades.loc[trades["outcome"].isin(RESOLVED)]
    return done.sort_values(["exit_time", "setup_id"], kind="stable").reset_index(drop=True)


def equity_curve(trades: pd.DataFrame) -> pd.DataFrame:
    """Cumulative net R over resolved trades, ordered by exit time, with drawdown.

    drawdown_r is the distance below the highest cumulative value reached so far (never
    negative). The curve starts from zero, so an initial loss is a drawdown.
    """
    done = resolved_trades(trades)
    if done.empty:
        return empty_frame(EQUITY_DTYPES)
    net = done["net_r"].to_numpy(dtype="float64")
    cumulative = np.cumsum(net)
    peak = np.maximum(np.maximum.accumulate(cumulative), 0.0)
    return pd.DataFrame(
        {
            "trade_number": np.arange(1, len(done) + 1, dtype="int64"),
            "timestamp": done["exit_time"].to_numpy(),
            "setup_id": done["setup_id"].to_numpy(),
            "net_r": net,
            "cumulative_net_r": cumulative,
            "peak_net_r": peak,
            "drawdown_r": peak - cumulative,
        }
    )[EQUITY_COLUMNS].astype(EQUITY_DTYPES)


def _r_stats(done: pd.DataFrame) -> dict:
    """R statistics of resolved trades. Empty groups give None rather than a misleading zero."""
    count = len(done)
    if count == 0:
        return {
            "resolved": 0, "tp": 0, "sl": 0, "gap_exit": 0, "win_rate": None, "loss_rate": None,
            "average_net_r": None, "median_net_r": None, "expectancy_r": None,
            "profit_factor": None, "total_net_r": 0.0, "total_gross_r": 0.0,
            "total_fees_r": 0.0, "total_slippage_r": 0.0, "max_drawdown_r": 0.0,
        }
    net = done["net_r"].to_numpy(dtype="float64")
    wins = int((done["outcome"] == TP).sum())
    gains, losses = float(net[net > 0].sum()), float(-net[net < 0].sum())
    return {
        "resolved": count,
        "tp": wins,
        "sl": int((done["outcome"] == SL).sum()),
        "gap_exit": int((done["outcome"] == GAP_EXIT).sum()),
        "win_rate": wins / count,
        "loss_rate": (count - wins) / count,
        "average_net_r": float(net.mean()),
        "median_net_r": float(np.median(net)),
        "expectancy_r": float(net.mean()),
        "profit_factor": gains / losses if losses > 0 else None,
        "total_net_r": float(net.sum()),
        "total_gross_r": float(done["gross_r"].sum()),
        "total_fees_r": float(done["fees_r"].sum()),
        "total_slippage_r": float(done["slippage_r"].sum()),
        "max_drawdown_r": float(equity_curve(done)["drawdown_r"].max()),
    }


def summarize(trades: pd.DataFrame, config: BacktestConfig) -> dict:
    """Counts and R statistics for one trade table.

    win_rate is TP / resolved, where resolved = TP + SL + GAP_EXIT. Ambiguous, data-gap and
    still-open trades have no R and are left out of every R statistic; they are counted
    separately. `pessimistic_total_net_r` adds every ambiguous trade as a full stop-out.
    """
    outcome = trades["outcome"]

    def count(*names: str) -> int:
        return int(outcome.isin(names).sum())

    filled = trades.loc[outcome.isin(FILLED)]
    done = resolved_trades(trades)
    ambiguous = trades.loc[outcome == AMBIGUOUS_INTRABAR]
    summary: dict = {
        "setups": len(trades),
        "filled": len(filled),
        "not_filled": len(trades) - len(filled),
        "no_entry": count(NO_ENTRY),
        "superseded": count(SUPERSEDED),
        "cancelled_gap": count(CANCELLED_GAP),
        "pending_end_of_data": count(PENDING_END_OF_DATA),
        "ambiguous": len(ambiguous),
        "ambiguous_by_kind": {
            str(kind): int(n)
            for kind, n in ambiguous["ambiguity"].value_counts().sort_index().items()
        },
        "ambiguous_rate": len(ambiguous) / len(filled) if len(filled) else None,
        "data_gap": count(DATA_GAP),
        "end_of_data": count(END_OF_DATA),
        "same_candle_exits": int(trades["same_candle_exit"].sum()),
        **_r_stats(done),
    }

    holding = done["holding_bars"].astype("float64")
    seconds = done["holding_seconds"].astype("float64")
    summary["average_holding_bars"] = float(holding.mean()) if len(done) else None
    summary["median_holding_bars"] = float(holding.median()) if len(done) else None
    summary["average_holding_seconds"] = float(seconds.mean()) if len(done) else None
    summary["median_holding_seconds"] = float(seconds.median()) if len(done) else None
    concurrent = filled["concurrent_at_entry"].astype("float64")
    summary["max_concurrent_positions"] = int(concurrent.max()) + 1 if len(filled) else 0
    summary["average_concurrent_at_entry"] = float(concurrent.mean()) if len(filled) else None

    # every ambiguous trade taken as a stop-out: a lower bound, not an estimate
    worst = 0.0
    for row in ambiguous.itertuples(index=False):
        worst += trade_result(
            row.direction == LONG, row.entry_price, row.risk, row.sl_price, SL, config
        )[5]
    summary["pessimistic_total_net_r"] = summary["total_net_r"] + worst

    groups = {
        "direction": (trades["direction"], (LONG, SHORT)),
        "zone_type": (trades["zone_type"], ("FVG", "OB")),
        "confirmation_event": (trades["confirmation_event"], ("BOS", "CHOCH")),
        "has_target": (trades["target_price"].notna().map({True: "yes", False: "no"}),
                       ("yes", "no")),
        "has_sweep": (trades["has_sweep"].map({True: "yes", False: "no"}), ("yes", "no")),
    }
    summary["by"] = {}
    for name, (labels, values) in groups.items():
        summary["by"][name] = {}
        for value in values:
            part = trades.loc[(labels == value).to_numpy()]
            part_done = resolved_trades(part)
            summary["by"][name][value] = {
                "setups": len(part),
                "filled": int(part["outcome"].isin(FILLED).sum()),
                "ambiguous": int((part["outcome"] == AMBIGUOUS_INTRABAR).sum()),
                **_r_stats(part_done),
            }
    return summary

"""Backtest state machine: what happened to each Phase 7 setup after it became known.

Input: the immutable part of the Phase 7 setup rows (direction, entry, stop, target, risk, when
they became known) and the candles of the same timeframe. Phase 7's own lifecycle columns are
not used; everything after creation is recomputed here from candles.

At the close of every candle (time T = open_time + timeframe), in order:

1. Data gap. If this candle does not directly follow the previous one, every open position ends
   as DATA_GAP (its exit is unknown) and every pending order is cancelled (CANCELLED_GAP).
2. Positions opened on earlier candles are checked for an exit, in setup order.
3. Pending orders are checked for a touch and a fill, in setup order. An order filled on this
   candle is checked for an exit on the same candle.
4. Setups that became known at T are placed. If any did, the orders still pending from earlier
   anchors are cancelled first (SUPERSEDED): a new BOS / CHoCH replaces them, as in Phase 7.

A setup is never tested against the candle at whose close it became known. Each setup gives at
most one trade. Setups are evaluated independently of each other; nothing limits how many
positions are open at once.

The event log is the single source of truth. The trade table is derived from it, for the whole
history or as it was known at any earlier time.
"""

from __future__ import annotations

import heapq
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from smc.backtest.execution import entry_check, entry_fill_price, resolve_exit, trade_result
from smc.backtest.metrics import equity_curve, summarize
from smc.backtest.models import (
    AMBIGUOUS_INTRABAR,
    CANCELLED,
    CANCELLED_GAP,
    DATA_GAP,
    DEFINITION_VERSION,
    END_OF_DATA,
    ENTRY_FILL,
    ENTRY_TOUCH,
    EVENT_COLUMNS,
    EVENT_DTYPES,
    EXIT,
    LONG,
    NO_ENTRY,
    PENDING_END_OF_DATA,
    RESOLVED,
    SETUP_NO_ENTRY,
    SETUP_PENDING,
    STATIC_DTYPES,
    SUPERSEDED,
    TRADE_COLUMNS,
    TRADE_DTYPES,
    BacktestConfig,
    backtests_dir,
    empty_frame,
)
from smc.config import Settings
from smc.features.fvg import fvg_config_for
from smc.features.liquidity import liquidity_config_for
from smc.features.ob import prepare_ob_candles
from smc.features.setups import (
    DEFINITION_VERSION as SETUP_DEFINITION_VERSION,
)
from smc.features.setups import (
    ENTRY_NONE,
    detect_setups,
)
from smc.features.swings import swing_config_for
from smc.store.parquet import read_candles
from smc.timeutils import from_ms, interval_ms, to_ms

TRADES_FILE = "trades.parquet"
EVENTS_FILE = "events.parquet"
EQUITY_FILE = "equity.parquet"
SUMMARY_FILE = "summary.json"
META_KEY = b"smc"

_NAN = float("nan")


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    events: pd.DataFrame
    equity: pd.DataFrame
    summary: dict
    config: BacktestConfig
    resets: int = 0  # data gaps met while replaying


def static_from_setups(setups: pd.DataFrame) -> pd.DataFrame:
    """The immutable Phase 7 columns the backtest uses, in setup order."""
    static = setups.rename(columns={"creation_time": "setup_time"})[list(STATIC_DTYPES)]
    static = static.sort_values("setup_id", kind="stable").reset_index(drop=True)
    return static.astype(STATIC_DTYPES)


def run_backtest(
    open_ms: np.ndarray,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    setups: pd.DataFrame,
    timeframe: str,
    config: BacktestConfig | None = None,
) -> tuple[pd.DataFrame, int]:
    """Replay trusted, sorted, closed candles against Phase 7 setups.

    Returns (event log, number of data gaps). `setups` needs the Phase 7 columns setup_id,
    anchor_id, creation_time, direction, entry_model, entry_price, sl_price, target_price and
    risk (plus the descriptive ones copied into the trade table).
    """
    config = config or BacktestConfig()
    step = interval_ms(timeframe)
    static = static_from_setups(setups)
    times = open_ms.tolist()
    opens, highs, lows = open_.tolist(), high.tolist(), low.tolist()

    setup_ids = static["setup_id"].tolist()
    created = to_ms(static["setup_time"]).tolist()
    is_long = (static["direction"] == LONG).tolist()
    has_entry = (static["entry_model"] != ENTRY_NONE).tolist()
    entry = static["entry_price"].tolist()
    stop = static["sl_price"].tolist()
    risk = static["risk"].tolist()
    target = [None if np.isnan(value) else value for value in static["target_price"].tolist()]
    placed_at: dict[int, list[int]] = {}
    for row, known_at in enumerate(created):
        placed_at.setdefault(known_at, []).append(row)

    events: list[tuple] = []  # (timestamp, row, event, price, outcome, ambiguity, trade_id, ...)
    pending: list[int] = []
    touched = [False] * len(setup_ids)
    is_open = [False] * len(setup_ids)
    open_rows: set[int] = set()
    # Open positions, keyed by the price a candle must reach to matter.
    long_stops: list[tuple[float, int]] = []  # max-heap on the stop (negated)
    long_targets: list[tuple[float, int]] = []  # min-heap on the target
    short_stops: list[tuple[float, int]] = []  # min-heap on the stop
    short_targets: list[tuple[float, int]] = []  # max-heap on the target (negated)
    next_trade_id = 0
    resets = 0

    def emit(timestamp, row, kind, price=_NAN, outcome="", ambiguity="", trade_id=None,
             fill=_NAN, exit_fill=_NAN, gross=_NAN, slippage=_NAN, fees=_NAN, net=_NAN) -> None:
        events.append(
            (timestamp, row, kind, price, outcome, ambiguity, trade_id, fill, exit_fill, gross,
             slippage, fees, net)
        )

    def close_position(timestamp, row, outcome, exit_price, ambiguity) -> None:
        is_open[row] = False
        open_rows.discard(row)
        if outcome in RESOLVED:
            _, exit_fill, gross, slippage, fees, net = trade_result(
                is_long[row], entry[row], risk[row], exit_price, outcome, config
            )
            emit(timestamp, row, EXIT, exit_price, outcome, ambiguity, exit_fill=exit_fill,
                 gross=gross, slippage=slippage, fees=fees, net=net)
        else:
            emit(timestamp, row, EXIT, _NAN, outcome, ambiguity)

    for index, candle_open in enumerate(times):
        closed_at = candle_open + step
        price_open, price_high, price_low = opens[index], highs[index], lows[index]

        # 1. data gap: nothing is known about the missing stretch
        if index and candle_open - times[index - 1] != step:
            for row in sorted(open_rows):
                close_position(closed_at, row, DATA_GAP, None, "")
            for row in pending:
                emit(closed_at, row, CANCELLED, outcome=CANCELLED_GAP)
            pending = []
            long_stops, long_targets, short_stops, short_targets = [], [], [], []
            resets += 1

        # 2. positions opened on earlier candles
        reached: set[int] = set()
        while long_stops and price_low <= -long_stops[0][0]:
            reached.add(heapq.heappop(long_stops)[1])
        while long_targets and price_high >= long_targets[0][0]:
            reached.add(heapq.heappop(long_targets)[1])
        while short_stops and price_high >= short_stops[0][0]:
            reached.add(heapq.heappop(short_stops)[1])
        while short_targets and price_low <= -short_targets[0][0]:
            reached.add(heapq.heappop(short_targets)[1])
        for row in sorted(reached):
            if not is_open[row]:
                continue  # already closed through its other level
            decision = resolve_exit(
                is_long[row], price_open, price_high, price_low, stop[row], target[row],
                entered_this_candle=False,
            )
            close_position(closed_at, row, *decision)

        # 3. pending orders
        if pending:
            still_pending = []
            for row in pending:
                was_touched, filled, at_open = entry_check(
                    is_long[row], config.fill_rule, price_open, price_high, price_low, entry[row]
                )
                extreme = price_low if is_long[row] else price_high
                if was_touched and not touched[row]:
                    touched[row] = True
                    emit(closed_at, row, ENTRY_TOUCH, extreme)
                if not filled:
                    still_pending.append(row)
                    continue
                emit(closed_at, row, ENTRY_FILL, entry[row], trade_id=next_trade_id,
                     fill=entry_fill_price(is_long[row], entry[row], config))
                next_trade_id += 1
                decision = resolve_exit(
                    is_long[row], price_open, price_high, price_low, stop[row], target[row],
                    entered_this_candle=True, filled_at_open=at_open,
                )
                if decision is not None:
                    close_position(closed_at, row, *decision)
                    continue
                is_open[row] = True
                open_rows.add(row)
                if is_long[row]:
                    heapq.heappush(long_stops, (-stop[row], row))
                    if target[row] is not None:
                        heapq.heappush(long_targets, (target[row], row))
                else:
                    heapq.heappush(short_stops, (stop[row], row))
                    if target[row] is not None:
                        heapq.heappush(short_targets, (-target[row], row))
            pending = still_pending

        # 4. setups that became known at this close
        new_rows = placed_at.get(closed_at)
        if new_rows:
            for row in pending:
                emit(closed_at, row, CANCELLED, outcome=SUPERSEDED)
            pending = []
            for row in new_rows:
                if has_entry[row]:
                    emit(closed_at, row, SETUP_PENDING, entry[row])
                    pending.append(row)
                else:
                    emit(closed_at, row, SETUP_NO_ENTRY)

    return _events_frame(events, static), resets


def _events_frame(rows: list[tuple], static: pd.DataFrame) -> pd.DataFrame:
    if not rows:
        return empty_frame(EVENT_DTYPES)
    columns = list(zip(*rows, strict=True))
    position = np.asarray(columns[1], dtype="int64")
    kinds = np.asarray(columns[2], dtype=object)
    events = pd.DataFrame(
        {
            "timestamp": from_ms(columns[0]),
            "setup_id": static["setup_id"].to_numpy()[position],
            "event": pd.Series(columns[2], dtype="str"),
            "price": np.asarray(columns[3], dtype="float64"),
            "outcome": pd.Series(columns[4], dtype="str"),
            "ambiguity": pd.Series(columns[5], dtype="str"),
            "trade_id": pd.array(columns[6], dtype="Int64"),
            "entry_fill_price": np.asarray(columns[7], dtype="float64"),
            "exit_fill_price": np.asarray(columns[8], dtype="float64"),
            "gross_r": np.asarray(columns[9], dtype="float64"),
            "slippage_r": np.asarray(columns[10], dtype="float64"),
            "fees_r": np.asarray(columns[11], dtype="float64"),
            "net_r": np.asarray(columns[12], dtype="float64"),
        }
    )
    # the setup's immutable snapshot travels on its first event, so the log stands on its own
    first = np.isin(kinds, [SETUP_PENDING, SETUP_NO_ENTRY])
    snapshot = static.iloc[position].reset_index(drop=True)
    for name in STATIC_DTYPES:
        if name == "setup_id":
            continue
        events[name] = snapshot[name].astype(EVENT_DTYPES[name]).where(first)
    return events[EVENT_COLUMNS].astype(EVENT_DTYPES)


def trades_from_events(
    events: pd.DataFrame, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Build the trade table from the event log, for the whole log or as known at as_of_ms.

    One row per setup. A setup whose order or position had not ended by then is reported as
    PENDING_END_OF_DATA or END_OF_DATA, exactly as a run on only those candles would report it.
    """
    if as_of_ms is not None:
        events = events.loc[to_ms(events["timestamp"]) <= as_of_ms]
    placed = events.loc[events["event"].isin([SETUP_PENDING, SETUP_NO_ENTRY])]
    if placed.empty:
        return empty_frame(TRADE_DTYPES)
    step = interval_ms(timeframe)
    static = placed[list(STATIC_DTYPES)].astype(STATIC_DTYPES).reset_index(drop=True)
    ids = static["setup_id"]

    def first(kind: str) -> pd.DataFrame:
        return events.loc[events["event"] == kind].drop_duplicates("setup_id").set_index("setup_id")

    touches, fills = first(ENTRY_TOUCH), first(ENTRY_FILL)
    exits, cancels = first(EXIT), first(CANCELLED)

    def when(frame: pd.DataFrame) -> np.ndarray:
        """Event time per setup in epoch ms, NaN where the event has not happened."""
        stamps = pd.Series(to_ms(frame["timestamp"]), index=frame.index, dtype="float64")
        return stamps.reindex(ids).to_numpy(dtype="float64")

    filled_at, exited_at = when(fills), when(exits)
    filled, exited = ~np.isnan(filled_at), ~np.isnan(exited_at)
    cancel_outcome = cancels["outcome"].reindex(ids)
    outcome = np.where(
        exited,
        exits["outcome"].reindex(ids).fillna("").to_numpy(),
        np.where(
            filled,
            END_OF_DATA,
            np.where(
                cancel_outcome.notna().to_numpy(),
                cancel_outcome.fillna("").to_numpy(),
                np.where(
                    (static["entry_model"] == ENTRY_NONE).to_numpy(), NO_ENTRY, PENDING_END_OF_DATA
                ),
            ),
        ),
    )
    held = pd.array(exited_at, dtype="Int64") - pd.array(filled_at, dtype="Int64")

    table = static.copy()
    table["trade_id"] = fills["trade_id"].reindex(ids).to_numpy()
    table["outcome"] = outcome
    table["ambiguity"] = exits["ambiguity"].reindex(ids).fillna("").to_numpy()
    table["entry_touch_time"] = _times(when(touches))
    table["entry_fill_time"] = _times(filled_at)
    table["entry_fill_price"] = fills["entry_fill_price"].reindex(ids).to_numpy()
    table["exit_time"] = _times(exited_at)
    table["exit_price"] = exits["price"].reindex(ids).to_numpy()
    table["exit_fill_price"] = exits["exit_fill_price"].reindex(ids).to_numpy()
    table["same_candle_exit"] = exited & (exited_at == filled_at)
    for name in ("gross_r", "slippage_r", "fees_r", "net_r"):
        table[name] = exits[name].reindex(ids).to_numpy()
    table["holding_bars"] = held // step
    table["holding_seconds"] = held // 1000
    table["concurrent_at_entry"] = _concurrent(filled_at, exited_at)
    return table[TRADE_COLUMNS].astype(TRADE_DTYPES)


def _times(values) -> pd.DatetimeIndex:
    stamps = pd.to_datetime(pd.array(values, dtype="Int64"), unit="ms", utc=True)
    return pd.DatetimeIndex(stamps).as_unit("ms")


def _concurrent(filled_at: np.ndarray, exited_at: np.ndarray) -> pd.array:
    """Other positions open at the close of each trade's fill candle (empty if never filled)."""
    filled = ~np.isnan(filled_at)
    result = pd.array([pd.NA] * len(filled_at), dtype="Int64")
    if not filled.any():
        return result
    fill_times = np.sort(filled_at[filled])
    exit_times = np.sort(exited_at[~np.isnan(exited_at)])
    own_fill, own_exit = filled_at[filled], exited_at[filled]
    opened = np.searchsorted(fill_times, own_fill, side="right")
    closed = np.searchsorted(exit_times, own_fill, side="right")
    # a trade that exited on its own fill candle is in both counts; otherwise remove it once
    still_open = ~(own_exit <= own_fill)
    result[np.nonzero(filled)[0]] = opened - closed - still_open.astype("int64")
    return result


def backtest_frame(
    candles: pd.DataFrame,
    setups: pd.DataFrame,
    timeframe: str,
    config: BacktestConfig | None = None,
    *,
    as_of_ms: int | None = None,
) -> BacktestResult:
    """Backtest setups against candles of the same timeframe.

    candles: closed candles with open_time, open, high, low and close. They are reduced to the
        trusted ones with the same rules the feature engines use.
    setups: Phase 7 setup rows built from those candles.
    """
    config = config or BacktestConfig()
    open_ms, open_, high, low, _, _ = prepare_ob_candles(candles, timeframe, as_of_ms=as_of_ms)
    events, resets = run_backtest(open_ms, open_, high, low, setups, timeframe, config)
    trades = trades_from_events(events, timeframe)
    return BacktestResult(
        trades, events, equity_curve(trades), summarize(trades, config), config, resets
    )


def backtest_candles(
    candles: pd.DataFrame,
    timeframe: str,
    config: BacktestConfig | None = None,
    *,
    setup_kwargs: dict | None = None,
    as_of_ms: int | None = None,
) -> BacktestResult:
    """Build the Phase 7 setups from the candles with the locked engine, then backtest them."""
    result = detect_setups(candles, timeframe, as_of_ms=as_of_ms, **(setup_kwargs or {}))
    return backtest_frame(candles, result.setups, timeframe, config, as_of_ms=as_of_ms)


# --- storage: data/backtests/, separate from every feature store -------------------------------


def backtest_dir(root: Path, symbol: str, timeframe: str) -> Path:
    return Path(root) / f"symbol={symbol}" / f"timeframe={timeframe}"


def _write_parquet(frame: pd.DataFrame, path: Path, meta: dict) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), META_KEY: json.dumps(meta).encode()}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, path)


def read_backtest_events(root: Path, symbol: str, timeframe: str) -> pd.DataFrame:
    path = backtest_dir(root, symbol, timeframe) / EVENTS_FILE
    if not path.exists():
        return empty_frame(EVENT_DTYPES)
    return pq.read_table(path).to_pandas().astype(EVENT_DTYPES)


def read_trades(
    root: Path, symbol: str, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Read the stored trade table. With as_of_ms, rebuild it from the event log as known then."""
    if as_of_ms is not None:
        events = read_backtest_events(root, symbol, timeframe)
        return trades_from_events(events, timeframe, as_of_ms=as_of_ms)
    path = backtest_dir(root, symbol, timeframe) / TRADES_FILE
    if not path.exists():
        return empty_frame(TRADE_DTYPES)
    return pq.read_table(path).to_pandas().astype(TRADE_DTYPES)


def read_summary(root: Path, symbol: str, timeframe: str) -> dict | None:
    path = backtest_dir(root, symbol, timeframe) / SUMMARY_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def compute_backtest(
    settings: Settings,
    timeframe: str,
    config: BacktestConfig | None = None,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> BacktestResult:
    """Backtest one timeframe from the candle store, optionally limited to [start_ms, end_ms).

    The setups are rebuilt in-process by the locked Phase 7 engine from the same candles, so
    setups and candles cannot be out of step. Everything is computed from the first stored
    candle; a range then keeps the setups created inside it (with whatever happened to them up
    to end_ms) and the events inside it. Candles at or after end_ms are never loaded.
    """
    config = config or BacktestConfig()
    candles = read_candles(settings.paths.candles_dir, settings.symbol, timeframe, end_ms=end_ms)
    setups = detect_setups(
        candles,
        timeframe,
        swing_config_for(settings, timeframe),
        liquidity_config_for(settings, timeframe),
        fvg_config_for(settings),
    ).setups
    result = backtest_frame(candles, setups, timeframe, config)
    if start_ms is not None:
        keep = to_ms(result.trades["setup_time"]) > start_ms
        result.trades = result.trades.loc[keep].reset_index(drop=True)
        keep = to_ms(result.events["timestamp"]) > start_ms
        result.events = result.events.loc[keep].reset_index(drop=True)
        result.equity = equity_curve(result.trades)
        result.summary = summarize(result.trades, config)
    return result


def build_backtest(
    settings: Settings,
    timeframe: str,
    config: BacktestConfig | None = None,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    output_dir: Path | None = None,
    save: bool = True,
) -> tuple[BacktestResult, Path]:
    """Run the backtest for one timeframe and store it under data/backtests/.

    Writes trades.parquet, events.parquet, equity.parquet and summary.json. The stored files
    reflect the last run. No candle or feature store is written.
    """
    config = config or BacktestConfig()
    result = compute_backtest(settings, timeframe, config, start_ms=start_ms, end_ms=end_ms)
    directory = backtest_dir(output_dir or backtests_dir(settings), settings.symbol, timeframe)
    if save:
        meta = {
            "definition_version": DEFINITION_VERSION,
            "setup_definition_version": SETUP_DEFINITION_VERSION,
            "symbol": settings.symbol,
            "timeframe": timeframe,
            "config": asdict(config),
            "range_start_ms": start_ms,
            "range_end_ms": end_ms,
            "data_gaps": result.resets,
        }
        _write_parquet(result.trades, directory / TRADES_FILE, meta)
        _write_parquet(result.events, directory / EVENTS_FILE, meta)
        _write_parquet(result.equity, directory / EQUITY_FILE, meta)
        summary_path = directory / SUMMARY_FILE
        tmp_path = summary_path.with_name(summary_path.name + ".tmp")
        tmp_path.write_text(
            json.dumps({**meta, "summary": result.summary}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, summary_path)
    return result, directory


__all__ = [
    "AMBIGUOUS_INTRABAR",
    "BacktestResult",
    "backtest_candles",
    "backtest_frame",
    "build_backtest",
    "compute_backtest",
    "read_backtest_events",
    "read_summary",
    "read_trades",
    "run_backtest",
    "static_from_setups",
    "trades_from_events",
]

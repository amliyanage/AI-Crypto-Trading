"""Deterministic Fair Value Gap (FVG) detection and fill tracking.

Runs on one timeframe at a time and uses candle data only. It does not read swings, structure or
liquidity, and none of them reads it.

Definition
----------
For three consecutive trusted closed candles a = i-2, b = i-1, c = i:

    bullish FVG:  high[a] < low[c]     lower = high[a]   upper = low[c]
    bearish FVG:  low[a]  > high[c]    lower = high[c]   upper = low[a]

Wicks define the gap, the inequality is strict (a zero-size gap is not an FVG) and the middle
candle is not filtered. "Bullish" and "bearish" only say which way price moved; they are not a
trading bias.

    gap_size     = upper - lower
    gap_size_bps = gap_size / close[c] * 10000

An FVG smaller than `min_gap_bps` is not recorded (default 0: nothing is filtered).

Lifecycle, at the close of every candle c (time T = open_time[c] + timeframe), in order
----------------------------------------------------------------------------------------
1. Gap. If c does not open exactly one timeframe after the previous candle, every open FVG is
   INVALIDATED (reason GAP), in creation order.
2. Update the FVGs created at earlier closes, in creation order. For a bullish FVG:
       low >= upper           no interaction (touching the near edge is not an interaction)
       lower < low < upper    PARTIAL_FILL, if deeper than any earlier penetration
       low <= lower           FULL_FILL (reaching the far edge exactly is a full fill)
   A bearish FVG is the mirror image, using the candle's high. Only wicks matter for fills.
   On a full fill, filled_by_close records whether that candle also closed beyond the far edge.
3. Create. If the three candles ending at c form an FVG, it is created ACTIVE. It is never
   tested against candle c; its first possible interaction is candle c+1.

FILLED and INVALIDATED are terminal. There is no expiry by age and no price-based invalidation.

Availability (no look-ahead)
----------------------------
An FVG is known from its creation_time, the close of its third candle. Every event's timestamp
is the close of the candle that caused it. The event log is append-only, and `fvg_as_of`
rebuilds the FVG table exactly as it was known at any earlier instant.
"""

from __future__ import annotations

import heapq
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from smc.config import Settings
from smc.features.swings import SwingDiagnostics, prepare_candles, read_swings_meta, write_swings
from smc.store.parquet import read_candles
from smc.timeutils import from_ms, interval_ms, to_ms

BULLISH = "BULLISH"
BEARISH = "BEARISH"

ACTIVE = "ACTIVE"
PARTIALLY_FILLED = "PARTIALLY_FILLED"
FILLED = "FILLED"
INVALIDATED = "INVALIDATED"

CREATED = "CREATED"
PARTIAL_FILL = "PARTIAL_FILL"
FULL_FILL = "FULL_FILL"
EVENT_INVALIDATED = "INVALIDATED"

REASON_FILLED = "FILLED"
REASON_GAP = "GAP"

FVG_COLUMNS = [
    "fvg_id",
    "timestamp",
    "creation_time",
    "timeframe",
    "direction",
    "lower_price",
    "upper_price",
    "gap_size",
    "gap_size_bps",
    "source_candle_1_time",
    "source_candle_2_time",
    "source_candle_3_time",
    "status",
    "first_touch_time",
    "bars_to_first_touch",
    "full_fill_time",
    "bars_to_full_fill",
    "filled_by_close",
    "max_penetration",
    "fill_percentage",
    "end_time",
    "end_reason",
]

EVENT_COLUMNS = [
    "timestamp",
    "fvg_id",
    "timeframe",
    "direction",
    "event",
    "extreme_price",
    "max_penetration",
    "fill_percentage",
]

# Bump when the rules above change, so files stored under older rules are detectable.
DEFINITION_VERSION = 1

FVG_FILE = "fvg.parquet"
EVENTS_FILE = "events.parquet"

_STATUS_AFTER = {
    CREATED: ACTIVE,
    PARTIAL_FILL: PARTIALLY_FILLED,
    FULL_FILL: FILLED,
    EVENT_INVALIDATED: INVALIDATED,
}


@dataclass(frozen=True)
class FvgConfig:
    """min_gap_bps: smallest gap to record, in basis points of the third candle's close."""

    min_gap_bps: float = 0.0

    def __post_init__(self) -> None:
        if not (self.min_gap_bps >= 0 and np.isfinite(self.min_gap_bps)):
            raise ValueError("min_gap_bps must be a finite number >= 0")


@dataclass
class FvgDiagnostics:
    candles_used: int = 0
    invalid_close: int = 0  # rows dropped for a non-finite or conflicting close
    resets: int = 0  # times all open FVGs were invalidated because of missing candles
    candle_checks: SwingDiagnostics = field(default_factory=SwingDiagnostics)


@dataclass
class FvgResult:
    fvg: pd.DataFrame
    events: pd.DataFrame
    diagnostics: FvgDiagnostics


def _nullable_times(values) -> pd.DatetimeIndex:
    """Epoch ms (None / NA for "not yet") -> UTC datetimes with NaT."""
    stamps = pd.to_datetime(pd.array(values, dtype="Int64"), unit="ms", utc=True)
    return pd.DatetimeIndex(stamps).as_unit("ms")


def empty_fvg() -> pd.DataFrame:
    data: dict[str, object] = {"fvg_id": np.array([], dtype="int64")}
    for name in (
        "timestamp",
        "creation_time",
        "source_candle_1_time",
        "source_candle_2_time",
        "source_candle_3_time",
        "first_touch_time",
        "full_fill_time",
        "end_time",
    ):
        data[name] = from_ms([])
    for name in ("timeframe", "direction", "status", "end_reason"):
        data[name] = pd.Series([], dtype="str")
    for name in (
        "lower_price",
        "upper_price",
        "gap_size",
        "gap_size_bps",
        "max_penetration",
        "fill_percentage",
    ):
        data[name] = np.array([], dtype="float64")
    for name in ("bars_to_first_touch", "bars_to_full_fill"):
        data[name] = pd.array([], dtype="Int64")
    data["filled_by_close"] = np.array([], dtype=bool)
    return pd.DataFrame(data)[FVG_COLUMNS]


def empty_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": from_ms([]),
            "fvg_id": np.array([], dtype="int64"),
            "timeframe": pd.Series([], dtype="str"),
            "direction": pd.Series([], dtype="str"),
            "event": pd.Series([], dtype="str"),
            "extreme_price": np.array([], dtype="float64"),
            "max_penetration": np.array([], dtype="float64"),
            "fill_percentage": np.array([], dtype="float64"),
        }
    )[EVENT_COLUMNS]


def _fvg_frame(
    timeframe: str,
    *,
    creation_ms,
    direction,
    lower,
    upper,
    gap_bps,
    status,
    first_touch_ms,
    full_fill_ms,
    filled_by_close,
    max_penetration,
    fill_percentage,
    end_ms,
    end_reason,
) -> pd.DataFrame:
    """Assemble the FVG table. first_touch_ms / full_fill_ms / end_ms may hold None."""
    if len(creation_ms) == 0:
        return empty_fvg()
    step = interval_ms(timeframe)
    creation = np.asarray(creation_ms, dtype="int64")
    lower = np.asarray(lower, dtype="float64")
    upper = np.asarray(upper, dtype="float64")
    first_touch = pd.array(first_touch_ms, dtype="Int64")
    full_fill = pd.array(full_fill_ms, dtype="Int64")
    created = from_ms(creation)
    return pd.DataFrame(
        {
            "fvg_id": np.arange(len(creation), dtype="int64"),
            "timestamp": created,
            "creation_time": created,
            "timeframe": timeframe,
            "direction": pd.Series(list(direction), dtype="str"),
            "lower_price": lower,
            "upper_price": upper,
            "gap_size": upper - lower,
            "gap_size_bps": np.asarray(gap_bps, dtype="float64"),
            "source_candle_1_time": from_ms(creation - 3 * step),
            "source_candle_2_time": from_ms(creation - 2 * step),
            "source_candle_3_time": from_ms(creation - step),
            "status": pd.Series(list(status), dtype="str"),
            "first_touch_time": _nullable_times(first_touch),
            "bars_to_first_touch": (first_touch - creation) // step,
            "full_fill_time": _nullable_times(full_fill),
            "bars_to_full_fill": (full_fill - creation) // step,
            "filled_by_close": np.asarray(filled_by_close, dtype=bool),
            "max_penetration": np.asarray(max_penetration, dtype="float64"),
            "fill_percentage": np.asarray(fill_percentage, dtype="float64"),
            "end_time": _nullable_times(pd.array(end_ms, dtype="Int64")),
            "end_reason": pd.Series(list(end_reason), dtype="str"),
        }
    )[FVG_COLUMNS]


def run_fvg(
    open_ms: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    timeframe: str,
    config: FvgConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Apply the FVG rules to sorted, unique, trusted, closed candles.

    Returns (fvg table, event log, number of gap resets).
    """
    config = config or FvgConfig()
    step = interval_ms(timeframe)
    opens, highs, lows, closes = open_ms.tolist(), high.tolist(), low.tolist(), close.tolist()

    # per-FVG state, indexed by fvg_id
    direction: list[str] = []
    lower: list[float] = []
    upper: list[float] = []
    gap_bps: list[float] = []
    creation: list[int] = []
    status: list[str] = []
    first_touch: list[int | None] = []
    full_fill: list[int | None] = []
    by_close: list[bool] = []
    penetration: list[float] = []
    percentage: list[float] = []
    end: list[int | None] = []
    end_reason: list[str] = []
    events: list[tuple] = []

    # Open FVGs, keyed by the price a candle must trade beyond to change them: the near edge
    # while untouched, then the deepest price reached so far.
    bullish_open: list[tuple[float, int]] = []  # max-heap on the trigger price (stored negated)
    bearish_open: list[tuple[float, int]] = []  # min-heap on the trigger price
    resets = 0
    run = 0  # consecutive candles ending at the current one

    for index, candle_open in enumerate(opens):
        candle_high, candle_low, candle_close = highs[index], lows[index], closes[index]
        closed_at = candle_open + step

        # 1. gap: no open FVG survives missing data
        if index and candle_open - opens[index - 1] != step:
            for fvg_id in sorted(item[1] for item in bullish_open + bearish_open):
                status[fvg_id], end[fvg_id], end_reason[fvg_id] = INVALIDATED, closed_at, REASON_GAP
                events.append(
                    (
                        closed_at,
                        fvg_id,
                        EVENT_INVALIDATED,
                        float("nan"),
                        penetration[fvg_id],
                        percentage[fvg_id],
                    )
                )
            bullish_open, bearish_open = [], []
            resets += 1
            run = 0
        run += 1

        # 2. update existing FVGs that this candle trades deeper into, in creation order
        touched = []
        while bullish_open and candle_low < -bullish_open[0][0]:
            touched.append(heapq.heappop(bullish_open)[1])
        while bearish_open and candle_high > bearish_open[0][0]:
            touched.append(heapq.heappop(bearish_open)[1])
        for fvg_id in sorted(touched):
            bullish = direction[fvg_id] == BULLISH
            extreme = candle_low if bullish else candle_high
            if first_touch[fvg_id] is None:
                first_touch[fvg_id] = closed_at
            if candle_low <= lower[fvg_id] if bullish else candle_high >= upper[fvg_id]:
                far_edge = lower[fvg_id] if bullish else upper[fvg_id]
                status[fvg_id], end[fvg_id], end_reason[fvg_id] = FILLED, closed_at, REASON_FILLED
                full_fill[fvg_id] = closed_at
                by_close[fvg_id] = candle_close < far_edge if bullish else candle_close > far_edge
                penetration[fvg_id] = upper[fvg_id] - lower[fvg_id]
                percentage[fvg_id] = 100.0
                events.append((closed_at, fvg_id, FULL_FILL, extreme, penetration[fvg_id], 100.0))
                continue
            depth = upper[fvg_id] - candle_low if bullish else candle_high - lower[fvg_id]
            status[fvg_id] = PARTIALLY_FILLED
            penetration[fvg_id] = depth
            percentage[fvg_id] = depth / (upper[fvg_id] - lower[fvg_id]) * 100.0
            events.append(
                (closed_at, fvg_id, PARTIAL_FILL, extreme, depth, percentage[fvg_id])
            )
            if bullish:
                heapq.heappush(bullish_open, (-candle_low, fvg_id))
            else:
                heapq.heappush(bearish_open, (candle_high, fvg_id))

        # 3. create: the three candles ending here, if they are consecutive
        if run < 3:
            continue
        first_high, first_low = highs[index - 2], lows[index - 2]
        if first_high < candle_low:
            new_direction, new_lower, new_upper = BULLISH, first_high, candle_low
        elif first_low > candle_high:
            new_direction, new_lower, new_upper = BEARISH, candle_high, first_low
        else:
            continue
        size_bps = (new_upper - new_lower) / candle_close * 10_000
        if size_bps < config.min_gap_bps:
            continue
        fvg_id = len(creation)
        direction.append(new_direction)
        lower.append(new_lower)
        upper.append(new_upper)
        gap_bps.append(size_bps)
        creation.append(closed_at)
        status.append(ACTIVE)
        first_touch.append(None)
        full_fill.append(None)
        by_close.append(False)
        penetration.append(0.0)
        percentage.append(0.0)
        end.append(None)
        end_reason.append("")
        events.append((closed_at, fvg_id, CREATED, float("nan"), 0.0, 0.0))
        if new_direction == BULLISH:
            heapq.heappush(bullish_open, (-new_upper, fvg_id))
        else:
            heapq.heappush(bearish_open, (new_lower, fvg_id))

    table = _fvg_frame(
        timeframe,
        creation_ms=creation,
        direction=direction,
        lower=lower,
        upper=upper,
        gap_bps=gap_bps,
        status=status,
        first_touch_ms=first_touch,
        full_fill_ms=full_fill,
        filled_by_close=by_close,
        max_penetration=penetration,
        fill_percentage=percentage,
        end_ms=end,
        end_reason=end_reason,
    )
    return table, _events_frame(events, direction, timeframe), resets


def _events_frame(rows: list[tuple], direction: list[str], timeframe: str) -> pd.DataFrame:
    if not rows:
        return empty_events()
    columns = list(zip(*rows, strict=True))
    return pd.DataFrame(
        {
            "timestamp": from_ms(columns[0]),
            "fvg_id": np.asarray(columns[1], dtype="int64"),
            "timeframe": timeframe,
            "direction": pd.Series([direction[fvg_id] for fvg_id in columns[1]], dtype="str"),
            "event": pd.Series(columns[2], dtype="str"),
            "extreme_price": np.asarray(columns[3], dtype="float64"),
            "max_penetration": np.asarray(columns[4], dtype="float64"),
            "fill_percentage": np.asarray(columns[5], dtype="float64"),
        }
    )[EVENT_COLUMNS]


def fvg_as_of(fvg: pd.DataFrame, events: pd.DataFrame, as_of_ms: int) -> pd.DataFrame:
    """The FVG table exactly as it was known at `as_of_ms`, rebuilt from the event log.

    FVGs created later are removed, and every lifecycle field is derived only from events with
    timestamp <= as_of_ms. `fvg` and `events` must come from the same run.
    """
    known = fvg.loc[to_ms(fvg["creation_time"]) <= as_of_ms].reset_index(drop=True)
    if known.empty:
        return empty_fvg()
    timeframe = known["timeframe"].iloc[0]
    past = events.loc[to_ms(events["timestamp"]) <= as_of_ms]
    stamps = pd.Series(to_ms(past["timestamp"]), index=past["fvg_id"].to_numpy())
    kinds = pd.Series(past["event"].to_numpy(), index=past["fvg_id"].to_numpy())
    ids = known["fvg_id"]

    last = past.groupby("fvg_id", sort=False).tail(1).set_index("fvg_id").reindex(ids)
    fills = kinds.isin([PARTIAL_FILL, FULL_FILL])
    first_touch = stamps[fills].groupby(level=0).min().reindex(ids)
    full_fill = stamps[kinds == FULL_FILL].groupby(level=0).min().reindex(ids)
    ended = stamps[kinds.isin([FULL_FILL, EVENT_INVALIDATED])].groupby(level=0).min().reindex(ids)
    last_event = last["event"].to_numpy()
    filled = last_event == FULL_FILL

    return _fvg_frame(
        timeframe,
        creation_ms=to_ms(known["creation_time"]),
        direction=known["direction"],
        lower=known["lower_price"],
        upper=known["upper_price"],
        gap_bps=known["gap_size_bps"],
        status=[_STATUS_AFTER[kind] for kind in last_event],
        first_touch_ms=first_touch.to_numpy(),
        full_fill_ms=full_fill.to_numpy(),
        filled_by_close=known["filled_by_close"].to_numpy() & filled,
        max_penetration=last["max_penetration"].to_numpy(),
        fill_percentage=last["fill_percentage"].to_numpy(),
        end_ms=ended.to_numpy(),
        end_reason=np.where(
            filled, REASON_FILLED, np.where(last_event == EVENT_INVALIDATED, REASON_GAP, "")
        ),
    ).assign(fvg_id=ids.to_numpy())


def _drop_untrusted_closes(candles: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove rows whose close is non-finite or whose timestamp has conflicting closes."""
    close = candles["close"].to_numpy(dtype="float64")
    open_ms = to_ms(candles["open_time"])
    distinct = pd.DataFrame({"open_ms": open_ms, "close": close}).drop_duplicates()
    conflicting = distinct.loc[distinct["open_ms"].duplicated(keep=False), "open_ms"].unique()
    bad = ~np.isfinite(close) | np.isin(open_ms, conflicting)
    return candles.loc[~bad], int(bad.sum())


def detect_fvg(
    candles: pd.DataFrame,
    timeframe: str,
    config: FvgConfig | None = None,
    *,
    as_of_ms: int | None = None,
) -> FvgResult:
    """Detect FVGs and track their fills on one timeframe.

    candles: closed candles of `timeframe` with open_time, high, low and close.
    as_of_ms: optional "now". Candles not closed by then are ignored.

    A candle is untrusted, and treated as missing, when it is off the timeframe grid, still open,
    incomplete (base_count below the full count), has a non-finite price, or appears more than
    once with different values. These are the same rules the other feature engines use.
    """
    trusted, invalid_close = _drop_untrusted_closes(candles)
    open_ms, high, low, checks = prepare_candles(trusted, timeframe, as_of_ms=as_of_ms)
    closes = pd.Series(
        trusted["close"].to_numpy(dtype="float64"), index=to_ms(trusted["open_time"])
    )
    closes = closes[~closes.index.duplicated()]
    close = closes.reindex(open_ms).to_numpy()

    fvg, events, resets = run_fvg(open_ms, high, low, close, timeframe, config)
    diagnostics = FvgDiagnostics(
        candles_used=len(open_ms), invalid_close=invalid_close, resets=resets, candle_checks=checks
    )
    return FvgResult(fvg, events, diagnostics)


def count_fvg(fvg: pd.DataFrame) -> dict[str, float]:
    """Feature-distribution diagnostics for one FVG table. Not a measure of profitability."""

    def median(values: pd.Series) -> float | None:
        values = values.dropna()
        return float(values.median()) if len(values) else None

    touched = fvg["first_touch_time"].notna()
    counts: dict[str, float] = {"fvg": len(fvg)}
    for name in (BULLISH, BEARISH):
        counts[name] = int((fvg["direction"] == name).sum())
    for name in (ACTIVE, PARTIALLY_FILLED, FILLED, INVALIDATED):
        counts[name] = int((fvg["status"] == name).sum())
    counts["untouched"] = int((~touched).sum())
    counts["median_gap_size"] = median(fvg["gap_size"])
    counts["median_gap_size_bps"] = median(fvg["gap_size_bps"])
    counts["median_bars_to_first_touch"] = median(fvg["bars_to_first_touch"].astype("float64"))
    counts["median_bars_to_full_fill"] = median(fvg["bars_to_full_fill"].astype("float64"))
    counts["next_candle_interaction_rate"] = (
        float((fvg["bars_to_first_touch"] == 1).sum() / len(fvg)) if len(fvg) else None
    )
    return counts


# --- storage: data/features/fvg/, separate from every other store ------------------------------


def fvg_dir(features_dir: Path, symbol: str, timeframe: str) -> Path:
    return Path(features_dir) / "fvg" / f"symbol={symbol}" / f"timeframe={timeframe}"


def read_fvg_meta(features_dir: Path, symbol: str, timeframe: str) -> dict | None:
    return read_swings_meta(fvg_dir(features_dir, symbol, timeframe) / FVG_FILE)


def read_fvg_events(
    features_dir: Path, symbol: str, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Read the stored event log. With as_of_ms, return only events known at that instant."""
    path = fvg_dir(features_dir, symbol, timeframe) / EVENTS_FILE
    if not path.exists():
        return empty_events()
    events = pq.read_table(path).to_pandas()
    if as_of_ms is not None:
        events = events.loc[to_ms(events["timestamp"]) <= as_of_ms].reset_index(drop=True)
    return events


def read_fvg(
    features_dir: Path, symbol: str, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Read the stored FVG table. With as_of_ms, rebuild it as it was known at that instant."""
    path = fvg_dir(features_dir, symbol, timeframe) / FVG_FILE
    if not path.exists():
        return empty_fvg()
    fvg = pq.read_table(path).to_pandas()
    if as_of_ms is None:
        return fvg
    return fvg_as_of(fvg, read_fvg_events(features_dir, symbol, timeframe), as_of_ms)


def fvg_config_for(settings: Settings) -> FvgConfig:
    return FvgConfig(min_gap_bps=settings.features.fvg.min_gap_bps)


def compute_fvg(
    settings: Settings,
    timeframe: str,
    config: FvgConfig | None = None,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> FvgResult:
    """Detect FVGs from the candle store, optionally limited to [start_ms, end_ms).

    An FVG can stay open for a long time, so the engine always runs from the first stored candle;
    the output is then cut to the range (FVGs by their third candle's open time, events by their
    candle's open time). A ranged run therefore equals the full run cut to the same range, and
    its event log can contain fills of FVGs created before the range. Candles at or after end_ms
    are never loaded.
    """
    config = config or fvg_config_for(settings)
    candles = read_candles(settings.paths.candles_dir, settings.symbol, timeframe, end_ms=end_ms)
    result = detect_fvg(candles, timeframe, config)
    if start_ms is not None:
        keep = to_ms(result.fvg["creation_time"]) > start_ms
        result.fvg = result.fvg.loc[keep].reset_index(drop=True)
        keep = to_ms(result.events["timestamp"]) > start_ms
        result.events = result.events.loc[keep].reset_index(drop=True)
    return result


def build_fvg(
    settings: Settings,
    timeframe: str,
    config: FvgConfig | None = None,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    save: bool = True,
) -> tuple[FvgResult, Path]:
    """Compute FVGs for one timeframe and store them under data/features/fvg/.

    Writes fvg.parquet and events.parquet. The stored files reflect the last run. No other store
    is written.
    """
    config = config or fvg_config_for(settings)
    result = compute_fvg(settings, timeframe, config, start_ms=start_ms, end_ms=end_ms)
    directory = fvg_dir(settings.paths.features_dir, settings.symbol, timeframe)
    if save:
        meta = {
            "definition_version": DEFINITION_VERSION,
            "symbol": settings.symbol,
            "timeframe": timeframe,
            **asdict(config),
            "range_start_ms": start_ms,
            "range_end_ms": end_ms,
            "counts": count_fvg(result.fvg),
            "events": len(result.events),
            "diagnostics": asdict(result.diagnostics),
        }
        write_swings(result.fvg, directory / FVG_FILE, meta)
        write_swings(result.events, directory / EVENTS_FILE, meta)
    return result, directory

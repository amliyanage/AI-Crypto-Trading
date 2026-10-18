"""Deterministic Order Block (OB) detection and mitigation tracking.

Runs on one timeframe at a time and uses candle data only. It imports nothing from the swing,
structure, liquidity or FVG engines, and none of them reads it.

Definition
----------
Every trusted closed candle is DOWN (close < open), UP (close > open) or FLAT (close == open).

    bullish OB:  source s is a DOWN candle; trigger t > s is the first candle with
                 close[t] > high[s], and no candle in s+1 .. t is a DOWN candle
    bearish OB:  source s is an UP candle; trigger t > s is the first candle with
                 close[t] < low[s], and no candle in s+1 .. t is an UP candle

The comparison is strict and uses the close: equality and wicks do not trigger. The engine keeps
one candidate per direction, the most recent DOWN candle and the most recent UP candle. A newer
opposing candle replaces the candidate, a candidate is used up when it triggers, and a candidate
never expires. The zone is the whole source candle:

    lower = low[s]      upper = high[s]

Lifecycle, at the close of every candle c (time T = open_time[c] + timeframe), in order
----------------------------------------------------------------------------------------
1. Gap. If c does not open exactly one timeframe after the previous candle, every open OB is
   INVALIDATED (reason GAP), in creation order, and both candidates are cleared.
2. Update the OBs created at earlier closes, in creation order. For a bullish OB:
       low >= upper           no interaction (touching the near edge is not an interaction)
       lower < low < upper    MITIGATED; a MITIGATION event if deeper than ever before
       low <= lower           100% penetration, still MITIGATED (not terminal)
       close < lower          INVALIDATED (reason CLOSED_THROUGH); a close exactly at the far
                              edge does not invalidate
   A bearish OB is the mirror image, using the candle's high and close > upper.
3. Trigger. If c is not DOWN, test the bullish candidate; if c is not UP, test the bearish one.
4. Candidates. A DOWN candle becomes the bullish candidate; an UP candle the bearish candidate.
5. Create the OB for a trigger found in step 3. It is never tested against candle c; its first
   possible interaction is candle c+1.

INVALIDATED is terminal. There is no expiry by age and no filter of any kind.

Availability (no look-ahead)
----------------------------
An OB is known from its creation_time, the close of its trigger candle. Every event's timestamp
is the close of the candle that caused it. The event log is append-only, and `ob_as_of` rebuilds
the OB table exactly as it was known at any earlier instant.
"""

from __future__ import annotations

import heapq
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from smc.config import Settings
from smc.store.parquet import read_candles
from smc.timeutils import MINUTE_MS, from_ms, interval_ms, to_ms

BULLISH = "BULLISH"
BEARISH = "BEARISH"

ACTIVE = "ACTIVE"
MITIGATED = "MITIGATED"
INVALIDATED = "INVALIDATED"

CREATED = "CREATED"
MITIGATION = "MITIGATION"
EVENT_INVALIDATED = "INVALIDATED"

REASON_CLOSED_THROUGH = "CLOSED_THROUGH"
REASON_GAP = "GAP"

OB_COLUMNS = [
    "ob_id",
    "timestamp",
    "creation_time",
    "timeframe",
    "direction",
    "source_candle_time",
    "trigger_candle_time",
    "lower_price",
    "upper_price",
    "zone_size",
    "zone_size_bps",
    "source_open",
    "source_close",
    "source_run_length",
    "bars_to_trigger",
    "displacement",
    "displacement_bps",
    "status",
    "first_touch_time",
    "bars_to_first_touch",
    "full_penetration_time",
    "max_penetration",
    "penetration_percentage",
    "end_time",
    "end_reason",
    "bars_to_end",
]

EVENT_COLUMNS = [
    "timestamp",
    "ob_id",
    "timeframe",
    "direction",
    "event",
    "extreme_price",
    "close_price",
    "max_penetration",
    "penetration_percentage",
    "end_reason",
]

# Bump when the rules above change, so files stored under older rules are detectable.
DEFINITION_VERSION = 1

OB_FILE = "ob.parquet"
EVENTS_FILE = "events.parquet"
META_KEY = b"smc"

_STATUS_AFTER = {CREATED: ACTIVE, MITIGATION: MITIGATED, EVENT_INVALIDATED: INVALIDATED}
_NAN = float("nan")


@dataclass
class ObDiagnostics:
    """What happened to the input candles. Removed rows behave like missing candles."""

    candles_in: int = 0
    candles_used: int = 0
    off_grid: int = 0  # open time not on the timeframe grid
    not_closed: int = 0  # candle still open at as_of
    incomplete: int = 0  # derived candle built from fewer 1m candles than it should have
    invalid: int = 0  # non-finite open, high, low or close
    duplicates_collapsed: int = 0  # identical repeated rows, reduced to one
    conflicting_duplicates: int = 0  # same timestamp, different values: all removed
    resets: int = 0  # times open OBs and candidates were cleared because of missing candles


@dataclass
class ObResult:
    ob: pd.DataFrame
    events: pd.DataFrame
    diagnostics: ObDiagnostics = field(default_factory=ObDiagnostics)


def _nullable_times(values) -> pd.DatetimeIndex:
    """Epoch ms (None / NA for "not yet") -> UTC datetimes with NaT."""
    stamps = pd.to_datetime(pd.array(values, dtype="Int64"), unit="ms", utc=True)
    return pd.DatetimeIndex(stamps).as_unit("ms")


def empty_ob() -> pd.DataFrame:
    data: dict[str, object] = {"ob_id": np.array([], dtype="int64")}
    for name in (
        "timestamp",
        "creation_time",
        "source_candle_time",
        "trigger_candle_time",
        "first_touch_time",
        "full_penetration_time",
        "end_time",
    ):
        data[name] = from_ms([])
    for name in ("timeframe", "direction", "status", "end_reason"):
        data[name] = pd.Series([], dtype="str")
    for name in (
        "lower_price",
        "upper_price",
        "zone_size",
        "zone_size_bps",
        "source_open",
        "source_close",
        "displacement",
        "displacement_bps",
        "max_penetration",
        "penetration_percentage",
    ):
        data[name] = np.array([], dtype="float64")
    for name in ("source_run_length", "bars_to_trigger"):
        data[name] = np.array([], dtype="int64")
    for name in ("bars_to_first_touch", "bars_to_end"):
        data[name] = pd.array([], dtype="Int64")
    return pd.DataFrame(data)[OB_COLUMNS]


def empty_events() -> pd.DataFrame:
    data: dict[str, object] = {
        "timestamp": from_ms([]),
        "ob_id": np.array([], dtype="int64"),
    }
    for name in ("timeframe", "direction", "event", "end_reason"):
        data[name] = pd.Series([], dtype="str")
    for name in ("extreme_price", "close_price", "max_penetration", "penetration_percentage"):
        data[name] = np.array([], dtype="float64")
    return pd.DataFrame(data)[EVENT_COLUMNS]


def prepare_ob_candles(
    candles: pd.DataFrame, timeframe: str, *, as_of_ms: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, ObDiagnostics]:
    """Reduce candles to trusted, sorted (open_ms, open, high, low, close) arrays.

    A candle is untrusted, and therefore missing, when it is off the timeframe grid, still open
    at as_of_ms, an incomplete derived candle, has a non-finite price, or shares its timestamp
    with a row holding different values. These are the rules the other feature engines apply.
    """
    step = interval_ms(timeframe)
    diag = ObDiagnostics(candles_in=len(candles))
    open_ms = to_ms(candles["open_time"])
    prices = {
        name: candles[name].to_numpy(dtype="float64") for name in ("open", "high", "low", "close")
    }
    keep = np.ones(len(candles), dtype=bool)

    off_grid = open_ms % step != 0
    diag.off_grid = int(off_grid.sum())
    keep &= ~off_grid

    if as_of_ms is not None:
        not_closed = keep & (open_ms + step > as_of_ms)
        diag.not_closed = int(not_closed.sum())
        keep &= ~not_closed

    if "base_count" in candles.columns:
        incomplete = keep & (candles["base_count"].to_numpy() < step // MINUTE_MS)
        diag.incomplete = int(incomplete.sum())
        keep &= ~incomplete

    finite = np.ones(len(candles), dtype=bool)
    for values in prices.values():
        finite &= np.isfinite(values)
    invalid = keep & ~finite
    diag.invalid = int(invalid.sum())
    keep &= ~invalid

    frame = pd.DataFrame({"open_ms": open_ms[keep], **{k: v[keep] for k, v in prices.items()}})
    before = len(frame)
    frame = frame.drop_duplicates()
    diag.duplicates_collapsed = before - len(frame)
    conflicting = frame["open_ms"].duplicated(keep=False)
    diag.conflicting_duplicates = int(conflicting.sum())
    frame = frame.loc[~conflicting].sort_values("open_ms", kind="stable")
    diag.candles_used = len(frame)
    return (
        frame["open_ms"].to_numpy(dtype="int64"),
        frame["open"].to_numpy(),
        frame["high"].to_numpy(),
        frame["low"].to_numpy(),
        frame["close"].to_numpy(),
        diag,
    )


def _ob_frame(
    timeframe: str,
    *,
    creation_ms,
    direction,
    source_ms,
    lower,
    upper,
    zone_bps,
    source_open,
    source_close,
    run_length,
    displacement,
    displacement_bps,
    status,
    first_touch_ms,
    full_penetration_ms,
    max_penetration,
    penetration_percentage,
    end_ms,
    end_reason,
) -> pd.DataFrame:
    """Assemble the OB table. first_touch_ms / full_penetration_ms / end_ms may hold None."""
    if len(creation_ms) == 0:
        return empty_ob()
    step = interval_ms(timeframe)
    creation = np.asarray(creation_ms, dtype="int64")
    source = np.asarray(source_ms, dtype="int64")
    lower = np.asarray(lower, dtype="float64")
    upper = np.asarray(upper, dtype="float64")
    first_touch = pd.array(first_touch_ms, dtype="Int64")
    end = pd.array(end_ms, dtype="Int64")
    created = from_ms(creation)
    return pd.DataFrame(
        {
            "ob_id": np.arange(len(creation), dtype="int64"),
            "timestamp": created,
            "creation_time": created,
            "timeframe": timeframe,
            "direction": pd.Series(list(direction), dtype="str"),
            "source_candle_time": from_ms(source),
            "trigger_candle_time": from_ms(creation - step),
            "lower_price": lower,
            "upper_price": upper,
            "zone_size": upper - lower,
            "zone_size_bps": np.asarray(zone_bps, dtype="float64"),
            "source_open": np.asarray(source_open, dtype="float64"),
            "source_close": np.asarray(source_close, dtype="float64"),
            "source_run_length": np.asarray(run_length, dtype="int64"),
            "bars_to_trigger": (creation - step - source) // step,
            "displacement": np.asarray(displacement, dtype="float64"),
            "displacement_bps": np.asarray(displacement_bps, dtype="float64"),
            "status": pd.Series(list(status), dtype="str"),
            "first_touch_time": _nullable_times(first_touch),
            "bars_to_first_touch": (first_touch - creation) // step,
            "full_penetration_time": _nullable_times(pd.array(full_penetration_ms, dtype="Int64")),
            "max_penetration": np.asarray(max_penetration, dtype="float64"),
            "penetration_percentage": np.asarray(penetration_percentage, dtype="float64"),
            "end_time": _nullable_times(end),
            "end_reason": pd.Series(list(end_reason), dtype="str"),
            "bars_to_end": (end - creation) // step,
        }
    )[OB_COLUMNS]


def run_ob(
    open_ms: np.ndarray,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    timeframe: str,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Apply the OB rules to sorted, unique, trusted, closed candles.

    Returns (OB table, event log, number of gap resets).
    """
    step = interval_ms(timeframe)
    times = open_ms.tolist()
    opens, highs, lows, closes = open_.tolist(), high.tolist(), low.tolist(), close.tolist()

    # per-OB state, indexed by ob_id
    direction: list[str] = []
    source_ms: list[int] = []
    lower: list[float] = []
    upper: list[float] = []
    zone_bps: list[float] = []
    source_open: list[float] = []
    source_close: list[float] = []
    run_length: list[int] = []
    displacement: list[float] = []
    displacement_bps: list[float] = []
    creation: list[int] = []
    status: list[str] = []
    first_touch: list[int | None] = []
    full_penetration: list[int | None] = []
    penetration: list[float] = []
    percentage: list[float] = []
    end: list[int | None] = []
    end_reason: list[str] = []
    events: list[tuple] = []

    # Open OBs. `deepen_*` is keyed by the price a wick must trade beyond to go deeper (the near
    # edge while untouched, then the deepest price so far); an OB leaves it at 100% penetration.
    # `through_*` is keyed by the far edge, which a close must pass to invalidate the OB.
    deepen_bull: list[tuple[float, int]] = []  # max-heap (negated price)
    deepen_bear: list[tuple[float, int]] = []  # min-heap
    through_bull: list[tuple[float, int]] = []  # max-heap (negated lower edge)
    through_bear: list[tuple[float, int]] = []  # min-heap on the upper edge
    open_ids: set[int] = set()

    bullish_candidate: tuple[int, int] | None = None  # (candle index, run length) of last DOWN
    bearish_candidate: tuple[int, int] | None = None  # same for the last UP candle
    down_run = up_run = 0  # consecutive DOWN / UP candles ending at the current candle
    resets = 0

    for index, candle_open_ms in enumerate(times):
        candle_open, candle_high = opens[index], highs[index]
        candle_low, candle_close = lows[index], closes[index]
        closed_at = candle_open_ms + step

        # 1. gap: no open OB and no candidate survives missing data
        if index and candle_open_ms - times[index - 1] != step:
            for ob_id in sorted(open_ids):
                status[ob_id], end[ob_id], end_reason[ob_id] = INVALIDATED, closed_at, REASON_GAP
                events.append(
                    (
                        closed_at,
                        ob_id,
                        EVENT_INVALIDATED,
                        _NAN,
                        _NAN,
                        penetration[ob_id],
                        percentage[ob_id],
                        REASON_GAP,
                    )
                )
            open_ids.clear()
            deepen_bull, deepen_bear, through_bull, through_bear = [], [], [], []
            bullish_candidate = bearish_candidate = None
            down_run = up_run = 0
            resets += 1

        # 2. update existing OBs, in creation order
        closed_through: set[int] = set()
        while through_bull and candle_close < -through_bull[0][0]:
            closed_through.add(heapq.heappop(through_bull)[1])
        while through_bear and candle_close > through_bear[0][0]:
            closed_through.add(heapq.heappop(through_bear)[1])
        deeper: set[int] = set()
        while deepen_bull and candle_low < -deepen_bull[0][0]:
            deeper.add(heapq.heappop(deepen_bull)[1])
        while deepen_bear and candle_high > deepen_bear[0][0]:
            deeper.add(heapq.heappop(deepen_bear)[1])

        for ob_id in sorted(closed_through | deeper):
            if ob_id not in open_ids:
                continue
            bullish = direction[ob_id] == BULLISH
            extreme = candle_low if bullish else candle_high
            size = upper[ob_id] - lower[ob_id]
            if ob_id in deeper:
                if first_touch[ob_id] is None:
                    first_touch[ob_id] = closed_at
                reached_far = candle_low <= lower[ob_id] if bullish else candle_high >= upper[ob_id]
                if reached_far:
                    full_penetration[ob_id] = closed_at
                    penetration[ob_id], percentage[ob_id] = size, 100.0
                else:
                    depth = upper[ob_id] - candle_low if bullish else candle_high - lower[ob_id]
                    penetration[ob_id], percentage[ob_id] = depth, depth / size * 100.0
                    if bullish:
                        heapq.heappush(deepen_bull, (-candle_low, ob_id))
                    else:
                        heapq.heappush(deepen_bear, (candle_high, ob_id))
            if ob_id in closed_through:
                status[ob_id], end[ob_id] = INVALIDATED, closed_at
                end_reason[ob_id] = REASON_CLOSED_THROUGH
                open_ids.discard(ob_id)
                kind, reason = EVENT_INVALIDATED, REASON_CLOSED_THROUGH
            else:
                status[ob_id] = MITIGATED
                kind, reason = MITIGATION, ""
            events.append(
                (
                    closed_at,
                    ob_id,
                    kind,
                    extreme,
                    candle_close,
                    penetration[ob_id],
                    percentage[ob_id],
                    reason,
                )
            )

        # 3. trigger: test the candidates that existed before this candle
        is_down, is_up = candle_close < candle_open, candle_close > candle_open
        triggered: list[tuple[str, int, int]] = []
        if not is_down and bullish_candidate is not None:
            source, run = bullish_candidate
            if candle_close > highs[source]:
                triggered.append((BULLISH, source, run))
                bullish_candidate = None
        if not is_up and bearish_candidate is not None:
            source, run = bearish_candidate
            if candle_close < lows[source]:
                triggered.append((BEARISH, source, run))
                bearish_candidate = None

        # 4. candidates: this candle may become the newest opposing candle
        down_run = down_run + 1 if is_down else 0
        up_run = up_run + 1 if is_up else 0
        if is_down:
            bullish_candidate = (index, down_run)
        if is_up:
            bearish_candidate = (index, up_run)

        # 5. create the OB triggered at this close; it is first tested by the next candle
        for new_direction, source, run in triggered:
            ob_id = len(creation)
            new_lower, new_upper = lows[source], highs[source]
            bullish = new_direction == BULLISH
            move = candle_close - new_upper if bullish else new_lower - candle_close
            direction.append(new_direction)
            source_ms.append(times[source])
            lower.append(new_lower)
            upper.append(new_upper)
            zone_bps.append((new_upper - new_lower) / candle_close * 10_000)
            source_open.append(opens[source])
            source_close.append(closes[source])
            run_length.append(run)
            displacement.append(move)
            displacement_bps.append(move / candle_close * 10_000)
            creation.append(closed_at)
            status.append(ACTIVE)
            first_touch.append(None)
            full_penetration.append(None)
            penetration.append(0.0)
            percentage.append(0.0)
            end.append(None)
            end_reason.append("")
            open_ids.add(ob_id)
            events.append((closed_at, ob_id, CREATED, _NAN, candle_close, 0.0, 0.0, ""))
            if bullish:
                heapq.heappush(deepen_bull, (-new_upper, ob_id))
                heapq.heappush(through_bull, (-new_lower, ob_id))
            else:
                heapq.heappush(deepen_bear, (new_lower, ob_id))
                heapq.heappush(through_bear, (new_upper, ob_id))

    table = _ob_frame(
        timeframe,
        creation_ms=creation,
        direction=direction,
        source_ms=source_ms,
        lower=lower,
        upper=upper,
        zone_bps=zone_bps,
        source_open=source_open,
        source_close=source_close,
        run_length=run_length,
        displacement=displacement,
        displacement_bps=displacement_bps,
        status=status,
        first_touch_ms=first_touch,
        full_penetration_ms=full_penetration,
        max_penetration=penetration,
        penetration_percentage=percentage,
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
            "ob_id": np.asarray(columns[1], dtype="int64"),
            "timeframe": timeframe,
            "direction": pd.Series([direction[ob_id] for ob_id in columns[1]], dtype="str"),
            "event": pd.Series(columns[2], dtype="str"),
            "extreme_price": np.asarray(columns[3], dtype="float64"),
            "close_price": np.asarray(columns[4], dtype="float64"),
            "max_penetration": np.asarray(columns[5], dtype="float64"),
            "penetration_percentage": np.asarray(columns[6], dtype="float64"),
            "end_reason": pd.Series(columns[7], dtype="str"),
        }
    )[EVENT_COLUMNS]


def ob_as_of(ob: pd.DataFrame, events: pd.DataFrame, as_of_ms: int) -> pd.DataFrame:
    """The OB table exactly as it was known at `as_of_ms`, rebuilt from the event log.

    OBs created later are removed, and every lifecycle field is derived only from events with
    timestamp <= as_of_ms. `ob` and `events` must come from the same run.
    """
    known = ob.loc[to_ms(ob["creation_time"]) <= as_of_ms].reset_index(drop=True)
    if known.empty:
        return empty_ob()
    ids = known["ob_id"]
    past = events.loc[to_ms(events["timestamp"]) <= as_of_ms]
    stamps = pd.Series(to_ms(past["timestamp"]), index=past["ob_id"].to_numpy())
    kinds = past["event"].to_numpy()
    reasons = past["end_reason"].to_numpy()

    def first_time(mask: np.ndarray) -> np.ndarray:
        return stamps[mask].groupby(level=0).min().reindex(ids).to_numpy()

    traded_in = (kinds == MITIGATION) | (reasons == REASON_CLOSED_THROUGH)
    full = traded_in & (past["penetration_percentage"].to_numpy() == 100.0)
    last = past.groupby("ob_id", sort=False).tail(1).set_index("ob_id").reindex(ids)

    return _ob_frame(
        known["timeframe"].iloc[0],
        creation_ms=to_ms(known["creation_time"]),
        direction=known["direction"],
        source_ms=to_ms(known["source_candle_time"]),
        lower=known["lower_price"],
        upper=known["upper_price"],
        zone_bps=known["zone_size_bps"],
        source_open=known["source_open"],
        source_close=known["source_close"],
        run_length=known["source_run_length"],
        displacement=known["displacement"],
        displacement_bps=known["displacement_bps"],
        status=[_STATUS_AFTER[kind] for kind in last["event"]],
        first_touch_ms=first_time(traded_in),
        full_penetration_ms=first_time(full),
        max_penetration=last["max_penetration"].to_numpy(),
        penetration_percentage=last["penetration_percentage"].to_numpy(),
        end_ms=first_time(kinds == EVENT_INVALIDATED),
        end_reason=last["end_reason"].to_numpy(),
    ).assign(ob_id=ids.to_numpy())


def detect_ob(
    candles: pd.DataFrame, timeframe: str, *, as_of_ms: int | None = None
) -> ObResult:
    """Detect order blocks and track their mitigation on one timeframe.

    candles: closed candles of `timeframe` with open_time, open, high, low and close.
    as_of_ms: optional "now". Candles not closed by then are ignored.
    """
    open_ms, open_, high, low, close, diag = prepare_ob_candles(
        candles, timeframe, as_of_ms=as_of_ms
    )
    ob, events, diag.resets = run_ob(open_ms, open_, high, low, close, timeframe)
    return ObResult(ob, events, diag)


def count_ob(ob: pd.DataFrame) -> dict[str, float | None]:
    """Feature-distribution diagnostics for one OB table. Not a measure of profitability."""

    def median(values: pd.Series) -> float | None:
        values = values.dropna()
        return float(values.median()) if len(values) else None

    counts: dict[str, float | None] = {"ob": len(ob)}
    for name in (BULLISH, BEARISH):
        counts[name] = int((ob["direction"] == name).sum())
    for name in (ACTIVE, MITIGATED, INVALIDATED):
        counts[name] = int((ob["status"] == name).sum())
    for name in (REASON_CLOSED_THROUGH, REASON_GAP):
        counts[f"invalidated_{name}"] = int((ob["end_reason"] == name).sum())
    counts["median_zone_size"] = median(ob["zone_size"])
    counts["median_zone_size_bps"] = median(ob["zone_size_bps"])
    counts["median_displacement_bps"] = median(ob["displacement_bps"])
    counts["median_bars_to_trigger"] = median(ob["bars_to_trigger"].astype("float64"))
    counts["median_bars_to_first_touch"] = median(ob["bars_to_first_touch"].astype("float64"))
    closed = ob.loc[ob["end_reason"] == REASON_CLOSED_THROUGH, "bars_to_end"]
    counts["median_bars_to_invalidation"] = median(closed.astype("float64"))
    counts["next_candle_touch_rate"] = (
        float((ob["bars_to_first_touch"] == 1).sum() / len(ob)) if len(ob) else None
    )
    counts["single_candle_run_rate"] = (
        float((ob["source_run_length"] == 1).mean()) if len(ob) else None
    )
    return counts


# --- storage: data/features/ob/, separate from every other store -------------------------------


def ob_dir(features_dir: Path, symbol: str, timeframe: str) -> Path:
    return Path(features_dir) / "ob" / f"symbol={symbol}" / f"timeframe={timeframe}"


def _write_parquet(frame: pd.DataFrame, path: Path, meta: dict) -> None:
    """Atomically write one file (temp file + rename), replacing any previous one."""
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), META_KEY: json.dumps(meta).encode()}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, path)


def read_ob_meta(features_dir: Path, symbol: str, timeframe: str) -> dict | None:
    path = ob_dir(features_dir, symbol, timeframe) / OB_FILE
    if not path.exists():
        return None
    raw = (pq.read_metadata(path).metadata or {}).get(META_KEY)
    return json.loads(raw) if raw else {}


def read_ob_events(
    features_dir: Path, symbol: str, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Read the stored event log. With as_of_ms, return only events known at that instant."""
    path = ob_dir(features_dir, symbol, timeframe) / EVENTS_FILE
    if not path.exists():
        return empty_events()
    events = pq.read_table(path).to_pandas()
    if as_of_ms is not None:
        events = events.loc[to_ms(events["timestamp"]) <= as_of_ms].reset_index(drop=True)
    return events


def read_ob(
    features_dir: Path, symbol: str, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Read the stored OB table. With as_of_ms, rebuild it as it was known at that instant."""
    path = ob_dir(features_dir, symbol, timeframe) / OB_FILE
    if not path.exists():
        return empty_ob()
    ob = pq.read_table(path).to_pandas()
    if as_of_ms is None:
        return ob
    return ob_as_of(ob, read_ob_events(features_dir, symbol, timeframe), as_of_ms)


def compute_ob(
    settings: Settings,
    timeframe: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> ObResult:
    """Detect OBs from the candle store, optionally limited to [start_ms, end_ms).

    An OB can stay open for a long time, so the engine always runs from the first stored candle;
    the output is then cut to the range (OBs by their trigger candle's open time, events by their
    candle's open time). A ranged run therefore equals the full run cut to the same range, and
    its event log can contain events of OBs created before the range. Candles at or after end_ms
    are never loaded.
    """
    candles = read_candles(settings.paths.candles_dir, settings.symbol, timeframe, end_ms=end_ms)
    result = detect_ob(candles, timeframe)
    if start_ms is not None:
        keep = to_ms(result.ob["creation_time"]) > start_ms
        result.ob = result.ob.loc[keep].reset_index(drop=True)
        keep = to_ms(result.events["timestamp"]) > start_ms
        result.events = result.events.loc[keep].reset_index(drop=True)
    return result


def build_ob(
    settings: Settings,
    timeframe: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    save: bool = True,
) -> tuple[ObResult, Path]:
    """Compute OBs for one timeframe and store them under data/features/ob/.

    Writes ob.parquet and events.parquet. The stored files reflect the last run. No other store
    is written.
    """
    result = compute_ob(settings, timeframe, start_ms=start_ms, end_ms=end_ms)
    directory = ob_dir(settings.paths.features_dir, settings.symbol, timeframe)
    if save:
        meta = {
            "definition_version": DEFINITION_VERSION,
            "symbol": settings.symbol,
            "timeframe": timeframe,
            "range_start_ms": start_ms,
            "range_end_ms": end_ms,
            "counts": count_ob(result.ob),
            "events": len(result.events),
            "diagnostics": asdict(result.diagnostics),
        }
        _write_parquet(result.ob, directory / OB_FILE, meta)
        _write_parquet(result.events, directory / EVENTS_FILE, meta)
    return result, directory

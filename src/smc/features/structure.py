"""Deterministic market structure: BOS, CHoCH and internal breaks (protected-structure model).

Runs on one timeframe at a time, on closed candles and on the confirmed swings of that same
timeframe (smc.features.swings, computed here from the very same candles).

State
-----
    trend       NONE, BULLISH or BEARISH. Starts as NONE.
    ref_high    the most recently confirmed swing high, with a "used" flag
    ref_low     the most recently confirmed swing low, with a "used" flag
    protected   while a trend exists: the protected low (BULLISH) or protected high (BEARISH)

Rules, applied at the close of every candle c (time T = open_time[c] + timeframe), in order
-------------------------------------------------------------------------------------------
1. Gap. If c does not open exactly one timeframe after the previous candle, everything is
   reset: trend NONE, no references, no protected level.
2. Bullish side, then 3. bearish side (mirror image). For the bullish side:
       swing break      ref_high exists, is unused, and close[c] > ref_high.price
       protected break  trend is BEARISH and close[c] > protected_high.price
   Only the close is compared, and equality is not a break. Then exactly one of:
       protected break               -> CHOCH   (takes priority; a simultaneous swing break is
                                                 absorbed: the swing is marked used, no event)
       swing break, trend BEARISH    -> INTERNAL_BREAK   (trend and protected level unchanged)
       swing break, trend not BEARISH-> BOS
   A swing that was broken is marked used in every case, so it yields at most one event.
   After a BOS or CHOCH the trend becomes BULLISH and the protected low is set to the lowest
   candle low among the candles after the broken level's candle up to and including c (on a tie
   the latest such candle). The mirror image sets the protected high from candle highs.
4. Swing update. Every swing with confirmation_time <= T becomes the new reference of its kind
   (unused), available from the next candle on.

Availability (no look-ahead)
----------------------------
An event's timestamp is T, the close of the break candle. The broken level was known at or
before the break candle's open. A protected level is computed from candles up to and including
the candle that created it and never changes afterwards. Nothing after T is read, and events are
final once emitted: an INTERNAL_BREAK is never re-labelled later.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from smc.config import Settings
from smc.features.swings import DEFINITION_VERSION as SWING_DEFINITION_VERSION
from smc.features.swings import (
    HIGH,
    LOW,
    SwingConfig,
    SwingDiagnostics,
    detect_swings,
    prepare_candles,
    read_swings_meta,
    swing_config_for,
    write_swings,
)
from smc.store.parquet import read_candles
from smc.timeutils import from_ms, interval_ms, to_ms

BOS = "BOS"
CHOCH = "CHOCH"
INTERNAL_BREAK = "INTERNAL_BREAK"
EVENT_TYPES = (BOS, CHOCH, INTERNAL_BREAK)
BULLISH = "BULLISH"
BEARISH = "BEARISH"
NONE = "NONE"
SWING = "SWING"
PROTECTED = "PROTECTED"

STRUCTURE_COLUMNS = [
    "timestamp",
    "break_time",
    "confirmation_time",
    "timeframe",
    "type",
    "direction",
    "prior_trend",
    "broken_level",
    "broken_swing_time",
    "broken_swing_confirmation_time",
    "broken_swing_price",
    "break_price",
    "protected_time",
    "protected_price",
    "distance",
    "bars_since_swing",
    "confirmed",
]

# Bump when the rules above change, so files stored under older rules are detectable.
# 1: latest-swing model. 2: protected-structure model with INTERNAL_BREAK.
DEFINITION_VERSION = 2

FILE_NAME = "structure.parquet"

_TIME_COLUMNS = [
    "timestamp",
    "break_time",
    "confirmation_time",
    "broken_swing_time",
    "broken_swing_confirmation_time",
    "protected_time",
]
_TEXT_COLUMNS = ["timeframe", "type", "direction", "prior_trend", "broken_level"]


@dataclass(frozen=True)
class SwingRef:
    """A confirmed swing acting as a break reference. `broken` means used: closed beyond once."""

    price: float
    formation_ms: int
    confirmation_ms: int
    broken: bool


@dataclass(frozen=True)
class ProtectedLevel:
    """The pullback extreme protecting the current trend.

    kind is LOW in a bullish trend and HIGH in a bearish one. time_ms is the open time of the
    candle that made the extreme; known_ms is the close of the BOS/CHoCH candle that created it.
    """

    kind: str
    price: float
    time_ms: int
    known_ms: int


@dataclass
class StructureState:
    """Structure at the close of the last processed candle."""

    trend: str = NONE
    high: SwingRef | None = None
    low: SwingRef | None = None
    previous_high: SwingRef | None = None
    previous_low: SwingRef | None = None
    protected: ProtectedLevel | None = None


@dataclass
class StructureDiagnostics:
    candles_used: int = 0
    swings_used: int = 0
    invalid_close: int = 0  # rows dropped for a non-finite or conflicting close
    resets: int = 0  # times the state was reset because of missing candles
    swing: SwingDiagnostics = field(default_factory=SwingDiagnostics)


@dataclass
class StructureResult:
    events: pd.DataFrame
    swings: pd.DataFrame
    state: StructureState
    diagnostics: StructureDiagnostics


def empty_structure() -> pd.DataFrame:
    data: dict[str, object] = {name: from_ms([]) for name in _TIME_COLUMNS}
    for name in _TEXT_COLUMNS:
        data[name] = pd.Series([], dtype="str")
    for name in ("broken_swing_price", "break_price", "protected_price", "distance"):
        data[name] = np.array([], dtype="float64")
    data["bars_since_swing"] = np.array([], dtype="int64")
    data["confirmed"] = np.array([], dtype=bool)
    return pd.DataFrame(data)[STRUCTURE_COLUMNS]


def run_structure(
    open_ms: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    swings: pd.DataFrame,
    timeframe: str,
) -> tuple[pd.DataFrame, StructureState, int]:
    """Apply the structure rules to sorted, unique, closed candles and their confirmed swings.

    Returns (events, final state, number of gap resets). `swings` needs the columns type, price,
    formation_time and confirmation_time; a swing is ignored until its confirmation_time.
    """
    step = interval_ms(timeframe)
    swings = swings.sort_values(["confirmation_time", "formation_time", "type"], kind="stable")
    swing_conf = to_ms(swings["confirmation_time"]).tolist()
    swing_form = to_ms(swings["formation_time"]).tolist()
    swing_price = swings["price"].tolist()
    swing_is_high = (swings["type"] == HIGH).tolist()
    swing_count = len(swing_conf)
    opens = open_ms.tolist()

    trend = NONE
    ref_high: list | None = None  # [price, formation_ms, confirmation_ms, used]
    ref_low: list | None = None
    previous_high: list | None = None
    previous_low: list | None = None
    protected: tuple | None = None  # (price, time_ms, known_ms), on the side opposite the trend
    resets = 0
    rows: list[tuple] = []
    cursor = 0
    run_start = 0  # index of the first candle of the current unbroken run

    def pullback_extreme(kind: str, after_ms: int, index: int) -> tuple[float, int]:
        """Lowest low (or highest high) of the candles after `after_ms` up to candle `index`.

        Never reaches back past the start of the current run, and never past `index`.
        """
        first = max(int(np.searchsorted(open_ms, after_ms, side="right")), run_start)
        window = (low if kind == LOW else high)[first : index + 1]
        value = window.min() if kind == LOW else window.max()
        latest = first + len(window) - 1 - int(np.argmax(window[::-1] == value))
        return float(value), opens[latest]

    for index, (candle_open, candle_close) in enumerate(zip(opens, close.tolist(), strict=True)):
        # 1. gap: forget everything, including swings confirmed before the missing stretch
        if index and candle_open - opens[index - 1] != step:
            trend, ref_high, ref_low, previous_high, previous_low = NONE, None, None, None, None
            protected = None
            resets += 1
            run_start = index
            while cursor < swing_count and swing_conf[cursor] <= candle_open:
                cursor += 1
        closed_at = candle_open + step

        # 2-3. bullish side first, then bearish side against the updated state
        for direction in (BULLISH, BEARISH):
            bullish = direction == BULLISH
            opposite = BEARISH if bullish else BULLISH
            ref = ref_high if bullish else ref_low
            swing_break = (
                ref is not None
                and not ref[3]
                and (candle_close > ref[0] if bullish else candle_close < ref[0])
            )
            protected_break = (
                trend == opposite
                and protected is not None
                and (candle_close > protected[0] if bullish else candle_close < protected[0])
            )
            if not (swing_break or protected_break):
                continue
            if swing_break:
                ref[3] = True  # used, whatever event (if any) it produces

            prior = trend
            if protected_break:
                kind, level_kind = CHOCH, PROTECTED
                level_price, level_time, level_known = protected
            else:
                kind, level_kind = (INTERNAL_BREAK if trend == opposite else BOS), SWING
                level_price, level_time, level_known = ref[0], ref[1], ref[2]

            if kind != INTERNAL_BREAK:
                trend = direction
                new_price, new_time = pullback_extreme(LOW if bullish else HIGH, level_time, index)
                protected = (new_price, new_time, closed_at)

            rows.append(
                (
                    closed_at,
                    candle_open,
                    kind,
                    direction,
                    prior,
                    level_kind,
                    level_time,
                    level_known,
                    level_price,
                    candle_close,
                    protected[1],
                    protected[0],
                    abs(candle_close - level_price),
                    (candle_open - level_time) // step,
                )
            )

        # 4. swings confirmed by this close become the references for the next candle
        while cursor < swing_count and swing_conf[cursor] <= closed_at:
            new_ref = [swing_price[cursor], swing_form[cursor], swing_conf[cursor], False]
            if swing_is_high[cursor]:
                previous_high, ref_high = ref_high, new_ref
            else:
                previous_low, ref_low = ref_low, new_ref
            cursor += 1

    def as_ref(ref: list | None) -> SwingRef | None:
        return None if ref is None else SwingRef(float(ref[0]), int(ref[1]), int(ref[2]), ref[3])

    state = StructureState(
        trend,
        as_ref(ref_high),
        as_ref(ref_low),
        as_ref(previous_high),
        as_ref(previous_low),
        None
        if protected is None
        else ProtectedLevel(LOW if trend == BULLISH else HIGH, *protected),
    )
    if not rows:
        return empty_structure(), state, resets

    columns = list(zip(*rows, strict=True))
    closed = from_ms(columns[0])
    events = pd.DataFrame(
        {
            "timestamp": closed,
            "break_time": from_ms(columns[1]),
            "confirmation_time": closed,
            "timeframe": timeframe,
            "type": pd.Series(columns[2], dtype="str"),
            "direction": pd.Series(columns[3], dtype="str"),
            "prior_trend": pd.Series(columns[4], dtype="str"),
            "broken_level": pd.Series(columns[5], dtype="str"),
            "broken_swing_time": from_ms(columns[6]),
            "broken_swing_confirmation_time": from_ms(columns[7]),
            "broken_swing_price": np.asarray(columns[8], dtype="float64"),
            "break_price": np.asarray(columns[9], dtype="float64"),
            "protected_time": from_ms(columns[10]),
            "protected_price": np.asarray(columns[11], dtype="float64"),
            "distance": np.asarray(columns[12], dtype="float64"),
            "bars_since_swing": np.asarray(columns[13], dtype="int64"),
            "confirmed": True,
        }
    )[STRUCTURE_COLUMNS]
    return events, state, resets


def _drop_untrusted_closes(candles: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove rows whose close is non-finite or whose timestamp has conflicting closes."""
    close = candles["close"].to_numpy(dtype="float64")
    open_ms = to_ms(candles["open_time"])
    distinct = pd.DataFrame({"open_ms": open_ms, "close": close}).drop_duplicates()
    conflicting = distinct.loc[distinct["open_ms"].duplicated(keep=False), "open_ms"].unique()
    bad = ~np.isfinite(close) | np.isin(open_ms, conflicting)
    return candles.loc[~bad], int(bad.sum())


def detect_structure(
    candles: pd.DataFrame,
    timeframe: str,
    swing_config: SwingConfig | None = None,
    *,
    as_of_ms: int | None = None,
) -> StructureResult:
    """Detect BOS, CHoCH and internal-break events on one timeframe.

    candles: closed candles of `timeframe` with open_time, high, low and close.
    as_of_ms: optional "now". Candles not closed by then are ignored.

    Swings are detected from the same candles, so swings and structure cannot disagree. Candles
    the swing engine treats as missing are missing here too.
    """
    swing_config = swing_config or SwingConfig()
    trusted, invalid_close = _drop_untrusted_closes(candles)
    swing_result = detect_swings(trusted, timeframe, swing_config, as_of_ms=as_of_ms)
    open_ms, high, low, _ = prepare_candles(trusted, timeframe, as_of_ms=as_of_ms)

    closes = pd.Series(
        trusted["close"].to_numpy(dtype="float64"), index=to_ms(trusted["open_time"])
    )
    closes = closes[~closes.index.duplicated()]
    close = closes.reindex(open_ms).to_numpy()

    events, state, resets = run_structure(
        open_ms, high, low, close, swing_result.swings, timeframe
    )
    diagnostics = StructureDiagnostics(
        candles_used=len(open_ms),
        swings_used=len(swing_result.swings),
        invalid_close=invalid_close,
        resets=resets,
        swing=swing_result.diagnostics,
    )
    return StructureResult(events, swing_result.swings, state, diagnostics)


def count_events(events: pd.DataFrame) -> dict[str, int]:
    """Counts by type and direction, e.g. {'BOS': 10, 'BOS_BULLISH': 6, ...}."""
    counts: dict[str, int] = {}
    for kind in EVENT_TYPES:
        of_kind = events[events["type"] == kind]
        counts[kind] = len(of_kind)
        for direction in (BULLISH, BEARISH):
            counts[f"{kind}_{direction}"] = int((of_kind["direction"] == direction).sum())
    return counts


# --- storage: data/features/structure/, separate from candles and swings ------------------------


def structure_path(features_dir: Path, symbol: str, timeframe: str) -> Path:
    return (
        Path(features_dir)
        / "structure"
        / f"symbol={symbol}"
        / f"timeframe={timeframe}"
        / FILE_NAME
    )


def read_structure_meta(path: Path) -> dict | None:
    return read_swings_meta(path)


def read_structure(
    features_dir: Path, symbol: str, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Read stored events. With as_of_ms, return only events already known at that instant."""
    path = structure_path(features_dir, symbol, timeframe)
    if not path.exists():
        return empty_structure()
    events = pq.read_table(path).to_pandas()
    if as_of_ms is not None:
        events = events.loc[to_ms(events["timestamp"]) <= as_of_ms].reset_index(drop=True)
    return events


def compute_structure(
    settings: Settings,
    timeframe: str,
    swing_config: SwingConfig | None = None,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> StructureResult:
    """Detect structure from the candle store, optionally limited to [start_ms, end_ms).

    The range selects events by their break candle's open time. Structure depends on everything
    that came before, so the engine always runs from the first stored candle and the events are
    then cut to the range; a ranged run therefore equals the full run cut to the same range.
    Candles at or after end_ms are never loaded.
    """
    swing_config = swing_config or swing_config_for(settings, timeframe)
    candles = read_candles(settings.paths.candles_dir, settings.symbol, timeframe, end_ms=end_ms)
    result = detect_structure(candles, timeframe, swing_config)
    if start_ms is not None and len(result.events):
        keep = to_ms(result.events["break_time"]) >= start_ms
        result.events = result.events.loc[keep].reset_index(drop=True)
    return result


def build_structure(
    settings: Settings,
    timeframe: str,
    swing_config: SwingConfig | None = None,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    save: bool = True,
) -> tuple[StructureResult, Path]:
    """Compute structure events for one timeframe and store them under data/features/structure/.

    The stored file reflects the last run. Candle and swing files are never written.
    """
    swing_config = swing_config or swing_config_for(settings, timeframe)
    result = compute_structure(
        settings, timeframe, swing_config, start_ms=start_ms, end_ms=end_ms
    )
    path = structure_path(settings.paths.features_dir, settings.symbol, timeframe)
    if save:
        events = result.events
        stamps = to_ms(events["timestamp"])
        meta = {
            "definition_version": DEFINITION_VERSION,
            "swing_definition_version": SWING_DEFINITION_VERSION,
            "symbol": settings.symbol,
            "timeframe": timeframe,
            "left_bars": swing_config.left_bars,
            "right_bars": swing_config.right_bars,
            "range_start_ms": start_ms,
            "range_end_ms": end_ms,
            "rows": len(events),
            "counts": count_events(events),
            "first_timestamp_ms": int(stamps[0]) if len(events) else None,
            "last_timestamp_ms": int(stamps[-1]) if len(events) else None,
            "final_state": asdict(result.state),
            "diagnostics": asdict(result.diagnostics),
        }
        write_swings(events, path, meta)
    return result, path

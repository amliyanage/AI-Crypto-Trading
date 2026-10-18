"""Deterministic swing high / swing low detection with explicit confirmation times.

Definition
----------
Let L = left_bars and R = right_bars. A candle i is evaluated only if the L candles before it
and the R candles after it all exist, are closed, and follow each other with no missing candle
(the window i-L .. i+R is contiguous on the timeframe grid).

    swing HIGH at i:  high[i] >  high[j] for every j in i-L .. i-1   (strictly above the left)
                 and  high[i] >= high[j] for every j in i+1 .. i+R   (not below the right)

    swing LOW at i:   low[i]  <  low[j]  for every j in i-L .. i-1
                 and  low[i]  <= low[j]  for every j in i+1 .. i+R

The asymmetric comparison settles ties: among equal highs (or equal lows) that are within L
bars of each other, the earliest one is the swing and the later ones are not.

Availability (no look-ahead)
----------------------------
    formation_time    = open time of candle i (the candle that made the extreme)
    confirmation_time = close time of candle i+R = open_time[i+R] + timeframe
    timestamp         = confirmation_time

A swing does not exist for the system before confirmation_time. Anything deciding at time t may
only use swings with confirmation_time <= t. No candle after i+R is ever read: `strength` looks
only backwards from the formation candle. Feeding the engine more candles later never changes,
moves or removes a swing it already emitted.

Missing data
------------
Missing candles are never filled. A candle whose window touches a gap, the start of the data or
the end of the data is simply not evaluated, so no swing is reported there.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from smc.config import Settings
from smc.store.parquet import read_candles
from smc.timeutils import MINUTE_MS, from_ms, interval_ms, to_ms

HIGH = "HIGH"
LOW = "LOW"

SWING_COLUMNS = [
    "timestamp",
    "formation_time",
    "confirmation_time",
    "timeframe",
    "type",
    "price",
    "strength",
    "left_bars",
    "right_bars",
    "confirmed",
]

# Bump when the definition above changes, so stored files from an older definition are detectable.
DEFINITION_VERSION = 1

FILE_NAME = "swings.parquet"
META_KEY = b"smc"


@dataclass(frozen=True)
class SwingConfig:
    """left_bars / right_bars: candles required on each side of the swing candle.

    max_strength_lookback caps how far back `strength` is measured.
    """

    left_bars: int = 3
    right_bars: int = 3
    max_strength_lookback: int = 200

    def __post_init__(self) -> None:
        if self.left_bars < 1 or self.right_bars < 1:
            raise ValueError("left_bars and right_bars must be at least 1")
        if self.max_strength_lookback < self.left_bars:
            raise ValueError("max_strength_lookback must be at least left_bars")

    @property
    def window(self) -> int:
        return self.left_bars + self.right_bars + 1


@dataclass
class SwingDiagnostics:
    """What happened to the input candles before detection. Nothing is dropped silently."""

    candles_in: int = 0
    candles_used: int = 0
    duplicates_collapsed: int = 0  # identical repeated rows, reduced to one
    conflicting_duplicates: int = 0  # same timestamp, different values: all removed
    off_grid: int = 0  # open time not on the timeframe grid
    not_closed: int = 0  # candle still open at as_of
    incomplete: int = 0  # derived candle built from fewer 1m candles than it should have
    invalid: int = 0  # non-finite high/low
    gaps: int = 0  # breaks in the timestamp sequence of the candles used
    not_evaluated: int = 0  # used candles whose window was not fully available

    def summary(self) -> str:
        parts = [f"{name}={value:,}" for name, value in asdict(self).items()]
        return " ".join(parts)


@dataclass
class SwingResult:
    swings: pd.DataFrame
    diagnostics: SwingDiagnostics


def empty_swings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": from_ms([]),
            "formation_time": from_ms([]),
            "confirmation_time": from_ms([]),
            "timeframe": pd.Series([], dtype="str"),
            "type": pd.Series([], dtype="str"),
            "price": np.array([], dtype="float64"),
            "strength": np.array([], dtype="int64"),
            "left_bars": np.array([], dtype="int64"),
            "right_bars": np.array([], dtype="int64"),
            "confirmed": np.array([], dtype=bool),
        }
    )[SWING_COLUMNS]


def prepare_candles(
    candles: pd.DataFrame, timeframe: str, *, as_of_ms: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, SwingDiagnostics]:
    """Reduce candles to trustworthy, sorted (open_ms, high, low) arrays.

    Anything that cannot be trusted is removed and therefore behaves like a missing candle:
    off-grid timestamps, candles still open at as_of_ms, incomplete derived candles, non-finite
    prices, and timestamps that appear more than once with different values.
    """
    step = interval_ms(timeframe)
    diag = SwingDiagnostics(candles_in=len(candles))
    open_ms = to_ms(candles["open_time"])
    high = candles["high"].to_numpy(dtype="float64")
    low = candles["low"].to_numpy(dtype="float64")

    keep = np.ones(len(candles), dtype=bool)

    off_grid = open_ms % step != 0
    diag.off_grid = int(off_grid.sum())
    keep &= ~off_grid

    if as_of_ms is not None:
        not_closed = keep & (open_ms + step > as_of_ms)
        diag.not_closed = int(not_closed.sum())
        keep &= ~not_closed

    if "base_count" in candles.columns:
        expected = step // MINUTE_MS
        incomplete = keep & (candles["base_count"].to_numpy() < expected)
        diag.incomplete = int(incomplete.sum())
        keep &= ~incomplete

    invalid = keep & ~(np.isfinite(high) & np.isfinite(low))
    diag.invalid = int(invalid.sum())
    keep &= ~invalid

    frame = pd.DataFrame({"open_ms": open_ms[keep], "high": high[keep], "low": low[keep]})
    before = len(frame)
    frame = frame.drop_duplicates()
    diag.duplicates_collapsed = before - len(frame)
    conflicting = frame["open_ms"].duplicated(keep=False)
    diag.conflicting_duplicates = int(conflicting.sum())
    frame = frame.loc[~conflicting].sort_values("open_ms", kind="stable")

    open_ms = frame["open_ms"].to_numpy(dtype="int64")
    diag.candles_used = len(open_ms)
    diag.gaps = int((np.diff(open_ms) != step).sum()) if len(open_ms) > 1 else 0
    return open_ms, frame["high"].to_numpy(), frame["low"].to_numpy(), diag


def _run_lengths(open_ms: np.ndarray, step: int) -> np.ndarray:
    """run[k] = number of consecutive candles (no missing timestamp) ending at k, including k."""
    n = len(open_ms)
    index = np.arange(n)
    starts = np.zeros(n, dtype="int64")
    if n > 1:
        breaks = np.diff(open_ms) != step
        starts[1:] = np.where(breaks, index[1:], 0)
    return index - np.maximum.accumulate(starts) + 1


def _pivot_indices(values: np.ndarray, run: np.ndarray, config: SwingConfig) -> np.ndarray:
    """Indices i where values[i] is strictly above its left window and not below its right one."""
    left, window = config.left_bars, config.window
    if len(values) < window:
        return np.array([], dtype="int64")
    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    center = windows[:, left]
    is_pivot = (center > windows[:, :left].max(axis=1)) & (
        center >= windows[:, left + 1 :].max(axis=1)
    )
    # The window ending at i+R must be one unbroken run of candles.
    is_pivot &= run[window - 1 :] >= window
    return np.nonzero(is_pivot)[0] + left


def _strength(values: np.ndarray, run: np.ndarray, pivots: np.ndarray, cap: int) -> np.ndarray:
    """Consecutive candles immediately before each pivot that are strictly below it.

    Looks backwards only, stops at a gap or the start of the data, and is capped at `cap`.
    """
    out = np.empty(len(pivots), dtype="int64")
    for k, i in enumerate(pivots):
        lookback = int(min(cap, run[i] - 1))
        blocked = values[i - lookback : i][::-1] >= values[i]
        out[k] = int(np.argmax(blocked)) if blocked.any() else lookback
    return out


def detect_swings(
    candles: pd.DataFrame,
    timeframe: str,
    config: SwingConfig | None = None,
    *,
    as_of_ms: int | None = None,
) -> SwingResult:
    """Detect confirmed swing highs and lows.

    candles: closed candles of `timeframe` with open_time, high and low columns.
    as_of_ms: optional "now". Candles that have not closed by then are ignored, so the result
        is exactly what was knowable at that instant.

    Returns one row per swing, ordered by confirmation_time. Only confirmed swings are returned,
    so `confirmed` is always True.
    """
    config = config or SwingConfig()
    step = interval_ms(timeframe)
    open_ms, high, low, diag = prepare_candles(candles, timeframe, as_of_ms=as_of_ms)
    n = len(open_ms)
    if n < config.window:
        diag.not_evaluated = n
        return SwingResult(empty_swings(), diag)

    run = _run_lengths(open_ms, step)
    evaluated = int((run[config.window - 1 :] >= config.window).sum())
    diag.not_evaluated = n - evaluated

    parts = []
    # A low is a high of the negated series, so one routine serves both.
    for kind, order, values in ((HIGH, 0, high), (LOW, 1, -low)):
        pivots = _pivot_indices(values, run, config)
        parts.append(
            pd.DataFrame(
                {
                    "formation_ms": open_ms[pivots],
                    "confirmation_ms": open_ms[pivots + config.right_bars] + step,
                    "order": order,
                    "type": kind,
                    "price": (high if kind == HIGH else low)[pivots],
                    "strength": _strength(values, run, pivots, config.max_strength_lookback),
                }
            )
        )
    events = pd.concat(parts, ignore_index=True).sort_values(
        ["confirmation_ms", "formation_ms", "order"], kind="stable", ignore_index=True
    )
    if events.empty:
        return SwingResult(empty_swings(), diag)

    confirmation = from_ms(events["confirmation_ms"].to_numpy())
    swings = pd.DataFrame(
        {
            "timestamp": confirmation,
            "formation_time": from_ms(events["formation_ms"].to_numpy()),
            "confirmation_time": confirmation,
            "timeframe": timeframe,
            "type": events["type"].to_numpy(dtype=object),
            "price": events["price"].to_numpy(dtype="float64"),
            "strength": events["strength"].to_numpy(dtype="int64"),
            "left_bars": np.int64(config.left_bars),
            "right_bars": np.int64(config.right_bars),
            "confirmed": True,
        }
    )[SWING_COLUMNS]
    return SwingResult(swings, diag)


# --- storage: data/features/swings/, separate from the candle store ----------------------------


def swings_path(features_dir: Path, symbol: str, timeframe: str) -> Path:
    return (
        Path(features_dir) / "swings" / f"symbol={symbol}" / f"timeframe={timeframe}" / FILE_NAME
    )


def write_swings(swings: pd.DataFrame, path: Path, meta: dict) -> None:
    """Atomically write one timeframe's swings, replacing any previous file."""
    table = pa.Table.from_pandas(swings, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), META_KEY: json.dumps(meta).encode()}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, path)


def read_swings_meta(path: Path) -> dict | None:
    if not path.exists():
        return None
    raw = (pq.read_metadata(path).metadata or {}).get(META_KEY)
    return json.loads(raw) if raw else {}


def read_swings(
    features_dir: Path, symbol: str, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Read stored swings. With as_of_ms, return only swings already confirmed at that instant."""
    path = swings_path(features_dir, symbol, timeframe)
    if not path.exists():
        return empty_swings()
    swings = pq.read_table(path).to_pandas()
    if as_of_ms is not None:
        swings = swings.loc[to_ms(swings["confirmation_time"]) <= as_of_ms].reset_index(drop=True)
    return swings


def swing_config_for(settings: Settings, timeframe: str) -> SwingConfig:
    """Settings for one timeframe: the global swing settings plus any per-timeframe override."""
    base = settings.features.swings
    override = base.overrides.get(timeframe)
    return SwingConfig(
        left_bars=override.left_bars if override else base.left_bars,
        right_bars=override.right_bars if override else base.right_bars,
        max_strength_lookback=base.max_strength_lookback,
    )


def compute_swings(
    settings: Settings,
    timeframe: str,
    config: SwingConfig,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> SwingResult:
    """Detect swings from the candle store, optionally limited to [start_ms, end_ms).

    The range selects swings by their confirming candle: its open time must be inside the range.
    Enough earlier candles are loaded that the result is identical to a full-history run cut to
    the same range. Candles at or after end_ms are never loaded.
    """
    step = interval_ms(timeframe)
    warmup = (config.max_strength_lookback + config.window) * step
    candles = read_candles(
        settings.paths.candles_dir,
        settings.symbol,
        timeframe,
        start_ms=None if start_ms is None else start_ms - warmup,
        end_ms=end_ms,
    )
    result = detect_swings(candles, timeframe, config)
    if start_ms is not None and len(result.swings):
        confirming_open = to_ms(result.swings["confirmation_time"]) - step
        result.swings = result.swings.loc[confirming_open >= start_ms].reset_index(drop=True)
    return result


def build_swings(
    settings: Settings,
    timeframe: str,
    config: SwingConfig | None = None,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    save: bool = True,
) -> tuple[SwingResult, Path]:
    """Compute swings for one timeframe and store them under data/features/swings/.

    The stored file always reflects the last run: a run limited to a date range replaces the
    file with that range only. Candle data is only read, never modified.
    """
    config = config or swing_config_for(settings, timeframe)
    result = compute_swings(settings, timeframe, config, start_ms=start_ms, end_ms=end_ms)
    path = swings_path(settings.paths.features_dir, settings.symbol, timeframe)
    if save:
        swings = result.swings
        meta = {
            "definition_version": DEFINITION_VERSION,
            "symbol": settings.symbol,
            "timeframe": timeframe,
            **asdict(config),
            "range_start_ms": start_ms,
            "range_end_ms": end_ms,
            "rows": len(swings),
            "first_confirmation_ms": int(to_ms(swings["confirmation_time"])[0])
            if len(swings)
            else None,
            "last_confirmation_ms": int(to_ms(swings["confirmation_time"])[-1])
            if len(swings)
            else None,
            "diagnostics": asdict(result.diagnostics),
        }
        write_swings(swings, path, meta)
    return result, path

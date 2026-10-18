"""Deterministic liquidity levels and liquidity sweeps.

Runs on one timeframe at a time, on closed candles and on the confirmed swings of that same
timeframe (smc.features.swings, computed here from the very same candles). It does not read or
write structure (BOS / CHoCH); the two engines are independent.

Liquidity levels
----------------
A level is created only from confirmed swings:

    SWING_HIGH   buy-side liquidity (BSL) at the price of one confirmed swing high
    SWING_LOW    sell-side liquidity (SSL) at the price of one confirmed swing low
    EQUAL_HIGH   BSL formed by two or more swing highs within the equal tolerance
    EQUAL_LOW    SSL formed by two or more swing lows within the equal tolerance

When a swing is confirmed at time T and an ACTIVE level on the same side lies within
`level.price * equal_tolerance_bps / 10000` of the swing price, that level ends (INVALIDATED,
reason MERGED) and one EQUAL_* level replaces it, holding all the source swings. Its price is
the most extreme source price (highest for BSL, lowest for SSL). Otherwise the swing creates a
SWING_* level. Either way the new level's creation_time is T and it can be tested from the next
candle on.

Lifecycle, at the close of every candle c (time T = open_time[c] + timeframe), in order
----------------------------------------------------------------------------------------
1. Gap. If c does not open exactly one timeframe after the previous candle, every ACTIVE level
   is INVALIDATED (reason GAP). Nothing is carried across missing data.
2. Test. For each ACTIVE level created at or before c's open:
       BSL: penetrated if high[c] > price.  SWEPT if also close[c] < price.
       SSL: penetrated if low[c]  < price.  SWEPT if also close[c] > price.
   A penetrated level that is not swept (the candle closed at or beyond it) is INVALIDATED
   (reason CLOSED_THROUGH). A touch (high == price) is not a penetration and changes nothing.
   A level ends at its first penetration, so it yields at most one sweep.
3. Create. Swings with confirmation_time <= T create or merge levels as described above.

Levels never expire by age.

Availability (no look-ahead)
----------------------------
A sweep's timestamp is T, the close of the sweep candle. Its level was created at or before the
sweep candle's open. Nothing after T is read, and sweeps are final once emitted.
"""

from __future__ import annotations

import bisect
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from smc.config import Settings
from smc.features.swings import DEFINITION_VERSION as SWING_DEFINITION_VERSION
from smc.features.swings import (
    HIGH,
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

BSL = "BSL"  # buy-side liquidity: resting above highs
SSL = "SSL"  # sell-side liquidity: resting below lows

SWING_HIGH = "SWING_HIGH"
SWING_LOW = "SWING_LOW"
EQUAL_HIGH = "EQUAL_HIGH"
EQUAL_LOW = "EQUAL_LOW"

ACTIVE = "ACTIVE"
SWEPT = "SWEPT"
INVALIDATED = "INVALIDATED"

REASON_SWEPT = "SWEPT"
REASON_CLOSED_THROUGH = "CLOSED_THROUGH"
REASON_MERGED = "MERGED"
REASON_GAP = "GAP"

SWEEP = "SWEEP"

LEVEL_COLUMNS = [
    "level_id",
    "timeframe",
    "side",
    "source",
    "level_price",
    "level_time",
    "creation_time",
    "source_count",
    "source_times",
    "status",
    "end_time",
    "end_reason",
]

SWEEP_COLUMNS = [
    "timestamp",
    "sweep_time",
    "confirmation_time",
    "timeframe",
    "type",
    "side",
    "source",
    "level_id",
    "level_price",
    "level_time",
    "creation_time",
    "source_count",
    "source_times",
    "sweep_price",
    "close_price",
    "penetration",
    "rejection",
    "bars_since_level",
    "status",
    "confirmed",
]

# Bump when the rules above change, so files stored under older rules are detectable.
DEFINITION_VERSION = 1

LEVELS_FILE = "levels.parquet"
SWEEPS_FILE = "sweeps.parquet"
SOURCE_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
SOURCE_TIME_SEPARATOR = "|"


@dataclass(frozen=True)
class LiquidityConfig:
    """equal_tolerance_bps: how close two swing prices must be to count as equal, in basis
    points (1 bp = 0.01%) of the existing level's price. 0 means exactly equal prices only."""

    equal_tolerance_bps: float = 3.0

    def __post_init__(self) -> None:
        if not (self.equal_tolerance_bps >= 0 and np.isfinite(self.equal_tolerance_bps)):
            raise ValueError("equal_tolerance_bps must be a finite number >= 0")


@dataclass
class LiquidityDiagnostics:
    candles_used: int = 0
    swings_used: int = 0
    invalid_close: int = 0  # rows dropped for a non-finite or conflicting close
    resets: int = 0  # times all active levels were invalidated because of missing candles
    swing: SwingDiagnostics = field(default_factory=SwingDiagnostics)


@dataclass
class LiquidityResult:
    levels: pd.DataFrame
    sweeps: pd.DataFrame
    swings: pd.DataFrame
    diagnostics: LiquidityDiagnostics


def format_source_times(times_ms: list[int]) -> str:
    return SOURCE_TIME_SEPARATOR.join(
        time.strftime(SOURCE_TIME_FORMAT, time.gmtime(stamp // 1000)) for stamp in times_ms
    )


def parse_source_times(text: str) -> pd.DatetimeIndex:
    """Formation times of the swings behind a level, from the stored source_times string."""
    parts = [part for part in text.split(SOURCE_TIME_SEPARATOR) if part]
    return pd.to_datetime(parts, format=SOURCE_TIME_FORMAT, utc=True).as_unit("ms")


def empty_levels() -> pd.DataFrame:
    data: dict[str, object] = {
        "level_id": np.array([], dtype="int64"),
        "level_price": np.array([], dtype="float64"),
        "source_count": np.array([], dtype="int64"),
    }
    for name in ("level_time", "creation_time", "end_time"):
        data[name] = from_ms([])
    for name in ("timeframe", "side", "source", "source_times", "status", "end_reason"):
        data[name] = pd.Series([], dtype="str")
    return pd.DataFrame(data)[LEVEL_COLUMNS]


def empty_sweeps() -> pd.DataFrame:
    data: dict[str, object] = {}
    for name in ("timestamp", "sweep_time", "confirmation_time", "level_time", "creation_time"):
        data[name] = from_ms([])
    for name in ("timeframe", "type", "side", "source", "source_times", "status"):
        data[name] = pd.Series([], dtype="str")
    for name in ("level_price", "sweep_price", "close_price", "penetration", "rejection"):
        data[name] = np.array([], dtype="float64")
    for name in ("level_id", "source_count", "bars_since_level"):
        data[name] = np.array([], dtype="int64")
    data["confirmed"] = np.array([], dtype=bool)
    return pd.DataFrame(data)[SWEEP_COLUMNS]


def _nullable_times(values: list[int | None]) -> pd.DatetimeIndex:
    """Epoch ms (None for "not yet") -> UTC datetimes with NaT."""
    stamps = pd.to_datetime(pd.array(values, dtype="Int64"), unit="ms", utc=True)
    return pd.DatetimeIndex(stamps).as_unit("ms")


class _Level:
    __slots__ = (
        "creation_ms",
        "end_ms",
        "end_reason",
        "level_id",
        "level_ms",
        "price",
        "side",
        "source",
        "source_ms",
        "status",
    )

    def __init__(self, level_id, side, source, price, level_ms, creation_ms, source_ms):
        self.level_id = level_id
        self.side = side
        self.source = source
        self.price = price
        self.level_ms = level_ms
        self.creation_ms = creation_ms
        self.source_ms = source_ms
        self.status = ACTIVE
        self.end_ms: int | None = None
        self.end_reason = ""

    def end(self, status: str, reason: str, at_ms: int) -> None:
        self.status, self.end_reason, self.end_ms = status, reason, at_ms


class _Book:
    """ACTIVE levels of one side, ordered so the levels nearest to price are at the end.

    BSL levels are kept by descending price and SSL levels by ascending price, so a candle
    always penetrates a (possibly empty) run of levels at the end of the list.
    """

    def __init__(self, side: str) -> None:
        self.side = side
        self.sign = 1.0 if side == BSL else -1.0
        self.levels: list[_Level] = []
        self.keys: list[float] = []  # -sign * price, ascending

    def add(self, level: _Level) -> None:
        key = -self.sign * level.price
        position = bisect.bisect_right(self.keys, key)
        self.keys.insert(position, key)
        self.levels.insert(position, level)

    def remove(self, level: _Level) -> None:
        position = self.levels.index(level)
        del self.levels[position]
        del self.keys[position]

    def pop_penetrated(self, extreme: float) -> list[_Level]:
        """Remove and return the levels the candle traded through, nearest first."""
        taken = []
        while self.levels and self.sign * (extreme - self.levels[-1].price) > 0:
            taken.append(self.levels.pop())
            self.keys.pop()
        return taken

    def clear(self) -> list[_Level]:
        cleared, self.levels, self.keys = self.levels, [], []
        return cleared

    def nearest_within(self, price: float, tolerance_bps: float) -> _Level | None:
        """The ACTIVE level closest in price to `price` and within tolerance of it.

        On a tie in distance the most recently created level wins.
        """
        position = bisect.bisect_right(self.keys, -self.sign * price)
        best: _Level | None = None
        for neighbour in self.levels[max(position - 1, 0) : position + 1]:
            distance = abs(neighbour.price - price)
            if distance > neighbour.price * tolerance_bps / 10_000:
                continue
            if (
                best is None
                or distance < abs(best.price - price)
                or (distance == abs(best.price - price) and neighbour.level_id > best.level_id)
            ):
                best = neighbour
        return best


def run_liquidity(
    open_ms: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    swings: pd.DataFrame,
    timeframe: str,
    config: LiquidityConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Apply the liquidity rules to sorted, unique, closed candles and their confirmed swings.

    Returns (levels, sweeps, number of gap resets). `swings` needs the columns type, price,
    formation_time and confirmation_time; a swing creates no level before its confirmation_time.
    """
    config = config or LiquidityConfig()
    step = interval_ms(timeframe)
    swings = swings.sort_values(["confirmation_time", "formation_time", "type"], kind="stable")
    swing_conf = to_ms(swings["confirmation_time"]).tolist()
    swing_form = to_ms(swings["formation_time"]).tolist()
    swing_price = swings["price"].tolist()
    swing_is_high = (swings["type"] == HIGH).tolist()
    swing_count = len(swing_conf)

    books = {BSL: _Book(BSL), SSL: _Book(SSL)}
    levels: list[_Level] = []
    sweep_rows: list[tuple] = []
    resets = 0
    cursor = 0
    previous_open: int | None = None

    def add_swing(is_high: bool, price: float, formed_ms: int, confirmed_ms: int) -> None:
        book = books[BSL if is_high else SSL]
        equal = book.nearest_within(price, config.equal_tolerance_bps)
        if equal is None:
            source, level_price, level_ms = (SWING_HIGH if is_high else SWING_LOW), price, formed_ms
            source_ms = [formed_ms]
        else:
            book.remove(equal)
            equal.end(INVALIDATED, REASON_MERGED, confirmed_ms)
            source = EQUAL_HIGH if is_high else EQUAL_LOW
            more_extreme = book.sign * (price - equal.price) > 0
            level_price = price if more_extreme else equal.price
            level_ms = formed_ms if more_extreme else equal.level_ms
            source_ms = [*equal.source_ms, formed_ms]
        level = _Level(
            len(levels), book.side, source, level_price, level_ms, confirmed_ms, source_ms
        )
        levels.append(level)
        book.add(level)

    candles = zip(open_ms.tolist(), high.tolist(), low.tolist(), close.tolist(), strict=True)
    for candle_open, candle_high, candle_low, candle_close in candles:
        closed_at = candle_open + step

        # 1. gap: no level survives missing data, and swings confirmed before it are dropped
        if previous_open is not None and candle_open - previous_open != step:
            for book in books.values():
                for level in book.clear():
                    level.end(INVALIDATED, REASON_GAP, closed_at)
            resets += 1
            while cursor < swing_count and swing_conf[cursor] <= candle_open:
                cursor += 1
        previous_open = candle_open

        # 2. test: buy-side first, then sell-side; nearest level first within a side
        for side, extreme in ((BSL, candle_high), (SSL, candle_low)):
            book = books[side]
            for level in book.pop_penetrated(extreme):
                rejected = book.sign * (level.price - candle_close) > 0
                if not rejected:
                    level.end(INVALIDATED, REASON_CLOSED_THROUGH, closed_at)
                    continue
                level.end(SWEPT, REASON_SWEPT, closed_at)
                sweep_rows.append(
                    (
                        closed_at,
                        candle_open,
                        side,
                        level.source,
                        level.level_id,
                        level.price,
                        level.level_ms,
                        level.creation_ms,
                        len(level.source_ms),
                        format_source_times(level.source_ms),
                        extreme,
                        candle_close,
                        abs(extreme - level.price),
                        abs(level.price - candle_close),
                        (candle_open - level.level_ms) // step,
                    )
                )

        # 3. create: swings confirmed by this close become levels for the next candle
        while cursor < swing_count and swing_conf[cursor] <= closed_at:
            add_swing(
                swing_is_high[cursor], swing_price[cursor], swing_form[cursor], swing_conf[cursor]
            )
            cursor += 1

    return _levels_frame(levels, timeframe), _sweeps_frame(sweep_rows, timeframe), resets


def _levels_frame(levels: list[_Level], timeframe: str) -> pd.DataFrame:
    if not levels:
        return empty_levels()
    return pd.DataFrame(
        {
            "level_id": np.array([level.level_id for level in levels], dtype="int64"),
            "timeframe": timeframe,
            "side": pd.Series([level.side for level in levels], dtype="str"),
            "source": pd.Series([level.source for level in levels], dtype="str"),
            "level_price": np.array([level.price for level in levels], dtype="float64"),
            "level_time": from_ms([level.level_ms for level in levels]),
            "creation_time": from_ms([level.creation_ms for level in levels]),
            "source_count": np.array([len(level.source_ms) for level in levels], dtype="int64"),
            "source_times": pd.Series(
                [format_source_times(level.source_ms) for level in levels], dtype="str"
            ),
            "status": pd.Series([level.status for level in levels], dtype="str"),
            "end_time": _nullable_times([level.end_ms for level in levels]),
            "end_reason": pd.Series([level.end_reason for level in levels], dtype="str"),
        }
    )[LEVEL_COLUMNS]


def _sweeps_frame(rows: list[tuple], timeframe: str) -> pd.DataFrame:
    if not rows:
        return empty_sweeps()
    columns = list(zip(*rows, strict=True))
    closed = from_ms(columns[0])
    return pd.DataFrame(
        {
            "timestamp": closed,
            "sweep_time": from_ms(columns[1]),
            "confirmation_time": closed,
            "timeframe": timeframe,
            "type": SWEEP,
            "side": pd.Series(columns[2], dtype="str"),
            "source": pd.Series(columns[3], dtype="str"),
            "level_id": np.asarray(columns[4], dtype="int64"),
            "level_price": np.asarray(columns[5], dtype="float64"),
            "level_time": from_ms(columns[6]),
            "creation_time": from_ms(columns[7]),
            "source_count": np.asarray(columns[8], dtype="int64"),
            "source_times": pd.Series(columns[9], dtype="str"),
            "sweep_price": np.asarray(columns[10], dtype="float64"),
            "close_price": np.asarray(columns[11], dtype="float64"),
            "penetration": np.asarray(columns[12], dtype="float64"),
            "rejection": np.asarray(columns[13], dtype="float64"),
            "bars_since_level": np.asarray(columns[14], dtype="int64"),
            "status": SWEPT,
            "confirmed": True,
        }
    )[SWEEP_COLUMNS]


def levels_as_of(levels: pd.DataFrame, as_of_ms: int) -> pd.DataFrame:
    """The level table as it was known at `as_of_ms`.

    Levels created later are removed, and levels that ended later are shown as still ACTIVE.
    """
    known = levels.loc[to_ms(levels["creation_time"]) <= as_of_ms].reset_index(drop=True)
    cutoff = pd.Timestamp(as_of_ms, unit="ms", tz="UTC")
    not_yet_ended = known["end_time"] > cutoff
    known.loc[not_yet_ended, "status"] = ACTIVE
    known.loc[not_yet_ended, "end_reason"] = ""
    known.loc[not_yet_ended, "end_time"] = pd.NaT
    return known


def _drop_untrusted_closes(candles: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove rows whose close is non-finite or whose timestamp has conflicting closes."""
    close = candles["close"].to_numpy(dtype="float64")
    open_ms = to_ms(candles["open_time"])
    distinct = pd.DataFrame({"open_ms": open_ms, "close": close}).drop_duplicates()
    conflicting = distinct.loc[distinct["open_ms"].duplicated(keep=False), "open_ms"].unique()
    bad = ~np.isfinite(close) | np.isin(open_ms, conflicting)
    return candles.loc[~bad], int(bad.sum())


def detect_liquidity(
    candles: pd.DataFrame,
    timeframe: str,
    swing_config: SwingConfig | None = None,
    config: LiquidityConfig | None = None,
    *,
    as_of_ms: int | None = None,
) -> LiquidityResult:
    """Detect liquidity levels and sweeps on one timeframe.

    candles: closed candles of `timeframe` with open_time, high, low and close.
    as_of_ms: optional "now". Candles not closed by then are ignored.

    Swings are detected from the same candles, so swings and liquidity cannot disagree. Candles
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

    levels, sweeps, resets = run_liquidity(
        open_ms, high, low, close, swing_result.swings, timeframe, config
    )
    diagnostics = LiquidityDiagnostics(
        candles_used=len(open_ms),
        swings_used=len(swing_result.swings),
        invalid_close=invalid_close,
        resets=resets,
        swing=swing_result.diagnostics,
    )
    return LiquidityResult(levels, sweeps, swing_result.swings, diagnostics)


def count_liquidity(levels: pd.DataFrame, sweeps: pd.DataFrame) -> dict[str, int]:
    """Summary counts of levels (by status and end reason) and sweeps (by side and source)."""
    counts = {"levels": len(levels)}
    for status in (ACTIVE, SWEPT, INVALIDATED):
        counts[f"levels_{status}"] = int((levels["status"] == status).sum())
    for reason in (REASON_CLOSED_THROUGH, REASON_MERGED, REASON_GAP):
        counts[f"invalidated_{reason}"] = int((levels["end_reason"] == reason).sum())
    counts["sweeps"] = len(sweeps)
    for side in (BSL, SSL):
        counts[f"sweeps_{side}"] = int((sweeps["side"] == side).sum())
    for source in (SWING_HIGH, SWING_LOW, EQUAL_HIGH, EQUAL_LOW):
        counts[f"sweeps_{source}"] = int((sweeps["source"] == source).sum())
    return counts


# --- storage: data/features/liquidity/, separate from candles, swings and structure -------------


def liquidity_dir(features_dir: Path, symbol: str, timeframe: str) -> Path:
    return Path(features_dir) / "liquidity" / f"symbol={symbol}" / f"timeframe={timeframe}"


def read_liquidity_meta(features_dir: Path, symbol: str, timeframe: str) -> dict | None:
    return read_swings_meta(liquidity_dir(features_dir, symbol, timeframe) / SWEEPS_FILE)


def read_sweeps(
    features_dir: Path, symbol: str, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Read stored sweeps. With as_of_ms, return only sweeps already known at that instant."""
    path = liquidity_dir(features_dir, symbol, timeframe) / SWEEPS_FILE
    if not path.exists():
        return empty_sweeps()
    sweeps = pq.read_table(path).to_pandas()
    if as_of_ms is not None:
        sweeps = sweeps.loc[to_ms(sweeps["timestamp"]) <= as_of_ms].reset_index(drop=True)
    return sweeps


def read_levels(
    features_dir: Path, symbol: str, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Read stored levels. With as_of_ms, return the level table as it was known then."""
    path = liquidity_dir(features_dir, symbol, timeframe) / LEVELS_FILE
    if not path.exists():
        return empty_levels()
    levels = pq.read_table(path).to_pandas()
    return levels if as_of_ms is None else levels_as_of(levels, as_of_ms)


def liquidity_config_for(settings: Settings, timeframe: str) -> LiquidityConfig:
    """Settings for one timeframe: the global tolerance unless the timeframe overrides it."""
    base = settings.features.liquidity
    return LiquidityConfig(
        equal_tolerance_bps=base.overrides.get(timeframe, base.equal_tolerance_bps)
    )


def compute_liquidity(
    settings: Settings,
    timeframe: str,
    swing_config: SwingConfig | None = None,
    config: LiquidityConfig | None = None,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> LiquidityResult:
    """Detect liquidity from the candle store, optionally limited to [start_ms, end_ms).

    Levels can stay active for a long time, so the engine always runs from the first stored
    candle; the output is then cut to the range (sweeps by their sweep candle's open time, levels
    by their creation time). A ranged run therefore equals the full run cut to the same range.
    Candles at or after end_ms are never loaded.
    """
    swing_config = swing_config or swing_config_for(settings, timeframe)
    config = config or liquidity_config_for(settings, timeframe)
    candles = read_candles(settings.paths.candles_dir, settings.symbol, timeframe, end_ms=end_ms)
    result = detect_liquidity(candles, timeframe, swing_config, config)
    if start_ms is not None:
        keep = to_ms(result.sweeps["sweep_time"]) >= start_ms
        result.sweeps = result.sweeps.loc[keep].reset_index(drop=True)
        keep = to_ms(result.levels["creation_time"]) > start_ms
        result.levels = result.levels.loc[keep].reset_index(drop=True)
    return result


def build_liquidity(
    settings: Settings,
    timeframe: str,
    swing_config: SwingConfig | None = None,
    config: LiquidityConfig | None = None,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    save: bool = True,
) -> tuple[LiquidityResult, Path]:
    """Compute liquidity for one timeframe and store it under data/features/liquidity/.

    Writes levels.parquet and sweeps.parquet. The stored files reflect the last run. Candle,
    swing and structure files are never written.
    """
    swing_config = swing_config or swing_config_for(settings, timeframe)
    config = config or liquidity_config_for(settings, timeframe)
    result = compute_liquidity(
        settings, timeframe, swing_config, config, start_ms=start_ms, end_ms=end_ms
    )
    directory = liquidity_dir(settings.paths.features_dir, settings.symbol, timeframe)
    if save:
        meta = {
            "definition_version": DEFINITION_VERSION,
            "swing_definition_version": SWING_DEFINITION_VERSION,
            "symbol": settings.symbol,
            "timeframe": timeframe,
            "left_bars": swing_config.left_bars,
            "right_bars": swing_config.right_bars,
            **asdict(config),
            "range_start_ms": start_ms,
            "range_end_ms": end_ms,
            "counts": count_liquidity(result.levels, result.sweeps),
            "diagnostics": asdict(result.diagnostics),
        }
        write_swings(result.levels, directory / LEVELS_FILE, meta)
        write_swings(result.sweeps, directory / SWEEPS_FILE, meta)
    return result, directory

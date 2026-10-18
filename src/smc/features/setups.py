"""Deterministic setup candidates: structure breaks paired with the zones left in their leg.

A SETUP is a combination of already-known features. It is not a trade: nothing here models a
fill, a stop, a target hit or a result.

Inputs are the locked Phase 2-6 engines, run on the same trusted candles in one pass: structure
events, liquidity levels and sweeps, fair value gaps and order blocks. One timeframe at a time;
timeframes are never mixed.

Family STRUCTURE_LEG
--------------------
Anchor      a BOS or CHOCH structure event (never INTERNAL_BREAK), known at T, the close of
            its break candle c. Bullish anchor -> LONG, bearish anchor -> SHORT.
Leg         the candles from the broken level's formation candle through c, both included.
Zone        an FVG or OB of the anchor's direction
              - whose defining candles all lie inside the leg,
              - that was created at or before T,
              - that is still open as known at T (not FILLED / INVALIDATED),
              - whose near edge is not beyond the anchor close (LONG: upper <= close[c]),
              - and that leaves strictly positive risk against the stop level.
Rows        one per anchor x qualifying zone; zones are never ranked or merged. An anchor with
            no qualifying zone gives exactly one row with zone_type NONE.
Sweeps      metadata: sweeps of the opposite side (sell-side for LONG) whose sweep candle is in
            the leg.
Entry       LIMIT_NEAR_EDGE: a hypothetical limit at the zone's near edge (LONG: upper).
Stop        the protected level created by the anchor event, unchanged.
Target      metadata: the nearest ACTIVE liquidity level on the profit side beyond the anchor
            close, as known at T. None is fine.
R:R         LONG (target - entry) / (entry - sl);  SHORT (entry - target) / (sl - entry).

Everything above is fixed at T from information known at T and never changes afterwards.

Lifecycle, at the close of every later candle, in order
--------------------------------------------------------
1. Gap. A missing candle cancels every pending setup (CANCELLED, reason GAP).
2. Update setups created at earlier closes: ENTRY_TOUCHED when a candle trades at the entry
   price (LONG: low <= entry), ENTRY_THROUGH when one trades strictly beyond it (low < entry).
   If the touch candle also reaches the stop level, sl_reached_on_entry_candle is set; the
   order of trades inside a candle is unknown and nothing is resolved.
3. If this candle is an anchor: every setup still PENDING is CANCELLED (reason SUPERSEDED),
   then the new anchor's rows are created. They are first tested by the next candle.

ENTRY_TOUCHED is not a fill, and it is the last status this phase assigns. A touched setup is
still watched for a trade-through until the next anchor or gap. There is no time expiry and no
reactivation.

Availability (no look-ahead)
----------------------------
A setup exists from its creation_time T. Each CREATED event carries the complete immutable
snapshot, so `setups_as_of` rebuilds the table at any earlier instant from the event log alone.
"""

from __future__ import annotations

import bisect
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from smc.config import Settings
from smc.features import fvg as fvg_engine
from smc.features import liquidity as liquidity_engine
from smc.features import ob as ob_engine
from smc.features import structure as structure_engine
from smc.features.fvg import FvgConfig, detect_fvg, fvg_config_for
from smc.features.liquidity import LiquidityConfig, detect_liquidity, liquidity_config_for
from smc.features.ob import detect_ob, prepare_ob_candles
from smc.features.structure import detect_structure
from smc.features.swings import (
    DEFINITION_VERSION as SWING_DEFINITION_VERSION,
)
from smc.features.swings import (
    SwingConfig,
    read_swings_meta,
    swing_config_for,
    write_swings,
)
from smc.store.parquet import read_candles
from smc.timeutils import from_ms, interval_ms, to_ms

STRUCTURE_LEG = "STRUCTURE_LEG"
LONG = "LONG"
SHORT = "SHORT"

ZONE_FVG = "FVG"
ZONE_OB = "OB"
ZONE_NONE = "NONE"

ENTRY_LIMIT_NEAR_EDGE = "LIMIT_NEAR_EDGE"
ENTRY_NONE = "NONE"

PENDING = "PENDING"
ENTRY_TOUCHED = "ENTRY_TOUCHED"
CANCELLED = "CANCELLED"
NO_ZONE = "NO_ZONE"

CREATED = "CREATED"
ENTRY_THROUGH = "ENTRY_THROUGH"

REASON_SUPERSEDED = "SUPERSEDED"
REASON_GAP = "GAP"

# Bump when the rules above change, so files stored under older rules are detectable.
DEFINITION_VERSION = 1

SETUPS_FILE = "setups.parquet"
EVENTS_FILE = "events.parquet"

_TIME = "datetime64[ms, UTC]"
# Columns fixed at creation, with their dtypes in the setup table.
IMMUTABLE_DTYPES = {
    "setup_id": "int64",
    "anchor_id": "int64",
    "timestamp": _TIME,
    "creation_time": _TIME,
    "timeframe": "str",
    "direction": "str",
    "setup_family": "str",
    "confirmation_event": "str",
    "anchor_break_time": _TIME,
    "prior_trend": "str",
    "leg_start_time": _TIME,
    "has_sweep": "bool",
    "sweep_count": "int64",
    "sweep_time": _TIME,
    "sweep_level_price": "float64",
    "sweep_level_id": "Int64",
    "fvg_count": "int64",
    "ob_count": "int64",
    "zone_type": "str",
    "zone_source_id": "Int64",
    "zone_creation_time": _TIME,
    "zone_lower": "float64",
    "zone_upper": "float64",
    "zone_status_at_creation": "str",
    "zone_penetration_at_creation": "float64",
    "entry_model": "str",
    "entry_price": "float64",
    "reference_price": "float64",
    "sl_price": "float64",
    "risk": "float64",
    "target_price": "float64",
    "target_level_id": "Int64",
    "rr": "float64",
}
LIFECYCLE_DTYPES = {
    "status": "str",
    "entry_touch_time": _TIME,
    "entry_through_time": _TIME,
    "bars_to_entry": "Int64",
    "sl_reached_on_entry_candle": "bool",
    "end_time": _TIME,
    "end_reason": "str",
}
SETUP_DTYPES = {**IMMUTABLE_DTYPES, **LIFECYCLE_DTYPES}
SETUP_COLUMNS = list(SETUP_DTYPES)

# Every event row; snapshot columns are filled on CREATED rows only, hence nullable.
_SNAPSHOT_COLUMNS = [name for name in IMMUTABLE_DTYPES if name not in ("setup_id", "timestamp")]
_NULLABLE = {"int64": "Int64", "bool": "boolean"}
EVENT_DTYPES = {
    "timestamp": _TIME,
    "setup_id": "int64",
    "event": "str",
    "price": "float64",
    "sl_reached": "boolean",
    "end_reason": "str",
    **{
        name: _NULLABLE.get(IMMUTABLE_DTYPES[name], IMMUTABLE_DTYPES[name])
        for name in _SNAPSHOT_COLUMNS
    },
}
EVENT_COLUMNS = list(EVENT_DTYPES)

_FAR = np.iinfo("int64").max


@dataclass
class SetupDiagnostics:
    candles_used: int = 0
    anchors: int = 0
    resets: int = 0  # gaps at which pending setups were cancelled
    zones_rejected_beyond_close: int = 0  # near edge already beyond the anchor close
    zones_rejected_risk: int = 0  # entry not strictly on the right side of the stop level
    candle_checks: dict = field(default_factory=dict)


@dataclass
class SetupResult:
    setups: pd.DataFrame
    events: pd.DataFrame
    diagnostics: SetupDiagnostics
    # the feature tables the setups were built from, exactly as the locked engines produced them
    features: dict[str, pd.DataFrame] = field(default_factory=dict)


def _empty(dtypes: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series([], dtype=dtype) for name, dtype in dtypes.items()})


def empty_setups() -> pd.DataFrame:
    return _empty(SETUP_DTYPES)


def empty_events() -> pd.DataFrame:
    return _empty(EVENT_DTYPES)


def _ms_or_far(times: pd.Series) -> np.ndarray:
    """Epoch ms, with "not yet" (NaT) mapped beyond every real time."""
    filled = times.fillna(pd.Timestamp(0, tz="UTC"))
    return np.where(times.isna().to_numpy(), _FAR, to_ms(filled))


def _times(values: list[int | None]) -> pd.DatetimeIndex:
    stamps = pd.to_datetime(pd.array(values, dtype="Int64"), unit="ms", utc=True)
    return pd.DatetimeIndex(stamps).as_unit("ms")


class _Zones:
    """FVG or OB zones of one kind, indexed for "what was known at T" queries."""

    def __init__(
        self,
        table: pd.DataFrame,
        events: pd.DataFrame,
        *,
        kind: str,
        id_column: str,
        first_candle_column: str,
        percentage_column: str,
        touched_status: str,
        bullish_label: str,
    ) -> None:
        self.kind = kind
        self.touched_status = touched_status
        self.by_direction: dict[bool, dict[str, np.ndarray]] = {}
        for bullish in (True, False):
            keep = (table["direction"] == bullish_label).to_numpy() == bullish
            part = table.loc[keep]
            self.by_direction[bullish] = {
                "id": part[id_column].to_numpy(dtype="int64"),
                "created": to_ms(part["creation_time"]),
                "first_candle": to_ms(part[first_candle_column]),
                "lower": part["lower_price"].to_numpy(dtype="float64"),
                "upper": part["upper_price"].to_numpy(dtype="float64"),
                "touched": _ms_or_far(part["first_touch_time"]),
                "ended": _ms_or_far(part["end_time"]),
            }
        # per-zone event history, for the penetration known at a given time
        order = np.argsort(events[id_column].to_numpy(dtype="int64"), kind="stable")
        self._event_ids = events[id_column].to_numpy(dtype="int64")[order]
        self._event_ms = to_ms(events["timestamp"])[order]
        self._event_pct = events[percentage_column].to_numpy(dtype="float64")[order]

    def known_in_leg(self, bullish: bool, leg_start_ms: int, known_at_ms: int) -> np.ndarray:
        """Positions of zones fully inside the leg, created by known_at and still open then."""
        zones = self.by_direction[bullish]
        low = int(np.searchsorted(zones["created"], leg_start_ms, side="right"))
        high = int(np.searchsorted(zones["created"], known_at_ms, side="right"))
        if high <= low:
            return np.array([], dtype="int64")
        inside = zones["first_candle"][low:high] >= leg_start_ms
        still_open = zones["ended"][low:high] > known_at_ms
        return np.nonzero(inside & still_open)[0] + low

    def state_at(self, bullish: bool, position: int, known_at_ms: int) -> tuple[str, float]:
        """(status, penetration %) of one open zone as known at known_at_ms."""
        zones = self.by_direction[bullish]
        if zones["touched"][position] > known_at_ms:
            return "ACTIVE", 0.0
        zone_id = zones["id"][position]
        first = int(np.searchsorted(self._event_ids, zone_id, side="left"))
        last = int(np.searchsorted(self._event_ids, zone_id, side="right"))
        upto = int(np.searchsorted(self._event_ms[first:last], known_at_ms, side="right"))
        return self.touched_status, float(self._event_pct[first + upto - 1])


class _ActiveLevels:
    """Liquidity levels active "as known at T", advanced forward in time."""

    def __init__(self, levels: pd.DataFrame) -> None:
        self._id = levels["level_id"].to_numpy(dtype="int64")
        self._price = levels["level_price"].to_numpy(dtype="float64")
        self._buy_side = (levels["side"] == liquidity_engine.BSL).to_numpy()
        created = to_ms(levels["creation_time"])
        ended = _ms_or_far(levels["end_time"])
        self._created = sorted(zip(created.tolist(), range(len(levels)), strict=True))
        self._ended = sorted(zip(ended.tolist(), range(len(levels)), strict=True))
        self._next_created = self._next_ended = 0
        # buy-side levels by ascending price, sell-side by descending price; ties by level id
        self._keys: dict[bool, list[tuple[float, int]]] = {True: [], False: []}

    def _key(self, row: int) -> tuple[float, int]:
        sign = 1.0 if self._buy_side[row] else -1.0
        return sign * float(self._price[row]), int(self._id[row])

    def advance(self, known_at_ms: int) -> None:
        while (
            self._next_created < len(self._created)
            and self._created[self._next_created][0] <= known_at_ms
        ):
            row = self._created[self._next_created][1]
            bisect.insort(self._keys[bool(self._buy_side[row])], self._key(row))
            self._next_created += 1
        while (
            self._next_ended < len(self._ended) and self._ended[self._next_ended][0] <= known_at_ms
        ):
            row = self._ended[self._next_ended][1]
            keys = self._keys[bool(self._buy_side[row])]
            position = bisect.bisect_left(keys, self._key(row))
            if position < len(keys) and keys[position] == self._key(row):
                del keys[position]
            self._next_ended += 1

    def nearest_beyond(self, long: bool, price: float) -> tuple[float, int] | None:
        """Nearest active level strictly beyond `price` on the profit side (lowest id on a tie)."""
        keys = self._keys[long]
        signed = price if long else -price
        position = bisect.bisect_right(keys, (signed, _FAR))
        if position >= len(keys):
            return None
        key, level_id = keys[position]
        return (key if long else -key), level_id


def run_setups(
    open_ms: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    structure: pd.DataFrame,
    sweeps: pd.DataFrame,
    levels: pd.DataFrame,
    fvg: pd.DataFrame,
    fvg_events: pd.DataFrame,
    ob: pd.DataFrame,
    ob_events: pd.DataFrame,
    timeframe: str,
) -> tuple[pd.DataFrame, pd.DataFrame, SetupDiagnostics]:
    """Build setups from trusted candles and the feature tables computed from those candles.

    Returns (setup table, event log, diagnostics). Every feature table must come from one run
    of its engine over the same candles.
    """
    step = interval_ms(timeframe)
    diag = SetupDiagnostics(candles_used=len(open_ms))
    times, highs, lows = open_ms.tolist(), high.tolist(), low.tolist()

    anchors = structure[structure["type"].isin([structure_engine.BOS, structure_engine.CHOCH])]
    anchor_at = to_ms(anchors["timestamp"]).tolist()
    anchor_break = to_ms(anchors["break_time"]).tolist()
    anchor_leg = to_ms(anchors["broken_swing_time"]).tolist()
    anchor_long = (anchors["direction"] == structure_engine.BULLISH).tolist()
    anchor_type = anchors["type"].tolist()
    anchor_prior = anchors["prior_trend"].tolist()
    anchor_stop = anchors["protected_price"].tolist()
    anchor_close = anchors["break_price"].tolist()
    diag.anchors = len(anchor_at)
    anchors_closing_at: dict[int, list[int]] = {}
    for anchor_id, closed in enumerate(anchor_at):
        anchors_closing_at.setdefault(closed, []).append(anchor_id)

    zone_books = [
        _Zones(
            fvg,
            fvg_events,
            kind=ZONE_FVG,
            id_column="fvg_id",
            first_candle_column="source_candle_1_time",
            percentage_column="fill_percentage",
            touched_status=fvg_engine.PARTIALLY_FILLED,
            bullish_label=fvg_engine.BULLISH,
        ),
        _Zones(
            ob,
            ob_events,
            kind=ZONE_OB,
            id_column="ob_id",
            first_candle_column="source_candle_time",
            percentage_column="penetration_percentage",
            touched_status=ob_engine.MITIGATED,
            bullish_label=ob_engine.BULLISH,
        ),
    ]
    active_levels = _ActiveLevels(levels)
    sweep_side = {}
    for buy_side in (True, False):
        part = sweeps.loc[(sweeps["side"] == liquidity_engine.BSL).to_numpy() == buy_side]
        sweep_side[buy_side] = (
            to_ms(part["sweep_time"]),
            part["level_price"].to_numpy(dtype="float64"),
            part["level_id"].to_numpy(dtype="int64"),
        )

    rows: dict[str, list] = {name: [] for name in IMMUTABLE_DTYPES}
    status: list[str] = []
    touch: list[int | None] = []
    through: list[int | None] = []
    stop_reached: list[bool] = []
    end: list[int | None] = []
    end_reason: list[str] = []
    is_long: list[bool] = []
    entry: list[float] = []
    stop: list[float] = []
    lifecycle: list[tuple] = []  # (sequence, timestamp, setup_id, event, price, sl flag, reason)
    created_sequence: list[int] = []
    sequence = 0
    watched: list[int] = []  # setups of the current anchor that still need candle updates

    def create_rows(anchor_id: int, known_at: int) -> None:
        nonlocal sequence
        long = anchor_long[anchor_id]
        leg_start, close_price = anchor_leg[anchor_id], anchor_close[anchor_id]
        stop_price = anchor_stop[anchor_id]

        # sweep metadata: sweeps of the opposite side with their sweep candle inside the leg
        sweep_ms, sweep_price, sweep_level = sweep_side[not long]
        first = int(np.searchsorted(sweep_ms, leg_start, side="left"))
        last = int(np.searchsorted(sweep_ms, anchor_break[anchor_id], side="right"))
        sweep_count = last - first
        latest = None
        if sweep_count:
            # the most recent sweep candle; if it swept several levels, the first one listed
            latest = int(np.searchsorted(sweep_ms, sweep_ms[last - 1], side="left"))

        active_levels.advance(known_at)
        target = active_levels.nearest_beyond(long, close_price)

        zones: list[tuple] = []
        counts = {ZONE_FVG: 0, ZONE_OB: 0}
        for book in zone_books:
            data = book.by_direction[long]
            for position in book.known_in_leg(long, leg_start, known_at).tolist():
                near = float(data["upper"][position] if long else data["lower"][position])
                if (near > close_price) if long else (near < close_price):
                    diag.zones_rejected_beyond_close += 1
                    continue
                risk = near - stop_price if long else stop_price - near
                if not risk > 0:
                    diag.zones_rejected_risk += 1
                    continue
                zone_status, penetration = book.state_at(long, position, known_at)
                counts[book.kind] += 1
                zones.append((book.kind, data, position, near, risk, zone_status, penetration))
        if not zones:
            zones.append((ZONE_NONE, None, None, float("nan"), float("nan"), "", float("nan")))

        for kind, data, position, near, risk, zone_status, penetration in zones:
            setup_id = len(status)
            has_zone = kind != ZONE_NONE
            reward = None
            if target is not None and has_zone:
                reward = (target[0] - near) if long else (near - target[0])
            values = {
                "setup_id": setup_id,
                "anchor_id": anchor_id,
                "timestamp": known_at,
                "creation_time": known_at,
                "timeframe": timeframe,
                "direction": LONG if long else SHORT,
                "setup_family": STRUCTURE_LEG,
                "confirmation_event": anchor_type[anchor_id],
                "anchor_break_time": anchor_break[anchor_id],
                "prior_trend": anchor_prior[anchor_id],
                "leg_start_time": leg_start,
                "has_sweep": sweep_count > 0,
                "sweep_count": sweep_count,
                "sweep_time": None if latest is None else int(sweep_ms[latest]),
                "sweep_level_price": float("nan") if latest is None else float(sweep_price[latest]),
                "sweep_level_id": None if latest is None else int(sweep_level[latest]),
                "fvg_count": counts[ZONE_FVG],
                "ob_count": counts[ZONE_OB],
                "zone_type": kind,
                "zone_source_id": int(data["id"][position]) if has_zone else None,
                "zone_creation_time": int(data["created"][position]) if has_zone else None,
                "zone_lower": float(data["lower"][position]) if has_zone else float("nan"),
                "zone_upper": float(data["upper"][position]) if has_zone else float("nan"),
                "zone_status_at_creation": zone_status,
                "zone_penetration_at_creation": penetration,
                "entry_model": ENTRY_LIMIT_NEAR_EDGE if has_zone else ENTRY_NONE,
                "entry_price": near,
                "reference_price": close_price,
                "sl_price": stop_price,
                "risk": risk,
                "target_price": float("nan") if target is None else target[0],
                "target_level_id": None if target is None else target[1],
                "rr": float("nan") if reward is None else reward / risk,
            }
            for name, value in values.items():
                rows[name].append(value)
            status.append(PENDING if has_zone else NO_ZONE)
            touch.append(None)
            through.append(None)
            stop_reached.append(False)
            end.append(None)
            end_reason.append("")
            is_long.append(long)
            entry.append(near)
            stop.append(stop_price)
            created_sequence.append(sequence)
            sequence += 1
            if has_zone:
                watched.append(setup_id)

    for index, candle_open in enumerate(times):
        closed_at = candle_open + step

        # 1. gap: no pending setup survives missing data
        if index and candle_open - times[index - 1] != step:
            for setup_id in watched:
                if status[setup_id] == PENDING:
                    status[setup_id], end[setup_id] = CANCELLED, closed_at
                    end_reason[setup_id] = REASON_GAP
                    lifecycle.append(
                        (sequence, closed_at, setup_id, CANCELLED, float("nan"), None, REASON_GAP)
                    )
                    sequence += 1
            watched = []
            diag.resets += 1

        # 2. update setups created at earlier closes, in setup order
        if watched:
            candle_high, candle_low = highs[index], lows[index]
            still_watched = []
            for setup_id in watched:
                long = is_long[setup_id]
                extreme = candle_low if long else candle_high
                price = entry[setup_id]
                if status[setup_id] == PENDING and (extreme <= price if long else extreme >= price):
                    status[setup_id], touch[setup_id] = ENTRY_TOUCHED, closed_at
                    level = stop[setup_id]
                    stop_reached[setup_id] = extreme <= level if long else extreme >= level
                    lifecycle.append(
                        (
                            sequence,
                            closed_at,
                            setup_id,
                            ENTRY_TOUCHED,
                            extreme,
                            stop_reached[setup_id],
                            "",
                        )
                    )
                    sequence += 1
                if status[setup_id] == ENTRY_TOUCHED and (
                    extreme < price if long else extreme > price
                ):
                    through[setup_id] = closed_at
                    lifecycle.append(
                        (sequence, closed_at, setup_id, ENTRY_THROUGH, extreme, None, "")
                    )
                    sequence += 1
                    continue  # nothing left to record for this setup
                still_watched.append(setup_id)
            watched = still_watched

        # 3. a BOS / CHoCH closes here: supersede what is still pending, then create new rows
        for anchor_id in anchors_closing_at.get(closed_at, ()):
            for setup_id in watched:
                if status[setup_id] == PENDING:
                    status[setup_id], end[setup_id] = CANCELLED, closed_at
                    end_reason[setup_id] = REASON_SUPERSEDED
                    lifecycle.append(
                        (
                            sequence,
                            closed_at,
                            setup_id,
                            CANCELLED,
                            float("nan"),
                            None,
                            REASON_SUPERSEDED,
                        )
                    )
                    sequence += 1
            watched = []
            create_rows(anchor_id, closed_at)

    if not status:
        return empty_setups(), empty_events(), diag

    snapshot = _snapshot_frame(rows)
    created_at = np.asarray(rows["creation_time"], dtype="int64")
    setups = _with_lifecycle(snapshot, created_at, status, touch, through, stop_reached, end,
                             end_reason, step)
    events = _events_frame(snapshot, created_sequence, lifecycle)
    return setups, events, diag


def _snapshot_frame(rows: dict[str, list]) -> pd.DataFrame:
    """The immutable columns, typed as in the setup table."""
    data: dict[str, object] = {}
    for name, dtype in IMMUTABLE_DTYPES.items():
        values = rows[name]
        if dtype == _TIME:
            data[name] = _times(values)
        elif dtype == "Int64":
            data[name] = pd.array(values, dtype="Int64")
        else:
            data[name] = pd.Series(values, dtype=dtype)
    return pd.DataFrame(data)


def _with_lifecycle(
    snapshot: pd.DataFrame,
    created_ms: np.ndarray,
    status,
    touch_ms,
    through_ms,
    stop_reached,
    end_ms,
    end_reason,
    step: int,
) -> pd.DataFrame:
    touched = pd.array(touch_ms, dtype="Int64")
    table = snapshot.copy()
    table["status"] = pd.Series(list(status), dtype="str")
    table["entry_touch_time"] = _times(touched)
    table["entry_through_time"] = _times(pd.array(through_ms, dtype="Int64"))
    table["bars_to_entry"] = (touched - created_ms) // step
    table["sl_reached_on_entry_candle"] = np.asarray(stop_reached, dtype=bool)
    table["end_time"] = _times(pd.array(end_ms, dtype="Int64"))
    table["end_reason"] = pd.Series(list(end_reason), dtype="str")
    return table[SETUP_COLUMNS].astype(SETUP_DTYPES)


def _events_frame(
    snapshot: pd.DataFrame, created_sequence: list[int], lifecycle: list[tuple]
) -> pd.DataFrame:
    created = snapshot[["setup_id", *_SNAPSHOT_COLUMNS]].copy()
    created["timestamp"] = snapshot["creation_time"].to_numpy()
    created["event"] = CREATED
    created["price"] = float("nan")
    created["sl_reached"] = pd.array([pd.NA] * len(created), dtype="boolean")
    created["end_reason"] = ""
    created["_sequence"] = created_sequence
    parts = [created.astype({**EVENT_DTYPES, "_sequence": "int64"})]
    if lifecycle:
        columns = list(zip(*lifecycle, strict=True))
        later = pd.DataFrame(
            {
                "_sequence": np.asarray(columns[0], dtype="int64"),
                "timestamp": from_ms(columns[1]),
                "setup_id": np.asarray(columns[2], dtype="int64"),
                "event": pd.Series(columns[3], dtype="str"),
                "price": np.asarray(columns[4], dtype="float64"),
                "sl_reached": pd.array(columns[5], dtype="boolean"),
                "end_reason": pd.Series(columns[6], dtype="str"),
            }
        )
        for name in _SNAPSHOT_COLUMNS:
            later[name] = pd.Series([None] * len(later), dtype=EVENT_DTYPES[name])
        parts.append(later.astype({**EVENT_DTYPES, "_sequence": "int64"}))
    events = pd.concat(parts, ignore_index=True).sort_values("_sequence", kind="stable")
    return events[EVENT_COLUMNS].astype(EVENT_DTYPES).reset_index(drop=True)


def setups_as_of(events: pd.DataFrame, as_of_ms: int) -> pd.DataFrame:
    """The setup table exactly as it was known at `as_of_ms`, rebuilt from the event log alone.

    Immutable fields come from each setup's CREATED event; lifecycle fields from the events with
    timestamp <= as_of_ms. Setups created later do not appear.
    """
    past = events.loc[to_ms(events["timestamp"]) <= as_of_ms]
    created = past.loc[past["event"] == CREATED]
    if created.empty:
        return empty_setups()
    snapshot = created[["setup_id", "timestamp", *_SNAPSHOT_COLUMNS]].reset_index(drop=True)
    snapshot = snapshot[list(IMMUTABLE_DTYPES)].astype(IMMUTABLE_DTYPES)
    ids = snapshot["setup_id"]
    step = interval_ms(snapshot["timeframe"].iloc[0])

    def first(kind: str) -> pd.DataFrame:
        return past.loc[past["event"] == kind].drop_duplicates("setup_id").set_index("setup_id")

    touched, went_through, cancelled = first(ENTRY_TOUCHED), first(ENTRY_THROUGH), first(CANCELLED)

    def time_of(frame: pd.DataFrame) -> list[int | None]:
        stamps = pd.Series(to_ms(frame["timestamp"]), index=frame.index).reindex(ids)
        return [None if pd.isna(value) else int(value) for value in stamps]

    touch_ms, end_ms = time_of(touched), time_of(cancelled)
    status = np.where(
        (snapshot["entry_model"] == ENTRY_NONE).to_numpy(),
        NO_ZONE,
        np.where(
            [value is not None for value in end_ms],
            CANCELLED,
            np.where([value is not None for value in touch_ms], ENTRY_TOUCHED, PENDING),
        ),
    )
    return _with_lifecycle(
        snapshot,
        to_ms(snapshot["creation_time"]),
        status,
        touch_ms,
        time_of(went_through),
        touched["sl_reached"].reindex(ids).fillna(False).to_numpy(dtype=bool),
        end_ms,
        cancelled["end_reason"].reindex(ids).fillna("").to_numpy(),
        step,
    )


def detect_setups(
    candles: pd.DataFrame,
    timeframe: str,
    swing_config: SwingConfig | None = None,
    liquidity_config: LiquidityConfig | None = None,
    fvg_config: FvgConfig | None = None,
    *,
    as_of_ms: int | None = None,
) -> SetupResult:
    """Run the locked Phase 2-6 engines on the candles and build setups from their output.

    candles: closed candles of `timeframe` with open_time, open, high, low and close.
    as_of_ms: optional "now". Candles not closed by then are ignored.

    The candles are reduced to the trusted ones first, so every engine sees the same series.
    """
    open_ms, open_, high, low, close, checks = prepare_ob_candles(
        candles, timeframe, as_of_ms=as_of_ms
    )
    trusted = pd.DataFrame(
        {"open_time": from_ms(open_ms), "open": open_, "high": high, "low": low, "close": close}
    )
    structure = detect_structure(trusted, timeframe, swing_config)
    liquidity = detect_liquidity(trusted, timeframe, swing_config, liquidity_config)
    gaps = detect_fvg(trusted, timeframe, fvg_config)
    blocks = detect_ob(trusted, timeframe)

    setups, events, diag = run_setups(
        open_ms,
        high,
        low,
        structure.events,
        liquidity.sweeps,
        liquidity.levels,
        gaps.fvg,
        gaps.events,
        blocks.ob,
        blocks.events,
        timeframe,
    )
    diag.candle_checks = asdict(checks)
    features = {
        "structure": structure.events,
        "swings": structure.swings,
        "sweeps": liquidity.sweeps,
        "levels": liquidity.levels,
        "fvg": gaps.fvg,
        "fvg_events": gaps.events,
        "ob": blocks.ob,
        "ob_events": blocks.events,
    }
    return SetupResult(setups, events, diag, features)


def count_setups(setups: pd.DataFrame) -> dict[str, float | None]:
    """Feature-distribution diagnostics for one setup table. Not a measure of profitability."""

    def median(values: pd.Series) -> float | None:
        values = values.dropna()
        return float(values.median()) if len(values) else None

    with_zone = setups[setups["zone_type"] != ZONE_NONE]
    counts: dict[str, float | None] = {
        "setups": len(setups),
        "anchors": int(setups["anchor_id"].nunique()),
    }
    for name in (LONG, SHORT):
        counts[name] = int((setups["direction"] == name).sum())
    per_anchor = setups.drop_duplicates("anchor_id")
    for name in (structure_engine.BOS, structure_engine.CHOCH):
        counts[f"anchors_{name}"] = int((per_anchor["confirmation_event"] == name).sum())
    for name in (ZONE_FVG, ZONE_OB, ZONE_NONE):
        counts[f"zone_{name}"] = int((setups["zone_type"] == name).sum())
    for name in (PENDING, ENTRY_TOUCHED, CANCELLED, NO_ZONE):
        counts[name] = int((setups["status"] == name).sum())
    for name in (REASON_SUPERSEDED, REASON_GAP):
        counts[f"cancelled_{name}"] = int((setups["end_reason"] == name).sum())
    counts["entry_through"] = int(setups["entry_through_time"].notna().sum())
    counts["sl_reached_on_entry_candle"] = int(setups["sl_reached_on_entry_candle"].sum())
    counts["anchors_with_sweep"] = int(per_anchor["has_sweep"].sum())
    counts["with_target"] = int(with_zone["target_price"].notna().sum())
    counts["median_bars_to_entry"] = median(setups["bars_to_entry"].astype("float64"))
    counts["median_rr"] = median(with_zone["rr"])
    counts["max_zones_per_anchor"] = (
        int(with_zone.groupby("anchor_id").size().max()) if len(with_zone) else 0
    )
    return counts


# --- storage: data/features/setups/, separate from every other store ---------------------------


def setups_dir(features_dir: Path, symbol: str, timeframe: str) -> Path:
    return Path(features_dir) / "setups" / f"symbol={symbol}" / f"timeframe={timeframe}"


def read_setups_meta(features_dir: Path, symbol: str, timeframe: str) -> dict | None:
    return read_swings_meta(setups_dir(features_dir, symbol, timeframe) / SETUPS_FILE)


def read_setup_events(
    features_dir: Path, symbol: str, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Read the stored event log. With as_of_ms, return only events known at that instant."""
    path = setups_dir(features_dir, symbol, timeframe) / EVENTS_FILE
    if not path.exists():
        return empty_events()
    events = pq.read_table(path).to_pandas().astype(EVENT_DTYPES)
    if as_of_ms is not None:
        events = events.loc[to_ms(events["timestamp"]) <= as_of_ms].reset_index(drop=True)
    return events


def read_setups(
    features_dir: Path, symbol: str, timeframe: str, *, as_of_ms: int | None = None
) -> pd.DataFrame:
    """Read the stored setup table. With as_of_ms, rebuild it from the event log as known then."""
    if as_of_ms is not None:
        return setups_as_of(read_setup_events(features_dir, symbol, timeframe), as_of_ms)
    path = setups_dir(features_dir, symbol, timeframe) / SETUPS_FILE
    if not path.exists():
        return empty_setups()
    return pq.read_table(path).to_pandas().astype(SETUP_DTYPES)


def compute_setups(
    settings: Settings,
    timeframe: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> SetupResult:
    """Build setups from the candle store, optionally limited to [start_ms, end_ms).

    Structure, liquidity, FVGs and OBs all depend on earlier history, so everything is computed
    from the first stored candle and the output is then cut to the range (setups by their anchor
    candle, events by their candle). A ranged run therefore equals the full run cut to the same
    range. Candles at or after end_ms are never loaded.
    """
    candles = read_candles(settings.paths.candles_dir, settings.symbol, timeframe, end_ms=end_ms)
    result = detect_setups(
        candles,
        timeframe,
        swing_config_for(settings, timeframe),
        liquidity_config_for(settings, timeframe),
        fvg_config_for(settings),
    )
    if start_ms is not None:
        keep = to_ms(result.setups["creation_time"]) > start_ms
        result.setups = result.setups.loc[keep].reset_index(drop=True)
        keep = to_ms(result.events["timestamp"]) > start_ms
        result.events = result.events.loc[keep].reset_index(drop=True)
    return result


def build_setups(
    settings: Settings,
    timeframe: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    save: bool = True,
) -> tuple[SetupResult, Path]:
    """Compute setups for one timeframe and store them under data/features/setups/.

    Writes setups.parquet and events.parquet. The stored files reflect the last run. No other
    store is written.
    """
    result = compute_setups(settings, timeframe, start_ms=start_ms, end_ms=end_ms)
    directory = setups_dir(settings.paths.features_dir, settings.symbol, timeframe)
    if save:
        diagnostics = asdict(result.diagnostics)
        meta = {
            "definition_version": DEFINITION_VERSION,
            "input_definition_versions": {
                "swings": SWING_DEFINITION_VERSION,
                "structure": structure_engine.DEFINITION_VERSION,
                "liquidity": liquidity_engine.DEFINITION_VERSION,
                "fvg": fvg_engine.DEFINITION_VERSION,
                "ob": ob_engine.DEFINITION_VERSION,
            },
            "symbol": settings.symbol,
            "timeframe": timeframe,
            "range_start_ms": start_ms,
            "range_end_ms": end_ms,
            "counts": count_setups(result.setups),
            "events": len(result.events),
            "diagnostics": diagnostics,
        }
        write_swings(result.setups, directory / SETUPS_FILE, meta)
        write_swings(result.events, directory / EVENTS_FILE, meta)
    return result, directory

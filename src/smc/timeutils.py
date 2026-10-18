"""UTC time helpers. All timestamps in this project are UTC epoch milliseconds or UTC datetimes."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

MINUTE_MS = 60_000

INTERVAL_MS: dict[str, int] = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
}

Month = tuple[int, int]


def interval_ms(interval: str) -> int:
    try:
        return INTERVAL_MS[interval]
    except KeyError:
        raise ValueError(
            f"Unsupported interval {interval!r}; expected one of {sorted(INTERVAL_MS)}"
        ) from None


def to_ms(values) -> np.ndarray:
    """Datetime-like values -> int64 UTC epoch milliseconds."""
    idx = pd.DatetimeIndex(values)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return idx.as_unit("ms").asi8


def from_ms(values) -> pd.DatetimeIndex:
    """Int epoch milliseconds -> tz-aware UTC DatetimeIndex with millisecond resolution."""
    arr = np.asarray(values, dtype="int64")
    return pd.to_datetime(arr, unit="ms", utc=True).as_unit("ms")


def ms_to_datetime(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=UTC)


def datetime_to_ms(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp() * 1000)


def fmt_ms(ms: int) -> str:
    return ms_to_datetime(ms).strftime("%Y-%m-%d %H:%M UTC")


def month_bounds_ms(year: int, month: int) -> tuple[int, int]:
    """Return (start, end) of a UTC calendar month in ms; end is exclusive."""
    start = datetime(year, month, 1, tzinfo=UTC)
    end = datetime(year + 1, 1, 1, tzinfo=UTC) if month == 12 else datetime(
        year, month + 1, 1, tzinfo=UTC
    )
    return datetime_to_ms(start), datetime_to_ms(end)


def month_of_ms(ms: int) -> Month:
    dt = ms_to_datetime(ms)
    return dt.year, dt.month


def iter_months(start: Month, end: Month) -> Iterator[Month]:
    """Yield (year, month) from start to end, both inclusive."""
    year, month = start
    while (year, month) <= end:
        yield year, month
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def parse_month(text: str) -> Month:
    """Parse 'YYYY-MM' or 'YYYY-MM-DD' into (year, month)."""
    parts = text.strip().split("-")
    try:
        year, month = int(parts[0]), int(parts[1])
        datetime(year, month, 1)
    except (ValueError, IndexError):
        raise ValueError(f"Expected YYYY-MM, got {text!r}") from None
    return year, month


def parse_date_bound(text: str, *, end: bool = False) -> int:
    """Parse 'YYYY-MM-DD' or 'YYYY-MM' (UTC) into epoch ms.

    As a start bound this is the first instant of the day or month. As an end bound the day or
    month is included, so the returned (exclusive) instant is the start of the next one.
    """
    parts = text.strip().split("-")
    try:
        numbers = [int(part) for part in parts]
        if len(numbers) == 2:
            start_ms, end_ms = month_bounds_ms(numbers[0], numbers[1])
            return end_ms if end else start_ms
        if len(numbers) == 3:
            day = datetime(numbers[0], numbers[1], numbers[2], tzinfo=UTC)
            return datetime_to_ms(day + timedelta(days=1) if end else day)
    except ValueError:
        pass
    raise ValueError(f"Expected YYYY-MM-DD or YYYY-MM, got {text!r}")

"""Deterministic synthetic candles and fake data sources for tests. No network access."""

from __future__ import annotations

import numpy as np
import pandas as pd

from smc.candles import CANDLE_COLUMNS
from smc.ingest.pipeline import rebuild_derived
from smc.store.parquet import partition_path, write_partition
from smc.timeutils import datetime_to_ms, from_ms, interval_ms, month_bounds_ms, to_ms

MIN = 60_000


def ms(text: str) -> int:
    """'2024-01-01 00:00' (UTC) -> epoch ms."""
    return datetime_to_ms(pd.Timestamp(text, tz="UTC").to_pydatetime())


def make_candles(start_ms: int, count: int, interval: str = "1m") -> pd.DataFrame:
    """Valid candles whose values depend only on their timestamp, so any source agrees."""
    step = interval_ms(interval)
    open_ms = start_ms + np.arange(count, dtype="int64") * step
    minute = open_ms // MIN
    base = 30_000.0 + (minute % 1000)
    volume = 1.0 + (minute % 7)
    return pd.DataFrame(
        {
            "open_time": from_ms(open_ms),
            "open": base,
            "high": base + 10.0,
            "low": base - 10.0,
            "close": base + 5.0,
            "volume": volume,
            "quote_volume": volume * base,
            "trades": (10 + minute % 5).astype("int64"),
            "taker_buy_volume": volume / 2,
            "taker_buy_quote_volume": volume * base / 2,
        }
    )[CANDLE_COLUMNS]


class FakeSources:
    """In-memory stand-in for BinanceSources with a controllable clock."""

    def __init__(self, now_ms: int, archive_months: set[tuple[int, int]] | None = None) -> None:
        self.now = now_ms
        self.archive_months = archive_months or set()
        self.archive_calls: list[tuple[int, int]] = []
        self.rest_calls: list[tuple[int, int]] = []

    def now_ms(self) -> int:
        return self.now

    def archive_month(self, symbol, interval, year, month):
        self.archive_calls.append((year, month))
        if (year, month) not in self.archive_months:
            return None
        start, end = month_bounds_ms(year, month)
        return make_candles(start, (end - start) // interval_ms(interval), interval)

    def rest_range(self, symbol, interval, start_ms, end_ms):
        self.rest_calls.append((start_ms, end_ms))
        step = interval_ms(interval)
        # Like the real endpoint, also return the candle that is still forming, if any.
        last_open = min(end_ms - step, self.now // step * step)
        count = max(0, (last_open - start_ms) // step + 1)
        return make_candles(start_ms, count, interval)


def random_walk_candles(start_ms: int, count: int, seed: int, interval: str = "1m") -> pd.DataFrame:
    """Seeded random-walk candles in the stored schema, with closes inside the high-low range."""
    rng = np.random.default_rng(seed)
    step = interval_ms(interval)
    close = 30_000 + np.cumsum(rng.normal(0, 15, count)).round(1)
    open_ = np.concatenate([[30_000.0], close[:-1]])
    high = np.maximum(open_, close) + rng.integers(0, 20, count)
    low = np.minimum(open_, close) - rng.integers(0, 20, count)
    volume = rng.integers(1, 50, count).astype("float64")
    return pd.DataFrame(
        {
            "open_time": from_ms(start_ms + np.arange(count, dtype="int64") * step),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "trades": rng.integers(1, 100, count).astype("int64"),
            "taker_buy_volume": volume / 2,
            "taker_buy_quote_volume": volume * close / 2,
        }
    )[CANDLE_COLUMNS]


def fill_random_store(settings, months=((2024, 1), (2024, 2), (2024, 3)), seed: int = 1) -> None:
    """Fill the candle store with random-walk 1m candles for whole months, plus derived data."""
    start = month_bounds_ms(*months[0])[0]
    end = month_bounds_ms(*months[-1])[1]
    candles = random_walk_candles(start, (end - start) // MIN, seed=seed)
    open_ms = to_ms(candles["open_time"])
    for year, month in months:
        month_start, month_end = month_bounds_ms(year, month)
        part = candles.loc[(open_ms >= month_start) & (open_ms < month_end)].reset_index(drop=True)
        path = partition_path(settings.paths.candles_dir, settings.symbol, "1m", year, month)
        write_partition(part, path, source="archive")
    rebuild_derived(settings)

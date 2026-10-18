"""Integrity checks over the stored candles and cross-checks against Binance native candles."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from smc.config import Settings
from smc.ingest.pipeline import Sources
from smc.ingest.validate import Gap, ValidationReport, validate_candles
from smc.store.parquet import (
    last_open_ms,
    list_partitions,
    partition_path,
    read_candles,
    read_meta,
    read_partition,
)
from smc.store.resample import resample_candles
from smc.timeutils import Month, interval_ms, iter_months, month_bounds_ms, to_ms

PRICE_COLUMNS = ["open", "high", "low", "close"]
SUM_COLUMNS = ["volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]
MAX_SAMPLES = 5


def verify_interval(settings: Settings, interval: str) -> ValidationReport:
    """Validate every stored partition of one timeframe, including gaps across month edges."""
    step = interval_ms(interval)
    partitions = {
        p.key: p for p in list_partitions(settings.paths.candles_dir, settings.symbol, interval)
    }
    total = ValidationReport(interval=interval)
    if not partitions:
        return total
    first, last = min(partitions), max(partitions)
    for year, month in iter_months(first, last):
        month_start, month_end = month_bounds_ms(year, month)
        part = partitions.get((year, month))
        if part is None:
            total.gaps.append(Gap(month_start, month_end - step, (month_end - month_start) // step))
            continue
        # Data legitimately starts mid-month in the first partition and stops mid-month in the last.
        report = validate_candles(
            read_partition(part.path),
            interval,
            start_ms=month_start,
            end_ms=month_end,
            expected_start_ms=None if (year, month) == first else month_start,
            expected_end_ms=None if (year, month) == last else month_end,
        )
        total.merge(report)
    return total


def verify_derived_consistency(settings: Settings, interval: str) -> list[str]:
    """Recompute a derived timeframe from stored 1m data; return the partitions that differ."""
    candles_dir, symbol = settings.paths.candles_dir, settings.symbol
    base_step = interval_ms(settings.base_interval)
    base_partitions = list_partitions(candles_dir, symbol, settings.base_interval)
    mismatched = []
    for index, part in enumerate(base_partitions):
        base = read_partition(part.path)
        is_latest = index == len(base_partitions) - 1
        closed_through = (
            int(to_ms(base["open_time"])[-1]) + base_step
            if is_latest
            else month_bounds_ms(part.year, part.month)[1]
        )
        expected = resample_candles(base, interval, closed_through_ms=closed_through)
        path = partition_path(candles_dir, symbol, interval, part.year, part.month)
        if read_meta(path) is None:
            if not expected.empty:
                mismatched.append(f"{part.year:04d}-{part.month:02d} (missing)")
            continue
        if not read_partition(path).equals(expected):
            mismatched.append(f"{part.year:04d}-{part.month:02d}")
    return mismatched


@dataclass
class CrossCheck:
    interval: str
    source: str
    compared: int = 0
    mismatched: int = 0
    missing_in_derived: int = 0
    missing_in_native: int = 0
    incomplete_buckets: int = 0
    samples: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            self.compared > 0
            and not self.mismatched
            and not self.missing_in_derived
            and not self.missing_in_native
        )


def compare_candles(
    derived: pd.DataFrame, native: pd.DataFrame, interval: str, source: str
) -> CrossCheck:
    """Compare derived candles with Binance's native candles for the same window.

    Prices and trade counts must match exactly; summed volumes are compared with a tiny relative
    tolerance because floating-point sums of 1m volumes can differ in the last digits.
    """
    result = CrossCheck(interval=interval, source=source)
    ours = derived.set_index(to_ms(derived["open_time"]))
    theirs = native.set_index(to_ms(native["open_time"]))
    common = ours.index.intersection(theirs.index)
    result.missing_in_derived = len(theirs.index.difference(ours.index))
    result.missing_in_native = len(ours.index.difference(theirs.index))
    result.compared = len(common)
    if not len(common):
        return result
    ours, theirs = ours.loc[common], theirs.loc[common]
    if "base_count" in ours:
        full = interval_ms(interval) // interval_ms("1m")
        result.incomplete_buckets = int((ours["base_count"] < full).sum())

    bad = np.zeros(len(common), dtype=bool)
    for col in PRICE_COLUMNS:
        bad |= ours[col].to_numpy() != theirs[col].to_numpy()
    for col in SUM_COLUMNS:
        bad |= ~np.isclose(ours[col].to_numpy(), theirs[col].to_numpy(), rtol=1e-9, atol=1e-6)
    bad |= ours["trades"].to_numpy() != theirs["trades"].to_numpy()
    result.mismatched = int(bad.sum())
    for open_time in ours.loc[bad, "open_time"].head(MAX_SAMPLES):
        result.samples.append(open_time.strftime("%Y-%m-%d %H:%M UTC"))
    return result


def cross_check_recent(
    settings: Settings, sources: Sources, interval: str, *, candles: int = 500
) -> CrossCheck:
    """Compare the newest stored derived candles with native candles from the public endpoint."""
    step = interval_ms(interval)
    last = last_open_ms(settings.paths.candles_dir, settings.symbol, interval)
    if last is None:
        return CrossCheck(interval=interval, source="rest")
    start_ms, end_ms = last - (candles - 1) * step, last + step
    derived = read_candles(
        settings.paths.candles_dir, settings.symbol, interval, start_ms=start_ms, end_ms=end_ms
    )
    if derived.empty:
        return CrossCheck(interval=interval, source="rest")
    start_ms = int(to_ms(derived["open_time"])[0])
    native = sources.rest_range(settings.symbol, interval, start_ms, end_ms)
    return compare_candles(derived, native, interval, "rest")


def cross_check_month(
    settings: Settings, sources: Sources, interval: str, month: Month
) -> CrossCheck:
    """Compare one stored month of derived candles with Binance's native monthly archive."""
    source = f"archive {month[0]:04d}-{month[1]:02d}"
    native = sources.archive_month(settings.symbol, interval, *month)
    if native is None:
        return CrossCheck(interval=interval, source=source + " (not published)")
    start_ms, end_ms = month_bounds_ms(*month)
    derived = read_candles(
        settings.paths.candles_dir, settings.symbol, interval, start_ms=start_ms, end_ms=end_ms
    )
    return compare_candles(derived, native, interval, source)

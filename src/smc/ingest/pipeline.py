"""Resumable 1m ingestion and derived-timeframe rebuild.

Each calendar month is one partition and is handled independently:

* A month that has fully passed is taken from the monthly archive. Once stored from the archive
  it is final and never touched again.
* A month with no published archive (the current month, the first days of a new month, or the
  2019 months Binance never archived) is filled from the public klines endpoint, resuming from
  the last stored candle. When its archive appears later, the archive replaces it.

Running the sync repeatedly is safe: it only fetches what is missing and never duplicates rows.
"""

from __future__ import annotations

import csv
import gzip
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from smc.candles import klines_to_candles
from smc.config import Settings
from smc.ingest.archive import ArchiveClient
from smc.ingest.rest import PublicRestClient
from smc.ingest.validate import ValidationReport, clean_candles
from smc.store.parquet import (
    list_partitions,
    partition_path,
    read_meta,
    read_partition,
    write_partition,
)
from smc.store.resample import resample_candles
from smc.timeutils import (
    MINUTE_MS,
    Month,
    interval_ms,
    iter_months,
    month_bounds_ms,
    month_of_ms,
    to_ms,
)

log = logging.getLogger(__name__)

SOURCE_ARCHIVE = "archive"
SOURCE_REST = "rest"
SOURCE_DERIVED = "derived"


class Sources(Protocol):
    """Where candles come from. The real implementation is BinanceSources; tests use fakes."""

    def now_ms(self) -> int: ...

    def archive_month(
        self, symbol: str, interval: str, year: int, month: int
    ) -> pd.DataFrame | None: ...

    def rest_range(
        self, symbol: str, interval: str, start_ms: int, end_ms: int
    ) -> pd.DataFrame: ...


class BinanceSources:
    """Public Binance market data: monthly archives plus the public klines endpoint."""

    def __init__(self, settings: Settings) -> None:
        self._raw_dir = Path(settings.paths.raw_dir)
        self._archive = ArchiveClient(
            settings.archive.base_url,
            settings.archive.market_path,
            self._raw_dir,
            timeout=settings.archive.timeout_seconds,
        )
        self._rest = PublicRestClient(
            settings.rest.base_url,
            limit=settings.rest.limit,
            pause_seconds=settings.rest.pause_seconds,
            timeout=settings.rest.timeout_seconds,
            max_retries=settings.rest.max_retries,
        )

    def __enter__(self) -> BinanceSources:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._archive.close()
        self._rest.close()

    def now_ms(self) -> int:
        return self._rest.server_time_ms()

    def archive_month(
        self, symbol: str, interval: str, year: int, month: int
    ) -> pd.DataFrame | None:
        return self._archive.load_month(symbol, interval, year, month)

    def rest_range(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        rows = self._rest.fetch_klines(symbol, interval, start_ms, end_ms)
        if rows:
            self._save_raw(symbol, interval, rows)
        return klines_to_candles(rows)

    def _save_raw(self, symbol: str, interval: str, rows: list[list]) -> None:
        name = f"{symbol}-{interval}-{rows[0][0]}_{rows[-1][0]}.csv.gz"
        path = self._raw_dir / "rest" / symbol / interval / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)


@dataclass
class MonthResult:
    year: int
    month: int
    action: str  # "archive", "rest" or "skipped"
    rows: int = 0
    rows_added: int = 0
    note: str = ""
    report: ValidationReport | None = None

    @property
    def label(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"


@dataclass
class SyncResult:
    now_ms: int
    months: list[MonthResult]
    derived_rebuilt: dict[str, int]

    @property
    def rows_added(self) -> int:
        return sum(m.rows_added for m in self.months)


def _sync_month(
    settings: Settings, sources: Sources, year: int, month: int, now_ms: int
) -> MonthResult:
    symbol, interval = settings.symbol, settings.base_interval
    step = interval_ms(interval)
    # A candle is closed once open_time + step <= now, i.e. open_time < cutoff.
    cutoff = now_ms // step * step
    month_start, month_end = month_bounds_ms(year, month)
    end_ms = min(month_end, cutoff)
    path = partition_path(settings.paths.candles_dir, symbol, interval, year, month)
    meta = read_meta(path)

    if meta is not None and meta.get("source") == SOURCE_ARCHIVE:
        return MonthResult(year, month, "skipped", rows=meta["rows"], note="final (archive)")

    existing_rows = meta["rows"] if meta else 0
    if month_end <= cutoff:
        archived = sources.archive_month(symbol, interval, year, month)
        if archived is not None:
            clean, report = clean_candles(
                archived, interval, start_ms=month_start, end_ms=month_end
            )
            if clean.empty:
                return MonthResult(year, month, "skipped", note="archive had no valid rows",
                                   report=report)
            write_partition(clean, path, source=SOURCE_ARCHIVE)
            return MonthResult(
                year, month, "archive", rows=len(clean),
                rows_added=len(clean) - existing_rows, report=report,
            )

    existing = read_partition(path) if meta is not None else None
    resume_ms = month_start
    if existing is not None and len(existing):
        resume_ms = int(to_ms(existing["open_time"])[-1]) + step
    if resume_ms >= end_ms:
        return MonthResult(year, month, "skipped", rows=existing_rows, note="up to date")

    fetched = sources.rest_range(symbol, interval, resume_ms, end_ms)
    clean, report = clean_candles(
        fetched, interval, start_ms=resume_ms, end_ms=end_ms, now_ms=now_ms
    )
    if clean.empty:
        return MonthResult(year, month, "skipped", rows=existing_rows, note="no new candles",
                           report=report)
    merged = clean if existing is None else pd.concat([existing, clean], ignore_index=True)
    merged = (
        merged.drop_duplicates(subset="open_time", keep="last")
        .sort_values("open_time", kind="stable")
        .reset_index(drop=True)
    )
    write_partition(merged, path, source=SOURCE_REST)
    return MonthResult(
        year, month, "rest", rows=len(merged), rows_added=len(merged) - existing_rows,
        report=report,
    )


def sync_base(
    settings: Settings,
    sources: Sources,
    start: Month,
    end: Month | None = None,
    *,
    on_month: Callable[[MonthResult], None] | None = None,
) -> tuple[int, list[MonthResult]]:
    """Bring stored 1m candles up to date for months start..end (inclusive)."""
    now_ms = sources.now_ms()
    cutoff = now_ms // MINUTE_MS * MINUTE_MS
    last_month = month_of_ms(cutoff - MINUTE_MS)  # month of the newest closed candle
    if end is not None:
        last_month = min(last_month, end)
    results = []
    for year, month in iter_months(start, last_month):
        result = _sync_month(settings, sources, year, month, now_ms)
        results.append(result)
        if on_month is not None:
            on_month(result)
    return now_ms, results


def rebuild_derived(settings: Settings, *, force: bool = False) -> dict[str, int]:
    """Rebuild derived-timeframe partitions whose 1m partition changed. Returns counts rebuilt."""
    candles_dir, symbol = settings.paths.candles_dir, settings.symbol
    base_step = interval_ms(settings.base_interval)
    rebuilt = {interval: 0 for interval in settings.derived_intervals}
    base_partitions = list_partitions(candles_dir, symbol, settings.base_interval)
    for index, part in enumerate(base_partitions):
        base_meta = read_meta(part.path) or {}
        is_latest = index == len(base_partitions) - 1
        # Only the newest month can end in a bucket that is still forming.
        closed_through = (
            base_meta["last_open_ms"] + base_step
            if is_latest
            else month_bounds_ms(part.year, part.month)[1]
        )
        fingerprint = {
            "base_rows": base_meta["rows"],
            "base_first_open_ms": base_meta["first_open_ms"],
            "base_last_open_ms": base_meta["last_open_ms"],
            "base_source": base_meta["source"],
            "closed_through_ms": closed_through,
        }
        base_df = None
        for interval in settings.derived_intervals:
            path = partition_path(candles_dir, symbol, interval, part.year, part.month)
            meta = read_meta(path)
            if (
                not force
                and meta is not None
                and all(meta.get(key) == value for key, value in fingerprint.items())
            ):
                continue
            if base_df is None:
                base_df = read_partition(part.path)
            derived = resample_candles(base_df, interval, closed_through_ms=closed_through)
            if derived.empty:
                path.unlink(missing_ok=True)
                continue
            write_partition(derived, path, source=SOURCE_DERIVED, extra=fingerprint)
            rebuilt[interval] += 1
    return rebuilt


def sync(
    settings: Settings,
    sources: Sources,
    start: Month,
    end: Month | None = None,
    *,
    on_month: Callable[[MonthResult], None] | None = None,
) -> SyncResult:
    """Sync 1m candles, then rebuild whichever derived partitions are stale."""
    now_ms, months = sync_base(settings, sources, start, end, on_month=on_month)
    return SyncResult(now_ms=now_ms, months=months, derived_rebuilt=rebuild_derived(settings))

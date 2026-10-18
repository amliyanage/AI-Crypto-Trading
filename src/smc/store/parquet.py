"""Partitioned Parquet candle store.

Layout: <candles_dir>/symbol=<SYMBOL>/timeframe=<TF>/year=<YYYY>/month=<MM>/candles.parquet

Each file carries a small JSON metadata block (source, row count, first/last open time) so the
pipeline can decide what needs work without reading the data.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from smc.candles import empty_candles
from smc.timeutils import Month, month_of_ms, to_ms

FILE_NAME = "candles.parquet"
META_KEY = b"smc"


@dataclass(frozen=True)
class Partition:
    year: int
    month: int
    path: Path

    @property
    def key(self) -> Month:
        return self.year, self.month


def timeframe_dir(candles_dir: Path, symbol: str, interval: str) -> Path:
    return Path(candles_dir) / f"symbol={symbol}" / f"timeframe={interval}"


def partition_path(candles_dir: Path, symbol: str, interval: str, year: int, month: int) -> Path:
    return (
        timeframe_dir(candles_dir, symbol, interval)
        / f"year={year:04d}"
        / f"month={month:02d}"
        / FILE_NAME
    )


def list_partitions(candles_dir: Path, symbol: str, interval: str) -> list[Partition]:
    root = timeframe_dir(candles_dir, symbol, interval)
    partitions = []
    for path in root.glob(f"year=*/month=*/{FILE_NAME}"):
        year = int(path.parent.parent.name.split("=")[1])
        month = int(path.parent.name.split("=")[1])
        partitions.append(Partition(year, month, path))
    return sorted(partitions, key=lambda p: p.key)


def write_partition(df: pd.DataFrame, path: Path, *, source: str, extra: dict | None = None):
    """Atomically write one partition (temp file + rename), replacing any existing file."""
    if df.empty:
        raise ValueError("Refusing to write an empty partition")
    open_ms = to_ms(df["open_time"])
    meta = {
        "source": source,
        "rows": len(df),
        "first_open_ms": int(open_ms[0]),
        "last_open_ms": int(open_ms[-1]),
        **(extra or {}),
    }
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), META_KEY: json.dumps(meta).encode()}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, path)


def read_meta(path: Path) -> dict | None:
    """Return the partition's metadata block, or None if the file does not exist."""
    if not path.exists():
        return None
    raw = (pq.read_metadata(path).metadata or {}).get(META_KEY)
    return json.loads(raw) if raw else {}


def read_partition(path: Path) -> pd.DataFrame:
    return pq.read_table(path).to_pandas()


def read_candles(
    candles_dir: Path,
    symbol: str,
    interval: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> pd.DataFrame:
    """Read candles with start_ms <= open_time < end_ms across partitions, sorted by open_time."""
    first = month_of_ms(start_ms) if start_ms is not None else None
    last = month_of_ms(end_ms - 1) if end_ms is not None else None
    frames = [
        read_partition(part.path)
        for part in list_partitions(candles_dir, symbol, interval)
        if (first is None or part.key >= first) and (last is None or part.key <= last)
    ]
    if not frames:
        return empty_candles()
    df = pd.concat(frames, ignore_index=True)
    if start_ms is not None or end_ms is not None:
        open_ms = to_ms(df["open_time"])
        keep = open_ms >= (start_ms if start_ms is not None else open_ms.min())
        if end_ms is not None:
            keep &= open_ms < end_ms
        df = df.loc[keep].reset_index(drop=True)
    return df


def last_open_ms(candles_dir: Path, symbol: str, interval: str) -> int | None:
    """Open time of the newest stored candle, or None if nothing is stored."""
    partitions = list_partitions(candles_dir, symbol, interval)
    if not partitions:
        return None
    meta = read_meta(partitions[-1].path) or {}
    if "last_open_ms" in meta:
        return int(meta["last_open_ms"])
    return int(to_ms(read_partition(partitions[-1].path)["open_time"])[-1])

"""Candle schema shared by ingestion, storage and resampling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from smc.timeutils import from_ms

# Column order of a Binance kline row, identical for archive CSVs and the REST endpoint.
RAW_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]

FLOAT_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "taker_buy_volume",
    "taker_buy_quote_volume",
]

# Stored schema. open_time is the candle's opening instant, UTC, millisecond resolution.
CANDLE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_volume",
    "taker_buy_quote_volume",
]

# Timestamps at or above this are microseconds, not milliseconds (ms reaches 1e14 in year 5138).
_MICROSECOND_THRESHOLD = 10**14


def empty_candles() -> pd.DataFrame:
    data: dict[str, object] = {"open_time": from_ms([])}
    for col in CANDLE_COLUMNS[1:]:
        data[col] = np.array([], dtype="int64" if col == "trades" else "float64")
    return pd.DataFrame(data)[CANDLE_COLUMNS]


def raw_to_candles(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert a frame with RAW_KLINE_COLUMNS (strings or numbers) to the stored schema."""
    if raw.empty:
        return empty_candles()
    open_ms = pd.to_numeric(raw["open_time"]).to_numpy(dtype="int64")
    if open_ms.max() >= _MICROSECOND_THRESHOLD:
        open_ms = open_ms // 1000
    data: dict[str, object] = {"open_time": from_ms(open_ms)}
    for col in FLOAT_COLUMNS:
        data[col] = pd.to_numeric(raw[col]).to_numpy(dtype="float64")
    data["trades"] = pd.to_numeric(raw["trades"]).to_numpy(dtype="int64")
    return pd.DataFrame(data)[CANDLE_COLUMNS]


def klines_to_candles(rows: list[list]) -> pd.DataFrame:
    """Convert raw kline rows (as returned by the public klines endpoint) to the stored schema."""
    if not rows:
        return empty_candles()
    return raw_to_candles(pd.DataFrame(rows, columns=RAW_KLINE_COLUMNS))

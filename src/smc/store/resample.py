"""Derive higher timeframes from 1m candles.

Buckets are aligned to the UTC epoch, which matches Binance's native candles (4h candles open
at 00:00, 04:00, ... UTC).
"""

from __future__ import annotations

import pandas as pd

from smc.candles import CANDLE_COLUMNS
from smc.timeutils import from_ms, interval_ms, to_ms

# base_count = number of base candles in the bucket; less than the full count means the bucket
# was built over a gap in the 1m data.
DERIVED_COLUMNS = [*CANDLE_COLUMNS, "base_count"]


def resample_candles(
    base: pd.DataFrame,
    interval: str,
    *,
    closed_through_ms: int | None = None,
) -> pd.DataFrame:
    """Aggregate sorted base candles into `interval` candles.

    closed_through_ms is the instant up to which base data is complete. Buckets that end after
    it are still forming and are not emitted, so only closed candles are ever produced.
    """
    step = interval_ms(interval)
    open_ms = to_ms(base["open_time"])
    bucket = open_ms // step * step
    grouped = base.assign(_bucket=bucket).groupby("_bucket", sort=True)
    out = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        quote_volume=("quote_volume", "sum"),
        trades=("trades", "sum"),
        taker_buy_volume=("taker_buy_volume", "sum"),
        taker_buy_quote_volume=("taker_buy_quote_volume", "sum"),
        base_count=("open", "size"),
    )
    if closed_through_ms is not None:
        out = out[out.index.to_numpy() + step <= closed_through_ms]
    out.insert(0, "open_time", from_ms(out.index.to_numpy()))
    out = out.reset_index(drop=True)
    out["trades"] = out["trades"].astype("int64")
    out["base_count"] = out["base_count"].astype("int64")
    return out[DERIVED_COLUMNS]

"""Synthetic inputs for the Phase 10 feature and protocol tests. No stored data, no outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from helpers import ms, random_walk_candles
from smc.datasets.setup_features import build_setup_features, higher_timeframe
from smc.features.setups import SetupResult, detect_setups
from smc.timeutils import from_ms, interval_ms, to_ms

START = ms("2024-01-01 00:00")
PRICES = ["open", "high", "low", "close"]


def walk(count: int = 6000, seed: int = 7, timeframe: str = "5m") -> pd.DataFrame:
    """Seeded random-walk candles (open_time, open, high, low, close)."""
    candles = random_walk_candles(START, count, seed=seed, interval=timeframe)
    return candles[["open_time", *PRICES]]


def resample(candles: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Higher-timeframe candles from lower ones. The last one may still be forming."""
    step = interval_ms(timeframe)
    bucket = to_ms(candles["open_time"]) // step * step
    grouped = candles.groupby(bucket, sort=True)
    return pd.DataFrame(
        {
            "open_time": from_ms(np.array(sorted(set(bucket.tolist())), dtype="int64")),
            "open": grouped["open"].first().to_numpy(),
            "high": grouped["high"].max().to_numpy(),
            "low": grouped["low"].min().to_numpy(),
            "close": grouped["close"].last().to_numpy(),
        }
    )


def closed_by(candles: pd.DataFrame, timeframe: str, as_of_ms: int) -> pd.DataFrame:
    """Only the candles that had closed at `as_of_ms`."""
    keep = to_ms(candles["open_time"]) + interval_ms(timeframe) <= as_of_ms
    return candles.loc[keep].reset_index(drop=True)


def pipeline(
    candles: pd.DataFrame, timeframe: str = "5m", *, higher=("1h", "4h"), as_of_ms=None
) -> tuple[pd.DataFrame, SetupResult]:
    """Locked setup engine, then the Phase 10 features, on the candles known at `as_of_ms`."""
    if as_of_ms is not None:
        candles = closed_by(candles, timeframe, as_of_ms)
    result = detect_setups(candles, timeframe)
    contexts = [
        higher_timeframe(resample(candles, name), name, as_of_ms=as_of_ms) for name in higher
    ]
    table = build_setup_features(candles, timeframe, result.setups, result.features, contexts)
    return table, result

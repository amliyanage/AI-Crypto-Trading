"""Candle validation: duplicates, gaps, invalid OHLC relationships, unexpected timestamps."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from smc.timeutils import fmt_ms, interval_ms, to_ms

MAX_SAMPLES = 5


@dataclass(frozen=True)
class Gap:
    """A run of missing candles. start_ms/end_ms are the first and last missing open times."""

    start_ms: int
    end_ms: int
    missing: int

    def __str__(self) -> str:
        return f"{fmt_ms(self.start_ms)} -> {fmt_ms(self.end_ms)} ({self.missing} missing)"


@dataclass
class ValidationReport:
    interval: str
    rows: int = 0
    duplicates: int = 0
    invalid_ohlc: int = 0
    unexpected_timestamps: int = 0
    unsorted: bool = False
    gaps: list[Gap] = field(default_factory=list)
    duplicate_samples: list[int] = field(default_factory=list)
    invalid_ohlc_samples: list[int] = field(default_factory=list)
    unexpected_samples: list[int] = field(default_factory=list)

    @property
    def missing(self) -> int:
        return sum(gap.missing for gap in self.gaps)

    @property
    def has_errors(self) -> bool:
        """Errors are problems in stored rows. Gaps are reported separately."""
        return bool(
            self.duplicates or self.invalid_ohlc or self.unexpected_timestamps or self.unsorted
        )

    @property
    def ok(self) -> bool:
        return not self.has_errors and not self.gaps

    def merge(self, other: ValidationReport) -> None:
        self.rows += other.rows
        self.duplicates += other.duplicates
        self.invalid_ohlc += other.invalid_ohlc
        self.unexpected_timestamps += other.unexpected_timestamps
        self.unsorted = self.unsorted or other.unsorted
        self.gaps.extend(other.gaps)
        for name in ("duplicate_samples", "invalid_ohlc_samples", "unexpected_samples"):
            merged = getattr(self, name) + getattr(other, name)
            setattr(self, name, merged[:MAX_SAMPLES])

    def summary_lines(self, max_gaps: int = 10) -> list[str]:
        lines = [
            f"rows={self.rows:,} duplicates={self.duplicates} invalid_ohlc={self.invalid_ohlc} "
            f"unexpected_timestamps={self.unexpected_timestamps} "
            f"gaps={len(self.gaps)} missing_candles={self.missing:,}"
        ]
        if self.unsorted:
            lines.append("  rows are not sorted by open_time")
        for label, samples in (
            ("duplicate at", self.duplicate_samples),
            ("invalid OHLC at", self.invalid_ohlc_samples),
            ("unexpected timestamp", self.unexpected_samples),
        ):
            lines.extend(f"  {label} {fmt_ms(ms)}" for ms in samples)
        lines.extend(f"  gap {gap}" for gap in self.gaps[:max_gaps])
        if len(self.gaps) > max_gaps:
            lines.append(f"  ... and {len(self.gaps) - max_gaps} more gaps")
        return lines


def invalid_ohlc_mask(df: pd.DataFrame) -> np.ndarray:
    """True where a row violates basic OHLCV sanity."""
    op = df["open"].to_numpy(dtype="float64")
    hi = df["high"].to_numpy(dtype="float64")
    lo = df["low"].to_numpy(dtype="float64")
    cl = df["close"].to_numpy(dtype="float64")
    vol = df["volume"].to_numpy(dtype="float64")
    finite = np.isfinite(op) & np.isfinite(hi) & np.isfinite(lo) & np.isfinite(cl)
    finite &= np.isfinite(vol)
    return (
        ~finite
        | (op <= 0)
        | (hi <= 0)
        | (lo <= 0)
        | (cl <= 0)
        | (hi < np.maximum(op, cl))
        | (lo > np.minimum(op, cl))
        | (hi < lo)
        | (vol < 0)
    )


def unexpected_timestamp_mask(
    open_ms: np.ndarray,
    interval: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    now_ms: int | None = None,
) -> np.ndarray:
    """True where a timestamp is off the interval grid, outside [start, end), or not yet closed."""
    step = interval_ms(interval)
    mask = open_ms % step != 0
    if start_ms is not None:
        mask |= open_ms < start_ms
    if end_ms is not None:
        mask |= open_ms >= end_ms
    if now_ms is not None:
        mask |= open_ms + step > now_ms
    return mask


def find_gaps(
    open_ms: np.ndarray,
    interval: str,
    *,
    expected_start_ms: int | None = None,
    expected_end_ms: int | None = None,
) -> list[Gap]:
    """Find missing candles in sorted, unique, grid-aligned open times.

    expected_start_ms / expected_end_ms (exclusive) extend the check to the edges of a window.
    """
    step = interval_ms(interval)
    gaps: list[Gap] = []
    if len(open_ms) == 0:
        if (
            expected_start_ms is not None
            and expected_end_ms is not None
            and expected_end_ms > expected_start_ms
        ):
            missing = (expected_end_ms - expected_start_ms) // step
            gaps.append(Gap(expected_start_ms, expected_end_ms - step, missing))
        return gaps

    first, last = int(open_ms[0]), int(open_ms[-1])
    if expected_start_ms is not None and first > expected_start_ms:
        gaps.append(Gap(expected_start_ms, first - step, (first - expected_start_ms) // step))
    diffs = np.diff(open_ms)
    for i in np.nonzero(diffs > step)[0]:
        gaps.append(
            Gap(int(open_ms[i]) + step, int(open_ms[i + 1]) - step, int(diffs[i]) // step - 1)
        )
    if expected_end_ms is not None and last + step < expected_end_ms:
        gaps.append(Gap(last + step, expected_end_ms - step, (expected_end_ms - last) // step - 1))
    return gaps


def _samples(open_ms: np.ndarray, mask: np.ndarray) -> list[int]:
    return [int(v) for v in open_ms[mask][:MAX_SAMPLES]]


def validate_candles(
    df: pd.DataFrame,
    interval: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    now_ms: int | None = None,
    expected_start_ms: int | None = None,
    expected_end_ms: int | None = None,
) -> ValidationReport:
    """Inspect candles without modifying them.

    start_ms / end_ms bound the timestamps allowed in the frame; now_ms rejects candles that
    have not closed yet. expected_start_ms / expected_end_ms extend gap detection to the edges.
    """
    open_ms = to_ms(df["open_time"])
    unexpected = unexpected_timestamp_mask(
        open_ms, interval, start_ms=start_ms, end_ms=end_ms, now_ms=now_ms
    )
    invalid = invalid_ohlc_mask(df)
    duplicated = pd.Series(open_ms).duplicated(keep="first").to_numpy()
    return ValidationReport(
        interval=interval,
        rows=len(df),
        duplicates=int(duplicated.sum()),
        invalid_ohlc=int(invalid.sum()),
        unexpected_timestamps=int(unexpected.sum()),
        unsorted=bool(np.any(np.diff(open_ms) < 0)),
        gaps=find_gaps(
            np.unique(open_ms[~unexpected]),
            interval,
            expected_start_ms=expected_start_ms,
            expected_end_ms=expected_end_ms,
        ),
        duplicate_samples=_samples(open_ms, duplicated),
        invalid_ohlc_samples=_samples(open_ms, invalid),
        unexpected_samples=_samples(open_ms, unexpected),
    )


def clean_candles(
    df: pd.DataFrame,
    interval: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    now_ms: int | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Return storable candles plus a report of what was wrong with the input.

    Rows with unexpected timestamps (including candles that are still open) or invalid OHLC
    values are dropped, duplicates are collapsed (last one wins) and rows are sorted. Dropped
    rows show up as gaps in the report, so nothing disappears silently.
    """
    report = validate_candles(df, interval, start_ms=start_ms, end_ms=end_ms, now_ms=now_ms)
    open_ms = to_ms(df["open_time"])
    keep = ~unexpected_timestamp_mask(
        open_ms, interval, start_ms=start_ms, end_ms=end_ms, now_ms=now_ms
    )
    keep &= ~invalid_ohlc_mask(df)
    clean = (
        df.loc[keep]
        .drop_duplicates(subset="open_time", keep="last")
        .sort_values("open_time", kind="stable")
        .reset_index(drop=True)
    )
    report.gaps = find_gaps(to_ms(clean["open_time"]), interval)
    return clean, report

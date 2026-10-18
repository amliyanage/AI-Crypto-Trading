from __future__ import annotations

import pandas as pd

from helpers import MIN, make_candles, ms
from smc.ingest.validate import clean_candles, find_gaps, validate_candles
from smc.timeutils import to_ms

START = ms("2024-01-01 00:00")


def test_clean_data_passes():
    report = validate_candles(make_candles(START, 120), "1m")
    assert report.ok
    assert report.rows == 120
    assert report.missing == 0


def test_detects_duplicates():
    df = make_candles(START, 10)
    df = pd.concat([df, df.iloc[[3, 4]]], ignore_index=True)
    report = validate_candles(df, "1m")
    assert report.duplicates == 2
    assert report.duplicate_samples == [START + 3 * MIN, START + 4 * MIN]
    assert report.has_errors


def test_detects_gaps_with_exact_bounds():
    df = make_candles(START, 20).drop(index=[5, 6, 7, 12]).reset_index(drop=True)
    report = validate_candles(df, "1m")
    assert [(g.start_ms, g.end_ms, g.missing) for g in report.gaps] == [
        (START + 5 * MIN, START + 7 * MIN, 3),
        (START + 12 * MIN, START + 12 * MIN, 1),
    ]
    assert report.missing == 4
    assert not report.has_errors  # gaps are reported, but are not row errors


def test_detects_gaps_at_window_edges():
    df = make_candles(START + 2 * MIN, 5)
    report = validate_candles(
        df, "1m", expected_start_ms=START, expected_end_ms=START + 10 * MIN
    )
    assert [(g.start_ms, g.missing) for g in report.gaps] == [
        (START, 2),
        (START + 7 * MIN, 3),
    ]


def test_find_gaps_on_empty_window():
    gaps = find_gaps(
        to_ms(make_candles(START, 0)["open_time"]),
        "1m",
        expected_start_ms=START,
        expected_end_ms=START + 60 * MIN,
    )
    assert len(gaps) == 1 and gaps[0].missing == 60


def test_detects_invalid_ohlc():
    df = make_candles(START, 8)
    df.loc[0, "high"] = df.loc[0, "open"] - 1  # high below open
    df.loc[1, "low"] = df.loc[1, "close"] + 1  # low above close
    df.loc[2, "high"] = df.loc[2, "low"] - 1  # high below low
    df.loc[3, "close"] = float("nan")
    df.loc[4, "volume"] = -1.0
    df.loc[5, "open"] = 0.0
    report = validate_candles(df, "1m")
    assert report.invalid_ohlc == 6
    assert report.has_errors


def test_detects_unexpected_timestamps():
    df = make_candles(START, 6)
    df.loc[2, "open_time"] = df.loc[2, "open_time"] + pd.Timedelta(seconds=30)  # off the grid
    report = validate_candles(df, "1m", start_ms=START + MIN, end_ms=START + 5 * MIN)
    # row 0 is before the window, row 2 is misaligned, row 5 is after the window
    assert report.unexpected_timestamps == 3


def test_open_candle_is_unexpected():
    df = make_candles(START, 3)
    now = START + 2 * MIN + 30_000  # third candle is still forming
    report = validate_candles(df, "1m", now_ms=now)
    assert report.unexpected_timestamps == 1
    assert report.unexpected_samples == [START + 2 * MIN]


def test_detects_unsorted_rows():
    df = make_candles(START, 5).iloc[::-1].reset_index(drop=True)
    assert validate_candles(df, "1m").unsorted


def test_clean_candles_drops_bad_rows_and_reports_them():
    df = make_candles(START, 10)
    df.loc[4, "high"] = 1.0  # invalid
    df = pd.concat([df, df.iloc[[8]], make_candles(START + 10 * MIN, 1)], ignore_index=True)
    df = df.iloc[::-1].reset_index(drop=True)  # unsorted input
    now = START + 10 * MIN + 1  # the candle at +10m has not closed

    clean, report = clean_candles(df, "1m", now_ms=now)

    opens = to_ms(clean["open_time"]).tolist()
    assert opens == [START + i * MIN for i in (0, 1, 2, 3, 5, 6, 7, 8, 9)]
    assert report.duplicates == 1
    assert report.invalid_ohlc == 1
    assert report.unexpected_timestamps == 1
    # the dropped invalid row is visible as a gap
    assert [(g.start_ms, g.missing) for g in report.gaps] == [(START + 4 * MIN, 1)]
    assert validate_candles(clean, "1m", now_ms=now).has_errors is False


def test_validates_higher_timeframes():
    df = make_candles(ms("2024-01-01 00:00"), 6, "4h").drop(index=[2]).reset_index(drop=True)
    report = validate_candles(df, "4h")
    assert report.missing == 1
    assert report.unexpected_timestamps == 0

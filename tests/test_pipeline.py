from __future__ import annotations

import pandas as pd

from helpers import MIN, FakeSources, make_candles, ms
from smc.ingest.pipeline import rebuild_derived, sync
from smc.store.parquet import (
    last_open_ms,
    list_partitions,
    partition_path,
    read_candles,
    read_meta,
    read_partition,
)
from smc.store.resample import resample_candles
from smc.timeutils import to_ms
from smc.verify import verify_derived_consistency, verify_interval

JAN = (2024, 1)
FEB = (2024, 2)
MAR = (2024, 3)
NOW = ms("2024-03-10 12:34") + 20_000  # 20 seconds into the 12:34 candle


def _all_1m(settings):
    return read_candles(settings.paths.candles_dir, settings.symbol, "1m")


def test_backfill_uses_archive_for_past_months_and_rest_for_current(settings):
    sources = FakeSources(NOW, archive_months={JAN, FEB})
    result = sync(settings, sources, JAN)

    assert [(m.label, m.action) for m in result.months] == [
        ("2024-01", "archive"),
        ("2024-02", "archive"),
        ("2024-03", "rest"),
    ]
    df = _all_1m(settings)
    opens = to_ms(df["open_time"])
    assert opens[0] == ms("2024-01-01 00:00")
    assert opens[-1] == ms("2024-03-10 12:33")  # the forming 12:34 candle is not stored
    assert len(df) == (ms("2024-03-10 12:34") - ms("2024-01-01 00:00")) // MIN
    assert verify_interval(settings, "1m").ok


def test_backfill_is_idempotent(settings):
    sources = FakeSources(NOW, archive_months={JAN, FEB})
    sync(settings, sources, JAN)
    before = _all_1m(settings)
    archive_calls, rest_calls = len(sources.archive_calls), len(sources.rest_calls)

    result = sync(settings, sources, JAN)

    assert result.rows_added == 0
    assert all(m.action == "skipped" for m in result.months)
    assert all(count == 0 for count in result.derived_rebuilt.values())
    assert len(sources.archive_calls) == archive_calls  # finalised months are not re-downloaded
    assert len(sources.rest_calls) == rest_calls  # nothing new to fetch
    assert _all_1m(settings).equals(before)


def test_update_fetches_only_new_closed_candles(settings):
    sources = FakeSources(NOW, archive_months={JAN, FEB})
    sync(settings, sources, JAN)
    sources.rest_calls.clear()

    sources.now = NOW + 10 * MIN
    result = sync(settings, sources, MAR)

    assert result.rows_added == 10
    assert sources.rest_calls == [(ms("2024-03-10 12:34"), ms("2024-03-10 12:44"))]
    report = verify_interval(settings, "1m")
    assert report.ok and report.duplicates == 0
    assert last_open_ms(settings.paths.candles_dir, settings.symbol, "1m") == ms("2024-03-10 12:43")


def test_interrupted_backfill_resumes(settings):
    sources = FakeSources(NOW, archive_months={JAN, FEB})
    sync(settings, sources, JAN, end=JAN)  # as if the run stopped after January
    assert [p.key for p in list_partitions(settings.paths.candles_dir, "BTCUSDT", "1m")] == [JAN]

    result = sync(settings, sources, JAN)

    assert [m.action for m in result.months] == ["skipped", "archive", "rest"]
    assert verify_interval(settings, "1m").ok


def test_rest_month_is_replaced_by_archive_once_published(settings):
    sources = FakeSources(ms("2024-02-20 00:00"), archive_months={JAN})
    sync(settings, sources, JAN)
    feb_path = partition_path(settings.paths.candles_dir, "BTCUSDT", "1m", *FEB)
    assert read_meta(feb_path)["source"] == "rest"

    # the month ends, but the archive is not out yet: REST tops the month up
    sources.now = ms("2024-03-01 06:00")
    sync(settings, sources, JAN)
    assert read_meta(feb_path)["source"] == "rest"
    assert read_meta(feb_path)["rows"] == 29 * 1440

    # archive is published: it becomes the final copy
    sources.archive_months.add(FEB)
    result = sync(settings, sources, JAN)
    assert result.months[1].action == "archive"
    assert read_meta(feb_path)["source"] == "archive"
    assert verify_interval(settings, "1m").ok


def test_months_without_archive_fall_back_to_rest(settings):
    sources = FakeSources(NOW, archive_months={FEB})
    result = sync(settings, sources, JAN)
    assert [m.action for m in result.months] == ["rest", "archive", "rest"]
    assert verify_interval(settings, "1m").ok
    # a fully fetched REST month is not fetched again
    sources.rest_calls.clear()
    sync(settings, sources, JAN)
    assert sources.rest_calls == []


def test_bad_rows_from_source_are_not_stored(settings):
    class DirtySources(FakeSources):
        def rest_range(self, symbol, interval, start_ms, end_ms):
            df = super().rest_range(symbol, interval, start_ms, end_ms)
            df.loc[5, "high"] = 1.0  # invalid OHLC
            return pd.concat([df, df.iloc[[7]]], ignore_index=True)  # duplicate

    sources = DirtySources(ms("2024-03-01 01:00"))
    result = sync(settings, sources, MAR)

    report = result.months[0].report
    assert report.invalid_ohlc == 1 and report.duplicates == 1
    stored = verify_interval(settings, "1m")
    assert not stored.has_errors
    assert stored.missing == 1  # the dropped row is reported as a gap


def test_derived_timeframes_follow_base(settings):
    sources = FakeSources(NOW, archive_months={JAN, FEB})
    result = sync(settings, sources, JAN)
    assert result.derived_rebuilt == {"5m": 3, "15m": 3, "1h": 3, "4h": 3}

    base = _all_1m(settings)
    for interval in settings.derived_intervals:
        stored = read_candles(settings.paths.candles_dir, settings.symbol, interval)
        expected = resample_candles(base, interval, closed_through_ms=ms("2024-03-10 12:34"))
        assert stored.equals(expected)
        assert verify_interval(settings, interval).ok
        assert verify_derived_consistency(settings, interval) == []

    # newest 4h candle is the closed 08:00 one; the 12:00 bucket is still forming
    assert last_open_ms(settings.paths.candles_dir, "BTCUSDT", "4h") == ms("2024-03-10 08:00")
    assert last_open_ms(settings.paths.candles_dir, "BTCUSDT", "5m") == ms("2024-03-10 12:25")


def test_only_changed_months_are_rebuilt(settings):
    sources = FakeSources(NOW, archive_months={JAN, FEB})
    sync(settings, sources, JAN)
    sources.now = NOW + 60 * MIN
    result = sync(settings, sources, MAR)
    assert result.derived_rebuilt == {"5m": 1, "15m": 1, "1h": 1, "4h": 1}
    assert rebuild_derived(settings) == {"5m": 0, "15m": 0, "1h": 0, "4h": 0}
    assert rebuild_derived(settings, force=True) == {"5m": 3, "15m": 3, "1h": 3, "4h": 3}


def test_stale_derived_partition_is_detected(settings):
    sources = FakeSources(NOW, archive_months={JAN, FEB})
    sync(settings, sources, JAN)
    path = partition_path(settings.paths.candles_dir, "BTCUSDT", "1h", *FEB)
    tampered = read_partition(path)
    tampered.loc[0, "close"] += 1.0
    tampered.to_parquet(path)
    assert verify_derived_consistency(settings, "1h") == ["2024-02"]


def test_missing_month_is_reported_as_gap(settings):
    sources = FakeSources(NOW, archive_months={JAN, FEB})
    sync(settings, sources, JAN)
    partition_path(settings.paths.candles_dir, "BTCUSDT", "1m", *FEB).unlink()
    report = verify_interval(settings, "1m")
    assert report.missing == 29 * 1440


def test_synthetic_sources_agree():
    start = ms("2024-01-01 00:00")
    assert make_candles(start, 10).iloc[5:].reset_index(drop=True).equals(
        make_candles(start + 5 * MIN, 5)
    )

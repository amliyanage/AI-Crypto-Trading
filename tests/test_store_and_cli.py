from __future__ import annotations

import pytest
from typer.testing import CliRunner

from helpers import MIN, make_candles, ms
from smc.cli import app
from smc.config import load_settings
from smc.store.parquet import (
    list_partitions,
    partition_path,
    read_candles,
    read_meta,
    read_partition,
    write_partition,
)

START = ms("2024-01-31 23:00")


def test_partition_round_trip_keeps_utc_millisecond_timestamps(tmp_path):
    df = make_candles(START, 60)
    path = partition_path(tmp_path, "BTCUSDT", "1m", 2024, 1)
    write_partition(df, path, source="rest")

    assert path.as_posix().endswith(
        "symbol=BTCUSDT/timeframe=1m/year=2024/month=01/candles.parquet"
    )
    loaded = read_partition(path)
    assert loaded.equals(df)
    assert str(loaded["open_time"].dtype) == "datetime64[ms, UTC]"
    assert read_meta(path) == {
        "source": "rest",
        "rows": 60,
        "first_open_ms": START,
        "last_open_ms": START + 59 * MIN,
    }
    assert not list(tmp_path.rglob("*.tmp"))


def test_read_candles_spans_partitions_and_filters_by_time(tmp_path):
    jan, feb = make_candles(START, 60), make_candles(START + 60 * MIN, 60)
    write_partition(jan, partition_path(tmp_path, "BTCUSDT", "1m", 2024, 1), source="rest")
    write_partition(feb, partition_path(tmp_path, "BTCUSDT", "1m", 2024, 2), source="rest")

    assert [p.key for p in list_partitions(tmp_path, "BTCUSDT", "1m")] == [(2024, 1), (2024, 2)]
    assert len(read_candles(tmp_path, "BTCUSDT", "1m")) == 120
    window = read_candles(
        tmp_path, "BTCUSDT", "1m", start_ms=START + 50 * MIN, end_ms=START + 70 * MIN
    )
    assert window.equals(make_candles(START + 50 * MIN, 20))
    assert read_candles(tmp_path, "BTCUSDT", "5m").empty


def test_empty_partition_is_refused(tmp_path):
    with pytest.raises(ValueError):
        write_partition(make_candles(START, 0), tmp_path / "x.parquet", source="rest")


def _write_config(tmp_path):
    config = tmp_path / "config" / "settings.yaml"
    config.parent.mkdir()
    config.write_text("symbol: btcusdt\npaths:\n  raw_dir: data/raw\n  candles_dir: data/candles\n")
    return config


def test_settings_resolve_paths_against_project_root(tmp_path):
    settings = load_settings(_write_config(tmp_path))
    assert settings.symbol == "BTCUSDT"
    assert settings.paths.candles_dir == (tmp_path / "data" / "candles").resolve()
    assert settings.derived_intervals == ["5m", "15m", "1h", "4h"]


def test_cli_info_and_offline_verify(tmp_path):
    config = _write_config(tmp_path)
    runner = CliRunner()

    result = runner.invoke(app, ["data", "info", "--config", str(config)])
    assert result.exit_code == 0 and "(empty)" in result.output

    result = runner.invoke(app, ["data", "update", "--config", str(config)])
    assert result.exit_code == 1  # nothing stored yet

    settings = load_settings(config)
    write_partition(
        make_candles(ms("2024-01-01 00:00"), 600),
        partition_path(settings.paths.candles_dir, "BTCUSDT", "1m", 2024, 1),
        source="rest",
    )
    result = runner.invoke(app, ["data", "verify", "--no-cross-check", "--config", str(config)])
    assert result.exit_code == 1  # derived partitions have not been built
    assert "STALE/MISMATCH" in result.output

    from smc.ingest.pipeline import rebuild_derived

    rebuild_derived(settings)
    result = runner.invoke(app, ["data", "verify", "--no-cross-check", "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert "Verification passed" in result.output

    result = runner.invoke(app, ["data", "info", "--config", str(config)])
    assert "2024-01-01 00:00 UTC -> 2024-01-01 09:59 UTC" in result.output

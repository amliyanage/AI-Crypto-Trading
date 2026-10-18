"""Swing engine against the Phase 1 candle store (synthetic candles, no network)."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest
from typer.testing import CliRunner

from helpers import FakeSources, ms
from smc.cli import app
from smc.config import load_settings
from smc.features.swings import (
    DEFINITION_VERSION,
    HIGH,
    LOW,
    SwingConfig,
    build_swings,
    compute_swings,
    read_swings,
    read_swings_meta,
    swings_path,
)
from smc.ingest.pipeline import sync
from smc.store.parquet import partition_path, read_candles
from smc.timeutils import interval_ms, to_ms

NOW = ms("2024-03-10 12:34") + 20_000
TIMEFRAMES = ["5m", "15m", "1h", "4h"]
CONFIG = SwingConfig(left_bars=3, right_bars=3, max_strength_lookback=50)


@pytest.fixture
def stored(settings):
    """A candle store with January-March 2024 synthetic data in all timeframes."""
    sync(settings, FakeSources(NOW, archive_months={(2024, 1), (2024, 2)}), (2024, 1))
    return settings


def _fingerprint(directory) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_swings_are_built_from_the_candle_store_and_stored_separately(stored, timeframe):
    candles_before = _fingerprint(stored.paths.candles_dir)

    result, path = build_swings(stored, timeframe, CONFIG)

    assert len(result.swings) > 0
    assert set(result.swings["type"]) == {HIGH, LOW}
    assert (result.swings["timeframe"] == timeframe).all()
    assert path == swings_path(stored.paths.features_dir, "BTCUSDT", timeframe)
    assert path.as_posix().endswith(f"swings/symbol=BTCUSDT/timeframe={timeframe}/swings.parquet")
    assert stored.paths.candles_dir not in path.parents
    assert _fingerprint(stored.paths.candles_dir) == candles_before  # candles untouched

    loaded = read_swings(stored.paths.features_dir, "BTCUSDT", timeframe)
    pd.testing.assert_frame_equal(loaded, result.swings)
    meta = read_swings_meta(path)
    assert meta["definition_version"] == DEFINITION_VERSION
    assert (meta["left_bars"], meta["right_bars"], meta["rows"]) == (3, 3, len(loaded))


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_stored_swings_never_use_candles_that_were_not_closed(stored, timeframe):
    step = interval_ms(timeframe)
    swings = build_swings(stored, timeframe, CONFIG)[0].swings
    candles = read_candles(stored.paths.candles_dir, "BTCUSDT", timeframe)
    last_close = int(to_ms(candles["open_time"])[-1]) + step

    confirmation = to_ms(swings["confirmation_time"])
    assert confirmation.max() <= last_close <= NOW
    # every swing equals the extreme of its own formation candle
    by_open = candles.set_index("open_time")
    highs = swings[swings["type"] == HIGH]
    lows = swings[swings["type"] == LOW]
    assert (by_open.loc[highs["formation_time"], "high"].to_numpy() == highs["price"]).all()
    assert (by_open.loc[lows["formation_time"], "low"].to_numpy() == lows["price"]).all()


def test_rebuilding_gives_byte_identical_results(stored):
    _, path = build_swings(stored, "15m", CONFIG)
    first = read_swings(stored.paths.features_dir, "BTCUSDT", "15m")
    build_swings(stored, "15m", CONFIG)
    pd.testing.assert_frame_equal(read_swings(stored.paths.features_dir, "BTCUSDT", "15m"), first)
    assert read_swings_meta(path)["rows"] == len(first)


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_date_range_matches_the_full_run_cut_to_that_range(stored, timeframe):
    step = interval_ms(timeframe)
    start, end = ms("2024-02-03 00:00"), ms("2024-02-20 00:00")
    full = compute_swings(stored, timeframe, CONFIG).swings
    confirming_open = to_ms(full["confirmation_time"]) - step
    expected = full.loc[(confirming_open >= start) & (confirming_open < end)]

    ranged = compute_swings(stored, timeframe, CONFIG, start_ms=start, end_ms=end).swings

    assert len(ranged) > 0
    pd.testing.assert_frame_equal(ranged, expected.reset_index(drop=True))


def test_read_swings_as_of_returns_only_what_was_known(stored):
    build_swings(stored, "1h", CONFIG)
    everything = read_swings(stored.paths.features_dir, "BTCUSDT", "1h")
    as_of = ms("2024-02-01 00:00")
    known = read_swings(stored.paths.features_dir, "BTCUSDT", "1h", as_of_ms=as_of)
    assert 0 < len(known) < len(everything)
    assert (to_ms(known["confirmation_time"]) <= as_of).all()

    # identical to running the engine on only the candles that existed then
    candles = read_candles(stored.paths.candles_dir, "BTCUSDT", "1h", end_ms=as_of)
    from smc.features.swings import detect_swings

    pd.testing.assert_frame_equal(known, detect_swings(candles, "1h", CONFIG).swings)


def test_missing_month_in_the_store_is_not_bridged(stored):
    partition_path(stored.paths.candles_dir, "BTCUSDT", "1h", 2024, 2).unlink()
    result = compute_swings(stored, "1h", CONFIG)
    assert result.diagnostics.gaps == 1
    formation = to_ms(result.swings["formation_time"])
    feb_start, feb_end = ms("2024-02-01 00:00"), ms("2024-03-01 00:00")
    assert not ((formation >= feb_start) & (formation < feb_end)).any()
    # the first swings of March need a full left window inside March
    march = formation[formation >= feb_end]
    assert march.min() >= feb_end + CONFIG.left_bars * interval_ms("1h")


def test_empty_store_gives_empty_result(settings):
    result, path = build_swings(settings, "4h", CONFIG)
    assert result.swings.empty
    assert read_swings(settings.paths.features_dir, "BTCUSDT", "4h").empty
    assert read_swings_meta(path)["rows"] == 0


def test_cli_features_swings(tmp_path):
    config = tmp_path / "config" / "settings.yaml"
    config.parent.mkdir()
    config.write_text(
        "features:\n  swings:\n    left_bars: 2\n    right_bars: 2\n"
        "    overrides:\n      4h: {left_bars: 4, right_bars: 1}\n"
    )
    settings = load_settings(config)
    sync(settings, FakeSources(NOW, archive_months={(2024, 1), (2024, 2)}), (2024, 1))
    runner = CliRunner()
    base = ["features", "swings", "--config", str(config)]

    result = runner.invoke(app, base)
    assert result.exit_code == 0, result.output
    for timeframe in TIMEFRAMES:
        assert swings_path(settings.paths.features_dir, "BTCUSDT", timeframe).exists()
    assert "5m   left=2 right=2" in result.output
    assert "4h   left=4 right=1" in result.output  # per-timeframe override from settings

    result = runner.invoke(
        app, [*base, "-t", "1h", "--start", "2024-02-01", "--end", "2024-02-10", "--left", "5"]
    )
    assert result.exit_code == 0, result.output
    stored = read_swings(settings.paths.features_dir, "BTCUSDT", "1h")
    assert (stored["left_bars"] == 5).all()
    confirming_open = to_ms(stored["confirmation_time"]) - interval_ms("1h")
    assert confirming_open.min() >= ms("2024-02-01 00:00")
    assert confirming_open.max() < ms("2024-02-11 00:00")

    before = read_swings_meta(swings_path(settings.paths.features_dir, "BTCUSDT", "4h"))
    result = runner.invoke(app, [*base, "-t", "4h", "--left", "9", "--dry-run"])
    assert result.exit_code == 0 and "not stored" in result.output
    assert read_swings_meta(swings_path(settings.paths.features_dir, "BTCUSDT", "4h")) == before

    assert runner.invoke(app, [*base, "-t", "1m"]).exit_code == 2
    assert runner.invoke(app, [*base, "--start", "yesterday"]).exit_code == 2

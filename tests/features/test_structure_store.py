"""Structure engine against the Phase 1 candle store (synthetic random-walk data, no network)."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest
from typer.testing import CliRunner

from helpers import ms, random_walk_candles
from smc.cli import app
from smc.config import load_settings
from smc.features.structure import (
    BOS,
    CHOCH,
    DEFINITION_VERSION,
    INTERNAL_BREAK,
    NONE,
    SWING,
    build_structure,
    compute_structure,
    count_events,
    detect_structure,
    read_structure,
    read_structure_meta,
    structure_path,
)
from smc.features.swings import SwingConfig, build_swings, read_swings
from smc.ingest.pipeline import rebuild_derived
from smc.store.parquet import partition_path, read_candles, write_partition
from smc.timeutils import interval_ms, month_bounds_ms, to_ms

TIMEFRAMES = ["5m", "15m", "1h", "4h"]
CONFIG = SwingConfig(left_bars=3, right_bars=3)
MONTHS = [(2024, 1), (2024, 2), (2024, 3)]


def _fill_store(settings) -> None:
    """Three months of random-walk 1m candles, plus the derived timeframes."""
    start = ms("2024-01-01 00:00")
    end = month_bounds_ms(*MONTHS[-1])[1]
    candles = random_walk_candles(start, (end - start) // 60_000, seed=1)
    open_ms = to_ms(candles["open_time"])
    for year, month in MONTHS:
        month_start, month_end = month_bounds_ms(year, month)
        part = candles.loc[(open_ms >= month_start) & (open_ms < month_end)].reset_index(drop=True)
        path = partition_path(settings.paths.candles_dir, settings.symbol, "1m", year, month)
        write_partition(part, path, source="archive")
    rebuild_derived(settings)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    root = tmp_path_factory.mktemp("structure_store")
    config = root / "config" / "settings.yaml"
    config.parent.mkdir()
    config.write_text("symbol: BTCUSDT\n")
    settings = load_settings(config)
    _fill_store(settings)
    for timeframe in TIMEFRAMES:
        build_swings(settings, timeframe, CONFIG)
    return settings, config


def _fingerprint(directory) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_structure_is_built_from_the_store_and_stored_separately(stored, timeframe):
    settings, _ = stored
    candles_before = _fingerprint(settings.paths.candles_dir)
    swings_before = _fingerprint(settings.paths.features_dir / "swings")

    result, path = build_structure(settings, timeframe, CONFIG)

    events = result.events
    assert len(events) > 10
    assert set(events["type"]) == {BOS, CHOCH, INTERNAL_BREAK}
    assert (events["timeframe"] == timeframe).all()
    assert path == structure_path(settings.paths.features_dir, "BTCUSDT", timeframe)
    assert path.as_posix().endswith(
        f"features/structure/symbol=BTCUSDT/timeframe={timeframe}/structure.parquet"
    )
    assert _fingerprint(settings.paths.candles_dir) == candles_before  # candles untouched
    assert _fingerprint(settings.paths.features_dir / "swings") == swings_before  # swings too

    loaded = read_structure(settings.paths.features_dir, "BTCUSDT", timeframe)
    pd.testing.assert_frame_equal(loaded, events)
    meta = read_structure_meta(path)
    assert meta["definition_version"] == DEFINITION_VERSION
    assert (meta["left_bars"], meta["right_bars"], meta["rows"]) == (3, 3, len(events))
    assert meta["counts"] == count_events(events)
    trend_setters = events[events["type"] != INTERNAL_BREAK]
    assert meta["final_state"]["trend"] == trend_setters.iloc[-1]["direction"]
    assert meta["final_state"]["protected"]["price"] == trend_setters.iloc[-1]["protected_price"]


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_events_agree_with_stored_candles_and_stored_swings(stored, timeframe):
    settings, _ = stored
    step = interval_ms(timeframe)
    events = compute_structure(settings, timeframe, CONFIG).events
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", timeframe)
    swings = read_swings(settings.paths.features_dir, "BTCUSDT", timeframe)

    # every break candle is a stored, closed candle and the break price is its close
    closes = candles.set_index("open_time")["close"]
    assert (closes.loc[events["break_time"]].to_numpy() == events["break_price"]).all()
    last_close = int(to_ms(candles["open_time"])[-1]) + step
    assert to_ms(events["timestamp"]).max() <= last_close

    # every broken swing is a swing the Phase 2 engine stored, confirmed before the break candle
    swing_events = events[events["broken_level"] == SWING]
    keys = set(
        zip(swings["formation_time"], swings["confirmation_time"], swings["price"], strict=True)
    )
    for row in swing_events.itertuples(index=False):
        key = (row.broken_swing_time, row.broken_swing_confirmation_time, row.broken_swing_price)
        assert key in keys
    assert (events["broken_swing_confirmation_time"] <= events["break_time"]).all()
    assert not swing_events.duplicated(["broken_swing_time", "direction"]).any()
    assert not events.duplicated(["timestamp"]).any()

    # every protected level is a real candle extreme, taken from candles up to the break candle
    setters = events[events["type"] != INTERNAL_BREAK]
    up = setters["direction"] == "BULLISH"
    by_open = candles.set_index("open_time")
    lows = by_open.loc[setters.loc[up, "protected_time"], "low"].to_numpy()
    highs = by_open.loc[setters.loc[~up, "protected_time"], "high"].to_numpy()
    assert (lows == setters.loc[up, "protected_price"]).all()
    assert (highs == setters.loc[~up, "protected_price"]).all()
    assert (setters["protected_time"] <= setters["break_time"]).all()


def test_rebuilding_gives_identical_results(stored):
    settings, _ = stored
    build_structure(settings, "15m", CONFIG)
    first = read_structure(settings.paths.features_dir, "BTCUSDT", "15m")
    build_structure(settings, "15m", CONFIG)
    pd.testing.assert_frame_equal(
        read_structure(settings.paths.features_dir, "BTCUSDT", "15m"), first
    )


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_date_range_matches_the_full_run_cut_to_that_range(stored, timeframe):
    settings, _ = stored
    start, end = ms("2024-02-03 00:00"), ms("2024-02-20 00:00")
    full = compute_structure(settings, timeframe, CONFIG).events
    break_open = to_ms(full["break_time"])
    expected = full.loc[(break_open >= start) & (break_open < end)].reset_index(drop=True)

    ranged = compute_structure(settings, timeframe, CONFIG, start_ms=start, end_ms=end).events

    assert len(ranged) > 0
    pd.testing.assert_frame_equal(ranged, expected)
    # the first event in the range keeps the trend built up before the range started
    if timeframe != "4h":
        assert ranged.iloc[0]["prior_trend"] != NONE


def test_read_structure_as_of_returns_only_what_was_known(stored):
    settings, _ = stored
    build_structure(settings, "1h", CONFIG)
    everything = read_structure(settings.paths.features_dir, "BTCUSDT", "1h")
    as_of = ms("2024-02-01 00:00")
    known = read_structure(settings.paths.features_dir, "BTCUSDT", "1h", as_of_ms=as_of)
    assert 0 < len(known) < len(everything)
    assert (to_ms(known["timestamp"]) <= as_of).all()

    # identical to running the engine on only the candles that existed then
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", "1h", end_ms=as_of)
    pd.testing.assert_frame_equal(known, detect_structure(candles, "1h", CONFIG).events)


def test_cli_features_structure(stored):
    settings, config = stored
    runner = CliRunner()
    base = ["features", "structure", "--config", str(config)]

    result = runner.invoke(app, base)
    assert result.exit_code == 0, result.output
    for timeframe in TIMEFRAMES:
        assert structure_path(settings.paths.features_dir, "BTCUSDT", timeframe).exists()
        assert f"{timeframe:<4} left=3 right=3" in result.output
    assert "BOS=" in result.output and "CHoCH=" in result.output
    assert "INTERNAL_BREAK=" in result.output

    full = read_structure(settings.paths.features_dir, "BTCUSDT", "4h")
    before = read_structure_meta(structure_path(settings.paths.features_dir, "BTCUSDT", "4h"))
    result = runner.invoke(
        app, [*base, "-t", "4h", "--start", "2024-02-01", "--end", "2024-02-29", "--dry-run"]
    )
    assert result.exit_code == 0 and "not stored" in result.output
    path = structure_path(settings.paths.features_dir, "BTCUSDT", "4h")
    assert read_structure_meta(path) == before  # dry run leaves the file alone

    result = runner.invoke(app, [*base, "-t", "4h", "--start", "2024-02-01", "--end", "2024-02"])
    assert result.exit_code == 0, result.output
    ranged = read_structure(settings.paths.features_dir, "BTCUSDT", "4h")
    break_open = to_ms(full["break_time"])
    expected = full.loc[
        (break_open >= ms("2024-02-01 00:00")) & (break_open < ms("2024-03-01 00:00"))
    ]
    pd.testing.assert_frame_equal(ranged, expected.reset_index(drop=True))

    assert runner.invoke(app, [*base, "-t", "1m"]).exit_code == 2
    assert runner.invoke(app, [*base, "--start", "soon"]).exit_code == 2
    backwards = [*base, "--start", "2024-03-01", "--end", "2024-02-01"]
    assert runner.invoke(app, backwards).exit_code == 2


def test_missing_month_in_the_store_is_not_bridged(tmp_path):
    config = tmp_path / "config" / "settings.yaml"
    config.parent.mkdir()
    config.write_text("symbol: BTCUSDT\n")
    settings = load_settings(config)
    _fill_store(settings)
    partition_path(settings.paths.candles_dir, "BTCUSDT", "1h", 2024, 2).unlink()

    result = compute_structure(settings, "1h", CONFIG)

    assert result.diagnostics.resets == 1
    events = result.events
    march = ms("2024-03-01 00:00")
    after = events[to_ms(events["break_time"]) >= march]
    assert len(after) > 0
    # nothing after the hole refers to a swing from before it, and the trend starts over
    assert (to_ms(after["broken_swing_time"]) >= march).all()
    assert after.iloc[0]["prior_trend"] == NONE
    in_hole = (to_ms(events["break_time"]) >= ms("2024-02-01 00:00")) & (
        to_ms(events["break_time"]) < march
    )
    assert not in_hole.any()


def test_empty_store_gives_empty_result(settings):
    result, path = build_structure(settings, "4h", CONFIG)
    assert result.events.empty
    assert read_structure(settings.paths.features_dir, "BTCUSDT", "4h").empty
    meta = read_structure_meta(path)
    assert meta["rows"] == 0 and meta["final_state"]["trend"] == NONE

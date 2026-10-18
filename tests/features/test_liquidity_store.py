"""Liquidity engine against the Phase 1 candle store (synthetic random-walk data, no network)."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest
from typer.testing import CliRunner

from helpers import fill_random_store, ms
from smc.cli import app
from smc.config import load_settings
from smc.features.liquidity import (
    ACTIVE,
    BSL,
    DEFINITION_VERSION,
    INVALIDATED,
    REASON_GAP,
    SSL,
    SWEPT,
    LiquidityConfig,
    build_liquidity,
    compute_liquidity,
    count_liquidity,
    detect_liquidity,
    liquidity_config_for,
    liquidity_dir,
    parse_source_times,
    read_levels,
    read_liquidity_meta,
    read_sweeps,
)
from smc.features.structure import build_structure
from smc.features.swings import SwingConfig, build_swings, read_swings
from smc.store.parquet import partition_path, read_candles
from smc.timeutils import interval_ms, to_ms

TIMEFRAMES = ["5m", "15m", "1h", "4h"]
SWINGS = SwingConfig(left_bars=3, right_bars=3)
LIQUIDITY = LiquidityConfig(equal_tolerance_bps=5.0)


def _settings(root):
    config = root / "config" / "settings.yaml"
    config.parent.mkdir()
    config.write_text(
        "symbol: BTCUSDT\n"
        "features:\n  liquidity:\n    equal_tolerance_bps: 5.0\n    overrides: {4h: 9.0}\n"
    )
    return load_settings(config), config


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    settings, config = _settings(tmp_path_factory.mktemp("liquidity_store"))
    fill_random_store(settings)
    for timeframe in TIMEFRAMES:
        build_swings(settings, timeframe, SWINGS)
        build_structure(settings, timeframe, SWINGS)
    return settings, config


def _fingerprint(directory) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_liquidity_is_built_from_the_store_and_stored_separately(stored, timeframe):
    settings, _ = stored
    features = settings.paths.features_dir
    before = {
        name: _fingerprint(path)
        for name, path in (
            ("candles", settings.paths.candles_dir),
            ("swings", features / "swings"),
            ("structure", features / "structure"),
        )
    }

    result, directory = build_liquidity(settings, timeframe, SWINGS, LIQUIDITY)

    assert len(result.sweeps) > 10
    assert set(result.sweeps["side"]) == {BSL, SSL}
    assert directory == liquidity_dir(features, "BTCUSDT", timeframe)
    assert directory.as_posix().endswith(f"features/liquidity/symbol=BTCUSDT/timeframe={timeframe}")
    assert sorted(path.name for path in directory.iterdir()) == ["levels.parquet", "sweeps.parquet"]
    assert _fingerprint(settings.paths.candles_dir) == before["candles"]
    assert _fingerprint(features / "swings") == before["swings"]
    assert _fingerprint(features / "structure") == before["structure"]

    pd.testing.assert_frame_equal(read_sweeps(features, "BTCUSDT", timeframe), result.sweeps)
    pd.testing.assert_frame_equal(read_levels(features, "BTCUSDT", timeframe), result.levels)
    meta = read_liquidity_meta(features, "BTCUSDT", timeframe)
    assert meta["definition_version"] == DEFINITION_VERSION
    assert (meta["left_bars"], meta["right_bars"], meta["equal_tolerance_bps"]) == (3, 3, 5.0)
    assert meta["counts"] == count_liquidity(result.levels, result.sweeps)


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_sweeps_agree_with_stored_candles_and_stored_swings(stored, timeframe):
    settings, _ = stored
    step = interval_ms(timeframe)
    result = compute_liquidity(settings, timeframe, SWINGS, LIQUIDITY)
    sweeps, levels = result.sweeps, result.levels
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", timeframe).set_index("open_time")
    swings = read_swings(settings.paths.features_dir, "BTCUSDT", timeframe)

    # every sweep candle is a stored, closed candle that satisfies the sweep formula
    rows = candles.loc[sweeps["sweep_time"]]
    buy = (sweeps["side"] == BSL).to_numpy()
    price = sweeps["level_price"].to_numpy()
    assert (rows["close"].to_numpy() == sweeps["close_price"]).all()
    assert (rows["high"].to_numpy()[buy] > price[buy]).all()
    assert (rows["close"].to_numpy()[buy] < price[buy]).all()
    assert (rows["low"].to_numpy()[~buy] < price[~buy]).all()
    assert (rows["close"].to_numpy()[~buy] > price[~buy]).all()
    last_close = int(to_ms(candles.index)[-1]) + step
    assert to_ms(sweeps["timestamp"]).max() <= last_close

    # every level comes from stored Phase 2 swings, each swing used by exactly one level chain
    assert len(levels) == len(swings)
    formed = set(swings["formation_time"])
    for row in sweeps.itertuples(index=False):
        sources = list(parse_source_times(row.source_times))
        assert len(sources) == row.source_count and set(sources) <= formed
    assert (sweeps["creation_time"] <= sweeps["sweep_time"]).all()
    assert not sweeps["level_id"].duplicated().any()

    # level bookkeeping is consistent
    assert (levels["status"] == SWEPT).sum() == len(sweeps)
    assert levels.loc[levels["status"] == ACTIVE, "end_time"].isna().all()
    assert levels.loc[levels["status"] != ACTIVE, "end_time"].notna().all()
    assert set(levels["status"]) <= {ACTIVE, SWEPT, INVALIDATED}


def test_rebuilding_gives_identical_results(stored):
    settings, _ = stored
    features = settings.paths.features_dir
    build_liquidity(settings, "15m", SWINGS, LIQUIDITY)
    sweeps = read_sweeps(features, "BTCUSDT", "15m")
    levels = read_levels(features, "BTCUSDT", "15m")
    build_liquidity(settings, "15m", SWINGS, LIQUIDITY)
    pd.testing.assert_frame_equal(read_sweeps(features, "BTCUSDT", "15m"), sweeps)
    pd.testing.assert_frame_equal(read_levels(features, "BTCUSDT", "15m"), levels)


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_date_range_matches_the_full_run_cut_to_that_range(stored, timeframe):
    settings, _ = stored
    start, end = ms("2024-02-03 00:00"), ms("2024-02-20 00:00")
    full = compute_liquidity(settings, timeframe, SWINGS, LIQUIDITY).sweeps
    sweep_open = to_ms(full["sweep_time"])
    expected = full.loc[(sweep_open >= start) & (sweep_open < end)].reset_index(drop=True)

    ranged = compute_liquidity(settings, timeframe, SWINGS, LIQUIDITY, start_ms=start, end_ms=end)

    assert len(ranged.sweeps) > 0
    pd.testing.assert_frame_equal(ranged.sweeps, expected)
    # a level created before the range can be swept inside it
    assert (to_ms(ranged.sweeps["creation_time"]) < start).any() or timeframe == "5m"
    assert (to_ms(ranged.levels["creation_time"]) > start).all()


def test_read_as_of_returns_only_what_was_known(stored):
    settings, _ = stored
    features = settings.paths.features_dir
    build_liquidity(settings, "1h", SWINGS, LIQUIDITY)
    as_of = ms("2024-02-01 00:00")
    known_sweeps = read_sweeps(features, "BTCUSDT", "1h", as_of_ms=as_of)
    known_levels = read_levels(features, "BTCUSDT", "1h", as_of_ms=as_of)
    assert 0 < len(known_sweeps) < len(read_sweeps(features, "BTCUSDT", "1h"))
    assert (to_ms(known_sweeps["timestamp"]) <= as_of).all()

    # identical to running the engine on only the candles that existed then
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", "1h", end_ms=as_of)
    then = detect_liquidity(candles, "1h", SWINGS, LIQUIDITY)
    pd.testing.assert_frame_equal(known_sweeps, then.sweeps)
    pd.testing.assert_frame_equal(known_levels, then.levels)


def test_cli_features_liquidity(stored):
    settings, config = stored
    features = settings.paths.features_dir
    runner = CliRunner()
    base = ["features", "liquidity", "--config", str(config)]

    result = runner.invoke(app, base)
    assert result.exit_code == 0, result.output
    for timeframe in TIMEFRAMES:
        assert (liquidity_dir(features, "BTCUSDT", timeframe) / "sweeps.parquet").exists()
    assert "5m   left=3 right=3 equal_tolerance=5bps" in result.output
    assert "4h   left=3 right=3 equal_tolerance=9bps" in result.output  # per-timeframe override
    assert liquidity_config_for(settings, "4h").equal_tolerance_bps == 9.0
    assert "sweeps=" in result.output and "levels=" in result.output

    full = read_sweeps(features, "BTCUSDT", "4h")
    before = read_liquidity_meta(features, "BTCUSDT", "4h")
    ranged = [*base, "-t", "4h", "--start", "2024-02-01", "--end", "2024-02"]
    result = runner.invoke(app, [*ranged, "--dry-run"])
    assert result.exit_code == 0 and "not stored" in result.output
    assert read_liquidity_meta(features, "BTCUSDT", "4h") == before  # dry run leaves files alone

    assert runner.invoke(app, ranged).exit_code == 0
    sweep_open = to_ms(full["sweep_time"])
    in_february = (sweep_open >= ms("2024-02-01 00:00")) & (sweep_open < ms("2024-03-01 00:00"))
    expected = full.loc[in_february]
    pd.testing.assert_frame_equal(
        read_sweeps(features, "BTCUSDT", "4h"), expected.reset_index(drop=True)
    )

    assert runner.invoke(app, [*base, "-t", "1m"]).exit_code == 2
    assert runner.invoke(app, [*base, "--start", "soon"]).exit_code == 2


def test_missing_month_in_the_store_is_not_bridged(tmp_path):
    settings, _ = _settings(tmp_path)
    fill_random_store(settings)
    partition_path(settings.paths.candles_dir, "BTCUSDT", "1h", 2024, 2).unlink()

    result = compute_liquidity(settings, "1h", SWINGS, LIQUIDITY)

    assert result.diagnostics.resets == 1
    march = ms("2024-03-01 00:00")
    gap_closed = march + interval_ms("1h")  # close of the first candle after the hole
    old = result.levels[to_ms(result.levels["creation_time"]) < march]
    # every level still active when the data stopped was invalidated by the gap
    assert (old["status"] != ACTIVE).all()
    by_gap = old[old["end_reason"] == REASON_GAP]
    assert len(by_gap) > 0 and (to_ms(by_gap["end_time"]) == gap_closed).all()
    # no sweep after the hole refers to a level from before it
    after = result.sweeps[to_ms(result.sweeps["sweep_time"]) >= march]
    assert len(after) > 0 and (to_ms(after["creation_time"]) > march).all()


def test_empty_store_gives_empty_result(settings):
    result, _ = build_liquidity(settings, "4h", SWINGS, LIQUIDITY)
    features = settings.paths.features_dir
    assert result.sweeps.empty and result.levels.empty
    assert read_sweeps(features, "BTCUSDT", "4h").empty
    assert read_levels(features, "BTCUSDT", "4h").empty
    assert read_liquidity_meta(features, "BTCUSDT", "4h")["counts"]["sweeps"] == 0

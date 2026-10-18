"""FVG engine against the Phase 1 candle store (synthetic random-walk data, no network)."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest
from typer.testing import CliRunner

from helpers import fill_random_store, ms
from smc.cli import app
from smc.config import load_settings
from smc.features.fvg import (
    ACTIVE,
    BULLISH,
    CREATED,
    DEFINITION_VERSION,
    FILLED,
    INVALIDATED,
    PARTIALLY_FILLED,
    FvgConfig,
    build_fvg,
    compute_fvg,
    count_fvg,
    detect_fvg,
    fvg_config_for,
    fvg_dir,
    read_fvg,
    read_fvg_events,
    read_fvg_meta,
)
from smc.features.liquidity import build_liquidity
from smc.features.structure import build_structure
from smc.features.swings import build_swings
from smc.store.parquet import partition_path, read_candles
from smc.timeutils import interval_ms, to_ms

TIMEFRAMES = ["5m", "15m", "1h", "4h"]


def _settings(root, extra: str = ""):
    config = root / "config" / "settings.yaml"
    config.parent.mkdir()
    config.write_text("symbol: BTCUSDT\n" + extra)
    return load_settings(config), config


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    settings, config = _settings(tmp_path_factory.mktemp("fvg_store"))
    fill_random_store(settings)
    for timeframe in TIMEFRAMES:
        build_swings(settings, timeframe)
        build_structure(settings, timeframe)
        build_liquidity(settings, timeframe)
    return settings, config


def _fingerprint(directory) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_fvg_is_built_from_the_store_and_stored_separately(stored, timeframe):
    settings, _ = stored
    features = settings.paths.features_dir
    others = [settings.paths.candles_dir]
    others += [features / name for name in ("swings", "structure", "liquidity")]
    before = [_fingerprint(path) for path in others]

    result, directory = build_fvg(settings, timeframe)

    assert len(result.fvg) > 10
    assert directory == fvg_dir(features, "BTCUSDT", timeframe)
    assert directory.as_posix().endswith(f"features/fvg/symbol=BTCUSDT/timeframe={timeframe}")
    assert sorted(path.name for path in directory.iterdir()) == ["events.parquet", "fvg.parquet"]
    assert [_fingerprint(path) for path in others] == before  # nothing else was written

    pd.testing.assert_frame_equal(read_fvg(features, "BTCUSDT", timeframe), result.fvg)
    pd.testing.assert_frame_equal(read_fvg_events(features, "BTCUSDT", timeframe), result.events)
    meta = read_fvg_meta(features, "BTCUSDT", timeframe)
    assert (meta["definition_version"], meta["min_gap_bps"]) == (DEFINITION_VERSION, 0.0)
    assert meta["counts"] == count_fvg(result.fvg)
    assert meta["events"] == len(result.events)


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_fvgs_agree_with_stored_candles(stored, timeframe):
    settings, _ = stored
    step = interval_ms(timeframe)
    result = compute_fvg(settings, timeframe)
    fvg, events = result.fvg, result.events
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", timeframe).set_index("open_time")

    # boundaries come from the first and third stored candles, and the gap is strictly positive
    first = candles.loc[fvg["source_candle_1_time"]]
    third = candles.loc[fvg["source_candle_3_time"]]
    bullish = (fvg["direction"] == BULLISH).to_numpy()
    assert (fvg["lower_price"].to_numpy()[bullish] == first["high"].to_numpy()[bullish]).all()
    assert (fvg["upper_price"].to_numpy()[bullish] == third["low"].to_numpy()[bullish]).all()
    assert (fvg["lower_price"].to_numpy()[~bullish] == third["high"].to_numpy()[~bullish]).all()
    assert (fvg["upper_price"].to_numpy()[~bullish] == first["low"].to_numpy()[~bullish]).all()
    assert (fvg["gap_size"] > 0).all()
    assert (to_ms(fvg["creation_time"]) == to_ms(fvg["source_candle_3_time"]) + step).all()
    span = to_ms(fvg["source_candle_3_time"]) - to_ms(fvg["source_candle_1_time"])
    assert (span == 2 * step).all()

    # lifecycle bookkeeping
    assert set(fvg["status"]) <= {ACTIVE, PARTIALLY_FILLED, FILLED, INVALIDATED}
    assert (events["event"] == CREATED).sum() == len(fvg)
    filled = fvg["status"] == FILLED
    assert (fvg.loc[filled, "fill_percentage"] == 100.0).all()
    assert fvg.loc[filled, "full_fill_time"].notna().all()
    assert fvg.loc[~filled, "full_fill_time"].isna().all()
    assert (fvg["bars_to_first_touch"].dropna() >= 1).all()
    last_close = int(to_ms(candles.index)[-1]) + step
    assert to_ms(events["timestamp"]).max() <= last_close


def test_rebuilding_gives_identical_results(stored):
    settings, _ = stored
    features = settings.paths.features_dir
    build_fvg(settings, "15m")
    fvg, events = read_fvg(features, "BTCUSDT", "15m"), read_fvg_events(features, "BTCUSDT", "15m")
    build_fvg(settings, "15m")
    pd.testing.assert_frame_equal(read_fvg(features, "BTCUSDT", "15m"), fvg)
    pd.testing.assert_frame_equal(read_fvg_events(features, "BTCUSDT", "15m"), events)


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_date_range_matches_the_full_run_cut_to_that_range(stored, timeframe):
    settings, _ = stored
    start, end = ms("2024-02-03 00:00"), ms("2024-02-20 00:00")
    full = compute_fvg(settings, timeframe)
    ranged = compute_fvg(settings, timeframe, start_ms=start, end_ms=end)

    events_at = to_ms(full.events["timestamp"])
    expected_events = full.events.loc[(events_at > start) & (events_at <= end)]
    assert len(ranged.events) > 0
    pd.testing.assert_frame_equal(ranged.events, expected_events.reset_index(drop=True))

    # the FVGs created in the range, in the state known at the end of the range
    as_of_end = detect_fvg(
        read_candles(settings.paths.candles_dir, "BTCUSDT", timeframe, end_ms=end), timeframe
    ).fvg
    created = to_ms(as_of_end["creation_time"])
    expected = as_of_end.loc[created > start].reset_index(drop=True)
    pd.testing.assert_frame_equal(ranged.fvg, expected)
    assert ranged.fvg["fvg_id"].iloc[0] > 0  # ids are those of the full history


def test_read_as_of_rebuilds_what_was_known(stored):
    settings, _ = stored
    features = settings.paths.features_dir
    build_fvg(settings, "1h")
    as_of = ms("2024-02-01 00:00")
    known = read_fvg(features, "BTCUSDT", "1h", as_of_ms=as_of)
    known_events = read_fvg_events(features, "BTCUSDT", "1h", as_of_ms=as_of)
    assert 0 < len(known) < len(read_fvg(features, "BTCUSDT", "1h"))

    # identical to running the engine on only the candles that existed then
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", "1h", end_ms=as_of)
    then = detect_fvg(candles, "1h")
    pd.testing.assert_frame_equal(known, then.fvg)
    pd.testing.assert_frame_equal(known_events, then.events)


def test_cli_features_fvg(stored):
    settings, config = stored
    features = settings.paths.features_dir
    runner = CliRunner()
    base = ["features", "fvg", "--config", str(config)]

    result = runner.invoke(app, base)
    assert result.exit_code == 0, result.output
    for timeframe in TIMEFRAMES:
        assert (fvg_dir(features, "BTCUSDT", timeframe) / "fvg.parquet").exists()
        assert f"{timeframe:<4} min_gap=0bps" in result.output
    assert "partially filled=" in result.output and "median gap=" in result.output

    full = read_fvg_events(features, "BTCUSDT", "4h")
    before = read_fvg_meta(features, "BTCUSDT", "4h")
    ranged = [*base, "-t", "4h", "--start", "2024-02-01", "--end", "2024-02"]
    result = runner.invoke(app, [*ranged, "--dry-run"])
    assert result.exit_code == 0 and "not stored" in result.output
    assert read_fvg_meta(features, "BTCUSDT", "4h") == before  # dry run leaves files alone

    assert runner.invoke(app, ranged).exit_code == 0
    at = to_ms(full["timestamp"])
    in_february = (at > ms("2024-02-01 00:00")) & (at <= ms("2024-03-01 00:00"))
    pd.testing.assert_frame_equal(
        read_fvg_events(features, "BTCUSDT", "4h"), full.loc[in_february].reset_index(drop=True)
    )

    assert runner.invoke(app, [*base, "-t", "1m"]).exit_code == 2
    assert runner.invoke(app, [*base, "--start", "soon"]).exit_code == 2


def test_min_gap_bps_comes_from_settings(tmp_path):
    settings, _ = _settings(tmp_path, "features:\n  fvg:\n    min_gap_bps: 5.0\n")
    fill_random_store(settings, months=((2024, 1),))
    assert fvg_config_for(settings) == FvgConfig(min_gap_bps=5.0)

    filtered = compute_fvg(settings, "1h").fvg
    everything = compute_fvg(settings, "1h", FvgConfig(min_gap_bps=0.0)).fvg
    assert 0 < len(filtered) < len(everything)
    assert (filtered["gap_size_bps"] >= 5.0).all()
    assert len(filtered) == (everything["gap_size_bps"] >= 5.0).sum()


def test_missing_month_in_the_store_is_not_bridged(tmp_path):
    settings, _ = _settings(tmp_path)
    fill_random_store(settings)
    partition_path(settings.paths.candles_dir, "BTCUSDT", "1h", 2024, 2).unlink()

    result = compute_fvg(settings, "1h")

    assert result.diagnostics.resets == 1
    march = ms("2024-03-01 00:00")
    step = interval_ms("1h")
    old = result.fvg[to_ms(result.fvg["creation_time"]) <= ms("2024-02-01 00:00")]
    # nothing created before the hole is still open, and the open ones ended at the gap
    assert not old["status"].isin([ACTIVE, PARTIALLY_FILLED]).any()
    by_gap = old[old["status"] == INVALIDATED]
    assert len(by_gap) > 0
    assert (by_gap["end_reason"] == "GAP").all()
    assert (to_ms(by_gap["end_time"]) == march + step).all()
    # no FVG was formed from candles on both sides of the hole
    after = result.fvg[to_ms(result.fvg["creation_time"]) > march]
    assert (to_ms(after["source_candle_1_time"]) >= march).all()


def test_empty_store_gives_empty_result(settings):
    result, _ = build_fvg(settings, "4h")
    features = settings.paths.features_dir
    assert result.fvg.empty and result.events.empty
    assert read_fvg(features, "BTCUSDT", "4h").empty
    assert read_fvg(features, "BTCUSDT", "4h", as_of_ms=ms("2024-01-01 00:00")).empty
    assert read_fvg_events(features, "BTCUSDT", "4h").empty
    assert read_fvg_meta(features, "BTCUSDT", "4h")["counts"]["fvg"] == 0

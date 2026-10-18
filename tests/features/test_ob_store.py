"""Order Block engine against the Phase 1 candle store (synthetic random-walk data, no network)."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest
from typer.testing import CliRunner

from helpers import fill_random_store, ms
from smc.cli import app
from smc.config import load_settings
from smc.features.fvg import build_fvg
from smc.features.liquidity import build_liquidity
from smc.features.ob import (
    ACTIVE,
    BULLISH,
    CREATED,
    DEFINITION_VERSION,
    INVALIDATED,
    MITIGATED,
    REASON_GAP,
    build_ob,
    compute_ob,
    count_ob,
    detect_ob,
    ob_dir,
    read_ob,
    read_ob_events,
    read_ob_meta,
)
from smc.features.structure import build_structure
from smc.features.swings import build_swings
from smc.store.parquet import partition_path, read_candles
from smc.timeutils import interval_ms, to_ms

TIMEFRAMES = ["5m", "15m", "1h", "4h"]
OTHER_FEATURES = ("swings", "structure", "liquidity", "fvg")


def _settings(root):
    config = root / "config" / "settings.yaml"
    config.parent.mkdir()
    config.write_text("symbol: BTCUSDT\n")
    return load_settings(config), config


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    settings, config = _settings(tmp_path_factory.mktemp("ob_store"))
    fill_random_store(settings)
    for timeframe in TIMEFRAMES:
        build_swings(settings, timeframe)
        build_structure(settings, timeframe)
        build_liquidity(settings, timeframe)
        build_fvg(settings, timeframe)
    return settings, config


def _fingerprint(directory) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_ob_is_built_from_the_store_and_stored_separately(stored, timeframe):
    settings, _ = stored
    features = settings.paths.features_dir
    others = [settings.paths.candles_dir, *(features / name for name in OTHER_FEATURES)]
    before = [_fingerprint(path) for path in others]

    result, directory = build_ob(settings, timeframe)

    assert len(result.ob) > 10
    assert directory == ob_dir(features, "BTCUSDT", timeframe)
    assert directory.as_posix().endswith(f"features/ob/symbol=BTCUSDT/timeframe={timeframe}")
    assert sorted(path.name for path in directory.iterdir()) == ["events.parquet", "ob.parquet"]
    assert [_fingerprint(path) for path in others] == before  # nothing else was written

    pd.testing.assert_frame_equal(read_ob(features, "BTCUSDT", timeframe), result.ob)
    pd.testing.assert_frame_equal(read_ob_events(features, "BTCUSDT", timeframe), result.events)
    meta = read_ob_meta(features, "BTCUSDT", timeframe)
    assert meta["definition_version"] == DEFINITION_VERSION
    assert meta["counts"] == count_ob(result.ob)
    assert meta["events"] == len(result.events)


def test_ob_needs_only_the_candle_store(tmp_path):
    # no swings, structure, liquidity or FVG files exist in this store at all
    settings, _ = _settings(tmp_path)
    fill_random_store(settings, months=((2024, 1),))
    result, _ = build_ob(settings, "1h")
    assert len(result.ob) > 10
    assert sorted(path.name for path in settings.paths.features_dir.iterdir()) == ["ob"]


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_obs_agree_with_stored_candles(stored, timeframe):
    settings, _ = stored
    step = interval_ms(timeframe)
    result = compute_ob(settings, timeframe)
    ob, events = result.ob, result.events
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", timeframe).set_index("open_time")
    source = candles.loc[ob["source_candle_time"]]
    trigger = candles.loc[ob["trigger_candle_time"]]
    bullish = (ob["direction"] == BULLISH).to_numpy()

    # the zone is the source candle's range, and the source is an opposing candle
    assert (ob["lower_price"].to_numpy() == source["low"].to_numpy()).all()
    assert (ob["upper_price"].to_numpy() == source["high"].to_numpy()).all()
    assert (ob["source_open"].to_numpy() == source["open"].to_numpy()).all()
    assert (ob["source_close"].to_numpy() == source["close"].to_numpy()).all()
    assert (source["close"].to_numpy()[bullish] < source["open"].to_numpy()[bullish]).all()
    assert (source["close"].to_numpy()[~bullish] > source["open"].to_numpy()[~bullish]).all()
    # the trigger candle closed strictly beyond the source, and the OB is known at its close
    assert (trigger["close"].to_numpy()[bullish] > source["high"].to_numpy()[bullish]).all()
    assert (trigger["close"].to_numpy()[~bullish] < source["low"].to_numpy()[~bullish]).all()
    assert (to_ms(ob["creation_time"]) == to_ms(ob["trigger_candle_time"]) + step).all()
    assert (ob["trigger_candle_time"] > ob["source_candle_time"]).all()
    assert (ob["displacement"] > 0).all() and (ob["zone_size"] > 0).all()

    # lifecycle bookkeeping
    assert set(ob["status"]) <= {ACTIVE, MITIGATED, INVALIDATED}
    assert (events["event"] == CREATED).sum() == len(ob)
    ended = ob["status"] == INVALIDATED
    assert ob.loc[ended, "end_time"].notna().all() and ob.loc[~ended, "end_time"].isna().all()
    assert (ob.loc[ob["status"] == ACTIVE, "penetration_percentage"] == 0.0).all()
    assert (ob["bars_to_first_touch"].dropna() >= 1).all()
    assert not ob["source_candle_time"].duplicated().any()  # one OB per source candle
    last_close = int(to_ms(candles.index)[-1]) + step
    assert to_ms(events["timestamp"]).max() <= last_close


def test_rebuilding_gives_identical_results(stored):
    settings, _ = stored
    features = settings.paths.features_dir
    build_ob(settings, "15m")
    ob, events = read_ob(features, "BTCUSDT", "15m"), read_ob_events(features, "BTCUSDT", "15m")
    build_ob(settings, "15m")
    pd.testing.assert_frame_equal(read_ob(features, "BTCUSDT", "15m"), ob)
    pd.testing.assert_frame_equal(read_ob_events(features, "BTCUSDT", "15m"), events)


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_date_range_matches_the_full_run_cut_to_that_range(stored, timeframe):
    settings, _ = stored
    start, end = ms("2024-02-03 00:00"), ms("2024-02-20 00:00")
    full = compute_ob(settings, timeframe)
    ranged = compute_ob(settings, timeframe, start_ms=start, end_ms=end)

    events_at = to_ms(full.events["timestamp"])
    expected_events = full.events.loc[(events_at > start) & (events_at <= end)]
    assert len(ranged.events) > 0
    pd.testing.assert_frame_equal(ranged.events, expected_events.reset_index(drop=True))

    # the OBs created in the range, in the state known at the end of the range
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", timeframe, end_ms=end)
    as_of_end = detect_ob(candles, timeframe).ob
    expected = as_of_end.loc[to_ms(as_of_end["creation_time"]) > start].reset_index(drop=True)
    pd.testing.assert_frame_equal(ranged.ob, expected)
    assert ranged.ob["ob_id"].iloc[0] > 0  # ids are those of the full history


def test_read_as_of_rebuilds_what_was_known(stored):
    settings, _ = stored
    features = settings.paths.features_dir
    build_ob(settings, "1h")
    as_of = ms("2024-02-01 00:00")
    known = read_ob(features, "BTCUSDT", "1h", as_of_ms=as_of)
    known_events = read_ob_events(features, "BTCUSDT", "1h", as_of_ms=as_of)
    assert 0 < len(known) < len(read_ob(features, "BTCUSDT", "1h"))

    # identical to running the engine on only the candles that existed then
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", "1h", end_ms=as_of)
    then = detect_ob(candles, "1h")
    pd.testing.assert_frame_equal(known, then.ob)
    pd.testing.assert_frame_equal(known_events, then.events)


def test_cli_features_ob(stored):
    settings, config = stored
    features = settings.paths.features_dir
    runner = CliRunner()
    base = ["features", "ob", "--config", str(config)]

    result = runner.invoke(app, base)
    assert result.exit_code == 0, result.output
    for timeframe in TIMEFRAMES:
        assert (ob_dir(features, "BTCUSDT", timeframe) / "ob.parquet").exists()
        assert f"{timeframe:<4} candles=" in result.output
    assert "mitigated=" in result.output and "median zone=" in result.output

    full = read_ob_events(features, "BTCUSDT", "4h")
    before = read_ob_meta(features, "BTCUSDT", "4h")
    ranged = [*base, "-t", "4h", "--start", "2024-02-01", "--end", "2024-02"]
    result = runner.invoke(app, [*ranged, "--dry-run"])
    assert result.exit_code == 0 and "not stored" in result.output
    assert read_ob_meta(features, "BTCUSDT", "4h") == before  # dry run leaves files alone

    assert runner.invoke(app, ranged).exit_code == 0
    at = to_ms(full["timestamp"])
    in_february = (at > ms("2024-02-01 00:00")) & (at <= ms("2024-03-01 00:00"))
    pd.testing.assert_frame_equal(
        read_ob_events(features, "BTCUSDT", "4h"), full.loc[in_february].reset_index(drop=True)
    )

    assert runner.invoke(app, [*base, "-t", "1m"]).exit_code == 2
    assert runner.invoke(app, [*base, "--start", "soon"]).exit_code == 2


def test_missing_month_in_the_store_is_not_bridged(tmp_path):
    settings, _ = _settings(tmp_path)
    fill_random_store(settings)
    partition_path(settings.paths.candles_dir, "BTCUSDT", "1h", 2024, 2).unlink()

    result = compute_ob(settings, "1h")

    assert result.diagnostics.resets == 1
    march = ms("2024-03-01 00:00")
    step = interval_ms("1h")
    old = result.ob[to_ms(result.ob["creation_time"]) <= ms("2024-02-01 00:00")]
    # nothing created before the hole is still open, and the open ones ended at the gap
    assert (old["status"] == INVALIDATED).all()
    by_gap = old[old["end_reason"] == REASON_GAP]
    assert len(by_gap) > 0
    assert (to_ms(by_gap["end_time"]) == march + step).all()
    # no OB has its source on one side of the hole and its trigger on the other
    after = result.ob[to_ms(result.ob["creation_time"]) > march]
    assert len(after) > 0 and (to_ms(after["source_candle_time"]) >= march).all()


def test_empty_store_gives_empty_result(settings):
    result, _ = build_ob(settings, "4h")
    features = settings.paths.features_dir
    assert result.ob.empty and result.events.empty
    assert read_ob(features, "BTCUSDT", "4h").empty
    assert read_ob(features, "BTCUSDT", "4h", as_of_ms=ms("2024-01-01 00:00")).empty
    assert read_ob_events(features, "BTCUSDT", "4h").empty
    assert read_ob_meta(features, "BTCUSDT", "4h")["counts"]["ob"] == 0

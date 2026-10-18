"""Setup engine against the Phase 1 candle store (synthetic random-walk data, no network)."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest
from typer.testing import CliRunner

from helpers import fill_random_store, ms
from smc.cli import app
from smc.config import load_settings
from smc.features.fvg import build_fvg, read_fvg, read_fvg_events
from smc.features.liquidity import build_liquidity, read_levels, read_sweeps
from smc.features.ob import build_ob, read_ob, read_ob_events
from smc.features.setups import (
    CANCELLED,
    DEFINITION_VERSION,
    ENTRY_TOUCHED,
    NO_ZONE,
    PENDING,
    build_setups,
    compute_setups,
    count_setups,
    detect_setups,
    read_setup_events,
    read_setups,
    read_setups_meta,
    setups_as_of,
    setups_dir,
)
from smc.features.structure import build_structure, read_structure
from smc.features.swings import build_swings
from smc.store.parquet import partition_path, read_candles
from smc.timeutils import interval_ms, to_ms

TIMEFRAMES = ["5m", "15m", "1h", "4h"]
OTHER_FEATURES = ("swings", "structure", "liquidity", "fvg", "ob")


def _settings(root):
    config = root / "config" / "settings.yaml"
    config.parent.mkdir()
    config.write_text("symbol: BTCUSDT\n")
    return load_settings(config), config


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    settings, config = _settings(tmp_path_factory.mktemp("setups_store"))
    fill_random_store(settings)
    for timeframe in TIMEFRAMES:
        build_swings(settings, timeframe)
        build_structure(settings, timeframe)
        build_liquidity(settings, timeframe)
        build_fvg(settings, timeframe)
        build_ob(settings, timeframe)
    return settings, config


def _fingerprint(directory) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_setups_are_built_from_the_store_and_stored_separately(stored, timeframe):
    settings, _ = stored
    features = settings.paths.features_dir
    others = [settings.paths.candles_dir, *(features / name for name in OTHER_FEATURES)]
    before = [_fingerprint(path) for path in others]

    result, directory = build_setups(settings, timeframe)

    assert len(result.setups) > 10
    assert directory == setups_dir(features, "BTCUSDT", timeframe)
    assert directory.as_posix().endswith(f"features/setups/symbol=BTCUSDT/timeframe={timeframe}")
    assert sorted(path.name for path in directory.iterdir()) == ["events.parquet", "setups.parquet"]
    assert [_fingerprint(path) for path in others] == before  # Phase 1-6 stores untouched

    pd.testing.assert_frame_equal(read_setups(features, "BTCUSDT", timeframe), result.setups)
    pd.testing.assert_frame_equal(read_setup_events(features, "BTCUSDT", timeframe), result.events)
    meta = read_setups_meta(features, "BTCUSDT", timeframe)
    assert meta["definition_version"] == DEFINITION_VERSION
    assert set(meta["input_definition_versions"]) == set(OTHER_FEATURES)
    assert meta["counts"] == count_setups(result.setups)


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_recomputed_features_equal_the_stored_phase_2_to_6_outputs(stored, timeframe):
    settings, _ = stored
    features = settings.paths.features_dir
    used = compute_setups(settings, timeframe).features
    stored_tables = {
        "structure": read_structure(features, "BTCUSDT", timeframe),
        "sweeps": read_sweeps(features, "BTCUSDT", timeframe),
        "levels": read_levels(features, "BTCUSDT", timeframe),
        "fvg": read_fvg(features, "BTCUSDT", timeframe),
        "fvg_events": read_fvg_events(features, "BTCUSDT", timeframe),
        "ob": read_ob(features, "BTCUSDT", timeframe),
        "ob_events": read_ob_events(features, "BTCUSDT", timeframe),
    }
    for name, table in stored_tables.items():
        pd.testing.assert_frame_equal(used[name], table, obj=name)


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_setups_agree_with_the_stored_features_and_candles(stored, timeframe):
    settings, _ = stored
    features = settings.paths.features_dir
    step = interval_ms(timeframe)
    setups = compute_setups(settings, timeframe).setups
    structure = read_structure(features, "BTCUSDT", timeframe)
    anchors = structure[structure["type"] != "INTERNAL_BREAK"].reset_index(drop=True)
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", timeframe).set_index("open_time")

    # every anchor, and only anchors
    per_anchor = setups.drop_duplicates("anchor_id")
    assert per_anchor["creation_time"].tolist() == anchors["timestamp"].tolist()
    assert per_anchor["sl_price"].tolist() == anchors["protected_price"].tolist()
    assert per_anchor["reference_price"].tolist() == anchors["break_price"].tolist()
    assert per_anchor["leg_start_time"].tolist() == anchors["broken_swing_time"].tolist()

    # zones are the stored FVG / OB zones, with all their candles inside the leg
    for kind, table, id_column, first in (
        ("FVG", read_fvg(features, "BTCUSDT", timeframe), "fvg_id", "source_candle_1_time"),
        ("OB", read_ob(features, "BTCUSDT", timeframe), "ob_id", "source_candle_time"),
    ):
        rows = setups[setups["zone_type"] == kind]
        zones = table.set_index(id_column).loc[rows["zone_source_id"].astype("int64")]
        assert (zones["lower_price"].to_numpy() == rows["zone_lower"]).all()
        assert (zones["upper_price"].to_numpy() == rows["zone_upper"]).all()
        assert (zones[first].to_numpy() >= rows["leg_start_time"].to_numpy()).all()
        assert (zones["creation_time"].to_numpy() <= rows["creation_time"].to_numpy()).all()
        expected = rows["direction"].map({"LONG": "BULLISH", "SHORT": "BEARISH"})
        assert (zones["direction"].to_numpy() == expected).all()

    # entry touches are real candles that traded at the entry price
    touched = setups[setups["status"] == ENTRY_TOUCHED]
    candle = candles.loc[touched["entry_touch_time"] - pd.Timedelta(milliseconds=step)]
    long = (touched["direction"] == "LONG").to_numpy()
    entry = touched["entry_price"].to_numpy()
    assert (candle["low"].to_numpy()[long] <= entry[long]).all()
    assert (candle["high"].to_numpy()[~long] >= entry[~long]).all()
    assert set(setups["status"]) <= {PENDING, ENTRY_TOUCHED, CANCELLED, NO_ZONE}


def test_rebuilding_gives_identical_results(stored):
    settings, _ = stored
    features = settings.paths.features_dir
    build_setups(settings, "15m")
    setups = read_setups(features, "BTCUSDT", "15m")
    events = read_setup_events(features, "BTCUSDT", "15m")
    build_setups(settings, "15m")
    pd.testing.assert_frame_equal(read_setups(features, "BTCUSDT", "15m"), setups)
    pd.testing.assert_frame_equal(read_setup_events(features, "BTCUSDT", "15m"), events)


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_date_range_matches_the_full_run_cut_to_that_range(stored, timeframe):
    settings, _ = stored
    start, end = ms("2024-02-03 00:00"), ms("2024-02-20 00:00")
    full = compute_setups(settings, timeframe)
    ranged = compute_setups(settings, timeframe, start_ms=start, end_ms=end)

    events_at = to_ms(full.events["timestamp"])
    expected_events = full.events.loc[(events_at > start) & (events_at <= end)]
    assert len(ranged.events) > 0
    pd.testing.assert_frame_equal(ranged.events, expected_events.reset_index(drop=True))

    as_of_end = setups_as_of(full.events, end)
    expected = as_of_end.loc[to_ms(as_of_end["creation_time"]) > start].reset_index(drop=True)
    pd.testing.assert_frame_equal(ranged.setups, expected)


def test_read_as_of_rebuilds_what_was_known(stored):
    settings, _ = stored
    features = settings.paths.features_dir
    build_setups(settings, "1h")
    as_of = ms("2024-02-01 00:00")
    known = read_setups(features, "BTCUSDT", "1h", as_of_ms=as_of)
    known_events = read_setup_events(features, "BTCUSDT", "1h", as_of_ms=as_of)
    assert 0 < len(known) < len(read_setups(features, "BTCUSDT", "1h"))

    # identical to running everything on only the candles that existed then
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", "1h", end_ms=as_of)
    then = detect_setups(candles, "1h")
    pd.testing.assert_frame_equal(known, then.setups)
    pd.testing.assert_frame_equal(known_events, then.events)
    # and the full table is recoverable from the stored log alone
    everything = read_setups(features, "BTCUSDT", "1h", as_of_ms=ms("2030-01-01 00:00"))
    pd.testing.assert_frame_equal(everything, read_setups(features, "BTCUSDT", "1h"))


def test_cli_features_setups(stored):
    settings, config = stored
    features = settings.paths.features_dir
    runner = CliRunner()
    base = ["features", "setups", "--config", str(config)]

    result = runner.invoke(app, base)
    assert result.exit_code == 0, result.output
    for timeframe in TIMEFRAMES:
        assert (setups_dir(features, "BTCUSDT", timeframe) / "setups.parquet").exists()
        assert f"{timeframe:<4} candles=" in result.output
    assert "entry touched=" in result.output and "superseded=" in result.output

    full = read_setup_events(features, "BTCUSDT", "4h")
    before = read_setups_meta(features, "BTCUSDT", "4h")
    ranged = [*base, "-t", "4h", "--start", "2024-02-01", "--end", "2024-02"]
    result = runner.invoke(app, [*ranged, "--dry-run"])
    assert result.exit_code == 0 and "not stored" in result.output
    assert read_setups_meta(features, "BTCUSDT", "4h") == before  # dry run leaves files alone

    assert runner.invoke(app, ranged).exit_code == 0
    at = to_ms(full["timestamp"])
    in_february = (at > ms("2024-02-01 00:00")) & (at <= ms("2024-03-01 00:00"))
    pd.testing.assert_frame_equal(
        read_setup_events(features, "BTCUSDT", "4h"), full.loc[in_february].reset_index(drop=True)
    )

    assert runner.invoke(app, [*base, "-t", "1m"]).exit_code == 2
    assert runner.invoke(app, [*base, "--start", "soon"]).exit_code == 2


def test_missing_month_in_the_store_is_not_bridged(tmp_path):
    settings, _ = _settings(tmp_path)
    fill_random_store(settings)
    partition_path(settings.paths.candles_dir, "BTCUSDT", "1h", 2024, 2).unlink()

    result = compute_setups(settings, "1h")

    assert result.diagnostics.resets == 1
    february, march = ms("2024-02-01 00:00"), ms("2024-03-01 00:00")
    setups = result.setups
    old = setups[to_ms(setups["creation_time"]) <= february]
    assert not (old["status"] == PENDING).any()  # nothing from before the hole is still pending
    gap_cancelled = old[old["end_reason"] == "GAP"]
    assert (to_ms(gap_cancelled["end_time"]) == march + interval_ms("1h")).all()
    # no setup after the hole has a leg, a zone or a sweep from before it
    after = setups[to_ms(setups["creation_time"]) > march]
    assert len(after) > 0
    assert (to_ms(after["leg_start_time"]) >= march).all()
    zoned = after[after["zone_type"] != "NONE"]
    assert (to_ms(zoned["zone_creation_time"]) > march).all()
    assert (to_ms(after["sweep_time"].dropna()) >= march).all()


def test_empty_store_gives_empty_result(settings):
    result, _ = build_setups(settings, "4h")
    features = settings.paths.features_dir
    assert result.setups.empty and result.events.empty
    assert read_setups(features, "BTCUSDT", "4h").empty
    assert read_setups(features, "BTCUSDT", "4h", as_of_ms=ms("2024-01-01 00:00")).empty
    assert read_setup_events(features, "BTCUSDT", "4h").empty
    assert read_setups_meta(features, "BTCUSDT", "4h")["counts"]["setups"] == 0

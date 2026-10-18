"""Stage 10B: the stored setup-feature dataset, its freeze and its anti-look-ahead audit.

Everything runs on a small random candle store. The store holds no backtest at all, so the
dataset is built, frozen and validated with no outcome in existence.
"""

from __future__ import annotations

import hashlib
import inspect
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

import smc.backtest.engine as backtest_engine
import smc.datasets.audit as audit_module
import smc.datasets.store as store_module
from helpers import fill_random_store
from smc.analysis.phase10 import CONFIRMATION, DEVELOPMENT, EXPLORATION, FORWARD, segment_of
from smc.cli import app
from smc.config import load_settings
from smc.datasets.audit import audit_setup_features
from smc.datasets.register import FEATURE_NAMES, REGISTER, register_hash
from smc.datasets.setup_features import build_setup_features, higher_timeframe
from smc.datasets.store import (
    BUILD_FILE,
    COLUMNS,
    COVERAGE_FILE,
    FEATURES_FILE,
    ID_COLUMNS,
    MANIFEST_FILE,
    REGISTER_FILE,
    DatasetError,
    build_setup_features_dataset,
    compute_setup_feature_table,
    compute_setup_features,
    content_hash,
    dataset_dir,
    read_manifest,
    read_setup_features,
    validate_setup_features,
    write_setup_features,
)
from smc.features.setups import build_setups, compute_setups, setups_dir
from smc.features.swings import swing_config_for
from smc.store.parquet import read_candles
from smc.timeutils import to_ms

TIMEFRAMES = ["5m", "15m", "1h", "4h"]
FEATURES = list(FEATURE_NAMES)


def _settings(root):
    config = root / "config" / "settings.yaml"
    config.parent.mkdir()
    config.write_text("symbol: BTCUSDT\n")
    return load_settings(config), config


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """A candle store with Phase 7 setups and the built dataset. No backtest is ever run."""
    settings, config = _settings(tmp_path_factory.mktemp("phase10_store"))
    fill_random_store(settings)
    for timeframe in TIMEFRAMES:
        build_setups(settings, timeframe)
    manifest = build_setup_features_dataset(settings, TIMEFRAMES)
    return settings, config, manifest


def files(directory, skip=(BUILD_FILE,)) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name not in skip
    }


# --- what the dataset holds ---------------------------------------------------------------------


def test_dataset_layout_and_columns(stored):
    settings, _, manifest = stored
    directory = dataset_dir(settings)
    assert directory.parts[-3:] == ("datasets", "setup_features", "symbol=BTCUSDT")
    assert set(files(directory)) == {
        *[f"timeframe={name}/{FEATURES_FILE}" for name in TIMEFRAMES],
        MANIFEST_FILE, COVERAGE_FILE, REGISTER_FILE,
    }
    assert COLUMNS == ID_COLUMNS + FEATURES and len(FEATURES) == 48
    for timeframe in TIMEFRAMES:
        table = read_setup_features(directory, timeframe)
        assert list(table.columns) == COLUMNS
        assert all(table[name].dtype == "float64" for name in FEATURES)
        assert (table["symbol"] == "BTCUSDT").all() and (table["timeframe"] == timeframe).all()
        assert table["setup_key"].is_unique
        assert table["setup_key"].iloc[0] == f"BTCUSDT:{timeframe}:{table['setup_id'].iloc[0]}"
        assert len(table) == manifest["timeframes"][timeframe]["rows"] > 10


def test_every_phase7_setup_is_present_once_with_its_join_keys(stored):
    settings, _, manifest = stored
    directory = dataset_dir(settings)
    total = 0
    for timeframe in TIMEFRAMES:
        table = read_setup_features(directory, timeframe)
        setups = compute_setups(settings, timeframe).setups
        assert table["setup_id"].tolist() == setups["setup_id"].tolist()
        assert table["anchor_id"].tolist() == setups["anchor_id"].tolist()
        assert (to_ms(table["setup_time"]) == to_ms(setups["creation_time"])).all()
        assert table["direction"].tolist() == setups["direction"].tolist()
        assert table["zone_type"].tolist() == setups["zone_type"].tolist()
        total += len(table)
    assert manifest["row_count"] == total
    assert manifest["join_key"] == ["timeframe", "setup_id"]


def test_stored_values_are_the_registered_formulas(stored):
    settings, _, _ = stored
    table = read_setup_features(dataset_dir(settings), "15m")
    result = compute_setups(settings, "15m")
    candles = read_candles(settings.paths.candles_dir, settings.symbol, "15m")
    higher = [
        higher_timeframe(read_candles(settings.paths.candles_dir, settings.symbol, name), name,
                         swing_config_for(settings, name))
        for name in ("1h", "4h")
    ]
    direct = build_setup_features(candles, "15m", result.setups, result.features, higher)
    for name in FEATURES:
        assert np.array_equal(table[name].to_numpy(), direct[name].to_numpy(), equal_nan=True)


def test_segments_come_from_setup_time_only(stored):
    settings, _, manifest = stored
    table = read_setup_features(dataset_dir(settings), "5m")
    assert table["segment"].tolist() == segment_of(table["setup_time"]).tolist()
    assert set(table["segment"]) == {DEVELOPMENT}  # the test store covers early 2024
    assert set(manifest["segments"]) == {EXPLORATION, DEVELOPMENT, CONFIRMATION, FORWARD}
    assert manifest["segments"][DEVELOPMENT] == manifest["row_count"]
    assert manifest["segment_rule"] == {
        "development_start": "2023-01-01", "confirmation_start": "2025-01-01",
        "freeze_date": "2026-10-03", "forward_start": "2026-10-04",
    }


def test_no_outcome_column_and_no_unregistered_feature(stored):
    settings, _, manifest = stored
    assert manifest["outcomes_joined"] is False
    assert manifest["features"] == FEATURES and manifest["feature_count"] == 48
    assert manifest["register_sha256"] == register_hash()
    banned = {"outcome", "net_r", "gross_r", "fees_r", "exit_time", "exit_price", "status",
              "entry_touch_time", "entry_fill_time", "bars_to_entry", "end_time", "end_reason",
              "trade_id", "holding_bars"}
    assert not banned & set(COLUMNS)
    assert set(COLUMNS) - set(ID_COLUMNS) == set(FEATURES)
    register = pd.read_csv(dataset_dir(settings) / REGISTER_FILE)
    assert register["name"].tolist() == FEATURES


# --- missing values -----------------------------------------------------------------------------


def test_missing_values_stay_empty(stored):
    settings, _, _ = stored
    table = read_setup_features(dataset_dir(settings), "5m")
    setups = compute_setups(settings, "5m").setups
    no_zone = (setups["zone_type"] == "NONE").to_numpy()
    no_sweep = ~setups["has_sweep"].to_numpy()
    is_gap = (setups["zone_type"] == "FVG").to_numpy()
    is_block = (setups["zone_type"] == "OB").to_numpy()
    assert no_sweep.sum() > 10 and is_gap.sum() > 10 and is_block.sum() > 10

    for name in ("sweep_age_bars", "sweep_penetration_bps", "sweep_is_equal_pool",
                 "sweep_source_count"):
        assert table.loc[no_sweep, name].isna().all() and table.loc[~no_sweep, name].notna().all()
    assert (table.loc[no_sweep, "has_sweep"] == 0.0).all()  # a real zero, not an empty value
    assert (table.loc[no_sweep, "sweep_count"] == 0.0).all()
    for name in ("source_run_length", "displacement_bps", "bars_to_trigger"):
        assert table.loc[~is_block, name].isna().all() and table.loc[is_block, name].notna().all()
    assert table.loc[~is_gap, "gap_over_middle_candle_range"].isna().all()
    for name in ("zone_width_bps", "risk_bps", "has_target", "entry_retrace_bps"):
        assert table.loc[no_zone, name].isna().all() and table.loc[~no_zone, name].notna().all()
    no_target = setups["target_price"].isna().to_numpy() & ~no_zone
    assert (table.loc[no_target, "has_target"] == 0.0).all()
    assert table.loc[no_target, "rr"].isna().all()


def test_higher_timeframe_features_follow_the_register(stored):
    settings, _, _ = stored
    directory = dataset_dir(settings)
    hourly = [name for name in FEATURES if name.startswith("htf_1h_")]
    four_hour = [name for name in FEATURES if name.startswith("htf_4h_")]
    for timeframe, filled, empty in (("5m", hourly + four_hour, []),
                                     ("1h", four_hour, hourly),
                                     ("4h", [], hourly + four_hour)):
        table = read_setup_features(directory, timeframe)
        for name in filled:
            assert table[name].notna().any(), (timeframe, name)
        for name in empty:
            assert table[name].isna().all(), (timeframe, name)
    # 4h rows are stored for description, and the register still makes them ineligible
    assert all("4h" not in spec.eligible_timeframes for spec in REGISTER)


def test_coverage_table_counts_filled_and_empty_values(stored):
    settings, _, manifest = stored
    directory = dataset_dir(settings)
    coverage = pd.read_csv(directory / COVERAGE_FILE)
    assert len(coverage) == 48 * len(TIMEFRAMES)
    assert list(coverage.columns) == ["feature", "family", "timeframe", "eligible", "rows",
                                      "filled", "empty", "empty_share"]
    assert (coverage["filled"] + coverage["empty"] == coverage["rows"]).all()
    table = read_setup_features(directory, "1h")
    row = coverage[(coverage["feature"] == "sweep_age_bars") & (coverage["timeframe"] == "1h")]
    assert row["filled"].iloc[0] == table["sweep_age_bars"].notna().sum()
    assert not coverage.loc[coverage["timeframe"] == "4h", "eligible"].any()
    hourly = coverage[(coverage["feature"] == "htf_1h_trend_aligned")]
    assert hourly.set_index("timeframe")["eligible"].to_dict() == {
        "5m": True, "15m": True, "1h": False, "4h": False}
    assert manifest["timeframes"]["4h"]["inference_eligible"] is False
    assert manifest["timeframes"]["1h"]["inference_eligible"] is True


# --- reproducibility and the freeze -------------------------------------------------------------


def test_a_second_build_is_byte_identical(stored, tmp_path):
    settings, _, manifest = stored
    again = build_setup_features_dataset(settings, TIMEFRAMES, tmp_path / "again")
    assert again == manifest
    assert files(dataset_dir(settings, tmp_path / "again")) == files(dataset_dir(settings))
    assert again["dataset_sha256"] == manifest["dataset_sha256"]
    build = json.loads((dataset_dir(settings) / BUILD_FILE).read_text())
    assert build["dataset_sha256"] == manifest["dataset_sha256"] and "generated_at" in build


def test_manifest_records_what_is_needed_to_reproduce(stored):
    settings, _, manifest = stored
    assert manifest == read_manifest(dataset_dir(settings))
    for key in ("dataset", "dataset_version", "symbol", "register_sha256", "features", "schema",
                "row_count", "directions", "zone_types", "segments", "timeframes",
                "dataset_sha256", "id_columns"):
        assert key in manifest, key
    assert manifest["columns"] == COLUMNS and set(manifest["schema"]) == set(COLUMNS)
    assert sum(manifest["directions"].values()) == manifest["row_count"]
    for timeframe in TIMEFRAMES:
        entry = manifest["timeframes"][timeframe]
        assert sum(entry["segments"].values()) == entry["rows"]
        assert sum(entry["directions"].values()) == entry["rows"]
        assert len(entry["content_sha256"]) == len(entry["file_sha256"]) == 64
        assert f"candles/{timeframe}" in entry["sources"]
        for source in ("swings", "structure", "liquidity", "fvg", "ob", "setups"):
            assert f"features/{source}" in entry["sources"]
    assert "candles/4h" in manifest["timeframes"]["5m"]["sources"]
    assert "candles/1h" not in manifest["timeframes"]["4h"]["sources"]


def copy_of(settings, tmp_path):
    directory = dataset_dir(settings, tmp_path / "copy")
    write_setup_features(compute_setup_features(settings, ["1h", "4h"]), directory)
    return directory


def rewrite(path, change) -> None:
    table = pq.read_table(path).to_pandas()
    pq.write_table(pa.Table.from_pandas(change(table), preserve_index=False), path,
                   compression="zstd")


def test_validation_passes_on_the_frozen_dataset_without_any_outcome(stored):
    settings, _, manifest = stored
    data_root = dataset_dir(settings).parents[2]
    assert not (data_root / "backtests").exists()  # no outcome exists anywhere in this store
    assert validate_setup_features(dataset_dir(settings)) == manifest


def test_validation_refuses_a_dataset_that_changed_after_the_freeze(stored, tmp_path):
    settings, _, _ = stored
    directory = copy_of(settings, tmp_path)
    validate_setup_features(directory)
    path = directory / "timeframe=1h" / FEATURES_FILE

    def one_value(table):
        table.loc[3, "rr"] = 9.99
        return table

    original = path.read_bytes()
    rewrite(path, one_value)
    with pytest.raises(DatasetError, match="changed after the freeze"):
        validate_setup_features(directory)

    path.write_bytes(original)
    validate_setup_features(directory)
    rewrite(path, lambda table: table.assign(net_r=1.0))  # an outcome column appears
    with pytest.raises(DatasetError, match="changed after the freeze"):
        validate_setup_features(directory)

    path.write_bytes(original)
    rewrite(path, lambda table: table.iloc[:-1])
    with pytest.raises(DatasetError, match="changed after the freeze"):
        validate_setup_features(directory)

    path.write_bytes(original)
    path.unlink()
    with pytest.raises(DatasetError, match="missing"):
        validate_setup_features(directory)


def test_validation_checks_values_columns_and_the_manifest(stored, tmp_path):
    settings, _, _ = stored
    directory = copy_of(settings, tmp_path)
    manifest_path = directory / MANIFEST_FILE
    original = manifest_path.read_text()

    def edited(**changes) -> None:
        manifest = json.loads(original)
        manifest.update(changes)
        manifest_path.write_text(json.dumps(manifest))

    edited(outcomes_joined=True)
    with pytest.raises(DatasetError, match="registered features"):
        validate_setup_features(directory)
    edited(features=FEATURES[:-1])
    with pytest.raises(DatasetError, match="registered features"):
        validate_setup_features(directory)
    edited(row_count=1)
    with pytest.raises(DatasetError, match="row count"):
        validate_setup_features(directory)
    edited(dataset_sha256="0" * 64)
    with pytest.raises(DatasetError, match="dataset hash"):
        validate_setup_features(directory)
    edited(register_sha256="0" * 64)
    with pytest.raises(DatasetError, match="register"):
        validate_setup_features(directory)

    manifest = json.loads(original)
    manifest["timeframes"]["1h"]["content_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DatasetError, match="values changed"):
        validate_setup_features(directory)
    manifest_path.write_text(original)
    validate_setup_features(directory)
    with pytest.raises(DatasetError, match="no setup-feature dataset"):
        validate_setup_features(tmp_path / "nowhere")


def test_a_changed_register_invalidates_the_dataset(stored, monkeypatch):
    settings, _, _ = stored
    monkeypatch.setattr(store_module, "register_hash", lambda: "f" * 64)
    with pytest.raises(DatasetError, match="register"):
        validate_setup_features(dataset_dir(settings))


def test_content_hash_sees_every_value():
    table = pd.DataFrame({"a": [1.0, np.nan], "b": pd.Series(["x", "y"], dtype="str")})
    base = content_hash(table)
    assert content_hash(table.copy()) == base
    assert content_hash(table.assign(a=[1.0, 0.0])) != base  # empty is not zero
    assert content_hash(table.assign(b=["x", "z"])) != base
    assert content_hash(table.rename(columns={"a": "c"})) != base


def test_build_refuses_setups_that_are_not_the_stored_phase7_setups(stored, tmp_path):
    settings, _, _ = stored
    other, _ = _settings(tmp_path)
    fill_random_store(other, seed=5)
    with pytest.raises(DatasetError, match="stored Phase 7 setups"):
        compute_setup_feature_table(other, "1h")  # setups were never stored
    build_setups(other, "1h")
    compute_setup_feature_table(other, "1h")
    path = setups_dir(other.paths.features_dir, other.symbol, "1h") / "setups.parquet"

    def moved_stop(table):
        table.loc[0, "sl_price"] += 1.0
        return table

    rewrite(path, moved_stop)
    with pytest.raises(DatasetError, match="stored Phase 7 setups"):
        compute_setup_feature_table(other, "1h")


# --- no outcome is read -------------------------------------------------------------------------


def test_the_builder_cannot_reach_an_outcome(stored, monkeypatch):
    settings, _, manifest = stored

    def forbidden(*args, **kwargs):
        raise AssertionError("an outcome table was read while building features")

    for name in ("read_trades", "read_summary", "read_backtest_events", "compute_backtest",
                 "build_backtest"):
        monkeypatch.setattr(backtest_engine, name, forbidden)
    rebuilt = compute_setup_features(settings, ["1h", "4h"])
    for timeframe in ("1h", "4h"):
        assert (rebuilt.manifest["timeframes"][timeframe]["content_sha256"]
                == manifest["timeframes"][timeframe]["content_sha256"])
    for module in (store_module, audit_module):
        source = inspect.getsource(module)
        assert "import smc.backtest" not in source and "from smc.backtest" not in source
        assert "read_trades" not in source and "backtests_dir" not in source


# --- the audit ----------------------------------------------------------------------------------


@pytest.mark.parametrize("timeframe", ["5m", "1h"])
def test_audit_passes_on_the_stored_dataset(stored, timeframe):
    settings, _, _ = stored
    report = audit_setup_features(settings, timeframe, dataset_dir(settings), samples=3)
    assert report["truncation"]["instants"] == 3 and report["truncation"]["rows"] >= 3
    assert report["future_candles"]["rows"] > 50
    assert report["future_candles"]["candles_changed"] > 100
    assert report["future_state"]["rows"] > 50
    higher = report["higher_timeframe"]
    assert higher["4h_open_candle_rewritten"] >= 1
    if timeframe == "5m":
        assert higher["1h_at_close"] > 0 and higher["1h_after_close"] > 0
        assert higher["1h_before_close"] > 0


def test_audit_detects_a_value_that_is_not_the_as_of_value(stored, tmp_path):
    settings, _, _ = stored
    directory = copy_of(settings, tmp_path)
    path = directory / "timeframe=1h" / FEATURES_FILE

    def shifted(table):
        # as if every range had been computed one candle too late
        table["range_20"] = table["range_20"].shift(-1)
        return table

    rewrite(path, shifted)
    with pytest.raises(DatasetError, match="range_20 differs"):
        audit_setup_features(settings, "1h", directory, samples=2)


# --- command line -------------------------------------------------------------------------------


def test_cli_builds_verifies_and_audits(stored, tmp_path):
    settings, config, manifest = stored
    runner = CliRunner()
    output = tmp_path / "cli"
    args = ["--config", str(config), "--output", str(output)]

    dry = runner.invoke(app, ["datasets", "setup-features", *args, "-t", "1h", "--dry-run"])
    assert dry.exit_code == 0 and "not stored (dry run)" in dry.output
    assert not output.exists()

    built = runner.invoke(app, ["datasets", "setup-features", *args, "-t", "1h", "-t", "4h"])
    assert built.exit_code == 0, built.output
    assert "features=48" in built.output and "No outcome was read or joined" in built.output
    directory = dataset_dir(settings, output)
    assert (read_manifest(directory)["timeframes"]["1h"]["content_sha256"]
            == manifest["timeframes"]["1h"]["content_sha256"])

    checked = runner.invoke(app, ["datasets", "verify", *args])
    assert checked.exit_code == 0 and checked.output.startswith("OK")
    audited = runner.invoke(app, ["datasets", "audit", *args, "-t", "4h", "--samples", "2"])
    assert audited.exit_code == 0, audited.output
    assert "every recomputed row equals the stored dataset" in audited.output

    (directory / "timeframe=4h" / FEATURES_FILE).write_bytes(b"not a table")
    failed = runner.invoke(app, ["datasets", "verify", *args])
    assert failed.exit_code == 1 and "FAILED" in failed.output

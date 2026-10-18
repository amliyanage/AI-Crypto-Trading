"""Phase 10 setup-feature dataset: one row per Phase 7 setup, built and frozen before outcomes.

Layout, under `<data>/datasets/setup_features/symbol=<SYMBOL>/`:

    timeframe=<tf>/features.parquet   identity columns plus the 48 registered features
    coverage.csv                      filled / empty counts per feature and timeframe
    manifest.json                     register hash, schema, counts, source and dataset hashes
    build.json                        when it was built (kept out of every hash)

Identity columns let the dataset be joined to Phase 8 outcomes later: `timeframe` and `setup_id`
are the Phase 7 keys, and `setup_key` combines them with the symbol. No outcome is read here:
this module imports nothing from the backtest package and opens nothing under data/backtests.

The setups are rebuilt by the locked setup engine, which also returns the feature tables they
were built from, and must equal the stored Phase 7 setups. Each value is computed as of the
setup's creation time by `build_setup_features`.

Freeze: `manifest.json` records a hash of every file and of every column's values.
`validate_setup_features` recomputes them; later stages must call it before any outcome is
introduced, so a dataset that changed after the freeze is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from smc.analysis.phase10 import PROTOCOL, SEGMENTS, segment_of
from smc.config import Settings
from smc.datasets.register import (
    FEATURE_NAMES,
    HIGHER_TIMEFRAMES,
    PRIMARY_TIMEFRAMES,
    REGISTER,
    register_frame,
    register_hash,
)
from smc.datasets.setup_features import build_setup_features, higher_timeframe
from smc.features.setups import IMMUTABLE_DTYPES, compute_setups, read_setups
from smc.features.swings import swing_config_for
from smc.store.parquet import list_partitions, read_candles
from smc.timeutils import interval_ms, to_ms

DATASET_NAME = "setup_features"
DATASET_VERSION = 1  # bump when the layout or a column meaning changes
FEATURES_FILE = "features.parquet"
MANIFEST_FILE = "manifest.json"
COVERAGE_FILE = "coverage.csv"
REGISTER_FILE = "feature_register.csv"
BUILD_FILE = "build.json"

ID_COLUMNS = ["setup_key", "symbol", "timeframe", "setup_id", "anchor_id", "setup_time",
              "direction", "zone_type", "segment"]
COLUMNS = ID_COLUMNS + list(FEATURE_NAMES)
FEATURE_SOURCES = ("swings", "structure", "liquidity", "fvg", "ob", "setups")


class DatasetError(RuntimeError):
    """The setup-feature dataset cannot be built, or no longer matches its manifest."""


@dataclass
class SetupFeatureDataset:
    tables: dict[str, pd.DataFrame]  # timeframe -> rows
    manifest: dict
    coverage: pd.DataFrame


def dataset_dir(settings: Settings, output_dir: Path | None = None) -> Path:
    root = output_dir or Path(settings.paths.features_dir).parent / "datasets" / DATASET_NAME
    return Path(root) / f"symbol={settings.symbol}"


def _sha256_files(paths: list[Path], base: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(base).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def source_fingerprints(settings: Settings, timeframe: str) -> dict[str, str]:
    """SHA-256 of every stored input of one timeframe: its candles and Phase 2-7 tables."""
    candles_dir = Path(settings.paths.candles_dir)
    features_dir = Path(settings.paths.features_dir)
    step = interval_ms(timeframe)
    needed = [timeframe] + [name for name in HIGHER_TIMEFRAMES if interval_ms(name) > step]
    out = {}
    for name in needed:
        parts = [part.path for part in list_partitions(candles_dir, settings.symbol, name)]
        out[f"candles/{name}"] = _sha256_files(parts, candles_dir)
    for source in FEATURE_SOURCES:
        folder = features_dir / source / f"symbol={settings.symbol}" / f"timeframe={timeframe}"
        files = [path for path in folder.rglob("*") if path.is_file()]
        out[f"features/{source}"] = _sha256_files(files, features_dir)
    return out


def content_hash(table: pd.DataFrame) -> str:
    """SHA-256 of a table's values, column by column, independent of the file encoding."""
    digest = hashlib.sha256()
    for name in table.columns:
        column = table[name]
        digest.update(name.encode())
        if isinstance(column.dtype, pd.DatetimeTZDtype):
            digest.update(to_ms(column).tobytes())
        elif pd.api.types.is_float_dtype(column.dtype):
            digest.update(np.ascontiguousarray(column.to_numpy(dtype="float64")).tobytes())
        elif pd.api.types.is_integer_dtype(column.dtype):
            digest.update(np.ascontiguousarray(column.to_numpy(dtype="int64")).tobytes())
        else:
            digest.update("\x1f".join(column.astype(str).tolist()).encode())
    return digest.hexdigest()


def compute_setup_feature_table(settings: Settings, timeframe: str) -> pd.DataFrame:
    """Identity columns and registered features for every Phase 7 setup of one timeframe."""
    result = compute_setups(settings, timeframe)
    stored = read_setups(settings.paths.features_dir, settings.symbol, timeframe)
    names = list(IMMUTABLE_DTYPES)
    if len(stored) != len(result.setups) or not stored[names].equals(result.setups[names]):
        raise DatasetError(
            f"{timeframe}: the stored Phase 7 setups differ from a fresh run of the locked "
            "setup engine; run `smc features setups` first"
        )
    candles = read_candles(settings.paths.candles_dir, settings.symbol, timeframe)
    step = interval_ms(timeframe)
    higher = [
        higher_timeframe(
            read_candles(settings.paths.candles_dir, settings.symbol, name),
            name,
            swing_config_for(settings, name),
        )
        for name in HIGHER_TIMEFRAMES
        if interval_ms(name) > step
    ]
    features = build_setup_features(candles, timeframe, result.setups, result.features, higher)

    setup_id = features["setup_id"].to_numpy(dtype="int64")
    table = pd.DataFrame(
        {
            "setup_key": pd.Series(
                [f"{settings.symbol}:{timeframe}:{value}" for value in setup_id], dtype="str"
            ),
            "symbol": pd.Series([settings.symbol] * len(features), dtype="str"),
            "timeframe": features["timeframe"].astype("str").to_numpy(),
            "setup_id": setup_id,
            "anchor_id": features["anchor_id"].to_numpy(dtype="int64"),
            "setup_time": pd.DatetimeIndex(features["creation_time"]).as_unit("ms"),
            "direction": features["direction"].astype("str").to_numpy(),
            "zone_type": features["zone_type"].astype("str").to_numpy(),
            "segment": pd.Series(segment_of(features["creation_time"]), dtype="str"),
        }
    )
    for name in FEATURE_NAMES:
        table[name] = features[name].to_numpy(dtype="float64")
    for name in ("setup_key", "symbol", "timeframe", "direction", "zone_type", "segment"):
        table[name] = table[name].astype("str")
    return table[COLUMNS]


def coverage_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Filled and empty counts per feature and timeframe. No outcome, no statistic of value."""
    rows = []
    for timeframe, table in tables.items():
        for spec in REGISTER:
            filled = int(table[spec.name].notna().sum())
            rows.append(
                {
                    "feature": spec.name,
                    "family": spec.family,
                    "timeframe": timeframe,
                    "eligible": timeframe in spec.eligible_timeframes,
                    "rows": len(table),
                    "filled": filled,
                    "empty": len(table) - filled,
                    "empty_share": round((len(table) - filled) / len(table), 6) if len(table)
                    else 0.0,
                }
            )
    return pd.DataFrame(rows)


def _counts(values: pd.Series, order: tuple[str, ...] | None = None) -> dict[str, int]:
    counts = values.value_counts()
    names = order if order is not None else sorted(counts.index)
    return {str(name): int(counts.get(name, 0)) for name in names}


def _timeframe_entry(settings: Settings, timeframe: str, table: pd.DataFrame) -> dict:
    return {
        "rows": len(table),
        "anchors": int(table["anchor_id"].nunique()),
        "inference_eligible": timeframe in PRIMARY_TIMEFRAMES,
        "first_setup_time": str(table["setup_time"].min()) if len(table) else None,
        "last_setup_time": str(table["setup_time"].max()) if len(table) else None,
        "directions": _counts(table["direction"]),
        "zone_types": _counts(table["zone_type"]),
        "segments": _counts(table["segment"], SEGMENTS),
        "content_sha256": content_hash(table),
        "sources": source_fingerprints(settings, timeframe),
    }


def _dataset_hash(timeframes: dict[str, dict]) -> str:
    lines = [f"{name}:{entry['content_sha256']}" for name, entry in sorted(timeframes.items())]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def compute_setup_features(settings: Settings, timeframes: list[str]) -> SetupFeatureDataset:
    """Build the dataset in memory. Reads candles and Phase 2-7 features; reads no outcome."""
    tables = {name: compute_setup_feature_table(settings, name) for name in timeframes}
    entries = {name: _timeframe_entry(settings, name, table) for name, table in tables.items()}
    everything = pd.concat(list(tables.values()), ignore_index=True)
    manifest = {
        "dataset": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "symbol": settings.symbol,
        "register_sha256": register_hash(),
        "feature_count": len(FEATURE_NAMES),
        "features": list(FEATURE_NAMES),
        "id_columns": ID_COLUMNS,
        "columns": COLUMNS,
        "join_key": ["timeframe", "setup_id"],
        "schema": {name: str(everything[name].dtype) for name in COLUMNS},
        "row_count": len(everything),
        "directions": _counts(everything["direction"]),
        "zone_types": _counts(everything["zone_type"]),
        "segments": _counts(everything["segment"], SEGMENTS),
        "segment_rule": {key: value for key, value in asdict(PROTOCOL).items()
                         if key in ("development_start", "confirmation_start", "freeze_date",
                                    "forward_start")},
        "timeframes": entries,
        "dataset_sha256": _dataset_hash(entries),
        "outcomes_joined": False,
    }
    return SetupFeatureDataset(tables, manifest, coverage_table(tables))


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def write_setup_features(dataset: SetupFeatureDataset, directory: Path) -> dict:
    """Store the dataset and its manifest. Returns the manifest, with the file hashes added."""
    directory = Path(directory)
    manifest = json.loads(json.dumps(dataset.manifest))
    for timeframe, table in dataset.tables.items():
        path = directory / f"timeframe={timeframe}" / FEATURES_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(pa.Table.from_pandas(table, preserve_index=False), tmp, compression="zstd")
        os.replace(tmp, path)
        manifest["timeframes"][timeframe]["file_sha256"] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    _write_text(directory / COVERAGE_FILE,
                dataset.coverage.to_csv(index=False, lineterminator="\n"))
    _write_text(directory / REGISTER_FILE, register_frame().to_csv(index=False,
                                                                 lineterminator="\n"))
    _write_text(directory / MANIFEST_FILE, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    build = {"generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "dataset_sha256": manifest["dataset_sha256"], "dataset_version": DATASET_VERSION}
    _write_text(directory / BUILD_FILE, json.dumps(build, indent=2, sort_keys=True) + "\n")
    return manifest


def read_manifest(directory: Path) -> dict:
    path = Path(directory) / MANIFEST_FILE
    if not path.exists():
        raise DatasetError(f"no setup-feature dataset at {directory}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_setup_features(directory: Path, timeframe: str) -> pd.DataFrame:
    path = Path(directory) / f"timeframe={timeframe}" / FEATURES_FILE
    if not path.exists():
        raise DatasetError(f"no setup-feature table for {timeframe} at {directory}")
    table = pq.read_table(path).to_pandas()
    for name in ("setup_key", "symbol", "timeframe", "direction", "zone_type", "segment"):
        table[name] = table[name].astype("str")
    return table


def validate_setup_features(directory: Path) -> dict:
    """Check the stored dataset against its manifest and the frozen register.

    Raises DatasetError if the register changed, a file or a value changed, a column or a row
    is missing, or an outcome was marked as joined. Returns the manifest when everything holds.
    """
    directory = Path(directory)
    manifest = read_manifest(directory)
    if manifest["register_sha256"] != register_hash():
        raise DatasetError("the feature register differs from the one the dataset was built with")
    if manifest["features"] != list(FEATURE_NAMES) or manifest["outcomes_joined"]:
        raise DatasetError("the dataset does not hold exactly the registered features")
    rows = 0
    for timeframe, entry in manifest["timeframes"].items():
        path = directory / f"timeframe={timeframe}" / FEATURES_FILE
        if not path.exists():
            raise DatasetError(f"{timeframe}: the feature table is missing")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["file_sha256"]:
            raise DatasetError(f"{timeframe}: the feature file changed after the freeze")
        table = read_setup_features(directory, timeframe)
        if list(table.columns) != COLUMNS:
            raise DatasetError(f"{timeframe}: unexpected columns in the feature table")
        if len(table) != entry["rows"] or content_hash(table) != entry["content_sha256"]:
            raise DatasetError(f"{timeframe}: the feature values changed after the freeze")
        if table["setup_key"].duplicated().any():
            raise DatasetError(f"{timeframe}: setup keys are not unique")
        rows += len(table)
    if rows != manifest["row_count"]:
        raise DatasetError("the row count differs from the manifest")
    if _dataset_hash(manifest["timeframes"]) != manifest["dataset_sha256"]:
        raise DatasetError("the dataset hash differs from the manifest")
    return manifest


def build_setup_features_dataset(
    settings: Settings, timeframes: list[str], output_dir: Path | None = None
) -> dict:
    """Build, store and validate the dataset. Returns the manifest."""
    directory = dataset_dir(settings, output_dir)
    write_setup_features(compute_setup_features(settings, timeframes), directory)
    return validate_setup_features(directory)

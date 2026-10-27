"""Stage 10C: Exploration Analysis tests.

Verifies:
1. Frozen dataset and register validation before outcomes are loaded.
2. Chronological isolation: EXPLORATION segment only (< 2023-01-01 UTC).
3. Whole-anchor bootstrap determinism and confidence intervals.
4. Minimum sample rules (300 resolved trades) and sensitivity checks.
5. Primary family structure (423 tests) and 4h descriptive isolation.
6. Serialization, file hashes, and CLI execution.
"""

from __future__ import annotations

import hashlib
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from smc.analysis.phase10 import (
    ALL,
    EXPLORATION,
    LONG,
    PROTOCOL,
    SHORT,
    development_family,
)
from smc.cli import app
from smc.config import load_settings
from smc.datasets.exploration import (
    bootstrap_spearman_interval,
    bootstrap_spread_interval,
    evaluate_exploration_test,
    evaluate_sensitivities,
    load_exploration_data,
    validate_dataset_freeze,
)
from smc.datasets.register import register_hash
from smc.datasets.store import DatasetError, dataset_dir, read_manifest


@pytest.fixture(scope="module")
def settings():
    return load_settings()


# --- 1. Dataset freeze and register validation ---


def test_validate_dataset_freeze_matches_frozen_store(settings):
    """Validation succeeds on the frozen dataset and returns the manifest."""
    manifest = validate_dataset_freeze(settings)
    assert manifest["register_sha256"] == register_hash()
    assert len(manifest["dataset_sha256"]) == 64
    assert manifest["row_count"] == 169082


def test_validate_dataset_freeze_refuses_modified_register(settings):
    """Validation raises DatasetError if the register hash differs."""
    with (
        patch("smc.datasets.exploration.register_hash", return_value="f" * 64),
        pytest.raises(DatasetError, match="feature register differs"),
    ):
        validate_dataset_freeze(settings)


def test_validate_dataset_freeze_refuses_tampered_dataset(settings, tmp_path):
    """Validation raises DatasetError if a file in the dataset directory is corrupted."""
    real_dir = dataset_dir(settings)
    manifest = read_manifest(real_dir)

    # Mock directory with an altered manifest
    fake_manifest = dict(manifest)
    fake_manifest["dataset_sha256"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(fake_manifest), encoding="utf-8")

    with pytest.raises(DatasetError):
        validate_dataset_freeze(settings, ds_dir=tmp_path)


# --- 2. Chronological isolation (Exploration segment only) ---


def test_load_exploration_data_strictly_before_2023(settings):
    """Loaded exploration setups are strictly before 2023-01-01 UTC."""
    exp_tables = load_exploration_data(settings, timeframes=["1h", "4h"])
    cutoff = pd.Timestamp("2023-01-01", tz="UTC")

    for tf, df in exp_tables.items():
        assert len(df) > 0, tf
        assert (df["segment"] == EXPLORATION).all(), tf
        assert (df["setup_time"] < cutoff).all(), tf
        # Trade outcome columns are merged
        for col in ("outcome", "net_r", "gross_r", "cost_per_bp", "is_resolved"):
            assert col in df.columns, col


def test_load_exploration_data_fails_on_post_cutoff_data(settings):
    """load_exploration_data aborts if post-cutoff data leaks into exploration."""
    cutoff = pd.Timestamp("2023-01-01", tz="UTC")
    with (
        patch(
            "smc.datasets.exploration.read_setup_features",
            side_effect=lambda directory, tf: pd.DataFrame({
                "setup_id": [1, 2],
                "segment": [EXPLORATION, EXPLORATION],
                "setup_time": [cutoff - pd.Timedelta(days=1), cutoff + pd.Timedelta(days=1)],
            }),
        ),
        patch(
            "smc.datasets.exploration.read_trades",
            side_effect=lambda bt_dir, sym, tf: pd.DataFrame({
                "setup_id": [1, 2],
                "outcome": ["TP", "SL"],
                "net_r": [1.0, -1.0],
                "gross_r": [1.0, -1.0],
                "fees_r": [0.0, 0.0],
                "entry_price": [100.0, 100.0],
                "exit_price": [105.0, 95.0],
                "risk": [5.0, 5.0],
            }),
        ),
        patch("smc.datasets.exploration.validate_dataset_freeze"),
        pytest.raises(DatasetError, match="exploration slice contains setups at or after"),
    ):
        load_exploration_data(settings, timeframes=["1h"])


# --- 3. Whole-anchor bootstrap determinism ---


def test_bootstrap_spread_interval_deterministic():
    """Whole-anchor bootstrap is deterministic given the protocol seed."""
    rng = np.random.default_rng(42)
    n = 500
    clusters = rng.integers(0, 50, size=n)
    values = rng.uniform(0.0, 100.0, size=n)
    net_r = values * 0.01 + rng.normal(0.0, 1.0, size=n)
    edges = np.quantile(values, [0.2, 0.4, 0.6, 0.8])

    ci_1 = bootstrap_spread_interval(values, net_r, clusters, edges, resamples=200, seed=20250101)
    ci_2 = bootstrap_spread_interval(values, net_r, clusters, edges, resamples=200, seed=20250101)
    assert ci_1 == ci_2
    assert not np.isnan(ci_1[0]) and not np.isnan(ci_1[1])
    assert ci_1[0] < ci_1[1]


def test_bootstrap_spearman_interval_deterministic():
    """Spearman bootstrap CI is deterministic given the protocol seed."""
    rng = np.random.default_rng(42)
    n = 500
    clusters = rng.integers(0, 50, size=n)
    values = rng.uniform(0.0, 100.0, size=n)
    net_r = values * 0.05 + rng.normal(0.0, 1.0, size=n)

    ci_1 = bootstrap_spearman_interval(values, net_r, clusters, resamples=200, seed=20250101)
    ci_2 = bootstrap_spearman_interval(values, net_r, clusters, resamples=200, seed=20250101)
    assert ci_1 == ci_2
    assert not np.isnan(ci_1[0]) and not np.isnan(ci_1[1])
    assert ci_1[0] < ci_1[1]


def test_bootstrap_handles_empty_or_degenerate():
    """Bootstrap functions return (nan, nan) for small or degenerate samples."""
    vals = np.array([1.0, 2.0])
    r = np.array([0.5, -0.5])
    c = np.array([0, 1])
    edges = np.array([1.5])

    ci_spread = bootstrap_spread_interval(vals, r, c, edges)
    ci_rho = bootstrap_spearman_interval(vals, r, c)
    assert np.isnan(ci_spread[0]) and np.isnan(ci_spread[1])
    assert np.isnan(ci_rho[0]) and np.isnan(ci_rho[1])


# --- 4. Sensitivity evaluation ---


def test_evaluate_sensitivities_stable_and_unstable():
    """Sensitivity checks pass when sign holds and fail when fee/slippage flips sign."""
    values = np.linspace(0, 100, 100)
    edges = np.quantile(values, [0.2, 0.4, 0.6, 0.8])

    # Strongly positive effect: robust to fees and slippage
    gross_strong = values * 0.1
    cost_per_bp = np.full(100, 0.001)
    cost_ok, slip_ok = evaluate_sensitivities(values, gross_strong, cost_per_bp, edges, base_sign=1)
    assert cost_ok is True
    assert slip_ok is True

    # Effect where top quantile has much higher costs, flipping net spread
    gross_weak = values * 0.01  # Spread = 1.0 - 0.0 = 1.0 R
    cost_varying = np.where(values > 80, 0.2, 0.001)  # Top quantile cost = 0.2 R/bp
    # At 10 bps fee, top quantile fee = 2.0 R, flipping spread to negative
    cost_ok_weak, _ = evaluate_sensitivities(values, gross_weak, cost_varying, edges, base_sign=1)
    assert cost_ok_weak is False


# --- 5. Minimum sample threshold and test evaluation ---


def test_evaluate_exploration_test_under_minimum_sample():
    """Tests with fewer than 300 resolved trades are marked non-evaluable and not significant."""
    n = 150  # Below 300
    df = pd.DataFrame({
        "setup_id": np.arange(n),
        "anchor_id": np.arange(n),
        "direction": [LONG] * n,
        "is_resolved": [True] * n,
        "leg_bars": np.random.randint(5, 50, size=n),
        "net_r": np.random.normal(0, 1, size=n),
        "gross_r": np.random.normal(0, 1, size=n),
        "cost_per_bp": np.full(n, 0.002),
    })

    base_row, q_rows, evidence = evaluate_exploration_test(
        "leg_bars", "1h", ALL, df, protocol=PROTOCOL
    )
    assert base_row["evaluable"] is False
    assert base_row["meets_min_sample"] is False
    assert base_row["significant"] is False
    assert base_row["checks_passed"] is False
    assert len(q_rows) == 0
    assert evidence.significant is False


def test_evaluate_exploration_test_evaluable_sample():
    """Tests with >= 300 resolved trades compute quintiles and correlation."""
    n = 350
    df = pd.DataFrame({
        "setup_id": np.arange(n),
        "anchor_id": np.arange(n) // 2,
        "direction": [LONG] * (n // 2) + [SHORT] * (n - n // 2),
        "is_resolved": [True] * n,
        "leg_bars": np.linspace(10, 50, n),
        "net_r": np.linspace(-0.5, 0.5, n),
        "gross_r": np.linspace(-0.4, 0.6, n),
        "cost_per_bp": np.full(n, 0.001),
    })

    base_row, q_rows, evidence = evaluate_exploration_test(
        "leg_bars", "1h", ALL, df, protocol=PROTOCOL
    )
    assert base_row["evaluable"] is True
    assert base_row["meets_min_sample"] is True
    assert len(q_rows) == 5
    assert not np.isnan(base_row["spearman_net_r"])
    assert not np.isnan(base_row["quintile_spread_net_r"])
    assert evidence.segment == EXPLORATION


# --- 6. Primary multiple-testing family count and 4h descriptive scope ---


def test_primary_family_count():
    """The frozen primary multiple-testing family has exactly 423 tests."""
    fam = development_family()
    assert len(fam) == 423
    # 4h is never in the primary family
    assert not any(tf == "4h" for _, tf, _ in fam)


# --- 7. CLI command, dry-run, output serialization and file hashes ---


def test_cli_phase10_exploration_dry_run(settings):
    """CLI --dry-run computes and reports without writing files to disk."""
    runner = CliRunner()
    result = runner.invoke(app, ["analysis", "phase10-exploration", "-t", "4h", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Stage 10C exploration" in result.output
    assert "not stored (dry run)" in result.output


def test_cli_phase10_exploration_writes_valid_artifacts(settings, tmp_path):
    """CLI invocation writes all 5 expected artifacts with matching hashes."""
    runner = CliRunner()
    output_dir = tmp_path / "exp_out"
    result = runner.invoke(
        app,
        ["analysis", "phase10-exploration", "-t", "1h", "-t", "4h", "--output", str(output_dir)],
    )
    assert result.exit_code == 0, result.output
    assert "stored:" in result.output

    # Check files exist
    assert (output_dir / "manifest.json").exists()
    assert (output_dir / "exploration_features.csv").exists()
    assert (output_dir / "exploration_quintiles.csv").exists()
    assert (output_dir / "exploration_evidence.json").exists()
    assert (output_dir / "report.md").exists()

    # Verify manifest hashes match file content
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stage"] == "10C"
    assert manifest["segment"] == EXPLORATION
    assert manifest["dataset_sha256"] == validate_dataset_freeze(settings)["dataset_sha256"]
    assert manifest["register_sha256"] == register_hash()

    for file_key, stored_hash in manifest["files"].items():
        fname = {
            "features_csv": "exploration_features.csv",
            "quintiles_csv": "exploration_quintiles.csv",
            "evidence_json": "exploration_evidence.json",
            "report_md": "report.md",
        }[file_key]
        actual_hash = hashlib.sha256((output_dir / fname).read_bytes()).hexdigest()
        assert actual_hash == stored_hash, f"Hash mismatch on {fname}"

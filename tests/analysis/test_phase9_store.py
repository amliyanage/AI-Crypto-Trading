"""Phase 9 on stored Phase 8 results: inputs, storage, reproducibility and CLI (no network)."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from helpers import fill_random_store, ms
from smc.analysis.phase9 import (
    ALL,
    ANY,
    BASELINE,
    FULL,
    BaselineMismatch,
    Phase9Config,
    analysis_dir,
    compute_phase9,
    load_baseline_trades,
    write_phase9,
)
from smc.analysis.report import build_report
from smc.backtest.engine import build_backtest, compute_backtest
from smc.backtest.models import FILL_TOUCH, BacktestConfig, backtests_dir
from smc.cli import app
from smc.config import load_settings

TIMEFRAMES = ["5m", "15m", "1h", "4h"]
CONFIG = Phase9Config(bootstrap_resamples=100)
TABLES = [
    "baseline_comparison.csv", "candidates.csv", "combination_summary.csv",
    "cost_sensitivity.csv", "direction_summary.csv", "fill_sensitivity.csv", "meta.json",
    "period_summary.csv", "report.md", "target_summary.csv",
]


def _settings(root):
    config = root / "config" / "settings.yaml"
    config.parent.mkdir()
    config.write_text("symbol: BTCUSDT\n")
    return load_settings(config), config


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    settings, config = _settings(tmp_path_factory.mktemp("phase9_store"))
    fill_random_store(settings)
    for timeframe in TIMEFRAMES:
        build_backtest(settings, timeframe, BASELINE)
    return settings, config


@pytest.fixture(scope="module")
def result(stored):
    settings, _ = stored
    return compute_phase9(settings, TIMEFRAMES, CONFIG)


def _fingerprint(directory) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def test_analysis_reads_the_stored_phase_8_trades(stored, result):
    settings, _ = stored
    trades = load_baseline_trades(settings, TIMEFRAMES)
    summary = result.combination_summary
    full = summary[(summary["segment"] == FULL) & (summary["group"] == "ALL")]
    full = full[full["direction"] == ALL].set_index("timeframe")
    for timeframe in TIMEFRAMES:
        part = trades[trades["timeframe"] == timeframe]
        done = part[part["outcome"].isin(["TP", "SL", "GAP_EXIT"])]
        row = full.loc[timeframe]
        assert row["setups"] == len(part)
        assert row["resolved"] == len(done)
        assert row["total_net_r"] == pytest.approx(done["net_r"].sum())
        assert row["total_gross_r"] == pytest.approx(done["gross_r"].sum())
    assert full.loc["ALL", "setups"] == len(trades) == result.meta["setups"]
    assert result.meta["groups_examined"] == 108 * 5


def test_group_cells_add_up_to_their_margins(result):
    summary = result.combination_summary
    full = summary[(summary["segment"] == FULL) & (summary["direction"] == ALL)]
    for timeframe in [*TIMEFRAMES, "ALL"]:
        rows = full[full["timeframe"] == timeframe].set_index("group")
        for column in ("setups", "resolved", "tp", "sl", "ambiguous"):
            assert rows.loc["BOS", column] + rows.loc["CHOCH", column] == rows.loc["ALL", column]
            assert (
                rows.loc["FVG", column] + rows.loc["OB", column] + rows.loc["NONE", column]
                == rows.loc["ALL", column]
            )
            assert rows.loc["SWEEP", column] + rows.loc["NO_SWEEP", column] == rows.loc[
                "ALL", column
            ]
            assert (
                rows.loc["BOS + SWEEP + FVG", column] + rows.loc["BOS + NO_SWEEP + FVG", column]
                == rows.loc["BOS + FVG", column]
            )
    by_direction = summary[(summary["segment"] == FULL) & (summary["group"] == "ALL")]
    for timeframe in TIMEFRAMES:
        rows = by_direction[by_direction["timeframe"] == timeframe].set_index("direction")
        assert rows.loc["LONG", "setups"] + rows.loc["SHORT", "setups"] == rows.loc[ALL, "setups"]


def test_periods_and_segments_add_up(result):
    summary, periods = result.combination_summary, result.period_summary
    keys = ["timeframe", "structure", "zone", "sweep", "direction"]
    full = summary[summary["segment"] == FULL].set_index(keys)["setups"]
    parts = summary[summary["segment"] != FULL].groupby(keys)["setups"].sum()
    assert (parts.reindex(full.index) == full).all()  # discovery + holdout = full
    yearly = periods.groupby(keys)["setups"].sum()
    assert (yearly.reindex(full.index) == full).all()  # the years cover everything once


def test_fill_sensitivity_is_the_locked_engine_with_the_touch_rule(stored, result):
    settings, _ = stored
    fills = result.fill_sensitivity
    rows = fills[(fills["group"] == "ALL") & (fills["direction"] == ALL)]
    touch_config = BacktestConfig(FILL_TOUCH, 2.0, 5.0, 0.0, 0.0)
    for timeframe in TIMEFRAMES:
        both = rows[rows["timeframe"] == timeframe].set_index("fill_rule")
        touch = compute_backtest(settings, timeframe, touch_config).summary
        through = compute_backtest(settings, timeframe, BASELINE).summary
        assert both.loc["TOUCH", "filled"] == touch["filled"]
        assert both.loc["THROUGH", "filled"] == through["filled"]
        assert both.loc["TOUCH", "total_net_r"] == pytest.approx(touch["total_net_r"])
        assert both.loc["THROUGH", "total_net_r"] == pytest.approx(through["total_net_r"])
        assert both.loc["TOUCH", "filled"] >= both.loc["THROUGH", "filled"]


def test_writing_is_reproducible_and_leaves_phase_1_to_8_stores_alone(stored, result, tmp_path):
    settings, _ = stored
    data_root = settings.paths.features_dir.parent
    before = _fingerprint(data_root)

    first, second = tmp_path / "a", tmp_path / "b"
    write_phase9(result, first, build_report(result))
    again = compute_phase9(settings, TIMEFRAMES, CONFIG)
    write_phase9(again, second, build_report(again))

    assert sorted(path.name for path in first.iterdir()) == TABLES
    assert _fingerprint(first) == _fingerprint(second)  # byte-identical on a second run
    assert _fingerprint(data_root) == before  # nothing under data/ was written
    meta = json.loads((first / "meta.json").read_text())
    assert meta["baseline"]["fill_rule"] == "THROUGH" and meta["holdout_start"] == "2025-01-01"
    stored_table = pd.read_csv(first / "combination_summary.csv")
    assert len(stored_table) == len(result.combination_summary)


def test_stored_results_from_another_configuration_are_refused(tmp_path):
    settings, _ = _settings(tmp_path)
    fill_random_store(settings, months=((2024, 1),))
    with pytest.raises(FileNotFoundError, match="smc backtest run"):
        compute_phase9(settings, ["1h"], CONFIG)

    build_backtest(settings, "1h", BacktestConfig(taker_fee_bps=9.0))
    with pytest.raises(BaselineMismatch, match="locked"):
        compute_phase9(settings, ["1h"], CONFIG)

    build_backtest(settings, "1h", BASELINE, start_ms=ms("2024-01-10 00:00"))
    with pytest.raises(BaselineMismatch, match="date range"):
        compute_phase9(settings, ["1h"], CONFIG)

    build_backtest(settings, "1h", BASELINE)
    assert compute_phase9(settings, ["1h"], CONFIG, fill_sensitivity=False).meta["setups"] > 0


def test_date_range_selects_setups_by_creation_time(stored):
    settings, _ = stored
    start, end = ms("2024-02-01 00:00"), ms("2024-03-01 00:00")
    ranged = compute_phase9(
        settings, ["1h"], CONFIG, start_ms=start, end_ms=end, fill_sensitivity=False
    )
    trades = load_baseline_trades(settings, ["1h"])
    inside = trades[(trades["setup_time"] >= pd.Timestamp(start, unit="ms", tz="UTC"))
                    & (trades["setup_time"] < pd.Timestamp(end, unit="ms", tz="UTC"))]
    assert ranged.meta["setups"] == len(inside)
    assert ranged.period_summary["period"].unique().tolist() == [2024]
    assert ranged.fill_sensitivity.empty
    assert ranged.meta["fill_sensitivity"] is False


def test_holdout_segment_follows_the_configured_date(stored):
    settings, _ = stored
    config = Phase9Config(holdout_start="2024-02-15", bootstrap_resamples=50)
    result = compute_phase9(settings, ["4h"], config, fill_sensitivity=False)
    summary = result.combination_summary
    rows = summary[(summary["group"] == "ALL") & (summary["direction"] == ALL)].set_index("segment")
    trades = load_baseline_trades(settings, ["4h"])
    late = (trades["setup_time"] >= pd.Timestamp("2024-02-15", tz="UTC")).sum()
    assert rows.loc["HOLDOUT", "setups"] == late
    assert rows.loc["DISCOVERY", "setups"] == len(trades) - late
    assert set(result.period_summary["segment"]) == {"MIXED"}  # 2024 spans the cut


def test_cli_analysis_phase9(stored, tmp_path):
    settings, config = stored
    runner = CliRunner()
    base = ["analysis", "phase9", "--config", str(config)]
    data_root = settings.paths.features_dir.parent
    backtests_before = _fingerprint(backtests_dir(settings))

    result = runner.invoke(app, [*base, "-t", "1h", "-t", "4h", "--skip-fill-sensitivity"])
    assert result.exit_code == 0, result.output
    directory = analysis_dir(settings)
    assert directory == data_root / "analysis" / "phase9" / "symbol=BTCUSDT"
    assert sorted(path.name for path in directory.iterdir()) == TABLES
    assert "groups examined=324" in result.output  # 108 x (1h, 4h, ALL)
    assert "No group is a validated edge" in result.output
    report = (directory / "report.md").read_text(encoding="utf-8")
    assert "Phase 9: setup performance analysis" in report and "not a forecast" in report
    first = _fingerprint(directory)

    again = runner.invoke(app, [*base, "-t", "1h", "-t", "4h", "--skip-fill-sensitivity"])
    assert again.exit_code == 0 and _fingerprint(directory) == first  # reproducible

    elsewhere = tmp_path / "out"
    options = ["-t", "4h", "--symbol", "btcusdt", "--start", "2024-02-01", "--end", "2024-02",
               "--output", str(elsewhere)]
    result = runner.invoke(app, [*base, *options])
    assert result.exit_code == 0, result.output
    assert (elsewhere / "symbol=BTCUSDT" / "fill_sensitivity.csv").exists()
    fills = pd.read_csv(elsewhere / "symbol=BTCUSDT" / "fill_sensitivity.csv")
    assert set(fills["fill_rule"]) == {"THROUGH", "TOUCH"}
    assert _fingerprint(directory) == first  # the default folder was not touched

    dry = runner.invoke(app, [*base, "-t", "4h", "--skip-fill-sensitivity", "--dry-run",
                              "--output", str(tmp_path / "dry")])
    assert dry.exit_code == 0 and "not stored" in dry.output
    assert not (tmp_path / "dry").exists()

    assert _fingerprint(backtests_dir(settings)) == backtests_before  # Phase 8 outputs untouched
    assert runner.invoke(app, [*base, "--symbol", "ETHUSDT"]).exit_code == 2
    assert runner.invoke(app, [*base, "-t", "1m"]).exit_code == 2
    # the existing commands still work
    assert runner.invoke(app, ["data", "info", "--config", str(config)]).exit_code == 0
    assert runner.invoke(app, ["backtest", "run", "--config", str(config), "-t", "4h",
                               "--dry-run"]).exit_code == 0


def test_cli_explains_a_missing_backtest(tmp_path):
    settings, config = _settings(tmp_path)
    fill_random_store(settings, months=((2024, 1),))
    result = CliRunner().invoke(app, ["analysis", "phase9", "--config", str(config), "-t", "1h"])
    assert result.exit_code == 1
    assert "Phase 9 cannot run" in result.output and "smc backtest run" in result.output


def test_any_and_all_markers_are_the_only_wildcards(result):
    summary = result.combination_summary
    assert set(summary["structure"]) == {ANY, "BOS", "CHOCH"}
    assert set(summary["zone"]) == {ANY, "FVG", "OB", "NONE"}
    assert set(summary["sweep"]) == {ANY, "SWEEP", "NO_SWEEP"}
    assert set(summary["direction"]) == {ALL, "LONG", "SHORT"}

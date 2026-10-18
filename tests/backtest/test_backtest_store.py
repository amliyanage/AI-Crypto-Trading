"""Backtest against the Phase 1 candle store, storage and CLI (synthetic data, no network)."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from backtest_helpers import assert_matches_reference, reference_backtest
from helpers import fill_random_store, ms
from smc.backtest.engine import (
    backtest_dir,
    build_backtest,
    compute_backtest,
    read_backtest_events,
    read_summary,
    read_trades,
    trades_from_events,
)
from smc.backtest.models import (
    DEFINITION_VERSION,
    FILL_TOUCH,
    BacktestConfig,
    backtests_dir,
    load_backtest_config,
)
from smc.cli import app
from smc.config import load_settings
from smc.features.fvg import build_fvg
from smc.features.liquidity import build_liquidity
from smc.features.ob import build_ob
from smc.features.setups import build_setups, compute_setups, read_setups
from smc.features.structure import build_structure
from smc.features.swings import build_swings
from smc.store.parquet import partition_path, read_candles
from smc.timeutils import to_ms

TIMEFRAMES = ["5m", "15m", "1h", "4h"]
FEATURES = ("swings", "structure", "liquidity", "fvg", "ob", "setups")
CONFIG = BacktestConfig()


def _settings(root):
    config = root / "config" / "settings.yaml"
    config.parent.mkdir()
    config.write_text("symbol: BTCUSDT\n")
    return load_settings(config), config


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    settings, config = _settings(tmp_path_factory.mktemp("backtest_store"))
    fill_random_store(settings)
    for timeframe in TIMEFRAMES:
        build_swings(settings, timeframe)
        build_structure(settings, timeframe)
        build_liquidity(settings, timeframe)
        build_fvg(settings, timeframe)
        build_ob(settings, timeframe)
        build_setups(settings, timeframe)
    return settings, config


def _fingerprint(directory) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_backtest_is_stored_separately_and_touches_nothing_else(stored, timeframe):
    settings, _ = stored
    features = settings.paths.features_dir
    others = [settings.paths.candles_dir, *(features / name for name in FEATURES)]
    before = [_fingerprint(path) for path in others]

    result, directory = build_backtest(settings, timeframe, CONFIG)

    root = backtests_dir(settings)
    assert root == features.parent / "backtests"
    assert directory == backtest_dir(root, "BTCUSDT", timeframe)
    assert directory.as_posix().endswith(f"backtests/symbol=BTCUSDT/timeframe={timeframe}")
    assert sorted(path.name for path in directory.iterdir()) == [
        "equity.parquet", "events.parquet", "summary.json", "trades.parquet",
    ]
    assert [_fingerprint(path) for path in others] == before  # Phase 1-7 stores untouched
    assert len(result.trades) > 10

    pd.testing.assert_frame_equal(read_trades(root, "BTCUSDT", timeframe), result.trades)
    pd.testing.assert_frame_equal(read_backtest_events(root, "BTCUSDT", timeframe), result.events)
    stored_summary = read_summary(root, "BTCUSDT", timeframe)
    assert stored_summary["definition_version"] == DEFINITION_VERSION
    assert stored_summary["config"]["fill_rule"] == "THROUGH"
    assert stored_summary["summary"] == json.loads(json.dumps(result.summary))


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_backtest_uses_exactly_the_stored_phase_7_setups(stored, timeframe):
    settings, _ = stored
    trades = compute_backtest(settings, timeframe, CONFIG).trades
    setups = read_setups(settings.paths.features_dir, "BTCUSDT", timeframe)
    assert trades["setup_id"].tolist() == setups["setup_id"].tolist()  # one row per setup
    for ours, theirs in (("entry_price", "entry_price"), ("sl_price", "sl_price"),
                         ("target_price", "target_price"), ("risk", "risk"),
                         ("setup_time", "creation_time"), ("direction", "direction"),
                         ("zone_type", "zone_type"), ("zone_source_id", "zone_source_id")):
        pd.testing.assert_series_equal(trades[ours], setups[theirs], check_names=False)
    # a THROUGH fill is exactly Phase 7's recorded trade-through
    pd.testing.assert_series_equal(
        trades["entry_fill_time"], setups["entry_through_time"], check_names=False
    )


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_stored_data_matches_the_reference_model(stored, timeframe):
    settings, _ = stored
    result = compute_backtest(settings, timeframe, CONFIG)
    candles = read_candles(settings.paths.candles_dir, "BTCUSDT", timeframe)
    setups = compute_setups(settings, timeframe).setups
    assert_matches_reference(result.trades, reference_backtest(candles, setups, timeframe, CONFIG))


def test_rebuilding_gives_byte_identical_files(stored):
    settings, _ = stored
    _, directory = build_backtest(settings, "15m", CONFIG)
    first = _fingerprint(directory)
    build_backtest(settings, "15m", CONFIG)
    assert _fingerprint(directory) == first


def test_stored_trades_are_rebuilt_from_the_event_log(stored):
    settings, _ = stored
    root = backtests_dir(settings)
    build_backtest(settings, "1h", CONFIG)
    events = read_backtest_events(root, "BTCUSDT", "1h")
    pd.testing.assert_frame_equal(
        trades_from_events(events, "1h"), read_trades(root, "BTCUSDT", "1h")
    )
    as_of = ms("2024-02-01 00:00")
    known = read_trades(root, "BTCUSDT", "1h", as_of_ms=as_of)
    assert 0 < len(known) < len(read_trades(root, "BTCUSDT", "1h"))
    # identical to backtesting only the candles that existed then
    then = compute_backtest(settings, "1h", CONFIG, end_ms=as_of)
    pd.testing.assert_frame_equal(known, then.trades)


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_date_range_keeps_the_setups_created_inside_it(stored, timeframe):
    settings, _ = stored
    start, end = ms("2024-02-03 00:00"), ms("2024-02-20 00:00")
    ranged = compute_backtest(settings, timeframe, CONFIG, start_ms=start, end_ms=end)
    upto = compute_backtest(settings, timeframe, CONFIG, end_ms=end)
    expected = upto.trades[to_ms(upto.trades["setup_time"]) > start].reset_index(drop=True)
    assert len(ranged.trades) > 0
    pd.testing.assert_frame_equal(ranged.trades, expected)
    assert (to_ms(ranged.events["timestamp"]) > start).all()
    assert ranged.summary["setups"] == len(ranged.trades)


def test_cli_backtest_run(stored, tmp_path):
    settings, config = stored
    root = backtests_dir(settings)
    runner = CliRunner()
    base = ["backtest", "run", "--config", str(config)]

    result = runner.invoke(app, base)
    assert result.exit_code == 0, result.output
    for timeframe in TIMEFRAMES:
        assert (backtest_dir(root, "BTCUSDT", timeframe) / "trades.parquet").exists()
        assert f"{timeframe:<4} setups=" in result.output
    assert "fill=THROUGH  fees maker/taker=2/5 bps" in result.output
    assert "win rate=" in result.output and "max drawdown=" in result.output
    assert "Not a forecast" in result.output

    before = _fingerprint(backtest_dir(root, "BTCUSDT", "4h"))
    options = ["-t", "4h", "--fill-rule", "touch", "--maker-fee-bps", "1", "--taker-fee-bps", "4",
               "--entry-slippage-bps", "0.5", "--exit-slippage-bps", "2"]
    result = runner.invoke(app, [*base, *options, "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "fill=TOUCH  fees maker/taker=1/4 bps  slippage entry/exit=0.5/2 bps" in result.output
    assert "not stored" in result.output
    assert _fingerprint(backtest_dir(root, "BTCUSDT", "4h")) == before  # dry run writes nothing

    elsewhere = tmp_path / "out"
    result = runner.invoke(app, [*base, *options, "--output", str(elsewhere), "--symbol", "btcusdt",
                                 "--start", "2024-02-01", "--end", "2024-02"])
    assert result.exit_code == 0, result.output
    stored_summary = read_summary(elsewhere, "BTCUSDT", "4h")
    assert stored_summary["config"] == {
        "fill_rule": FILL_TOUCH, "maker_fee_bps": 1.0, "taker_fee_bps": 4.0,
        "entry_slippage_bps": 0.5, "exit_slippage_bps": 2.0,
    }
    assert _fingerprint(backtest_dir(root, "BTCUSDT", "4h")) == before  # default folder untouched

    assert runner.invoke(app, [*base, "--symbol", "ETHUSDT"]).exit_code == 2
    assert runner.invoke(app, [*base, "--fill-rule", "market"]).exit_code == 2
    assert runner.invoke(app, [*base, "-t", "1m"]).exit_code == 2
    assert runner.invoke(app, [*base, "--taker-fee-bps", "-1"]).exit_code == 2
    # the existing commands still work
    assert runner.invoke(app, ["data", "info", "--config", str(config)]).exit_code == 0
    assert runner.invoke(app, ["features", "setups", "--config", str(config), "-t", "4h",
                               "--dry-run"]).exit_code == 0


def test_cli_reads_backtest_yaml_next_to_the_settings_file(stored):
    _, config = stored
    yaml_path = config.parent / "backtest.yaml"
    yaml_path.write_text("fill_rule: TOUCH\nfees:\n  maker_bps: 0.0\n  taker_bps: 0.0\n")
    try:
        result = CliRunner().invoke(
            app, ["backtest", "run", "--config", str(config), "-t", "4h", "--dry-run"]
        )
        assert "fill=TOUCH  fees maker/taker=0/0 bps" in result.output
        assert load_backtest_config(yaml_path).fill_rule == FILL_TOUCH
    finally:
        yaml_path.unlink()


def test_missing_month_is_not_bridged(tmp_path):
    settings, _ = _settings(tmp_path)
    fill_random_store(settings)
    partition_path(settings.paths.candles_dir, "BTCUSDT", "1h", 2024, 2).unlink()
    result = compute_backtest(settings, "1h", CONFIG)
    assert result.resets == 1
    february, march = ms("2024-02-01 00:00"), ms("2024-03-01 00:00")
    old = result.trades[to_ms(result.trades["setup_time"]) <= february]
    # nothing from before the hole is filled or exited after it
    for column in ("entry_fill_time", "exit_time"):
        times = old[column].dropna()
        resolved = old.loc[times.index, "outcome"]
        late = to_ms(times) > march
        assert (resolved[late] == "DATA_GAP").all()
    assert not old["outcome"].isin(["PENDING_END_OF_DATA", "END_OF_DATA"]).any()


def test_empty_store_gives_empty_result(settings):
    result, directory = build_backtest(settings, "4h", CONFIG)
    assert result.trades.empty and result.events.empty and result.equity.empty
    assert read_trades(backtests_dir(settings), "BTCUSDT", "4h").empty
    assert read_summary(backtests_dir(settings), "BTCUSDT", "4h")["summary"]["setups"] == 0
    assert (directory / "summary.json").exists()

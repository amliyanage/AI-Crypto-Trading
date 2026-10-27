"""Command line interface: `smc data backfill | update | verify | info`, `smc features
swings | structure | liquidity | fvg | ob | setups`, `smc backtest run`, `smc analysis
phase9 | phase10-exploration`, `smc datasets setup-features | verify | audit`.

Market-data collection and analysis only. Nothing here places, modifies or cancels orders.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer

from smc.analysis.phase9 import (
    BaselineMismatch,
    analysis_dir,
    compute_phase9,
    write_phase9,
)
from smc.analysis.report import build_report
from smc.backtest.engine import build_backtest
from smc.backtest.models import load_backtest_config
from smc.config import Settings, load_settings
from smc.datasets.audit import audit_setup_features
from smc.datasets.exploration import (
    compute_exploration_analysis,
    exploration_dir,
    write_exploration_analysis,
)
from smc.datasets.store import (
    DatasetError,
    compute_setup_features,
    dataset_dir,
    validate_setup_features,
    write_setup_features,
)
from smc.features.fvg import build_fvg, count_fvg, fvg_config_for
from smc.features.liquidity import build_liquidity, count_liquidity, liquidity_config_for
from smc.features.ob import build_ob, count_ob
from smc.features.setups import build_setups, count_setups
from smc.features.structure import build_structure, count_events
from smc.features.swings import HIGH, SwingConfig, build_swings, swing_config_for
from smc.ingest.pipeline import BinanceSources, MonthResult, SyncResult, sync
from smc.ingest.rest import RestError
from smc.store.parquet import last_open_ms, list_partitions, read_meta
from smc.timeutils import fmt_ms, month_of_ms, parse_date_bound, parse_month
from smc.verify import (
    CrossCheck,
    cross_check_month,
    cross_check_recent,
    verify_derived_consistency,
    verify_interval,
)

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="SMC market analysis toolkit (analysis only - never executes trades).",
)
data_app = typer.Typer(no_args_is_help=True, help="Historical market-data pipeline.")
app.add_typer(data_app, name="data")
features_app = typer.Typer(no_args_is_help=True, help="Features computed from stored candles.")
app.add_typer(features_app, name="features")
backtest_app = typer.Typer(
    no_args_is_help=True,
    help="Historical evaluation of setup candidates. Not a forecast; places no orders.",
)
app.add_typer(backtest_app, name="backtest")
analysis_app = typer.Typer(
    no_args_is_help=True,
    help="Descriptive research on stored results. No strategy, no optimisation.",
)
app.add_typer(analysis_app, name="analysis")
datasets_app = typer.Typer(
    no_args_is_help=True,
    help="Setup-time research datasets. Features only; no outcome is read or joined.",
)
app.add_typer(datasets_app, name="datasets")

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Path to settings.yaml (default: config/settings.yaml)."),
]


def _load(config: Path | None) -> Settings:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        return load_settings(config)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(2) from exc


def _month_arg(value: str | None, option: str):
    if value is None:
        return None
    try:
        return parse_month(value)
    except ValueError as exc:
        typer.echo(f"{option}: {exc}", err=True)
        raise typer.Exit(2) from exc


def _print_month(result: MonthResult) -> None:
    line = f"  {result.label}  {result.action:<8} rows={result.rows:>6,}"
    if result.rows_added:
        line += f"  (+{result.rows_added:,})"
    if result.note:
        line += f"  {result.note}"
    typer.echo(line)
    report = result.report
    if report is not None and not report.ok:
        for text in report.summary_lines(max_gaps=3):
            typer.echo(f"      ! {text}")


def _print_sync(result: SyncResult) -> None:
    rebuilt = ", ".join(f"{k}={v}" for k, v in result.derived_rebuilt.items()) or "none"
    typer.echo(f"Added {result.rows_added:,} new 1m candles (as of {fmt_ms(result.now_ms)}).")
    typer.echo(f"Derived partitions rebuilt: {rebuilt}")


def _run_sync(settings: Settings, start, end) -> None:
    try:
        with BinanceSources(settings) as sources:
            result = sync(settings, sources, start, end, on_month=_print_month)
    except RestError as exc:
        typer.echo(f"Data source error: {exc}", err=True)
        typer.echo("Progress so far is saved; run the command again to resume.", err=True)
        raise typer.Exit(1) from exc
    _print_sync(result)


@data_app.command()
def backfill(
    config: ConfigOption = None,
    start: Annotated[
        str | None, typer.Option(help="First month, YYYY-MM (default: start_date in settings).")
    ] = None,
    end: Annotated[
        str | None, typer.Option(help="Last month, YYYY-MM (default: the current month).")
    ] = None,
) -> None:
    """Download 1m history and build 5m/15m/1h/4h. Resumable; safe to run repeatedly."""
    settings = _load(config)
    start_month = _month_arg(start, "--start") or settings.start_month
    end_month = _month_arg(end, "--end")
    typer.echo(f"Backfilling {settings.symbol} 1m from {start_month[0]}-{start_month[1]:02d}")
    _run_sync(settings, start_month, end_month)


@data_app.command()
def update(config: ConfigOption = None) -> None:
    """Fetch candles closed since the last stored one. Safe to run repeatedly."""
    settings = _load(config)
    last = last_open_ms(settings.paths.candles_dir, settings.symbol, settings.base_interval)
    if last is None:
        typer.echo("No candles stored yet. Run `smc data backfill` first.", err=True)
        raise typer.Exit(1)
    typer.echo(f"Updating {settings.symbol} 1m from {fmt_ms(last)}")
    _run_sync(settings, month_of_ms(last), None)


def _print_cross_check(check: CrossCheck) -> None:
    if check.compared == 0 and not check.missing_in_native:
        typer.echo(f"  {check.interval:<4} vs native ({check.source}): nothing to compare")
        return
    status = "OK" if check.ok else "MISMATCH"
    typer.echo(
        f"  {check.interval:<4} vs native ({check.source}): {status}  "
        f"compared={check.compared} mismatched={check.mismatched} "
        f"missing_in_derived={check.missing_in_derived} "
        f"missing_in_native={check.missing_in_native} "
        f"incomplete_buckets={check.incomplete_buckets}"
    )
    for sample in check.samples:
        typer.echo(f"      mismatch at {sample}")


@data_app.command()
def verify(
    config: ConfigOption = None,
    cross_check: Annotated[
        bool,
        typer.Option(
            "--cross-check/--no-cross-check",
            help="Compare derived candles with Binance native candles (needs network).",
        ),
    ] = True,
    month: Annotated[
        str | None,
        typer.Option(help="Cross-check this month (YYYY-MM) against native monthly archives."),
    ] = None,
    strict: Annotated[bool, typer.Option(help="Also fail when gaps are found.")] = False,
) -> None:
    """Check stored candles for duplicates, gaps, invalid OHLC and unexpected timestamps."""
    settings = _load(config)
    check_month = _month_arg(month, "--month")
    failed = False
    has_gaps = False

    base = settings.base_interval
    if not list_partitions(settings.paths.candles_dir, settings.symbol, base):
        typer.echo("No candles stored yet. Run `smc data backfill` first.", err=True)
        raise typer.Exit(1)

    typer.echo("Stored candles:")
    for interval in [base, *settings.derived_intervals]:
        report = verify_interval(settings, interval)
        failed |= report.has_errors
        has_gaps |= bool(report.gaps)
        status = "ERROR" if report.has_errors else ("GAPS" if report.gaps else "OK")
        lines = report.summary_lines()
        typer.echo(f"  {interval:<4} {status:<5} {lines[0]}")
        for text in lines[1:]:
            typer.echo(f"      {text.strip()}")

    typer.echo("Derived timeframes recomputed from stored 1m:")
    for interval in settings.derived_intervals:
        mismatched = verify_derived_consistency(settings, interval)
        failed |= bool(mismatched)
        detail = "OK" if not mismatched else "STALE/MISMATCH in " + ", ".join(mismatched[:10])
        typer.echo(f"  {interval:<4} {detail}")

    if cross_check:
        typer.echo("Cross-check against Binance native candles:")
        try:
            with BinanceSources(settings) as sources:
                for interval in settings.derived_intervals:
                    if check_month is not None:
                        check = cross_check_month(settings, sources, interval, check_month)
                    else:
                        check = cross_check_recent(settings, sources, interval)
                    failed |= bool(check.mismatched or check.missing_in_derived)
                    _print_cross_check(check)
        except RestError as exc:
            typer.echo(f"  skipped: {exc}", err=True)

    if failed or (strict and has_gaps):
        typer.echo("Verification FAILED.")
        raise typer.Exit(1)
    typer.echo("Verification passed" + (" (gaps reported above)." if has_gaps else "."))


@data_app.command()
def info(config: ConfigOption = None) -> None:
    """Show what is stored: coverage, row counts and size per timeframe."""
    settings = _load(config)
    typer.echo(f"Symbol:      {settings.symbol} (USDT-M perpetual)")
    typer.echo(f"Candles dir: {settings.paths.candles_dir}")
    typer.echo(f"Raw dir:     {settings.paths.raw_dir}")
    typer.echo("")
    typer.echo(f"{'tf':<4} {'months':>6} {'rows':>11} {'size':>9}  coverage (UTC)")
    for interval in [settings.base_interval, *settings.derived_intervals]:
        partitions = list_partitions(settings.paths.candles_dir, settings.symbol, interval)
        if not partitions:
            typer.echo(f"{interval:<4} {0:>6} {0:>11} {'-':>9}  (empty)")
            continue
        metas = [read_meta(p.path) or {} for p in partitions]
        rows = sum(m.get("rows", 0) for m in metas)
        size_mb = sum(p.path.stat().st_size for p in partitions) / 1e6
        coverage = f"{fmt_ms(metas[0]['first_open_ms'])} -> {fmt_ms(metas[-1]['last_open_ms'])}"
        line = f"{interval:<4} {len(partitions):>6} {rows:>11,} {size_mb:>7.1f}MB  {coverage}"
        if interval == settings.base_interval:
            sources: dict[str, int] = {}
            for m in metas:
                sources[m.get("source", "?")] = sources.get(m.get("source", "?"), 0) + 1
            line += "  [" + ", ".join(f"{k}: {v} months" for k, v in sorted(sources.items())) + "]"
        typer.echo(line)


def _date_arg(value: str | None, option: str, *, end: bool = False) -> int | None:
    if value is None:
        return None
    try:
        return parse_date_bound(value, end=end)
    except ValueError as exc:
        typer.echo(f"{option}: {exc}", err=True)
        raise typer.Exit(2) from exc


def _timeframes_arg(settings: Settings, timeframe: list[str] | None) -> list[str]:
    timeframes = timeframe or settings.derived_intervals
    for name in timeframes:
        if name not in settings.derived_intervals:
            allowed = ", ".join(settings.derived_intervals)
            typer.echo(f"--timeframe: {name!r} is not one of {allowed}", err=True)
            raise typer.Exit(2)
    return timeframes


def _range_args(start: str | None, end: str | None) -> tuple[int | None, int | None]:
    start_ms = _date_arg(start, "--start")
    end_ms = _date_arg(end, "--end", end=True)
    if start_ms is not None and end_ms is not None and end_ms <= start_ms:
        typer.echo("--end must not be before --start", err=True)
        raise typer.Exit(2)
    return start_ms, end_ms


TimeframeOption = Annotated[
    list[str] | None,
    typer.Option("--timeframe", "-t", help="Timeframe to process; repeat for several."),
]
StartOption = Annotated[
    str | None, typer.Option(help="First day, YYYY-MM-DD or YYYY-MM, UTC (default: all).")
]
EndOption = Annotated[
    str | None, typer.Option(help="Last day (inclusive), YYYY-MM-DD or YYYY-MM, UTC.")
]
DryRunOption = Annotated[bool, typer.Option(help="Compute and report, but do not store.")]


@features_app.command()
def swings(
    config: ConfigOption = None,
    timeframe: TimeframeOption = None,
    start: StartOption = None,
    end: EndOption = None,
    left: Annotated[int | None, typer.Option(help="Override left_bars.")] = None,
    right: Annotated[int | None, typer.Option(help="Override right_bars.")] = None,
    dry_run: DryRunOption = False,
    show: Annotated[int, typer.Option(help="Number of latest swings to print.")] = 5,
) -> None:
    """Detect confirmed swing highs/lows and store them under data/features/swings/.

    A date range selects swings by the candle that confirmed them. The stored file reflects the
    last run, so run without a range to store the full history.
    """
    settings = _load(config)
    timeframes = _timeframes_arg(settings, timeframe)
    start_ms, end_ms = _range_args(start, end)

    for name in timeframes:
        base = swing_config_for(settings, name)
        try:
            swing_config = SwingConfig(
                left_bars=base.left_bars if left is None else left,
                right_bars=base.right_bars if right is None else right,
                max_strength_lookback=base.max_strength_lookback,
            )
        except ValueError as exc:
            typer.echo(f"Swing settings: {exc}", err=True)
            raise typer.Exit(2) from exc
        result, path = build_swings(
            settings, name, swing_config, start_ms=start_ms, end_ms=end_ms, save=not dry_run
        )
        found, diag = result.swings, result.diagnostics
        highs = int((found["type"] == HIGH).sum())
        typer.echo(
            f"{name:<4} left={swing_config.left_bars} right={swing_config.right_bars}  "
            f"candles={diag.candles_used:,}  swings={len(found):,} "
            f"(high={highs:,} low={len(found) - highs:,})"
        )
        if diag.candles_used == 0:
            typer.echo("     no candles in the store for this range; run `smc data backfill`")
        skipped = {
            "gaps": diag.gaps,
            "incomplete": diag.incomplete,
            "duplicates": diag.duplicates_collapsed + diag.conflicting_duplicates,
            "off_grid": diag.off_grid,
            "invalid": diag.invalid,
        }
        if any(skipped.values()):
            detail = " ".join(f"{key}={value}" for key, value in skipped.items() if value)
            typer.echo(f"     data issues (not filled, windows touching them skipped): {detail}")
        for row in found.tail(show).itertuples(index=False):
            typer.echo(
                f"     {row.type:<4} {row.price:>10.1f}  formed {row.formation_time:%Y-%m-%d %H:%M}"
                f"  confirmed {row.confirmation_time:%Y-%m-%d %H:%M} UTC  strength={row.strength}"
            )
        typer.echo(f"     {'not stored (dry run)' if dry_run else f'stored: {path}'}")


@features_app.command()
def structure(
    config: ConfigOption = None,
    timeframe: TimeframeOption = None,
    start: StartOption = None,
    end: EndOption = None,
    dry_run: DryRunOption = False,
    show: Annotated[int, typer.Option(help="Number of latest events to print.")] = 5,
) -> None:
    """Detect BOS, CHoCH and internal breaks; store them under data/features/structure/.

    Uses the swing settings from the config file. A date range selects events by their break
    candle. The stored file reflects the last run, so run without a range to store everything.
    """
    settings = _load(config)
    timeframes = _timeframes_arg(settings, timeframe)
    start_ms, end_ms = _range_args(start, end)

    for name in timeframes:
        swing_config = swing_config_for(settings, name)
        result, path = build_structure(
            settings, name, swing_config, start_ms=start_ms, end_ms=end_ms, save=not dry_run
        )
        events, diag = result.events, result.diagnostics
        counts = count_events(events)
        typer.echo(
            f"{name:<4} left={swing_config.left_bars} right={swing_config.right_bars}  "
            f"candles={diag.candles_used:,}  swings={diag.swings_used:,}  events={len(events):,}"
        )
        if diag.candles_used == 0:
            typer.echo("     no candles in the store for this range; run `smc data backfill`")
        typer.echo(
            f"     BOS={counts['BOS']:,} (bullish={counts['BOS_BULLISH']:,} "
            f"bearish={counts['BOS_BEARISH']:,})  CHoCH={counts['CHOCH']:,} "
            f"(bullish={counts['CHOCH_BULLISH']:,} bearish={counts['CHOCH_BEARISH']:,})  "
            f"INTERNAL_BREAK={counts['INTERNAL_BREAK']:,} "
            f"(bullish={counts['INTERNAL_BREAK_BULLISH']:,} "
            f"bearish={counts['INTERNAL_BREAK_BEARISH']:,})"
        )
        protected = result.state.protected
        if protected is not None:
            typer.echo(
                f"     trend now={result.state.trend}  protected {protected.kind.lower()} "
                f"{protected.price:.1f} (candle {fmt_ms(protected.time_ms)})"
            )
        if diag.resets or diag.invalid_close:
            typer.echo(
                f"     data issues (not bridged): state resets at gaps={diag.resets} "
                f"invalid closes={diag.invalid_close}"
            )
        for row in events.tail(show).itertuples(index=False):
            typer.echo(
                f"     {row.timestamp:%Y-%m-%d %H:%M} UTC  {row.type:<14} {row.direction:<7} "
                f"close {row.break_price:.1f} vs {row.broken_level.lower()} "
                f"{row.broken_swing_price:.1f} (formed {row.broken_swing_time:%Y-%m-%d %H:%M})"
            )
        typer.echo(f"     {'not stored (dry run)' if dry_run else f'stored: {path}'}")


@features_app.command()
def liquidity(
    config: ConfigOption = None,
    timeframe: TimeframeOption = None,
    start: StartOption = None,
    end: EndOption = None,
    dry_run: DryRunOption = False,
    show: Annotated[int, typer.Option(help="Number of latest sweeps to print.")] = 5,
) -> None:
    """Detect liquidity levels and sweeps; store them under data/features/liquidity/.

    Uses the swing and liquidity settings from the config file. A date range selects sweeps by
    their sweep candle and levels by their creation time. The stored files reflect the last
    run, so run without a range to store everything.
    """
    settings = _load(config)
    timeframes = _timeframes_arg(settings, timeframe)
    start_ms, end_ms = _range_args(start, end)

    for name in timeframes:
        swing_config = swing_config_for(settings, name)
        liquidity_config = liquidity_config_for(settings, name)
        result, directory = build_liquidity(
            settings, name, swing_config, liquidity_config,
            start_ms=start_ms, end_ms=end_ms, save=not dry_run,
        )
        diag = result.diagnostics
        counts = count_liquidity(result.levels, result.sweeps)
        typer.echo(
            f"{name:<4} left={swing_config.left_bars} right={swing_config.right_bars} "
            f"equal_tolerance={liquidity_config.equal_tolerance_bps:g}bps  "
            f"candles={diag.candles_used:,}  swings={diag.swings_used:,}"
        )
        if diag.candles_used == 0:
            typer.echo("     no candles in the store for this range; run `smc data backfill`")
        typer.echo(
            f"     levels={counts['levels']:,}  active={counts['levels_ACTIVE']:,}  "
            f"swept={counts['levels_SWEPT']:,}  invalidated={counts['levels_INVALIDATED']:,} "
            f"(closed through={counts['invalidated_CLOSED_THROUGH']:,} "
            f"merged={counts['invalidated_MERGED']:,} gap={counts['invalidated_GAP']:,})"
        )
        typer.echo(
            f"     sweeps={counts['sweeps']:,}  buy-side={counts['sweeps_BSL']:,} "
            f"sell-side={counts['sweeps_SSL']:,}  swing={counts['sweeps_SWING_HIGH']:,}/"
            f"{counts['sweeps_SWING_LOW']:,} (high/low)  equal={counts['sweeps_EQUAL_HIGH']:,}/"
            f"{counts['sweeps_EQUAL_LOW']:,} (high/low)"
        )
        if diag.resets or diag.invalid_close:
            typer.echo(
                f"     data issues (not bridged): resets at gaps={diag.resets} "
                f"invalid closes={diag.invalid_close}"
            )
        for row in result.sweeps.tail(show).itertuples(index=False):
            extreme = "high" if row.side == "BSL" else "low"
            typer.echo(
                f"     {row.timestamp:%Y-%m-%d %H:%M} UTC  {row.side} {row.source:<10} "
                f"level {row.level_price:.1f} (formed {row.level_time:%Y-%m-%d %H:%M})  "
                f"{extreme} {row.sweep_price:.1f} close {row.close_price:.1f}"
            )
        typer.echo(f"     {'not stored (dry run)' if dry_run else f'stored: {directory}'}")


@features_app.command()
def fvg(
    config: ConfigOption = None,
    timeframe: TimeframeOption = None,
    start: StartOption = None,
    end: EndOption = None,
    dry_run: DryRunOption = False,
    show: Annotated[int, typer.Option(help="Number of latest FVGs to print.")] = 5,
) -> None:
    """Detect fair value gaps and track their fills; store them under data/features/fvg/.

    A date range selects FVGs by their third candle and events by their candle. The stored files
    reflect the last run, so run without a range to store everything.
    """
    settings = _load(config)
    timeframes = _timeframes_arg(settings, timeframe)
    start_ms, end_ms = _range_args(start, end)
    fvg_config = fvg_config_for(settings)

    def number(value: float | None, digits: int) -> str:
        return "-" if value is None else f"{value:,.{digits}f}"

    for name in timeframes:
        result, directory = build_fvg(
            settings, name, fvg_config, start_ms=start_ms, end_ms=end_ms, save=not dry_run
        )
        diag = result.diagnostics
        counts = count_fvg(result.fvg)
        typer.echo(
            f"{name:<4} min_gap={fvg_config.min_gap_bps:g}bps  candles={diag.candles_used:,}  "
            f"fvg={counts['fvg']:,} (bullish={counts['BULLISH']:,} bearish={counts['BEARISH']:,})  "
            f"events={len(result.events):,}"
        )
        if diag.candles_used == 0:
            typer.echo("     no candles in the store for this range; run `smc data backfill`")
        typer.echo(
            f"     active={counts['ACTIVE']:,}  partially filled={counts['PARTIALLY_FILLED']:,}  "
            f"filled={counts['FILLED']:,}  invalidated by gap={counts['INVALIDATED']:,}  "
            f"untouched={counts['untouched']:,}"
        )
        typer.echo(
            f"     median gap={number(counts['median_gap_size'], 1)} "
            f"({number(counts['median_gap_size_bps'], 2)} bps)  median bars to first touch="
            f"{number(counts['median_bars_to_first_touch'], 0)}  to full fill="
            f"{number(counts['median_bars_to_full_fill'], 0)}  touched by next candle="
            f"{number((counts['next_candle_interaction_rate'] or 0) * 100, 1)}%"
        )
        if diag.resets or diag.invalid_close:
            typer.echo(
                f"     data issues (not bridged): resets at gaps={diag.resets} "
                f"invalid closes={diag.invalid_close}"
            )
        for row in result.fvg.tail(show).itertuples(index=False):
            typer.echo(
                f"     {row.creation_time:%Y-%m-%d %H:%M} UTC  {row.direction:<7} "
                f"{row.lower_price:.1f} - {row.upper_price:.1f} ({row.gap_size_bps:.2f} bps)  "
                f"{row.status} {row.fill_percentage:.0f}%"
            )
        typer.echo(f"     {'not stored (dry run)' if dry_run else f'stored: {directory}'}")


@features_app.command()
def ob(
    config: ConfigOption = None,
    timeframe: TimeframeOption = None,
    start: StartOption = None,
    end: EndOption = None,
    dry_run: DryRunOption = False,
    show: Annotated[int, typer.Option(help="Number of latest order blocks to print.")] = 5,
) -> None:
    """Detect order blocks and track their mitigation; store them under data/features/ob/.

    A date range selects OBs by their trigger candle and events by their candle. The stored files
    reflect the last run, so run without a range to store everything.
    """
    settings = _load(config)
    timeframes = _timeframes_arg(settings, timeframe)
    start_ms, end_ms = _range_args(start, end)

    def number(value: float | None, digits: int) -> str:
        return "-" if value is None else f"{value:,.{digits}f}"

    for name in timeframes:
        result, directory = build_ob(
            settings, name, start_ms=start_ms, end_ms=end_ms, save=not dry_run
        )
        diag = result.diagnostics
        counts = count_ob(result.ob)
        typer.echo(
            f"{name:<4} candles={diag.candles_used:,}  ob={counts['ob']:,} "
            f"(bullish={counts['BULLISH']:,} bearish={counts['BEARISH']:,})  "
            f"events={len(result.events):,}"
        )
        if diag.candles_used == 0:
            typer.echo("     no candles in the store for this range; run `smc data backfill`")
        typer.echo(
            f"     active={counts['ACTIVE']:,}  mitigated={counts['MITIGATED']:,}  "
            f"invalidated={counts['INVALIDATED']:,} "
            f"(closed through={counts['invalidated_CLOSED_THROUGH']:,} "
            f"gap={counts['invalidated_GAP']:,})"
        )
        typer.echo(
            f"     median zone={number(counts['median_zone_size'], 1)} "
            f"({number(counts['median_zone_size_bps'], 2)} bps)  median displacement="
            f"{number(counts['median_displacement_bps'], 2)} bps  median bars to first touch="
            f"{number(counts['median_bars_to_first_touch'], 0)}  to invalidation="
            f"{number(counts['median_bars_to_invalidation'], 0)}"
        )
        if diag.resets:
            typer.echo(f"     data issues (not bridged): resets at gaps={diag.resets}")
        for row in result.ob.tail(show).itertuples(index=False):
            typer.echo(
                f"     {row.creation_time:%Y-%m-%d %H:%M} UTC  {row.direction:<7} "
                f"{row.lower_price:.1f} - {row.upper_price:.1f} "
                f"(source {row.source_candle_time:%Y-%m-%d %H:%M})  "
                f"{row.status} {row.penetration_percentage:.0f}%"
            )
        typer.echo(f"     {'not stored (dry run)' if dry_run else f'stored: {directory}'}")


@features_app.command()
def setups(
    config: ConfigOption = None,
    timeframe: TimeframeOption = None,
    start: StartOption = None,
    end: EndOption = None,
    dry_run: DryRunOption = False,
    show: Annotated[int, typer.Option(help="Number of latest setups to print.")] = 5,
) -> None:
    """Build setup candidates (structure break x zone); store under data/features/setups/.

    Setups are candidates, not trades: nothing is assumed filled. A date range selects setups by
    their anchor candle and events by their candle. The stored files reflect the last run.
    """
    settings = _load(config)
    timeframes = _timeframes_arg(settings, timeframe)
    start_ms, end_ms = _range_args(start, end)

    def number(value: float | None, digits: int) -> str:
        return "-" if value is None else f"{value:,.{digits}f}"

    for name in timeframes:
        result, directory = build_setups(
            settings, name, start_ms=start_ms, end_ms=end_ms, save=not dry_run
        )
        diag = result.diagnostics
        counts = count_setups(result.setups)
        typer.echo(
            f"{name:<4} candles={diag.candles_used:,}  anchors={counts['anchors']:,} "
            f"(BOS={counts['anchors_BOS']:,} CHoCH={counts['anchors_CHOCH']:,})  "
            f"setups={counts['setups']:,} (long={counts['LONG']:,} short={counts['SHORT']:,})"
        )
        if diag.candles_used == 0:
            typer.echo("     no candles in the store for this range; run `smc data backfill`")
        typer.echo(
            f"     zones: FVG={counts['zone_FVG']:,} OB={counts['zone_OB']:,} "
            f"none={counts['zone_NONE']:,}  anchors with sweep={counts['anchors_with_sweep']:,}  "
            f"max zones per anchor={counts['max_zones_per_anchor']}"
        )
        typer.echo(
            f"     pending={counts['PENDING']:,}  entry touched={counts['ENTRY_TOUCHED']:,} "
            f"(traded through={counts['entry_through']:,}, stop reached on that candle="
            f"{counts['sl_reached_on_entry_candle']:,})  superseded="
            f"{counts['cancelled_SUPERSEDED']:,}  gap={counts['cancelled_GAP']:,}"
        )
        typer.echo(
            f"     median bars to entry touch={number(counts['median_bars_to_entry'], 0)}  "
            f"with target={counts['with_target']:,}  median R:R={number(counts['median_rr'], 2)}"
        )
        rejected = diag.zones_rejected_beyond_close + diag.zones_rejected_risk
        if rejected or diag.resets:
            typer.echo(
                f"     zones not used: beyond the close={diag.zones_rejected_beyond_close:,} "
                f"no positive risk={diag.zones_rejected_risk:,}  resets at gaps={diag.resets}"
            )
        for row in result.setups.tail(show).itertuples(index=False):
            where = "-" if row.zone_type == "NONE" else f"entry {row.entry_price:.1f}"
            typer.echo(
                f"     {row.creation_time:%Y-%m-%d %H:%M} UTC  {row.direction:<5} "
                f"{row.confirmation_event:<5} {row.zone_type:<4} {where}  "
                f"stop {row.sl_price:.1f}  {row.status}"
            )
        typer.echo(f"     {'not stored (dry run)' if dry_run else f'stored: {directory}'}")


@backtest_app.command("run")
def backtest_run(
    config: ConfigOption = None,
    backtest_config: Annotated[
        Path | None,
        typer.Option(help="Path to backtest.yaml (default: config/backtest.yaml if present)."),
    ] = None,
    symbol: Annotated[
        str | None, typer.Option(help="Symbol to run (must be the configured symbol).")
    ] = None,
    timeframe: TimeframeOption = None,
    start: StartOption = None,
    end: EndOption = None,
    fill_rule: Annotated[str | None, typer.Option(help="THROUGH or TOUCH.")] = None,
    maker_fee_bps: Annotated[float | None, typer.Option(help="Fee for limit fills.")] = None,
    taker_fee_bps: Annotated[float | None, typer.Option(help="Fee for market fills.")] = None,
    entry_slippage_bps: Annotated[float | None, typer.Option(help="Entry slippage.")] = None,
    exit_slippage_bps: Annotated[float | None, typer.Option(help="Exit slippage.")] = None,
    output: Annotated[
        Path | None, typer.Option(help="Output folder (default: data/backtests).")
    ] = None,
    dry_run: DryRunOption = False,
) -> None:
    """Evaluate every Phase 7 setup on history: fill, stop, target, R, fees, drawdown.

    Each setup is one independent trade of one R. Results describe the past under the stated
    execution assumptions; they are not a forecast. Nothing is filtered or optimised.
    """
    settings = _load(config)
    if symbol is not None and symbol.upper() != settings.symbol:
        typer.echo(f"--symbol: only {settings.symbol} is configured and stored", err=True)
        raise typer.Exit(2)
    timeframes = _timeframes_arg(settings, timeframe)
    start_ms, end_ms = _range_args(start, end)
    config_path = backtest_config
    if config_path is None and config is not None:
        candidate = config.resolve().parent / "backtest.yaml"
        config_path = candidate if candidate.is_file() else None
    try:
        run_config = load_backtest_config(
            config_path,
            fill_rule=fill_rule.upper() if fill_rule else None,
            maker_fee_bps=maker_fee_bps,
            taker_fee_bps=taker_fee_bps,
            entry_slippage_bps=entry_slippage_bps,
            exit_slippage_bps=exit_slippage_bps,
        )
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"Backtest config error: {exc}", err=True)
        raise typer.Exit(2) from exc

    def number(value: float | None, pattern: str = "{:,.3f}") -> str:
        return "-" if value is None else pattern.format(value)

    typer.echo(
        f"fill={run_config.fill_rule}  fees maker/taker={run_config.maker_fee_bps:g}/"
        f"{run_config.taker_fee_bps:g} bps  slippage entry/exit="
        f"{run_config.entry_slippage_bps:g}/{run_config.exit_slippage_bps:g} bps"
    )
    for name in timeframes:
        result, directory = build_backtest(
            settings, name, run_config, start_ms=start_ms, end_ms=end_ms,
            output_dir=output, save=not dry_run,
        )
        s = result.summary
        typer.echo(
            f"{name:<4} setups={s['setups']:,}  filled={s['filled']:,}  "
            f"not filled={s['not_filled']:,} (superseded={s['superseded']:,} "
            f"gap={s['cancelled_gap']:,} pending={s['pending_end_of_data']:,} "
            f"no entry={s['no_entry']:,})"
        )
        if s["setups"] == 0:
            typer.echo("     no setups for this range; run `smc data backfill` first")
        typer.echo(
            f"     TP={s['tp']:,}  SL={s['sl']:,}  gap exit={s['gap_exit']:,}  "
            f"ambiguous={s['ambiguous']:,}  data gap={s['data_gap']:,}  "
            f"open at end={s['end_of_data']:,}"
        )
        typer.echo(
            f"     win rate={number(s['win_rate'], '{:.1%}')}  loss rate="
            f"{number(s['loss_rate'], '{:.1%}')}  ambiguous rate="
            f"{number(s['ambiguous_rate'], '{:.1%}')}  expectancy={number(s['expectancy_r'])} R  "
            f"median={number(s['median_net_r'])} R  profit factor={number(s['profit_factor'])}"
        )
        typer.echo(
            f"     total net={number(s['total_net_r'], '{:,.1f}')} R  gross="
            f"{number(s['total_gross_r'], '{:,.1f}')} R  fees="
            f"{number(s['total_fees_r'], '{:,.1f}')} R  slippage="
            f"{number(s['total_slippage_r'], '{:,.1f}')} R  max drawdown="
            f"{number(s['max_drawdown_r'], '{:,.1f}')} R"
        )
        typer.echo(f"     {'not stored (dry run)' if dry_run else f'stored: {directory}'}")
    typer.echo("Historical result under the stated assumptions. Not a forecast.")


@analysis_app.command("phase9")
def analysis_phase9(
    config: ConfigOption = None,
    symbol: Annotated[
        str | None, typer.Option(help="Symbol to analyse (must be the configured symbol).")
    ] = None,
    timeframe: TimeframeOption = None,
    start: StartOption = None,
    end: EndOption = None,
    output: Annotated[
        Path | None, typer.Option(help="Output folder (default: data/analysis/phase9).")
    ] = None,
    skip_fill_sensitivity: Annotated[
        bool, typer.Option(help="Skip the TOUCH re-run (it replays the whole history).")
    ] = False,
    dry_run: DryRunOption = False,
) -> None:
    """Describe which setup characteristics went with better or worse historical outcomes.

    Reads the stored Phase 8 results (run `smc backtest run` first). Groups setups by structure,
    zone, sweep, direction, timeframe and year, and reports counts and R statistics with sample
    sizes. Research only: it selects no strategy and nothing in it is a forecast.
    """
    settings = _load(config)
    if symbol is not None and symbol.upper() != settings.symbol:
        typer.echo(f"--symbol: only {settings.symbol} is configured and stored", err=True)
        raise typer.Exit(2)
    timeframes = _timeframes_arg(settings, timeframe)
    start_ms, end_ms = _range_args(start, end)
    try:
        result = compute_phase9(
            settings, timeframes, start_ms=start_ms, end_ms=end_ms,
            fill_sensitivity=not skip_fill_sensitivity,
        )
    except (BaselineMismatch, FileNotFoundError) as exc:
        typer.echo(f"Phase 9 cannot run: {exc}", err=True)
        raise typer.Exit(1) from exc

    meta = result.meta
    typer.echo(
        f"setups={meta['setups']:,}  timeframes={','.join(meta['timeframes'])}  "
        f"groups examined={meta['groups_examined']:,}  holdout from {meta['holdout_start']}"
    )
    typer.echo(
        "research labels (discovery segment): "
        + "  ".join(f"{label}={count:,}" for label, count in meta["label_counts"].items())
    )
    directory = analysis_dir(settings, output)
    if dry_run:
        typer.echo("not stored (dry run)")
    else:
        write_phase9(result, directory, build_report(result))
        typer.echo(f"stored: {directory}  (report.md and CSV tables)")
    typer.echo("Descriptive research on past data. No group is a validated edge.")


@analysis_app.command("phase10-exploration")
def analysis_phase10_exploration(
    config: ConfigOption = None,
    timeframe: TimeframeOption = None,
    output: Annotated[
        Path | None,
        typer.Option(
            help="Output folder (default: data/analysis/phase10/symbol=<SYMBOL>/exploration)."
        ),
    ] = None,
    dry_run: DryRunOption = False,
) -> None:
    """Explore 48 registered candidate features on exploration segment (< 2023-01-01).

    Validates that the frozen dataset and register have not changed before outcomes are loaded.
    No Development, Confirmation, or Forward Holdout outcome is read or joined.
    """
    settings = _load(config)
    timeframes = _timeframes_arg(settings, timeframe)
    try:
        result = compute_exploration_analysis(settings, timeframes)
    except (DatasetError, FileNotFoundError) as exc:
        typer.echo(f"Phase 10 exploration cannot run: {exc}", err=True)
        raise typer.Exit(1) from exc

    m = result.manifest
    typer.echo(
        f"Stage 10C exploration: setups={m['counts']['total_exploration_setups']:,}  "
        f"resolved={m['counts']['total_exploration_resolved']:,}  "
        f"tests={m['counts']['total_tests_evaluated']:,}  "
        f"dataset={m['dataset_sha256'][:16]}"
    )
    directory = exploration_dir(settings, output)
    if dry_run:
        typer.echo("not stored (dry run)")
    else:
        write_exploration_analysis(result, directory)
        typer.echo(
            f"stored: {directory}  "
            "(report.md, exploration_features.csv, exploration_quintiles.csv, "
            "exploration_evidence.json)"
        )
    typer.echo(
        "Exploration research on past data (< 2023-01-01). No candidate is a validated edge."
    )


DatasetOutputOption = Annotated[
    Path | None, typer.Option(help="Output folder (default: data/datasets/setup_features).")
]


@datasets_app.command("setup-features")
def datasets_setup_features(
    config: ConfigOption = None,
    timeframe: TimeframeOption = None,
    output: DatasetOutputOption = None,
    dry_run: DryRunOption = False,
) -> None:
    """Build the Phase 10 setup-feature dataset: the 48 registered features of every setup.

    Each value is computed as of the setup's creation time from candles and Phase 2-7 features.
    No Phase 8 outcome is read. Run `smc features setups` first.
    """
    settings = _load(config)
    timeframes = _timeframes_arg(settings, timeframe)
    try:
        dataset = compute_setup_features(settings, timeframes)
    except DatasetError as exc:
        typer.echo(f"the dataset cannot be built: {exc}", err=True)
        raise typer.Exit(1) from exc
    manifest = dataset.manifest
    typer.echo(
        f"rows={manifest['row_count']:,}  features={manifest['feature_count']}  "
        f"register={manifest['register_sha256'][:16]}  dataset={manifest['dataset_sha256'][:16]}"
    )
    for name, entry in manifest["timeframes"].items():
        typer.echo(
            f"{name:<4} rows={entry['rows']:,}  anchors={entry['anchors']:,}  "
            + "  ".join(f"{key}={value:,}" for key, value in entry["segments"].items())
        )
    directory = dataset_dir(settings, output)
    if dry_run:
        typer.echo("not stored (dry run)")
    else:
        write_setup_features(dataset, directory)
        validate_setup_features(directory)
        typer.echo(f"stored and validated: {directory}")
    typer.echo("Features only. No outcome was read or joined.")


@datasets_app.command("verify")
def datasets_verify(config: ConfigOption = None, output: DatasetOutputOption = None) -> None:
    """Check the stored setup-feature dataset against its manifest and the frozen register."""
    settings = _load(config)
    try:
        manifest = validate_setup_features(dataset_dir(settings, output))
    except DatasetError as exc:
        typer.echo(f"FAILED: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(
        f"OK  rows={manifest['row_count']:,}  features={manifest['feature_count']}  "
        f"dataset={manifest['dataset_sha256']}"
    )


@datasets_app.command("audit")
def datasets_audit(
    config: ConfigOption = None,
    timeframe: TimeframeOption = None,
    output: DatasetOutputOption = None,
    samples: Annotated[int, typer.Option(min=1, help="Truncation instants per timeframe.")] = 4,
) -> None:
    """Recompute real feature rows with the future removed or changed; they must not move.

    Re-runs the locked setup engine several times per timeframe, so it takes a while.
    """
    settings = _load(config)
    directory = dataset_dir(settings, output)
    try:
        validate_setup_features(directory)
        for name in _timeframes_arg(settings, timeframe):
            report = audit_setup_features(settings, name, directory, samples=samples)
            typer.echo(
                f"{name:<4} truncation: {report['truncation']['rows']} rows at "
                f"{report['truncation']['instants']} instants  "
                f"future candles: {report['future_candles']['rows']} rows "
                f"({report['future_candles']['candles_changed']:,} candles changed)  "
                f"future state: {report['future_state']['rows']} rows"
            )
            if report["higher_timeframe"]:
                typer.echo("     higher timeframe: " + "  ".join(
                    f"{key}={value}" for key, value in report["higher_timeframe"].items()))
    except DatasetError as exc:
        typer.echo(f"FAILED: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo("OK  every recomputed row equals the stored dataset.")


if __name__ == "__main__":
    app()

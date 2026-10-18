"""Phase 9 analysis on small, hand-built trade tables with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_helpers import TradeTable
from backtest_helpers import NO_FEES, Book
from smc.analysis.phase9 import (
    ALL,
    ANY,
    BOS,
    CHOCH,
    DISCOVERY,
    FULL,
    FVG,
    HOLDOUT,
    INSUFFICIENT_SAMPLE,
    INTERESTING,
    LARGE_SAMPLE,
    LOW_SAMPLE,
    MODERATE_SAMPLE,
    NEGATIVE,
    NO_SWEEP,
    NONE,
    OB,
    PROMISING,
    SWEEP,
    UNSTABLE,
    Phase9Config,
    Trades,
    analyse,
    bootstrap_interval,
    group_keys,
    group_name,
    metrics,
    period_segment,
    research_label,
    sample_class,
)
from smc.analysis.report import build_report
from smc.backtest.execution import trade_result
from smc.backtest.models import BacktestConfig

CONFIG = Phase9Config(bootstrap_resamples=200)
TF = ["1h"]


def pick(frame: pd.DataFrame, *, timeframe="1h", structure=ANY, zone=ANY, sweep=ANY,
         direction=ALL, **extra) -> pd.Series:
    rows = frame[
        (frame["timeframe"] == timeframe)
        & (frame["structure"] == structure)
        & (frame["zone"] == zone)
        & (frame["sweep"] == sweep)
        & (frame["direction"] == direction)
    ]
    for name, value in extra.items():
        rows = rows[rows[name] == value]
    assert len(rows) == 1, f"{len(rows)} rows for {structure}/{zone}/{sweep}/{direction}/{extra}"
    return rows.iloc[0]


def known_table() -> TradeTable:
    """A small universe with a known answer in every cell.

    BOS + FVG, no sweep, LONG:    3 TP, 1 SL
    BOS + OB,  sweep,    SHORT:   1 TP, 2 SL, 1 ambiguous
    CHOCH + FVG, sweep,  LONG:    2 TP, 1 open at the end
    CHOCH + OB, no sweep, SHORT:  2 SL, 1 superseded
    BOS, no zone:                 1 row that cannot be traded
    """
    table = TradeTable()
    table.add("TP", count=3).add("SL")
    table.add("TP", zone="OB", sweep=True, direction="SHORT")
    table.add("SL", zone="OB", sweep=True, direction="SHORT", count=2)
    table.add("AMBIGUOUS_INTRABAR", zone="OB", sweep=True, direction="SHORT")
    table.add("TP", structure="CHOCH", sweep=True, count=2)
    table.add("END_OF_DATA", structure="CHOCH", sweep=True)
    table.add("SL", structure="CHOCH", zone="OB", direction="SHORT", count=2)
    table.add("SUPERSEDED", structure="CHOCH", zone="OB", direction="SHORT")
    table.add("NO_ENTRY", zone="NONE")
    return table


def full(result) -> pd.DataFrame:
    summary = result.combination_summary
    return summary[summary["segment"] == FULL]


# --- grouping ------------------------------------------------------------------------------


def test_group_names_and_the_complete_cube():
    assert group_name(ANY, ANY, ANY) == "ALL"
    assert group_name(BOS, FVG, ANY) == "BOS + FVG"
    assert group_name(BOS, FVG, SWEEP) == "BOS + SWEEP + FVG"
    assert group_name(CHOCH, ANY, NO_SWEEP) == "CHOCH + NO_SWEEP"
    assert group_name(ANY, OB, SWEEP) == "SWEEP + OB"
    keys = group_keys()
    assert len(keys) == 3 * 4 * 3 * 3 == len(set(keys))  # each dimension fixed or left open


def test_every_requested_combination_is_present():
    result = analyse(known_table().frame(), TF, CONFIG)
    names = set(full(result)["group"])
    for name in (
        "BOS + FVG", "BOS + OB", "BOS + SWEEP + FVG", "BOS + SWEEP + OB", "CHOCH + FVG",
        "CHOCH + OB", "CHOCH + SWEEP + FVG", "CHOCH + SWEEP + OB", "BOS + NO_SWEEP",
        "CHOCH + NO_SWEEP", "SWEEP + FVG", "NO_SWEEP + FVG", "SWEEP + OB", "NO_SWEEP + OB",
        "BOS", "CHOCH", "FVG", "OB", "NONE", "SWEEP", "NO_SWEEP", "ALL",
    ):
        assert name in names, name
    assert set(full(result)["direction"]) == {"ALL", "LONG", "SHORT"}
    assert len(full(result)) == 108  # one timeframe: no pooled rows


def test_structure_separation():
    rows = full(analyse(known_table().frame(), TF, CONFIG))
    bos, choch, everything = pick(rows, structure=BOS), pick(rows, structure=CHOCH), pick(rows)
    assert (bos["setups"], choch["setups"], everything["setups"]) == (9, 6, 15)
    assert (bos["tp"], bos["sl"]) == (4, 3) and (choch["tp"], choch["sl"]) == (2, 2)
    assert bos["setups"] + choch["setups"] == everything["setups"]


def test_zone_separation_including_no_zone():
    rows = full(analyse(known_table().frame(), TF, CONFIG))
    fvg, ob, none = pick(rows, zone=FVG), pick(rows, zone=OB), pick(rows, zone=NONE)
    assert (fvg["setups"], ob["setups"], none["setups"]) == (7, 7, 1)
    assert (fvg["resolved"], ob["resolved"], none["resolved"]) == (6, 5, 0)
    # a setup without a zone is counted as a setup and can never be a trade
    assert (none["filled"], none["sample_class"]) == (0, INSUFFICIENT_SAMPLE)
    assert pd.isna(none["win_rate"]) and pd.isna(none["avg_net_r"])


def test_sweep_separation():
    rows = full(analyse(known_table().frame(), TF, CONFIG))
    sweep, no_sweep = pick(rows, sweep=SWEEP), pick(rows, sweep=NO_SWEEP)
    assert (sweep["setups"], no_sweep["setups"]) == (7, 8)
    assert (sweep["tp"], sweep["sl"]) == (3, 2) and (no_sweep["tp"], no_sweep["sl"]) == (3, 3)


def test_direction_separation():
    rows = full(analyse(known_table().frame(), TF, CONFIG))
    long, short = pick(rows, direction="LONG"), pick(rows, direction="SHORT")
    assert (long["setups"], short["setups"]) == (8, 7)
    assert (long["tp"], long["sl"]) == (5, 1) and (short["tp"], short["sl"]) == (1, 4)
    both = pick(rows)
    assert long["total_net_r"] + short["total_net_r"] == pytest.approx(both["total_net_r"])


def test_three_and_four_way_cells():
    rows = full(analyse(known_table().frame(), TF, CONFIG))
    cell = pick(rows, structure=BOS, zone=OB, sweep=SWEEP, direction="SHORT")
    assert (cell["setups"], cell["filled"], cell["resolved"]) == (4, 4, 3)
    assert (cell["tp"], cell["sl"], cell["ambiguous"]) == (1, 2, 1)
    assert pick(rows, structure=BOS, zone=OB, sweep=SWEEP, direction="LONG")["setups"] == 0
    assert pick(rows, structure=CHOCH, zone=FVG, sweep=SWEEP)["unresolved"] == 1


# --- metrics -------------------------------------------------------------------------------


def test_metrics_of_a_known_group():
    rows = full(analyse(known_table().frame(), TF, CONFIG))
    cell = pick(rows, structure=BOS, zone=FVG)  # 3 TP at +2R, 1 SL at -1R, fee 0.1R each
    assert (cell["setups"], cell["filled"], cell["resolved"]) == (4, 4, 4)
    assert cell["win_rate"] == 0.75 and cell["ambiguous_rate"] == 0.0
    assert cell["avg_gross_r"] == pytest.approx(1.25)
    assert cell["avg_net_r"] == pytest.approx(1.15)
    assert cell["median_net_r"] == pytest.approx(1.9)
    assert cell["total_gross_r"] == pytest.approx(5.0)
    assert cell["total_net_r"] == pytest.approx(4.6)
    assert cell["total_fees_r"] == pytest.approx(0.4)
    assert cell["profit_factor"] == pytest.approx(5.7 / 1.1)
    assert cell["max_drawdown_r"] == pytest.approx(1.1)  # the stop after three targets


def test_drawdown_follows_exit_order():
    table = TradeTable().add("SL", count=2).add("TP").add("SL")
    row = pick(full(analyse(table.frame(), TF, CONFIG)))
    # cumulative net: -1.1, -2.2, -0.3, -1.4 -> deepest point 2.2 below the starting level
    assert row["max_drawdown_r"] == pytest.approx(2.2)
    assert row["total_net_r"] == pytest.approx(-1.4)


def test_metrics_agree_with_the_phase_8_summary():
    book = Book(count=80)
    for index, kind in enumerate("WLLWALW"):
        base = 10 * index
        book.setup(known_at=base + 2, sweep=index % 2 == 0, zone="FVG" if index % 3 else "OB")
        book.candle(base + 5, low=99.5)
        if kind == "W":
            book.candle(base + 7, high=111.0)
        elif kind == "L":
            book.candle(base + 7, low=94.0)
        else:
            book.candle(base + 7, low=94.0, high=111.0)
    backtest = book.run(BacktestConfig())
    row = pick(full(analyse(backtest.trades, ["5m"], CONFIG)), timeframe="5m")
    summary = backtest.summary
    for ours, theirs in (
        ("setups", "setups"), ("filled", "filled"), ("resolved", "resolved"), ("tp", "tp"),
        ("sl", "sl"), ("ambiguous", "ambiguous"), ("win_rate", "win_rate"),
        ("ambiguous_rate", "ambiguous_rate"), ("avg_net_r", "average_net_r"),
        ("median_net_r", "median_net_r"), ("profit_factor", "profit_factor"),
        ("total_net_r", "total_net_r"), ("total_gross_r", "total_gross_r"),
        ("total_fees_r", "total_fees_r"), ("max_drawdown_r", "max_drawdown_r"),
    ):
        assert row[ours] == pytest.approx(summary[theirs]), ours


def test_ambiguous_trades_are_counted_but_excluded_from_r():
    table = TradeTable().add("TP").add("SL").add("AMBIGUOUS_INTRABAR", count=2)
    row = pick(full(analyse(table.frame(), TF, CONFIG)))
    assert (row["filled"], row["resolved"], row["ambiguous"]) == (4, 2, 2)
    assert row["ambiguous_rate"] == 0.5
    assert row["win_rate"] == 0.5  # 1 of the 2 resolved trades
    assert row["total_gross_r"] == pytest.approx(1.0)


def test_group_with_only_ambiguous_trades():
    row = pick(full(analyse(TradeTable().add("AMBIGUOUS_INTRABAR", count=3).frame(), TF, CONFIG)))
    assert (row["setups"], row["filled"], row["resolved"], row["ambiguous"]) == (3, 3, 0, 3)
    assert row["ambiguous_rate"] == 1.0 and row["sample_class"] == INSUFFICIENT_SAMPLE
    for name in ("win_rate", "avg_net_r", "avg_gross_r", "median_net_r", "profit_factor"):
        assert pd.isna(row[name]), name  # nothing to average: empty, not zero
    assert row["total_net_r"] == 0.0 and row["max_drawdown_r"] == 0.0


def test_group_with_zero_trades():
    table = TradeTable().add("SUPERSEDED", count=2).add("NO_ENTRY", zone="NONE")
    result = analyse(table.frame(), TF, CONFIG)
    row = pick(full(result))
    assert (row["setups"], row["filled"], row["resolved"]) == (3, 0, 0)
    assert pd.isna(row["win_rate"]) and pd.isna(row["ambiguous_rate"])
    empty = pick(full(result), structure=CHOCH)  # no such setups at all
    assert empty["setups"] == 0 and empty["sample_class"] == INSUFFICIENT_SAMPLE
    assert pick(result.candidates, structure=CHOCH)["label"] == INSUFFICIENT_SAMPLE
    assert "INSUFFICIENT SAMPLE" in build_report(result)


def test_profit_factor_is_empty_without_losses():
    row = pick(full(analyse(TradeTable().add("TP", count=3).frame(), TF, CONFIG)))
    assert pd.isna(row["profit_factor"]) and row["win_rate"] == 1.0


def test_sample_size_labels():
    assert sample_class(0) == sample_class(29) == INSUFFICIENT_SAMPLE
    assert sample_class(30) == sample_class(99) == LOW_SAMPLE
    assert sample_class(100) == sample_class(499) == MODERATE_SAMPLE
    assert sample_class(500) == sample_class(100_000) == LARGE_SAMPLE
    table = TradeTable().add("TP", count=20).add("SL", count=80)
    rows = full(analyse(table.frame(), TF, CONFIG))
    assert pick(rows)["sample_class"] == MODERATE_SAMPLE
    assert pick(rows, structure=CHOCH)["sample_class"] == INSUFFICIENT_SAMPLE


def test_no_target_setups_are_included_and_reported_apart():
    table = TradeTable().add("TP", count=2).add("SL").add("SL", target=False, count=3)
    result = analyse(table.frame(), TF, CONFIG)
    row = pick(full(result))
    assert (row["resolved"], row["no_target_resolved"]) == (6, 3)  # included in the headline
    targets = result.target_summary
    with_target = targets[(targets["direction"] == ALL) & (targets["has_target"] == "yes")].iloc[0]
    without = targets[(targets["direction"] == ALL) & (targets["has_target"] == "no")].iloc[0]
    assert (with_target["resolved"], with_target["tp"]) == (3, 2)
    assert (without["resolved"], without["tp"], without["win_rate"]) == (3, 0, 0.0)
    assert without["avg_net_r"] == pytest.approx(-1.1)


# --- baselines -----------------------------------------------------------------------------


def test_baseline_comparison():
    result = analyse(known_table().frame(), TF, CONFIG)
    rows = full(result)
    base = result.baseline_comparison
    cell = pick(base, structure=BOS, zone=FVG, direction="LONG")
    own = pick(rows, structure=BOS, zone=FVG, direction="LONG")["avg_net_r"]
    assert cell["avg_net_r"] == pytest.approx(own)
    for name, reference in (
        ("timeframe", pick(rows)),
        ("all_setups", pick(rows)),  # one timeframe: the pooled baseline is the same row
        ("direction", pick(rows, direction="LONG")),
        ("structure", pick(rows, structure=BOS)),
        ("zone", pick(rows, zone=FVG)),
    ):
        assert cell[f"{name}_avg_net_r"] == pytest.approx(reference["avg_net_r"]), name
        assert cell[f"{name}_resolved"] == reference["resolved"]
        assert cell[f"vs_{name}"] == pytest.approx(own - reference["avg_net_r"])
    assert pd.isna(cell["sweep_avg_net_r"]) and pd.isna(cell["vs_sweep"])  # sweep not fixed
    assert pd.isna(pick(base, structure=BOS)["vs_direction"])  # direction not fixed


def test_pooled_baseline_across_timeframes():
    table = TradeTable().add("TP", timeframe="1h", count=2).add("SL", timeframe="4h", count=2)
    result = analyse(table.frame(), ["1h", "4h"], CONFIG)
    assert set(full(result)["timeframe"]) == {"1h", "4h", "ALL"}
    assert pick(full(result), timeframe="ALL")["resolved"] == 4
    one_hour = pick(result.baseline_comparison, timeframe="1h")
    assert one_hour["avg_net_r"] == pytest.approx(1.9)
    assert one_hour["all_setups_avg_net_r"] == pytest.approx(0.4)  # (2 x 1.9 + 2 x -1.1) / 4
    assert one_hour["vs_all_setups"] == pytest.approx(1.5)
    assert one_hour["vs_timeframe"] == pytest.approx(0.0)


# --- periods, discovery and holdout --------------------------------------------------------


def test_periods_are_calendar_years_of_the_setup_time():
    table = TradeTable().add("TP", year=2021, count=2).add("SL", year=2022).add("TP", year=2025)
    result = analyse(table.frame(), TF, CONFIG)
    periods = result.period_summary
    rows = periods[(periods["group"] == "ALL") & (periods["direction"] == ALL)]
    assert rows["period"].tolist() == [2021, 2022, 2025]
    assert rows["resolved"].tolist() == [2, 1, 1]
    assert rows["segment"].tolist() == [DISCOVERY, DISCOVERY, HOLDOUT]
    assert rows["setups"].sum() == pick(full(result))["setups"]


def test_period_segment_follows_the_holdout_date():
    assert period_segment(2024) == DISCOVERY and period_segment(2025) == HOLDOUT
    mid_year = Phase9Config(holdout_start="2024-07-01")
    assert period_segment(2023, mid_year) == DISCOVERY
    assert period_segment(2024, mid_year) == "MIXED"
    assert period_segment(2025, mid_year) == HOLDOUT


def test_discovery_and_holdout_split_by_setup_time():
    table = TradeTable().add("TP", year=2023, count=3).add("SL", year=2024)
    table.add("SL", year=2025, count=2).add("TP", year=2026)
    summary = analyse(table.frame(), TF, CONFIG).combination_summary
    discovery, holdout = pick(summary, segment=DISCOVERY), pick(summary, segment=HOLDOUT)
    everything = pick(summary, segment=FULL)
    assert (discovery["resolved"], discovery["tp"]) == (4, 3)
    assert (holdout["resolved"], holdout["tp"]) == (3, 1)
    assert discovery["resolved"] + holdout["resolved"] == everything["resolved"]
    assert discovery["total_net_r"] + holdout["total_net_r"] == pytest.approx(
        everything["total_net_r"]
    )


def test_labels_use_the_discovery_segment_only():
    def build(holdout_outcome: str):
        table = TradeTable()
        for year in (2021, 2022, 2023, 2024):
            table.add("TP", year=year, count=30).add("SL", year=year, count=30)
        table.add(holdout_outcome, year=2025, count=200)
        return analyse(table.frame(), TF, CONFIG).candidates

    good, bad = pick(build("TP")), pick(build("SL"))
    # the holdout differs completely; the label and every discovery number are identical
    assert good["label"] == bad["label"] == PROMISING
    for name in ("discovery_resolved", "discovery_avg_net_r", "discovery_ci_low",
                 "periods_positive", "periods_eligible"):
        assert good[name] == bad[name], name
    assert good["holdout_avg_net_r"] == pytest.approx(1.9)
    assert bad["holdout_avg_net_r"] == pytest.approx(-1.1)  # shown next to the label, not hidden


# --- research labels -----------------------------------------------------------------------


def discovery(resolved: int, avg: float | None) -> dict:
    return {"resolved": resolved, "avg_net_r": avg, "total_net_r": (avg or 0) * resolved}


def stable(eligible=4, positive=4, without_best=5.0) -> dict:
    return {"periods_eligible": eligible, "periods_positive": positive,
            "net_r_without_best_period": without_best}


def test_research_label_rules():
    assert research_label(discovery(29, 5.0), stable(), 1.0, 9.0) == INSUFFICIENT_SAMPLE
    assert research_label(discovery(500, -0.01), stable(), -0.1, 0.1) == NEGATIVE
    assert research_label(discovery(500, 0.0), stable(), 0.0, 0.1) == NEGATIVE  # zero: not positive
    assert research_label(discovery(500, 0.2), stable(), 0.05, 0.4) == PROMISING
    # positive but the interval reaches zero, or the sample is only LOW: interesting, no more
    assert research_label(discovery(500, 0.2), stable(), -0.01, 0.4) == INTERESTING
    assert research_label(discovery(60, 0.2), stable(), 0.05, 0.4) == INTERESTING
    # positive overall but not consistently
    few, mixed = stable(eligible=2, positive=2), stable(eligible=4, positive=2)
    assert research_label(discovery(500, 0.2), few, 0.05, 0.4) == UNSTABLE
    assert research_label(discovery(500, 0.2), mixed, 0.05, 0.4) == UNSTABLE
    assert research_label(discovery(500, 0.2), stable(without_best=0.0), 0.05, 0.4) == UNSTABLE
    assert research_label(discovery(500, 0.2), stable(eligible=3, positive=2), 0.05, 0.4) == (
        PROMISING
    )
    # the interval is entirely below zero, or was never computed: not interesting or promising
    assert research_label(discovery(500, 0.2), stable(), -0.3, -0.1) == UNSTABLE
    assert research_label(discovery(500, 0.2), stable(), None, None) == UNSTABLE


def test_locked_research_conventions():
    config = Phase9Config()
    assert config.holdout_start == "2025-01-01"
    assert (config.bootstrap_resamples, config.bootstrap_seed) == (1000, 20250101)
    assert config.cost_levels_bps == (0.0, 2.0, 5.0, 10.0)
    assert (config.min_resolved, config.moderate_resolved, config.large_resolved) == (30, 100, 500)
    assert (config.min_stable_periods, config.stable_positive_share) == (3, 2 / 3)
    assert [sample_class(count) for count in (29, 30, 99, 100, 499, 500)] == [
        INSUFFICIENT_SAMPLE, LOW_SAMPLE, LOW_SAMPLE, MODERATE_SAMPLE, MODERATE_SAMPLE,
        LARGE_SAMPLE,
    ]


def test_labels_and_ranking_are_fixed_before_the_holdout_exists():
    table = TradeTable()
    for year in (2021, 2022, 2023, 2024):
        table.add("TP", year=year, count=30).add("SL", year=year, count=30)
        table.add("SL", structure="CHOCH", year=year, count=40)
        table.add("TP", zone="OB", direction="SHORT", year=year, count=12)
    table.add("TP", year=2021, sweep=True, count=60).add("SL", year=2022, sweep=True, count=45)
    table.add("SL", year=2025, count=200).add("TP", structure="CHOCH", year=2026, count=300)
    trades = table.frame()
    discovery_only = trades[trades["setup_time"] < pd.Timestamp("2025-01-01", tz="UTC")]
    with_holdout = analyse(trades, TF, CONFIG).candidates
    without = analyse(discovery_only.reset_index(drop=True), TF, CONFIG).candidates
    # removing every holdout row changes no label, no rank and no discovery value
    fixed = ["rank", "timeframe", "group", "direction", "label", *[
        name for name in with_holdout.columns
        if name.startswith(("discovery_", "periods_")) or name.endswith("_period")
        or name.endswith("_period_avg_net_r")
    ]]
    pd.testing.assert_frame_equal(with_holdout[fixed], without[fixed])
    assert set(with_holdout["label"]) >= {PROMISING, UNSTABLE, NEGATIVE, INSUFFICIENT_SAMPLE}
    assert (without["holdout_resolved"] == 0).all() and with_holdout["holdout_resolved"].sum() > 0


def test_a_group_carried_by_one_year_is_unstable():
    table = TradeTable()
    table.add("TP", year=2021, count=60)  # one very good year
    for year in (2022, 2023, 2024):
        table.add("TP", year=year, count=10).add("SL", year=year, count=30)
    row = pick(analyse(table.frame(), TF, CONFIG).candidates)
    assert row["discovery_avg_net_r"] > 0  # positive in total
    assert (row["periods_eligible"], row["periods_positive"]) == (4, 1)
    assert row["label"] == UNSTABLE


def test_negative_and_insufficient_labels_on_tables():
    table = TradeTable().add("TP", count=10).add("SL", count=40)
    table.add("TP", structure="CHOCH", count=5)
    candidates = analyse(table.frame(), TF, CONFIG).candidates
    assert pick(candidates, structure=BOS)["label"] == NEGATIVE
    assert pick(candidates, structure=CHOCH)["label"] == INSUFFICIENT_SAMPLE  # 5 trades, all wins


def test_ranking_is_a_documented_sort():
    table = TradeTable()
    for year in (2021, 2022, 2023, 2024):
        table.add("TP", year=year, count=30).add("SL", year=year, count=30)  # promising
        table.add("SL", structure="CHOCH", year=year, count=40)  # negative
    candidates = analyse(table.frame(), TF, CONFIG).candidates
    assert candidates["rank"].tolist() == list(range(1, len(candidates) + 1))
    order = {PROMISING: 0, INTERESTING: 1, UNSTABLE: 2, NEGATIVE: 3, INSUFFICIENT_SAMPLE: 4}
    assert candidates["label"].map(order).is_monotonic_increasing
    assert candidates.iloc[0]["label"] == PROMISING
    # the raw metrics the sort uses are all present
    for name in ("discovery_resolved", "discovery_avg_net_r", "discovery_profit_factor",
                 "discovery_max_drawdown_r", "discovery_ambiguous_rate", "periods_positive"):
        assert name in candidates.columns


# --- bootstrap -----------------------------------------------------------------------------


def test_bootstrap_interval_is_reproducible_and_sensible():
    rng = np.random.default_rng(1)
    net = rng.normal(0.2, 1.0, 400)
    cluster = np.arange(400)
    first = bootstrap_interval(net, cluster, 500, [7, 1])
    assert first == bootstrap_interval(net, cluster, 500, [7, 1])  # same seed, same interval
    assert first != bootstrap_interval(net, cluster, 500, [7, 2])
    assert first[0] < net.mean() < first[1]
    assert bootstrap_interval(np.array([]), np.array([]), 500, [1]) == (None, None)
    assert bootstrap_interval(np.full(50, 1.5), np.arange(50), 200, [1]) == (1.5, 1.5)


def test_bootstrap_resamples_whole_anchors():
    # 40 anchors of 10 identical rows each: the rows of an anchor are not independent
    values = np.repeat(np.random.default_rng(2).normal(0.0, 1.0, 40), 10)
    by_anchor = bootstrap_interval(values, np.repeat(np.arange(40), 10), 500, [3])
    by_row = bootstrap_interval(values, np.arange(400), 500, [3])
    assert (by_anchor[1] - by_anchor[0]) > 2 * (by_row[1] - by_row[0])  # honest: much wider


# --- sensitivities -------------------------------------------------------------------------


def test_cost_sensitivity_matches_the_phase_8_fee_arithmetic():
    table = TradeTable().add("TP", count=3).add("SL", count=2)
    table.add("TP", direction="SHORT").add("AMBIGUOUS_INTRABAR")
    result = analyse(table.frame(), TF, CONFIG)
    costs = result.cost_sensitivity
    rows = costs[(costs["group"] == "ALL") & (costs["direction"] == ALL)].set_index(
        "round_trip_cost_bps"
    )
    assert rows.index.tolist() == [0.0, 2.0, 5.0, 10.0]
    assert rows.loc[0.0, "avg_net_r"] == pytest.approx(rows.loc[0.0, "avg_gross_r"])  # no cost

    trades = table.frame()
    done = trades[trades["outcome"].isin(["TP", "SL"])]
    for cost in (2.0, 5.0, 10.0):
        per_side = BacktestConfig(maker_fee_bps=cost / 2, taker_fee_bps=cost / 2)
        expected = [
            trade_result(row.direction == "LONG", row.entry_price, row.risk, row.exit_price,
                         row.outcome, per_side)[5]
            for row in done.itertuples(index=False)
        ]
        assert rows.loc[cost, "avg_net_r"] == pytest.approx(np.mean(expected))
        assert rows.loc[cost, "total_net_r"] == pytest.approx(np.sum(expected))
    # costs change R, never the outcome
    assert rows["resolved"].nunique() == 1 and rows["win_rate"].nunique() == 1
    assert rows["avg_net_r"].is_monotonic_decreasing


def test_cost_sensitivity_does_not_change_the_baseline_tables():
    table = known_table().frame()
    baseline = pick(full(analyse(table, TF, CONFIG)))
    assert baseline["avg_net_r"] == pytest.approx(table["net_r"].mean())  # stored Phase 8 net R


def test_fill_sensitivity_compares_the_two_rules():
    through = TradeTable().add("TP", count=2).add("SL", count=2).add("SUPERSEDED", count=2)
    touch = TradeTable().add("TP", count=2).add("SL", count=3).add("SUPERSEDED", count=1)
    result = analyse(through.frame(), TF, CONFIG, touch_trades=touch.frame())
    fills = result.fill_sensitivity
    rows = fills[(fills["group"] == "ALL") & (fills["direction"] == ALL)].set_index("fill_rule")
    assert (rows.loc["THROUGH", "filled"], rows.loc["TOUCH", "filled"]) == (4, 5)
    assert rows.loc["THROUGH", "avg_net_r"] == pytest.approx(0.4)
    assert rows.loc["TOUCH", "avg_net_r"] == pytest.approx(0.1)
    assert rows.loc["TOUCH", "total_net_r"] == pytest.approx(0.5)
    # the locked THROUGH numbers are the ones in the main tables
    assert pick(full(result))["filled"] == 4
    assert analyse(through.frame(), TF, CONFIG).fill_sensitivity.empty  # optional


# --- reproducibility and no future data ----------------------------------------------------


def test_output_is_deterministic_and_independent_of_row_order():
    table = known_table().add("TP", year=2025, count=40).add("SL", year=2022, count=40).frame()
    first = analyse(table, TF, CONFIG)
    again = analyse(table.copy(), TF, CONFIG)
    shuffled = analyse(table.sample(frac=1.0, random_state=4).reset_index(drop=True), TF, CONFIG)
    for other in (again, shuffled):
        for name, frame in first.tables().items():
            pd.testing.assert_frame_equal(other.tables()[name], frame, obj=name)
        assert other.meta == first.meta
    assert build_report(first) == build_report(again)


def test_groups_are_decided_by_setup_time_facts_not_by_outcomes():
    table = known_table().frame()
    before = Trades(table, TF, CONFIG)
    changed = table.copy()
    changed["outcome"] = "SL"  # rewrite every result
    changed["gross_r"], changed["net_r"] = -1.0, -1.1
    changed["exit_time"] = changed["setup_time"] + pd.Timedelta(days=900)  # and when it ended
    after = Trades(changed, TF, CONFIG)
    for structure, zone, sweep, direction in group_keys():
        ids_before = set(before.frame.loc[before.mask("1h", structure, zone, sweep, direction),
                                          "setup_id"])
        ids_after = set(after.frame.loc[after.mask("1h", structure, zone, sweep, direction),
                                        "setup_id"])
        assert ids_before == ids_after  # membership never depends on what happened later
    # periods and segments come from the setup time, not from the exit time
    by_id_before = dict(zip(before.frame["setup_id"], before.year, strict=True))
    by_id_after = dict(zip(after.frame["setup_id"], after.year, strict=True))
    assert by_id_before == by_id_after
    setups = full(analyse(table, TF, CONFIG))["setups"].tolist()
    assert setups == full(analyse(changed, TF, CONFIG))["setups"].tolist()


def test_holdout_outcomes_cannot_change_discovery_results():
    table = TradeTable().add("TP", year=2022, count=40).add("SL", year=2023, count=40)
    table.add("TP", year=2025, count=50)
    base = analyse(table.frame(), TF, CONFIG)
    tampered = table.frame()
    late = tampered["setup_time"].dt.year >= 2025
    tampered.loc[late, ["outcome", "gross_r", "net_r"]] = ["SL", -1.0, -1.1]
    other = analyse(tampered, TF, CONFIG)

    def discovery_rows(result):
        summary = result.combination_summary
        return summary[summary["segment"] == DISCOVERY].reset_index(drop=True)

    pd.testing.assert_frame_equal(discovery_rows(base), discovery_rows(other))
    assert base.candidates["label"].tolist() != [] and pick(base.candidates)["label"] == pick(
        other.candidates
    )["label"]
    early = base.period_summary[base.period_summary["period"] < 2025].reset_index(drop=True)
    early_other = other.period_summary[other.period_summary["period"] < 2025]
    pd.testing.assert_frame_equal(early, early_other.reset_index(drop=True))


def test_metrics_function_on_a_direct_mask():
    data = Trades(known_table().frame(), TF, CONFIG)
    everything = metrics(data, np.ones(data.count, dtype=bool), CONFIG)
    assert (everything["setups"], everything["resolved"]) == (15, 11)
    nothing = metrics(data, np.zeros(data.count, dtype=bool), CONFIG)
    assert nothing["setups"] == 0 and nothing["win_rate"] is None


# --- report --------------------------------------------------------------------------------


def test_report_states_its_limits_and_shows_sample_sizes():
    result = analyse(known_table().frame(), TF, CONFIG)
    report = build_report(result)
    for phrase in (
        "not a forecast", "by chance", "No group is a", "validated edge", "Resolved",
        "INSUFFICIENT SAMPLE", "Cost sensitivity (not the baseline)", "BOS + SWEEP + FVG",
        "Setups without a target", "Holdout",
    ):
        assert phrase in report, phrase
    for banned in ("guaranteed", "you should trade", "recommended strategy"):
        assert banned not in report.lower()
    assert result.meta["groups_examined"] == 108
    assert result.meta["baseline"]["maker_fee_bps"] == 2.0
    assert NO_FEES.maker_fee_bps == 0.0  # the test helper config is not the baseline

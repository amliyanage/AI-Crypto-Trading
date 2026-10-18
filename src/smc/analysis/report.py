"""Human-readable Phase 9 report (Markdown), generated from the result tables only."""

from __future__ import annotations

import pandas as pd

from smc.analysis.phase9 import (
    ALL,
    ANY,
    BOS,
    CHOCH,
    FULL,
    FVG,
    INSUFFICIENT_SAMPLE,
    INTERESTING,
    LONG,
    NEGATIVE,
    NO_SWEEP,
    NONE,
    OB,
    PROMISING,
    SHORT,
    SWEEP,
    UNSTABLE,
    Phase9Result,
)

# The combinations named in the Phase 9 brief: (structure, zone, sweep).
PRIMARY_DIMENSIONS = [
    (ANY, ANY, ANY),
    (BOS, ANY, ANY),
    (CHOCH, ANY, ANY),
    (ANY, FVG, ANY),
    (ANY, OB, ANY),
    (ANY, NONE, ANY),
    (ANY, ANY, SWEEP),
    (ANY, ANY, NO_SWEEP),
]
PRIMARY_COMBINATIONS = [
    (BOS, FVG, ANY),
    (BOS, OB, ANY),
    (BOS, FVG, SWEEP),
    (BOS, OB, SWEEP),
    (CHOCH, FVG, ANY),
    (CHOCH, OB, ANY),
    (CHOCH, FVG, SWEEP),
    (CHOCH, OB, SWEEP),
    (BOS, ANY, NO_SWEEP),
    (CHOCH, ANY, NO_SWEEP),
    (BOS, ANY, SWEEP),
    (CHOCH, ANY, SWEEP),
    (ANY, FVG, SWEEP),
    (ANY, FVG, NO_SWEEP),
    (ANY, OB, SWEEP),
    (ANY, OB, NO_SWEEP),
]


def _number(value, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:,.{digits}f}"


def _count(value) -> str:
    return "-" if value is None or pd.isna(value) else f"{int(value):,}"


def _percent(value) -> str:
    return "-" if value is None or pd.isna(value) else f"{value * 100:.1f}%"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _select(frame: pd.DataFrame, timeframe, structure, zone, sweep, direction) -> pd.DataFrame:
    return frame[
        (frame["timeframe"] == timeframe)
        & (frame["structure"] == structure)
        & (frame["zone"] == zone)
        & (frame["sweep"] == sweep)
        & (frame["direction"] == direction)
    ]


METRIC_HEADERS = [
    "Setups", "Filled", "Resolved", "TP", "SL", "Ambig.", "Open", "Win rate", "Ambig. rate",
    "Avg gross R", "Avg net R", "Median net R", "PF", "Total gross R", "Total net R", "Max DD R",
    "Sample",
]


def _metric_cells(row: pd.Series) -> list[str]:
    return [
        _count(row["setups"]), _count(row["filled"]), _count(row["resolved"]), _count(row["tp"]),
        _count(row["sl"] + row["gap_exit"]), _count(row["ambiguous"]), _count(row["unresolved"]),
        _percent(row["win_rate"]), _percent(row["ambiguous_rate"]), _number(row["avg_gross_r"]),
        _number(row["avg_net_r"]), _number(row["median_net_r"]), _number(row["profit_factor"]),
        _number(row["total_gross_r"], 1), _number(row["total_net_r"], 1),
        _number(row["max_drawdown_r"], 1), row["sample_class"],
    ]


def _combination_section(full: pd.DataFrame, timeframe: str, groups, directions) -> str:
    rows = []
    for structure, zone, sweep in groups:
        for direction in directions:
            found = _select(full, timeframe, structure, zone, sweep, direction)
            if found.empty:
                continue
            row = found.iloc[0]
            rows.append([row["group"], direction, *_metric_cells(row)])
    return _table(["Group", "Dir.", *METRIC_HEADERS], rows)


def build_report(result: Phase9Result) -> str:
    """Render the report. Everything in it is read from the result tables."""
    meta = result.meta
    summary, candidates = result.combination_summary, result.candidates
    full = summary[summary["segment"] == FULL]
    scopes = list(dict.fromkeys(summary["timeframe"]))
    out: list[str] = []
    add = out.append

    add("# Phase 9: setup performance analysis")
    add("")
    add(
        "Descriptive research on the stored Phase 7 setups and their Phase 8 backtest results. "
        "It changes no rule, adds no filter and fits no model."
    )
    add("")
    add("**Read this first**")
    add("")
    add(
        "- These are historical results under the locked Phase 8 assumptions: "
        f"`{meta['baseline']['fill_rule']}` fills, fees {meta['baseline']['maker_fee_bps']:g} / "
        f"{meta['baseline']['taker_fee_bps']:g} bps maker / taker, slippage 0. "
        "They are not a forecast."
    )
    add(
        f"- {meta['groups_examined']:,} groups were examined ({meta['groups_per_timeframe']} per "
        "timeframe). With that many comparisons some groups look good by chance alone."
    )
    add(
        "- Labels are research labels assigned from the discovery segment only. No group is a "
        "validated edge, and nothing here is a recommendation to trade."
    )
    add(
        "- Ambiguous, still-open and data-gap trades have no R. They are counted in every table "
        "and left out of every R statistic, as in Phase 8."
    )
    add(
        "- Rows of one BOS / CHoCH overlap, so totals and drawdowns are sums of independent 1R "
        "results, not an account curve."
    )
    add("")
    add(
        f"Setups analysed: {meta['setups']:,}. Timeframes: {', '.join(meta['timeframes'])}. "
        f"Periods: calendar years of setup time, {meta['periods'][0]}-{meta['periods'][-1]}. "
        f"Holdout: setups created on or after {meta['holdout_start']}."
    )

    add("")
    add("## 1. Label counts")
    add("")
    counts = candidates.groupby(["timeframe", "label"]).size().unstack(fill_value=0)
    labels = [PROMISING, INTERESTING, UNSTABLE, NEGATIVE, INSUFFICIENT_SAMPLE]
    add(_table(
        ["Timeframe", *labels],
        [[scope, *[_count(counts.loc[scope].get(label, 0)) for label in labels]]
         for scope in scopes if scope in counts.index],
    ))

    add("")
    add("## 2. Full-history results by single dimension")
    for scope in scopes:
        add("")
        add(f"### {scope}")
        add("")
        add(_combination_section(full, scope, PRIMARY_DIMENSIONS, (ALL, LONG, SHORT)))

    add("")
    add("## 3. Full-history results by combination")
    for scope in scopes:
        add("")
        add(f"### {scope}")
        add("")
        add(_combination_section(full, scope, PRIMARY_COMBINATIONS, (ALL, LONG, SHORT)))

    add("")
    add("## 4. Baseline comparison (average net R minus the baseline's)")
    add("")
    add("A positive difference means the group did less badly, or better, than that baseline.")
    base = result.baseline_comparison
    for scope in scopes:
        add("")
        add(f"### {scope}")
        add("")
        rows = []
        for structure, zone, sweep in PRIMARY_COMBINATIONS:
            found = _select(base, scope, structure, zone, sweep, ALL)
            if found.empty:
                continue
            row = found.iloc[0]
            rows.append([
                row["group"], _count(row["resolved"]), row["sample_class"],
                _number(row["avg_net_r"]), _number(row["vs_all_setups"]),
                _number(row["vs_timeframe"]), _number(row["vs_structure"]),
                _number(row["vs_zone"]), _number(row["vs_sweep"]),
            ])
        add(_table(
            ["Group", "Resolved", "Sample", "Avg net R", "vs all setups", "vs timeframe",
             "vs structure", "vs zone", "vs sweep"],
            rows,
        ))

    add("")
    add("## 5. Stability by calendar year (average net R, resolved trades in brackets)")
    periods = result.period_summary
    years = meta["periods"]
    for scope in scopes:
        add("")
        add(f"### {scope}")
        add("")
        rows = []
        for structure, zone, sweep in [(ANY, ANY, ANY), *PRIMARY_COMBINATIONS[:8]]:
            found = _select(periods, scope, structure, zone, sweep, ALL)
            if found.empty:
                continue
            by_year = found.set_index("period")
            cells = [
                f"{_number(by_year.loc[year, 'avg_net_r'])} "
                f"({_count(by_year.loc[year, 'resolved'])})"
                for year in years
            ]
            rows.append([found.iloc[0]["group"], *cells])
        add(_table(["Group", *[str(year) for year in years]], rows))

    add("")
    add("## 6. Discovery and holdout")
    add("")
    add(
        "Labels come from the discovery segment. The holdout columns show what the same group "
        "did afterwards. The holdout was not used to choose or label anything, but earlier "
        "Phase 8 reports already showed full-history breakdowns that include it."
    )
    for scope in scopes:
        add("")
        add(f"### {scope}")
        add("")
        rows = []
        for structure, zone, sweep in [(ANY, ANY, ANY), *PRIMARY_COMBINATIONS]:
            found = _select(candidates, scope, structure, zone, sweep, ALL)
            if found.empty:
                continue
            row = found.iloc[0]
            interval = (
                "-" if pd.isna(row["discovery_ci_low"])
                else f"{row['discovery_ci_low']:.3f} to {row['discovery_ci_high']:.3f}"
            )
            rows.append([
                row["group"], row["label"], _count(row["discovery_resolved"]),
                _number(row["discovery_avg_net_r"]), interval,
                f"{_count(row['periods_positive'])} / {_count(row['periods_eligible'])}",
                _count(row["holdout_resolved"]), _number(row["holdout_avg_net_r"]),
                _number(row["holdout_profit_factor"]),
            ])
        add(_table(
            ["Group", "Label", "Disc. resolved", "Disc. avg net R", "95% interval",
             "Positive years", "Holdout resolved", "Holdout avg net R", "Holdout PF"],
            rows,
        ))

    add("")
    add("## 7. Candidates by research label")
    for label in (PROMISING, INTERESTING, UNSTABLE):
        chosen = candidates[candidates["label"] == label]
        add("")
        add(f"### {label} ({len(chosen)})")
        add("")
        if chosen.empty:
            add("None.")
            continue
        rows = [
            [
                str(row["rank"]), row["timeframe"], row["group"], row["direction"],
                _count(row["discovery_resolved"]), row["discovery_sample_class"],
                _number(row["discovery_avg_net_r"]), _number(row["discovery_profit_factor"]),
                _number(row["discovery_max_drawdown_r"], 1),
                f"{_count(row['periods_positive'])} / {_count(row['periods_eligible'])}",
                _count(row["holdout_resolved"]), _number(row["holdout_avg_net_r"]),
            ]
            for _, row in chosen.iterrows()
        ]
        add(_table(
            ["Rank", "TF", "Group", "Dir.", "Disc. resolved", "Sample", "Disc. avg net R",
             "Disc. PF", "Disc. max DD", "Positive years", "Holdout resolved",
             "Holdout avg net R"],
            rows,
        ))
    negative = candidates[candidates["label"] == NEGATIVE]
    insufficient = candidates[candidates["label"] == INSUFFICIENT_SAMPLE]
    add("")
    add(
        f"{NEGATIVE}: {len(negative):,} groups. {INSUFFICIENT_SAMPLE}: {len(insufficient):,} "
        "groups. Both are listed in full in `candidates.csv`."
    )

    add("")
    add("## 8. Cost sensitivity (not the baseline)")
    add("")
    add(
        "Average net R at a total round-trip cost of 0, 2, 5 and 10 bps, half charged on each "
        "side. The locked baseline (2 bps maker, 5 bps taker) is in the tables above. This shows "
        "how sensitive a group is to costs; it is not a choice of cost assumption."
    )
    costs = result.cost_sensitivity
    levels = meta["config"]["cost_levels_bps"]
    for scope in scopes:
        add("")
        add(f"### {scope}")
        add("")
        rows = []
        for structure, zone, sweep in [(ANY, ANY, ANY), *PRIMARY_COMBINATIONS[:8]]:
            found = _select(costs, scope, structure, zone, sweep, ALL)
            if found.empty:
                continue
            by_cost = found.set_index("round_trip_cost_bps")
            rows.append([
                found.iloc[0]["group"], _count(found.iloc[0]["resolved"]),
                *[_number(by_cost.loc[level, "avg_net_r"]) for level in levels],
            ])
        add(_table(["Group", "Resolved", *[f"{level:g} bps" for level in levels]], rows))

    add("")
    add("## 9. Fill-rule sensitivity (not the baseline)")
    add("")
    fills = result.fill_sensitivity
    if fills.empty:
        add("Not run.")
    else:
        add(
            "The same setups backtested with the `TOUCH` fill rule, next to the locked "
            "`THROUGH` rule."
        )
        add("")
        rows = []
        for scope in scopes:
            for structure, zone, sweep in [(ANY, ANY, ANY), (ANY, FVG, ANY), (ANY, OB, ANY)]:
                found = _select(fills, scope, structure, zone, sweep, ALL).set_index("fill_rule")
                if found.empty:
                    continue
                cells = [scope, found.iloc[0]["group"]]
                for rule in ("THROUGH", "TOUCH"):
                    row = found.loc[rule]
                    cells += [_count(row["filled"]), _number(row["avg_net_r"]),
                              _number(row["profit_factor"]), _number(row["total_net_r"], 1)]
                rows.append(cells)
        add(_table(
            ["TF", "Group", "THROUGH filled", "avg net R", "PF", "total net R", "TOUCH filled",
             "avg net R", "PF", "total net R"],
            rows,
        ))

    add("")
    add("## 10. Setups without a target")
    add("")
    add(
        "Under the locked stop-only policy a setup without a target cannot win. These rows are "
        "included in every table above; here they are shown apart."
    )
    add("")
    targets = result.target_summary
    rows = [
        [row["timeframe"], row["direction"], row["has_target"], _count(row["setups"]),
         _count(row["resolved"]), _percent(row["win_rate"]), _number(row["avg_net_r"]),
         _number(row["total_net_r"], 1), row["sample_class"]]
        for _, row in targets[targets["direction"] == ALL].iterrows()
    ]
    add(_table(
        ["TF", "Dir.", "Has target", "Setups", "Resolved", "Win rate", "Avg net R", "Total net R",
         "Sample"],
        rows,
    ))

    add("")
    add("## 11. Method")
    add("")
    config = meta["config"]
    add(
        "- **Grouping** uses only facts fixed when the setup was created: structure, zone, "
        "sweep, direction, timeframe, and the calendar year of the setup time. Outcomes are "
        "measured, never used to group."
    )
    add(
        f"- **Sample classes** by resolved trades: under {config['min_resolved']} "
        f"{INSUFFICIENT_SAMPLE}, under {config['moderate_resolved']} LOW SAMPLE, under "
        f"{config['large_resolved']} MODERATE SAMPLE, otherwise LARGE SAMPLE. These are "
        "reporting categories, not significance tests."
    )
    add(
        f"- **Labels** (discovery segment): {INSUFFICIENT_SAMPLE} below "
        f"{config['min_resolved']} resolved trades; {NEGATIVE} when average net R is not above "
        f"zero; {UNSTABLE} when positive but fewer than {config['min_stable_periods']} years "
        f"have {config['min_resolved']}+ trades, or fewer than "
        f"{config['stable_positive_share']:.0%} of those years are positive, or the total is "
        "not positive without its best year, or the bootstrap interval is entirely below zero; "
        f"{PROMISING} when positive, stable, with "
        f"{config['moderate_resolved']}+ resolved trades and a bootstrap interval above zero; "
        f"{INTERESTING} otherwise. Labels describe this history. They are not strategy "
        "recommendations and not proof of an edge."
    )
    add(
        f"- **Holdout**: setups created on or after {config['holdout_start']} (UTC). It is "
        "never used to select, rank or label a group; its results are reported after the "
        "discovery labels are fixed."
    )
    add(
        "- **Ranking** is a sort, not a score: label, then sample class, then expectancy, "
        "profit factor, drawdown and ambiguous rate."
    )
    add(
        f"- **Interval**: 95% percentile bootstrap of average net R, "
        f"{config['bootstrap_resamples']:,} resamples, seed {config['bootstrap_seed']}, "
        "resampling whole anchors. It quantifies sampling uncertainty in this history and does "
        "not prove future profitability."
    )
    add(
        "- **Sensitivities** are research scenarios kept apart from the locked Phase 8 "
        "baseline: round-trip costs of "
        f"{', '.join(f'{cost:g}' for cost in config['cost_levels_bps'])} bps, and the TOUCH "
        "fill rule next to the locked THROUGH rule."
    )
    add(
        "- **Not done**: market-regime labels (no regime detector exists and none was added), "
        "plots (the project has no plotting convention), any strategy, filter, optimisation "
        "or model."
    )
    add("")
    return "\n".join(out)


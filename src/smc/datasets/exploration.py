"""Stage 10C: Exploration Analysis — setup-quality features vs. Phase 8 outcomes.

Exploration segment only: setup_time < 2023-01-01 UTC.
Hypothesis formation and exploratory measurement across the 48 registered candidate features.
No outcome from Development, Confirmation, or Forward Holdout is ever read or joined here.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from smc.analysis.phase10 import (
    ALL,
    DIRECTIONS,
    EXPLORATION,
    LONG,
    PROTOCOL,
    SHORT,
    Evidence,
    Phase10Protocol,
    assign_quantile,
    development_family,
    exploration_edges,
    quantile_spread,
    spearman,
)
from smc.backtest.engine import read_trades
from smc.backtest.models import RESOLVED, backtests_dir
from smc.config import Settings
from smc.datasets.register import (
    FEATURE_NAMES,
    PRIMARY_TIMEFRAMES,
    REGISTER,
    register_hash,
    spec_of,
)
from smc.datasets.store import (
    DatasetError,
    dataset_dir,
    read_setup_features,
    validate_setup_features,
)


@dataclass
class ExplorationResult:
    features_df: pd.DataFrame
    quintiles_df: pd.DataFrame
    evidence: list[Evidence]
    manifest: dict


def exploration_dir(settings: Settings, output_dir: Path | None = None) -> Path:
    """Default output directory: data/analysis/phase10/symbol=<SYMBOL>/exploration."""
    if output_dir is not None:
        return Path(output_dir)
    features_dir = Path(settings.paths.features_dir)
    return (
        features_dir.parent / "analysis" / "phase10" / f"symbol={settings.symbol}" / "exploration"
    )


def validate_dataset_freeze(settings: Settings, ds_dir: Path | None = None) -> dict:
    """Ensure setup-feature dataset matches manifest and frozen register before loading outcomes."""
    directory = ds_dir or dataset_dir(settings)
    manifest = validate_setup_features(directory)
    if manifest["register_sha256"] != register_hash():
        raise DatasetError("the feature register differs from the frozen register")
    return manifest


def load_exploration_data(
    settings: Settings,
    timeframes: Sequence[str] = ("5m", "15m", "1h", "4h"),
    ds_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Join feature dataset with Phase 8 trade outcomes, strictly filtered to EXPLORATION."""
    validate_dataset_freeze(settings, ds_dir)
    directory = ds_dir or dataset_dir(settings)
    bt_dir = backtests_dir(settings)
    exp_tables = {}

    for tf in timeframes:
        features = read_setup_features(directory, tf)
        trades = read_trades(bt_dir, settings.symbol, tf)

        # Merge on setup_id
        trade_cols = [
            "setup_id", "outcome", "net_r", "gross_r", "fees_r",
            "entry_price", "exit_price", "risk",
        ]
        merged = features.merge(trades[trade_cols], on="setup_id", suffixes=("", "_trade"))

        # Strict chronological filter to EXPLORATION segment only (< 2023-01-01)
        exp = merged[merged["segment"] == EXPLORATION].copy()
        cutoff = pd.Timestamp("2023-01-01", tz="UTC")
        if not (exp["setup_time"] < cutoff).all():
            raise DatasetError(f"{tf}: exploration slice contains setups at or after {cutoff}")

        # Cost per basis point in R: notional / 2 / 10000 / risk
        entry_p = exp["entry_price"].to_numpy(dtype="float64")
        exit_p = exp["exit_price"].to_numpy(dtype="float64")
        notional = entry_p + exit_p
        exp["cost_per_bp"] = notional / 2.0 / 10000.0 / exp["risk"].to_numpy(dtype="float64")
        exp["is_resolved"] = exp["outcome"].isin(RESOLVED)

        exp_tables[tf] = exp

    return exp_tables


def bootstrap_spread_interval(
    values: np.ndarray,
    net_r: np.ndarray,
    clusters: np.ndarray,
    edges: np.ndarray,
    *,
    resamples: int = PROTOCOL.bootstrap_resamples,
    level: float = PROTOCOL.bootstrap_level,
    seed: int = PROTOCOL.bootstrap_seed,
) -> tuple[float, float]:
    """95% whole-anchor bootstrap confidence interval for quintile spread (Q5 - Q1)."""
    if len(values) < 5 or np.isnan(edges).any():
        return float("nan"), float("nan")
    q = assign_quantile(values, edges)
    valid_q = q >= 0
    if not valid_q.any():
        return float("nan"), float("nan")

    _, inv = np.unique(clusters, return_inverse=True)
    m_clusters = len(_)
    s0 = np.bincount(inv, weights=np.where(q == 0, net_r, 0.0), minlength=m_clusters)
    c0 = np.bincount(inv, weights=(q == 0).astype(float), minlength=m_clusters)
    s4 = np.bincount(inv, weights=np.where(q == 4, net_r, 0.0), minlength=m_clusters)
    c4 = np.bincount(inv, weights=(q == 4).astype(float), minlength=m_clusters)

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, m_clusters, size=(resamples, m_clusters))
    b_s0 = s0[picks].sum(axis=1)
    b_c0 = c0[picks].sum(axis=1)
    b_s4 = s4[picks].sum(axis=1)
    b_c4 = c4[picks].sum(axis=1)

    valid = (b_c0 > 0) & (b_c4 > 0)
    if not valid.any():
        return float("nan"), float("nan")
    spreads = np.where(valid, (b_s4 / np.maximum(b_c4, 1)) - (b_s0 / np.maximum(b_c0, 1)), np.nan)
    alpha = (1.0 - level) / 2.0
    ci = np.nanquantile(spreads, [alpha, 1.0 - alpha])
    return float(ci[0]), float(ci[1])


def bootstrap_spearman_interval(
    values: np.ndarray,
    net_r: np.ndarray,
    clusters: np.ndarray,
    *,
    resamples: int = PROTOCOL.bootstrap_resamples,
    level: float = PROTOCOL.bootstrap_level,
    seed: int = PROTOCOL.bootstrap_seed,
) -> tuple[float, float]:
    """95% whole-anchor bootstrap confidence interval for Spearman rank correlation."""
    if len(values) < 5:
        return float("nan"), float("nan")
    rx = pd.Series(values).rank().to_numpy(dtype="float64")
    ry = pd.Series(net_r).rank().to_numpy(dtype="float64")

    _, inv = np.unique(clusters, return_inverse=True)
    m_clusters = len(_)
    t_1 = np.bincount(inv, minlength=m_clusters).astype(float)
    t_x = np.bincount(inv, weights=rx, minlength=m_clusters)
    t_y = np.bincount(inv, weights=ry, minlength=m_clusters)
    t_xx = np.bincount(inv, weights=rx**2, minlength=m_clusters)
    t_yy = np.bincount(inv, weights=ry**2, minlength=m_clusters)
    t_xy = np.bincount(inv, weights=rx * ry, minlength=m_clusters)

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, m_clusters, size=(resamples, m_clusters))

    n_b = t_1[picks].sum(axis=1)
    x_b = t_x[picks].sum(axis=1) / n_b
    y_b = t_y[picks].sum(axis=1) / n_b
    cov_b = (t_xy[picks].sum(axis=1) / n_b) - x_b * y_b
    var_x = (t_xx[picks].sum(axis=1) / n_b) - x_b**2
    var_y = (t_yy[picks].sum(axis=1) / n_b) - y_b**2
    denom = np.sqrt(np.maximum(var_x * var_y, 0.0))
    valid = denom > 1e-12
    rhos = np.where(valid, cov_b / np.maximum(denom, 1e-12), np.nan)
    alpha = (1.0 - level) / 2.0
    ci = np.nanquantile(rhos, [alpha, 1.0 - alpha])
    return float(ci[0]), float(ci[1])


def evaluate_sensitivities(
    values: np.ndarray,
    gross_r: np.ndarray,
    cost_per_bp: np.ndarray,
    edges: np.ndarray,
    base_sign: int,
    protocol: Phase10Protocol = PROTOCOL,
) -> tuple[bool, bool]:
    """Check whether the quintile spread sign remains stable across cost and slippage variations."""
    if base_sign == 0:
        return False, False

    cost_stable = True
    for c in protocol.cost_levels_bps:
        net_c = gross_r - (c * cost_per_bp)
        spread_c = quantile_spread(values, net_c, edges)
        if np.isnan(spread_c) or np.sign(spread_c) != base_sign:
            cost_stable = False
            break

    slippage_stable = True
    for s in protocol.slippage_levels_bps:
        # Baseline round-trip fee is 5 bps; slippage adds 2 * s bps round trip
        net_s = gross_r - ((5.0 + 2.0 * s) * cost_per_bp)
        spread_s = quantile_spread(values, net_s, edges)
        if np.isnan(spread_s) or np.sign(spread_s) != base_sign:
            slippage_stable = False
            break

    return cost_stable, slippage_stable


def evaluate_exploration_test(
    feature_name: str,
    timeframe: str,
    direction: str,
    data: pd.DataFrame,
    protocol: Phase10Protocol = PROTOCOL,
) -> tuple[dict, list[dict], Evidence]:
    """Evaluate one (feature, timeframe, direction) test on the exploration segment."""
    spec = spec_of(feature_name)
    eligible = (timeframe in spec.eligible_timeframes)

    # Direction slice
    slice_df = data if direction == ALL else data[data["direction"] == direction]
    total_setups = len(slice_df)

    # Non-null resolved trades
    resolved_slice = slice_df[slice_df["is_resolved"] & slice_df[feature_name].notna()]
    resolved_count = len(resolved_slice)

    # Base result dictionary
    base_row = {
        "feature": feature_name,
        "family": spec.family,
        "kind": spec.kind,
        "timeframe": timeframe,
        "direction": direction,
        "eligible": eligible,
        "setups": total_setups,
        "resolved": resolved_count,
        "evaluable": resolved_count >= protocol.min_resolved,
        "spearman_net_r": np.nan,
        "spearman_gross_r": np.nan,
        "spearman_ci_lower": np.nan,
        "spearman_ci_upper": np.nan,
        "quintile_spread_net_r": np.nan,
        "quintile_spread_gross_r": np.nan,
        "spread_ci_lower": np.nan,
        "spread_ci_upper": np.nan,
        "q1_net_r": np.nan,
        "q2_net_r": np.nan,
        "q3_net_r": np.nan,
        "q4_net_r": np.nan,
        "q5_net_r": np.nan,
        "observed_sign": 0,
        "meets_min_sample": resolved_count >= protocol.min_resolved,
        "meets_min_effect": False,
        "bootstrap_excludes_zero": False,
        "cost_stable": False,
        "slippage_stable": False,
        "significant": False,
        "checks_passed": False,
    }

    quintile_rows = []

    if resolved_count < protocol.min_resolved:
        evidence = Evidence(
            feature=feature_name,
            timeframe=timeframe,
            direction=direction,
            segment=EXPLORATION,
            resolved=resolved_count,
            sign=0,
            significant=False,
            checks_passed=False,
        )
        return base_row, quintile_rows, evidence

    # Extract arrays
    vals = resolved_slice[feature_name].to_numpy(dtype="float64")
    net_r = resolved_slice["net_r"].to_numpy(dtype="float64")
    gross_r = resolved_slice["gross_r"].to_numpy(dtype="float64")
    cost_per_bp = resolved_slice["cost_per_bp"].to_numpy(dtype="float64")
    clusters = resolved_slice["anchor_id"].to_numpy(dtype="int64")

    # Correlations
    rho_net = spearman(vals, net_r)
    rho_gross = spearman(vals, gross_r)

    # Quantiles
    segments = np.repeat(EXPLORATION, len(vals))
    edges = exploration_edges(vals, segments, quantiles=protocol.quantiles)
    spread_net = quantile_spread(vals, net_r, edges)
    spread_gross = quantile_spread(vals, gross_r, edges)

    # Per-quintile stats
    q_groups = assign_quantile(vals, edges)
    q_means_net = []
    for q_idx in range(protocol.quantiles):
        q_mask = (q_groups == q_idx)
        q_count = int(q_mask.sum())
        q_mean_net = float(net_r[q_mask].mean()) if q_count > 0 else np.nan
        q_mean_gross = float(gross_r[q_mask].mean()) if q_count > 0 else np.nan
        q_median_net = float(np.median(net_r[q_mask])) if q_count > 0 else np.nan
        q_wins = int((net_r[q_mask] > 0).sum())
        q_win_rate = q_wins / q_count if q_count > 0 else np.nan
        q_means_net.append(q_mean_net)

        lower_edge = -np.inf if q_idx == 0 else float(edges[q_idx - 1])
        upper_edge = np.inf if q_idx == protocol.quantiles - 1 else float(edges[q_idx])

        quintile_rows.append({
            "feature": feature_name,
            "timeframe": timeframe,
            "direction": direction,
            "quintile": q_idx + 1,
            "edge_lower": lower_edge,
            "edge_upper": upper_edge,
            "trades": q_count,
            "win_rate": q_win_rate,
            "mean_net_r": q_mean_net,
            "mean_gross_r": q_mean_gross,
            "median_net_r": q_median_net,
        })

    # Whole-anchor bootstrap intervals
    sp_ci_low, sp_ci_high = bootstrap_spearman_interval(vals, net_r, clusters)
    spread_ci_low, spread_ci_high = bootstrap_spread_interval(vals, net_r, clusters, edges)

    # Sign determination from quintile spread (with spearman agreement check)
    observed_sign = 0
    if not np.isnan(spread_net) and spread_net != 0:
        observed_sign = 1 if spread_net > 0 else -1

    meets_min_effect = bool(abs(spread_net) >= protocol.min_quintile_spread_r)
    bootstrap_excludes_zero = bool(
        (spread_ci_low > 0 and spread_ci_high > 0) or (spread_ci_low < 0 and spread_ci_high < 0)
    )

    cost_stable, slippage_stable = evaluate_sensitivities(
        vals, gross_r, cost_per_bp, edges, observed_sign, protocol
    )
    gross_agrees = bool(observed_sign != 0 and observed_sign == np.sign(spread_gross))

    significant = bool(meets_min_effect and bootstrap_excludes_zero)
    checks_passed = bool(cost_stable and slippage_stable and gross_agrees)

    base_row.update({
        "spearman_net_r": rho_net,
        "spearman_gross_r": rho_gross,
        "spearman_ci_lower": sp_ci_low,
        "spearman_ci_upper": sp_ci_high,
        "quintile_spread_net_r": spread_net,
        "quintile_spread_gross_r": spread_gross,
        "spread_ci_lower": spread_ci_low,
        "spread_ci_upper": spread_ci_high,
        "q1_net_r": q_means_net[0] if len(q_means_net) > 0 else np.nan,
        "q2_net_r": q_means_net[1] if len(q_means_net) > 1 else np.nan,
        "q3_net_r": q_means_net[2] if len(q_means_net) > 2 else np.nan,
        "q4_net_r": q_means_net[3] if len(q_means_net) > 3 else np.nan,
        "q5_net_r": q_means_net[4] if len(q_means_net) > 4 else np.nan,
        "observed_sign": observed_sign,
        "meets_min_effect": meets_min_effect,
        "bootstrap_excludes_zero": bootstrap_excludes_zero,
        "cost_stable": cost_stable,
        "slippage_stable": slippage_stable,
        "significant": significant,
        "checks_passed": checks_passed,
    })

    evidence = Evidence(
        feature=feature_name,
        timeframe=timeframe,
        direction=direction,
        segment=EXPLORATION,
        resolved=resolved_count,
        sign=observed_sign,
        significant=significant,
        checks_passed=checks_passed,
    )

    return base_row, quintile_rows, evidence


def compute_exploration_analysis(
    settings: Settings,
    timeframes: Sequence[str] = ("5m", "15m", "1h", "4h"),
    protocol: Phase10Protocol = PROTOCOL,
    ds_dir: Path | None = None,
) -> ExplorationResult:
    """Run Stage 10C exploration analysis on the stored dataset and Phase 8 backtest trades."""
    manifest_info = validate_dataset_freeze(settings, ds_dir)
    exp_tables = load_exploration_data(settings, timeframes, ds_dir)

    feature_rows = []
    all_quintiles = []
    evidence_list = []

    # 1. Primary multiple-testing family on eligible timeframes
    primary_family = set(development_family())

    # Evaluate each registered feature on all specified timeframes and directions
    for spec in REGISTER:
        for tf in timeframes:
            for direction in DIRECTIONS:
                is_in_family = (spec.name, tf, direction) in primary_family
                row, q_rows, ev = evaluate_exploration_test(
                    spec.name, tf, direction, exp_tables[tf], protocol
                )
                row["in_primary_family"] = is_in_family
                feature_rows.append(row)
                all_quintiles.extend(q_rows)
                evidence_list.append(ev)

    features_df = pd.DataFrame(feature_rows)
    quintiles_df = pd.DataFrame(all_quintiles)

    total_setups = sum(len(df) for df in exp_tables.values())
    total_resolved = sum(int(df["is_resolved"].sum()) for df in exp_tables.values())

    manifest = {
        "analysis": "phase10_exploration",
        "stage": "10C",
        "symbol": settings.symbol,
        "segment": EXPLORATION,
        "segment_cutoff": "2023-01-01T00:00:00Z",
        "dataset_sha256": manifest_info["dataset_sha256"],
        "register_sha256": manifest_info["register_sha256"],
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": {
            "min_resolved": protocol.min_resolved,
            "min_quintile_spread_r": protocol.min_quintile_spread_r,
            "quantiles": protocol.quantiles,
            "bootstrap_resamples": protocol.bootstrap_resamples,
            "bootstrap_seed": protocol.bootstrap_seed,
            "cost_levels_bps": list(protocol.cost_levels_bps),
            "slippage_levels_bps": list(protocol.slippage_levels_bps),
        },
        "counts": {
            "timeframes": list(timeframes),
            "total_exploration_setups": total_setups,
            "total_exploration_resolved": total_resolved,
            "total_tests_evaluated": len(features_df),
            "primary_family_tests": len(primary_family),
        },
    }

    return ExplorationResult(features_df, quintiles_df, evidence_list, manifest)


def build_exploration_report(result: ExplorationResult) -> str:
    """Generate human-readable Markdown exploration report."""
    df = result.features_df
    m = result.manifest
    proto = m["protocol"]

    lines = [
        "# Phase 10 Stage 10C: Exploration Analysis Report",
        "",
        f"**Symbol:** {m['symbol']}  ",
        f"**Segment:** {m['segment']} (setup_time < {m['segment_cutoff']})  ",
        f"**Dataset SHA-256:** `{m['dataset_sha256']}`  ",
        f"**Register SHA-256:** `{m['register_sha256']}`  ",
        f"**Generated:** {m['generated_at']}  ",
        "",
        "## 1. Protocol Conventions & Scope",
        "",
        "- **Segment:** EXPLORATION only ($T < 2023\\text{-}01\\text{-}01$ UTC).",
        "  No Development or Confirmation outcomes were joined.",
        f"- **Minimum sample:** {proto['min_resolved']} resolved trades per test.",
        f"- **Minimum effect:** {proto['min_quintile_spread_r']:.2f} R top-minus-bottom "
        f"quintile spread ($Q_5 - Q_1$).",
        f"- **Quantiles:** {proto['quantiles']} (exploration-only quantile edges).",
        f"- **Bootstrap:** 95% whole-anchor bootstrap CI "
        f"({proto['bootstrap_resamples']} resamples, seed {proto['bootstrap_seed']}).",
        f"- **Sensitivities:** Fees: {proto['cost_levels_bps']} bps round trip; "
        f"Slippage: {proto['slippage_levels_bps']} bps per side.",
        "",
        "## 2. Exploration Universe Summary",
        "",
        f"- **Total Exploration Setups:** {m['counts']['total_exploration_setups']:,}",
        f"- **Total Resolved Trades:** {m['counts']['total_exploration_resolved']:,}",
        f"- **Tests Evaluated:** {m['counts']['total_tests_evaluated']} "
        f"(Primary Family: {m['counts']['primary_family_tests']} tests)",
        "",
        "## 3. Top Exploration Candidate Features (Pooled, Eligible Timeframes)",
        "",
        "Features meeting minimum sample ($N \\ge 300$) and minimum effect "
        "($|\\text{spread}| \\ge 0.10$ R) with 95% bootstrap CI excluding zero:",
        "",
        "| Feature | TF | Dir | Resolved | Spearman ρ (Net) | Q5-Q1 Spread | "
        "95% Bootstrap CI | Sign | Cost OK | Slip OK |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    # Filter to eligible, significant pooled candidates
    sig_pooled = df[
        df["eligible"]
        & df["in_primary_family"]
        & (df["direction"] == ALL)
        & df["significant"]
    ].sort_values("quintile_spread_net_r", key=abs, ascending=False)

    for _, row in sig_pooled.iterrows():
        ci_str = f"[{row['spread_ci_lower']:.3f}, {row['spread_ci_upper']:.3f}]"
        c_ok = "Yes" if row["cost_stable"] else "No"
        s_ok = "Yes" if row["slippage_stable"] else "No"
        lines.append(
            f"| `{row['feature']}` | {row['timeframe']} | {row['direction']} | "
            f"{row['resolved']:,} | {row['spearman_net_r']:+.3f} | "
            f"{row['quintile_spread_net_r']:+.3f} | {ci_str} | {row['observed_sign']:+d} | "
            f"{c_ok} | {s_ok} |"
        )

    if sig_pooled.empty:
        lines.append("| *(None)* | - | - | - | - | - | - | - | - | - |")

    lines.extend([
        "",
        "## 4. Cross-Timeframe Consistency Analysis (Exploration)",
        "",
        "A direction-agnostic feature requires cross-timeframe agreement in sign across "
        "at least two eligible timeframes to advance towards an `INTERESTING` "
        "verdict in Development.",
        "",
        "| Feature | Family | 5m Sign (Spread) | 15m Sign (Spread) | 1h Sign (Spread) | "
        "Consistent TFs |",
        "|---|---|---|---|---|---|",
    ])

    # Group by feature for ALL direction
    pooled_df = df[df["eligible"] & (df["direction"] == ALL)]
    for feat in FEATURE_NAMES:
        feat_rows = pooled_df[pooled_df["feature"] == feat].set_index("timeframe")
        signs = {}
        for tf in PRIMARY_TIMEFRAMES:
            if tf in feat_rows.index and feat_rows.loc[tf, "evaluable"]:
                s = int(feat_rows.loc[tf, "observed_sign"])
                sp = float(feat_rows.loc[tf, "quintile_spread_net_r"])
                signs[tf] = f"{s:+d} ({sp:+.2f}R)"
            else:
                signs[tf] = "N/A"

        # Count non-zero matching signs
        obs_signs = [
            int(feat_rows.loc[tf, "observed_sign"])
            for tf in PRIMARY_TIMEFRAMES
            if tf in feat_rows.index and feat_rows.loc[tf, "evaluable"]
        ]
        pos_cnt = sum(1 for s in obs_signs if s > 0)
        neg_cnt = sum(1 for s in obs_signs if s < 0)
        max_consistent = max(pos_cnt, neg_cnt)

        spec = spec_of(feat)
        s5 = signs.get("5m", "N/A")
        s15 = signs.get("15m", "N/A")
        s1h = signs.get("1h", "N/A")
        n_elig = len(spec.eligible_timeframes)
        lines.append(
            f"| `{feat}` | {spec.family} | {s5} | {s15} | {s1h} | {max_consistent} / {n_elig} |"
        )

    lines.extend([
        "",
        "## 5. Potential Route 2 Candidates (Direction-Specific Exploration)",
        "",
        "Features that show strong direction-specific relationships (LONG or SHORT) in Exploration "
        "that may qualify for Route 2 preregistration if also confirmed in Development:",
        "",
        "| Feature | Direction | Timeframe | Resolved | Spearman ρ | Spread (R) | "
        "95% Bootstrap CI | Significant | Checks Passed |",
        "|---|---|---|---|---|---|---|---|---|",
    ])

    route2_cands = df[
        df["eligible"]
        & df["in_primary_family"]
        & (df["direction"].isin([LONG, SHORT]))
        & df["significant"]
    ].sort_values("quintile_spread_net_r", key=abs, ascending=False)

    for _, row in route2_cands.head(25).iterrows():
        ci_str = f"[{row['spread_ci_lower']:.3f}, {row['spread_ci_upper']:.3f}]"
        sig_str = "Yes" if row["significant"] else "No"
        chk_str = "Yes" if row["checks_passed"] else "No"
        lines.append(
            f"| `{row['feature']}` | {row['direction']} | {row['timeframe']} | "
            f"{row['resolved']:,} | {row['spearman_net_r']:+.3f} | "
            f"{row['quintile_spread_net_r']:+.3f} | {ci_str} | {sig_str} | {chk_str} |"
        )

    if route2_cands.empty:
        lines.append("| *(None)* | - | - | - | - | - | - | - | - |")

    lines.extend([
        "",
        "## 6. Research Limitations",
        "",
        "- Exploration results are observational hypotheses generated on past data "
        "($< 2023\\text{-}01\\text{-}01$).",
        "- **A feature associated with past outcomes is NOT a validated edge "
        "and not a trading rule.**",
        "- Multiple testing in Exploration is exploratory; formal error control "
        "(Benjamini-Hochberg FDR 10%) applies strictly to the Development segment in Stage 10D.",
        "- No confirmation data was exposed during this stage.",
        "",
    ])

    return "\n".join(lines)


def write_exploration_analysis(result: ExplorationResult, directory: Path) -> dict:
    """Store exploration analysis tables, serialized evidence, manifest, and report."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    # 1. Feature metrics table
    features_csv = directory / "exploration_features.csv"
    result.features_df.to_csv(features_csv, index=False, lineterminator="\n")

    # 2. Quintiles table
    quintiles_csv = directory / "exploration_quintiles.csv"
    result.quintiles_df.to_csv(quintiles_csv, index=False, lineterminator="\n")

    # 3. Serialized evidence JSON
    evidence_json = directory / "exploration_evidence.json"
    evidence_payload = [asdict(ev) for ev in result.evidence]
    evidence_json.write_text(
        json.dumps(evidence_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # 4. Report Markdown
    report_md = directory / "report.md"
    report_text = build_exploration_report(result)
    report_md.write_text(report_text, encoding="utf-8")

    # 5. Manifest JSON
    manifest = json.loads(json.dumps(result.manifest))
    manifest["files"] = {
        "features_csv": hashlib.sha256(features_csv.read_bytes()).hexdigest(),
        "quintiles_csv": hashlib.sha256(quintiles_csv.read_bytes()).hexdigest(),
        "evidence_json": hashlib.sha256(evidence_json.read_bytes()).hexdigest(),
        "report_md": hashlib.sha256(report_md.read_bytes()).hexdigest(),
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return manifest

"""Phase 10 protocol rules, proved on synthetic numbers.

No stored outcome is read and nothing is measured on real data. `Evidence` rows here are made
up so that each rule can be hit exactly.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from smc.analysis.phase10 import (
    ALL,
    CONFIRMATION,
    CONFIRMATION_MARKER,
    CONSISTENT,
    DEVELOPMENT,
    EXPLORATION,
    FAIL,
    FORWARD,
    INTERESTING,
    MIXED,
    NO_SUPPORT,
    NOT_EVALUABLE,
    NOT_SUPPORTED,
    OPPOSED,
    OPPOSES,
    PASS,
    PREREGISTRATION_FILE,
    PROTOCOL,
    ROBUST,
    ROUTE_2,
    ROUTE_REGISTER,
    SUPPORTS,
    Evidence,
    Phase10Protocol,
    PreregEntry,
    ProtocolError,
    anchor_clusters,
    assign_quantile,
    benjamini_hochberg,
    check_anchor_integrity,
    confirmation_verdicts,
    confirmed_entries,
    development_family,
    direction_consistency,
    evidence_status,
    exploration_edges,
    feature_verdict,
    holm,
    load_preregistration,
    open_confirmation,
    permutation_pvalue,
    quantile_spread,
    segment_of,
    shuffle_outcomes,
    spearman,
    timeframe_outcome,
    validate_preregistration,
    write_preregistration,
)
from smc.datasets.register import (
    DIRECTION_AGNOSTIC,
    DIRECTION_SPECIFIC,
    LONG,
    REGISTER,
    SHORT,
    TIMEFRAME_SPECIFIC,
    spec_of,
)

STAGES = (EXPLORATION, DEVELOPMENT, CONFIRMATION)
TIMEFRAMES = ("5m", "15m", "1h")


def ev(feature, timeframe, direction=ALL, segment=DEVELOPMENT, *, resolved=1000, sign=1,
       significant=True, checks=True) -> Evidence:
    return Evidence(feature, timeframe, direction, segment, resolved, sign, significant, checks)


def support(feature, timeframes=TIMEFRAMES, direction=ALL, sign=1, segments=STAGES,
            **changes) -> list[Evidence]:
    return [ev(feature, timeframe, direction, segment, sign=sign, **changes)
            for timeframe in timeframes for segment in segments]


def pooled(feature="rr", sign=1) -> PreregEntry:
    return PreregEntry(feature, DIRECTION_AGNOSTIC, ALL, sign)


def with_spec(name: str, **fields) -> tuple:
    return tuple(replace(spec, **fields) if spec.name == name else spec for spec in REGISTER)


def test_protocol_conventions_are_the_approved_ones():
    assert Phase10Protocol() == PROTOCOL
    assert (PROTOCOL.development_start, PROTOCOL.confirmation_start) == (
        "2023-01-01", "2025-01-01")
    assert (PROTOCOL.freeze_date, PROTOCOL.forward_start) == ("2026-10-03", "2026-10-04")
    assert (PROTOCOL.development_fdr, PROTOCOL.confirmation_alpha) == (0.10, 0.05)
    assert (PROTOCOL.min_resolved, PROTOCOL.min_quintile_spread_r, PROTOCOL.quantiles) == (
        300, 0.10, 5)
    assert (PROTOCOL.bootstrap_level, PROTOCOL.bootstrap_resamples, PROTOCOL.bootstrap_seed) == (
        0.95, 1000, 20250101)
    assert PROTOCOL.cost_levels_bps == (0.0, 2.0, 5.0, 10.0)
    assert PROTOCOL.slippage_levels_bps == (1.0, 2.0)
    assert (PROTOCOL.baseline_fill_rule, PROTOCOL.sensitivity_fill_rule) == ("THROUGH", "TOUCH")


# --- 7. segment boundaries and anchor clustering ------------------------------------------------


def test_segments_split_on_setup_time_at_the_approved_boundaries():
    times = pd.to_datetime(
        ["2019-09-10 16:00", "2022-12-31 23:59:59.999", "2023-01-01 00:00",
         "2024-12-31 23:59:59.999", "2025-01-01 00:00", "2026-10-03 23:59:59.999",
         "2026-10-04 00:00", "2027-05-01 12:00"], utc=True, format="ISO8601")
    assert segment_of(times).tolist() == [
        EXPLORATION, EXPLORATION, DEVELOPMENT, DEVELOPMENT, CONFIRMATION, CONFIRMATION,
        FORWARD, FORWARD,
    ]


def test_rows_of_one_anchor_share_a_cluster_and_a_segment():
    moment = pd.Timestamp("2022-12-31 23:55", tz="UTC")
    frame = pd.DataFrame(
        {
            "timeframe": ["5m", "5m", "5m", "1h", "5m"],
            "anchor_id": [4, 4, 5, 4, 4],
            "creation_time": [moment, moment, moment + pd.Timedelta(minutes=5), moment, moment],
        }
    )
    clusters = anchor_clusters(frame)
    assert clusters[0] == clusters[1] == clusters[4]
    assert len({clusters[0], clusters[2], clusters[3]}) == 3  # other anchor, other timeframe
    check_anchor_integrity(frame)
    segments = pd.Series(segment_of(frame["creation_time"]))
    assert (segments.groupby(clusters).nunique() == 1).all()
    assert segments.tolist() == [EXPLORATION, EXPLORATION, DEVELOPMENT, EXPLORATION,
                                 EXPLORATION]

    frame.loc[1, "creation_time"] = moment + pd.Timedelta(minutes=5)
    with pytest.raises(ProtocolError, match="one anchor"):
        check_anchor_integrity(frame)


# --- 8. quantile edges come from exploration only -----------------------------------------------


def test_quantile_edges_ignore_everything_after_exploration():
    rng = np.random.default_rng(1)
    values = rng.normal(size=900)
    segments = np.repeat([EXPLORATION, DEVELOPMENT, CONFIRMATION], 300)
    edges = exploration_edges(values, segments)
    assert len(edges) == 4 and (np.diff(edges) > 0).all()
    np.testing.assert_array_equal(edges, np.quantile(values[:300], [0.2, 0.4, 0.6, 0.8]))

    later = values.copy()
    later[300:] = later[300:] * 50 + 1000  # development and confirmation rewritten
    np.testing.assert_array_equal(exploration_edges(later, segments), edges)
    earlier = values.copy()
    earlier[:300] += 3.0
    assert not np.array_equal(exploration_edges(earlier, segments), edges)

    groups = assign_quantile(np.array([-10.0, edges[0], 0.0, 10.0, np.nan]), edges)
    assert groups.tolist()[0] == 0 and groups.tolist()[1] == 1 and groups.tolist()[3] == 4
    assert groups.tolist()[4] == -1  # an empty value belongs to no quantile
    counts = np.bincount(assign_quantile(values[:300], edges), minlength=5)
    assert counts.tolist() == [60, 60, 60, 60, 60]
    with pytest.raises(ProtocolError):
        exploration_edges(values, np.repeat([DEVELOPMENT], 900))


# --- 9. and 10. shuffled outcomes and a planted effect ------------------------------------------


def synthetic(seed: int = 0, anchors: int = 900, features: int = 20):
    """Anchors with one or two rows, noise features and an outcome unrelated to all of them."""
    rng = np.random.default_rng(seed)
    rows = rng.integers(1, 3, anchors)
    cluster = np.repeat(np.arange(anchors), rows)
    stratum = np.repeat(rng.integers(2019, 2023, anchors), rows)
    count = len(cluster)
    values = rng.normal(size=(features, count))
    target = np.where(rng.random(count) < 0.35, 2.0, -1.0) - 0.07
    return values, target, cluster, stratum


def test_shuffle_keeps_anchors_whole_and_strata_intact():
    _, target, cluster, stratum = synthetic()
    target = target + np.arange(len(target)) * 1e-6  # make every value distinct
    rng = np.random.default_rng(5)
    shuffled = shuffle_outcomes(target, cluster, stratum, rng)
    assert not np.array_equal(shuffled, target)
    for year in np.unique(stratum):
        keep = stratum == year
        assert sorted(shuffled[keep]) == sorted(target[keep])
    # the rows of an anchor still carry the outcomes of one single anchor
    origin = pd.Series(cluster, index=target)
    source = origin.reindex(shuffled).to_numpy()
    assert (pd.Series(source).groupby(cluster).nunique() == 1).all()
    again = shuffle_outcomes(target, cluster, stratum, np.random.default_rng(5))
    np.testing.assert_array_equal(shuffled, again)  # same seed, same shuffle


def test_unrelated_features_stay_within_the_false_discovery_rate():
    values, target, cluster, stratum = synthetic(seed=2)
    pvalues = [
        permutation_pvalue(row, target, cluster, stratum, resamples=199, seed=20250101 + i)
        for i, row in enumerate(values)
    ]
    assert 0.3 < float(np.mean(pvalues)) < 0.7  # no association: p-values are spread out
    passing = benjamini_hochberg(pvalues, PROTOCOL.development_fdr)
    assert passing.sum() <= 1
    # shuffling the outcomes of a real effect destroys it
    planted = target + 0.6 * values[0]
    assert permutation_pvalue(values[0], planted, cluster, stratum, resamples=199, seed=1) < 0.01
    rng = np.random.default_rng(9)
    broken = shuffle_outcomes(planted, cluster, stratum, rng)
    assert permutation_pvalue(values[0], broken, cluster, stratum, resamples=199, seed=1) > 0.05


@pytest.mark.parametrize("sign", [1, -1])
def test_a_planted_effect_is_recovered_with_its_sign(sign):
    values, target, cluster, stratum = synthetic(seed=4)
    planted = target + sign * 0.5 * values[7]
    pvalues = [
        permutation_pvalue(row, planted, cluster, stratum, resamples=199, seed=100 + i)
        for i, row in enumerate(values)
    ]
    passing = benjamini_hochberg(pvalues, PROTOCOL.development_fdr)
    assert passing[7] and passing.sum() <= 2
    assert np.sign(spearman(values[7], planted)) == sign
    segments = np.where(np.arange(len(planted)) < len(planted) // 2, EXPLORATION, DEVELOPMENT)
    edges = exploration_edges(values[7], segments)
    later = segments == DEVELOPMENT
    spread = quantile_spread(values[7][later], planted[later], edges)
    assert sign * spread >= PROTOCOL.min_quintile_spread_r
    assert abs(quantile_spread(values[3][later], planted[later],
                               exploration_edges(values[3], segments))) < abs(spread)


def test_statistical_tools_on_known_numbers():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, np.nan, 4, 5], [2, 1, 9, 4, 5]) == pytest.approx(0.8)
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))
    # Benjamini-Hochberg at 10% on five tests: thresholds 0.02, 0.04, 0.06, 0.08, 0.10
    assert benjamini_hochberg([0.01, 0.03, 0.07, 0.09, 0.5], 0.10).tolist() == [
        True, True, False, False, False]
    assert benjamini_hochberg([0.05, 0.06, 0.07, 0.08, 0.5], 0.10).tolist() == [
        True, True, True, True, False]
    # an empty p-value never passes but is still counted in the family size
    assert benjamini_hochberg([0.03, np.nan], 0.10).tolist() == [True, False]
    assert benjamini_hochberg([0.06, np.nan], 0.10).tolist() == [False, False]
    # Holm at 5% on four tests: thresholds 0.0125, 0.0167, 0.025, 0.05, stopping at a failure
    assert holm([0.01, 0.04, 0.03, 0.012], 0.05).tolist() == [True, False, False, True]
    assert holm([0.2, 0.001], 0.05).tolist() == [False, True]
    assert quantile_spread([1, 2, 3, 4], [0.0, 9.0, 9.0, 1.5], np.array([1.5, 3.5])) == 1.5


# --- 20. the multiple-testing family ------------------------------------------------------------


def test_family_is_pooled_long_and_short_on_eligible_timeframes_only():
    family = development_family()
    assert len(family) == len(set(family)) == 423  # (45 x 3 + 3 x 2) timeframes x 3 directions
    assert sum(len(spec.eligible_timeframes) for spec in REGISTER) * 3 == 423
    assert {timeframe for _, timeframe, _ in family} == set(TIMEFRAMES)  # never 4h
    assert {direction for _, _, direction in family} == {ALL, LONG, SHORT}
    hourly = [test for test in family if test[0] == "htf_1h_trend_aligned"]
    assert sorted({timeframe for _, timeframe, _ in hourly}) == ["15m", "5m"] and len(hourly) == 6

    declared = with_spec("rr", direction_scope=DIRECTION_SPECIFIC, declared_direction=SHORT,
                         declared_sign=-1)
    own = [test for test in development_family(declared) if test[0] == "rr"]
    assert own == [("rr", "5m", SHORT), ("rr", "15m", SHORT), ("rr", "1h", SHORT)]
    assert len(development_family(declared)) == 423 - 6


# --- 17. fewer than 300 resolved trades ---------------------------------------------------------


def test_a_test_below_300_resolved_trades_is_not_evaluable():
    assert evidence_status(ev("rr", "1h", resolved=300), 1) == SUPPORTS
    assert evidence_status(ev("rr", "1h", resolved=299), 1) == NOT_EVALUABLE
    assert evidence_status(ev("rr", "1h", resolved=299, sign=-1), 1) == NOT_EVALUABLE
    assert evidence_status(None, 1) == NOT_EVALUABLE
    assert evidence_status(ev("rr", "1h", sign=-1), 1) == OPPOSES
    assert evidence_status(ev("rr", "1h", significant=False), 1) == NO_SUPPORT
    assert evidence_status(ev("rr", "1h", checks=False), 1) == NO_SUPPORT

    spec = spec_of("rr")
    assert timeframe_outcome(spec, {"5m": SUPPORTS, "15m": SUPPORTS, "1h": NOT_EVALUABLE}) == PASS
    # it neither rejects ...
    assert timeframe_outcome(spec, {"5m": SUPPORTS, "15m": NOT_EVALUABLE,
                                    "1h": NOT_EVALUABLE}) == NOT_EVALUABLE
    assert timeframe_outcome(spec, {"5m": SUPPORTS, "15m": NO_SUPPORT,
                                    "1h": NOT_EVALUABLE}) == NOT_EVALUABLE
    # ... nor supports
    assert timeframe_outcome(spec, {"5m": SUPPORTS, "15m": NO_SUPPORT, "1h": NO_SUPPORT}) == FAIL
    assert timeframe_outcome(spec, {"5m": NOT_EVALUABLE, "15m": NO_SUPPORT,
                                    "1h": NO_SUPPORT}) == FAIL

    thin = support("rr", ("5m", "15m")) + support("rr", ("1h",), resolved=299, sign=-1)
    assert feature_verdict(pooled(), thin, confirmed=True).label == ROBUST
    thin = support("rr", ("5m",)) + support("rr", ("15m", "1h"), resolved=120)
    verdict = feature_verdict(pooled(), thin, confirmed=True)
    assert verdict.label == NOT_EVALUABLE and verdict.timeframes_evaluated == ("5m",)


# --- 14. ineligible timeframes and tampered outcomes --------------------------------------------


def test_ineligible_timeframes_never_change_a_verdict():
    entry = pooled("htf_1h_trend_aligned")  # eligible on 5m and 15m only
    base = support("htf_1h_trend_aligned", ("5m", "15m"))
    clean = feature_verdict(entry, base, confirmed=True)
    assert clean.label == ROBUST and clean.timeframes_confirmed == ("5m", "15m")

    against = base + support("htf_1h_trend_aligned", ("1h", "4h"), sign=-1)
    assert feature_verdict(entry, against, confirmed=True) == clean
    # an ineligible timeframe cannot rescue a feature either
    one = support("htf_1h_trend_aligned", ("5m",)) + support(
        "htf_1h_trend_aligned", ("15m",), significant=False)
    weak = feature_verdict(entry, one, confirmed=True)
    assert weak.label == NOT_SUPPORTED
    rescued = one + support("htf_1h_trend_aligned", ("1h", "4h"))
    assert feature_verdict(entry, rescued, confirmed=True) == weak


def test_4h_outcomes_never_count_for_or_against_any_feature():
    for spec in REGISTER:
        assert "4h" not in spec.eligible_timeframes
    base = support("rr", ("5m", "15m")) + support("rr", ("1h",), significant=False)
    clean = feature_verdict(pooled(), base, confirmed=True)
    for sign in (1, -1):
        four_hour = support("rr", ("4h",), sign=sign) + support("rr", ("4h",), LONG, sign=sign)
        assert feature_verdict(pooled(), base + four_hour, confirmed=True) == clean
    statuses = {"5m": SUPPORTS, "15m": NO_SUPPORT, "1h": NO_SUPPORT, "4h": SUPPORTS}
    assert timeframe_outcome(spec_of("rr"), statuses) == FAIL


# --- 15. cross-timeframe eligibility ------------------------------------------------------------


def test_a_cross_timeframe_feature_needs_two_eligible_timeframes():
    def verdict(supporting):
        rest = [name for name in TIMEFRAMES if name not in supporting]
        rows = support("rr", supporting) + support("rr", rest, significant=False)
        return feature_verdict(pooled(), rows, confirmed=True)

    assert verdict(("1h",)).label == NOT_SUPPORTED
    assert verdict(()).label == NOT_SUPPORTED
    two = verdict(("5m", "1h"))
    assert two.label == ROBUST and two.timeframes_confirmed == ("5m", "1h")
    assert verdict(TIMEFRAMES).label == ROBUST
    # an opposite, significant result on the third timeframe is not support
    rows = support("rr", ("5m", "15m")) + support("rr", ("1h",), sign=-1)
    assert feature_verdict(pooled(), rows, confirmed=True).timeframes_confirmed == ("5m", "15m")


def test_interesting_needs_development_and_a_matching_exploration_sign():
    early = (EXPLORATION, DEVELOPMENT)
    rows = support("rr", segments=early)
    assert feature_verdict(pooled(), rows, confirmed=False).label == INTERESTING
    # exploration only has to agree in sign; it need not be significant itself
    quiet = support("rr", segments=(EXPLORATION,), significant=False) + support(
        "rr", segments=(DEVELOPMENT,))
    assert feature_verdict(pooled(), quiet, confirmed=False).label == INTERESTING
    flipped = support("rr", segments=(EXPLORATION,), sign=-1) + support(
        "rr", segments=(DEVELOPMENT,))
    assert feature_verdict(pooled(), flipped, confirmed=False).label == NOT_SUPPORTED
    # without confirmation nothing is robust, and confirmation alone is not enough
    assert feature_verdict(pooled(), rows, confirmed=True).label == NOT_EVALUABLE
    late_only = support("rr", segments=(CONFIRMATION,)) + support(
        "rr", segments=early, significant=False)
    assert feature_verdict(pooled(), late_only, confirmed=True).label == NOT_SUPPORTED
    failed_checks = support("rr", segments=early) + support(
        "rr", segments=(CONFIRMATION,), checks=False)
    assert feature_verdict(pooled(), failed_checks, confirmed=True).label == NOT_SUPPORTED


# --- 16. timeframe-specific eligibility ---------------------------------------------------------


def test_a_timeframe_specific_feature_must_hold_on_every_declared_timeframe():
    register = with_spec("rr", eligible_timeframes=("15m", "1h"),
                         timeframe_scope=TIMEFRAME_SPECIFIC)

    def verdict(rows):
        return feature_verdict(pooled(), rows, confirmed=True, register=register)

    both = verdict(support("rr", ("15m", "1h")))
    assert both.label == ROBUST and both.timeframes_evaluated == ("15m", "1h")
    # "at least one" is not enough
    one = support("rr", ("1h",)) + support("rr", ("15m",), significant=False)
    assert verdict(one).label == NOT_SUPPORTED
    # the undeclared 5m is ignored whatever it shows
    assert verdict(support("rr", ("15m", "1h")) + support("rr", ("5m",), sign=-1)) == both
    assert verdict(one + support("rr", ("5m",))).label == NOT_SUPPORTED
    # a declared timeframe that cannot be evaluated leaves the feature not evaluable
    thin = support("rr", ("1h",)) + support("rr", ("15m",), resolved=50)
    assert verdict(thin).label == NOT_EVALUABLE

    single = with_spec("rr", eligible_timeframes=("1h",), timeframe_scope=TIMEFRAME_SPECIFIC)
    rows = support("rr", ("1h",)) + support("rr", ("5m", "15m"), sign=-1)
    assert feature_verdict(pooled(), rows, confirmed=True, register=single).label == ROBUST


# --- 18. direction-agnostic features ------------------------------------------------------------


def test_direction_consistency_of_a_direction_agnostic_feature():
    long, short = ev("rr", "1h", LONG), ev("rr", "1h", SHORT)
    assert direction_consistency(long, short) == CONSISTENT
    assert direction_consistency(long, replace(short, sign=-1)) == OPPOSED
    assert direction_consistency(long, replace(short, significant=False)) == MIXED
    assert direction_consistency(long, replace(short, sign=-1, significant=False)) == MIXED
    assert direction_consistency(long, replace(short, resolved=299)) == NOT_EVALUABLE
    assert direction_consistency(long, None) == NOT_EVALUABLE


def test_opposed_directions_block_the_direction_agnostic_reading():
    base = support("rr")
    sides = support("rr", direction=LONG) + support("rr", direction=SHORT)
    agree = feature_verdict(pooled(), base + sides, confirmed=True)
    assert (agree.label, agree.direction_consistency, agree.qualifier) == (ROBUST, CONSISTENT, "")

    mixed = base + support("rr", direction=LONG) + support("rr", direction=SHORT,
                                                           significant=False)
    weaker = feature_verdict(pooled(), mixed, confirmed=True)
    assert (weaker.label, weaker.direction_consistency) == (ROBUST, MIXED)

    opposed = base + support("rr", direction=LONG) + support("rr", direction=SHORT, sign=-1)
    blocked = feature_verdict(pooled(), opposed, confirmed=True)
    assert (blocked.label, blocked.direction_consistency) == (NOT_SUPPORTED, OPPOSED)
    assert "opposite" in blocked.reason

    unknown = feature_verdict(pooled(), base, confirmed=True)  # no per-direction evidence
    assert (unknown.label, unknown.direction_consistency) == (ROBUST, NOT_EVALUABLE)
    # opposite signs on 4h are ignored: 4h is never eligible
    far = base + sides + support("rr", ("4h",), LONG) + support("rr", ("4h",), SHORT, sign=-1)
    assert feature_verdict(pooled(), far, confirmed=True) == agree


# --- 19. direction-specific sample handling -----------------------------------------------------


def route_2(feature="rr", direction=LONG, sign=1) -> PreregEntry:
    return PreregEntry(feature, DIRECTION_SPECIFIC, direction, sign, ROUTE_2)


def test_a_direction_specific_verdict_uses_only_its_own_direction():
    entry = route_2()
    rows = support("rr", direction=LONG)
    verdict = feature_verdict(entry, rows, confirmed=True)
    assert (verdict.label, verdict.qualifier, verdict.direction) == (
        ROBUST, DIRECTION_SPECIFIC, LONG)
    assert verdict.direction_consistency == ""  # not a pooled claim
    # SHORT going the other way and a failing pooled result do not touch it
    noise = support("rr", direction=SHORT, sign=-1) + support("rr", significant=False)
    assert feature_verdict(entry, rows + noise, confirmed=True) == verdict
    # strong pooled and SHORT results cannot stand in for the declared direction
    borrowed = support("rr") + support("rr", direction=SHORT)
    assert feature_verdict(entry, borrowed, confirmed=True).label == NOT_EVALUABLE


def test_the_300_trade_minimum_applies_inside_the_declared_direction():
    entry = route_2()
    plenty_pooled = support("rr", resolved=5000)
    thin = support("rr", direction=LONG, resolved=250)
    verdict = feature_verdict(entry, plenty_pooled + thin, confirmed=True)
    assert verdict.label == NOT_EVALUABLE and verdict.timeframes_evaluated == ()
    partly = support("rr", ("5m", "15m"), LONG, resolved=300) + support(
        "rr", ("1h",), LONG, resolved=299)
    verdict = feature_verdict(entry, partly, confirmed=True)
    assert verdict.label == ROBUST and verdict.timeframes_evaluated == ("5m", "15m")
    # direction-specific findings still need every stage, including the other criteria
    unchecked = support("rr", direction=LONG, segments=(EXPLORATION, DEVELOPMENT)) + support(
        "rr", direction=LONG, segments=(CONFIRMATION,), checks=False)
    assert feature_verdict(entry, unchecked, confirmed=True).label == NOT_SUPPORTED


# --- 22. the two routes to a direction-specific relationship ------------------------------------


def test_route_2_needs_exploration_and_development_each_on_its_own():
    early = (EXPLORATION, DEVELOPMENT)
    shown = support("rr", direction=LONG, segments=early)
    validate_preregistration([route_2()], shown)
    validate_preregistration([pooled(), route_2()], shown)  # pooled entries need no evidence

    cases = {
        "development only": support("rr", direction=LONG, segments=(DEVELOPMENT,)),
        "exploration only": support("rr", direction=LONG, segments=(EXPLORATION,)),
        "exploration not significant": support(
            "rr", direction=LONG, segments=(EXPLORATION,), significant=False
        ) + support("rr", direction=LONG, segments=(DEVELOPMENT,)),
        "signs disagree": support("rr", direction=LONG, segments=(EXPLORATION,), sign=-1)
        + support("rr", direction=LONG, segments=(DEVELOPMENT,)),
        "other direction": support("rr", direction=SHORT, segments=early),
        "pooled only": support("rr", segments=early),
        "one timeframe": support("rr", ("1h",), LONG, segments=early),
        "too few trades": support("rr", direction=LONG, segments=early, resolved=299),
        "confirmation used": support("rr", direction=LONG, segments=(CONFIRMATION,)),
        "nothing": [],
    }
    for name, rows in cases.items():
        with pytest.raises(ProtocolError, match="route 2"):
            validate_preregistration([route_2()], rows)
        assert name
    with pytest.raises(ProtocolError, match="route 2"):
        validate_preregistration([route_2(sign=-1)], shown)  # the sign must be the one shown


def test_preregistration_entries_must_be_well_formed():
    early = support("rr", direction=LONG, segments=(EXPLORATION, DEVELOPMENT))
    bad = [
        PreregEntry("rr", DIRECTION_SPECIFIC, LONG, 1),  # no route named
        PreregEntry("rr", DIRECTION_SPECIFIC, LONG, 1, ROUTE_REGISTER),  # register says agnostic
        PreregEntry("rr", DIRECTION_SPECIFIC, ALL, 1, ROUTE_2),
        PreregEntry("rr", DIRECTION_AGNOSTIC, LONG, 1),
        PreregEntry("rr", "SOMETHING", ALL, 1),
        PreregEntry("rr", DIRECTION_AGNOSTIC, ALL, 0),
    ]
    for entry in bad:
        with pytest.raises(ProtocolError):
            validate_preregistration([entry], early)
    with pytest.raises(ProtocolError, match="twice"):
        validate_preregistration([pooled(), pooled(sign=-1)], early)
    with pytest.raises(ValueError, match="not a registered feature"):
        validate_preregistration([pooled("made_up_feature")], early)


def test_route_1_repeats_what_the_register_declared():
    register = with_spec("rr", direction_scope=DIRECTION_SPECIFIC, declared_direction=SHORT,
                         declared_sign=-1)
    declared = PreregEntry("rr", DIRECTION_SPECIFIC, SHORT, -1, ROUTE_REGISTER)
    validate_preregistration([declared], [], register=register)  # no route-2 evidence needed
    for entry in (
        replace(declared, direction=LONG),
        replace(declared, sign=1),
        replace(declared, route=ROUTE_2),
        PreregEntry("rr", DIRECTION_AGNOSTIC, ALL, -1),  # cannot be widened to pooled
    ):
        with pytest.raises(ProtocolError):
            validate_preregistration([entry], [], register=register)
    rows = support("rr", direction=SHORT, sign=-1)
    verdict = feature_verdict(declared, rows, confirmed=True, register=register)
    assert (verdict.label, verdict.qualifier) == (ROBUST, DIRECTION_SPECIFIC)


def test_a_relationship_outside_the_preregistration_gets_no_verdict(tmp_path):
    early = support("rr", segments=(EXPLORATION, DEVELOPMENT))
    write_preregistration(tmp_path, [pooled()], early)
    open_confirmation(tmp_path)
    # leg_bars for LONG looks perfect everywhere, but nobody pre-registered it
    everything = support("rr") + support("leg_bars", direction=LONG) + support("leg_bars")
    verdicts = confirmation_verdicts(tmp_path, everything)
    assert [(v.feature, v.direction, v.label) for v in verdicts] == [("rr", ALL, ROBUST)]
    assert not any(v.qualifier == DIRECTION_SPECIFIC for v in verdicts)


# --- 11. and 21. the confirmation guard and the freeze ------------------------------------------


def test_confirmation_cannot_open_without_a_preregistration(tmp_path):
    with pytest.raises(ProtocolError, match="without a preregistration"):
        open_confirmation(tmp_path)
    with pytest.raises(ProtocolError, match="has not been opened"):
        confirmed_entries(tmp_path)
    with pytest.raises(ProtocolError, match="no preregistration"):
        load_preregistration(tmp_path)
    assert not (tmp_path / CONFIRMATION_MARKER).exists()


def test_confirmation_opens_once(tmp_path):
    early = support("rr", segments=(EXPLORATION, DEVELOPMENT)) + support(
        "leg_bars", direction=SHORT, sign=-1, segments=(EXPLORATION, DEVELOPMENT))
    entries = [pooled(), route_2("leg_bars", SHORT, -1)]
    path = write_preregistration(tmp_path, entries, early)
    assert path.name == PREREGISTRATION_FILE and load_preregistration(tmp_path) == entries
    with pytest.raises(ProtocolError, match="has not been opened"):
        confirmed_entries(tmp_path)

    open_confirmation(tmp_path)
    assert confirmed_entries(tmp_path) == entries
    with pytest.raises(ProtocolError, match="already been opened"):
        open_confirmation(tmp_path)
    assert confirmed_entries(tmp_path) == entries  # reading it again stays possible


def test_the_preregistration_can_be_revised_only_before_confirmation(tmp_path):
    early = support("rr", segments=(EXPLORATION, DEVELOPMENT))
    write_preregistration(tmp_path, [pooled()], early)
    write_preregistration(tmp_path, [pooled(sign=-1)], early)  # still before confirmation
    assert load_preregistration(tmp_path) == [pooled(sign=-1)]
    open_confirmation(tmp_path)
    with pytest.raises(ProtocolError, match="frozen"):
        write_preregistration(tmp_path, [pooled()], early)
    # no new direction-specific hypothesis either, however good its early evidence
    shown = support("leg_bars", direction=LONG, segments=(EXPLORATION, DEVELOPMENT))
    with pytest.raises(ProtocolError, match="frozen"):
        write_preregistration(tmp_path, [pooled(sign=-1), route_2("leg_bars")], early + shown)
    assert confirmed_entries(tmp_path) == [pooled(sign=-1)]


@pytest.mark.parametrize(
    "change",
    [
        {"sign": -1},
        {"direction": LONG, "direction_scope": DIRECTION_SPECIFIC, "route": ROUTE_2},
        {"feature": "leg_bars"},
    ],
)
def test_scope_direction_and_sign_cannot_change_after_confirmation_opens(tmp_path, change):
    early = support("rr", segments=(EXPLORATION, DEVELOPMENT))
    path = write_preregistration(tmp_path, [pooled()], early)
    open_confirmation(tmp_path)
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["entries"][0].update(change)  # someone edits the file by hand
    path.write_text(json.dumps(stored, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ProtocolError, match="changed after confirmation"):
        confirmed_entries(tmp_path)
    with pytest.raises(ProtocolError, match="changed after confirmation"):
        confirmation_verdicts(tmp_path, support("rr") + support("leg_bars"))

    stored["entries"].append({"feature": "leg_bars", "direction_scope": DIRECTION_SPECIFIC,
                              "direction": LONG, "sign": 1, "route": ROUTE_2})
    path.write_text(json.dumps(stored, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ProtocolError, match="changed after confirmation"):
        confirmed_entries(tmp_path)


def test_confirmation_refuses_a_register_that_changed_after_preregistration(tmp_path):
    early = support("rr", segments=(EXPLORATION, DEVELOPMENT))
    write_preregistration(tmp_path, [pooled()], early)
    altered = with_spec("rr", eligible_timeframes=("15m", "1h"))
    with pytest.raises(ProtocolError, match="register changed"):
        open_confirmation(tmp_path, register=altered)
    open_confirmation(tmp_path)

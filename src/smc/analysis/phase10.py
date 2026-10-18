"""Phase 10 research protocol: the rules a feature is judged by, fixed before any outcome.

This module holds rules and small statistical tools. It loads no trade table, joins no outcome
to a feature and produces no result. Later stages pass their measurements through it.

Segments, by setup creation time (UTC)
    EXPLORATION    before 2023-01-01           look freely, form hypotheses
    DEVELOPMENT    2023-01-01 .. 2024-12-31    select features, control multiple testing
    CONFIRMATION   2025-01-01 .. 2026-10-03    one pre-registered pass
    FORWARD        after the 2026-10-03 freeze the only data never seen by the project

Where a feature is judged
    Only on its eligible timeframes (register). An ineligible timeframe, and 4h, never counts
    for or against it. A timeframe with fewer than 300 resolved trades is NOT_EVALUABLE and
    neither supports nor rejects.
    CROSS_TIMEFRAME      the declared relationship on at least two eligible timeframes
    TIMEFRAME_SPECIFIC   the declared relationship on every declared timeframe

Direction
    DIRECTION_AGNOSTIC   judged on LONG and SHORT pooled. LONG / SHORT agreement is reported as
                         CONSISTENT, MIXED or OPPOSED; OPPOSED blocks the agnostic reading.
    DIRECTION_SPECIFIC   judged within one declared direction only. A feature gets there in one
                         of two ways: declared in the register, or (route 2) exploration and
                         development each show the relationship in that direction with the same
                         sign, and it is written into the preregistration before confirmation.

Once confirmation is opened, no scope, direction or sign can change and no new hypothesis can be
added. A relationship that is not in the preregistration cannot receive a verdict.

Nothing here is a trading rule. A ROBUST verdict describes history; it is not a tradable edge.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from smc.datasets.register import (
    CROSS_TIMEFRAME,
    DIRECTION_AGNOSTIC,
    DIRECTION_SPECIFIC,
    LONG,
    REGISTER,
    SHORT,
    FeatureSpec,
    register_hash,
    spec_of,
)
from smc.timeutils import parse_date_bound, to_ms

ALL = "ALL"
DIRECTIONS = (ALL, LONG, SHORT)

EXPLORATION, DEVELOPMENT, CONFIRMATION, FORWARD = (
    "EXPLORATION", "DEVELOPMENT", "CONFIRMATION", "FORWARD",
)
SEGMENTS = (EXPLORATION, DEVELOPMENT, CONFIRMATION, FORWARD)

NOT_EVALUABLE, SUPPORTS, NO_SUPPORT, OPPOSES = "NOT_EVALUABLE", "SUPPORTS", "NO_SUPPORT", "OPPOSES"
PASS, FAIL = "PASS", "FAIL"
CONSISTENT, MIXED, OPPOSED = "CONSISTENT", "MIXED", "OPPOSED"
ROBUST, INTERESTING, NOT_SUPPORTED = "ROBUST", "INTERESTING", "NOT_SUPPORTED"
ROUTE_REGISTER, ROUTE_2 = "REGISTER", "ROUTE_2"

PREREGISTRATION_FILE = "preregistration.json"
CONFIRMATION_MARKER = "confirmation_opened.json"


@dataclass(frozen=True)
class Phase10Protocol:
    """The approved Phase 10 conventions. None of them is tuned."""

    development_start: str = "2023-01-01"
    confirmation_start: str = "2025-01-01"
    freeze_date: str = "2026-10-03"  # last day of the confirmation segment
    forward_start: str = "2026-10-04"
    development_fdr: float = 0.10  # Benjamini-Hochberg, development segment
    confirmation_alpha: float = 0.05  # Holm, confirmation segment
    min_resolved: int = 300
    min_quintile_spread_r: float = 0.10
    quantiles: int = 5
    bootstrap_level: float = 0.95
    bootstrap_resamples: int = 1000
    bootstrap_seed: int = 20250101
    cost_levels_bps: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0)  # round trip
    slippage_levels_bps: tuple[float, ...] = (1.0, 2.0)  # per side
    baseline_fill_rule: str = "THROUGH"
    sensitivity_fill_rule: str = "TOUCH"


PROTOCOL = Phase10Protocol()


class ProtocolError(ValueError):
    """A step that the Phase 10 protocol does not allow."""


# --- segments and clusters ----------------------------------------------------------------------


def segment_of(setup_time, protocol: Phase10Protocol = PROTOCOL) -> np.ndarray:
    """Segment of each setup, decided by its creation time alone."""
    stamps = to_ms(setup_time)
    bounds = [parse_date_bound(text) for text in (
        protocol.development_start, protocol.confirmation_start, protocol.forward_start)]
    return np.asarray(SEGMENTS, dtype=object)[np.searchsorted(bounds, stamps, side="right")]


def anchor_clusters(frame: pd.DataFrame) -> np.ndarray:
    """One cluster id per (timeframe, anchor). Rows of one anchor are never separated."""
    keys = frame["timeframe"].astype(str) + ":" + frame["anchor_id"].astype(str)
    return pd.factorize(keys)[0]


def check_anchor_integrity(frame: pd.DataFrame, time_column: str = "creation_time") -> None:
    """Raise unless every anchor has a single creation time, and so a single segment."""
    times = frame.groupby(["timeframe", "anchor_id"])[time_column].nunique()
    if (times > 1).any():
        raise ProtocolError("rows of one anchor have different creation times")


# --- quantiles from the exploration segment only ------------------------------------------------


def exploration_edges(values, segments, quantiles: int = PROTOCOL.quantiles) -> np.ndarray:
    """Inner quantile edges of a feature, computed on EXPLORATION rows only."""
    values = np.asarray(values, dtype="float64")
    use = (np.asarray(segments) == EXPLORATION) & ~np.isnan(values)
    if not use.any():
        raise ProtocolError("no exploration value to compute quantile edges from")
    return np.quantile(values[use], np.arange(1, quantiles) / quantiles)


def assign_quantile(values, edges: np.ndarray) -> np.ndarray:
    """Quantile index 0..len(edges) for each value, -1 where the value is empty."""
    values = np.asarray(values, dtype="float64")
    out = np.searchsorted(edges, values, side="right")
    return np.where(np.isnan(values), -1, out)


# --- small statistical tools --------------------------------------------------------------------


def spearman(x, y) -> float:
    """Spearman rank correlation of two samples, ignoring pairs with an empty value."""
    frame = pd.DataFrame({"x": np.asarray(x, dtype="float64"),
                          "y": np.asarray(y, dtype="float64")}).dropna()
    if len(frame) < 3 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return float("nan")
    return float(np.corrcoef(frame["x"].rank().to_numpy(), frame["y"].rank().to_numpy())[0, 1])


def quantile_spread(values, target, edges: np.ndarray) -> float:
    """Mean target in the top quantile minus mean target in the bottom quantile."""
    group = assign_quantile(values, edges)
    target = np.asarray(target, dtype="float64")
    top, bottom = target[group == len(edges)], target[group == 0]
    if not len(top) or not len(bottom):
        return float("nan")
    return float(np.nanmean(top) - np.nanmean(bottom))


class OutcomeShuffler:
    """Breaks the link between features and outcomes while keeping the dependence structure.

    Whole anchors swap their outcome blocks, and only with anchors of the same stratum and the
    same number of rows. Every stratum keeps exactly the outcomes it had.
    """

    def __init__(self, clusters, strata) -> None:
        frame = pd.DataFrame({"cluster": np.asarray(clusters), "stratum": np.asarray(strata)})
        frame["row"] = np.arange(len(frame))
        frame["size"] = frame.groupby("cluster")["row"].transform("size")
        frame = frame.sort_values(["stratum", "size", "cluster", "row"], kind="stable")
        # one 2-D block of row numbers per (stratum, anchor size): a line per anchor
        self._blocks = [
            part["row"].to_numpy().reshape(-1, int(size))
            for (_, size), part in frame.groupby(["stratum", "size"], sort=True)
        ]

    def shuffle(self, target, rng: np.random.Generator) -> np.ndarray:
        target = np.asarray(target, dtype="float64")
        out = target.copy()
        for block in self._blocks:
            out[block] = target[block[rng.permutation(len(block))]]
        return out


def shuffle_outcomes(target, clusters, strata, rng: np.random.Generator) -> np.ndarray:
    """Outcomes reassigned between anchors of the same stratum and size (see OutcomeShuffler)."""
    return OutcomeShuffler(clusters, strata).shuffle(target, rng)


def permutation_pvalue(values, target, clusters, strata, *, resamples: int, seed: int) -> float:
    """Two-sided p-value of the Spearman correlation under anchor-level outcome shuffles."""
    values = np.asarray(values, dtype="float64")
    target = np.asarray(target, dtype="float64")
    observed = abs(spearman(values, target))
    if np.isnan(observed):
        return float("nan")
    shuffler = OutcomeShuffler(clusters, strata)
    rng = np.random.default_rng(seed)
    hits = sum(
        abs(spearman(values, shuffler.shuffle(target, rng))) >= observed
        for _ in range(resamples)
    )
    return (hits + 1) / (resamples + 1)


def benjamini_hochberg(pvalues: Sequence[float], rate: float) -> np.ndarray:
    """True where a test passes the Benjamini-Hochberg false-discovery control at `rate`.

    An empty (NaN) p-value never passes but still counts as a test in the family.
    """
    values = np.asarray(pvalues, dtype="float64")
    filled = np.where(np.isnan(values), 1.0, values)
    order = np.argsort(filled, kind="stable")
    passing = filled[order] <= rate * np.arange(1, len(values) + 1) / max(len(values), 1)
    out = np.zeros(len(values), dtype=bool)
    if passing.any():
        out[order[: int(np.nonzero(passing)[0].max()) + 1]] = True
    return out & ~np.isnan(values)


def holm(pvalues: Sequence[float], alpha: float) -> np.ndarray:
    """True where a test passes the Holm step-down correction at `alpha`."""
    values = np.asarray(pvalues, dtype="float64")
    filled = np.where(np.isnan(values), 1.0, values)
    order = np.argsort(filled, kind="stable")
    out = np.zeros(len(values), dtype=bool)
    for rank, index in enumerate(order):
        if filled[index] > alpha / (len(values) - rank):
            break
        out[index] = True
    return out & ~np.isnan(values)


# --- the multiple-testing family ----------------------------------------------------------------


def development_family(register: Sequence[FeatureSpec] = REGISTER) -> list[tuple[str, str, str]]:
    """Every (feature, timeframe, direction) test of the development family, and nothing else.

    A direction-agnostic feature is measured pooled, LONG and SHORT on each eligible timeframe.
    A feature declared direction-specific is measured in its declared direction only.
    """
    family = []
    for spec in register:
        directions = (
            (spec.declared_direction,) if spec.direction_scope == DIRECTION_SPECIFIC
            else DIRECTIONS
        )
        family += [
            (spec.name, timeframe, direction)
            for timeframe in spec.eligible_timeframes
            for direction in directions
        ]
    return family



# --- evidence and verdicts ----------------------------------------------------------------------


@dataclass(frozen=True)
class Evidence:
    """What one test showed in one segment. Produced by later stages, judged here.

    significant: the test met that segment's statistical criterion.
    checks_passed: it also met the other criteria of its stage (gross R, costs, stability ...).
    """

    feature: str
    timeframe: str
    direction: str  # ALL, LONG or SHORT
    segment: str
    resolved: int
    sign: int  # +1, -1, or 0 when no direction can be stated
    significant: bool
    checks_passed: bool = True


@dataclass(frozen=True)
class PreregEntry:
    """One relationship carried into confirmation, fixed before confirmation is opened."""

    feature: str
    direction_scope: str
    direction: str  # ALL for a direction-agnostic entry, LONG or SHORT otherwise
    sign: int  # +1 or -1
    route: str = ""  # for a direction-specific entry: REGISTER or ROUTE_2


@dataclass(frozen=True)
class Verdict:
    feature: str
    label: str  # ROBUST, INTERESTING, NOT_SUPPORTED or NOT_EVALUABLE
    qualifier: str  # DIRECTION_SPECIFIC or ""
    direction: str
    timeframes_evaluated: tuple[str, ...]
    timeframes_confirmed: tuple[str, ...]
    direction_consistency: str  # CONSISTENT, MIXED, OPPOSED, NOT_EVALUABLE, or "" if not applicable
    reason: str


def evidence_status(evidence: Evidence | None, sign: int,
                    protocol: Phase10Protocol = PROTOCOL, *, sign_only: bool = False) -> str:
    """How one piece of evidence stands against a declared sign.

    sign_only: the segment only has to agree in sign (exploration, when judging INTERESTING).
    """
    if evidence is None or evidence.resolved < protocol.min_resolved:
        return NOT_EVALUABLE
    if sign_only:
        return SUPPORTS if evidence.sign == sign else NO_SUPPORT
    if evidence.significant and evidence.sign == -sign:
        return OPPOSES
    if evidence.significant and evidence.checks_passed and evidence.sign == sign:
        return SUPPORTS
    return NO_SUPPORT


def _combine(statuses: Iterable[str]) -> str:
    """A relationship holds on a timeframe only if every required segment supports it."""
    statuses = list(statuses)
    if all(status == SUPPORTS for status in statuses):
        return SUPPORTS
    if any(status in (NO_SUPPORT, OPPOSES) for status in statuses):
        return NO_SUPPORT
    return NOT_EVALUABLE


def timeframe_outcome(spec: FeatureSpec, statuses: dict[str, str]) -> str:
    """PASS, FAIL or NOT_EVALUABLE for a feature, from per-timeframe statuses.

    Statuses of ineligible timeframes are ignored entirely.
    """
    eligible = [statuses.get(name, NOT_EVALUABLE) for name in spec.eligible_timeframes]
    supporting = eligible.count(SUPPORTS)
    unknown = eligible.count(NOT_EVALUABLE)
    if spec.timeframe_scope == CROSS_TIMEFRAME:
        if supporting >= 2:
            return PASS
        return NOT_EVALUABLE if supporting + unknown >= 2 else FAIL
    if supporting == len(eligible):
        return PASS
    return NOT_EVALUABLE if supporting + unknown == len(eligible) else FAIL


def direction_consistency(long: Evidence | None, short: Evidence | None,
                          protocol: Phase10Protocol = PROTOCOL) -> str:
    """Agreement of the LONG-only and SHORT-only results of a direction-agnostic feature."""
    if any(side is None or side.resolved < protocol.min_resolved for side in (long, short)):
        return NOT_EVALUABLE
    if long.significant and short.significant:
        return CONSISTENT if long.sign == short.sign else OPPOSED
    return MIXED


class _Lookup:
    def __init__(self, evidence: Iterable[Evidence]) -> None:
        self._rows = {(e.feature, e.timeframe, e.direction, e.segment): e for e in evidence}

    def get(self, feature: str, timeframe: str, direction: str, segment: str) -> Evidence | None:
        return self._rows.get((feature, timeframe, direction, segment))


def _stage_statuses(spec, entry, lookup: _Lookup, segments, protocol, *,
                    sign_only: tuple[str, ...] = ()) -> dict[str, str]:
    return {
        timeframe: _combine(
            evidence_status(lookup.get(spec.name, timeframe, entry.direction, segment),
                            entry.sign, protocol, sign_only=segment in sign_only)
            for segment in segments
        )
        for timeframe in spec.eligible_timeframes
    }


def _overall_consistency(spec, lookup: _Lookup, segment: str, protocol) -> str:
    found = [
        direction_consistency(lookup.get(spec.name, timeframe, LONG, segment),
                              lookup.get(spec.name, timeframe, SHORT, segment), protocol)
        for timeframe in spec.eligible_timeframes
    ]
    known = [value for value in found if value != NOT_EVALUABLE]
    if OPPOSED in known:
        return OPPOSED
    if not known:
        return NOT_EVALUABLE
    return CONSISTENT if all(value == CONSISTENT for value in known) else MIXED


def feature_verdict(
    entry: PreregEntry,
    evidence: Iterable[Evidence],
    *,
    confirmed: bool,
    register: Sequence[FeatureSpec] = REGISTER,
    protocol: Phase10Protocol = PROTOCOL,
) -> Verdict:
    """Verdict for one pre-registered relationship.

    confirmed=False judges INTERESTING from exploration and development. confirmed=True also
    requires the confirmation segment and can return ROBUST. Only evidence of the entry's own
    direction on the feature's eligible timeframes is read.
    """
    spec = spec_of(entry.feature, tuple(register))
    lookup = _Lookup(evidence)
    specific = entry.direction_scope == DIRECTION_SPECIFIC
    qualifier = DIRECTION_SPECIFIC if specific else ""

    # exploration has to agree in sign; development has to pass its statistical criterion
    early = _stage_statuses(spec, entry, lookup, (EXPLORATION, DEVELOPMENT), protocol,
                            sign_only=(EXPLORATION,))
    statuses, top = early, INTERESTING
    if confirmed:
        late = _stage_statuses(spec, entry, lookup, (CONFIRMATION,), protocol)
        statuses = {name: _combine((early[name], late[name])) for name in early}
        top = ROBUST
    evaluated = tuple(name for name, status in statuses.items() if status != NOT_EVALUABLE)
    supporting = tuple(name for name, status in statuses.items() if status == SUPPORTS)
    outcome = timeframe_outcome(spec, statuses)

    consistency = ""
    if not specific:
        segment = CONFIRMATION if confirmed else DEVELOPMENT
        consistency = _overall_consistency(spec, lookup, segment, protocol)

    def verdict(label: str, reason: str) -> Verdict:
        return Verdict(entry.feature, label, qualifier, entry.direction, evaluated, supporting,
                       consistency, reason)

    if outcome == NOT_EVALUABLE:
        return verdict(NOT_EVALUABLE, "too few resolved trades on the eligible timeframes")
    if outcome == FAIL:
        return verdict(NOT_SUPPORTED, "the declared relationship is not shown on the required "
                                      "eligible timeframes")
    if consistency == OPPOSED:
        return verdict(NOT_SUPPORTED, "LONG and SHORT show significant opposite relationships")
    return verdict(top, "")


# --- preregistration and the confirmation guard -------------------------------------------------


def validate_preregistration(
    entries: Sequence[PreregEntry],
    evidence: Iterable[Evidence],
    *,
    register: Sequence[FeatureSpec] = REGISTER,
    protocol: Phase10Protocol = PROTOCOL,
) -> None:
    """Raise ProtocolError unless every entry is one the protocol allows to be carried.

    A direction-specific entry must either repeat what the register declared, or (route 2) be
    shown in exploration and in development, each on its own, in the entry's direction and sign
    on the timeframes its scope requires.
    """
    lookup = _Lookup(evidence)
    seen = set()
    for entry in entries:
        spec = spec_of(entry.feature, tuple(register))
        where = f"preregistration of {entry.feature!r}"
        if (entry.feature, entry.direction) in seen:
            raise ProtocolError(f"{where}: listed twice for {entry.direction}")
        seen.add((entry.feature, entry.direction))
        if entry.sign not in (1, -1):
            raise ProtocolError(f"{where}: the sign must be +1 or -1")

        if entry.direction_scope == DIRECTION_AGNOSTIC:
            if entry.direction != ALL or spec.direction_scope != DIRECTION_AGNOSTIC:
                raise ProtocolError(f"{where}: a direction-agnostic entry is pooled and needs a "
                                    "direction-agnostic feature")
            continue
        if entry.direction_scope != DIRECTION_SPECIFIC or entry.direction not in (LONG, SHORT):
            raise ProtocolError(f"{where}: unknown direction scope or direction")

        if spec.direction_scope == DIRECTION_SPECIFIC:
            declared = (spec.declared_direction, spec.declared_sign)
            if entry.route != ROUTE_REGISTER or (entry.direction, entry.sign) != declared:
                raise ProtocolError(f"{where}: must repeat the direction and sign declared in "
                                    "the register")
            continue
        if entry.route != ROUTE_2:
            raise ProtocolError(f"{where}: a direction-specific entry of a direction-agnostic "
                                "feature must come through route 2")
        shown = [
            timeframe_outcome(spec, _stage_statuses(spec, entry, lookup, (segment,), protocol))
            for segment in (EXPLORATION, DEVELOPMENT)
        ]
        if shown != [PASS, PASS]:
            raise ProtocolError(f"{where}: route 2 needs exploration and development to each "
                                f"show the relationship for {entry.direction}")


def _prereg_payload(entries: Sequence[PreregEntry], register) -> dict:
    return {
        "register_sha256": register_hash(tuple(register)),
        "entries": [asdict(entry) for entry in entries],
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_preregistration(
    directory: Path,
    entries: Sequence[PreregEntry],
    evidence: Iterable[Evidence],
    *,
    register: Sequence[FeatureSpec] = REGISTER,
    protocol: Phase10Protocol = PROTOCOL,
) -> Path:
    """Validate and store the preregistration. Refused once confirmation has been opened."""
    directory = Path(directory)
    if (directory / CONFIRMATION_MARKER).exists():
        raise ProtocolError("confirmation has been opened: the preregistration is frozen")
    validate_preregistration(entries, evidence, register=register, protocol=protocol)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / PREREGISTRATION_FILE
    text = json.dumps(_prereg_payload(entries, register), indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def load_preregistration(directory: Path) -> list[PreregEntry]:
    path = Path(directory) / PREREGISTRATION_FILE
    if not path.exists():
        raise ProtocolError("there is no preregistration")
    return [PreregEntry(**row) for row in json.loads(path.read_text(encoding="utf-8"))["entries"]]


def open_confirmation(directory: Path, *, register: Sequence[FeatureSpec] = REGISTER) -> None:
    """Record that the confirmation segment is being opened. Possible exactly once.

    Refused without a preregistration, and refused if the register changed after the
    preregistration was written.
    """
    directory = Path(directory)
    path = directory / PREREGISTRATION_FILE
    if not path.exists():
        raise ProtocolError("confirmation cannot be opened without a preregistration")
    if (directory / CONFIRMATION_MARKER).exists():
        raise ProtocolError("confirmation has already been opened")
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored["register_sha256"] != register_hash(tuple(register)):
        raise ProtocolError("the feature register changed after the preregistration")
    marker = {"preregistration_sha256": _sha256(path),
              "register_sha256": stored["register_sha256"]}
    (directory / CONFIRMATION_MARKER).write_text(
        json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def confirmed_entries(directory: Path) -> list[PreregEntry]:
    """The frozen preregistration, for use after confirmation was opened.

    Raises if confirmation was never opened, or if the preregistration differs in any way from
    the one confirmation was opened with.
    """
    directory = Path(directory)
    marker_path = directory / CONFIRMATION_MARKER
    if not marker_path.exists():
        raise ProtocolError("confirmation has not been opened")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if _sha256(directory / PREREGISTRATION_FILE) != marker["preregistration_sha256"]:
        raise ProtocolError("the preregistration changed after confirmation was opened")
    return load_preregistration(directory)


def confirmation_verdicts(
    directory: Path,
    evidence: Iterable[Evidence],
    *,
    register: Sequence[FeatureSpec] = REGISTER,
    protocol: Phase10Protocol = PROTOCOL,
) -> list[Verdict]:
    """Verdicts for the frozen preregistration, and for nothing that is not in it."""
    evidence = list(evidence)
    return [
        feature_verdict(entry, evidence, confirmed=True, register=register, protocol=protocol)
        for entry in confirmed_entries(directory)
    ]

"""Post-selection calibration, bound to fitted policy, endpoint and cohort."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256

from .._checks import is_exact
from .curves import identity, utc
from .fit import pava
from .logic import Decision, Path


@dataclass(frozen=True)
class CalibrationPolicy:
    """Declare and pin the retrieval, selection, and score-feature revisions."""

    retriever: str = "direct-v1"
    selection: str = "supplied-proposal-v1"
    feature: str = "score-or-midpoint-v1"

    def __post_init__(self) -> None:
        for name in (self.retriever, self.selection, self.feature):
            identity(name)


DIRECT = CalibrationPolicy()


def fingerprint(identifier: str) -> str:
    return sha256(identity(identifier).encode("utf-8")).hexdigest()


def _hops(proposal: Decision | Path) -> tuple[Decision, ...]:
    if isinstance(proposal, Decision):
        return (proposal,)
    if isinstance(proposal, Path) and proposal.hops:
        return proposal.hops
    raise ValueError("Expected a scored fact or nonempty path")


def _clocks(proposal: Decision | Path, k: datetime, fitted: datetime, model_id: str | None) -> None:
    if not model_id or any(
        d.query.known_as_of != utc(k) or utc(d.fitted_at) != utc(fitted) or d.model_id != model_id
        for d in _hops(proposal)
    ):
        raise ValueError("Scored proposal model or clocks do not match the development protocol")


def feature(proposal: Decision | Path) -> float:
    if isinstance(proposal, Decision):
        return proposal.score
    if isinstance(proposal, Path):
        return (proposal.lower + proposal.upper) / 2
    raise TypeError("Expected a scored fact or path")


@dataclass(frozen=True)
class Outcome:
    case: str
    split: str
    known_as_of: datetime
    label_available: datetime
    proposal: Decision | Path
    correct: bool
    group: str | None = None
    policy: CalibrationPolicy = DIRECT


@dataclass(frozen=True)
class Calibrator:
    fitted_at: datetime
    freeze: datetime
    target: str
    blocks: tuple[tuple[float, float], ...]
    model_id: str
    policy: CalibrationPolicy
    cases: frozenset[str]
    groups: frozenset[str]

    def _value(
        self, proposal: Decision | Path, known_as_of: datetime, policy: CalibrationPolicy
    ) -> float | None:
        if policy != self.policy:
            raise ValueError("Retrieval, selection or feature policy mismatch")
        if (self.target == "fact") != isinstance(proposal, Decision):
            raise ValueError("Wrong calibration target")
        _clocks(proposal, known_as_of, self.fitted_at, self.model_id)
        if not proposal.usable:
            return None
        i = bisect_right(self.blocks, (feature(proposal), 2.0)) - 1
        return self.blocks[max(i, 0)][1]

    def predict(
        self,
        proposal: Decision | Path,
        known_as_of: datetime,
        *,
        policy: CalibrationPolicy = DIRECT,
    ) -> float | None:
        """Require a later cutoff. For held-out reporting call evaluate."""
        if utc(known_as_of) <= self.freeze:
            raise ValueError("Prediction requires a strictly later cutoff")
        return self._value(proposal, known_as_of, policy)

    def evaluate(
        self,
        proposal: Decision | Path,
        known_as_of: datetime,
        *,
        case: str,
        group: str,
        policy: CalibrationPolicy = DIRECT,
    ) -> float | None:
        """Require a strictly later query and disjoint case and connected group."""
        if fingerprint(case) in self.cases or fingerprint(group) in self.groups:
            raise ValueError("Case or group was used for calibration")
        return self.predict(proposal, known_as_of, policy=policy)

    def serve(
        self,
        proposal: Decision | Path,
        known_as_of: datetime,
        *,
        policy: CalibrationPolicy = DIRECT,
    ) -> float | None:
        """Inclusive online snapshot. Never use this path for evaluation."""
        if utc(known_as_of) < self.freeze:
            raise ValueError("Calibrator fitted after cutoff")
        return self._value(proposal, known_as_of, policy)


def _exclusion_ids(values: Iterable[str]) -> set[str]:
    """Validate complete IDs before reading any calibration outcomes."""
    if isinstance(values, str | bytes | bytearray):
        raise ValueError("Expected a collection of exclusion IDs")
    try:
        items = iter(values)
    except TypeError as exc:
        raise ValueError("Expected a collection of exclusion IDs") from exc
    return {identity(item) for item in items}


def calibrate(
    outcomes: Iterable[Outcome],
    *,
    target: str,
    fitted_at: datetime,
    freeze: datetime,
    excluded_cases: Iterable[str] = (),
    excluded_groups: Iterable[str] = (),
    model_id: str | None = None,
    policy: CalibrationPolicy = DIRECT,
) -> Calibrator:
    """Fit the endpoint on distinct proposals observed after the model freeze."""
    freeze, fitted_at = utc(freeze), utc(fitted_at)
    if target not in ("fact", "joint") or not isinstance(policy, CalibrationPolicy):
        raise ValueError("Require fact or joint and an explicit policy")
    data = []
    seen: set[str] = set()
    groups: set[str] = set()
    disallowed, held_out = _exclusion_ids(excluded_cases), _exclusion_ids(excluded_groups)
    for o in outcomes:
        if o.split != "dev_cal" or identity(o.case) in seen or o.case in disallowed:
            raise ValueError("Duplicate or disallowed calibration case")
        group = o.case if o.group is None else identity(o.group)
        if group in held_out or o.policy != policy:
            raise ValueError("Held-out group or calibration policy mismatch")
        seen.add(o.case)
        groups.add(group)
        if not fitted_at < utc(o.known_as_of) <= utc(o.label_available) <= freeze:
            raise ValueError("Require strictly later, fully observed calibration fold")
        if not is_exact(o.correct, bool) or not o.proposal.usable:
            raise ValueError("Require a labeled eligible proposal before abstention")
        if (target == "fact") != isinstance(o.proposal, Decision):
            raise ValueError("Wrong outcome type")
        if model_id is None:
            model_id = _hops(o.proposal)[0].model_id
        _clocks(o.proposal, o.known_as_of, fitted_at, model_id)
        data.append((feature(o.proposal), int(o.correct), 1.0))
    if not model_id:
        raise ValueError("No identified model in calibration outcomes")
    return Calibrator(
        fitted_at,
        freeze,
        target,
        pava(data),
        model_id,
        policy,
        frozenset(map(fingerprint, seen)),
        frozenset(map(fingerprint, groups)),
    )

"""Visibility, explicit version evidence, posterior survival and typed path checks."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from math import fsum

from .._checks import is_exact
from .curves import NoSupport, days, identity, number, utc
from .fit import Model


@dataclass(frozen=True)
class Stamp:
    source: str
    reference: str
    observed: datetime
    published: datetime
    available: datetime

    def __post_init__(self) -> None:
        identity(self.source)
        identity(self.reference)
        for attr in ("observed", "published", "available"):
            object.__setattr__(self, attr, utc(getattr(self, attr)))
        if not self.observed <= self.published <= self.available:
            raise ValueError("Expected observation <= publication <= availability")

    def visible(self, cutoff: datetime) -> bool:
        return max(self.observed, self.published, self.available) <= utc(cutoff)


@dataclass(frozen=True)
class Version:
    """An explicit continuous spell attested from effective_from through observation."""

    version_id: str
    subject: str
    predicate: str
    value: str
    kind: str
    effective_from: datetime
    evidence: Stamp
    quality: float = 1.0
    invariant: bool = False
    value_kind: str = "entity"

    def __post_init__(self) -> None:
        for item in (
            self.version_id,
            self.subject,
            self.predicate,
            self.value,
            self.kind,
        ):
            identity(item)
        object.__setattr__(self, "effective_from", utc(self.effective_from))
        if self.effective_from > self.evidence.observed:
            raise ValueError("Need an in-force observation, not a pending version")
        number(self.quality, upper=1)
        if self.value_kind not in ("entity", "literal"):
            raise ValueError("Expected entity or literal")
        if not is_exact(self.invariant, bool):
            raise ValueError("Expected boolean invariant")


@dataclass(frozen=True)
class Notice:
    """Adjudicated evidence, explicitly linked to one spell. No text inference."""

    version_id: str
    kind: str
    effective: datetime | None
    evidence: Stamp

    def __post_init__(self) -> None:
        identity(self.version_id)
        if self.kind not in ("alive", "absent", "ends", "withdrawn"):
            raise ValueError("Unknown notice")
        if self.kind == "withdrawn":
            if self.effective is not None:
                raise ValueError("Withdrawal invalidates the whole assertion")
        else:
            effective = utc(self.effective)
            object.__setattr__(self, "effective", effective)
            if self.kind != "ends" and effective > self.evidence.observed:
                raise ValueError("Future rechecks are not observations")


@dataclass(frozen=True)
class Query:
    target: datetime
    known_as_of: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "target", utc(self.target))
        object.__setattr__(self, "known_as_of", utc(self.known_as_of))
        if self.target > self.known_as_of:
            raise ValueError("Forecasts require their own protocol")


@dataclass(frozen=True)
class Decision:
    query: Query
    fitted_at: datetime
    quality: float
    admissible: bool
    score: float
    reason: str
    model_id: str | None = None

    @property
    def usable(self) -> bool:
        return self.admissible and self.score > 0


def _visible(version: Version, notices: Iterable[Notice], k: datetime) -> dict[str, set[datetime]]:
    by_kind: dict[str, set[datetime]] = {
        name: set() for name in ("alive", "absent", "ends", "withdrawn")
    }
    for n in notices:
        if n.evidence.visible(k) and n.version_id == version.version_id:
            # A withdrawal has no valid-time endpoint. Only its presence matters.
            by_kind[n.kind].add(n.effective if n.effective is not None else n.evidence.available)
    return by_kind


def score(version: Version, notices: Iterable[Notice], query: Query, model: Model) -> Decision:
    """Score one proposed version, filtering all notices before using their content."""
    t, k = query.target, query.known_as_of
    if k < utc(model.freeze):
        raise ValueError("Model was fitted after the knowledge cutoff")

    def outcome(ok: bool, raw: float, reason: str) -> Decision:
        return Decision(
            query,
            model.freeze,
            version.quality if ok else 0.0,
            ok,
            raw,
            reason,
            model.model_id,
        )

    ev = version.evidence
    if not ev.visible(k):
        return outcome(False, 0.0, "unavailable")
    if t < version.effective_from:
        return outcome(False, 0.0, "not_started")
    by_kind = _visible(version, notices, k)
    if by_kind["withdrawn"]:
        return outcome(False, 0.0, "withdrawn")
    alive = max({ev.observed} | by_kind["alive"])
    absent = min(by_kind["absent"], default=None)
    exact = min(by_kind["ends"], default=None)
    if (exact is not None and t >= exact) or (absent is not None and t >= absent):
        return outcome(False, 0.0, "retired")
    if (
        len(by_kind["ends"]) > 1
        or any(a < version.effective_from for a in by_kind["alive"])
        or (exact is not None and exact <= alive)
        or (absent is not None and (absent <= alive or (exact is not None and exact > absent)))
    ):
        return outcome(False, 0.0, "inconsistent")
    curve = model.choose(version.kind, ev.source, k)
    if exact is not None or t <= alive:
        return outcome(True, version.quality, "attested")
    if version.invariant and absent is None:
        return outcome(True, version.quality, "invariant")
    if version.invariant:
        return outcome(True, 0.0, "unsupported_invariance")
    try:
        conditional = curve.conditional(
            days(t, ev.observed, exact=True),
            days(alive, ev.observed, exact=True),
            None if absent is None else days(absent, ev.observed, exact=True),
        )
    except NoSupport:
        return outcome(True, 0.0, "unsupported_interval")
    return outcome(
        True,
        version.quality * conditional,
        "interval" if absent is not None else "open",
    )


@dataclass(frozen=True)
class Path:
    admissible: bool
    lower: float
    upper: float
    reason: str
    hops: tuple[Decision, ...]
    distinct: tuple[Decision, ...] = ()

    @property
    def usable(self) -> bool:
        return self.admissible and self.upper > 0


def path(
    versions: Iterable[Version],
    targets: Iterable[datetime],
    known_as_of: datetime,
    notices: Iterable[Notice],
    model: Model,
    *,
    functional: Iterable[str],
) -> Path:
    """Score a supplied forward chain. Each hop has its own explicit target."""
    versions, targets, notices = tuple(versions), tuple(targets), tuple(notices)
    if not versions or len(versions) != len(targets):
        raise ValueError("Need one target per hop")
    if isinstance(functional, str):
        raise ValueError("Supply a collection of functional predicates")
    functional = frozenset(functional)
    seen: dict[str, Version] = {}
    bindings: dict[
        tuple[str, str], list[tuple[datetime, datetime, datetime | None, tuple[str, str]]]
    ] = {}
    hops: list[Decision] = []
    for i, (v, t) in enumerate(zip(versions, targets)):
        q = Query(t, known_as_of)
        d = score(v, notices, q, model)
        hops.append(d)
        if not d.admissible:
            return Path(False, 0.0, 0.0, d.reason, tuple(hops))
        if v.version_id in seen and seen[v.version_id] != v:
            raise ValueError("Version identifier collision")
        seen[v.version_id] = v
        if i and (versions[i - 1].value_kind != "entity" or versions[i - 1].value != v.subject):
            return Path(False, 0.0, 0.0, "broken_join", tuple(hops))
        if v.predicate in functional:
            # Two different answers cannot force overlapping continuous spells,
            # even for different hop targets. The later start witnesses overlap.
            evidence = _visible(v, notices, q.known_as_of)
            must_last = max({q.target, v.evidence.observed} | evidence["alive"])
            end = min(evidence["ends"], default=None)
            span = (v.effective_from, must_last, end, (v.value_kind, v.value))
            group = bindings.setdefault((v.subject, v.predicate), [])
            for other in group:
                first, second = sorted((other, span), key=lambda pair: pair[0])
                overlaps = second[0] <= first[1] if first[2] is None else second[0] < first[2]
                if overlaps and first[3] != second[3]:
                    return Path(False, 0.0, 0.0, "conflict", tuple(hops))
            group.append(span)
    # A non-recurrent spell surviving to its latest target implies earlier ones.
    unique: dict[str, Decision] = {}
    for v, d in zip(versions, hops):
        if v.version_id not in unique or d.query.target > unique[v.version_id].query.target:
            unique[v.version_id] = d
    high = min(d.score for d in unique.values())
    low = max(0.0, fsum([1 - len(unique), *(d.score for d in unique.values())]))
    return Path(
        True,
        min(low, high),
        high,
        "possible" if high else "zero",
        tuple(hops),
        tuple(unique.values()),
    )

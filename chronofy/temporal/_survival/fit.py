"""Development-only likelihood fitting, conditional on being observed alive at origin."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from math import inf

import numpy as np

from .._checks import is_exact
from .curves import Curve, Mixture, Steps, days, dictionary, identity, log_mass, number, utc


@dataclass(frozen=True)
class Followup:
    episode: str
    entity: str
    kind: str
    source: str
    reference: str
    origin: datetime
    last_alive: datetime
    lost_by: datetime | None
    label_available: datetime
    split: str

    def __post_init__(self) -> None:
        for x in (self.episode, self.entity, self.kind, self.source, self.reference):
            identity(x)
        if identity(self.split) != "dev_fit":
            raise ValueError("Only dev_fit is allowed")
        for key in ("origin", "last_alive", "lost_by", "label_available"):
            val = getattr(self, key)
            if key != "lost_by" or val is not None:
                object.__setattr__(self, key, utc(val))
        if not self.origin <= self.last_alive <= self.label_available:
            raise ValueError("Invalid observations")
        if self.lost_by is not None and not self.last_alive < self.lost_by <= self.label_available:
            raise ValueError("Require a verified interval by label availability")
        if self.lost_by is None and self.last_alive == self.origin:
            raise ValueError("No follow-up information")

    def bounds(self) -> tuple[float, float | None]:
        return (
            days(self.last_alive, self.origin, exact=True),
            None if self.lost_by is None else days(self.lost_by, self.origin, exact=True),
        )


@dataclass(frozen=True)
class Development:
    episodes: tuple[Followup, ...]
    freeze: datetime
    excluded_entities: frozenset[str] = frozenset()
    excluded_sources: frozenset[str] = frozenset()
    excluded_kinds: frozenset[str] = frozenset()
    excluded_episodes: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "freeze", utc(self.freeze))
        for key in ("excluded_entities", "excluded_sources", "excluded_kinds", "excluded_episodes"):
            values = getattr(self, key)
            if isinstance(values, str):
                raise ValueError("Expected a collection of exclusions")
            object.__setattr__(self, key, frozenset(identity(x) for x in values))
        episodes = tuple(self.episodes)
        if any(type(r) is not Followup for r in episodes):
            raise ValueError("Expected immutable follow-up records")
        rows = tuple(sorted(episodes, key=lambda r: r.episode))
        object.__setattr__(self, "episodes", rows)
        if not rows or len({r.episode for r in rows}) != len(rows):
            raise ValueError("Supply exactly one record per development episode")
        for r in rows:
            if r.label_available > self.freeze:
                raise ValueError("Late development outcome")
            if (
                r.entity in self.excluded_entities
                or r.source in self.excluded_sources
                or r.kind in self.excluded_kinds
                or r.episode in self.excluded_episodes
            ):
                raise ValueError("Held-out observation in development")


@dataclass(frozen=True, slots=True)
class Estimate:
    curve: Mixture
    n: int
    iterations: int = 0
    gap: float = 0.0

    def __post_init__(self) -> None:
        if type(self.curve) is not Mixture:
            raise ValueError("Expected a frozen mixture")
        if any(not is_exact(x, int) or x < 0 for x in (self.n, self.iterations)):
            raise ValueError("Expected nonnegative integer counts")
        object.__setattr__(self, "gap", number(self.gap))


def _freeze_table(
    rows: object, *, local: bool
) -> tuple[tuple[str | tuple[str, str], Estimate], ...]:
    """Detach all table and key containers before assigning policy identity."""

    def pair(row: object) -> tuple[object, object]:
        if (not is_exact(row, tuple) and not is_exact(row, list)) or len(row) != 2:
            raise ValueError("Expected a pair")
        return row[0], row[1]

    if not is_exact(rows, tuple) and not is_exact(rows, list):
        raise ValueError("Expected a sequence of estimates")
    table: dict[str | tuple[str, str], Estimate] = {}
    key: str | tuple[str, str]
    for row in rows:
        raw, estimate = pair(row)
        if local:
            kind, source = pair(raw)
            key = (identity(kind), identity(source))
        else:
            key = identity(raw)
        if key in table or type(estimate) is not Estimate:
            raise ValueError("Duplicate key or invalid estimate")
        table[key] = estimate
    return tuple(sorted(table.items()))


@dataclass(frozen=True, slots=True)
class Model:
    freeze: datetime
    pooled: Estimate
    typed: tuple[tuple[str, Estimate], ...] = ()
    local: tuple[tuple[tuple[str, str], Estimate], ...] = ()

    model_id: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.pooled) is not Estimate:
            raise ValueError("Expected a frozen pooled estimate")
        if type(self.freeze) is not datetime:
            raise ValueError("Expected an immutable datetime")
        object.__setattr__(self, "freeze", utc(self.freeze))
        object.__setattr__(self, "typed", _freeze_table(self.typed, local=False))
        object.__setattr__(self, "local", _freeze_table(self.local, local=True))
        # Include the two reserved v1 flags in the calibration fingerprint.
        payload = (
            self.freeze,
            self.pooled,
            self.typed,
            self.local,
            False,
            False,
        )
        object.__setattr__(self, "model_id", sha256(repr(payload).encode("utf-8")).hexdigest())

    def choose(self, kind: str, source: str, known_as_of: datetime) -> Mixture:
        if utc(known_as_of) < utc(self.freeze):
            raise ValueError("Model was fitted after the knowledge cutoff")
        parent = dict(self.typed).get(identity(kind), self.pooled)
        return dict(self.local).get((kind, identity(source)), parent).curve


def _estimate(
    rows: Sequence[Followup],
    prior: Mixture,
    strength: float,
    *,
    tolerance: float = 1e-7,
    max_steps: int = 200000,
) -> Estimate:
    """MAP-EM with additive pseudo-counts and a normalized simplex dual gap."""
    tau = number(strength)
    if not tau or not min(prior.weights):
        raise ValueError("Use positive shrinkage to a full support parent")
    counts: dict[tuple[float, float | None], int] = defaultdict(int)
    for row in rows:
        counts[row.bounds()] += 1
    bank = prior.curves
    log_a = np.array([[log_mass(c, lo, r) for c in bank] for lo, r in counts])
    peaks = log_a.max(axis=1, keepdims=True)
    if not np.isfinite(peaks).all():
        raise ValueError("No component supports a development observation")
    a = np.exp(log_a - peaks)
    freq = np.array(list(counts.values()))
    w = np.array(prior.weights)
    pseudo = tau * w
    total = len(rows) + tau
    if np.any(pseudo <= 0) or np.any(pseudo / total <= 0):
        raise ValueError("Shrinkage is too small to preserve positive component weights")
    gap = inf
    for k in range(max_steps):
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            slope = a.T @ (freq / (a @ w))
            residual = float(np.max(slope + pseudo / w)) / total - 1
        if not np.isfinite(residual):
            raise ValueError("Unresolved numerical fit")
        gap = max(0.0, residual)
        if gap <= tolerance:
            return Estimate(Mixture(bank, tuple(w)), len(rows), k, gap)
        w = (slope * w + pseudo) / total
    raise RuntimeError(f"EM did not converge, final normalized dual gap {gap:.4g}")


def fit(
    dev: Development,
    bank: Iterable[Curve | Steps] | None = None,
    *,
    type_strength: float = 12.0,
    source_strength: float = 24.0,
) -> Model:
    """Global -> type -> (type, source). No entity or test-time updates."""
    curves: tuple[Curve | Steps, ...]
    if bank is None:
        curves = dictionary()
    else:
        curves = tuple(bank)
    base = Mixture(curves, (1.0,) * len(curves))
    pooled = _estimate(dev.episodes, base, 1.0)
    kinds: dict[str, list[Followup]] = defaultdict(list)
    sources: dict[tuple[str, str], list[Followup]] = defaultdict(list)
    for r in dev.episodes:
        kinds[r.kind].append(r)
        sources[(r.kind, r.source)].append(r)
    typed = {k: _estimate(rows, pooled.curve, type_strength) for k, rows in kinds.items()}
    local = {
        key: _estimate(rows, typed[key[0]].curve, source_strength) for key, rows in sources.items()
    }
    return Model(dev.freeze, pooled, tuple(typed.items()), tuple(local.items()))


def pava(data: Iterable[tuple[float, float, float]]) -> tuple[tuple[float, float], ...]:
    """Weighted increasing least squares with exact pooling of tied inputs."""
    groups: dict[float, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for x, y, w in data:
        y, w = number(y, upper=1), number(w)
        if not w:
            raise ValueError("Weights must be positive")
        g = groups[number(x)]
        g[0] += y * w
        g[1] += w
    blocks = []
    for x, (s, n) in sorted(groups.items()):
        blocks.append((x, s, n))
        while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] > blocks[-1][1] / blocks[-1][2]:
            _, b, nb = blocks.pop()
            a0, a, na = blocks.pop()
            blocks.append((a0, a + b, na + nb))
    if not blocks:
        raise ValueError("No observations")
    return tuple((x, s / n) for x, s, n in blocks)

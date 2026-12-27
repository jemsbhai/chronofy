"""Finite, normalized lifetime dictionary. No knowledge clocks or source factors here."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from math import exp, expm1, fsum, inf, isfinite, log, log1p, nextafter
from numbers import Real
from sys import float_info

from chronofy import DecayFunction, TemporalFact

from .._checks import is_exact


def number(x: object, *, upper: float = inf) -> float:
    if isinstance(x, bool) or not isinstance(x, Real):
        raise ValueError("Expected a nonnegative finite real within bounds")
    try:
        value = float(x)
    except OverflowError as exc:
        raise ValueError("Value outside floating point range") from exc
    if not isfinite(value) or not 0 <= value <= upper:
        raise ValueError("Expected a nonnegative finite real within bounds")
    return value


# ECMAScript trim characters plus U+0085 (NEXT LINE). Keep valid IDs intact.
_ID_SPACE = "\t\n\v\f\r \u00a0\u0085\u1680\u2028\u2029\u202f\u205f\u3000\ufeff" + "".join(
    chr(x) for x in range(0x2000, 0x200B)
)


def identity(x: object) -> str:
    if not is_exact(x, str) or not x.strip(_ID_SPACE):
        raise ValueError("Supply a non-empty identifier")
    return x


def utc(x: object) -> datetime:
    if not isinstance(x, datetime) or x.utcoffset() is None:
        raise ValueError("Supply an explicit timestamp with time zone")
    try:
        return x.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError("Time outside supported UTC range") from exc


_TICK = timedelta(microseconds=1)
_TICKS_PER_DAY = 86_400_000_000


def days(later: datetime, earlier: datetime, *, exact: bool = False) -> float:
    """Convert once from integer UTC ticks. Reject lost resolution when requested."""
    ticks = (utc(later) - utc(earlier)) // _TICK
    elapsed = number(ticks / _TICKS_PER_DAY)
    if not exact or ticks % _TICKS_PER_DAY == 0:
        return elapsed
    # TTL and step boundaries use the shortest decimal spelling of the
    # declared days. A nearest float just above the tick would expire early.
    represented = Fraction(str(elapsed)) * _TICKS_PER_DAY
    if round(represented) != ticks:
        raise NoSupport("Elapsed days cannot resolve the original microsecond")
    if represented > ticks:
        elapsed = nextafter(elapsed, -inf)
        represented = Fraction(str(elapsed)) * _TICKS_PER_DAY
        if round(represented) != ticks or represented > ticks:
            raise NoSupport("Elapsed days cannot preserve this microsecond boundary")
    return elapsed


def _log_ratio(x: float, y: float) -> float:
    """log(x/y), preserving small relative changes and avoiding ratio overflow."""
    ratio = x / y
    if 0.5 <= ratio <= 1.5:
        return log1p((x - y) / y)
    if ratio == inf or ratio < float_info.min:
        return log(x) - log(y)
    return log(ratio)


def _log_log1p(delta: float, scale: float, shift: float = 0.0) -> float:
    """log(log(1 + delta / (scale + shift))) for strictly positive delta."""
    denom = scale + shift
    if denom == inf:
        # Scale both terms of the sum before forming a ratio.
        denom = scale / 2 + shift / 2
        ratio = (delta / 2) / denom
        if ratio < float_info.min:
            return log(delta) - log(denom) - log(2)
    else:
        ratio = delta / denom
        if ratio == inf:
            return log(log(delta) - log(denom))
        if ratio < float_info.min:
            return log(delta) - log(denom)
    return log(log1p(ratio))


def _exp(x: float) -> float:
    try:
        return exp(x)
    except OverflowError:
        return inf


def _log_loss(log_delta: float) -> float:
    """log(1 - exp(-delta)) with the positive increment given on a log scale."""
    if log_delta == -inf:
        raise NoSupport("Unresolved positive hazard increment")
    # The correction is below double precision here, even if exp underflows.
    if log_delta < -37:
        return log_delta
    return log(-expm1(-_exp(log_delta)))


def _log_weibull_fraction(shape: float, left: float, right: float) -> float:
    """log(1 - (left/right)**shape) for 0 <= left < right."""
    if not left:
        return 0.0
    return _log_loss(log(shape) + _log_log1p(right - left, left))


def _log_increment(c: Curve, left: float, right: float) -> float:
    """log(H(right)-H(left)) for a continuous component, with right > left."""
    if c.family == "power":
        return log(c.shape) + _log_log1p(right - left, c.scale, left)
    if c.shape == 1:
        return _log_ratio(right - left, c.scale)
    log_h = c.shape * _log_ratio(right, c.scale)
    return log_h + _log_weibull_fraction(c.shape, left, right)


@dataclass(frozen=True, slots=True)
class Curve:
    family: str
    scale: float = 1.0
    shape: float = 1.0

    def __post_init__(self) -> None:
        if identity(self.family) not in ("ttl", "weibull", "linear", "power", "invariant"):
            raise ValueError("Unknown family")
        object.__setattr__(self, "scale", number(self.scale))
        object.__setattr__(self, "shape", number(self.shape))
        if not self.scale or not self.shape:
            raise ValueError("Require positive parameters")
        if self.family not in ("weibull", "power") and self.shape != 1:
            raise ValueError("Unused shape")
        if self.family == "invariant" and self.scale != 1:
            raise ValueError("Unused scale")

    def log_s(self, age: float) -> float:
        age = number(age)
        if not age or self.family == "invariant":
            return 0.0
        if self.family == "ttl":
            return 0.0 if age < self.scale else -inf
        if self.family == "linear":
            return _log_ratio(self.scale - age, self.scale) if age < self.scale else -inf
        if self.family == "power":
            ratio = age / self.scale
            if ratio == inf:
                return -self.shape * (log(age) - log(self.scale))
            if ratio >= float_info.min:
                return -self.shape * log1p(ratio)
        return -_exp(_log_increment(self, 0.0, age))


@dataclass(frozen=True, slots=True)
class Steps:
    """Frozen right-continuous extension. Final value is unresolved tail mass."""

    name: str
    grid: tuple[float, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        identity(self.name)
        for field in ("grid", "values"):
            object.__setattr__(self, field, tuple(number(x) for x in getattr(self, field)))
        if not self.grid or len(self.grid) != len(self.values):
            raise ValueError("Grid and values must be aligned")
        if self.grid[0] != 0 or self.values[0] != 1:
            raise ValueError("Normalized survival requires S(0)=1")
        if any(a >= b for a, b in zip(self.grid, self.grid[1:])):
            raise ValueError("Grid must increase")
        if any(a < b for a, b in zip(self.values, self.values[1:])):
            raise ValueError("Survival must not increase")

    def survival(self, age: float) -> float:
        return self.values[bisect_right(self.grid, number(age)) - 1]

    def log_s(self, age: float) -> float:
        v = self.survival(age)
        return log(v) if v else -inf


def freeze_chronofy(
    backend: DecayFunction, *, name: str, kind: str, grid: Iterable[float]
) -> Steps:
    """Sample an age-only decay function at a fixed grid of elapsed days."""

    if callable(getattr(backend, "is_eligible", None)):
        raise ValueError("A gate cannot be sampled as a survival curve")
    origin = datetime(2000, 1, 1, tzinfo=timezone.utc)
    probe = TemporalFact(
        content="unit probe", timestamp=origin, fact_type=identity(kind), source_quality=1.0
    )
    grid = tuple(grid)
    values = tuple(backend.compute(probe, origin + timedelta(days=number(x))) for x in grid)
    return Steps(name, grid, values)


def _finite_mass(c: Curve | Steps, left: float, right: float | None) -> tuple[float, float] | None:
    """Return mass and divisor before logging for bounded and discrete forms."""
    if isinstance(c, Steps):
        tail = 0.0 if right is None else c.survival(right)
        return c.survival(left) - tail, 1.0
    if c.family == "linear":
        top = c.scale if right is None else min(c.scale, right)
        return max(0.0, top - left), c.scale
    if c.family == "ttl":
        return float(left < c.scale and (right is None or c.scale <= right)), 1.0
    if c.family == "invariant":
        return float(right is None), 1.0
    return None


def _evidence(
    c: Curve | Steps, left: float, right: float | None, age: float | None = None
) -> tuple[float, float, float]:
    """Return log origin mass, log interval factor and within-component probability."""
    finite = _finite_mass(c, left, right)
    if finite is not None:
        width, scale = finite
        if not width:
            return -inf, 0.0, 0.0  # structural zero
        ratio = 1.0
        if age is not None:
            remaining_mass = _finite_mass(c, age, right)
            assert remaining_mass is not None
            ratio = remaining_mass[0] / width
        return _log_ratio(width, scale), 0.0, ratio

    assert isinstance(c, Curve)
    if c.family == "weibull" and right is not None:
        log_h = c.shape * _log_ratio(right, c.scale)
        if log_h < -37:
            # Here 1-exp(-dH) equals dH to binary64 precision. Keep the
            # common log H(R) separate even if it dwarfs both other terms.
            if not isfinite(log_h):
                raise NoSupport("Unresolved Weibull interval mass")
            part = _log_weibull_fraction(c.shape, left, right)
            if age is None:
                return log_h, part, 1.0
            rest = _log_weibull_fraction(c.shape, age, right)
            return log_h, part, exp(min(0.0, rest - part))

    base = c.log_s(left)
    if not isfinite(base):
        raise NoSupport("Continuous log evidence is outside the supported range")
    interval = 0.0 if right is None else _log_loss(_log_increment(c, left, right))
    if age is None:
        return base, interval, 1.0
    gap = _exp(_log_increment(c, left, age))
    remaining = 0.0 if right is None else _log_loss(_log_increment(c, age, right))
    return base, interval, exp(min(0.0, (remaining - interval) - gap))


def log_mass(curve: Curve | Steps, left: float, right: float | None = None) -> float:
    left = number(left)
    if right is not None:
        right = number(right)
        if not left < right:
            raise ValueError("Require L < R")
    base, interval, _ = _evidence(curve, left, right)
    return base + interval


def normalize(weights: Iterable[float]) -> tuple[float, ...]:
    raw = tuple(number(w) for w in weights)
    peak = max(raw, default=0)
    if not peak:
        raise ValueError("Need positive total weight")
    scaled = tuple(w / peak for w in raw)
    total = fsum(scaled)
    result = tuple(w / total for w in scaled)
    if any(x > 0 and w == 0 for x, w in zip(raw, result, strict=True)):
        raise NoSupport("A positive component weight is below floating point resolution")
    return result


class NoSupport(ValueError):  # noqa: N818 - shared with the JavaScript API
    """The conditioning event has zero or numerically unresolved model mass."""


@dataclass(frozen=True, slots=True)
class Mixture:
    curves: tuple[Curve | Steps, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        bank = tuple(self.curves)
        if any(type(c) not in (Curve, Steps) for c in bank):
            raise TypeError("Use frozen curves or a sampled Steps table")
        object.__setattr__(self, "curves", bank)
        object.__setattr__(self, "weights", normalize(self.weights))
        if len(bank) != len(self.weights):
            raise ValueError("Weights and curves must be aligned")

    def log_mass(self, left: float, right: float | None = None) -> float:
        terms = [log(w) + log_mass(c, left, right) for w, c in zip(self.weights, self.curves) if w]
        peak = max(terms)
        if peak == -inf:
            return -inf
        return min(0.0, peak + log(fsum(exp(x - peak) for x in terms)))

    def survival(self, age: float) -> float:
        return self.conditional(age, 0)

    def conditional(self, age: float, left: float, right: float | None = None) -> float:
        """P(D>age | L<D<=R) with R=None for right censoring."""
        age, left = number(age), number(left)
        if right is not None:
            right = number(right)
            if not left < right:
                raise ValueError("Require L < R")
        if age <= left:
            return 1.0  # entailed by the witness
        if right is not None and age >= right:
            return 0.0  # entailed by the witness
        # Center log survival before adding weights. Two tiny but comparable
        # tails must retain both their conditional probabilities and weights.
        parts = []
        for w, c in zip(self.weights, self.curves, strict=True):
            if w:
                base, factor, ratio = _evidence(c, left, right, age)
                if base != -inf:
                    parts.append((base, factor + log(w), ratio))
        if not parts:
            raise NoSupport("No mass for these observations")
        peak = max(base for base, _, _ in parts)
        logs = [(base - peak + factor, ratio) for base, factor, ratio in parts]
        offset = max(x for x, _ in logs)
        posterior = [(exp(x - offset), ratio) for x, ratio in logs]
        return fsum(w * ratio for w, ratio in posterior) / fsum(w for w, _ in posterior)


def dictionary(scales: Iterable[float] = (7, 30, 180, 365, 1095)) -> tuple[Curve, ...]:
    """Default component dictionary with scales in 86400-second days."""
    return tuple(
        Curve(family, s, k)
        for s in scales
        for family, k in (
            ("ttl", 1),
            ("linear", 1),
            ("power", 1),
            ("weibull", 0.5),
            ("weibull", 1),
            ("weibull", 2),
        )
    )

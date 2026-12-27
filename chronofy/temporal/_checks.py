"""Shared validation for temporal gates and scoring."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from functools import cache
from numbers import Real
from typing import TypeGuard, TypeVar

from chronofy import (
    DecayFunction,
    ExponentialDecay,
    HalfLifeDecay,
    LinearDecay,
    PowerLawDecay,
    TemporalFact,
    WeibullDecay,
)

_T = TypeVar("_T")


def is_exact(value: object, expected: type[_T]) -> TypeGuard[_T]:
    """Require a plain built-in, excluding subclasses such as bool for int."""
    return type(value) is expected


def number(value: object, label: str) -> float:
    if is_exact(value, float) and 0 <= value < math.inf:
        return value
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a nonnegative finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} out of range") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{label} must be a nonnegative finite number")
    return result


def quality(fact: TemporalFact) -> float:
    type_name(fact.fact_type)
    value = number(fact.source_quality, "source_quality")
    if value > 1:
        raise ValueError("source_quality must be in [0, 1]")
    return value


def instant(value: datetime) -> datetime:
    """Treat two naive dates as wall times, otherwise compare UTC instants."""
    if not isinstance(value, datetime):
        raise ValueError("expected a datetime")
    if value.utcoffset() is None:
        return value
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError("timestamp is outside the supported UTC range") from exc


def times(fact: TemporalFact, query_time: datetime) -> tuple[datetime, datetime]:
    if (
        isinstance(query_time, datetime)
        and query_time.tzinfo is timezone.utc
        and isinstance(fact.timestamp, datetime)
        and fact.timestamp.tzinfo is timezone.utc
    ):
        return fact.timestamp, query_time
    observed, cutoff = instant(fact.timestamp), instant(query_time)
    if (observed.utcoffset() is None) != (cutoff.utcoffset() is None):
        raise ValueError("cannot mix naive and timezone-aware timestamps")
    return observed, cutoff


def evaluate(backend: DecayFunction, fact: TemporalFact, query_time: datetime) -> float:
    """Validate a source-weighted backend score on a normalized copy."""
    observed, cutoff = times(fact, query_time)
    q = quality(fact)
    if observed > cutoff or q == 0:
        return 0.0
    item = fact if observed is fact.timestamp else fact.model_copy(update={"timestamp": observed})
    value = score_normalized(backend, item, cutoff)
    if value > q:
        raise ValueError("decay score exceeds source_quality")
    return value


@cache
def _immutable_types() -> tuple[type[DecayFunction], ...]:
    # Resolve the two circular dependencies lazily, once per process.
    from .curves import EnsembleDecay, TTLDecay
    from .registry import _Checked

    return (
        TTLDecay,
        EnsembleDecay,
        _Checked,
        ExponentialDecay,
        HalfLifeDecay,
        LinearDecay,
        PowerLawDecay,
        WeibullDecay,
    )


def score_normalized(backend: DecayFunction, item: TemporalFact, cutoff: datetime) -> float:
    """Caller already normalized the timestamps and checked observation and q."""
    if type(backend) not in _immutable_types():
        item = item.model_copy(deep=True)
    value = number(backend.compute(item, cutoff), "decay score")
    if value > 1:
        raise ValueError("decay score exceeds one")
    return value


def passes_threshold(score: float, threshold: float) -> bool:
    """Cross-runtime decision rule for nonzero scores, never for time gates."""
    score = number(score, "score")
    threshold = number(threshold, "threshold")
    if max(score, threshold) > 1:
        raise ValueError("score and threshold must be in [0,1]")
    return score > 0 and math.floor(score * 1e12 + 0.5) >= math.floor(threshold * 1e12 + 0.5)


def require_soft(backend: DecayFunction) -> None:
    """A policy with an admission decision must remain outside composition."""
    if not isinstance(backend, DecayFunction):
        raise TypeError("backend must be a DecayFunction")
    if callable(getattr(backend, "is_eligible", None)):
        raise ValueError("apply an eligibility gate outside the ensemble, after building it")


# Unicode White_Space plus BOM. Keep nonblank names byte-for-byte.
_BLANK = (
    "\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005"
    "\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)


def type_name(value: str) -> str:
    if not isinstance(value, str) or not value.strip(_BLANK):
        raise ValueError("fact types must be nonempty strings")
    return value


class ScalarDecay(DecayFunction):
    """Preserve scalar checks and ordering even for custom backends."""

    def compute_batch(self, facts: list[TemporalFact], query_time: datetime) -> list[float]:
        instant(query_time)
        return [self.compute(fact, query_time) for fact in facts]

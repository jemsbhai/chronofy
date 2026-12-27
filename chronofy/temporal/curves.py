"""Hard expiry and convex mixtures on the Chronofy DecayFunction protocol."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from fractions import Fraction

from chronofy import DecayFunction, TemporalFact

from ._checks import ScalarDecay, number, quality, require_soft, score_normalized, times, type_name

_MICROSECONDS = {"days": 86_400_000_000, "hours": 3_600_000_000, "seconds": 1_000_000}
_TICK = timedelta(microseconds=1)


class TTLDecay(ScalarDecay):
    """Return q while 0 <= observation age < TTL, then zero.

    The fallback is mandatory. None means invariant after observation, zero
    expires immediately. No publication or version bounds are inferred here.
    """

    def __init__(
        self,
        default_ttl: float | None,
        ttl: Mapping[str, float | None] | None = None,
        time_unit: str = "days",
    ) -> None:
        if not isinstance(time_unit, str) or time_unit not in _MICROSECONDS:
            raise ValueError("time_unit must be 'seconds', 'hours' or 'days'")
        if ttl is not None and not isinstance(ttl, Mapping):
            raise ValueError("ttl must map fact types to durations or None")

        def ticks(value: float | None) -> int | None:
            if value is None:
                return None
            # First microsecond at or beyond the declared decimal duration.
            # Avoid floating point total_seconds() losing ticks over long spans.
            duration = Fraction(str(number(value, "ttl")))
            return math.ceil(duration * _MICROSECONDS[time_unit])

        self._default = ticks(default_ttl)
        self._by_type = {type_name(k): ticks(v) for k, v in (ttl or {}).items()}

    def compute(self, fact: TemporalFact, query_time: datetime) -> float:
        observed, cutoff = times(fact, query_time)
        q = quality(fact)
        expiry = self._by_type.get(fact.fact_type, self._default)
        age = (cutoff - observed) // _TICK
        return q if age >= 0 and (expiry is None or age < expiry) else 0.0


def _weights(values: Sequence[float], size: int) -> tuple[float, ...]:
    if (
        not isinstance(values, Sequence)
        or isinstance(values, str | bytes | bytearray)
        or len(values) != size
    ):
        raise ValueError("supply exactly one weight per component")
    vector = tuple(number(value, "weight") for value in values)
    maximum = max(vector)
    if maximum == 0:
        raise ValueError("at least one weight must be positive")
    # Scaling first avoids overflow for e.g. [1e308, 1e308].
    scaled = tuple(value / maximum for value in vector)
    total = math.fsum(scaled)
    return tuple(value / total for value in scaled)


class EnsembleDecay(ScalarDecay):
    """Average unit-quality curves and apply the original source quality once.

    Zero weights skip evaluation. A TTL component expiring removes only its
    own contribution. Put a hard version constraint around the whole mixture.
    """

    def __init__(
        self,
        components: Sequence[DecayFunction],
        weights: Sequence[float],
        weights_by_type: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        if not isinstance(components, Sequence) or not components:
            raise ValueError("components must be a nonempty sequence")
        self._components = tuple(components)
        for component in self._components:
            require_soft(component)
        if weights_by_type is not None and not isinstance(weights_by_type, Mapping):
            raise ValueError("weights_by_type must be a mapping")
        size = len(self._components)
        self._default = _weights(weights, size)
        self._by_type = {
            type_name(k): _weights(v, size) for k, v in (weights_by_type or {}).items()
        }

    def weights_for(self, fact_type: str) -> tuple[float, ...]:
        """Return the immutable, normalized weights for a type."""
        return self._by_type.get(type_name(fact_type), self._default)

    def compute(self, fact: TemporalFact, query_time: datetime) -> float:
        observed, cutoff = times(fact, query_time)
        q = quality(fact)
        if q == 0 or cutoff < observed:
            return 0.0
        unit = (
            fact
            if q == 1 and fact.timestamp is observed
            else fact.model_copy(update={"timestamp": observed, "source_quality": 1.0})
        )
        weights = self.weights_for(fact.fact_type)
        active = [
            (weight, score_normalized(component, unit, cutoff))
            for component, weight in zip(self._components, weights, strict=True)
            if weight > 0
        ]
        score = math.fsum(weight * value for weight, value in active)
        # Roundoff or subnormal products can leave a degenerate convex hull.
        # Preserve it exactly, excluding components explicitly switched off.
        values = [value for _, value in active]
        return q * min(max(values), max(min(values), score))

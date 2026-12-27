"""Version selection by valid time and knowledge time, independent of decay."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from chronofy import DecayFunction, TemporalFact

from ._checks import evaluate, require_soft


def _utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError(f"{name} is outside the supported UTC range") from exc


@dataclass(frozen=True)
class TemporalWindow:
    """One fact version's valid-time and known-time intervals, stored in UTC.

    Both intervals include the start and exclude the end. An explicit None
    end leaves that interval open. Supply the bounds for this version using
    the data available at the cutoff, including the knowledge time of any
    correction. Neither start is inferred from observation or publication.
    """

    valid_from: datetime
    valid_to: datetime | None
    known_from: datetime
    known_until: datetime | None = None
    withdrawn_at: datetime | None = None

    def __post_init__(self) -> None:
        # Retracting a version invalidates every target from this knowledge
        # instant onward, even if it predates this system's first observation.
        if self.withdrawn_at is not None:
            object.__setattr__(self, "withdrawn_at", _utc(self.withdrawn_at, "withdrawn_at"))
        for start, end in (("valid_from", "valid_to"), ("known_from", "known_until")):
            lower = _utc(getattr(self, start), start)
            object.__setattr__(self, start, lower)
            upper = getattr(self, end)
            if upper is not None:
                upper = _utc(upper, end)
                if upper <= lower:
                    raise ValueError(f"{end} must be strictly later than {start}")
                object.__setattr__(self, end, upper)


class AsOfDecay(DecayFunction):
    """Apply a hard temporal gate around a complete soft scoring function.

    Bind the question's target time with valid_at. The query_time
    argument is the knowledge cutoff and the time used to score age.
    window_for must be a stable local lookup by version, with no fallback
    to a currently preferred version. A missing window raises an error.

    Before ranking, restrict candidates via is_eligible or use a strictly
    positive EpistemicFilter threshold. A zero score alone cannot exclude
    an item from top-k or from a similarity-weighted blend.
    """

    def __init__(
        self,
        backend: DecayFunction,
        *,
        valid_at: datetime,
        window_for: Callable[[TemporalFact], TemporalWindow],
    ) -> None:
        require_soft(backend)
        if not callable(window_for):
            raise TypeError("window_for must be a callable")
        self._backend = backend
        self._valid_at = _utc(valid_at, "valid_at")
        self._window_for = window_for

    def is_eligible(self, fact: TemporalFact, query_time: datetime) -> bool:
        """Check version availability and validity without computing a score."""
        cutoff = _utc(query_time, "query_time")
        observed = _utc(fact.timestamp, "timestamp")
        published = fact.publication_timestamp
        if published is not None:
            published = _utc(published, "publication_timestamp")
        window = self._window_for(fact)
        if not isinstance(window, TemporalWindow):
            raise TypeError("window_for must return a TemporalWindow for each fact version")
        return (
            observed <= cutoff
            and (published is None or published <= cutoff)
            and window.known_from <= cutoff
            and (window.known_until is None or cutoff < window.known_until)
            and (window.withdrawn_at is None or cutoff < window.withdrawn_at)
            and window.valid_from <= self._valid_at
            and (window.valid_to is None or self._valid_at < window.valid_to)
        )

    def compute(self, fact: TemporalFact, query_time: datetime) -> float:
        if not self.is_eligible(fact, query_time):
            return 0.0
        return evaluate(self._backend, fact, query_time)

    def compute_batch(self, facts: list[TemporalFact], query_time: datetime) -> list[float]:
        cutoff = _utc(query_time, "query_time")
        return [self.compute(fact, cutoff) for fact in facts]

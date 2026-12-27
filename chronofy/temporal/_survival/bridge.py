"""Connect learned survival models to Chronofy filters."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime

from chronofy import DecayFunction, TemporalFact

from .curves import utc
from .fit import Model
from .logic import Decision, Notice, Query, Version, score


class AdaptiveDecay(DecayFunction):
    """Bind the target and supply a separate knowledge cutoff at scoring time."""

    def __init__(
        self,
        *,
        model: Model,
        valid_at: datetime,
        version_for: Callable[[TemporalFact], Version],
        notices: Iterable[Notice],
    ) -> None:
        self.model = model
        self.valid_at = utc(valid_at)
        self.version_for = version_for
        self.notices = tuple(notices)

    def decision(self, fact: TemporalFact, query_time: datetime) -> Decision:
        v = self.version_for(fact)
        if (
            v.kind != fact.fact_type
            or v.evidence.source != fact.source
            or v.quality != fact.source_quality
            or utc(fact.timestamp) != v.evidence.observed
            or utc(fact.publication_timestamp) != v.evidence.published
        ):
            raise ValueError("Fact does not match its explicit version ledger")
        return score(v, self.notices, Query(self.valid_at, query_time), self.model)

    def is_eligible(self, fact: TemporalFact, query_time: datetime) -> bool:
        return self.decision(fact, query_time).usable

    def compute(self, fact: TemporalFact, query_time: datetime) -> float:
        return self.decision(fact, query_time).score

    def compute_batch(self, facts: list[TemporalFact], query_time: datetime) -> list[float]:
        return [self.compute(fact, query_time) for fact in facts]

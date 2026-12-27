"""Answer a question about May 2 using records available on May 6 and May 7."""

from datetime import datetime, timedelta, timezone
from math import isclose

from chronofy import (
    AsOfDecay,
    EnsembleDecay,
    EpistemicFilter,
    LinearDecay,
    ReasoningStep,
    ReasoningTrace,
    STLVerifier,
    TemporalFact,
    TemporalScorer,
    TemporalWindow,
    TTLDecay,
    WeightedBlendScoring,
)


def main() -> None:
    start = datetime(2026, 5, 1, tzinfo=timezone.utc)
    day = timedelta(days=1)
    target = start + day
    move = start + 3 * day
    cutoff = start + 5 * day
    withdrawal = start + 6 * day
    records = [
        TemporalFact(
            content="The exhibit occupies the atrium.",
            timestamp=start,
            publication_timestamp=start + day,
            source_quality=0.8,
            fact_type="schedule",
            metadata={"version_id": "A"},
        ),
        TemporalFact(
            content="The exhibit occupies the gallery.",
            timestamp=move,
            publication_timestamp=move + day,
            fact_type="schedule",
            metadata={"version_id": "B"},
        ),
    ]
    # The planned move was known when A entered the catalog.
    windows = {
        "A": TemporalWindow(start, move, start + day, withdrawn_at=withdrawal),
        "B": TemporalWindow(move, None, move + day),
    }
    curve = EnsembleDecay(
        [TTLDecay(7), LinearDecay(default_rate=0.1)],
        weights=[1, 1],
        weights_by_type={"schedule": [3, 1]},
    )
    gate = AsOfDecay(
        curve,
        valid_at=target,
        window_for=lambda fact: windows[fact.metadata["version_id"]],
    )
    assert not gate.is_eligible(records[0], start)  # Not published yet.
    assert not gate.is_eligible(records[1], cutoff)  # Wrong room on May 2.
    visible = [fact for fact in records if gate.is_eligible(fact, cutoff)]
    keep = EpistemicFilter(gate, threshold=0.1).filter(visible, cutoff)
    if not keep:
        raise RuntimeError("No qualifying evidence")
    # B would win a similarity-only comparison. Remove it before ranking.
    similarity = {"A": 0.5, "B": 1.0}
    ranked = TemporalScorer(gate, WeightedBlendScoring(alpha=0.8)).rank(
        keep, [similarity[f.metadata["version_id"]] for f in keep], cutoff
    )
    best = ranked[0]
    assert best.fact == records[0] and isclose(best.validity, 0.7)
    trace = ReasoningTrace(
        steps=[ReasoningStep(step_index=0, content="Room assignment", facts_used=[best.fact])],
        query_time=cutoff,
    )
    result = STLVerifier(gate, threshold=0.5).verify(trace)
    assert result.satisfied
    print(f"May 6 | {best.fact.content} Version A, score {best.validity:.2f}")

    # A was withdrawn. The more recent B still cannot answer the original question.
    assert not any(gate.is_eligible(f, withdrawal) for f in records)
    print("May 7 | No eligible evidence for May 2. Abstain.")


if __name__ == "__main__":
    main()

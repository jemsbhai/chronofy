"""Software fixtures for bitemporal selection and integration with filters and scoring."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from chronofy import (
    ChronofyPipeline,
    DecayFunction,
    EpistemicFilter,
    LinearDecay,
    ReasoningStep,
    ReasoningTrace,
    STLVerifier,
    TemporalFact,
    TemporalScorer,
    WeightedBlendScoring,
)
from chronofy.temporal import AsOfDecay, DecayRegistry, EnsembleDecay, TemporalWindow, TTLDecay

START = datetime(2024, 2, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)
TICK = timedelta(microseconds=1)
OBSERVED = START + 10 * DAY
PUBLISHED = OBSERVED + DAY
KNOWN = PUBLISHED + DAY
WINDOW = TemporalWindow(START, START + DAY, KNOWN, KNOWN + DAY)


def record():
    return TemporalFact(
        content="The exhibit occupied the atrium.",
        timestamp=OBSERVED,
        publication_timestamp=PUBLISHED,
        source_quality=0.6,
    )


def gated(window=WINDOW, *, valid_at=START, backend=None):
    return AsOfDecay(
        backend if backend is not None else TTLDecay(default_ttl=7),
        valid_at=valid_at,
        window_for=lambda _: window,
    )


@pytest.mark.parametrize(
    "target,cutoff,eligible",
    [
        (START - TICK, KNOWN, False),
        (START, KNOWN, True),
        (START + DAY - TICK, KNOWN + DAY - TICK, True),
        (START + DAY, KNOWN, False),
        (START, KNOWN - TICK, False),
        (START, KNOWN + DAY, False),
        (START, KNOWN + 100 * DAY, False),
    ],
)
def test_independent_half_open_intervals(target, cutoff, eligible):
    gate = gated(valid_at=target)
    fact = record()
    assert gate.is_eligible(fact, cutoff) is eligible
    expected = 0.6 if eligible else 0.0
    assert gate.compute(fact, cutoff) == expected
    assert gate.compute_batch([fact], cutoff) == [expected]
    assert gate.compute_batch([], cutoff) == []


def test_each_availability_constraint_is_necessary():
    gate = gated(TemporalWindow(START, None, START))
    fact = record()
    # The legacy age floor alone does not protect against future observations.
    fact.publication_timestamp = None
    assert fact.age_at(OBSERVED - TICK) == 0
    assert not gate.is_eligible(fact, OBSERVED - TICK)
    assert gate.is_eligible(fact, OBSERVED)
    fact.publication_timestamp = PUBLISHED
    assert not gate.is_eligible(fact, PUBLISHED - TICK)
    assert gate.is_eligible(fact, PUBLISHED)
    assert gate.is_eligible(fact, KNOWN + 500 * DAY)
    assert gate.compute(fact, KNOWN + 500 * DAY) == 0.0


def test_target_time_is_not_the_decay_clock():
    fact = record()
    # A retrospective observation is eligible, but two days old at the cutoff.
    gate = gated(backend=TTLDecay(default_ttl=2))
    assert gate.is_eligible(fact, KNOWN)
    assert gate.compute(fact, KNOWN) == 0
    assert gated(backend=LinearDecay(default_rate=0.1)).compute(fact, KNOWN) == pytest.approx(0.48)
    fact.source_quality = 0
    assert gate.is_eligible(fact, KNOWN)
    assert gated().compute(fact, KNOWN) == 0


class NeverCall(DecayFunction):
    def compute(self, fact, query_time):
        pytest.fail("ineligible version reached backend")

    def compute_batch(self, facts, query_time):
        pytest.fail("ineligible batch reached backend")


def test_invalid_version_never_reaches_backend():
    gate = gated(backend=NeverCall())
    assert gate.compute_batch([record(), record()], KNOWN + DAY) == [0, 0]
    assert gate.compute(record(), OBSERVED - DAY) == 0
    assert gated(valid_at=START - DAY, backend=NeverCall()).compute(record(), KNOWN) == 0


def test_correction_supersedes_only_from_knowledge_boundary():
    old, corrected = record(), record()
    old.metadata["version"] = "original"
    corrected.metadata["version"] = "corrected"
    change = KNOWN + DAY
    windows = {
        "original": TemporalWindow(START, None, KNOWN, change),
        "corrected": TemporalWindow(START, None, change),
    }
    decay = EnsembleDecay([TTLDecay(default_ttl=1), TTLDecay(default_ttl=None)], [1, 3])
    gate = AsOfDecay(decay, valid_at=START, window_for=lambda f: windows[f.metadata["version"]])
    versions = [old, corrected]
    assert gate.compute_batch(versions, change - TICK) == pytest.approx([0.45, 0])
    assert gate.compute_batch(versions, change) == pytest.approx([0, 0.45])
    assert gate.compute_batch(versions, change + 1000 * DAY) == pytest.approx([0, 0.45])


def test_fold_uses_elapsed_utc_time_without_mutation():
    zone = ZoneInfo("America/New_York")
    first = datetime(2024, 11, 3, 1, 30, tzinfo=zone, fold=0)
    second = first.replace(fold=1)
    fact = TemporalFact(content="Clock test", timestamp=first, publication_timestamp=first)
    window = TemporalWindow(first, second, first)
    assert window.valid_to - window.valid_from == timedelta(hours=1)
    gate = gated(window, valid_at=first, backend=LinearDecay(default_rate=0.25, time_unit="hours"))
    assert gate.compute(fact, second) == 0.75
    assert not gated(window, valid_at=second).is_eligible(fact, second)
    assert fact.timestamp.tzinfo is zone and fact.timestamp.fold == 0
    assert fact.publication_timestamp.tzinfo is zone
    assert window.known_from.tzinfo is timezone.utc
    with pytest.raises(FrozenInstanceError):
        window.valid_to = None


@pytest.mark.parametrize("field", ["valid_from", "valid_to", "known_from", "known_until"])
def test_reject_naive_bounds(field):
    bounds = dict(valid_from=START, valid_to=START + DAY, known_from=KNOWN, known_until=None)
    bounds[field] = START.replace(tzinfo=None)
    with pytest.raises(ValueError, match=field):
        TemporalWindow(**bounds)


@pytest.mark.parametrize("end_offset", [-DAY, timedelta(0)])
def test_reject_non_positive_intervals(end_offset):
    with pytest.raises(ValueError, match="valid_to"):
        TemporalWindow(START, START + end_offset, KNOWN)
    with pytest.raises(ValueError, match="known_until"):
        TemporalWindow(START, None, KNOWN, KNOWN + end_offset)


def test_missing_or_malformed_dates_and_windows_raise():
    naive = KNOWN.replace(tzinfo=None)
    with pytest.raises(ValueError, match="valid_at"):
        gated(valid_at=naive)
    with pytest.raises(ValueError, match="query_time"):
        gated().compute_batch([], naive)
    with pytest.raises(ValueError, match="query_time"):
        gated().compute(record(), naive)
    for field in ("publication_timestamp", "timestamp"):
        with pytest.raises(ValueError, match=field):
            gated().compute(record().model_copy(update={field: naive}), KNOWN)
    with pytest.raises(TypeError, match="TemporalWindow"):
        gated(window=None).compute(record(), KNOWN)
    with pytest.raises(TypeError, match="window_for"):
        AsOfDecay(TTLDecay(default_ttl=1), valid_at=START, window_for=None)
    with pytest.raises(TypeError, match="backend"):
        gated(backend=object())


def test_filter_before_blending_and_verify_each_trace_step():
    current, obsolete = record(), record()
    current.metadata["version"] = "v2"
    obsolete.metadata["version"] = "v1"
    windows = {
        "v2": WINDOW,
        "v1": TemporalWindow(START - DAY, START, KNOWN),
    }
    ttl = DecayRegistry().build({"name": "ttl", "version": 1, "params": {"default_ttl": 7}})
    gate = AsOfDecay(ttl, valid_at=START, window_for=lambda f: windows[f.metadata["version"]])
    facts = [obsolete, current]
    keep = EpistemicFilter(gate, threshold=0.1).filter(facts, KNOWN)
    assert keep == [current]
    assert [f for f in facts if gate.is_eligible(f, KNOWN)] == keep
    scorer = TemporalScorer(gate, WeightedBlendScoring(alpha=0.9))
    ranked = scorer.rank(keep, [0.5], KNOWN, top_k=2)
    assert [s.fact for s in ranked] == [current]
    assert ranked[0].combined_score == pytest.approx(0.51)
    trace = ReasoningTrace(
        steps=[
            ReasoningStep(step_index=i, content="Check exhibit location", facts_used=[fact])
            for i, fact in enumerate([current, obsolete])
        ],
        query_time=KNOWN,
    )
    verifier = STLVerifier(gate, threshold=0.1)
    result = verifier.verify(trace)
    assert result.step_validity == [0.6, 0.0]
    assert result.weakest_step_index == 1
    assert result.weakest_fact == obsolete
    assert result.robustness == -0.1
    assert not result.satisfied
    assert verifier.verify(ReasoningTrace(steps=trace.steps[:1], query_time=KNOWN)).satisfied


@pytest.mark.parametrize("hours", [-12, -4, 0, 1, 5.5, 5.75, 9, 14])
def test_equivalent_instants_under_offset_changes(hours):
    zone = timezone(timedelta(hours=hours))
    fact = record()
    fact.timestamp = OBSERVED.astimezone(zone)
    fact.publication_timestamp = PUBLISHED.astimezone(zone)
    window = TemporalWindow(
        START.astimezone(zone),
        START + DAY,
        KNOWN,
        (KNOWN + DAY).astimezone(zone),
    )
    assert window == WINDOW
    for target in (START - TICK, START, START + DAY - TICK, START + DAY):
        gate = gated(window, valid_at=target.astimezone(zone))
        for cutoff in (KNOWN - TICK, KNOWN, KNOWN + DAY - TICK, KNOWN + DAY):
            expected = START <= target < START + DAY and KNOWN <= cutoff < KNOWN + DAY
            stamp = cutoff.astimezone(zone)
            assert gate.is_eligible(fact, stamp) is expected
            assert gate.compute(fact, stamp) == (0.6 if expected else 0.0)


def test_announced_future_schedule_is_distinct_from_future_evidence():
    scheduled = KNOWN + 10 * DAY
    window = TemporalWindow(scheduled, None, KNOWN)
    gate = gated(window, valid_at=scheduled)
    assert gate.is_eligible(record(), KNOWN)
    assert not gate.is_eligible(record(), KNOWN - TICK)
    assert not gated(window, valid_at=KNOWN).is_eligible(record(), KNOWN)


def test_offset_overflow_does_not_wrap_around():
    with pytest.raises(ValueError, match="UTC range"):
        gated(valid_at=datetime.min.replace(tzinfo=timezone(timedelta(hours=1))))


def test_pipeline_abstains_before_trace_construction_when_nothing_is_known():
    gate = gated()
    pipeline = ChronofyPipeline(EpistemicFilter(gate, 0.1), STLVerifier(gate, 0.5))
    fact = record()
    calls = []

    def trace_for(selected):
        calls.append(selected)
        return ReasoningTrace(
            query_time=KNOWN,
            steps=[ReasoningStep(step_index=0, content="Check exhibit", facts_used=selected)],
        )

    assert pipeline.process([fact], KNOWN - TICK, trace_for) == ([], None)
    assert calls == []
    kept, checked = pipeline.process([fact], KNOWN, trace_for)
    assert kept == [fact]
    assert calls == [kept]
    assert checked is not None and checked.satisfied


def test_mixing_a_gated_branch_cannot_bypass_a_version_constraint():
    with pytest.raises(ValueError, match="outside"):
        EnsembleDecay([gated(), TTLDecay(default_ttl=None)], weights=[1, 1])


@pytest.mark.parametrize("bad_score", [-1.0, 0.7, float("nan"), float("inf"), True])
def test_backend_output_must_be_finite_and_source_bounded(bad_score):
    class BadBackend(DecayFunction):
        def compute(self, fact, query_time):
            return bad_score

        def compute_batch(self, facts, query_time):
            return [bad_score] * len(facts)

    gate = gated(backend=BadBackend())
    with pytest.raises(ValueError):
        gate.compute(record(), KNOWN)

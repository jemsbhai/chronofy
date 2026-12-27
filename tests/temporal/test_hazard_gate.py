"""Synthetic software checks for the forecast landmark and per-endpoint hard gates."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from itertools import product
from zoneinfo import ZoneInfo

import pytest

from chronofy import TemporalFact
from chronofy.temporal import TemporalWindow, TTLDecay
from chronofy.temporal.hazard import (
    ContextualHazard,
    FeatureSnapshot,
    HazardEnsemble,
    LocalHazard,
    Observation,
)

K = datetime(2025, 1, 2, 12, 0, 0, 123000, tzinfo=timezone.utc)
MS = timedelta(milliseconds=1)
HOUR = timedelta(hours=1)
Q = 0.36


def _model(boundary_ms: int = 3_600_000) -> ContextualHazard:
    # Three zero logits give survival 1/2, 1/4 and 1/8 even with unequal bin widths.
    declaration = {
        "schema": "chronofy.hazard",
        "version": 1,
        "model_id": "shelf_v1",
        "event": "replacement",
        "frozen_at": "2025-01-01T00:00:00.000Z",
        "feature_schema": {
            "name": "shelf",
            "version": 1,
            "fields": [
                {"name": "recent", "kind": "count", "unit": "issues", "center": 0, "scale": 1}
            ],
        },
        "intervals": [
            {"end_ms": boundary_ms + delta, "intercept": 0, "weights": [0]} for delta in (-1, 0, 1)
        ],
    }
    return ContextualHazard.from_json(json.dumps(declaration))


def _snapshot(
    model: ContextualHazard,
    at: datetime = K,
    observed: datetime = K - HOUR,
    available: datetime = K,
) -> FeatureSnapshot:
    return FeatureSnapshot(
        feature_schema=model.feature_schema,
        version_id="v1",
        as_of=at,
        values={
            "recent": Observation(
                value=2,
                observed_at=observed,
                available_at=available,
                source="catalog",
                reference="fixture://x",
            )
        },
    )


def _fact(
    observed: datetime = K - HOUR, published: datetime | None = K, quality: float = Q
) -> TemporalFact:
    return TemporalFact(
        content="The display is in the atrium.",
        source="catalog",
        fact_type="schedule",
        timestamp=observed,
        publication_timestamp=published,
        source_quality=quality,
        metadata={"version_id": "v1"},
    )


def _assert_scores(scores: tuple[float, ...], live: int, quality: float = Q) -> None:
    """Require exact zeros past the first closed gate, even for tiny positive q."""
    assert isinstance(scores, tuple) and len(scores) == 3
    for i, score in enumerate(scores):
        if i < live and quality > 0:
            assert score == pytest.approx(quality / 2 ** (i + 1), rel=1e-13, abs=0)
        else:
            assert score == 0.0


@pytest.mark.parametrize("offset", [-MS, timedelta(0), MS])
def test_observation_publication_and_start_boundaries_at_landmark(offset):
    model = _model()
    snap = _snapshot(model)
    at = K + offset
    expected = 3 if at <= K else 0
    open_window = TemporalWindow(K - HOUR, None, K - HOUR)
    _assert_scores(model.score(snap, _fact(at, None), open_window), expected)
    _assert_scores(model.score(snap, _fact(published=at), open_window), expected)
    # An ineligible version at K cannot come into existence inside the forecast.
    _assert_scores(model.score(snap, _fact(), TemporalWindow(at, None, K)), expected)
    _assert_scores(model.score(snap, _fact(), TemporalWindow(K, None, at)), expected)


@pytest.mark.parametrize("cutoff", ["withdrawn_at", "known_until"])
@pytest.mark.parametrize("offset", [-MS, timedelta(0), MS, HOUR])
def test_end_of_knowledge_applies_at_landmark_not_horizon(cutoff, offset):
    model = _model()
    window = TemporalWindow(K - HOUR, None, K - HOUR, **{cutoff: K + offset})
    fact = _fact()
    scores = model.score(_snapshot(model), fact, window)
    if offset <= timedelta(0):
        _assert_scores(scores, 0)
    else:
        # A later disclosure leaves the original forecast intact, including
        # endpoints past disclosure. A fresh snapshot at disclosure is closed.
        _assert_scores(scores, 3)
        _assert_scores(model.score(_snapshot(model, K + offset), fact, window), 0)
        assert model.score(_snapshot(model), fact, window) == scores


def test_hard_gate_intersection_and_no_resurrection():
    model = _model()
    snap, fact = _snapshot(model), _fact()
    # Count surviving endpoints independently for the exclusive valid-time
    # end and the typed TTL. Knowledge boundaries stay pinned to K.
    cuts = ((-1, 0), (0, 1), (1, 2), (2, 3))
    for (end_ms, valid), (ttl_ms, fresh), withdrawn, until in product(
        cuts, cuts, (K, K + MS), (K, K + MS)
    ):
        window = TemporalWindow(K - HOUR, K + HOUR + end_ms * MS, K - HOUR, until, withdrawn)
        ttl = TTLDecay(None, {"schedule": 7200 + ttl_ms / 1000}, "seconds")
        live = min(valid, fresh) if K < min(withdrawn, until) else 0
        _assert_scores(model.score(snap, fact, window, ttl=ttl), live)


@pytest.mark.parametrize("q", [0.0, 1e-20, Q, 1.0])
def test_source_quality_once_with_and_without_typed_ttl(q):
    model = _model()
    snap = _snapshot(model)
    fact = _fact(quality=q)
    window = TemporalWindow(K - HOUR, None, K)
    _assert_scores(model.score(snap, fact, window), 3, q)
    for duration, live in ((0, 0), (1, 0), (2, 1), (None, 3)):
        # Observation is one hour before K. The TTL clock never restarts at K.
        ttl = TTLDecay(0, {"schedule": duration}, "hours")
        _assert_scores(model.score(snap, fact, window, ttl=ttl), live, q)
    assert fact.source_quality == q
    assert fact.metadata == {"version_id": "v1"}


def test_exact_fractional_day_gate_at_millisecond_boundary():
    model = _model(302_400)
    window = TemporalWindow(K, None, K)
    ttl = TTLDecay(None, {"schedule": 0.0035}, "days")
    _assert_scores(model.score(_snapshot(model), _fact(K), window, ttl=ttl), 1)


def test_fold_uses_elapsed_milliseconds_across_the_repeated_hour():
    zone = ZoneInfo("America/New_York")
    first = datetime(2025, 11, 2, 1, 30, tzinfo=zone, fold=0)
    second = first.replace(fold=1)
    model = _model()
    snap = _snapshot(model, first, first, first)
    fact = _fact(first, first)
    window = TemporalWindow(first, second, first)
    _assert_scores(model.score(snap, fact, window), 1)
    ttl = TTLDecay(1, time_unit="hours")
    _assert_scores(model.score(snap, fact, TemporalWindow(first, None, first), ttl=ttl), 1)


@pytest.mark.parametrize("metadata", [{}, {"version_id": None}, {"version_id": "v2"}])
@pytest.mark.parametrize("withdrawn", [None, K])
def test_snapshot_must_bind_exact_version_before_scoring(metadata, withdrawn):
    model = _model()
    record = _fact().model_copy(update={"metadata": metadata})
    window = TemporalWindow(K - HOUR, None, K, withdrawn_at=withdrawn)
    with pytest.raises((TypeError, ValueError)):
        model.score(_snapshot(model), record, window)


@pytest.mark.parametrize(
    "name",
    [
        "as_of",
        "observed_at",
        "available_at",
        "timestamp",
        "publication_timestamp",
        "valid_from",
        "valid_to",
        "known_from",
        "known_until",
        "withdrawn_at",
    ],
)
@pytest.mark.parametrize("invalid", ["submillisecond", "naive"])
def test_nonportable_dates_cannot_be_silently_coerced(name, invalid):
    model = _model()
    if invalid == "naive":
        earlier, later = (K - MS).replace(tzinfo=None), (K + MS).replace(tzinfo=None)
    else:
        earlier, later = K - timedelta(microseconds=1), K + timedelta(microseconds=1)
    bounds = {"valid_from": K - HOUR, "valid_to": K + HOUR, "known_from": K - HOUR}
    with pytest.raises(ValueError):
        snap = _snapshot(
            model,
            at=later if name == "as_of" else K,
            observed=earlier if name == "observed_at" else K - HOUR,
            available=earlier if name == "available_at" else K,
        )
        fact = _fact(
            earlier if name == "timestamp" else K - HOUR,
            earlier if name == "publication_timestamp" else K,
        )
        if name in ("valid_from", "known_from"):
            bounds[name] = earlier
        if name in ("valid_to", "known_until", "withdrawn_at"):
            bounds[name] = later
        model.score(snap, fact, TemporalWindow(**bounds))


def test_late_feature_is_not_admitted_by_later_horizon():
    model = _model()
    with pytest.raises(ValueError):
        snap = _snapshot(model, available=K + MS)
        model.score(snap, _fact(), TemporalWindow(K, None, K))


@pytest.mark.parametrize(
    "update",
    [
        {"source_quality": float("nan")},
        {"source_quality": float("inf")},
        {"source_quality": -0.1},
        {"source_quality": 1.1},
        {"source_quality": True},
        {"fact_type": None},
        {"fact_type": " "},
    ],
)
def test_invalid_fact_cannot_select_an_invariant_fallback(update):
    model = _model()
    bad = _fact().model_copy(update=update)
    ttl = TTLDecay(None, {"schedule": 0})
    with pytest.raises(ValueError):
        model.score(_snapshot(model), bad, TemporalWindow(K, None, K), ttl=ttl)


def test_callbacks_only_receive_endpoints_in_the_admitted_prefix():
    logistic = _model()
    snap = _snapshot(logistic)
    calls = []

    def half_risk(values, end_ms):
        assert values == (2,)
        calls.append(end_ms)
        return 0.5

    local = LocalHazard(
        model_id="local",
        event=logistic.event,
        frozen_at=logistic.frozen_at,
        feature_schema=logistic.feature_schema,
        ends_ms=logistic.ends_ms,
        callback=half_risk,
    )
    mixture = HazardEnsemble("combined", (logistic, local), (1.0, 2.0))
    eligible = TemporalWindow(K - HOUR, None, K)
    for model in (local, mixture):
        for window, ttl, quality, live in (
            (eligible, None, 0.0, 0),
            (TemporalWindow(K, None, K, withdrawn_at=K), None, Q, 0),
            (TemporalWindow(K + MS, None, K), None, Q, 0),
            (eligible, TTLDecay(0), Q, 0),
            (eligible, TTLDecay(None, {"schedule": 2}, "hours"), Q, 1),
            (TemporalWindow(K, K + HOUR + MS, K), None, Q, 2),
            (TemporalWindow(K, None, K, withdrawn_at=K + MS), None, Q, 3),
        ):
            calls.clear()
            scores = model.score(snap, _fact(quality=quality), window, ttl=ttl)
            assert calls == list(logistic.ends_ms[:live])
            _assert_scores(scores, live, quality)


def test_freeze_is_inclusive_and_does_not_shift_to_horizon():
    model = _model()
    freeze = model.frozen_at
    observed = freeze - 2 * MS
    available = freeze - MS
    fact = _fact(observed, available)
    window = TemporalWindow(observed, None, available)
    with pytest.raises(ValueError, match="freeze"):
        model.score(_snapshot(model, available, observed, available), fact, window)
    _assert_scores(model.score(_snapshot(model, freeze, observed, available), fact, window), 3)


def test_last_representable_endpoint_and_one_millisecond_beyond():
    model = _model()
    last = datetime.max.replace(microsecond=999000, tzinfo=timezone.utc)
    at = last - timedelta(milliseconds=model.ends_ms[-1])
    window = TemporalWindow(K, None, K)
    _assert_scores(model.score(_snapshot(model, at), _fact(), window), 3)
    with pytest.raises(ValueError):
        model.score(_snapshot(model, at + MS), _fact(), window)

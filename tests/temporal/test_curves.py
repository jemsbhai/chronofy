"""Boundary and regression tests for the additive extension."""

from datetime import datetime, timedelta, timezone
from math import inf, nan, ulp
from sys import float_info

import pytest

from chronofy import (
    DecayFunction,
    ExponentialDecay,
    HalfLifeDecay,
    LinearDecay,
    PowerLawDecay,
    TemporalFact,
    WeibullDecay,
    validate_decay_function,
)
from chronofy.temporal import DecayRegistry, EnsembleDecay, TTLDecay

AT = datetime(2024, 1, 1, tzinfo=timezone.utc)
US = timedelta(microseconds=1)
BAD = [nan, inf, -inf, -0.01, True, False, "3", [], {}, 10**400]


def item(kind="notice", q=0.6, at=AT):
    return TemporalFact(content="Library schedule", timestamp=at, source_quality=q, fact_type=kind)


@pytest.mark.parametrize("unit,seconds", [("seconds", 1), ("hours", 3600), ("days", 86400)])
def test_explicit_step_half_open_and_typed_overrides(unit, seconds):
    decay = TTLDecay(default_ttl=1, ttl={"short": 0.5, "fixed": None, "empty": 0}, time_unit=unit)
    facts = [item(k) for k in ("unknown", "short", "fixed", "empty")]
    half = timedelta(seconds=seconds / 2)
    assert decay.compute_batch(facts, AT - US) == [0] * 4
    assert decay.compute_batch(facts, AT) == [0.6, 0.6, 0.6, 0]
    assert decay.compute_batch(facts, AT + half - US) == [0.6, 0.6, 0.6, 0]
    assert decay.compute_batch(facts, AT + half) == [0.6, 0, 0.6, 0]
    assert decay.compute_batch(facts, AT + 2 * half) == [0, 0, 0.6, 0]
    assert decay.compute_batch(facts, AT + 2 * half + US) == [0, 0, 0.6, 0]
    assert decay.get_beta("short") is None
    assert validate_decay_function(decay) is decay


@pytest.mark.parametrize(
    "duration,ticks",
    [(ulp(0.0), 1), (0.000001, 1), (0.00000101, 2), (0.29, 290000), (0.1, 100000)],
)
def test_first_representable_tick(duration, ticks):
    ttl = TTLDecay(duration, time_unit="seconds")
    assert ttl.compute(item(), AT + (ticks - 1) * US) == 0.6
    assert ttl.compute(item(), AT + ticks * US) == 0


def test_huge_finite_duration_and_invariance():
    for ttl in (TTLDecay(float_info.max), TTLDecay(None)):
        assert ttl.compute(item(), datetime.max.replace(tzinfo=timezone.utc)) == 0.6
        assert ttl.compute(item(q=0), AT) == 0
        assert ttl.compute_batch([], AT) == []


@pytest.mark.parametrize("bad", BAD)
def test_invalid_ttl_and_weights_fail_at_construction(bad):
    with pytest.raises(ValueError):
        TTLDecay(bad)
    with pytest.raises(ValueError):
        TTLDecay(1, {"schedule": bad})
    with pytest.raises(ValueError):
        EnsembleDecay([TTLDecay(1)], [bad])
    with pytest.raises(ValueError):
        EnsembleDecay([TTLDecay(1)], [1], {"schedule": [bad]})


@pytest.mark.parametrize("unit", ["minutes", "day", "Days", 60, None, [], {}])
def test_units_fail_closed(unit):
    with pytest.raises(ValueError):
        TTLDecay(10, time_unit=unit)


@pytest.mark.parametrize("value", [{"": 1}, {1: 3}, {" ": None}, [], False, 3])
def test_invalid_parameter_maps(value):
    with pytest.raises(ValueError):
        TTLDecay(1, value)
    with pytest.raises(ValueError):
        EnsembleDecay([TTLDecay(1)], [1], value)


@pytest.mark.parametrize("vector", [[], [0, 0], [1], [1, 2, 3], "10", b"10", None, {0: 1}])
def test_invalid_vectors(vector):
    parts = [TTLDecay(0), TTLDecay(None)]
    with pytest.raises(ValueError):
        EnsembleDecay(parts, vector)
    with pytest.raises(ValueError):
        EnsembleDecay(parts, [1, 1], {"news": vector})


def test_components_and_weight_snapshot():
    with pytest.raises(ValueError):
        EnsembleDecay([], [])
    with pytest.raises(TypeError):
        EnsembleDecay([object()], [1])
    mix = EnsembleDecay([TTLDecay(0), TTLDecay(None)], [3, 1], {"notice": [0, 1]})
    assert mix.weights_for("other") == (0.75, 0.25)
    assert mix.weights_for("notice") == (0, 1)
    assert mix.get_beta("notice") is None
    assert validate_decay_function(mix) is mix


@pytest.mark.parametrize("bad", [*BAD, 1.1, None])
def test_recheck_mutated_or_unvalidated_facts(bad):
    malformed = item().model_copy(update={"source_quality": bad})
    for curve in (TTLDecay(2), EnsembleDecay([LinearDecay()], [1])):
        with pytest.raises(ValueError):
            curve.compute(malformed, AT)
        with pytest.raises(ValueError):
            curve.compute_batch([item(), malformed], AT)


def test_legacy_naive_pairs_ok_but_mixed_awareness_rejected():
    naive = AT.replace(tzinfo=None)
    for curve in (TTLDecay(2), EnsembleDecay([LinearDecay()], [1])):
        assert curve.compute(item(at=naive), naive) == 0.6
        with pytest.raises(ValueError):
            curve.compute(item(), naive)
        with pytest.raises(ValueError):
            curve.compute(item(at=naive), AT)
        with pytest.raises(ValueError):
            curve.compute_batch([], None)


@pytest.mark.parametrize(
    "name,cls",
    [
        ("linear", LinearDecay),
        ("exponential", ExponentialDecay),
        ("half_life", HalfLifeDecay),
        ("power_law", PowerLawDecay),
        ("weibull", WeibullDecay),
    ],
)
def test_positive_age_same_as_builtin_and_legacy_floor_intact(name, cls):
    legacy = cls()
    extension = DecayRegistry().build({"name": name, "version": 1, "params": {}})
    facts = [item(), item("general", 1), item("fixed", 0)]
    for days in [0, 1, 12, 365, 3000]:
        cutoff = AT + timedelta(days=days)
        expected = legacy.compute_batch(facts, cutoff)
        assert extension.compute_batch(facts, cutoff) == pytest.approx(expected)
        assert EnsembleDecay([legacy], [1]).compute_batch(facts, cutoff) == pytest.approx(expected)
    assert item().age_at(AT - US) == 0
    assert legacy.compute(item(), AT - US) == 0.6
    assert extension.compute(item(), AT - US) == 0
    assert extension.get_beta("notice") == legacy.get_beta("notice")


def test_skip_backend_with_no_weight_zero_quality_or_future():
    class MustSkip(DecayFunction):
        def compute(self, fact, query_time):
            pytest.fail("unexpected evaluation")

        def compute_batch(self, facts, query_time):
            pytest.fail("unexpected batch evaluation")

    mix = EnsembleDecay([MustSkip(), TTLDecay(None)], [1, 1], {"notice": [0, 1]})
    assert mix.compute(item(), AT) == 0.6
    assert mix.compute(item("book", 0), AT) == 0
    assert mix.compute(item("book"), AT - US) == 0

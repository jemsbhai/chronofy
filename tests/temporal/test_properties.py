"""Algebraic and time-resolution checks on software fixtures only."""

from datetime import datetime, timedelta, timezone
from fractions import Fraction
from math import ulp
from sys import float_info
from zoneinfo import ZoneInfo

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from chronofy import DecayFunction, HalfLifeDecay, LinearDecay, TemporalFact
from chronofy.temporal import DecayRegistry, EnsembleDecay, TTLDecay

EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
CHECK = settings(derandomize=True, max_examples=100, deadline=None)
WEIGHT = st.integers(0, 10_000)
QUALITY = st.integers(0, 1000).map(lambda n: n / 1000)


def fact(q, kind="notice", start=EPOCH):
    return TemporalFact(content="Library hours", timestamp=start, source_quality=q, fact_type=kind)


@CHECK
@given(
    q=QUALITY,
    weights=st.tuples(WEIGHT, WEIGHT, WEIGHT).filter(any),
    age=st.integers(0, 500),
    step=st.integers(0, 500),
    scale=st.integers(1, 100_000),
)
def test_convex_monotone_composition_invariant_to_order_and_weight_scale(
    q, weights, age, step, scale
):
    parts = [TTLDecay(default_ttl=5), HalfLifeDecay(default_half_life=2), LinearDecay()]
    mix = EnsembleDecay(parts, list(weights))
    flipped = EnsembleDecay(parts[::-1], [scale * w for w in weights[::-1]])
    record = fact(q)
    at = EPOCH + timedelta(hours=age)
    raw = [curve.compute(fact(1), at) for curve in parts]
    expected = q * sum(w * score for w, score in zip(weights, raw, strict=True)) / sum(weights)
    actual = mix.compute(record, at)
    assert 0 <= mix.compute(record, at + timedelta(hours=step)) <= actual <= q
    assert actual == pytest.approx(expected, rel=2e-15, abs=0)
    assert flipped.compute(record, at) == pytest.approx(actual, rel=2e-15, abs=0)
    assert record.source_quality == q


@CHECK
@given(q=QUALITY, x=WEIGHT, y=st.integers(1, 10_000), z=WEIGHT, age=st.integers(0, 20))
def test_weighted_grouping_reproduces_flat_mixture_without_compounding_quality(q, x, y, z, age):
    a = TTLDecay(default_ttl=2, ttl={"guide": None})
    b, c = HalfLifeDecay(default_half_life=4), LinearDecay()
    nested = EnsembleDecay([EnsembleDecay([a, b], [x, y]), c], [x + y, z])
    flat = EnsembleDecay([a, b, c], [x, y, z])
    records = [fact(q), fact(q, "guide"), fact(1), fact(0), fact(q)]
    at = EPOCH + timedelta(days=age)
    scores = nested.compute_batch(records, at)
    assert scores == [nested.compute(item, at) for item in records]
    assert scores == pytest.approx(flat.compute_batch(records, at), rel=2e-15, abs=0)
    assert scores[0] == pytest.approx(q * scores[2], rel=2e-15, abs=0)
    assert scores[3] == 0


@pytest.mark.parametrize(
    "keep, drop",
    [
        (float_info.max, float_info.max),
        (float_info.max / 2, float_info.max),
        (ulp(0.0), ulp(0.0) * 2),
        (float_info.min, 0.5),
        (0.0, ulp(0.0)),
    ],
)
def test_finite_extreme_weights_match_exact_ratio(keep, drop):
    mix = EnsembleDecay([TTLDecay(default_ttl=None), TTLDecay(default_ttl=0)], [keep, drop])
    expected = float(Fraction(keep) / (Fraction(keep) + Fraction(drop)))
    assert mix.compute(fact(1), EPOCH) == pytest.approx(expected, rel=2e-15, abs=0)


def test_caller_mutation_cannot_change_composition_or_type_routing():
    limits = {"guide": None}
    curves = [TTLDecay(default_ttl=0, ttl=limits), TTLDecay(default_ttl=None)]
    weights = [1, 3]
    routing = {"guide": [1, 0], "notice": [3, 1]}
    mix = EnsembleDecay(curves, weights, weights_by_type=routing)
    limits["guide"] = 0
    curves.reverse()
    weights.reverse()
    routing["notice"].reverse()
    routing.clear()
    records = [fact(0.8, "guide"), fact(0.8), fact(0.8, "other")]
    assert mix.compute_batch(records, EPOCH) == pytest.approx([0.8, 0.2, 0.6])


class UnitOnly(DecayFunction):
    """The component must be inactive for guides and see unit quality otherwise."""

    def compute(self, fact, query_time):
        if fact.content == "Library hours":
            assert fact.fact_type != "guide"
            assert fact.source_quality == 1
        return 0.5 * fact.source_quality

    def compute_batch(self, facts, query_time):
        return [self.compute(item, query_time) for item in facts]


def test_zero_weight_excludes_evaluation_and_nested_components_see_unit_quality():
    inner = EnsembleDecay([UnitOnly(), TTLDecay(default_ttl=None)], [1, 1])
    outer = EnsembleDecay([inner, TTLDecay(default_ttl=None)], [1, 0], {"guide": [0, 1]})
    assert outer.compute_batch([fact(0.4), fact(0.4, "guide")], EPOCH) == pytest.approx([0.3, 0.4])


@CHECK
@given(days=st.integers(1, 2_000_000), offset=st.integers(-1, 1))
def test_integer_unit_equivalence_at_microsecond_resolution(days, offset):
    # Float total_seconds() loses individual ticks on long intervals.
    at = EPOCH + timedelta(days=days, microseconds=offset)
    for unit, factor in [("days", 1), ("hours", 24), ("seconds", 86400)]:
        curve = TTLDecay(default_ttl=days * factor, time_unit=unit)
        assert curve.compute(fact(0.7), at) == (0.7 if offset < 0 else 0)


def test_spring_forward_elapsed_time_is_independent_of_timestamp_representation():
    zone = ZoneInfo("America/New_York")
    before = datetime(2024, 3, 10, 1, 30, tzinfo=zone)
    after = datetime(2024, 3, 10, 3, 30, tzinfo=zone)
    ttl = TTLDecay(default_ttl=1.5, time_unit="hours")
    mix = EnsembleDecay([ttl, HalfLifeDecay(default_half_life=1, time_unit="hours")], [1, 1])
    for start in [before, before.astimezone(timezone.utc)]:
        for end in [after, after.astimezone(timezone.utc)]:
            assert ttl.compute(fact(0.8, start=start), end) == 0.8
            assert mix.compute(fact(0.8, start=start), end) == pytest.approx(0.6)


@pytest.mark.parametrize(
    "curve, age_days, weights",
    [
        (TTLDecay(default_ttl=None), 0, [1, 9, 0]),
        (HalfLifeDecay(default_half_life=1), 1074, [1, 1, 0]),
    ],
)
def test_identical_active_components_preserve_exact_score(curve, age_days, weights):
    # The third curve is inactive and must not widen the convex hull.
    mix = EnsembleDecay([curve, curve, TTLDecay(default_ttl=0)], weights)
    item = fact(1)
    at = EPOCH + timedelta(days=age_days)
    expected = curve.compute(item, at)
    assert expected > 0
    assert mix.compute(item, at) == expected
    assert mix.compute_batch([item], at) == [expected]


def test_registered_callback_sees_unit_quality_for_probes_and_nested_evaluation():
    def multiplier(record, at):
        assert record.source_quality == 1
        return 0.25

    registry = DecayRegistry()
    registry.register_function("quarter", 1, multiplier)
    curve = registry.build({"name": "quarter", "version": 1, "params": {}})
    inner = EnsembleDecay([curve, TTLDecay(default_ttl=None)], [2, 1])
    outer = EnsembleDecay([inner, curve], [1, 1])
    item = fact(0.8)
    assert curve.compute(item, EPOCH) == 0.2
    assert outer.compute_batch([item, fact(0)], EPOCH) == pytest.approx([0.3, 0])
    assert item.source_quality == 0.8

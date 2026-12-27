"""Synthetic precision regressions for products and rare surviving mass."""

from datetime import datetime, timezone
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

from chronofy import TemporalFact
from chronofy.temporal import TemporalWindow, TTLDecay
from chronofy.temporal.hazard import (
    ContextualHazard,
    Feature,
    FeatureSchema,
    FeatureSnapshot,
    HazardEnsemble,
    LocalHazard,
    LogisticInterval,
    NoSupport,
    Observation,
)

K = datetime(2025, 1, 1, tzinfo=timezone.utc)
SCHEMA = FeatureSchema("items", 1, (Feature("a", "real", "items"), Feature("b", "real", "items")))
FACT = TemporalFact(
    content="Edition", timestamp=K, source_quality=0.5, metadata={"version_id": "v"}
)
WINDOW = TemporalWindow(K, None, K)
TTL = TTLDecay(0.003, time_unit="seconds")


def snapshot(a=0, b=0):
    values = {
        k: Observation(x, K, K, "catalog", "fixture://items") for k, x in (("a", a), ("b", b))
    }
    return FeatureSnapshot(SCHEMA, "v", K, values)


def logistic(bias, weights=(0, 0)):
    rows = (LogisticInterval(1, bias, weights), LogisticInterval(3, 0, (0, 0)))
    return ContextualHazard("model", "change", K, SCHEMA, rows)


def oracle(z):
    with localcontext() as context:
        context.prec = 80
        odds = Decimal(z).exp()
        return float(odds / (1 + odds)), float(1 / (1 + odds))


@pytest.mark.parametrize("n,step,sign", [(2**30, 1, 1), (2**39, 1, -1), (2**30, 0.5, 1)])
def test_product_residual_across_opposite_terms(n, step, sign):
    # (n + step)**2 - n*(n + 2*step) is exactly step**2.
    h, s = oracle(sign * step**2)
    a, b = n + step, n
    x, y = sign * a, -sign * (n + 2 * step)
    for model, values in (
        (logistic(0, (x, y)), snapshot(a, b)),
        (logistic(0, (y, x)), snapshot(b, a)),
    ):
        forecast = model.predict(values)
        assert forecast.hazards[0] == pytest.approx(h, rel=2e-15, abs=0)
        assert forecast.survival == pytest.approx((s, s / 2), rel=2e-15, abs=0)


@pytest.mark.parametrize("z", [36, 37, 38, 100, 745])
def test_logistic_complement_survives_rounding(z):
    model, values = logistic(z), snapshot()
    h, s = oracle(z)
    f = model.predict(values)
    assert f.hazards[0] == h
    assert f.survival == pytest.approx((s, s / 2), rel=2e-14, abs=0)
    assert f.conditional(0, 1) == f.survival[0]
    assert f.conditional(1, 3) == 0.5
    assert model.score(values, FACT, WINDOW, TTL) == pytest.approx((s / 2, 0), rel=2e-14, abs=0)


@pytest.mark.parametrize("bits", [52, 53, 54, 70])
def test_pooled_complements(bits):
    a = LocalHazard("first", "change", K, SCHEMA, (1, 3), lambda raw, t: int(t == 1))
    b = LocalHazard("second", "change", K, SCHEMA, (1, 3), lambda raw, t: int(t == 3))
    model = HazardEnsemble("pool", (a, b), (1, 2**-bits))
    small = Fraction(1, 2**bits + 1)
    large = 1 - small
    f = model.predict(snapshot())
    assert f.hazards[0] == float(large)
    assert f.hazards[1] == pytest.approx(float(small), rel=1e-15, abs=0)
    assert f.survival == pytest.approx((float(small), float(small * large)), rel=2e-14, abs=0)
    assert f.conditional(1, 3) == float(large)
    scores = model.score(snapshot(), FACT, WINDOW, TTL)
    assert scores == pytest.approx((float(small / 2), 0), rel=2e-14, abs=0)


def test_true_absorption_and_underflow_still_close_support():
    exact = LocalHazard("certain", "change", K, SCHEMA, (1, 3), lambda raw, t: int(t == 1))
    for model in (exact, logistic(746)):
        f = model.predict(snapshot())
        assert f.survival == (0, 0)
        with pytest.raises(NoSupport):
            f.conditional(1, 3)


def test_pool_preserves_logistic_tail_even_when_reported_hazard_is_one():
    exact = LocalHazard("certain", "change", K, SCHEMA, (1, 3), lambda raw, t: int(t == 1))
    model = HazardEnsemble("pool", (logistic(38), exact), (1, 1))
    _, s = oracle(38)
    f = model.predict(snapshot())
    assert f.survival == pytest.approx((s / 2, 3 * s / 8), rel=2e-14, abs=0)
    assert f.conditional(1, 3) == 0.75

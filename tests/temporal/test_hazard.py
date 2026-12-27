"""Synthetic API checks independent of the survival fitter or empirical studies."""

import json
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from itertools import accumulate
from math import exp, inf, log, nextafter, prod

import pytest

from chronofy import TemporalFact
from chronofy.temporal import EnsembleDecay, TemporalWindow, TTLDecay
from chronofy.temporal.hazard import (
    ContextualHazard,
    Feature,
    FeatureSchema,
    FeatureSnapshot,
    Forecast,
    HazardEnsemble,
    LocalHazard,
    LogisticInterval,
    NoSupport,
    Observation,
)

K = datetime(2025, 1, 1, tzinfo=timezone.utc)
MS = timedelta(milliseconds=1)
SCHEMA = FeatureSchema(
    "catalog",
    2,
    (
        Feature("recent", "count", "issues", 2, 2),
        Feature("flagged", "flag", "binary"),
        Feature("offset", "real", "hours", 3, 4),
    ),
)
MODEL = ContextualHazard(
    "catalog_logit",
    "replacement",
    K,
    SCHEMA,
    (
        LogisticInterval(1, 0, (1, -2, -1)),
        LogisticInterval(4, log(3), (0, 0, 0)),
        LogisticInterval(1000, -log(3), (0, 0, 0)),
    ),
)
WIRE = MODEL.to_json()


def obs(value):
    return Observation(value, K - MS, K, "catalog", "fixture://version-history")


def snap(**changes):
    values = dict(recent=obs(4), flagged=obs(True), offset=obs(-1.0))
    values.update(changes)
    return FeatureSnapshot(SCHEMA, "item/v1", K, values)


def local(fn):
    return LocalHazard("plugin", "replacement", K, SCHEMA, MODEL.ends_ms, fn)


def test_analytic_probabilities_and_named_standardization():
    # Standardized raw vector (1,1,-1) has a zero first logit.
    model = ContextualHazard.from_json(WIRE)
    assert model == MODEL and model.to_json() == WIRE
    forecast = model.predict(snap())
    assert forecast.hazards == pytest.approx((1 / 2, 3 / 4, 1 / 4))
    assert forecast.survival == pytest.approx((1 / 2, 1 / 8, 3 / 32))
    assert forecast.conditional(1, 1000) == pytest.approx(3 / 16)
    assert forecast.conditional(0, 1) == 0.5
    assert forecast.conditional(4, 4) == 1
    # Only the first row depends on the history. No values are inferred.
    shifted = model.predict(snap(flagged=obs(False)))
    assert shifted.hazards[0] == pytest.approx(1 / (1 + exp(-2)))
    assert shifted.hazards[1:] == forecast.hazards[1:]
    assert shifted.survival[-1] < forecast.survival[-1]
    for a, b in [(1, 0), (0, -1), (False, 1), (1, 1.0), (2, 4), (1, 1001), (1, None)]:
        with pytest.raises(ValueError):
            forecast.conditional(a, b)


def test_extreme_signed_terms_cancel_without_erasing_the_intercept():
    schema = FeatureSchema(
        "wide",
        1,
        tuple(Feature(f"x{i}", "real", "units", 0, s) for i, s in enumerate((1e-12, 1e-6) * 2)),
    )
    model = ContextualHazard(
        "wide_logit",
        "replacement",
        K,
        schema,
        (
            LogisticInterval(1, 1, (1e12, 1, -1e12, -1)),
            LogisticInterval(2, -1e12, (0,) * 4),
            LogisticInterval(3, 1e12, (0,) * 4),
            LogisticInterval(4, -1e12, (0,) * 4),
        ),
    )
    values = FeatureSnapshot(schema, "item", K, {f.name: obs(1e12) for f in schema.fields})
    forecast = model.predict(values)
    p = 1 / (1 + exp(-1))
    assert forecast.hazards == (p, 0, 1, 0)
    assert forecast.survival == pytest.approx((1 - p, 1 - p, 0, 0))
    for end in (3, 4):
        with pytest.raises(NoSupport):
            forecast.conditional(3, end)


def test_tiny_and_underflowed_prefixes_are_distinct():
    # 2**(-1074) is the smallest positive binary64 value. The next halving
    # beyond this tail must not make conditional survival undefined early.
    tiny = Forecast(tuple(range(1, 24)), (1 - 2**-50,) * 21 + (1 - 2**-24, 0.75))
    assert tiny.survival[-2:] == (nextafter(0, 1), 0)
    assert tiny.conditional(22, 23) == 0.25
    with pytest.raises(NoSupport):
        tiny.conditional(23, 23)
    # Repeated tiny hazards must accumulate even when 1 - h rounds to 1.
    small = Forecast(tuple(range(1, 257)), (2**-56,) * 256)
    assert small.survival[-1] == pytest.approx(1 - 2**-48, abs=1e-16, rel=0)


def test_monotone_products_and_conditional_grid():
    for ps in ((0, 1, 0, 1), (0.125, 0.875, 0.5, 0), (0.002, 0.1, 0.98765, 0.25)):
        f = Forecast((3, 5, 15, 100), ps)
        levels = (1, *f.survival)
        assert levels == tuple(sorted(levels, reverse=True))
        assert f.survival == pytest.approx(
            tuple(accumulate((1 - p for p in ps), lambda x, y: x * y))
        )
        for i, a in enumerate((0, *f.ends_ms)):
            for j, b in enumerate((0, *f.ends_ms)):
                if i <= j and levels[i]:
                    assert f.conditional(a, b) == pytest.approx(prod(1 - p for p in ps[i:j]))


def test_detachment_nested_freeze_and_exact_snapshot_binding():
    fields = list(SCHEMA.fields)
    schema = FeatureSchema("catalog", 2, fields)
    rows = list(MODEL.intervals)
    weights = list(rows[0].weights)
    rows[0] = replace(rows[0], weights=weights)
    model = replace(MODEL, feature_schema=schema, intervals=rows)
    incoming = dict(snap().values)
    x = FeatureSnapshot(schema, "item/v1", K, incoming)
    fields.clear()
    rows.clear()
    weights.clear()
    incoming.clear()
    assert x == snap() and model.to_json() == WIRE
    with pytest.raises(TypeError):
        x.values["recent"] = obs(100)
    with pytest.raises(FrozenInstanceError):
        x.values["recent"].value = 100
    with pytest.raises(FrozenInstanceError):
        model.intervals[0].intercept = 10
    with pytest.raises(FrozenInstanceError):
        model.predict(x).survival = ()
    for schema in (
        replace(SCHEMA, name="other"),
        replace(SCHEMA, version=3),
        replace(SCHEMA, fields=SCHEMA.fields[::-1]),
        replace(SCHEMA, fields=(replace(SCHEMA.fields[0], unit="hours"), *SCHEMA.fields[1:])),
        replace(SCHEMA, fields=(replace(SCHEMA.fields[0], scale=3), *SCHEMA.fields[1:])),
    ):
        with pytest.raises(ValueError):
            MODEL.predict(replace(x, feature_schema=schema))


@pytest.mark.parametrize(
    "field,value",
    [
        ("recent", 2.0),
        ("recent", -1),
        ("recent", True),
        ("recent", 10**12 + 1),
        ("offset", False),
        ("offset", inf),
        ("offset", float("nan")),
        ("offset", -1e13),
        ("offset", None),
        ("offset", "1"),
        ("flagged", 1),
        ("flagged", "true"),
    ],
)
def test_typed_values(field, value):
    with pytest.raises(ValueError):
        snap(**{field: obs(value)})


def test_availability_and_provenance():
    for value in ("", "  ", "a ", " a", "a\nb", "\u0085", "\ufeff", "x" * 257, False):
        with pytest.raises(ValueError):
            replace(obs(1), source=value)
        with pytest.raises(ValueError):
            replace(obs(1), reference=value)
        with pytest.raises(ValueError):
            replace(snap(), version_id=value)
    for bad in (
        None,
        {},
        {"recent": obs(1)},
        dict(snap().values, extra=obs(1)),
        dict(snap().values, flagged=False),
    ):
        with pytest.raises(ValueError):
            replace(snap(), values=bad)
    with pytest.raises(ValueError):
        replace(obs(1), observed_at=K + MS)
    with pytest.raises(ValueError):
        snap(recent=replace(obs(1), available_at=K + MS))
    with pytest.raises(ValueError):
        replace(MODEL, frozen_at=K + MS).predict(snap())
    shifted = K.astimezone(timezone(timedelta(hours=-5)))
    assert replace(MODEL, frozen_at=shifted).to_json() == WIRE
    assert MODEL.predict(replace(snap(), as_of=shifted)) == MODEL.predict(snap())


@pytest.mark.parametrize(
    "path,bad",
    [
        ("schema", "pickle"),
        ("version", True),
        ("version", 1.0),
        ("version", 2),
        ("model_id", "constructor"),
        ("model_id", "mn\n"),
        ("model_id", "a" * 65),
        ("event", "__proto__"),
        ("event", {}),
        ("frozen_at", "2025-01-01T00:00:00Z"),
        ("frozen_at", "2025-01-01T00:00:00.000+00:00"),
        ("frozen_at", "2025-02-29T00:00:00.000Z"),
        ("frozen_at", "0000-01-01T00:00:00.000Z"),
        ("feature_schema", []),
        ("feature_schema.version", 2.0),
        ("feature_schema.version", 0),
        ("feature_schema.version", 2**31),
        ("feature_schema.fields", []),
        ("feature_schema.fields.0.name", "flagged"),
        ("feature_schema.fields.0.kind", "str"),
        ("feature_schema.fields.1.unit", "prototype"),
        ("feature_schema.fields.1.center", True),
        ("feature_schema.fields.1.scale", 1e-13),
        ("feature_schema.fields.1.scale", None),
        ("feature_schema.fields.1.callback", "local"),
        ("intervals", {}),
        ("intervals", []),
        ("intervals.0", []),
        ("intervals.0.end_ms", 0),
        ("intervals.1.end_ms", 1),
        ("intervals.1.end_ms", 1001),
        ("intervals.2.end_ms", 315360000001),
        ("intervals.1.end_ms", 4.0),
        ("intervals.0.end_ms", True),
        ("intervals.0.intercept", float("nan")),
        ("intervals.0.intercept", 1e13),
        ("intervals.2.weights", {}),
        ("intervals.1.weights", [1, 2]),
        ("intervals.0.weights.0", inf),
        ("intervals.0.weights.0", False),
        ("intervals.1.code", "example"),
        ("loader", "unused"),
    ],
)
def test_closed_wire_format(path, bad):
    doc = obj = json.loads(WIRE)
    *prefix, key = path.split(".")
    for part in prefix:
        obj = obj[int(part) if part.isdecimal() else part]
    obj[int(key) if key.isdecimal() else key] = bad
    with pytest.raises(ValueError):
        ContextualHazard.from_json(json.dumps(doc))


def test_json_token_and_size_bounds():
    for bad in (
        WIRE.encode(),
        " " * 2**20 + WIRE,
        WIRE.replace("catalog", "cätalog"),
        WIRE.replace('"version":2', '"version":2,"vers\\u0069on":2'),
        WIRE.replace('"version":2', '"version":2e0'),
        WIRE.replace('"end_ms":1,', '"end_ms":1.0000000000000001,'),
        WIRE.replace('"center":0.0,', ""),
        "[" * 2000 + "]" * 2000,
    ):
        assert bad != WIRE
        with pytest.raises(ValueError):
            ContextualHazard.from_json(bad)
    fields = tuple(Feature("x" + str(i), "count", "units") for i in range(64))
    grid = tuple(LogisticInterval(i + 1, 0, (1.2345678901234567e-27,) * 64) for i in range(256))
    largest = replace(MODEL, feature_schema=replace(SCHEMA, fields=fields), intervals=grid)
    assert ContextualHazard.from_json(largest.to_json()) == largest
    with pytest.raises(ValueError):
        replace(SCHEMA, fields=(*fields, Feature("extra", "real", "units")))
    with pytest.raises(ValueError):
        replace(MODEL, intervals=(*grid, LogisticInterval(257, 0, (1,) * 64)))


@pytest.mark.parametrize(
    "invalid", [True, None, -1e-16, 1.0000000000000002, inf, float("nan"), "0.1"]
)
def test_local_probabilities_are_checked_per_arm(invalid):
    predictor = local(lambda raw, end: invalid)
    with pytest.raises(ValueError):
        predictor.predict(snap())
    with pytest.raises(ValueError):
        HazardEnsemble("blend", (MODEL, predictor), (1, 1)).predict(snap())


def test_local_callbacks_and_ensemble_use_raw_values_and_one_outer_gate():
    def fn(raw, end):
        assert raw == (4, True, -1)
        return {1: 1, 4: 0, 1000: 0.25}[end]

    plugin = local(fn)
    blend = HazardEnsemble("blend", (MODEL, plugin), (1, 3))
    assert blend.weights == (0.25, 0.75)
    f = blend.predict(snap())
    assert f.hazards == pytest.approx((7 / 8, 3 / 16, 1 / 4))
    assert f.survival == pytest.approx((1 / 8, 13 / 128, 39 / 512))
    # This is a hazard pool. A survival mixture would give 1/32 at t=4.
    fact = TemporalFact(
        content="Current edition",
        source="catalog",
        fact_type="issue",
        source_quality=0.5,
        timestamp=K,
        metadata={"version_id": "item/v1"},
    )
    w = TemporalWindow(K, None, K)
    assert blend.score(snap(), fact, w, TTLDecay(1, time_unit="seconds")) == pytest.approx(
        (1 / 16, 13 / 256, 0)
    )
    with pytest.raises(TypeError):
        EnsembleDecay([MODEL], [1])
    with pytest.raises(TypeError):
        HazardEnsemble("mix", (blend,), (1,))
    with pytest.raises(TypeError):
        HazardEnsemble("mix", (TTLDecay(None),), (1,))
    assert not hasattr(blend, "to_json") and not hasattr(plugin, "to_json")


def test_local_preconditions_and_failures():
    def fail(raw, end):
        raise RuntimeError("trusted callback failed")

    plugin = local(fail)
    assert HazardEnsemble("mix", (plugin, MODEL), (0, 1)).predict(snap()) == MODEL.predict(snap())
    with pytest.raises(RuntimeError):
        HazardEnsemble("mix", (plugin, MODEL), (1, 1)).predict(snap())
    for model in (
        replace(plugin, event="damage"),
        replace(plugin, ends_ms=(1,)),
        replace(plugin, feature_schema=replace(SCHEMA, version=3)),
    ):
        with pytest.raises(ValueError):
            HazardEnsemble("mix", (MODEL, model), (1, 1))
    late = replace(plugin, frozen_at=K + MS)
    with pytest.raises(ValueError):
        HazardEnsemble("mix", (MODEL, late), (1, 0)).predict(snap())
    for weights in ((0, 0), (-1, 2), (True, 1), (inf, 1), (1,), (1e-323, 1e12)):
        with pytest.raises(ValueError):
            HazardEnsemble("mix", (MODEL, plugin), weights)

"""Integration tests using fabricated software fixtures only."""

import json
from dataclasses import replace
from datetime import timedelta

import pytest

from chronofy import EpistemicFilter, TemporalFact
from chronofy.temporal import AsOfDecay, DecayRegistry, EnsembleDecay
from chronofy.temporal.adaptive import (
    ConfidenceMap,
    Curve,
    LearnedDecay,
    NoSupport,
    Notice,
    Outcome,
    Query,
    Stamp,
    bounds,
    freeze_chronofy,
)

from .fixtures import cohort, day, evidence


@pytest.fixture(scope="module")
def learned():
    return LearnedDecay.fit(cohort())


def event(kind, when, seen, version="a1"):
    return Notice(
        version,
        kind,
        day(when) if when is not None else None,
        Stamp("catalog", "fixture://rule", day(seen - 2), day(seen - 1), day(seen)),
    )


def test_model_replay_and_order(learned):
    replay = LearnedDecay.from_json(learned.to_json())
    assert replay.model_id == learned.model_id
    assert replay.to_json() == learned.to_json()
    assert (
        LearnedDecay.fit(replace(cohort(), episodes=cohort().episodes[::-1])).model_id
        == replay.model_id
    )
    atlas, shelf = evidence()
    query = Query(day(7), day(16))
    unseen = replace(atlas, version_id="other", evidence=replace(atlas.evidence, source="other"))
    # Local, global and typed estimates. Batch receives a single-use notice iterator.
    rows = [atlas, shelf, unseen, atlas]
    notices = [event("alive", 4, 7), event("absent", 10, 14)]
    result = replay.predict_batch(rows, query, iter(notices))
    assert result == [learned.predict(v, query, notices) for v in rows]
    assert [d.reason for d in result] == ["interval", "open", "open", "interval"]
    expected = learned.conditional(
        kind="display", source="catalog", known_as_of=day(16), age_days=6, left_days=3, right_days=9
    )
    assert result[0].score == pytest.approx(0.8 * expected)
    assert len({d.score for d in result}) == 3
    with pytest.raises(ValueError):
        learned.predict_batch([atlas, replace(atlas, value="different")], query)


def test_visible_retraction_dominates_invariance_or_attestation(learned):
    v = replace(evidence()[0], invariant=True)
    events = [event("withdrawn", None, 7), event("alive", 10, 13)]
    assert learned.predict(v, Query(day(1), day(7) - timedelta(microseconds=1)), events).usable
    for k in (7, 13, 365):
        for t in (1, k):
            d = learned.predict(v, Query(day(t), day(k)), events)
            assert d.reason == "withdrawn" and d.score == 0 and not d.usable
    assert learned.predict(replace(v, version_id="a2"), Query(day(15), day(15)), events).usable


def test_bridge_checks_identity_and_cannot_be_recombined(learned):
    v = evidence()[0]
    fact = TemporalFact(
        content="Atlas on shelf",
        timestamp=day(1),
        publication_timestamp=day(2),
        fact_type=v.kind,
        source="catalog",
        source_quality=0.8,
        metadata={"version_id": v.version_id},
    )
    notices = [event("withdrawn", None, 12)]
    gate = learned.bind(valid_at=day(5), version_for=lambda _: v, notices=notices)
    assert gate.compute(fact, day(11)) == learned.predict(v, Query(day(5), day(11)), notices).score
    assert EpistemicFilter(gate, threshold=0.001).filter([fact], day(12)) == []
    with pytest.raises(ValueError):
        gate.compute(fact.model_copy(update={"metadata": {}}), day(11))
    with pytest.raises(ValueError):
        gate.compute(fact.model_copy(update={"source": "other"}), day(11))
    with pytest.raises(ValueError):
        DecayRegistry().register("hidden", 1, gate)
    with pytest.raises(ValueError):
        EnsembleDecay([gate], [1])
    with pytest.raises(ValueError):
        AsOfDecay(gate, valid_at=day(5), window_for=lambda _: None)
    with pytest.raises(ValueError):
        freeze_chronofy(gate, name="hidden", kind=v.kind, grid=[0, 1])


def test_temporal_leakage_and_numerical_rejections(learned):
    v, _ = evidence()
    with pytest.raises(ValueError, match="cutoff"):
        learned.predict(v, Query(day(-2), day(-1)))
    for bad in [0, True, float("inf"), 5e-324]:
        with pytest.raises(ValueError):
            LearnedDecay.fit(cohort(), type_strength=bad)
    with pytest.raises(ValueError):
        LearnedDecay.fit(cohort(), [Curve("invariant")])
    with pytest.raises(ValueError):
        LearnedDecay.fit(cohort(), [])
    with pytest.raises(ValueError):
        LearnedDecay.fit(cohort(), [Curve("power", 30)] * 4097)
    with pytest.raises(ValueError):
        LearnedDecay.fit(replace(cohort(), freeze=day(-2)))


def test_zero_mass_is_abstention():
    deterministic = LearnedDecay.fit(cohort(), [Curve("ttl", t) for t in (3, 20, 40)])
    with pytest.raises(NoSupport):
        deterministic.conditional(
            kind="display", source="catalog", known_as_of=day(50), age_days=43, left_days=41
        )
    v = evidence()[0]
    result = deterministic.predict(v, Query(day(44), day(50)), [event("alive", 42, 46)])
    assert result.reason == "unsupported_interval" and not result.usable


def test_freeze_plugin_round_trip():
    registry = DecayRegistry()
    registry.register_function("ramp", 1, lambda fact, t: max(0, 1 - fact.age_at(t) / 5))
    steps = freeze_chronofy(
        registry.load_config(registry.dump_config({"name": "ramp", "version": 1, "params": {}})),
        name="ramp:1",
        kind="display",
        grid=[0, 2, 5],
    )
    model = LearnedDecay.fit(cohort(), [steps, Curve("power", 20)])
    doc = json.loads(model.to_json())
    assert doc["bank"][0]["values"] == [1, 0.6, 0]
    assert "fixture://" not in model.to_json()
    doc["bank"][0]["values"] = [1, 0.5, 0.6]
    with pytest.raises(ValueError):
        LearnedDecay.from_json(json.dumps(doc))


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.update(version=True),
        lambda d: d.update(version=2),
        lambda d: d.update(schema="chronofy.decay"),
        lambda d: d.update(extra=1),
        lambda d: d.update(freeze="2026-01-01"),
        lambda d: d.update(bank=[]),
        lambda d: d["bank"][0].update(family="module.loader"),
        lambda d: d["bank"][0].update(scale=float("nan")),
        lambda d: d["bank"][0].update(scale=-1),
        lambda d: d["bank"][0].update(scale=10**400),
        lambda d: d["pooled"].update(weights=[1]),
        lambda d: d["pooled"]["weights"].__setitem__(0, 0),
        lambda d: d["pooled"].update(gap=0.001),
        lambda d: d["pooled"].update(iterations=True),
        lambda d: d["pooled"].update(n=2**54),
        lambda d: d["local"].pop(),
        lambda d: d["local"].append(d["local"][0]),
        lambda d: d["typed"].append(d["typed"][0]),
        lambda d: d["typed"][0].update(kind="unknown"),
        lambda d: d["local"][0]["estimate"].update(n=0),
    ],
)
def test_reject_invalid_model(learned, mutation):
    document = json.loads(learned.to_json())
    mutation(document)
    with pytest.raises(ValueError):
        LearnedDecay.from_json(json.dumps(document))


def test_reject_duplicate_keys_and_oversize(learned):
    for text in ('{"version":1,' + learned.to_json()[1:], " " * 4194305, "[" * 1500 + "]" * 1500):
        with pytest.raises(ValueError):
            LearnedDecay.from_json(text)


@pytest.mark.parametrize("target", ["fact", "joint"])
def test_calibration_uses_model_endpoint_and_later_fold(learned, target):
    v, w = evidence()

    def predict(model, k, notices=(), endpoint=target):
        if endpoint == "fact":
            return model.predict(v, Query(day(7), day(k)), notices)
        return model.predict_path(
            (v, w), (day(7), day(8)), day(k), notices, functional={"on", "in"}
        )

    row = Outcome("a", "dev_cal", day(10), day(11), predict(learned, 10), True)
    other = LearnedDecay.fit(cohort(), [Curve("power", 10)])
    with pytest.raises(ValueError):
        other.calibrate([row], target=target, freeze=day(12))
    with pytest.raises(ValueError):
        learned.calibrate([row], target=target, freeze=day(12), excluded_cases={"a"})
    with pytest.raises(ValueError):
        learned.calibrate([row], target=target, freeze=day(10))
    fitted = learned.calibrate([row], target=target, freeze=day(12))
    mapper = ConfidenceMap.from_json(fitted.to_json(), model=learned)
    assert mapper.predict(predict(learned, 12), day(12)) == 1
    with pytest.raises(ValueError):
        mapper.predict(predict(other, 12), day(12))
    with pytest.raises(ValueError):
        mapper.predict(predict(learned, 11), day(11))
    with pytest.raises(ValueError):
        mapper.predict(
            predict(learned, 12, endpoint="joint" if target == "fact" else "fact"), day(12)
        )
    assert mapper.predict(predict(learned, 12, [event("withdrawn", None, 12)]), day(12)) is None
    with pytest.raises(ValueError):
        ConfidenceMap.from_json(fitted.to_json(), model=other)
    for blocks in ([], [[1, 1], [0, 0]], [[0, 1], [1, 0]], [[0, 2]], [[0, False]]):
        bad = {**json.loads(fitted.to_json()), "blocks": blocks}
        with pytest.raises(ValueError):
            ConfidenceMap.from_json(json.dumps(bad), model=learned)


def test_path_bounds_and_sensitivity(learned):
    hops = evidence()
    result = learned.predict_path(hops, [day(7)] * 2, day(12), functional={"on", "in"})
    x, y = (d.score for d in result.hops)
    assert bounds(result) == pytest.approx((max(0, x + y - 1), min(x, y)))
    low, high = bounds(result, gamma=2)
    assert low <= result.lower <= result.upper <= high
    broken = learned.predict_path(hops[::-1], [day(7)] * 2, day(12), functional={"on", "in"})
    assert not broken.usable and bounds(broken) == (0, 0)

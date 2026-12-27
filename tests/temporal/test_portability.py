"""Portable names, typed fallbacks, calibration size and versioned spell regressions."""

from dataclasses import replace
from datetime import timedelta

import pytest

from chronofy import TemporalFact
from chronofy.temporal import DecayRegistry, EnsembleDecay, TTLDecay
from chronofy.temporal import _snapshot as wire
from chronofy.temporal.adaptive import ConfidenceMap, LearnedDecay, Outcome, Query

from .fixtures import cohort, day, evidence


@pytest.mark.parametrize("kind", [None, "", " ", "\x85", "\ufeff", " \ufeff\x85\u3000", [], 1])
def test_invalid_fact_type_never_selects_a_fallback(kind):
    fact = TemporalFact(content="item", timestamp=day(1)).model_copy(update={"fact_type": kind})
    ttl = TTLDecay(None)
    registered = DecayRegistry().build({"name": "linear", "version": 1, "params": {}})
    for curve in [ttl, EnsembleDecay([ttl], [1]), registered]:
        with pytest.raises(ValueError):
            curve.compute_batch([fact], day(3))
        with pytest.raises(ValueError):
            curve.compute(fact, day(0))


@pytest.mark.parametrize("token", ["1.0", "1.0000000000000001", "1e0"])
def test_version_tokens_strict_through_ensemble_and_envelope(token):
    registry = DecayRegistry()
    leaf = '{"name":"ttl","version":' + token + ',"params":{"default_ttl":1}}'
    tree = '{"name":"ensemble","version":1,"params":{"weights":[1],"components":[' + leaf + "]}}"
    for spec in (leaf, tree):
        wrapped = '{"schema":"chronofy.decay","version":1,"curve":' + spec + "}"
        for load, text in [
            (registry.from_json, spec),
            (registry.load_config, wrapped),
            (registry.migrate_config, wrapped),
        ]:
            with pytest.raises(ValueError):
                load(text)
    ok = registry.from_json(
        '{"name":"ttl","version":1,"params":{"default_ttl":0,"ttl":{"version":0.5}}}'
    )
    fact = TemporalFact(content="book", fact_type="version", timestamp=day(1))
    assert ok.compute(fact, day(1)) == 1


def test_unicode_identifiers_in_model_and_registry():
    model = LearnedDecay.fit(cohort())
    for kind in ("\x85", "\ufeff", "\ufeff \x85"):
        with pytest.raises(ValueError):
            model.conditional(kind=kind, source="s", known_as_of=day(5), age_days=0)
        with pytest.raises(ValueError):
            LearnedDecay.from_json(model.to_json().replace("display", kind))
        with pytest.raises(ValueError):
            DecayRegistry().build(
                {"name": "ttl", "version": 1, "params": {"default_ttl": 1, "ttl": {kind: 2}}}
            )


def test_map_export_rejects_oversize_instead_of_truncating_or_emitting_unreadable_json():
    model = LearnedDecay.fit(cohort())
    decision = model.predict(evidence()[0], Query(day(6), day(7)))
    row = Outcome("sample", "dev_cal", day(7), day(7), decision, True)
    small = model.calibrate([row], target="fact", freeze=day(8))
    assert ConfidenceMap.from_json(small.to_json(), model=model) == small
    large = model.calibrate(
        (replace(row, case=f"id-{i}") for i in range(32_000)), target="fact", freeze=day(8)
    )
    with pytest.raises(ValueError, match="v1 export limits"):
        large.to_json()
    # No identities removed, even when export fails.
    with pytest.raises(ValueError, match="Case or group"):
        large.evaluate(
            model.predict(evidence()[0], Query(day(6), day(10))),
            day(10),
            case="new",
            group="id-31999",
        )


def test_calibration_wire_preflight_depth_and_node_limit():
    for sequence in ("[" * 34 + "0" + "]" * 34, "[0" + ",0" * 262144 + "]"):
        with pytest.raises(ValueError, match="complex"):
            wire.read(
                '{"schema":"chronofy.calibration","version":1,"blocks":' + sequence + "}",
                "chronofy.calibration",
                "blocks",
            )


def test_typed_versions_and_attested_join():
    model = LearnedDecay.fit(cohort())
    first, second = evidence()
    with pytest.raises(ValueError):
        replace(first, value_kind="alias")

    def path(a, b):
        return model.predict_path([a, b], [day(1), day(1)], day(3), functional={"on", "in"})

    assert path(first, replace(second, value_kind="literal")).usable
    assert path(replace(first, value_kind="literal"), second).reason == "broken_join"
    cycle = replace(first, value=first.subject)
    other = replace(cycle, version_id="again", value_kind="literal")
    assert path(cycle, other).reason == "conflict"


def test_timestamp_decimal_boundaries_and_unresolved_elapsed_age():
    from .fixtures import curve, frozen

    v = replace(evidence()[0], quality=1.0)
    for item in [
        curve("ttl", 0.0035),
        dict(family="steps", name="cut", grid=[0, 0.0035], values=[1, 0]),
    ]:
        model = frozen([item], [1])
        for ticks in (302399999, 302400000, 302400001):
            t = day(1) + timedelta(microseconds=ticks)
            assert model.predict(v, Query(t, day(3))).score == int(ticks < 302400000)
    model = frozen([curve("power", 3)], [1])
    t = day(65537) + timedelta(microseconds=2)
    # At least one microsecond in a collapsed adjacent pair must fail closed.
    rows = [model.predict(v, Query(t + timedelta(microseconds=i), day(65538))) for i in (0, 1)]
    assert any(d.reason == "unsupported_interval" and not d.usable for d in rows)

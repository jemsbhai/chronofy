"""Registry tests use local Python implementations and inert JSON values."""

import json
from datetime import datetime, timedelta
from math import inf, nan

import pytest

from chronofy import DecayFunction, HalfLifeDecay, PluginValidationError, TemporalFact
from chronofy.temporal import AsOfDecay, DecayRegistry, EnsembleDecay, TTLDecay

AT = datetime(2024, 1, 1)
DAY = timedelta(days=1)
FACT = TemporalFact(content="Library exhibit", timestamp=AT, fact_type="news", source_quality=0.4)


def spec(name="ttl", version=1, **params):
    return {"name": name, "version": version, "params": params}


def test_isolated_sorted_registry_and_version_pinning():
    one, two = DecayRegistry(), DecayRegistry()
    original = one.keys()
    assert len(original) == 7 and original == tuple(sorted(original))
    one.register("schedule", 2, TTLDecay(0))
    one.register("schedule", 1, TTLDecay(None))
    assert two.keys() == original
    assert one.keys() == tuple(sorted((*original, ("schedule", 1), ("schedule", 2))))
    assert one.build(spec("schedule", 1)).compute(FACT, AT) == 0.4
    assert one.build(spec("schedule", 2)).compute(FACT, AT) == 0
    with pytest.raises(ValueError, match="unknown"):
        two.build(spec("schedule"))
    with pytest.raises(ValueError, match="duplicate"):
        one.register_factory("schedule", 1, lambda _: TTLDecay(99))
    with pytest.raises(ValueError, match="reserved"):
        one.register("ttl", 3, TTLDecay(1))
    with pytest.raises(ValueError, match="parameters"):
        one.build(spec("schedule", foo=42))
    with pytest.raises(ValueError, match="unknown"):
        one.build(spec("schedule", 3))


def test_factory_receives_fresh_data_and_is_checked_before_use():
    registry = DecayRegistry()
    calls = []

    def local(params):
        calls.append(params.copy())
        duration = params.pop("duration")
        if params:
            raise ValueError("unknown local setting")
        return HalfLifeDecay(default_half_life=duration)

    registry.register_factory("library", 1, local)
    document = spec("library", duration=1)
    serialized = registry.canonical_json(document)
    assert calls == []
    assert registry.build(document).compute(FACT, AT + DAY) == 0.2
    assert serialized == registry.canonical_json(document)
    assert registry.from_json(serialized).compute_batch([FACT, FACT], AT + DAY) == [0.2, 0.2]
    assert calls == [{"duration": 1}] * 2
    with pytest.raises(ValueError, match="unknown local"):
        registry.build(spec("library", duration=1, url="unused"))
    registry.register_factory("invalid", 1, lambda _: object())
    with pytest.raises(PluginValidationError):
        registry.build(spec("invalid"))


def test_nested_config_is_deterministic_and_replayable():
    registry = DecayRegistry()
    registry.register_function("local", 1, lambda f, t: 0.5)
    document = spec(
        "ensemble",
        components=[spec("local"), spec("ttl", default_ttl=1, ttl={"news": None})],
        weights=[3, 1],
        weights_by_type={"news": [1, 3]},
    )
    text = registry.canonical_json(document)
    assert registry.canonical_json(dict(reversed(list(document.items())))) == text
    built = registry.from_json(text)
    assert isinstance(built, EnsembleDecay)
    assert built.compute(FACT, AT + DAY) == pytest.approx(0.35)
    document["params"]["weights_by_type"]["news"].reverse()
    assert built.compute(FACT, AT + DAY) == pytest.approx(0.35)
    assert registry.build(document).compute(FACT, AT + DAY) == 0.25
    with pytest.raises(ValueError, match="unknown"):
        DecayRegistry().from_json(text)


@pytest.mark.parametrize("name", ["", None, " spaces", "_hidden", "X", "x.y", "x\n", "a" * 65, 3])
def test_invalid_name(name):
    with pytest.raises(ValueError):
        DecayRegistry().register_function(name, 1, lambda f, t: 1.0)


@pytest.mark.parametrize("version", [0, -1, True, 1.0, "1", 2**31, nan, inf])
def test_invalid_version(version):
    with pytest.raises(ValueError):
        DecayRegistry().register("local", version, TTLDecay(1))


@pytest.mark.parametrize("bad", [True, None, inf, nan, -1.0, 1.01, "0.5"])
def test_fail_bad_plugins_on_registration_and_at_runtime(bad):
    registry = DecayRegistry()
    with pytest.raises(PluginValidationError):
        registry.register_function("bad", 1, lambda f, t: bad)
    # A plugin that passes the standard probe set can still fail on real inputs.
    registry.register_function("bad", 1, lambda f, t: bad if f.fact_type == "news" else 0.5)
    checked = registry.build(spec("bad"))
    with pytest.raises(ValueError):
        checked.compute(FACT, AT)
    with pytest.raises(ValueError):
        checked.compute_batch([FACT], AT)
    with pytest.raises(ValueError):
        EnsembleDecay([checked], [1]).compute(FACT, AT)


def test_bad_batch_and_noncallables():
    class Divergent(DecayFunction):
        def compute(self, fact, query_time):
            return 0.5

        def compute_batch(self, facts, query_time):
            return [0.4] * len(facts)

    registry = DecayRegistry()
    with pytest.raises(PluginValidationError):
        registry.register("broken", 1, Divergent())
    with pytest.raises(TypeError):
        registry.register_function("bad", 1, 42)
    with pytest.raises(TypeError):
        registry.register_factory("bad", 1, 42)


def test_no_gate_registration_or_implicit_evaluation():
    from datetime import timezone

    gate = AsOfDecay(
        TTLDecay(1), valid_at=AT.replace(tzinfo=timezone.utc), window_for=lambda f: None
    )
    registry = DecayRegistry()
    with pytest.raises(ValueError, match="after"):
        registry.register("gated", 1, gate)
    with pytest.raises(ValueError, match="unknown"):
        registry.build(spec("unknown", module="local", code="do_something()"))
    with pytest.raises(ValueError):
        registry.build(spec("ttl", default_ttl="open('anything')"))


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"name": "ttl", "params": {}},
        {**spec(), "source": "file"},
        {**spec(), "params": []},
        spec("ttl"),
        spec("ttl", default_ttl=2, other=3),
        spec("linear", rate={" ": 1}),
        spec("exponential", beta={"x": nan}),
        spec("ensemble", components=[], weights=[]),
        spec("ensemble", components=[spec("ttl", default_ttl=1)]),
        spec("ensemble", components=[1], weights=[1]),
        spec("ensemble", components={}, weights=[]),
        spec("ensemble", components=[spec("ttl", default_ttl=1)], weights=[0]),
        spec("ensemble", components=[spec("ttl", default_ttl=1)], weights=[1], other={}),
        spec("ttl", default_ttl=object()),
        spec("ttl", default_ttl=lambda: 1),
    ],
)
def test_bad_data_rejected(bad):
    with pytest.raises(ValueError):
        DecayRegistry().build(bad)


def test_json_boundary_rejects_duplicates_cycles_nonfinite_and_resource_excess():
    registry = DecayRegistry()
    called = []
    registry.register_factory("local", 1, lambda p: called.append(p))
    for invalid in (
        '{"name":"local","name":"local","version":1,"params":{}}',
        '{"name":"local","version":1,"params":{"a":0,"a":1}}',
        '{"name":"local","version":1,"params":{"a":1e400}}',
        '{"name":"local","version":1,"params":{"a":NaN}}',
        json.dumps(spec("local", nested=[0] * 4100)),
        "[" * 1200 + "]" * 1200,
        " " * 65537,
        "invalid",
    ):
        with pytest.raises(ValueError):
            registry.from_json(invalid)
    cycle = spec("local")
    cycle["params"]["self"] = cycle
    with pytest.raises(ValueError):
        registry.build(cycle)
    assert called == []

"""Software fixtures for versioned migration, retraction and local plugin isolation."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from chronofy import DecayFunction, TemporalFact
from chronofy.temporal import (
    AsOfDecay,
    DecayRegistry,
    DecaySpec,
    EnsembleDecay,
    TemporalWindow,
    TTLDecay,
)

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
END = START + timedelta(days=5)
TICK = timedelta(microseconds=1)
TTL: DecaySpec = {"name": "ttl", "version": 1, "params": {"default_ttl": None}}


def record():
    return TemporalFact(
        content="Library desk",
        timestamp=START,
        source_quality=0.6,
        metadata={"label": {"version": "v"}},
    )


def test_withdrawal_excludes_past_targets_permanently_without_a_soft_fallback():
    window = TemporalWindow(START, None, START, withdrawn_at=END)
    mix = EnsembleDecay([TTLDecay(None), TTLDecay(0)], [1, 1])
    gate = AsOfDecay(mix, valid_at=START, window_for=lambda _: window)
    assert gate.compute(record(), END - TICK) == 0.3
    for k in [END, END + TICK, END + timedelta(days=10000)]:
        assert not gate.is_eligible(record(), k)
        assert gate.compute_batch([record()], k) == [0.0]
    with pytest.raises(ValueError):
        AsOfDecay(gate, valid_at=START, window_for=lambda _: window)
    with pytest.raises(ValueError):
        TemporalWindow(START, None, START, withdrawn_at=END.replace(tzinfo=None))
    never = TemporalWindow(START, None, END, withdrawn_at=START)
    assert not AsOfDecay(mix, valid_at=START, window_for=lambda _: never).is_eligible(record(), END)


def test_explicit_migration_is_idempotent_and_never_executes_a_factory():
    registry = DecayRegistry()
    calls = []

    def factory(params):
        calls.append(params.copy())
        return TTLDecay(params["days"])

    registry.register_factory("local", 3, factory)
    spec = {
        "name": "ensemble",
        "version": 1,
        "params": {
            "components": [TTL, {"name": "local", "version": 3, "params": {"days": 1}}],
            "weights": [1, 3],
        },
    }
    migrated = registry.migrate_config(json.dumps(spec))
    assert registry.dump_config(spec) == migrated == registry.migrate_config(migrated)
    assert json.loads(migrated) == {"schema": "chronofy.decay", "version": 1, "curve": spec}
    assert not calls
    assert registry.load_config(migrated).compute(record(), END) == 0.15
    assert calls == [{"days": 1}]
    spec["params"]["components"].reverse()
    spec["params"]["components"][-1] = {"name": "missing", "version": 1, "params": {}}
    with pytest.raises(ValueError):
        registry.build(spec)
    assert calls == [{"days": 1}]


@pytest.mark.parametrize(
    "patch",
    [
        {"version": 2},
        {"version": True},
        {"schema": "chronofy.survival"},
        {"other": 1},
        {"curve": None},
        {"curve": {"name": "ttl", "version": 2, "params": {}}},
    ],
)
def test_unknown_versions_cannot_be_silently_migrated(patch):
    r = DecayRegistry()
    text = json.dumps({**json.loads(r.dump_config(TTL)), **patch})
    for load in (r.migrate_config, r.load_config):
        with pytest.raises(ValueError):
            load(text)
    with pytest.raises(ValueError):
        r.load_config(json.dumps(TTL))


class Mutator(DecayFunction):
    def compute(self, fact, query_time):
        if "label" in fact.metadata:
            fact.metadata["label"]["version"] = "replaced"
        fact.source_quality = 0.1
        return 0.5

    def compute_batch(self, facts, query_time):
        return [self.compute(f, query_time) for f in facts]


def test_plugin_cannot_mutate_a_sibling_or_shared_validation_data():
    from chronofy import plugins

    saved = [p.model_dump() for p in plugins._PROBE_FACTS]
    r = DecayRegistry()
    r.register("custom", 1, Mutator())
    local = r.build({"name": "custom", "version": 1, "params": {}})

    def check(f, t):
        assert f.metadata.get("label", {"version": "v"})["version"] == "v"
        return 1.0

    r.register_function("check", 1, check)
    inspector = r.build({"name": "check", "version": 1, "params": {}})
    for plugin in (local, Mutator()):
        fact = record()
        mix = EnsembleDecay([plugin, inspector], [1, 1])
        assert mix.compute(fact, END) == pytest.approx(0.45)
        assert fact == record()
    assert saved == [p.model_dump() for p in plugins._PROBE_FACTS]

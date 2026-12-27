"""Combine an existing half-life curve with expiry and trusted local rules."""

from datetime import datetime, timedelta, timezone
from math import isclose

from chronofy import (
    DecayFunction,
    DecayRegistry,
    DecaySpec,
    EnsembleDecay,
    HalfLifeDecay,
    TemporalFact,
    TTLDecay,
    passes_threshold,
    validate_decay_function,
)


class DeskRule(DecayFunction):
    """Full weight today, half weight afterwards. A direct plugin applies quality."""

    def compute(self, fact: TemporalFact, query_time: datetime) -> float:
        if query_time < fact.timestamp:
            return 0.0
        return fact.source_quality * (1.0 if fact.age_at(query_time) < 1 else 0.5)

    def compute_batch(self, facts: list[TemporalFact], query_time: datetime) -> list[float]:
        return [self.compute(fact, query_time) for fact in facts]


def ramp(fact: TemporalFact, cutoff: datetime) -> float:
    """A registered function receives a unit-quality copy."""
    return max(0.0, 1.0 - fact.age_at(cutoff) / 4)


def deadline(params: dict[str, object]) -> TTLDecay:
    """This factory accepts one field and uses only trusted application code."""
    days = params.get("days")
    if set(params) != {"days"} or isinstance(days, bool):
        raise ValueError("Expected exactly one integer field named days")
    if not isinstance(days, int) or days <= 0:
        raise ValueError("Expected a positive integer number of days")
    return TTLDecay(default_ttl=days)


def local_registry() -> DecayRegistry:
    registry = DecayRegistry()
    registry.register("desk_rule", 1, DeskRule())
    registry.register_function("ramp", 1, ramp)
    registry.register_factory("deadline", 2, deadline)
    return registry


def main() -> None:
    start = datetime(2026, 5, 1, tzinfo=timezone.utc)
    day = timedelta(days=1)
    cutoff = start + 2 * day
    fact = TemporalFact(
        content="The exhibit is in the atrium.",
        timestamp=start,
        fact_type="schedule",
        source_quality=0.8,
    )
    expiry = TTLDecay(default_ttl=1, ttl={"schedule": 3, "archive": None})
    assert expiry.compute(fact, start - day) == 0
    assert expiry.compute(fact, cutoff) == 0.8
    assert expiry.compute(fact, start + 3 * day) == 0

    curve = EnsembleDecay(
        [expiry, HalfLifeDecay(default_half_life=2)],
        weights=[1, 1],
        weights_by_type={"schedule": [3, 1]},
    )
    assert curve.weights_for("schedule") == (0.75, 0.25)
    assert curve.weights_for("other") == (0.5, 0.5)
    # At two days, the TTL multiplier is 1 and the half-life multiplier is 0.5.
    score = curve.compute(fact, cutoff)
    assert isclose(score, 0.7)
    assert passes_threshold(score, 0.7)
    # TTL is only one component. At three days the other component remains.
    assert curve.compute(fact, start + 3 * day) > 0

    direct = DeskRule()
    validate_decay_function(direct)
    assert direct.compute_batch([fact], cutoff) == [0.4]
    spec: DecaySpec = {
        "name": "ensemble",
        "version": 1,
        "params": {
            "components": [
                {"name": "desk_rule", "version": 1, "params": {}},
                {"name": "ramp", "version": 1, "params": {}},
                {"name": "deadline", "version": 2, "params": {"days": 3}},
            ],
            "weights": [1, 1, 1],
            "weights_by_type": {"schedule": [1, 1, 2]},
        },
    }
    registry = local_registry()
    saved = registry.dump_config(spec)
    assert registry.migrate_config(registry.canonical_json(spec)) == saved
    # Loading in another process requires the same trusted local registrations.
    restored = local_registry().load_config(saved)
    custom = restored.compute_batch([fact], cutoff)[0]
    assert isclose(custom, 0.6)
    print(f"Two-day score {score:.2f}, registered ensemble {custom:.2f}")


if __name__ == "__main__":
    main()

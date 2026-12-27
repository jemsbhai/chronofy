"""Forecast catalog replacement from a frozen history and gate each horizon."""

from datetime import datetime, timedelta, timezone
from math import isclose, log

from chronofy import TemporalFact, TemporalWindow, TTLDecay
from chronofy.temporal.hazard import (
    ContextualHazard,
    Feature,
    FeatureSchema,
    FeatureSnapshot,
    HazardEnsemble,
    LocalHazard,
    LogisticInterval,
    Observation,
)

HOUR_MS = 3_600_000


def review(raw: tuple[float | int | bool, ...], end_ms: int) -> float:
    """A trusted local rule that receives raw feature values in schema order."""
    return 0.25 if raw[0] >= 4 and end_ms == HOUR_MS else 0.125


def main() -> None:
    k = datetime(2026, 5, 1, 12, tzinfo=timezone.utc)
    hour = timedelta(hours=1)
    schema = FeatureSchema(
        "catalog", 1, (Feature("recent_edits", "count", "edits", center=2, scale=2),)
    )
    # Hand-set coefficients for a software example. No fit or data download.
    model = ContextualHazard(
        "catalog_v1",
        "replacement",
        k - hour,
        schema,
        (
            LogisticInterval(HOUR_MS, -1, (1,)),
            LogisticInterval(2 * HOUR_MS, log(3), (0,)),
        ),
    )
    context = FeatureSnapshot(
        schema,
        "edition-a",
        k,
        {"recent_edits": Observation(4, k - hour, k, "catalog", "fixture://edits/42")},
    )
    restored = ContextualHazard.from_json(model.to_json())
    forecast = restored.predict(context)
    assert isclose(forecast.survival[0], 0.5)
    assert isclose(forecast.survival[1], 0.125)
    assert isclose(forecast.conditional(HOUR_MS, 2 * HOUR_MS), 0.25)
    fact = TemporalFact(
        content="Edition A",
        source="catalog",
        fact_type="edition",
        timestamp=k - hour,
        publication_timestamp=k,
        source_quality=0.8,
        metadata={"version_id": context.version_id},
    )
    window = TemporalWindow(k - hour, None, k)
    expiry = TTLDecay(None, {"edition": 3}, "hours")
    scores = restored.score(context, fact, window, expiry)
    assert scores == (0.4, 0.0)  # Observation was an hour before the cutoff.
    trusted = LocalHazard("review_v1", model.event, k, schema, model.ends_ms, review)
    blend = HazardEnsemble("blend_v1", (restored, trusted), (1, 1))
    pooled = blend.score(context, fact, window, expiry)
    assert pooled == (0.5, 0.0)
    print(f"Two-hour survival {forecast.survival[-1]:.3f}, gated {scores}, pooled {pooled}")


if __name__ == "__main__":
    main()

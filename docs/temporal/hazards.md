# Forecasting a replacement from known history

`chronofy.temporal.hazard` predicts the first event after a fixed
knowledge cutoff **K**. You supply the version, the history available
at K and a frozen coefficient table. No history collection, fitting or
calibration occurs during inference.

## Two hours in a catalog

The following synthetic model has a separate logistic regression for
each interval. The current edition has four recent edits. Its first
logit is `-1 + (4 - 2) / 2 = 0`, so half the mass survives the first hour.
The second logit gives a replacement probability of 0.75 conditional on
reaching that hour. A quarter of the remaining mass survives, giving
two-hour survival of 0.125.

```python
from datetime import datetime, timedelta, timezone
from math import isclose, log

from chronofy.temporal.hazard import (
    ContextualHazard, Feature, FeatureSchema, FeatureSnapshot,
    LogisticInterval, Observation,
)

k = datetime(2026, 5, 1, 12, tzinfo=timezone.utc)
hour = timedelta(hours=1)
h = 3_600_000
schema = FeatureSchema("catalog", 1, (
    Feature("recent_edits", "count", "edits", center=2, scale=2),
))
model = ContextualHazard("catalog_v1", "replacement", k-hour, schema, (
    LogisticInterval(h, -1, (1,)),
    LogisticInterval(2*h, log(3), (0,)),
))
snapshot = FeatureSnapshot(schema, "edition-a", k, {
    "recent_edits": Observation(4, k-hour, k, "catalog", "fixture://edits/42"),
})
restored = ContextualHazard.from_json(model.to_json())
forecast = restored.predict(snapshot)
assert isclose(forecast.survival[-1], 0.125)
assert isclose(forecast.conditional(h, 2*h), 0.25)
```

[Run the complete example](../../examples/temporal/hazards.py) for
gated scores and a trusted local predictor.

## Inputs

| Constructor | Contract |
| --- | --- |
| `Feature(name, kind, unit, center=0, scale=1)` | Use `count` for a nonnegative integer, `real` for a finite number or `flag` for a boolean. Flags map to 0 and 1. |
| `FeatureSchema(name, version, fields)` | Provide 1–64 ordered fields with unique names. The positive integer version may be at most 2,147,483,647. |
| `LogisticInterval(end_ms, intercept, weights)` | Supply one weight per field, in order. Endpoints are cumulative positive integer offsets from K in milliseconds. |
| `ContextualHazard(model_id, event, frozen_at, feature_schema, intervals)` | Provide 1–256 strictly increasing endpoints up to 315,360,000,000 ms. The model and transformations must be frozen by K. |
| `Observation(value, observed_at, available_at, source, reference)` | Require observation ≤ availability ≤ K. Keep an auditable reference. |
| `FeatureSnapshot(feature_schema, version_id, as_of, values)` | Set `as_of=K` and map every field name to exactly one observation. Supply the producer's complete schema. A revised order, unit, center or scale is a mismatch. |

For aggregates, include the latest observation of all dependencies and
the actual availability of the computed feature. Account for ingestion,
publication and computation delays. A source timestamp may precede
ingestion. The caller is responsible for truthful provenance. Change the
schema version when an aggregation changes and assign a fresh model ID
for a new set of coefficients.

Use timezone-aware instants aligned to milliseconds, including fact
and window clocks. The projected endpoints must fit UTC years 1–9999.
Model IDs, events, schema and field names and units match
`[a-z][a-z0-9_]{0,63}`, excluding `prototype` and `constructor`.
Version IDs, sources and references allow 1–256 printable ASCII characters
without edge spaces. Input numbers, centers, scales, coefficients and
intercepts have magnitude at most 10¹². Scales are at least 10⁻¹².

## Forecasts and gated scores

`model.predict(snapshot)` returns a `Forecast` with aligned `ends_ms`,
`hazards` and `survival`. With t₀ = 0, each hazard is the probability of
the first event in (K + tᵢ₋₁, K + tᵢ] given survival through the left
endpoint. Use coefficients fitted for the declared intervals. Unequal
intervals are permitted. Their probabilities depend on their lengths.

- `forecast.conditional(start_ms, end_ms)` computes survival over the
  selected intervals given survival to the start. Use zero or exact
  endpoints in increasing order. Equal supported endpoints return one.
  A zero represented prefix raises `NoSupport`. There is no interpolation.
- `model.score(snapshot, fact, window, ttl=None)` returns one score per
  endpoint. Match `fact.metadata["version_id"]` exactly. Apply the
  [version rules](README.md#version-windows) at K, including observation,
  publication and withdrawal. An ineligible starting version stays at zero.
  Knowledge remains fixed while target time advances. A later disclosure
  cannot change the earlier forecast. Use only validity bounds known at K.
- A known `valid_to` or a `TTLDecay` expires at the exact endpoint.
  Age starts at the fact's observation. On eligible horizons the score
  equals source quality times survival. For a fact observed an hour ago,
  quality 0.8 and TTL three hours, the example scores are 0.4 and 0.0.
- Use `1 - survival[i]` for model-based refresh risk among eligible
  versions. A policy exclusion or low source quality can reduce a gated
  score independently of replacement risk. Check calibration on later,
  disjoint observations for each event and horizon before treating the
  forecasts as calibrated. The lifetime [confidence map](survival.md)
  belongs to a separate model.

### Precision

Both runtimes retain multiplication residuals in the standardized
logistic dot product. Inputs and standardization still use binary64.
The model accumulates log survival as
`-max(z, 0) - log1p(exp(-abs(z)))` per logit z. At z = 37, surviving
mass is about 8.53 × 10⁻¹⁷. A displayed hazard can round to one even
when survival is representable. Use the forecast directly rather than
reconstructing it from printed hazards. Conditional survival sums the
selected log factors and avoids dividing nearly zero prefixes.
Very small products and tails can still underflow.

## Local predictors and exchange

In Python, `LocalHazard(model_id, event, frozen_at, feature_schema,
ends_ms, callback)` calls trusted application code with the raw ordered
feature tuple and interval endpoint. Use deterministic local code without
side effects, later time access or external lookups. Return a finite
probability in [0, 1]. A supplied probability of one gives that interval
zero survival.

`HazardEnsemble(model_id, components, weights)` accepts 1–64 logistic or
local predictors with the same event, schema and grid. The latest freeze
applies to the entire pool, including zero-weight components. Weights
must be finite in [0, 10¹²], with positive total. Positive weights must
stay positive after normalization. Zero weights skip evaluation. The
pool averages conditional hazards before computing survival. Near one
it averages complements directly. Errors in active predictors propagate.
Use `score` to enforce hard gates around the complete pool. This avoids
calling local predictors beyond expiry.

Only the frozen logistic model is portable. `to_json()` and TypeScript
`toJSON()` return text. Read with `ContextualHazard.from_json(text)` or
`ContextualHazard.fromJSON(text)`. The `chronofy.hazard` v1 document
contains exactly `schema`, `version`, `model_id`, `event`, `frozen_at`,
`feature_schema` and `intervals`. The nested records follow the field
names above and include centers and scales. Use ASCII JSON up to 1 MiB,
integer tokens for versions and endpoints, and
`YYYY-MM-DDTHH:MM:SS.sssZ` for the freeze. No callback, pool, feature
observation or executable code is serialized. Keep snapshots and gate
inputs separately for replay. See the [TypeScript API](https://github.com/jemsbhai/chronofy/blob/python-v0.2.0/npm/API.md).

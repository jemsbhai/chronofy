# JavaScript and TypeScript reference

Import classes from `chronofy` in TypeScript or use CommonJS `require("chronofy")`. Each snippet is self-contained. Example values are illustrative.

## Core API

- `new TemporalFact({content, timestamp, factType, sourceQuality, publicationTimestamp, source, metadata})` requires nonempty content and an observation Date. The type defaults to `general` and reliability to 1. `ageAt(queryTime)` returns nonnegative age in days, including a zero floor for future observations. Use an explicit availability check before ranking.
- Curves provide `compute(fact, queryTime)`, `computeBatch(facts, queryTime)` and `getBeta(factType)`. The last returns a coefficient when available and null otherwise. For legacy classes, use `timeUnit` in seconds, hours or days. The default is days.

| Class | Type map | Fallback | Interpretation |
|---|---|---|---|
| `ExponentialDecay` | `beta` | `defaultBeta` | Exponential rate |
| `HalfLifeDecay` | `halfLife` | `defaultHalfLife` | Time to half score |
| `LinearDecay` | `rate` | `defaultRate` | Linear decrease to zero |
| `PowerLawDecay` | `exponent` | `defaultExponent` | Inverse power of one plus age |
| `WeibullDecay` | `shape`, `scale` | `defaultShape`, `defaultScale` | Weibull survival |

- `ExponentialDecay.fromMeanReversionRate(kappa, options)` converts a type map of nonnegative rates to exponential decay using `beta = 2 * kappa`.
- `new EpistemicFilter({decayFn, threshold})` exposes `filter`, `partition` and `needsReacquisition`. Pass the facts and a query Date. `new TemporalScorer({decayFn, strategy})` combines similarity and validity using `scoreFact`, `scoreFacts` or `rank`. Strategies include `MultiplicativeScoring`, `HarmonicScoring`, `WeightedBlendScoring(alpha)` and `PowerScoring(alpha)`.
- Build a `ReasoningTrace({steps, queryTime})` of `ReasoningStep({stepIndex, content, factsUsed})` objects. `new STLVerifier({decayFn, threshold}).verify(trace)` reports robustness, satisfaction, step validities, weakest step and fact, and an output confidence bound.
- `CorpusStats({facts, queryTime, decayFn})` summarizes age, validity, density, gaps and staleness. `BetaEstimator({method})` fits ages and boolean validity labels with `MLEBernoulli`, `MomentMatching` or `EnsembleMethod`. `DecayComparison({decayFns, facts, labels, queryTime})` compares named backends by AUROC, Brier score, log loss and rank correlation. Construct each class with `new`.
- Subclass `DecayFunction`, `EstimationMethod` or `ScoringStrategy` for local code. Pass the instance to `validateDecayFunction`, `validateEstimationMethod` or `validateScoringStrategy`. These smoke tests return the validated instance or throw `PluginValidationError`. A direct custom decay must include reliability in its score. When registering a simple function, return a unit multiplier instead.

## Historical version selection

```js
const { AsOfDecay, DecayRegistry, TemporalFact, TemporalWindow } = require("chronofy");
const date = day => new Date(day + "T00:00:00Z");
const fact = new TemporalFact({
  content: "Summer hours begin in June", factType: "schedule", sourceQuality: 0.8,
  timestamp: date("2025-06-01"), publicationTimestamp: date("2025-06-02"),
});
const registry = new DecayRegistry();
const soft = registry.build({
  name: "ensemble", version: 1, params: {
    components: [
      {name: "ttl", version: 1, params: {default_ttl: 7, ttl: {archive: null}}},
      {name: "half_life", version: 1, params: {default_half_life: 7}},
    ],
    weights: [1, 1], weights_by_type: {schedule: [1, 3]},
  },
});
const window = new TemporalWindow({
  valid_from: date("2025-06-01"), valid_to: date("2025-09-01"),
  known_from: date("2025-06-03"), known_until: null,
});
const gate = new AsOfDecay(soft, {
  valid_at: date("2025-06-02"), window_for: () => window,
});
const cutoff = date("2025-06-08");
const candidates = [fact].filter(f => gate.isEligible(f, cutoff));
console.log(gate.computeBatch(candidates, cutoff)); // approximately [0.3]
```

Supply a stable `window_for` lookup for **each version**. Both intervals are
start-inclusive and end-exclusive. An absent publication time adds no bound.
The cutoff must reach observation, publication if present and `known_from`,
and precede `known_until` when supplied. `valid_at` independently checks the
period the question asks about. The score measures elapsed age at the cutoff.
A missing window throws. Optional `withdrawn_at` excludes the version at and after the withdrawal
cutoff for every target time, even a target before the withdrawal. The gate
belongs outside the entire ensemble. Nested gates, including local policies
exposing `isEligible`, are rejected as curves, plugins or gate backends.
Filter eligibility before ranking because a zero score can survive a threshold
of zero or a similarity blend. See `test/gate.test.cjs` for exercised
EpistemicFilter, TemporalScorer and STLVerifier integrations.

For a cross-runtime **soft-score** decision use `passesThreshold(score, threshold)`
after checking `gate.isEligible`. Both inputs must be finite numbers in [0, 1].
A zero score always fails. The helper compares `floor(x * 1e12 + 0.5)` for
each input and accepts ties. Weight normalization and weighted scoring use
compensated sums. Time boundaries, withdrawal and eligibility are exact and
never use this rounding policy. The existing filter keeps its existing
comparison, so call the helper directly where shared decision precision matters.

## Curves and local extensions

- `TTLDecay` requires `default_ttl`. A per-type `ttl` map overrides it. A null
  lifetime is invariant after observation. Zero expires immediately. Other
  lifetimes are finite and positive, with expiry at the first millisecond at
  or after the decimal duration. Units are seconds, hours and days (default).
- `EnsembleDecay` accepts nonempty `components`, one finite nonnegative weight
  per component and optional full vectors in `weights_by_type`. Every vector
  needs a positive weight. Zero weights skip evaluation. A TTL inside a
  mixture only expires its own contribution. The output is source quality
  times the weighted average of unit-quality scores.
- `DecayRegistry` supports the seven version-1 built-ins `exponential`,
  `half_life`, `linear`, `power_law`, `weibull`, `ttl` and `ensemble`. Specs use
  Python's snake_case parameter names. Use `names()` for the local list.
  Built-in names are reserved across all versions. Use `register` for a
  trusted, stateless Chronofy DecayFunction instance, `registerFunction` for
  a local function, or `registerFactory` for a factory that checks its params
  and returns such an instance. Only factories accept nonempty params.

```js
const { DecayRegistry } = require("chronofy");
const registry = new DecayRegistry();
registry.registerFunction("week", 1, (f, t) => Math.max(0, 1 - f.ageAt(t) / 7));
const config = {name: "week", version: 1, params: {}};
const curve = registry.fromJSON(DecayRegistry.canonicalJSON(config));
```

Pass external configuration as text through `fromJSON`, which rejects duplicate
keys, nonfinite numbers and excessive nesting or size. Use `build` for plain
local data. Only the local allowlist can supply executable code. Registry
plugins are probed on registration or construction and checked again on each
score. They must be pure and safe for arbitrary input. Runtime checks use `instanceof`. A structurally matching plain object does
not qualify as a subclass. Validation cannot isolate untrusted plugins. Runtime plugin calls receive a unit-quality copy.
Return a finite multiplier in [0, 1]. Functions registered via
`registerFunction` receive unit quality during validation too. DecayFunction
instances are also probed against the existing interface at other qualities.
All new batch paths use checked scalar evaluation in input order.

All declared fact fields are read explicitly, including prototype getters.
Each invocation gets independent observation, publication and query Dates
and structured-cloned metadata, including during plugin probes. Keep metadata
structured-cloneable and free of shared memory. The trusted `window_for`
lookup receives the original fact so version maps keyed by object identity
work. Keep that lookup read-only.

## Persisting a declaration

`BuiltinSpec` is the closed TypeScript union for the seven families, including
recursive ensembles. `DecaySpec` also permits local names and versions. For
storage use `DecayConfig<BuiltinSpec>` or the open `DecayConfig` envelope.

```js
const { DecayRegistry } = require("chronofy");
const registry = new DecayRegistry();
const declared = {name: "ttl", version: 1, params: {default_ttl: 2}};
const saved = registry.dumpConfig(declared);
const restored = registry.loadConfig(saved);
const migrated = registry.migrateConfig(JSON.stringify(declared));
console.log(saved === migrated); // true
```

`dumpConfig` emits a `chronofy.decay` object with version 1 and a `curve`
declaration. `migrateConfig` validates an old bare declaration or an existing
envelope and preserves every selected curve version. Neither operation calls
local factories or scoring functions. Both check names, versions, built-in
parameters and all mixture shapes. `loadConfig` requires the envelope and
checks the tree before dispatch. Custom factory-specific parameters can
only be checked by the trusted factory at construction. Legacy `fromJSON`
still reads a bare declaration. Config limits are 65,536 UTF-16 code units,
4,096 values and depth 32.

Supply raw JSON text when validating data from disk or another system.
Envelope and curve versions, including all ensemble children, must be JSON
integer tokens. Readers reject fractional or exponent notation even if the
value rounds to an integer. A type named `version` may still have a
fractional TTL. An already parsed JavaScript object cannot distinguish
`1`, `1.0` and `1.0000000000000001`.

## Discrete hazard forecasts

Supply 1–64 unique fields of kind `count` (nonnegative integer), `flag` (boolean)
or `real` (finite number). Freeze preprocessing with the model. The positive
schema version, ordered fields, units, centers and scales must match the
producer's schema. Absolute values of inputs and parameters may not exceed
1e12. Scales must be at least 1e-12. The 1–256 strictly increasing integer
interval ends are offsets in milliseconds, up to 315360000000. Supply
ASCII JSON up to 1 MiB. The freeze requires UTC Z and three fractional digits.
Use UTC instants within years 1 through 9999 including projected horizons.

Use `[a-z][a-z0-9_]{0,63}` for model, event, schema, feature and unit names
and exclude `prototype` and `constructor`. Source, reference and version IDs
use 1–256 printable ASCII characters without edge spaces. Include the latest
observation and availability of every contributing record in a history
aggregate, including delays in computing it. Maintain
`observed_at <= available_at <= as_of` and `frozen_at <= as_of`.
The application is responsible for truthful provenance.

Each interval logit is its intercept plus a dot product of weights with
`(value - center) / scale`. The sigmoid gives the conditional event probability
given survival through the previous endpoint. The cumulative survival is
the product of successive complements. Internally the algorithm keeps
multiplication residuals and accumulates log survival independently of
the displayed hazard. A displayed hazard can round to one while a tiny
survival remains representable. Use the forecast directly for conditioning.
Model outputs alone do not establish calibration.

This hand-set logistic model forecasts the risk of a replacement over one
hour. A count equal to its center gives a zero logit and a hazard of 0.5.

```js
{
  const { ContextualHazard, TemporalFact, TemporalWindow } = require("chronofy");
  const at = new Date("2025-01-01T00:00:00.000Z");
  const model = ContextualHazard.fromJSON(JSON.stringify({
    schema: "chronofy.hazard", version: 1, model_id: "shelf_v1",
    event: "replacement", frozen_at: at.toISOString(),
    feature_schema: {name: "shelf", version: 1, fields: [
      {name: "recent", kind: "count", unit: "issues", center: 2, scale: 1},
    ]},
    intervals: [{end_ms: 3600000, intercept: 0, weights: [1]}],
  }));
  const snapshot = {
    feature_schema: model.feature_schema, version_id: "v1", as_of: at,
    values: {recent: {value: 2, observed_at: at, available_at: at,
                      source: "catalog", reference: "fixture://shelf"}},
  };
  const forecast = model.predict(snapshot);
  console.log(forecast.conditional(0, 3600000)); // 0.5
  const fact = new TemporalFact({content: "Shelf update", timestamp: at,
    sourceQuality: 0.8, metadata: {version_id: "v1"}});
  const window = new TemporalWindow({valid_from: at, valid_to: null, known_from: at});
  console.log(model.score(snapshot, fact, window)); // [0.4]
}
```

`model.toJSON()` returns text for `ContextualHazard.fromJSON`. TypeScript
supports frozen logistic models. Use a matching fact metadata field `version_id`. Each feature must match the ordered schema
and be observed and available by `as_of`. Forecasts expose immutable
`hazards`, cumulative `survival` and `ends_ms`. Conditional survival uses
zero or exact endpoints and raises `NoSupport` if survival at the start
is zero. Scoring fixes knowledge at `as_of`, checks validity there and
at each endpoint, and multiplies survival by source quality once. An optional
fourth argument, `TTLDecay`, enforces expiry from the original fact timestamp.

## Frozen survival inference

`FrozenSurvival.fromJSON` accepts the separate `chronofy.survival` v1 model
exported by Python. The `SurvivalConfig` type documents all required fields.
The following hand-set software fixture shows the API.

```js
const { FrozenSurvival } = require("chronofy");
const estimate = {weights: [1], n: 1, iterations: 0, gap: 0};
const fit = FrozenSurvival.fromJSON(JSON.stringify({
  schema: "chronofy.survival", version: 1, freeze: "2026-01-01T00:00:00.000000Z",
  bank: [{family: "linear", scale: 10, shape: 1}],
  pooled: estimate,
  typed: [{kind: "event", estimate}],
  local: [{kind: "event", source: "library", estimate}],
}));
console.log(fit.conditional({
  age_days: 5, left_days: 0, right_days: null,
  kind: "event", source: "library", known_as_of: new Date("2026-01-02T00:00:00Z"),
})); // 0.5
```

Queries before the model freeze are rejected. Source-specific weights fall
back to type weights and then pooled weights. `conditional` computes
P(D > age | left < D ≤ right) in elapsed days. A null right endpoint models
right censoring. The result is one up to and including the left endpoint
and zero at or beyond a finite right endpoint. In the interior, zero or
unresolved conditioning mass raises the exported `NoSupport` error.
A component that genuinely assigns zero mass to the observations contributes
nothing. A numerically unresolved positive component causes the whole query
to fail with `NoSupport` so the remaining weights cannot silently take over.
The output is a unit-quality multiplier. The caller handles evidence
eligibility and reliability separately. Fitting and calibration stay in Python.

For a step table, the implementation subtracts stored probabilities before
taking logarithms, preserving even adjacent representable values. Continuous
curves use hazard increments and evaluate extreme ratios in log space. Each
component's conditional probability is weighted by its share of the evidence
mass. The tests in `test/portable.test.cjs` include exact discrete counts and
high-precision decimal references independent of the Python implementation.

Models require a common nonempty bank of at most 4,096 TTL, linear, Weibull,
power, invariant or right-continuous step curves. Both hierarchy levels are
required, with counts summing to their parents. Weights must be positive and
sum to one within 1e-12. The allowed convergence gap is [0, 1e-7]. Freeze
timestamps require UTC Z and six fractional digits ending in 000. Model limits
are 4,194,304 UTF-16 code units, 262,144 values and depth 32. Envelope versions
and model counts must be written as JSON integers.

## Interoperability limits

Use offset-qualified dates and millisecond-aligned instants across languages.
JavaScript Date cannot retain Python's microseconds. When sending elapsed
days to `conditional`, divide integer milliseconds by 86,400,000 once.
For instance, 302,400 milliseconds reaches the exclusive 0.0035-day expiry.
Do not round through seconds or use a score tolerance to decide a boundary.
If distinct instants collapse to one day value, the numeric API cannot
reconstruct the original times. Preserve the exact instants upstream.

Fact types, step names, model kinds and source identifiers must be strings
containing at least one character outside ECMAScript trim whitespace and
U+0085. This rule rejects all-whitespace mixtures including U+FEFF and
preserves nonblank identifiers exactly.

Existing npm `ageAt`
floors future ages to zero. New curves and registry builds give future
observations zero score. The registry selects the Python half-life fallback
of seven days while standalone npm HalfLifeDecay retains its one-day default.
The TemporalFact constructor requires positive quality. The new
score paths also handle zero on an existing fact. For safe existing object
lookups avoid fact types inherited from Object.prototype and the reserved
config keys `__proto__`, `constructor`, and `prototype`. Use exact, positive
integer versions up to 2147483647.
The canonical encoders are deterministic within each runtime. Compare parsed
specifications and scores with a tolerance across runtimes, since ordering
and numeric or Unicode encoding can differ.

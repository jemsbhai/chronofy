# Moving from Chronofy 0.1.x to 0.2.0

The public package name remains `chronofy` on both PyPI and npm. You
can keep your existing curves, filters, estimators and verifiers. There
is no required migration of stored facts. Add new time fields only when
your application has the corresponding information.

## Adopt one rule at a time

1. **Keep the current score as a reference.** Replay representative
   cases, including observations exactly on and just past your cutoff.
   `TemporalFact.age_at` still floors future observations to age zero.
   Existing backends can therefore score a future record as fresh.
   `TTLDecay`, `EnsembleDecay` and registry-built curves return zero
   for future observations. If availability matters, use a gate too.
2. **Choose the shape deliberately.** `LinearDecay` starts losing weight
   immediately. `TTLDecay` preserves full source quality until sudden
   expiry. Use `None` for an unbounded lifetime and zero to expire
   immediately. The TTL starts at observation. Compare stored units
   before replacing a gradual curve with a deadline.
3. **Separate hard rules from ranking.** Apply `AsOfDecay` around the
   complete scoring curve. Use stable version IDs and a local window
   lookup. Restrict evidence before ranking. An ineligible record can
   otherwise survive on similarity alone. Preserve the original ledger
   when recording a correction. Never guess past availability from the
   current version.
4. **Move configuration into data.** Keep an existing subclass if needed.
   Register trusted instances, functions and factories locally. Persist
   their explicit names and versions with `dump_config`. Older bare
   declarations can go through `migrate_config` without executing
   application factories. Store code revisions outside the JSON.
5. **Introduce fitted models only when evidence supports them.** An
   uncertain end with follow-up observations calls for [survival](survival.md).
   For future event risk given an explicit history, use [hazards](hazards.md).
   Treat the outputs as scores or model forecasts until separately validated.

## What travels between Python and TypeScript

| v1 schema | Python | TypeScript | Retain separately |
| --- | --- | --- | --- |
| `chronofy.decay` | `DecayRegistry.dump_config` / `load_config` | `dumpConfig` / `loadConfig` | Trusted plugin registrations and version windows |
| `chronofy.survival` | `LearnedDecay.to_json` / `from_json` | `FrozenSurvival.fromJSON` for conditional inference | Fit cohort, notice ledger and calibration data |
| `chronofy.calibration` | `ConfidenceMap.to_json` / `from_json` | Python only | Model and policy revisions, sensitive identifiers |
| `chronofy.hazard` | `ContextualHazard.to_json` / `from_json` | `toJSON` / `fromJSON` | Feature observations, provenance and any local callback |

Use original JSON text and integer version tokens. The serialization
methods return text, ready for their matching readers. Object order,
Unicode escaping and decimal formatting can differ. Compare parsed
parameters and allow a numerical tolerance for scores. Never use a
tolerance to decide whether a version is visible. For shared decisions
after gating, use `passes_threshold` or `passesThreshold`.

Use timezone-aware UTC instants aligned to milliseconds across runtimes.
Keep original timestamps in the ledger. JavaScript Dates cannot recover
lost microseconds. Pass numeric elapsed days to conditional survival only
after computing the elapsed time once. Set half-life defaults explicitly
when converting existing direct constructor calls. The registry uses
seven days, while the direct JavaScript default is one day. Avoid
JavaScript prototype keys for type names and config keys. See the
[npm guide](https://github.com/jemsbhai/chronofy/blob/python-v0.2.0/npm/README.md) for runtime details.

For reproducible deployment retain the package version, original inputs,
feature and plugin definitions, model JSON and time policy together.
On a schema, model or calibration mismatch, reject the artifact or return
to the matching versions. If the scoring or selection process changes,
recompute proposals and calibrate again on independent labels.

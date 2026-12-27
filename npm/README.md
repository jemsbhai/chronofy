# Chronofy for JavaScript and TypeScript

Use Chronofy to expire a notice, reconstruct the information available at a past cutoff, or estimate how long a version may remain current. The CommonJS package includes TypeScript declarations and has no runtime package dependencies.

## Quick start

Use Node.js 22 or 24. The following example uses a two-hour lifetime for opening hours and leaves archival facts unchanged after observation.

```sh
npm install chronofy@0.2.0
```

```js
const { TemporalFact, TTLDecay } = require("chronofy");
const issue = new TemporalFact({
  content: "The reading room closes at six.",
  factType: "hours",
  timestamp: new Date("2026-06-01T09:00:00Z"),
  sourceQuality: 0.8,
});
const ttl = new TTLDecay({default_ttl: null, ttl: {hours: 2}, time_unit: "hours"});
console.log(ttl.compute(issue, new Date("2026-06-01T10:59:59Z"))); // 0.8
console.log(ttl.compute(issue, new Date("2026-06-01T11:00:00Z"))); // 0
```

The score equals the source quality until the exclusive expiry boundary. A future observation scores zero. To enforce expiry before retrieval, remove expired candidates before ranking. A zero score can still enter a tie or a similarity blend.

## Choose a policy

| Question | API | Result |
| --- | --- | --- |
| Has a deadline passed? | `TTLDecay` | Hard expiry by type or default |
| Which past versions were available? | `TemporalWindow`, `AsOfDecay.isEligible` | Known, published and valid versions excluding withdrawals |
| How fresh is this fact? | `HalfLifeDecay`, `ExponentialDecay`, `LinearDecay`, `PowerLawDecay`, `WeibullDecay` | Age-based score |
| How do I blend several scores? | `EnsembleDecay` | Normalized mixture with optional type-specific weights |
| Can I save a custom configuration? | `DecayRegistry` | Versioned JSON resolved against trusted local code |
| How likely is a version to last given an observation interval? | `FrozenSurvival` | Conditional survival from a frozen model |
| How does history affect the next interval? | `ContextualHazard` | Hazards, cumulative survival and optionally gated scores |

See the [API reference](https://github.com/jemsbhai/chronofy/blob/npm-v0.2.0/npm/API.md) for parameter names, callback validation, temporal semantics and interchange formats. The npm tarball also includes `API.md` and both TypeScript examples.

## Run the TypeScript examples

In a project with the package installed, copy the examples into the project root and compile them against the installed declarations.

```sh
npm install --save-dev typescript@5.9.3
cp node_modules/chronofy/examples/*.ts .
npx tsc --strict --target ES2022 --module Node16 --outDir build schedule.ts forecast.ts
node build/schedule.js
node build/forecast.js
```

- [schedule.ts](https://github.com/jemsbhai/chronofy/blob/npm-v0.2.0/npm/examples/schedule.ts) runs an existing custom class, registers local code, restores a JSON declaration, blends curves by type and checks validity before ranking. The selected notice scores 0.60.
- [forecast.ts](https://github.com/jemsbhai/chronofy/blob/npm-v0.2.0/npm/examples/forecast.ts) loads both model formats. The two-hour survival is 0.125. The notice reaches its TTL at that horizon, so its score is zero.

These examples use illustrative data and hand-set coefficients. They demonstrate API behavior. Predictive accuracy and calibration require separate evaluation on relevant observations.

## Migration from 0.1.8

Keep existing `require("chronofy")` calls, class names, camelCase option fields, validation functions and estimator code. No data migration is required. The new declarations describe both APIs. Projects with a local ambient declaration for `chronofy` should remove the duplicate declaration before compiling.

1. Keep legacy decay classes where their existing behavior is desired. The standalone `HalfLifeDecay` default is one day. The portable registry defaults to seven days. Set it explicitly to preserve a one-day policy.
2. For an existing custom class, continue to extend `DecayFunction` and call `validateDecayFunction`. To refer to it in JSON, call `registry.register` with a stable name and version in every consuming process. A new registry starts with built-ins only.
3. Use snake_case for the new portable declarations. Save with `dumpConfig`, restore with `loadConfig`, and convert older bare JSON declarations with `migrateConfig`. Only trusted local registrations can provide callbacks. Never rehydrate executable model objects.
4. Keep `EnsembleMethod` for combining beta estimates. Use `EnsembleDecay` for blending the outputs of curves. Place any mandatory validity window and deadline outside the mixture.
5. Keep training and calibration in [Python](https://pypi.org/project/chronofy/). This JavaScript package runs frozen survival and logistic inference. Graph, embedding and Subjective Logic APIs remain Python-only. Each package has independent versioning.

## Development

In the repository's `npm` directory, run `npm ci`, then `npm test -- --ci`. This builds the TypeScript modules and declarations, checks a typed consumer and exercises both suites. Run `npm run build` before importing the source checkout after installing with lifecycle scripts disabled.

Use `npm run test:package -- /path/to/chronofy-0.2.0.tgz` to verify an exact tarball. This installs it offline in a fresh project, checks the legacy constructors and import paths, compiles the strict consumer, runs the documentation examples and exercises both behavior suites. The repository-only manifest checks run during `npm test`. The lockfile resolves Jest tooling with explicit `glob` and `minimatch` overrides. Recheck those pins with `npm audit --audit-level=low` and both test runtimes when updating development dependencies.

## Background and license

The original [Temporal-Logical Decay Architecture paper](https://doi.org/10.1109/IRI69576.2026.00090) describes the underlying framework. The package examples are software fixtures.

MIT © 2026 Muntaser Syed. See `LICENSE`.

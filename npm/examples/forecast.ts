/** Portable, hand-set coefficients for checking inference. */
import {
  ContextualHazard, FeatureSnapshot, FrozenSurvival, HazardConfig,
  SurvivalConfig, TemporalFact, TemporalWindow, TTLDecay,
} from "chronofy";

const estimate = {weights: [1], n: 1, iterations: 0, gap: 0};
const fitted: SurvivalConfig = {
  schema: "chronofy.survival", version: 1, freeze: "2026-01-01T00:00:00.000000Z",
  bank: [{family: "linear", scale: 10, shape: 1}],
  pooled: estimate, typed: [{kind: "notice", estimate}],
  local: [{kind: "notice", source: "library", estimate}],
};
const k = new Date("2026-01-02T00:00:00.000Z");
// A real application would supply the JSON exported by the Python fitter.
const lifetime = FrozenSurvival.fromJSON(JSON.stringify(fitted));
const p = lifetime.conditional({
  age_days: 5, left_days: 0, right_days: null, kind: "notice", source: "library",
  known_as_of: k,
});
if (Math.abs(p - 0.5) > 1e-12) throw new Error("Unexpected conditional lifetime");

const hour = 3_600_000;
const spec: HazardConfig = {
  schema: "chronofy.hazard", version: 1,
  model_id: "notice_v1", event: "replacement", frozen_at: k.toISOString(),
  feature_schema: {
    name: "revision_log", version: 1,
    fields: [{name: "recent", kind: "count", unit: "edits", center: 2, scale: 2}],
  },
  intervals: [
    {end_ms: hour, intercept: -1, weights: [1]},
    {end_ms: 2 * hour, intercept: Math.log(3), weights: [0]},
  ],
};
const model = ContextualHazard.fromJSON(JSON.stringify(spec));
const restored = ContextualHazard.fromJSON(model.toJSON());
const observed = new Date(k.getTime() - hour);
const snapshot: FeatureSnapshot = {
  feature_schema: spec.feature_schema, version_id: "notice-1", as_of: k,
  values: {recent: {
    value: 4, observed_at: observed, available_at: k,
    source: "library", reference: "fixture://history/notice-1",
  }},
};
const f = restored.predict(snapshot);
const issue = new TemporalFact({
  content: "Library notice", timestamp: observed, factType: "notice",
  sourceQuality: 0.8, metadata: {version_id: snapshot.version_id},
});
const scores = restored.score(snapshot, issue,
  new TemporalWindow({valid_from: observed, valid_to: null, known_from: k}),
  new TTLDecay({default_ttl: 3, time_unit: "hours"}),
);
// The notice is already an hour old at k. Its three-hour TTL excludes the second horizon.
if (Math.abs(f.conditional(hour, 2 * hour) - 0.25) > 1e-12 ||
    Math.abs(f.survival[1] - 0.125) > 1e-12 || scores[0] !== 0.4 || scores[1] !== 0) {
  throw new Error("Unexpected survival or expiry");
}
console.log("Five-day lifetime", p, "two-hour survival", f.survival[1].toFixed(3), "scores", scores);

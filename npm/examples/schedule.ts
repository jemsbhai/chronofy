/** A temporary library schedule. All dates and scores are illustrative. */
import {
  AsOfDecay, DecayFunction, DecayRegistry, EnsembleDecay, EpistemicFilter,
  Fact, HalfLifeDecay, TemporalFact, TemporalWindow, TTLDecay,
  passesThreshold, validateDecayFunction,
} from "chronofy";

const day = (n: number) => new Date(Date.UTC(2026, 5, n));
const issue = new TemporalFact({
  content: "The reading room closes at six.", factType: "hours",
  timestamp: day(1), publicationTimestamp: day(2), sourceQuality: 0.8,
  metadata: {version_id: "notice-1"},
});
const ttl = new TTLDecay({default_ttl: null, ttl: {hours: 2}, time_unit: "days"});
if (ttl.compute(issue, day(2)) !== 0.8 || ttl.compute(issue, day(3)) !== 0) {
  throw new Error("Expiry must use observation time and exclude the end");
}

// Existing classes can still be used directly and registered locally.
class Weekly extends DecayFunction {
  override compute(f: Fact, at: Date): number {
    return f.sourceQuality * Math.max(0, 1 - f.ageAt(at) / 7);
  }
}
const registry = new DecayRegistry();
registry.register("weekly", 1, validateDecayFunction(new Weekly()));
registry.registerFunction("two_days", 1, (f, at) => Math.max(0, 1 - f.ageAt(at) / 2));
const saved = registry.dumpConfig({name: "two_days", version: 1, params: {}});
const custom = registry.loadConfig(saved);
const weekly = registry.build({name: "weekly", version: 1, params: {}});
if (custom.compute(issue, day(2)) !== 0.4 || weekly.compute(issue, day(8)) !== 0) {
  throw new Error("Unexpected custom score");
}

// Mix soft scores first. A deadline inside a mixture affects only that arm.
const mix = new EnsembleDecay({
  components: [new HalfLifeDecay({defaultHalfLife: 1}), custom, ttl],
  weights: [1, 1, 1], weights_by_type: {hours: [1, 1, 2]},
});
const known = new TemporalWindow({
  valid_from: day(1), valid_to: day(10), known_from: day(2), withdrawn_at: day(4),
});
const gate = new AsOfDecay(mix, {
  valid_at: day(2),
  window_for: f => {
    if (f.metadata?.version_id !== "notice-1") throw new Error("Unknown version");
    return known;
  },
});
const asOf = day(2);
const eligible = [issue].filter(f => gate.isEligible(f, asOf) && ttl.compute(f, asOf) > 0);
const selected = new EpistemicFilter({decayFn: gate, threshold: 0.5}).filter(eligible, asOf);
const score = gate.compute(issue, asOf); // 0.8 × (0.5 + 0.5 + 2) / 4
if (gate.isEligible(issue, day(1)) || gate.isEligible(issue, day(4)) ||
    !passesThreshold(score, 0.6) || selected.length !== 1 || Math.abs(score - 0.6) > 1e-12) {
  throw new Error("Expected one visible notice before withdrawal");
}
console.log(selected[0].content, score.toFixed(2));

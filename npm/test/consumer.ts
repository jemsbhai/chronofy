// Compile against the emitted .d.ts files from the root import, as a client would.
import { AsOfDecay, DecayRegistry, EnsembleDecay, TemporalFact, TemporalWindow, TTLDecay } from "..";

const fact = new TemporalFact({
  content: "Library schedule", factType: "hours", timestamp: new Date("2026-06-01T00:00Z"),
});
const registry = new DecayRegistry();
registry.registerFunction("week", 1, (f, t) => Math.max(0, 1 - f.ageAt(t) / 7));
const ensemble = new EnsembleDecay({
  components: [
    registry.build({name: "week", version: 1, params: {}}),
    new TTLDecay({default_ttl: null, ttl: {hours: 2}}),
  ],
  weights: [1, 3],
});
const gate = new AsOfDecay(ensemble, {
  valid_at: new Date("2026-06-01T12:00Z"),
  window_for: f => new TemporalWindow({
    valid_from: f.timestamp, valid_to: null, known_from: f.timestamp,
  }),
});
const scores: number[] = gate.computeBatch([fact], new Date("2026-06-02T00:00Z"));
void scores;

// @ts-expect-error Expiry units are restricted.
new TTLDecay({default_ttl: 3, time_unit: "months"});
// @ts-expect-error No implicit fallback.
new TTLDecay({ttl: {hours: 1}});

import { BuiltinSpec, DecayConfig, FrozenSurvival, SurvivalConfig } from "..";
const envelope: DecayConfig<BuiltinSpec> = {
  schema: "chronofy.decay",
  version: 1,
  curve: {
    name: "ensemble", version: 1, params: {
      components: [{name:"weibull",version:1,params:{default_scale:2}}], weights:[1],
    },
  },
};
registry.loadConfig(registry.dumpConfig(envelope.curve));
// @ts-expect-error The parameter belongs to another family.
const bad: BuiltinSpec = {name:"half_life", version:1, params:{default_scale:2}};
void bad;
const estimate = {weights:[1], n:1, iterations:0, gap:0};
const fit: SurvivalConfig = {
  schema: "chronofy.survival", version: 1, freeze:"2026-01-01T00:00:00.000000Z",
  bank: [{family:"ttl",scale:7,shape:1}], pooled:estimate,
  typed:[{kind:"hours",estimate}], local:[{kind:"hours",source:"library",estimate}],
};
const prediction: number = FrozenSurvival.fromJSON(JSON.stringify(fit)).conditional({
  kind:"hours",source:"library",age_days:1,left_days:0,right_days:null,known_as_of:fact.timestamp,
});
void prediction;

import { passesThreshold } from "..";
const admitted: boolean = passesThreshold(prediction, 0.5);
void admitted;

import { ContextualHazard, FeatureSnapshot, Forecast, HazardConfig } from "..";
const config: HazardConfig = {
  schema:"chronofy.hazard", version:1, model_id:"shelf_v1", event:"replacement",
  frozen_at:"2025-01-01T00:00:00.000Z",
  feature_schema:{ name:"shelf", version:1, fields:[
    {name:"recent",kind:"count",unit:"issues",center:0,scale:1},
  ] },
  intervals:[{end_ms:3600000,intercept:0,weights:[0]}],
};
const hazard = ContextualHazard.fromJSON(JSON.stringify(config));
const current = new Date("2026-01-01T00:00:00Z");
const features: FeatureSnapshot = {
  feature_schema:hazard.feature_schema, version_id:"v1", as_of:current,
  values:{recent:{value:2, observed_at:current, available_at:current,
    source:"catalog",reference:"fixture://x"}},
};
const forecast: Forecast = hazard.predict(features);
const conditional: number = forecast.conditional(0, 3600000);
const horizonScores: readonly number[] = hazard.score(features,
  new TemporalFact({content:"Library", timestamp:current, metadata:{version_id:"v1"}}),
  new TemporalWindow({valid_from:current,valid_to:null,known_from:current}),
  new TTLDecay({default_ttl:1}));
void conditional;
void horizonScores;
// @ts-expect-error Predicted event probabilities are read-only.
forecast.hazards[0] = 0;
// @ts-expect-error Model schemas cannot be changed after loading.
hazard.feature_schema.fields[0].center = 1;

import { ExponentialDecay, STLVerifier, TemporalScorer, EpistemicFilter } from "..";
const legacy = ExponentialDecay.fromMeanReversionRate({hours: 0.25}, {timeUnit: "days"});
new EpistemicFilter({decayFn: legacy}).filter([fact], current);
new TemporalScorer({decayFn: ensemble}).rank([fact], [0.7], current);
new STLVerifier({decayFn: gate});

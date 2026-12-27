"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { AsOfDecay, DecayFunction, DecayRegistry, EnsembleDecay,
        TemporalFact, TemporalWindow, TTLDecay } = require("..");
const { EpistemicFilter, TemporalScorer, ReasoningStep, ReasoningTrace, STLVerifier,
        WeightedBlendScoring } = require("..");

const at = ms => new Date(Date.parse("2024-01-01T00:00:00Z") + ms);
const make = (options = {}) => new TemporalFact({
  content: "Train timetable", timestamp: at(0), sourceQuality: 0.8, ...options,
});
const window = (other = {}) => new TemporalWindow({
  valid_from: at(-100), valid_to: at(-10), known_from: at(5), known_until: at(30), ...other,
});
const constant = new TTLDecay({default_ttl: null});
const gate = (valid_at = at(-100), decay = constant, bounds = window()) =>
  new AsOfDecay(decay, {valid_at, window_for: () => bounds});

test("past valid time, later observation and publication, and both half-open ends", () => {
  const record = make({publicationTimestamp: at(10)});
  assert.equal(gate().isEligible(record, at(9)), false);
  assert.equal(gate().compute(record, at(10)), 0.8);
  assert.equal(gate().compute(record, at(29)), 0.8);
  assert.equal(gate().compute(record, at(30)), 0);
  assert.equal(gate().compute(make(), at(4)), 0);
  assert.equal(gate().compute(make(), at(5)), 0.8);
  assert.equal(gate().compute(make({timestamp: at(6)}), at(5)), 0);
  assert.equal(gate(at(-101)).compute(record, at(12)), 0);
  assert.equal(gate(at(-11)).compute(record, at(12)), 0.8);
  assert.equal(gate(at(-10)).compute(record, at(12)), 0);
  const open = gate(at(10), constant, window({valid_to:null, known_until:null}));
  assert.equal(open.compute(record, at(1e9)), 0.8);
  const bound = gate(at(-20), new TTLDecay({default_ttl:0.01, time_unit:"seconds"}));
  assert.equal(bound.isEligible(record, at(10)), true);
  assert.equal(bound.compute(record, at(10)), 0);
});

test("gate short circuits invalid facts before scoring and stays outside mixtures", () => {
  class Fault extends DecayFunction {compute() {throw new Error("invoked");}}
  const blocked = gate(at(-1), new Fault());
  assert.deepEqual(blocked.computeBatch([make(),make()], at(12)), [0,0]);
  assert.throws(() => gate(at(-100), new Fault()).compute(make(), at(12)), /invoked/);
  assert.equal(gate(at(-100), new Fault()).compute({...make(), sourceQuality:0}, at(12)), 0);
  assert.throws(() => new EnsembleDecay({components:[blocked, constant], weights:[1,1]}));
  assert.throws(() => new DecayRegistry().register("bad", 1, blocked));
  const mix = new EnsembleDecay({components:[constant, constant], weights:[1,1]});
  const guarded = gate(at(-20), mix);
  assert.deepEqual(guarded.computeBatch([make(),make({timestamp:at(9)})], at(8)), [0.8,0]);
  assert.equal(guarded.compute(make(), at(30)), 0);
});

test("offset timestamps across DST represent elapsed instants and Date inputs are copied", () => {
  const observed = new Date("2024-03-10T01:30:00-05:00");
  const query = new Date("2024-03-10T03:30:00-04:00");
  const fact = make({timestamp:observed});
  const decay = new TTLDecay({default_ttl:1, time_unit:"hours"});
  assert.equal(decay.compute(fact, new Date(query.getTime()-1)), 0.8);
  assert.equal(decay.compute(fact, query), 0);
  const start = new Date("2024-03-10T06:30:00Z");
  const bounds = new TemporalWindow({valid_from:start, valid_to:query, known_from:start});
  const g = gate(start, constant, bounds);
  start.setTime(0);
  assert.equal(g.compute(fact, query), 0.8);
});

test("invalid or absent bounds and timestamps fail closed", () => {
  for (const invalid of [{valid_from:at(-10)}, {valid_to:at(-200)}, {known_until:at(5)},
                         {known_from:null}, {valid_to:undefined}, {valid_to:new Date(NaN)}]) {
    assert.throws(() => window(invalid));
  }
  assert.throws(() => gate(at(-20), constant, null).compute(make(), at(20)));
  assert.throws(() => gate(new Date(NaN)));
  assert.throws(() => gate().compute(make({publicationTimestamp:"unknown"}), at(10)));
  assert.throws(() => gate().computeBatch([], new Date(NaN)));
  class TooHigh extends DecayFunction {compute() {return 0.95;}}
  assert.throws(() => gate(at(-100), new TooHigh()).compute(make(), at(10)));
});

test("filter, scorer and STL use the same eligible version; exclude before blended rank", () => {
  const old = make({source:"revision-1"});
  const current = make({source:"revision-2", timestamp:at(10)});
  const versions = new Map([
    [old, window({known_until:at(10)})], [current, window({known_from:at(10)})],
  ]);
  const decayFn = new AsOfDecay(constant, {valid_at:at(-50), window_for:f => versions.get(f)});
  const candidates = [old, current];
  const query = at(10);
  const eligible = candidates.filter(f => decayFn.isEligible(f, query));
  assert.deepEqual(eligible, [current]);
  const filter = new EpistemicFilter({decayFn, threshold:0.1});
  assert.deepEqual(filter.filter(candidates, query), eligible);
  const scorer = new TemporalScorer({decayFn, strategy:new WeightedBlendScoring(0.5)});
  assert.equal(scorer.rank(eligible, [0.1], query)[0].fact, current);
  const verifier = new STLVerifier({decayFn, threshold:0.5});
  const trace = factsUsed => new ReasoningTrace({
    queryTime:query, steps:[new ReasoningStep({stepIndex:0, content:"Check version", factsUsed})],
  });
  assert.equal(verifier.verify(trace(eligible)).satisfied, true);
  assert.equal(verifier.verify(trace(candidates)).satisfied, false);
  assert.equal(verifier.verify(trace(candidates)).weakestFact, old);
});

test("withdrawal is exclusive at cutoff and independent of requested target", () => {
  const withdrawn_at = at(15);
  const bounds = window({withdrawn_at});
  withdrawn_at.setTime(0);
  for (const target of [-100,-80,-11]) {
    const g = gate(at(target), constant, bounds);
    assert.equal(g.compute(make(), at(14)),0.8);
    assert.equal(g.isEligible(make(), at(15)),false);
    assert.equal(g.compute(make(), at(16)),0);
  }
  const never = gate(at(-15), constant, window({withdrawn_at:at(0)}));
  assert.equal(never.isEligible(make(), at(5)), false);
  assert.throws(() => window({withdrawn_at:new Date(NaN)}));
  assert.throws(() => window({withdrawn_at:"unknown"}));
});

test("gates stay outermost, including locally supplied eligibility policies", () => {
  class Policy extends DecayFunction {
    isEligible() {return true;}
    compute() {return 1;}
  }
  for (const inner of [gate(), new Policy()]) {
    assert.throws(() => gate(at(-30),inner));
    assert.throws(() => new EnsembleDecay({components:[inner],weights:[1]}));
    const registry = new DecayRegistry();
    assert.throws(() => registry.register("policy",1,inner));
    registry.registerFactory("policy",1,() => inner);
    assert.throws(() => registry.build({name:"policy",version:1,params:{}}));
  }
});

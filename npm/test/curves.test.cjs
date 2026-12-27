"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { HalfLifeDecay, validateDecayFunction } = require("..");
const { DecayFunction, DecayRegistry, EnsembleDecay, TTLDecay, TemporalFact } = require("..");
const vectors = require("./vectors.json");

const origin = Date.parse("2024-01-01T00:00:00Z");
const at = ms => new Date(origin + ms);
const item = (factType = "report", sourceQuality = 0.6) =>
  new TemporalFact({content: "Rail timetable", timestamp: at(0), factType, sourceQuality});
const expires = ttl => new TTLDecay({default_ttl: ttl});
const mix = (components, weights, weights_by_type) =>
  new EnsembleDecay({components, weights, weights_by_type});
const close = (a, b) => assert.ok(Math.abs(a - b) <= 1e-12, a + " vs " + b);
const invalid = [NaN, Infinity, -Infinity, -0.1, true, "1", [], {}];

test("all declarative families agree with the shared scalar and batch fixtures", () => {
  const registry = new DecayRegistry();
  let cases = 0;
  for (const {spec, type, q, ages_ms, expected} of vectors) {
    const curve = registry.build(spec);
    const fact = item(type, q);
    assert.equal(ages_ms.length, expected.length);
    for (const [i, age] of ages_ms.entries()) {
      const result = curve.compute(fact, at(age));
      close(result, expected[i]);
      assert.deepEqual(curve.computeBatch([fact, fact], at(age)), [result, result]);
      cases++;
    }
  }
  assert.equal(cases, 28);
});

test("step boundary, invariant, zero, defensive copies and no future visibility", () => {
  for (const [time_unit, divisor] of [["seconds", 1000], ["hours", 3600000], ["days", 86400000]]) {
    const ttl = {report: 0.5, archive: null, preview: 0};
    const curve = new TTLDecay({default_ttl: 1, time_unit, ttl});
    ttl.report = null;
    const batch = [item(), item("archive"), item("preview"), item("other")];
    assert.deepEqual(curve.computeBatch(batch, at(-1)), [0,0,0,0]);
    assert.deepEqual(curve.computeBatch(batch, at(0)), [0.6,0.6,0,0.6]);
    assert.deepEqual(curve.computeBatch(batch, at(divisor / 2 - 1)), [0.6,0.6,0,0.6]);
    assert.deepEqual(curve.computeBatch(batch, at(divisor / 2)), [0,0.6,0,0.6]);
    assert.deepEqual(curve.computeBatch(batch, at(divisor)), [0,0.6,0,0]);
    assert.deepEqual(curve.computeBatch([], at(0)), []);
    assert.equal(curve.getBeta("report"), null);
    assert.equal(validateDecayFunction(curve), curve);
  }
  assert.equal(item().ageAt(at(-1)), 0);
  assert.equal(expires(null).compute(item(), at(-1)), 0);
});

test("typed numeric/time/fact validation also handles post-construction corruption", () => {
  for (const x of invalid.concat(undefined)) {
    assert.throws(() => expires(x));
    assert.throws(() => new TTLDecay({default_ttl: 2, ttl: {report: x}}));
  }
  for (const x of ["minutes", ["hours"], null, 123]) {
    assert.throws(() => new TTLDecay({default_ttl: 1, time_unit: x}));
  }
  for (const ttl of [[], {" ": 1}, {constructor: 1}]) {
    assert.throws(() => new TTLDecay({default_ttl: 1, ttl}));
  }
  for (const curve of [expires(null), mix([expires(1)], [1])]) {
    for (const sourceQuality of invalid.concat(1.1)) {
      assert.throws(() => curve.compute({...item(), sourceQuality}, at(0)));
    }
    assert.equal(curve.compute({...item(), sourceQuality: 0}, at(0)), 0);
    assert.throws(() => curve.compute({...item(), timestamp: new Date(NaN)}, at(0)));
    assert.throws(() => curve.computeBatch([], new Date(NaN)));
    assert.throws(() => curve.compute(item(), "2024-01-01"));
  }
});

test("mixtures honor typed weights, skip zero weights and apply q once at any depth", () => {
  class Inspect extends DecayFunction {
    compute(fact) {
      assert.equal(fact.sourceQuality, 1);
      assert.equal(fact.ageAt(fact.timestamp), 0);
      return 0.5;
    }
  }
  class Skip extends DecayFunction {
    compute() {throw new Error("not active");}
  }
  const components = [new Inspect(), expires(0), new Skip()];
  const weights = [1, 1, 0];
  const typed = {archive: [2, 0, 0]};
  const base = mix(components, weights, typed);
  components[0] = new Skip();
  weights[0] = 99;
  typed.archive[1] = 99;
  const nested = mix([base, expires(null)], [3,1]);
  const fact = item();
  close(base.compute(fact, at(0)), 0.15);
  close(base.compute(item("archive"), at(0)), 0.3);
  close(nested.compute(fact, at(0)), 0.6 * (0.75 * 0.25 + 0.25));
  assert.equal(fact.sourceQuality, 0.6);
  assert.equal(nested.compute(fact, at(-1)), 0);
  assert.equal(validateDecayFunction(nested), nested);
  for (const w of [Number.MAX_VALUE, Number.MIN_VALUE]) {
    close(mix([expires(null), expires(0)], [w,w]).compute(fact, at(0)), 0.3);
  }
});

test("malformed vectors, components and scores fail closed", () => {
  const pair = [expires(null), expires(0)];
  for (const v of [[0,0], [1], [1,1,1], null, "01", new Array(2),
                   ...invalid.map(x => [1,x])]) {
    assert.throws(() => mix(pair, v));
    assert.throws(() => mix(pair, [1,1], {archive:v}));
  }
  assert.throws(() => mix([], []));
  assert.throws(() => mix([{}], [1]));
  for (const bad of invalid.concat(1.01)) {
    class Fault extends DecayFunction { compute() {return bad;} }
    const curve = mix([new Fault()], [1]);
    assert.throws(() => curve.computeBatch([item()], at(1)));
  }
});

test("fixed-weight mixtures of nonincreasing curves stay bounded and nonincreasing", () => {
  const components = [expires(0.5), new HalfLifeDecay({defaultHalfLife: 2}), expires(null)];
  for (let i = 0; i < 25; i++) {
    const curve = mix(components, [i, 24-i, i%4]);
    const facts = [item("forecast", 1), item("report", (i+1)/25)];
    let previous = facts.map(f => f.sourceQuality);
    for (let j = 0; j < 80; j++) {
      const query = at(j * 3600000);
      const next = curve.computeBatch(facts, query);
      assert.deepEqual(next, facts.map(f => curve.compute(f, query)));
      next.forEach((x, k) => assert.ok(x >= 0 && x <= previous[k]));
      previous = next;
    }
  }
});

test("fractional and large TTLs expire at the first representable instant", () => {
  const ttl = default_ttl => new TTLDecay({default_ttl, time_unit: "seconds"});
  assert.equal(ttl(0.0011).compute(item(), at(1)), 0.6);
  assert.equal(ttl(0.0011).compute(item(), at(2)), 0);
  assert.equal(ttl(Number.MIN_VALUE).compute(item(), at(0)), 0.6);
  assert.equal(ttl(Number.MIN_VALUE).compute(item(), at(1)), 0);
  const first = new Date(-8640000000000000);
  const last = new Date(8640000000000000);
  const fact = new TemporalFact({content:"History", timestamp:first});
  assert.equal(ttl(17280000000000).compute(fact, new Date(last.getTime() - 1)), 1);
  assert.equal(ttl(17280000000000).compute(fact, last), 0);
  assert.equal(ttl(Number.MAX_VALUE).compute(fact, last), 1);
});

test("equal values preserve their range under rounding and underflow", () => {
  for (const constant of [1, Number.MIN_VALUE, 0.5]) {
    class Fixed extends DecayFunction {compute() {return constant;}}
    for (const weights of [[1,1],[1,9]]) {
      const curve = mix([new Fixed(), new Fixed()], weights);
      assert.equal(curve.compute(item("report", 1), at(0)), constant);
      const returned = curve.weightsFor("report");
      returned[0] = 55;
      close(curve.weightsFor("report")[0], 1 / (weights[0] + weights[1]));
    }
  }
});

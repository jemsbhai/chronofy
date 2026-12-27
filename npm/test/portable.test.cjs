"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { AsOfDecay, DecayRegistry, EnsembleDecay, FrozenSurvival, NoSupport,
        TemporalFact, TemporalWindow, TTLDecay } = require("..");

const kernel = (family, scale, shape = 1) => ({family, scale, shape});
const freeze = "2026-01-01T00:00:00.000000Z";
const source = "library", kind = "event";
function data(bank, weights = [1]) {
  const estimate = {weights, n:1, iterations:0, gap:0};
  return {schema:"chronofy.survival", version:1, freeze, bank, pooled:estimate,
    typed:[{kind, estimate}], local:[{kind, source, estimate}]};
}
const load = (bank, weights) => FrozenSurvival.fromJSON(JSON.stringify(data(bank, weights)));
const args = (age_days, left_days = 0, right_days = null) =>
  ({age_days, left_days, right_days, kind, source, known_as_of:new Date(freeze)});
function close(actual, expected) {
  assert.ok(Math.abs(actual-expected) <= 1e-14 + 1e-13 * Math.abs(expected),
    'expected '+expected+', observed '+actual);
}

test("decimal day boundary stays exact on the millisecond grid", () => {
  const fact = new TemporalFact({content:"Schedule", timestamp:new Date(0)});
  const ttl = new TTLDecay({default_ttl:0.0035});
  const models = [
    load([kernel("ttl",0.0035)]),
    load([{family:"steps",name:"cut",grid:[0,0.0035],values:[1,0]}]),
  ];
  for (const ticks of [302399,302400,302401]) {
    const expected = Number(ticks < 302400);
    assert.equal(ttl.compute(fact, new Date(ticks)),expected);
    for (const model of models) assert.equal(model.conditional(args(ticks / 86400000)),expected);
  }
});

test("one-ulp step losses keep their exact ratios even when logarithms coincide", () => {
  for (const [x,u] of [[Math.exp(-100), 2**-197], [5*Number.MIN_VALUE, Number.MIN_VALUE]]) {
    const sample = {family:"steps",name:"tail",grid:[0,1,2,3],values:[1,x,x-u,x-2*u]};
    assert.equal(x - (x-u),u);
    const query = args(2,1,3);
    // The numerator contains one unit of step mass, the denominator two.
    assert.equal(load([sample]).conditional(query),0.5);
    // A TTL expiring at 3 contributes one more unit to each.
    close(load([sample,kernel("ttl",3)],[1,u]).conditional(query),2/3);
    close(load([kernel("ttl",3),sample],[u,1]).conditional(query),2/3);
  }
});

test("analytic references for extreme power and Weibull ratios and narrow intervals", () => {
  // Independent 110-digit Decimal references from the exact binary64 inputs.
  // S(t) = (1+t/s)^(-k) or exp(-(t/s)^k). Use (S(t)-S(R))/(S(L)-S(R)).
  // For the tiny Weibull interval, H(R) cancels analytically: use
  // (1-(t/R)^k)/(1-(L/R)^k), with relative error at most H(R).
  const u = Number.EPSILON;
  for (const [family,scale,shape,left,t,right,reference] of [
    ["power",1e-310,0.001,0,1,null,0.4897788193684462],
    ["power",1e-310,0.001,1,2,null,0.9993070929904525],
    ["power",1e-310,0.001,1,2,3,0.36894234256407016],
    ["power",1e308,0.5,1e308,1.2e308,1.4e308,0.46587963909282815],
    ["weibull",1e-310,0.001,0,1,null,0.12980292443247549],
    ["weibull",1e308,0.001,0,1e-310,null,0.7858490582309611],
    ["weibull",1e100,1e15,1,1+u,1+2*u,0.5552841942281055],
    ["power",1,0.5,1,1+u,1+2*u,0.49999999999999994],
    ["weibull",1,2,1,1+u,1+2*u,0.49999999999999994],
    ["linear",1e308,1,1,1+u,1+2*u,0.5],
  ]) close(load([kernel(family,scale,shape)]).conditional(args(t,left,right)),reference);
});

test("true zero component support can be skipped but a numerical failure is explicit", () => {
  const ttl = kernel("ttl",3);
  const query = args(2,1,3);
  assert.equal(load([ttl,kernel("invariant",1)],[0.25,0.75]).conditional(query),1);
  for (const curve of [kernel("weibull",1e-310,2), kernel("weibull",1e308,1e308),
                       kernel("power",1e-310,1e308)]) {
    assert.throws(() => load([ttl,curve],[0.25,0.75]).conditional(query),NoSupport);
  }
});

test("strict raw declaration versions at arbitrary depth and key order", () => {
  const registry = new DecayRegistry();
  const leaf = '{"name":"ttl","params":{"default_ttl":2},"version":1}';
  const mix = child => '{"params":{"components":['+leaf+','+child+'],"weights":[1,1]},"version":1,"name":"ensemble"}';
  const envelope = child => '{"curve":'+child+',"version":1,"schema":"chronofy.decay"}';
  for (const raw of ["1.0", "1.0000000000000001", "1e0", "0.99999999999999999", "true", '"1"']) {
    const bad = leaf.replace('"version":1','"\\u0076ersion": '+raw);
    for (const tree of [bad,mix(bad),mix(mix(bad))]) {
      assert.throws(() => registry.fromJSON(tree));
      assert.throws(() => registry.migrateConfig(tree));
      assert.throws(() => registry.loadConfig(envelope(tree)));
      assert.throws(() => registry.migrateConfig(envelope(tree)));
    }
  }
  // "version" is a legal fact type. Its TTL and local parameters are data.
  const valid = leaf.replace('"default_ttl":2','"default_ttl":2,"ttl":{"version":0.125}');
  assert.doesNotThrow(() => registry.loadConfig(envelope(mix(mix(valid)))));
  registry.registerFactory("local",1, p => new TTLDecay({default_ttl:p.version}));
  const local = '{"name":"local","version":1,"params":{"version":0.1}}';
  assert.doesNotThrow(() => registry.fromJSON(local));
});

test("blank and non-string identifiers are rejected before fallback", () => {
  const registry = new DecayRegistry();
  const model = load([kernel("ttl",3)]);
  const ttl = new TTLDecay({default_ttl:null});
  const mix = new EnsembleDecay({components:[ttl],weights:[1]});
  const fact = new TemporalFact({content:"Schedule",timestamp:new Date(0)});
  const gate = new AsOfDecay(ttl, {valid_at:new Date(0),window_for:() => new TemporalWindow({
    valid_from:new Date(0),valid_to:null,known_from:new Date(0),
  })});
  for (const x of [null, undefined, 0, 1, true, {}, [], "", "\u0085", "\ufeff", " \u0085\ufeff\t"]) {
    assert.throws(() => model.conditional({...args(0),kind:x}));
    assert.throws(() => model.conditional({...args(0),source:x}));
    assert.throws(() => load([{family:"steps",name:x,grid:[0],values:[1]}]));
    for (const curve of [ttl,mix,gate,registry.build({name:"linear",version:1,params:{}})]) {
      assert.throws(() => curve.compute({...fact,factType:x},new Date(0)));
    }
    if (typeof x === "string") {
      assert.throws(() => new TTLDecay({default_ttl:null,ttl:{[x]:1}}));
      assert.throws(() => registry.fromJSON(JSON.stringify({name:"linear",version:1,params:{rate:{[x]:1}}})));
    }
  }
  for (const k of ["\u001c","\u0085named", "\ufeffnamed"]) {
    assert.equal(model.conditional({...args(0),kind:k}),1);
  }
});

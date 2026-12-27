"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { AsOfDecay, DecayRegistry, EnsembleDecay, TemporalFact, TemporalWindow,
        TTLDecay, passesThreshold } = require("..");

const origin = new Date(0);
const current = new Date(1000);
const ttl = default_ttl => new TTLDecay({default_ttl});
const mix = (components, weights) => new EnsembleDecay({components, weights});

class GetterFact {
  get factType() {return "expired";}
  get content() {return "Station schedule";}
  get sourceQuality() {return 0.6;}
  get source() {return "library";}
  get metadata() {return {version:17};}
  get timestamp() {return origin;}
  get publicationTimestamp() {return new Date(500);}
  ageAt(time) {return Math.max(0, (+time - +this.timestamp) / 86400000);}
}

test("getters preserve typed expiry through registration and nested batches", () => {
  const registry = new DecayRegistry();
  const typed = new TTLDecay({default_ttl:null, ttl:{expired:0}});
  const instance = name => registry.build({name,version:1,params:{}});
  registry.register("typed", 1, typed);
  registry.registerFactory("wrapped", 1, () => mix([typed], [1]));
  const getters = new GetterFact();
  const plain = new TemporalFact({
    content:getters.content, timestamp:origin, sourceQuality:0.6, factType:"expired",
  });
  for (const curve of [typed, mix([typed],[1]), instance("typed"), instance("wrapped"),
                       mix([mix([instance("wrapped")],[1]),instance("typed")],[2,1])]) {
    assert.equal(curve.compute(getters,origin),0);
    assert.deepEqual(curve.computeBatch([getters, plain],current),[0,0]);
  }

  registry.registerFunction("provenance", 1, (fact, time) => {
    if (fact.factType === "general") return 1; // core validation probes
    assert.equal(fact.content,getters.content);
    assert.equal(fact.factType,getters.factType);
    assert.equal(fact.source,getters.source);
    assert.deepEqual(fact.metadata,getters.metadata);
    assert.deepEqual(fact.timestamp,origin);
    assert.deepEqual(fact.publicationTimestamp,getters.publicationTimestamp);
    assert.equal(fact.ageAt(time),getters.ageAt(time));
    assert.equal(fact.sourceQuality,1);
    return 0.5;
  });
  const custom = instance("provenance");
  const nested = mix([mix([custom],[1])],[1]);
  const gate = new AsOfDecay(nested, {valid_at:origin,window_for:() =>
    new TemporalWindow({valid_from:origin,valid_to:null,known_from:origin})});
  for (const curve of [custom,nested,gate]) {
    assert.equal(curve.compute(getters,current),0.3);
    assert.deepEqual(curve.computeBatch([getters,getters],current),[0.3,0.3]);
  }
  assert.equal(gate.isEligible(getters,new Date(499)),false);
  assert.equal(gate.isEligible(getters,new Date(500)),true);
});

test("weight and score summation preserve the exact half-score tie", () => {
  const on = ttl(null), off = ttl(0);
  const fact = new TemporalFact({content:"Schedule",timestamp:origin});
  for (const weights of [[1,4,1,6],[1,1,4,6],[4,1,1,6]]) {
    const curve = mix([on,on,on,off],weights);
    const score = curve.compute(fact,origin);
    assert.equal(score,0.5);
    assert.equal(passesThreshold(score,0.5),true);
    assert.deepEqual(curve.computeBatch([fact],origin),[0.5]);
  }
});

test("rounded soft decisions validate inputs, require positive scores and preserve ties", () => {
  for (const [score, threshold, expected] of [
    [0,0,false],[-0,0,false],[Number.MIN_VALUE,0,true],[0.49999999999999994,0.5,true],
    [0.5-0.49e-12,0.5,true],[0.5-0.51e-12,0.5,false],[0.5,0.5+0.51e-12,false],
    [1e-12,1.5e-12,false],[1.5e-12,2e-12,true],[1,1,true],[1e-13,4e-13,true],
  ]) assert.equal(passesThreshold(score,threshold),expected);
  for (const bad of [null,undefined,NaN,Infinity,-Infinity,-0.1,1.01,true,"1"]) {
    assert.throws(() => passesThreshold(bad,0));
    assert.throws(() => passesThreshold(0,bad));
  }
});

test("reject an expired inner gate even if an outer window admits the version", () => {
  const fact = new TemporalFact({content:"Schedule", timestamp:origin});
  const gate = (backend, end) => new AsOfDecay(backend, {
    valid_at:new Date(1), window_for:() =>
      new TemporalWindow({valid_from:origin,valid_to:end,known_from:origin}),
  });
  const inner = gate(ttl(null),new Date(1));
  assert.equal(inner.isEligible(fact,current),false);
  assert.equal(passesThreshold(inner.compute(fact,current),0),false);
  assert.throws(() => gate(inner,null),TypeError);
  assert.equal(gate(ttl(null),new Date(2)).isEligible(fact,current),true);
});

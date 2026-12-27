"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { DecayFunction, DecayRegistry, TTLDecay, TemporalFact } = require("..");
const { HalfLifeDecay } = require("..");
const at = new Date("2024-01-01T00:00:00Z");
const item = new TemporalFact({timestamp: at, sourceQuality: 0.5,
  factType: "timetable", content: "Community train service"});
const spec = (name, params = {}, version = 1) => ({name, version, params});

test("registration is isolated, deterministic, versioned and quality-aware", () => {
  const a = new DecayRegistry(), b = new DecayRegistry();
  a.register("service", 1, new TTLDecay({default_ttl: 1}));
  a.registerFunction("service", 2, (fact, query) => fact.ageAt(query) === 0 ? 0.5 : 0.1);
  let calls = 0;
  a.registerFactory("service", 3, p => {
    calls++;
    assert.equal(typeof p.hours, "number");
    const curve = new TTLDecay({default_ttl:p.hours, time_unit:"hours"});
    p.hours = 0;
    return curve;
  });
  const config = spec("service", {hours:2}, 3);
  const detached = DecayRegistry.canonicalJSON(config);
  assert.equal(detached, DecayRegistry.canonicalJSON({params:{hours:2}, version:3, name:"service"}));
  assert.equal(calls, 0);
  const curves = [a.build(spec("service")), a.build(spec("service", {}, 2)),
                  a.fromJSON(detached), a.build(config)];
  assert.equal(calls, 2);
  assert.equal(config.params.hours, 2);
  assert.deepEqual(curves.map(c => c.compute(item, at)), [0.5,0.25,0.5,0.5]);
  assert.deepEqual(curves.map(c => c.compute(item, new Date(at.getTime()+7200000))), [0.5,0.05,0,0]);
  assert.deepEqual(curves.map(c => c.compute(item, new Date(0))), [0,0,0,0]);
  assert.deepEqual(a.names(), [...a.names()].sort());
  assert.throws(() => b.build(config));
  assert.throws(() => a.build(spec("service", {x:1})));
  assert.throws(() => a.build(spec("service", {}, 4)));
  assert.throws(() => a.registerFunction("service", 2, () => 0));
  for (const id of b.names()) assert.throws(() => a.registerFunction(id.split("@")[0], 2, () => 0));
});

test("custom function and factory validation covers probes and runtime", () => {
  const a = new DecayRegistry();
  for (const invalid of [Infinity, NaN, -1, 1.1, "1", false, null]) {
    assert.throws(() => a.registerFunction("invalid", 1, () => invalid));
  }
  class BadBatch extends DecayFunction {
    compute() {return 0.5;}
    computeBatch() {return [];}
  }
  assert.throws(() => a.register("short", 1, new BadBatch()));
  a.registerFactory("broken", 1, () => ({}));
  assert.throws(() => a.build(spec("broken")));
  assert.throws(() => a.registerFactory("class", 1, "/path"));
  a.registerFunction("rare", 1, fact => fact.factType === "timetable" ? NaN : 0.5);
  const bad = a.build(spec("rare"));
  assert.throws(() => bad.computeBatch([item], at));
  assert.throws(() => bad.compute(item, at));
  assert.throws(() => a.register("object", 1, {compute: () => 0}));
});

test("legacy defaults remain unchanged outside the registry", () => {
  const a = new DecayRegistry();
  const nextDay = new Date(at.getTime()+86400000);
  const original = new HalfLifeDecay();
  assert.equal(original.compute(item, nextDay), 0.25);
  assert.equal(original.compute(item, new Date(0)), 0.5);
  const built = a.build(spec("half_life"));
  assert.equal(built.compute(item, nextDay), 0.5 * Math.pow(0.5, 1/7));
  assert.equal(built.getBeta("timetable"), Math.LN2/7);
  assert.equal(built.compute(item, new Date(0)), 0);
  assert.equal(original.compute(item, nextDay), 0.25);
  const mix = a.build(spec("ensemble", {
    components:[spec("ttl", {default_ttl:1}), spec("half_life", {half_life:{timetable:1}})],
    weights:[1,1],
  }));
  assert.equal(mix.compute(item, nextDay), 0.125);
});

test("only bounded JSON data and exact config fields are accepted", () => {
  const a = new DecayRegistry();
  for (const name of ["", "A", "a.b", "a/../foo", "a".repeat(65), null, 4]) {
    assert.throws(() => a.registerFunction(name, 1, () => 0));
  }
  for (const version of [0, -1, 0.5, 2**31, "1", null, NaN, Infinity, true]) {
    assert.throws(() => a.build(spec("linear", {}, version)));
  }
  for (const config of [
    {name:"linear", version:1}, {name:"linear", params:{}},
    {...spec("linear"), import:"module"}, spec("ttl"), spec("ttl", {default_ttl:NaN}),
    spec("ttl", {default_ttl:1, typo:true}), spec("linear", {rate:{x:Infinity}}),
    spec("linear", {defaultRate:4}), spec("linear", {time_unit:["days"]}),
    spec("exponential", {beta:{toString:1}}), spec("ttl", {default_ttl: () => 1}),
    spec("linear", []), spec("linear", new Date()), spec("ensemble", {components:[]}),
  ]) assert.throws(() => a.build(config));
  let calls = 0;
  a.registerFactory("safe", 1, () => {calls++; return new TTLDecay({default_ttl:null});});
  const getter = {get x() {calls++; return 1;}};
  const cycle = {}; cycle.self = cycle;
  for (const params of [cycle, getter, {x:new Array(2)}, {x:undefined}, {x:Symbol()},
                        {x:Array(4096).fill(0)}, {x:"a".repeat(65536)}]) {
    assert.throws(() => a.build(spec("safe", params)));
  }
  assert.equal(calls, 0);
});

test("duplicate keys, including escaped keys, cannot override a spec", () => {
  const a = new DecayRegistry();
  for (const text of [
    '{"name":"ttl","name":"linear","version":1,"params":{}}',
    '{"name":"ttl","version":1,"params":{"default_ttl":1,"default_\\u0074tl":0}}',
    '{"name":"ttl","version":1,"params":{"default_ttl":1e999}}',
    '{"name":"linear","version":1,"params":{"rate":{"__proto__":4}}}',
    ' '.repeat(65537), "not valid JSON",
  ]) assert.throws(() => a.fromJSON(text));
  const nested = spec("ensemble", {
    components:[spec("ttl", {default_ttl:1, ttl:{'a"{}:b':0}}), spec("ttl", {default_ttl:0})],
    weights:[1,1],
  });
  assert.equal(a.fromJSON(JSON.stringify(nested)).compute(item, at), 0.25);
});

test("local functions see unit reliability during probes, scoring and composition", () => {
  const a = new DecayRegistry();
  let count = 0;
  a.registerFunction("normalized", 1, fact => {
    count++;
    assert.equal(fact.sourceQuality, 1);
    return 0.8;
  });
  assert.ok(count > 0);
  assert.equal(a.build(spec("normalized")).compute(item, at), 0.4);
  const ensemble = a.build(spec("ensemble", {
    components:[spec("normalized"), spec("ttl", {default_ttl:0})], weights:[1,1],
  }));
  assert.deepEqual(ensemble.computeBatch([item, item], at), [0.2,0.2]);
  assert.equal(item.sourceQuality, 0.5);
});

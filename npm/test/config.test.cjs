"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { AsOfDecay, DecayFunction, DecayRegistry, EnsembleDecay,
        TTLDecay, TemporalFact, TemporalWindow } = require("..");
const fixtures = require("./vectors.json");
const at = ms => new Date(Date.parse("2024-01-01T00:00:00Z") + ms);
const fact = () => new TemporalFact({
  timestamp:at(0), publicationTimestamp:at(10), sourceQuality:0.7,
  content:"Monthly schedule", metadata:{nested:{count:3, last:at(0)}},
});
const spec = (name, params = {}) => ({name, version:1, params});
const envelope = curve => ({schema:"chronofy.decay", version:1, curve});
const mix = (components, weights) => spec("ensemble", {components, weights});

test("all seven families round-trip through the config envelope and legacy migration", () => {
  const registry = new DecayRegistry();
  for (const row of fixtures) {
    const text = registry.dumpConfig(row.spec);
    assert.deepEqual(JSON.parse(text), envelope(row.spec));
    assert.equal(registry.migrateConfig(JSON.stringify(row.spec)), text);
    assert.equal(registry.migrateConfig(text), text);
    const curve = registry.loadConfig(text);
    const sample = new TemporalFact({timestamp:at(0), sourceQuality:row.q,
                                     factType:row.type, content:"Schedule"});
    row.ages_ms.forEach((age, i) =>
      assert.ok(Math.abs(curve.compute(sample, at(age)) - row.expected[i]) <= 1e-12));
  }
});

test("migration validates the full tree without dispatching plugins", () => {
  const registry = new DecayRegistry();
  let calls = 0;
  registry.registerFactory("local", 1, params => {
    calls++;
    return new TTLDecay(params);
  });
  registry.register("instance", 1, new TTLDecay({default_ttl:0}));
  const plugin = spec("local", {default_ttl:null});
  const parent = mix([plugin, spec("instance")], [1,1]);
  const saved = registry.dumpConfig(parent);
  assert.equal(registry.migrateConfig(JSON.stringify(parent)), saved);
  assert.equal(registry.migrateConfig(saved), saved);
  assert.throws(() => new DecayRegistry().migrateConfig(saved));
  for (const curve of [
    mix([plugin, spec("instance", {x:1})], [1,1]),
    mix([plugin, spec("ttl", {default_ttl:-1})], [1,1]),
    mix([plugin, spec("unknown")], [1,1]),
    mix([plugin], [1,1]), mix([plugin], [0]),
    mix([plugin, mix([spec("linear", {invalid:1})], [1])], [1,1]),
  ]) {
    assert.throws(() => registry.dumpConfig(curve));
    assert.throws(() => registry.migrateConfig(JSON.stringify(curve)));
    assert.throws(() => registry.loadConfig(JSON.stringify(envelope(curve))));
  }
  assert.equal(calls, 0);
  assert.equal(registry.loadConfig(saved).compute(fact(),at(0)),0.35);
  assert.equal(calls,1);
});

test("strict envelope validation rejects wrong schemas, unknown fields and duplicate keys", () => {
  const registry = new DecayRegistry();
  const declaration = spec("linear");
  const good = envelope(declaration);
  assert.throws(() => registry.loadConfig(JSON.stringify(declaration)));
  for (const bad of [
    {...good, schema:"chronofy.survival"}, {...good, version:true},
    {...good, version:2}, {...good, curve:undefined},
    {...good, extra:true}, {...good, curve:good}, {...good, curve:[]},
    {...good, curve:spec("unknown")}, {...good, curve:{...declaration,import:"custom.js"}},
  ]) {
    assert.throws(() => registry.loadConfig(JSON.stringify(bad)));
    assert.throws(() => registry.migrateConfig(JSON.stringify(bad)));
  }
  for (const text of [
    '{"schema":"chronofy.decay","version":1.0000000000000001,"curve":{"name":"linear","version":1,"params":{}}}',
    '{"schema":"chronofy.decay","version":1,"\\u0076ersion":1,"curve":{"name":"linear","version":1,"params":{}}}',
    '{"schema":"chronofy.decay","version":1,"curve":{"name":"linear","version":1,"params":{},"params":{}}}',
    '{"schema":"chronofy.decay","version":1,"curve":{"name":"linear","version":1,"params":{"default_rate":1e999}}}',
  ]) {
    assert.throws(() => registry.migrateConfig(text));
    assert.throws(() => registry.loadConfig(text));
  }
});

test("backend inputs isolate mutable dates and metadata during probes and calls", () => {
  const original = fact();
  const cutoff = at(15);
  const mutate = (f, time) => {
    f.timestamp.setTime(0);
    if (f.publicationTimestamp) f.publicationTimestamp.setTime(0);
    if (f.metadata.nested) {
      f.metadata.nested.last.setTime(0);
      f.metadata.nested.count = 100;
    }
    time.setTime(0);
    return f.sourceQuality;
  };
  class Mutating extends DecayFunction {
    compute(f, t) {return mutate(f, t);}
  }
  const registry = new DecayRegistry();
  registry.register("mutable", 1, new Mutating());
  registry.registerFunction("callback", 1, mutate);
  registry.registerFactory("custom", 1, () => new Mutating());
  for (const name of ["mutable","callback","custom"]) {
    const curve = registry.build(spec(name));
    assert.deepEqual(curve.computeBatch([original, original], cutoff), [0.7,0.7]);
  }
  assert.deepEqual(original, fact());
  assert.deepEqual(cutoff, at(15));
  // Check that a prior mutation didn't corrupt the core static probe query.
  registry.registerFunction("probe", 1, (f, t) => {
    assert.ok(t.getUTCFullYear() > 1970 && f.timestamp.getUTCFullYear() > 1970);
    return 1;
  });
  class ReadOnly extends DecayFunction {
    compute(f, t) {
      assert.deepEqual(f.metadata, original.metadata);
      assert.deepEqual(f.timestamp, at(0));
      assert.deepEqual(f.publicationTimestamp, at(10));
      assert.deepEqual(t, at(15));
      return 0.5;
    }
  }
  const curves = [new Mutating(), new ReadOnly()];
  const mixture = new EnsembleDecay({components:curves,weights:[1,1]});
  assert.equal(mixture.compute(original, cutoff), 0.7 * 0.75);
  const window = new TemporalWindow({valid_from:at(0),valid_to:null,known_from:at(0)});
  const gate = new AsOfDecay(new Mutating(), {valid_at:at(1),window_for: () => window});
  assert.equal(gate.compute(original, cutoff), 0.7);
  assert.deepEqual(original, fact());
  assert.deepEqual(cutoff, at(15));
});

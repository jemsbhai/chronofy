"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { ContextualHazard, TemporalFact, TemporalWindow, TTLDecay, NoSupport } = require("..");

const freeze = "2025-01-01T00:00:00.000Z";
const at = ms => new Date(Date.parse(freeze) + ms);
const field = (name, kind, center = 0, scale = 1) => ({name, kind, center, scale, unit:"units"});
const bin = (end_ms, intercept = 0, weights = [0]) => ({end_ms, intercept, weights});
function config() {
  return {schema:"chronofy.hazard", version:1, model_id:"shelf_v1", event:"replacement",
    frozen_at:freeze, feature_schema:{name:"shelf", version:1, fields:[field("recent","count")]},
    intervals:[bin(1000),bin(2000),bin(3000)]};
}
const load = (data = config()) => ContextualHazard.fromJSON(JSON.stringify(data));
const observation = value => ({value, observed_at:at(-2000), available_at:at(0),
  source:"catalog",reference:"fixture://shelf"});
const snapshot = (model, values = {recent:observation(2)}) =>
  ({feature_schema:model.feature_schema, version_id:"v1", as_of:at(0), values});
const fact = (extra = {}) => new TemporalFact({content:"Shelf schedule", timestamp:at(-1000),
  factType:"schedule", sourceQuality:0.8, metadata:{version_id:"v1"}, ...extra});
const window = (extra = {}) => new TemporalWindow({valid_from:at(0), valid_to:null,
  known_from:at(0), ...extra});
function close(actual, expected, epsilon = 1e-14) {
  assert.ok(Math.abs(actual - expected) <= epsilon, actual + " vs " + expected);
}
function closeAll(actual, expected) {
  assert.equal(actual.length, expected.length);
  expected.forEach((x,i) => close(actual[i],x));
}

test("logistic transform, standardization and exact conditional intervals", () => {
  const data = config();
  data.feature_schema.fields = [
    field("recent","count",1,2), field("trend","real",-1,0.5), field("open","flag"),
  ];
  // Standardized values are 2, 1.5 and 1. Hazards are 1/2, 3/4 and 1/4.
  data.intervals = [bin(10,-4.5,[1,1,1]),bin(20,0,[Math.log(3)/2,0,0]),bin(30,0,[0,0,-Math.log(3)])];
  const model = load(data);
  const input = snapshot(model,{open:observation(true),trend:observation(-0.25),recent:observation(5)});
  const f = model.predict(input);
  assert.deepEqual(f.ends_ms,[10,20,30]);
  closeAll(f.hazards,[1/2,3/4,1/4]);
  closeAll(f.survival,[1/2,1/8,3/32]);
  close(f.conditional(0,30),3/32);
  close(f.conditional(10,30),3/16);
  close(f.conditional(20,30),3/4);
  assert.equal(f.conditional(30,30),1);
  assert.equal(f.conditional(0,0),1);
  for (const [start,end] of [[20,10],[0,1],[0,31],[-1,10],[0,"10"],[true,10],[0,NaN],[0,null]]) {
    assert.throws(() => f.conditional(start,end));
  }
  const another = ContextualHazard.fromJSON(model.toJSON());
  assert.deepEqual(JSON.parse(model.toJSON()),data);
  assert.equal(another.toJSON(),model.toJSON());
  assert.deepEqual(another.predict(input).survival,f.survival);
});

test("signed cancellation, extreme logits and zero prefix are handled explicitly", () => {
  const data = config();
  data.feature_schema.fields = [field("a","real",0,1e-12),field("b","real",0,1e-12)];
  data.intervals = [bin(1,1,[1e12,-1e12]), bin(2,1e12,[0,0]), bin(3,-1e12,[0,0])];
  const model = load(data);
  const f = model.predict(snapshot(model,{a:observation(1e12),b:observation(1e12)}));
  const p = Math.E / (1+Math.E);
  closeAll(f.hazards,[p,1,0]);
  closeAll(f.survival,[1-p,0,0]);
  assert.equal(f.conditional(1,3),0);
  assert.throws(() => f.conditional(2,3),NoSupport);
  assert.throws(() => f.conditional(2,2),NoSupport);
});

test("conditional survival avoids ratios of rounded subnormal prefixes", () => {
  const data = config();
  data.intervals = Array.from({length:109}, (_,i) => bin(i+1,Math.log(1023)));
  const model = load(data);
  const f = model.predict(snapshot(model));
  assert.ok(f.survival[106] > 0);
  assert.equal(f.survival[107],0);
  close(f.conditional(107,108),1/1024);
  assert.throws(() => f.conditional(108,109),NoSupport);
});

test("frozen numeric and schema results do not alias the caller", () => {
  const model = load();
  const input = snapshot(model);
  const f = model.predict(input);
  const scores = model.score(input,fact(),window());
  for (const x of [model,model.ends_ms,model.feature_schema,model.feature_schema.fields,
                   model.feature_schema.fields[0],f,f.hazards,f.survival,f.ends_ms,scores]) {
    assert.ok(Object.isFrozen(x));
  }
  assert.throws(() => {model.feature_schema.fields[0].name = "other";});
  assert.throws(() => {f.hazards[0] = 1;});
  assert.throws(() => {scores[0] = 1;});
  input.as_of.setTime(0);
  input.values.recent.value = 300;
  closeAll(f.survival,[1/2,1/4,1/8]);
  closeAll(scores,[0.4,0.2,0.1]);
});

test("validity is projected but knowledge stays fixed, and quality is multiplied once", () => {
  const model = load();
  const input = snapshot(model);
  const obs = fact({publicationTimestamp:at(0)});
  const expected = [0.4,0.2,0.1];
  closeAll(model.score(input,obs,window()),expected);
  closeAll(model.score(input,obs,window({known_until:at(1),withdrawn_at:at(2)})),expected);
  closeAll(model.score(input,obs,window({valid_to:at(2000)})),[0.4,0,0]);
  closeAll(model.score(input,obs,window({valid_to:at(2001)})),[0.4,0.2,0]);
  // Age at landmark is one second, so a three-second TTL expires at +2000ms.
  const ttl = new TTLDecay({default_ttl:null,ttl:{schedule:3},time_unit:"seconds"});
  closeAll(model.score(input,obs,window(),ttl),[0.4,0,0]);
  closeAll(model.score(input,obs,window(),new TTLDecay({default_ttl:null})),expected);
  for (const blocked of [
    window({valid_from:at(1)}), window({valid_from:at(-20),valid_to:at(0)}),
    window({known_from:at(1)}), window({known_from:at(-1),known_until:at(0)}),
    window({withdrawn_at:at(0)}),
  ]) assert.deepEqual(model.score(input,obs,blocked),[0,0,0]);
  for (const future of [fact({timestamp:at(1)}),fact({publicationTimestamp:at(1)})]) {
    assert.deepEqual(model.score(input,future,window()),[0,0,0]);
  }
  assert.deepEqual(model.score(input,{...obs,sourceQuality:0},window()),[0,0,0]);
});

test("invalid version, quality, dates and unofficial TTL policies fail closed", () => {
  const model = load();
  const input = snapshot(model);
  const score = (f,w=window(),t) => model.score(input,f,w,t);
  for (const metadata of [{}, {version_id:"V1"},{version_id:"v1 "},null]) {
    assert.throws(() => score(fact({metadata})));
  }
  for (const q of [1.01,-0.1,true,"0.5",NaN,Infinity,null]) {
    assert.throws(() => score({...fact(),sourceQuality:q}));
  }
  const ancient = new Date("0000-01-01T00:00:00Z");
  assert.throws(() => score(fact({timestamp:ancient})));
  assert.throws(() => score(fact({publicationTimestamp:new Date(NaN)})));
  assert.throws(() => score(fact(),window({valid_from:ancient})));
  class Other extends TTLDecay {}
  for (const ttl of [new Other({default_ttl:null}),{},null,{compute:()=>1}]) {
    assert.throws(() => score(fact(),window(),ttl));
  }
});

test("availability and all features are checked even for a blocked version", () => {
  const model = load();
  const blocked = window({withdrawn_at:at(0)});
  const input = snapshot(model);
  for (const change of [
    {available_at:at(1)},{observed_at:at(1)},{observed_at:new Date(NaN)},
    {observed_at:new Date("0000-01-01T00:00:00Z")},{available_at:freeze},{source:" "},
    {source:"catalog "},{reference:"\n"},{reference:"a".repeat(257)},{source:"élite"},
    {reference:" x"},{source:"\x7f"},{extra:1},
  ]) {
    const bad = snapshot(model,{recent:{...observation(2),...change}});
    assert.throws(() => model.predict(bad));
    assert.throws(() => model.score(bad,fact(),blocked));
  }
  for (const as_of of [at(-1),new Date(NaN),new Date("9999-12-31T23:59:59Z"), freeze]) {
    assert.throws(() => model.predict({...input,as_of}));
    assert.throws(() => model.score({...input,as_of},fact(),blocked));
  }
  for (const version_id of [1,true,""," "," v1","v1 ","\u0085","π","a".repeat(257)]) {
    assert.throws(() => model.predict({...input,version_id}));
  }
});

test("schema and feature records use exact own fields without evaluating getters", () => {
  const data = config();
  data.feature_schema.fields.push(field("open","flag"));
  data.intervals = [bin(1,0,[1,1])];
  const model = load(data);
  const input = snapshot(model,{recent:observation(2),open:observation(false)});
  const swapped = structuredClone(input.feature_schema);
  swapped.fields.reverse();
  assert.throws(() => model.predict({...input,feature_schema:swapped}));
  for (const changed of [{scale:2},{center:1},{unit:"boxes"},{name:"other"},{kind:"real"},{extra:1}]) {
    const altered = structuredClone(input.feature_schema);
    Object.assign(altered.fields[0],changed);
    assert.throws(() => model.predict({...input,feature_schema:altered}));
  }
  for (const values of [{recent:observation(1)},{...input.values,third:observation(1)},[],
                        Object.create(input.values)]) assert.throws(() => model.predict({...input,values}));
  for (const location of [x=>x,x=>x.feature_schema,x=>x.feature_schema.fields,
                          x=>x.feature_schema.fields[0],x=>x.values,x=>x.values.recent,x=>x.as_of]) {
    const bad = structuredClone(input);
    Object.defineProperty(location(bad),"hidden",{value:1,enumerable:false});
    assert.throws(() => model.predict(bad));
    const symbolic = structuredClone(input);
    location(symbolic)[Symbol("hidden")] = 1;
    assert.throws(() => model.predict(symbolic));
  }
  let reads = 0;
  const bad = structuredClone(input);
  Object.defineProperty(bad.values.open,"value",{enumerable:true,get() { reads++; return true; }});
  assert.throws(() => model.predict(bad));
  assert.equal(reads,0);
});

test("finite feature kinds are enforced without coercion", () => {
  for (const [kind,good,bad] of [
    ["flag",[true,false],[1,0,"true",null]],
    ["count",[0,1e12],[-1,1.5,true,"1",Infinity,NaN,1e12+1]],
    ["real",[-1e12,0,0.5,1e12],[1e12+1,-1e12-1,Infinity,NaN,null,true]],
  ]) {
    const data = config();
    data.feature_schema.fields[0].kind = kind;
    const model = load(data);
    const evaluate = x => model.predict(snapshot(model,{recent:observation(x)}));
    good.forEach(x => assert.doesNotThrow(() => evaluate(x)));
    bad.forEach(x => assert.throws(() => evaluate(x)));
  }
});

test("model version, field definitions and intervals have bounded strict schemas", () => {
  for (const edit of [
    m=>m.schema="chronofy.survival",m=>m.version=2,m=>m.event="bad-name",m=>m.event="",
    m=>m.model_id="constructor",m=>m.model_id="A",m=>m.model_id="a".repeat(65),
    m=>m.feature_schema.name="__proto__",m=>m.feature_schema.version=0,
    m=>m.feature_schema.version=2**31,m=>m.feature_schema.fields[0].name="prototype",
    m=>m.feature_schema.fields[0].unit="u/s",m=>m.feature_schema.fields[0].kind="float",
    m=>m.feature_schema.fields[0].scale=0,m=>m.feature_schema.fields[0].scale=1e-13,
    m=>m.feature_schema.fields[0].center=1e12+1,m=>m.feature_schema.fields[0].center=true,
    m=>m.feature_schema.fields=[],m=>m.feature_schema.fields.push(m.feature_schema.fields[0]),
    m=>m.intervals=[],m=>m.intervals[0].weights=[],m=>m.intervals[0].weights=[null],
    m=>m.intervals[0].weights=[-1e12-1],m=>m.intervals[0].intercept=true,
    m=>m.intervals[0].end_ms=0,m=>m.intervals[0].end_ms=-1,m=>m.intervals[1].end_ms=1000,
    m=>m.intervals[1].end_ms=999,m=>m.intervals[2].end_ms=315360000001,
    m=>m.intervals.push(...Array(254).fill(bin(4000))),
    m=>m.feature_schema.fields=Array.from({length:65},(_,i)=>field("x"+i,"count")),
    m=>m.frozen_at="2025-02-29T00:00:00.000Z",m=>m.frozen_at="2025-01-01T00:00:00Z",
    m=>m.frozen_at="0000-01-01T00:00:00.000Z",m=>m.frozen_at="2025-01-01T00:00:00.000000Z",
    m=>m.frozen_at="2025-01-01T00:00:00.000+00:00",m=>m.factory="custom",
    m=>delete m.event,m=>m.intervals[0].extra=1,m=>m.feature_schema.fields[0].extra=1,
  ]) {
    const data = config();
    edit(data);
    assert.throws(() => load(data), undefined, String(edit));
  }
  const largest = config();
  largest.feature_schema.version = 2147483647;
  largest.feature_schema.fields = Array.from({length:64},(_,i)=>field("x"+i,"count"));
  largest.intervals = Array.from({length:256},(_,i)=>bin(i===255?315360000000:i+1,0,Array(64).fill(0)));
  assert.equal(load(largest).ends_ms.length,256);
});

test("portable JSON rejects duplicate keys, integer rounding and nonportable payloads", () => {
  const raw = JSON.stringify(config());
  const read = text => ContextualHazard.fromJSON(text);
  for (const text of [
    raw.replace('"version":1','"version":1e0'),
    raw.replace('"shelf","version":1','"shelf","version":1.0000000000000001'),
    raw.replace('"shelf","version":1','"shelf","ver\\u0073ion":1.0'),
    raw.replace('"end_ms":2000','"end_ms":2000.0'),
    raw.replace('"end_ms":3000','"end_ms":3e3'),
    raw.replace('"end_ms":1000','"end_ms":-0'),
    raw.replace('"version":1','"version":1,"ver\\u0073ion":1'),
    raw.replace('"center":0','"center":1e999'),
    raw.replace('"intercept":0','"intercept":0,"intercept":0'),
    raw.replace('"weights":[0]','"weights":[-1e999]'),
    raw.padEnd(1048577," "),"",null,"{}",raw.replace("shelf","shélf"),
  ]) assert.throws(() => read(text));
});

test("multi-scale cancellation leaves the unit intercept across permutations", () => {
  const data = config();
  const features = ["a","b","c","d"];
  const scales = [1e-12,1e-6,1e-12,1e-6];
  const weights = [1e12,1,-1e12,-1];
  const values = Object.fromEntries(features.map(name => [name,observation(1e12)]));
  for (const order of [[0,1,2,3],[0,2,1,3],[1,0,3,2],[3,0,2,1]]) {
    data.feature_schema.fields = order.map(i => field(features[i],"real",0,scales[i]));
    data.intervals = [bin(1,1,order.map(i => weights[i]))];
    const model = load(data);
    close(model.predict(snapshot(model,values)).hazards[0], Math.E / (1+Math.E));
  }
});

test("getter-backed facts cannot change identity or resurrect between horizons", () => {
  const model = load();
  const ttl = new TTLDecay({default_ttl:null,ttl:{schedule:3},time_unit:"seconds"});
  const reads = {timestamp:0,factType:0,publication:0,q:0};
  const changing = {
    content:"Weekly hours",metadata:{version_id:"v1"},
    get timestamp() {return ++reads.timestamp === 1 ? at(-1000) : at(0);},
    get factType() {return ++reads.factType === 1 ? "schedule" : "archive";},
    get publicationTimestamp() {return ++reads.publication === 1 ? at(0) : at(1);},
    get sourceQuality() {return ++reads.q === 1 ? 0.8 : 1;},
  };
  closeAll(model.score(snapshot(model),changing,window(),ttl),[0.4,0,0]);
  assert.deepEqual(reads,{timestamp:1,factType:1,publication:1,q:1});
});

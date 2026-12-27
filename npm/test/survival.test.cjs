"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { FrozenSurvival, NoSupport, DecayRegistry } = require("..");

const freeze = "2026-01-01T00:00:00.000000Z";
const time = new Date(freeze);
const row = (weights, n = 1) => ({weights:[...weights], n, iterations:0, gap:1e-8});
const kernel = (family, scale = 1, shape = 1) => ({family,scale,shape});
const steps = () => ({family:"steps",name:"sample",grid:[0,5,7],values:[1,0.3,0]});
function model(bank=[kernel("ttl",7)], weights=[1]) {
  return {schema:"chronofy.survival", version:1, freeze, bank,
    pooled:row(weights), typed:[{kind:"event",estimate:row(weights)}],
    local:[{kind:"event",source:"library",estimate:row(weights)}]};
}
const load = obj => FrozenSurvival.fromJSON(JSON.stringify(obj));
const query = (age_days, left_days=0, right_days=null) =>
  ({age_days,left_days,right_days,kind:"event",source:"library",known_as_of:time});
const close = (a,b) => assert.ok(Math.abs(a-b)<=1e-12,a+" vs "+b);

test("each learned family, including exact TTL and step boundaries", () => {
  for (const [curve,expected] of [
    [kernel("ttl",5),0], [kernel("linear",20),0.75], [kernel("power",5,2),0.25],
    [kernel("weibull",10,2),Math.exp(-0.25)], [kernel("invariant"),1], [steps(),0.3],
  ]) {
    const fit = load(model([curve]));
    assert.equal(fit.conditional(query(0)),1);
    close(fit.conditional(query(5)),expected);
  }
  const s = load(model([steps()]));
  close(s.conditional(query(4.999)),1);
  close(s.conditional(query(6.999)),0.3);
  assert.equal(s.conditional(query(7)),0);
  const tail = load(model([{...steps(),values:[1,0.3,0.1]}]));
  close(tail.conditional(query(100)),0.1);
});

test("conditioning uses mass differences in log space and handles model underflow", () => {
  const fit = load(model([kernel("weibull",2)]));
  close(fit.conditional(query(4,2,8)),(Math.exp(-2)-Math.exp(-4))/(Math.exp(-1)-Math.exp(-4)));
  close(fit.conditional(query(4,2)),Math.exp(-1));
  close(fit.conditional(query(2002,2000)),Math.exp(-1));
  close(fit.conditional(query(2002,2000,2004)),(Math.exp(-1)-Math.exp(-2))/(1-Math.exp(-2)));
  const compact = load(model());
  assert.equal(compact.conditional(query(3,7,9)),1);
  assert.equal(compact.conditional(query(9,7,9)),0);
  assert.throws(() => compact.conditional(query(8,7)),NoSupport);
  assert.throws(() => compact.conditional(query(8,7,9)),NoSupport);
  assert.throws(() => compact.conditional(query(1,0,2)),NoSupport);
  assert.equal(compact.conditional(query(7,6,8)),0);
});

test("source, type and pooled fallback select different unit-quality mixtures", () => {
  const data = model([kernel("ttl",5),kernel("invariant")],[0.5,0.5]);
  data.typed[0].estimate = row([0.3,0.7]);
  data.local[0].estimate = row([0.1,0.9]);
  const fit = load(data);
  close(fit.conditional(query(5)),0.9);
  close(fit.conditional({...query(5),source:"other"}),0.7);
  close(fit.conditional({...query(5),kind:"other"}),0.5);
  assert.equal(fit.conditional(query(6,0,7)),0);
  assert.equal(fit.conditional(query(8,5)),1);
  assert.throws(() => fit.conditional({...query(2),known_as_of:new Date(+time-1)}));
  assert.equal(fit.conditional(query(0)),1);
});

test("strict model schema and safe numeric limits", () => {
  for (const edit of [
    m => m.schema="chronofy.decay", m => m.version=2, m => m.calibrator={},
    m => m.freeze="2026-01-01T00:00:00.000001Z", m => m.freeze="2026-02-30T00:00:00.000000Z",
    m => m.freeze="2026-01-01T00:00:00Z", m => m.freeze="0000-01-01T00:00:00.000000Z",
    m => m.freeze="2026-01-01T00:00:00.123000+00:00",
    m => delete m.typed, m => m.typed=[], m => m.local=[], m => m.bank=[],
    m => m.bank=Array(4097).fill(kernel("ttl")),
    m => m.pooled.n=2, m => m.pooled.n=0, m => m.typed[0].estimate.n=2,
    m => m.local[0].estimate.n=2, m => m.local[0].estimate.n=2**53,
    m => m.typed.push(m.typed[0]), m => m.local.push(m.local[0]),
    m => m.local[0].kind="other", m => m.typed[0].kind=" ", m => m.local[0].source="",
    m => m.pooled.weights=[0], m => m.pooled.weights=[0.2,0.8],
    m => m.pooled.weights=[0.999], m => m.pooled.weights=[true],
    m => m.pooled.gap=1.1e-7, m => m.pooled.gap=-1, m => m.pooled.iterations=1.5,
    m => m.pooled.iterations=-1, m => m.pooled.iterations=2**53,
    m => m.local[0].extra=1, m => delete m.typed[0].estimate.gap,
  ]) {
    const data = model();
    edit(data);
    assert.throws(() => load(data),undefined,String(edit));
  }
  assert.throws(() => load(model([kernel("ttl"),kernel("linear")],[0,1])));
  assert.throws(() => load(model([kernel("ttl"),kernel("linear")],[-1,2])));
  assert.throws(() => FrozenSurvival.fromJSON(JSON.stringify(model()).replace('"gap":','"gap":0,"gap":')));
  for (const [key, token] of [["n","1.0"],["iterations","0e0"],["version","1.0000000000000001"]]) {
    const raw = JSON.stringify(model()).replace(new RegExp('"'+key+'":[01]'), '"'+key+'":'+token);
    assert.throws(() => FrozenSurvival.fromJSON(raw), /integer/);
  }
  assert.throws(() => FrozenSurvival.fromJSON(" ".repeat(4*1024*1024+1)));
  assert.throws(() => new DecayRegistry().loadConfig(JSON.stringify(model())));
  assert.throws(() => FrozenSurvival.fromJSON(JSON.stringify(model()).replace('"scale":7','"scale":1e999')));
});

test("malformed parametric and sampled curves are rejected", () => {
  for (const curve of [
    kernel("unknown"),kernel("power",0),kernel("weibull",1,0),kernel("linear",1,2),
    kernel("invariant",2),kernel("ttl",1,2),{family:"linear",scale:7},
    {...steps(),name:""},{...steps(),grid:[0,1]},{...steps(),grid:[1,2,3]},
    {...steps(),grid:[0,1,1]},{...steps(),values:[0.9,0.5,0]},
    {...steps(),values:[1,0,0.1]},{...steps(),values:[1,0,-1]},{...steps(),shape:1},
  ]) assert.throws(() => load(model([curve])));
});

test("invalid queries fail before endpoint shortcuts", () => {
  const fit = load(model());
  for (const invalid of [
    {known_as_of:new Date(NaN)}, {known_as_of:freeze}, {kind:" "}, {source:""},
    {left_days:-1}, {age_days:NaN}, {age_days:Infinity}, {age_days:false},
    {right_days:0}, {right_days:undefined}, {right_days:"4"}, {quality:1},
  ]) assert.throws(() => fit.conditional({...query(0), ...invalid}));
});

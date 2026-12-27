"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { ContextualHazard, TemporalFact, TemporalWindow } = require("..");

const k = new Date("2025-01-01T00:00:00.000Z");
const observation = value => ({value, observed_at:k, available_at:k,
  source:"catalog", reference:"fixture://precision"});
const fact = new TemporalFact({content:"Edition", timestamp:k, sourceQuality:0.5,
  metadata:{version_id:"v1"}});
const window = new TemporalWindow({valid_from:k, known_from:k, valid_to:new Date(+k + 3)});

function fixture(intercept, weights = [0, 0], a = 0, b = 0) {
  const fields = ["a", "b"].map(name => ({name, kind:"real", unit:"units", center:0, scale:1}));
  const model = ContextualHazard.fromJSON(JSON.stringify({
    schema:"chronofy.hazard", version:1, model_id:"precision", event:"replacement",
    frozen_at:k.toISOString(), feature_schema:{name:"catalog", version:1, fields},
    intervals:[{end_ms:1, intercept, weights}, {end_ms:3, intercept:0, weights:[0, 0]}],
  }));
  const input = {feature_schema:model.feature_schema, version_id:"v1", as_of:k,
    values:{a:observation(a), b:observation(b)}};
  return {f:model.predict(input), scores:model.score(input, fact, window)};
}

// A fixed absolute tolerance would accept zero for every small survival here.
function relative(actual, expected) {
  assert.ok(Math.abs(actual / expected - 1) < 1e-13, actual + " vs " + expected);
}

test("opposing products retain integer and signed dyadic residuals", () => {
  for (const [n, sign, d] of [[2n**30n, 1, 1], [2n**39n, -1, 1], [2n**30n, 1, 2]]) {
    const numerator = (n + 1n)**2n - n * (n + 2n);
    assert.equal(numerator, 1n);
    const odds = Math.exp(sign * Number(numerator) / (d*d));
    const x = Number(n) / d, y = Number(n + 1n) / d;
    const {f, scores} = fixture(0, [sign*y, -sign*Number(n + 2n)/d], y, x);
    relative(f.hazards[0], odds / (1 + odds));
    relative(f.survival[0], 1 / (1 + odds));
    relative(scores[0], 0.5 / (1 + odds));
    assert.equal(f.conditional(1, 3), 0.5);
  }
});

for (const z of [37, 40, 700]) {
  test("survival retains support despite hazard rounding at logit " + z, () => {
    const {f, scores} = fixture(z);
    const expected = 1 / (1 + Math.exp(z));
    assert.equal(f.hazards[0], z === 37 ? 1 - 2**-53 : 1);
    relative(f.survival[0], expected);
    relative(f.survival[1], expected / 2);
    relative(f.conditional(0, 3), expected / 2);
    assert.equal(f.conditional(1, 3), 0.5);
    relative(scores[0], expected / 2);
    assert.equal(scores[1], 0); // The exclusive valid end still wins.
  });
}

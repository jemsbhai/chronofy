"use strict";

// Receive only a fixed synthetic model and its inputs. The Decimal oracle stays in Python.
const fs = require("node:fs");
const {ContextualHazard, TemporalFact, TemporalWindow, TTLDecay} = require("..");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const model = ContextualHazard.fromJSON(input.model);
const predictions = input.shelves.map(({version_id, values}) => {
  const snapshot = {
    feature_schema: model.feature_schema,
    version_id,
    as_of: new Date(input.as_of),
    values: Object.fromEntries(Object.entries(values).map(([name, value]) => [
      name,
      {
        value,
        observed_at: new Date(input.observed_at),
        available_at: new Date(input.available_at),
        source: "catalog",
        reference: "fixture://" + version_id + "/" + name,
      },
    ])),
  };
  const result = model.predict(snapshot);
  const hour = 3600000;
  const at = ms => new Date(snapshot.as_of.getTime() + ms);
  const fact = new TemporalFact({
    content: "The shelf is on display.",
    timestamp: at(-3 * hour),
    publicationTimestamp: at(-2 * hour),
    factType: "display",
    sourceQuality: 0.625,
    metadata: {version_id},
  });
  const expiry = new TTLDecay({default_ttl: null, ttl: {display: 15}, time_unit: "hours"});
  const score = (valid_to = null, withdrawn_at = null, ttl = undefined) =>
    model.score(snapshot, fact, new TemporalWindow({
      valid_from: at(-3 * hour),
      valid_to,
      known_from: at(0),
      withdrawn_at,
    }), ttl);
  return {
    version_id,
    ends_ms: result.ends_ms,
    hazards: result.hazards,
    survival: result.survival,
    conditional: input.pairs.map(([start, end]) => result.conditional(start, end)),
    quality_only: score(),
    typed_ttl: score(null, null, expiry),
    valid_to_24h: score(at(24 * hour)),
    valid_to_24h_plus_ms: score(at(24 * hour + 1)),
    withdrawn_at_k: score(null, at(0)),
    withdrawn_after_k: score(null, at(1)),
    combined: score(at(24 * hour), at(1), expiry),
  };
});
process.stdout.write(JSON.stringify({model: model.toJSON(), predictions}));

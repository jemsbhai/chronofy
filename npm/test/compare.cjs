"use strict";

// JSON on stdin contains only the deterministic fixtures from examples/compare.py.
const fs = require("node:fs");
const {AsOfDecay, TemporalFact, TemporalWindow, DecayRegistry} = require("..");
const rows = JSON.parse(fs.readFileSync(0, "utf8"));
const stamp = ms => new Date(Date.UTC(2024, 0, 1) + ms);
const day = 86400000;
const values = rows.map(row => {
  const gated = Object.hasOwn(row, "target");
  const registry = new DecayRegistry();
  let curve = registry.loadConfig(registry.migrateConfig(DecayRegistry.canonicalJSON(row.spec)));
  const fact = new TemporalFact({
    content: "Exhibit", timestamp: stamp(0), factType: row.type, sourceQuality: row.q,
    publicationTimestamp: gated ? stamp(2) : null,
  });
  if (gated) {
    const window = new TemporalWindow({
      valid_from: stamp(0), valid_to: stamp(day), known_from: stamp(3), known_until: stamp(day),
    });
    curve = new AsOfDecay(curve, {valid_at: stamp(row.target), window_for: () => window});
  }
  return row.ages_ms.map(age => curve.compute(fact, stamp(age)));
});
process.stdout.write(JSON.stringify(values));

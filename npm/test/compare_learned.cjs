"use strict";

// Input is generated in examples/compare_learned.py from software fixtures.
const fs = require("node:fs");
const {FrozenSurvival, NoSupport} = require("..");
const {models, queries} = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(models.map(text => {
  const fit = FrozenSurvival.fromJSON(text);
  return queries.map(row => {
    try {
      return fit.conditional({...row, known_as_of: new Date(row.known_as_of)});
    } catch (error) {
      if (error instanceof NoSupport) return "NoSupport";
      throw error;
    }
  });
})));

/** Conditional risk in explicit discrete intervals. Inference only. */
import { TTLDecay } from "./curves";
import { parseObject, snapshot } from "./data";
import { TemporalWindow } from "./gate";
import { NoSupport } from "./mass";
import { Fact, factKey, Params, record, sum, TemporalFact, unit } from "./runtime";

export interface HazardField {
  readonly name: string;
  readonly kind: "count" | "real" | "flag";
  readonly unit: string;
  readonly center: number;
  readonly scale: number;
}

export interface FeatureSchema {
  readonly name: string;
  readonly version: number;
  readonly fields: readonly HazardField[];
}

export interface HazardInterval {
  readonly end_ms: number;
  readonly intercept: number;
  readonly weights: readonly number[];
}

export interface HazardConfig {
  readonly schema: "chronofy.hazard";
  readonly version: 1;
  readonly model_id: string;
  readonly event: string;
  readonly frozen_at: string;
  readonly feature_schema: FeatureSchema;
  readonly intervals: readonly HazardInterval[];
}

export interface FeatureObservation {
  readonly value: number | boolean;
  readonly observed_at: Date;
  readonly available_at: Date;
  readonly source: string;
  readonly reference: string;
}

export interface FeatureSnapshot {
  readonly feature_schema: FeatureSchema;
  readonly version_id: string;
  readonly as_of: Date;
  readonly values: Readonly<Record<string, FeatureObservation>>;
}

export interface Forecast {
  readonly ends_ms: readonly number[];
  readonly hazards: readonly number[];
  readonly survival: readonly number[];
  conditional(start_ms: number, end_ms: number): number;
}

const MAX_TEXT = 1048576;
const MAX_NODES = 65536;
const MAX_DEPTH = 12;
const MAX_HORIZON = 315360000000;
const LAST_MS = Date.parse("9999-12-31T23:59:59.999Z");

/** Read a closed set of ordinary data properties. Do not invoke getters. */
function exact(input: unknown, names: readonly string[]): Params {
  const data = record(input, "hazard object");
  if (Reflect.ownKeys(data).length !== names.length) throw new TypeError("Unexpected hazard fields");
  const result: Params = Object.create(null);
  for (const name of names) {
    const property = Object.getOwnPropertyDescriptor(data, name);
    if (!property?.enumerable || !("value" in property)) {
      throw new TypeError("Expected an own enumerable data property: " + name);
    }
    result[name] = property.value;
  }
  return result;
}

function token(input: unknown): string {
  if (typeof input !== "string" || !/^[a-z][a-z0-9_]{0,63}$/.test(input) ||
      input === "constructor" || input === "prototype") {
    throw new TypeError("Invalid hazard identifier");
  }
  return input;
}

function label(input: unknown): string {
  if (typeof input !== "string" || input.length < 1 || input.length > 256 ||
      /[^\x20-\x7e]/.test(input) || input.trim() !== input) {
    throw new TypeError("Expected a nonblank printable ASCII identifier without edge spaces");
  }
  return input;
}

function bounded(x: unknown): number {
  if (typeof x !== "number" || !Number.isFinite(x) || Math.abs(x) > 1e12) {
    throw new RangeError("Expected a finite hazard parameter with magnitude at most 1e12");
  }
  return x;
}

function dateMs(input: unknown): number {
  if (!(input instanceof Date) || Reflect.ownKeys(input).length) {
    throw new TypeError("Expected a Date without extra properties");
  }
  const ms = Date.prototype.getTime.call(input);
  const year = Date.prototype.getUTCFullYear.call(input);
  if (!Number.isFinite(ms) || year < 1 || year > 9999) throw new RangeError("Invalid UTC date");
  return ms;
}

function freezeTime(input: unknown): number {
  if (typeof input !== "string" || !/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$/.test(input)) {
    throw new TypeError("Expected UTC frozen_at with exactly three fractional digits");
  }
  const instant = new Date(input);
  if (instant.toISOString() !== input) throw new RangeError("Invalid frozen_at date");
  return dateMs(instant);
}

function schemaFor(input: unknown): FeatureSchema {
  const schema = exact(input, ["name", "version", "fields"]);
  token(schema.name);
  const version = bounded(schema.version);
  if (!Number.isInteger(version) || version < 1 || version > 2147483647) {
    throw new RangeError("Invalid feature schema version");
  }
  if (!Array.isArray(schema.fields) || !schema.fields.length || schema.fields.length > 64) {
    throw new RangeError("Expected 1 to 64 feature fields");
  }
  const seen = new Set<string>();
  for (const entry of schema.fields) {
    const field = exact(entry, ["name", "kind", "unit", "center", "scale"]);
    const name = token(field.name);
    if (seen.has(name)) throw new TypeError("Duplicate feature name");
    seen.add(name);
    if (field.kind !== "count" && field.kind !== "real" && field.kind !== "flag") {
      throw new TypeError("Unknown feature kind");
    }
    token(field.unit);
    bounded(field.center);
    if (bounded(field.scale) < 1e-12) throw new RangeError("Feature scale is too small");
    Object.freeze(entry);
  }
  Object.freeze(schema.fields);
  return Object.freeze(input as FeatureSchema);
}

function intervalsFor(input: unknown, size: number): readonly HazardInterval[] {
  if (!Array.isArray(input) || !input.length || input.length > 256) {
    throw new RangeError("Expected 1 to 256 forecast intervals");
  }
  let previous = 0;
  for (const entry of input) {
    const row = exact(entry, ["end_ms", "intercept", "weights"]);
    const end = bounded(row.end_ms);
    if (!Number.isInteger(end) || end <= previous || end > MAX_HORIZON) {
      throw new RangeError("Expected strictly increasing integer millisecond horizons within ten years");
    }
    previous = end;
    bounded(row.intercept);
    if (!Array.isArray(row.weights) || row.weights.length !== size) {
      throw new RangeError("Each interval needs one weight per feature");
    }
    row.weights.forEach(bounded);
    Object.freeze(row.weights);
    Object.freeze(entry);
  }
  return Object.freeze(input);
}

function featureValue(raw: unknown, field: HazardField, asOf: number): number {
  const row = exact(raw, ["value", "observed_at", "available_at", "source", "reference"]);
  label(row.source);
  label(row.reference);
  const observed = dateMs(row.observed_at);
  const available = dateMs(row.available_at);
  if (observed > available || available > asOf) throw new RangeError("Feature was unavailable");
  let value: number;
  if (field.kind === "flag") {
    if (typeof row.value !== "boolean") throw new TypeError("Expected a boolean flag");
    value = Number(row.value);
  } else {
    value = bounded(row.value);
    if (field.kind === "count" && (!Number.isInteger(value) || value < 0)) {
      throw new RangeError("Expected a nonnegative count");
    }
  }
  return (value - field.center) / field.scale;
}

/** Dekker split for binary64. The bounded input and scale keep both parts finite. */
function split(x: number): [number, number] {
  const scaled = 134217729 * x; // 2**27 + 1
  const high = scaled - (scaled - x);
  return [high, x - high];
}

function logit(row: HazardInterval, values: readonly number[]): number {
  // Include the product residuals before reducing the signed expansion.
  // Two individually rounded products can erase a whole unit of logit.
  const terms = [row.intercept];
  for (let i = 0; i < values.length; ++i) {
    const w = row.weights[i]!, v = values[i]!;
    const product = w * v;
    const [wh, wl] = split(w), [vh, vl] = split(v);
    const residual = ((wh * vh - product) + wl * vh + wh * vl) + wl * vl;
    terms.push(product, residual);
  }
  // Error-free additions retain multiple scales of cancellation.
  const parts: number[] = [];
  for (let x of terms) {
    let write = 0;
    for (let y of parts) {
      if (Math.abs(x) < Math.abs(y)) [x, y] = [y, x];
      const high = x + y;
      const low = y - (high - x);
      if (low !== 0) parts[write++] = low;
      x = high;
    }
    parts.length = write;
    if (x !== 0) parts.push(x);
  }
  let result = parts.pop() ?? 0;
  while (parts.length) {
    const y = parts.pop()!;
    const high = result + y;
    const low = y - (high - result);
    result = high;
    if (!low) continue;
    // At a half-way point, smaller terms in the same direction break the tie.
    if (parts.length && Math.sign(low) === Math.sign(parts[parts.length - 1]!)) {
      const rounded = high + 2 * low;
      if (rounded - high === 2 * low) result = rounded;
    }
    break;
  }
  return result;
}

function forecast(ends_ms: readonly number[], logits: number[]): Forecast {
  const losses: number[] = [];
  const hazards = Object.freeze(logits.map(z => {
    const e = Math.exp(-Math.abs(z));
    const small = e / (1 + e);
    // -log(1 - sigmoid(z)) = softplus(z), even if the displayed hazard rounds to 1.
    losses.push(Math.max(0, z) + Math.log1p(e));
    return z >= 0 ? 1 - small : small;
  }));
  function probability(start: number, end: number): number {
    const segment = losses.slice(start, end);
    if (segment.includes(Infinity)) return 0;
    return Math.exp(-sum(segment));
  }
  let total = 0, correction = 0;
  const survival = Object.freeze(losses.map(loss => {
    if (loss === Infinity || total === Infinity) {
      total = Infinity;
      return 0;
    }
    const next = total + loss;
    correction += total >= loss ? total - next + loss : loss - next + total;
    total = next;
    return Math.exp(-(total + correction));
  }));
  function index(ms: number): number {
    if (ms === 0) return 0;
    const i = ends_ms.indexOf(ms);
    if (i === -1) throw new RangeError("Use zero or an exact forecast endpoint");
    return i + 1;
  }
  return Object.freeze({
    ends_ms, hazards, survival,
    conditional(start_ms: number, end_ms: number): number {
      const start = index(start_ms), end = index(end_ms);
      if (start > end) throw new RangeError("Reversed interval");
      if (start && survival[start - 1] === 0) throw new NoSupport("Zero survival at start");
      // Avoid dividing two tiny cumulative probabilities.
      return probability(start, end);
    },
  });
}

type Features = { asOf: number; version: string; x: number[] };

export class ContextualHazard {
  readonly feature_schema: FeatureSchema;
  readonly ends_ms: readonly number[];
  readonly model_id: string;
  readonly event: string;
  readonly frozen_at: string;
  readonly #freeze: number;
  readonly #intervals: readonly HazardInterval[];
  readonly #json: string;

  static fromJSON(text: string): ContextualHazard {
    return new ContextualHazard(text);
  }

  private constructor(text: string) {
    if (typeof text !== "string" || text.length > MAX_TEXT || /[^\x00-\x7f]/.test(text)) {
      throw new TypeError("Expected bounded ASCII JSON");
    }
    const data = parseObject(text, MAX_TEXT, MAX_NODES, MAX_DEPTH);
    exact(data, ["schema", "version", "model_id", "event", "frozen_at", "feature_schema", "intervals"]);
    if (data.schema !== "chronofy.hazard" || data.version !== 1) {
      throw new TypeError("Unsupported hazard schema or version");
    }
    this.model_id = token(data.model_id);
    this.event = token(data.event);
    this.#freeze = freezeTime(data.frozen_at);
    this.frozen_at = new Date(this.#freeze).toISOString();
    this.feature_schema = schemaFor(data.feature_schema);
    this.#intervals = intervalsFor(data.intervals, this.feature_schema.fields.length);
    this.ends_ms = Object.freeze(this.#intervals.map(row => row.end_ms));
    this.#json = JSON.stringify(data);
    Object.freeze(this);
  }

  toJSON(): string {
    return this.#json;
  }

  #features(input: FeatureSnapshot): Features {
    const row = exact(input, ["feature_schema", "version_id", "as_of", "values"]);
    const asOf = dateMs(row.as_of);
    if (asOf < this.#freeze) throw new RangeError("Snapshot predates the model freeze");
    if (asOf + this.ends_ms[this.ends_ms.length - 1]! > LAST_MS) {
      throw new RangeError("Horizon exceeds the supported date range");
    }
    const supplied = snapshot(row.feature_schema, MAX_TEXT, MAX_NODES, MAX_DEPTH);
    if (JSON.stringify(supplied) !== JSON.stringify(this.feature_schema)) {
      throw new TypeError("Feature schema mismatch");
    }
    const values = exact(row.values, this.feature_schema.fields.map(f => f.name));
    return {
      asOf, version: label(row.version_id),
      x: this.feature_schema.fields.map(field => featureValue(values[field.name], field, asOf)),
    };
  }

  #predict(x: number[]): Forecast {
    return forecast(this.ends_ms, this.#intervals.map(row => logit(row, x)));
  }

  predict(input: FeatureSnapshot): Forecast {
    return this.#predict(this.#features(input).x);
  }

  score(input: FeatureSnapshot, fact: Fact, window: TemporalWindow, ttl?: TTLDecay): readonly number[] {
    const { asOf, version, x } = this.#features(input);
    if (!(window instanceof TemporalWindow)) throw new TypeError("Expected a TemporalWindow");
    TemporalWindow.prototype.assertPortableDates.call(window);
    if (ttl !== undefined && (!(ttl instanceof TTLDecay) || Object.getPrototypeOf(ttl) !== TTLDecay.prototype)) {
      throw new TypeError("Expected an exact TTLDecay");
    }
    if (fact.metadata?.version_id !== version) throw new TypeError("Fact version mismatch");
    // Fact is structural. Read every input clock, type and quality exactly once.
    const factType = factKey(fact.factType);
    const q = unit(fact.sourceQuality, "sourceQuality");
    const observed = dateMs(fact.timestamp);
    const publication = fact.publicationTimestamp;
    const published = publication == null ? null : dateMs(publication);
    if (!q || observed > asOf || (published !== null && published > asOf)) {
      return Object.freeze(this.ends_ms.map(() => 0));
    }
    const fixed = ttl === undefined ? undefined : new TemporalFact({
      content: fact.content, factType, sourceQuality: q, timestamp: new Date(observed),
      publicationTimestamp: published === null ? null : new Date(published),
    });
    // Knowledge never advances with the forecast horizon. TTL is a binary gate.
    const eligible = (target: number) => TemporalWindow.prototype.contains.call(window, target, asOf) &&
      (fixed === undefined || TTLDecay.prototype.compute.call(ttl, fixed, new Date(target)) > 0);
    if (!eligible(asOf)) return Object.freeze(this.ends_ms.map(() => 0));
    const { survival } = this.#predict(x);
    return Object.freeze(this.ends_ms.map((ms, i) =>
      eligible(asOf + ms) ? q * survival[i]! : 0));
  }
}

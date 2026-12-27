/** Typed boundary for the existing CommonJS backends. */
export interface Fact {
  readonly content: string;
  readonly timestamp: Date;
  readonly factType: string;
  readonly sourceQuality: number;
  readonly publicationTimestamp?: Date | null;
  readonly source?: string | null;
  readonly metadata?: Record<string, unknown>;
  ageAt(queryTime: Date): number;
}

type FactInit = Pick<Fact, "content" | "timestamp"> &
  Partial<Omit<Fact, "content" | "timestamp" | "ageAt">>;

export interface Decay {
  compute(fact: Fact, queryTime: Date): number;
  computeBatch(facts: readonly Fact[], queryTime: Date): number[];
  getBeta(factType: string): number | null;
}

export type Params = Record<string, unknown>;
type Backend = new (options: Params) => Decay;
interface Runtime {
  TemporalFact: new (options: FactInit) => Fact;
  DecayFunction: new () => Decay;
  ExponentialDecay: Backend;
  HalfLifeDecay: Backend;
  LinearDecay: Backend;
  PowerLawDecay: Backend;
  WeibullDecay: Backend;
  validateDecayFunction(decay: Decay): Decay;
}

declare function require(module: "../src/models"): Pick<Runtime, "TemporalFact">;
declare function require(module: "../src/plugins"): Pick<Runtime, "validateDecayFunction">;
declare function require(module: "../src/decay"): Omit<Runtime, "TemporalFact" | "validateDecayFunction">;
declare function structuredClone<T>(value: T): T;
// Read the leaf modules directly to share one DecayFunction constructor.
export const core: Runtime = {
  TemporalFact: require("../src/models").TemporalFact,
  validateDecayFunction: require("../src/plugins").validateDecayFunction,
  ...require("../src/decay"),
};
export const { TemporalFact, DecayFunction } = core;

export function instant(date: Date, label: string): number {
  if (!(date instanceof Date) || !Number.isFinite(date.getTime())) {
    throw new TypeError(label + " must be a valid Date");
  }
  return date.getTime();
}

export function nonnegative(x: unknown, label: string): number {
  if (typeof x !== "number" || !Number.isFinite(x) || x < 0) {
    throw new RangeError(label + " must be a finite nonnegative number");
  }
  return x;
}

export function unit(x: unknown, label: string): number {
  const y = nonnegative(x, label);
  if (y > 1) throw new RangeError(label + " must be in [0,1]");
  return y;
}

/** Compensated summation of nonnegative terms. */
export function sum(values: readonly number[]): number {
  let total = 0, correction = 0;
  for (const x of values) {
    const next = total + x;
    correction += total >= x ? total - next + x : x - next + total;
    total = next;
  }
  return total + correction;
}

/** Shared decision precision for soft scores only. Preserve zero as rejection. */
export function passesThreshold(score: number, threshold: number): boolean {
  const value = unit(score, "score");
  const cutoff = unit(threshold, "threshold");
  return value > 0 && Math.floor(value * 1e12 + 0.5) >= Math.floor(cutoff * 1e12 + 0.5);
}

/** Shared identifier rule: ECMAScript trim whitespace plus NEXT LINE. */
export function identifier(value: unknown): string {
  if (typeof value !== "string" || !/[^\s\u0085]/u.test(value)) {
    throw new TypeError("Expected a nonblank identifier");
  }
  return value;
}

export function factKey(key: string): string {
  // Legacy JS looks up beta via 'in' on plain objects. Reject ambiguous names.
  if (Object.hasOwn(Object.prototype, identifier(key))) {
    throw new TypeError("Expected a nonblank, non-reserved fact type");
  }
  return key;
}

export function elapsed(fact: Fact, queryTime: Date): number {
  factKey(fact.factType);
  unit(fact.sourceQuality, "sourceQuality");
  return instant(queryTime, "queryTime") - instant(fact.timestamp, "timestamp");
}

export function record(value: unknown, label: string): Params {
  if (value === null || typeof value !== "object" ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(value))) {
    throw new TypeError(label + " must be a plain object");
  }
  return value as Params;
}

export function fields(params: Params, allowed: readonly string[]): void {
  for (const key of Object.keys(record(params, "parameters"))) {
    if (!allowed.includes(key)) throw new TypeError("Unexpected parameter: " + key);
  }
}

/** Keep eligibility policies outside any soft-score computation. */
export function softBackend(value: unknown): asserts value is Decay {
  if (!(value instanceof DecayFunction) || typeof value.compute !== "function" ||
      typeof value.computeBatch !== "function") {
    throw new TypeError("Expected a Chronofy DecayFunction");
  }
  if ("isEligible" in value && typeof value.isEligible === "function") {
    throw new TypeError("Apply an eligibility gate once, outside the mixture");
  }
}

/** Isolate each plugin call, even within a batch, nested mixture or probe.
 * Date setters mutate otherwise frozen objects, so copy both clocks too.
 */
export function detached(fact: Fact, quality = fact.sourceQuality): Fact {
  // Fact is structural. Object spread would omit prototype accessors and
  // non-enumerable properties, silently falling back to the wrong fact type.
  const published = fact.publicationTimestamp;
  return new TemporalFact({
    content: fact.content,
    factType: factKey(fact.factType),
    source: fact.source,
    timestamp: new Date(fact.timestamp),
    publicationTimestamp: published == null ? null : new Date(published),
    metadata: structuredClone(fact.metadata),
    sourceQuality: quality,
  });
}

/** Route all new batch calls through the checked scalar path, including user curves. */
export abstract class ScalarDecay extends DecayFunction {
  abstract override compute(fact: Fact, queryTime: Date): number;

  override computeBatch(facts: readonly Fact[], queryTime: Date): number[] {
    instant(queryTime, "queryTime");
    return Array.from(facts, fact => this.compute(fact, queryTime));
  }
}

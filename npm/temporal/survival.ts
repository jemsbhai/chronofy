/** Inference only. Portable reader for the chronofy.survival version 1 format. */
import { parseObject } from "./data";
import { conditional, continuous, Kernel, linear, steps } from "./mass";
import { fields, identifier, instant, nonnegative, Params, record, sum, unit } from "./runtime";

export { NoSupport } from "./mass";

export type SurvivalCurve =
  | { family: "ttl" | "weibull" | "linear" | "power" | "invariant"; scale: number; shape: number }
  | { family: "steps"; name: string; grid: readonly number[]; values: readonly number[] };

export interface SurvivalEstimate {
  weights: readonly number[];
  n: number;
  iterations: number;
  gap: number;
}

export interface SurvivalConfig {
  schema: "chronofy.survival";
  version: 1;
  freeze: string;
  bank: readonly SurvivalCurve[];
  pooled: SurvivalEstimate;
  typed: readonly { kind: string; estimate: SurvivalEstimate }[];
  local: readonly { kind: string; source: string; estimate: SurvivalEstimate }[];
}

export interface SurvivalQuery {
  age_days: number;
  left_days: number;
  right_days: number | null;
  kind: string;
  source: string;
  known_as_of: Date;
}

type Fit = { n: number; logs: number[] };

function exact(input: unknown, names: string[]): Params {
  const value = record(input, "survival object");
  fields(value, names);
  if (Object.keys(value).length !== names.length) throw new TypeError("Missing survival field");
  return value;
}

function array(value: unknown): unknown[] {
  if (!Array.isArray(value) || value.length === 0) throw new TypeError("Expected a nonempty array");
  return value;
}

function compile(input: unknown): Kernel {
  const row = record(input, "curve");
  if (row.family === "steps") {
    exact(row, ["family", "name", "grid", "values"]);
    identifier(row.name);
    const grid = array(row.grid).map(x => nonnegative(x, "step time"));
    const values = array(row.values).map(x => unit(x, "step survival"));
    if (grid.length !== values.length || grid[0] !== 0 || values[0] !== 1) {
      throw new RangeError("Step curves must have aligned samples starting at (0, 1)");
    }
    for (let i = 1; i < grid.length; i++) {
      if (grid[i - 1]! >= grid[i]! || values[i - 1]! < values[i]!) {
        throw new RangeError("Expected increasing grid and nonincreasing survival");
      }
    }
    return steps(grid, values);
  }
  exact(row, ["family", "scale", "shape"]);
  const scale = nonnegative(row.scale, "scale");
  const shape = nonnegative(row.shape, "shape");
  if (!scale || !shape) throw new RangeError("Positive scale and shape required");
  if (row.family !== "weibull" && row.family !== "power" && shape !== 1) {
    throw new RangeError("Unused shape");
  }
  switch (row.family) {
    case "invariant":
      if (scale !== 1) throw new RangeError("Unused scale");
      return (_age, _left, right) => right === null ? { logBase: 0, conditional: 1 } : null;
    case "ttl":
      return (age, left, right) => left < scale && (right === null || scale <= right)
        ? { logBase: 0, conditional: age < scale ? 1 : 0 } : null;
    case "linear": return linear(scale);
    case "power":
    case "weibull": return continuous(row.family, scale, shape);
    default: throw new TypeError("Unknown survival family");
  }
}

function estimate(input: unknown, size: number): Fit {
  const row = exact(input, ["weights", "n", "iterations", "gap"]);
  const n = nonnegative(row.n, "n");
  if (!n || !Number.isSafeInteger(n) ||
      !Number.isSafeInteger(nonnegative(row.iterations, "iterations")) ||
      nonnegative(row.gap, "gap") > 1e-7) {
    throw new RangeError("Invalid sample count or fit diagnostics");
  }
  const weights = array(row.weights).map(x => unit(x, "weight"));
  if (weights.length !== size || weights.some(x => x <= 0) || Math.abs(sum(weights) - 1) > 1e-12) {
    throw new RangeError("Require one positive weight per curve and unit total");
  }
  // The common normalization factor cancels from the conditional. Logging
  // raw positive weights keeps even a subnormal component available.
  return { n, logs: weights.map(w => Math.log(w)) };
}

function freezeInstant(text: unknown): number {
  if (typeof text !== "string" || text.startsWith("0000") ||
      !/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}000Z$/.test(text)) {
    throw new TypeError("Expected UTC freeze with six fractional digits aligned to milliseconds");
  }
  const canonical = text.slice(0, -4) + "Z";
  const date = new Date(canonical);
  if (date.toISOString() !== canonical) throw new RangeError("Invalid freeze");
  return date.getTime();
}

/** Conditional survival only. Callers resolve eligibility and source quality separately. */
export class FrozenSurvival {
  readonly #freeze: number;
  readonly #bank: Kernel[];
  readonly #pooled: Fit;
  readonly #typed = new Map<string, Fit>();
  readonly #local = new Map<string, Fit>();

  static fromJSON(text: string): FrozenSurvival {
    return new FrozenSurvival(parseObject(text, 4 * 1024 * 1024, 262144));
  }

  private constructor(data: Params) {
    exact(data, ["schema", "version", "freeze", "bank", "pooled", "typed", "local"]);
    if (data.schema !== "chronofy.survival" || data.version !== 1) {
      throw new TypeError("Unknown survival schema or version");
    }
    this.#freeze = freezeInstant(data.freeze);
    const bank = array(data.bank);
    if (bank.length > 4096) throw new RangeError("Too many curves");
    this.#bank = bank.map(compile);
    this.#pooled = estimate(data.pooled, bank.length);
    let remaining = this.#pooled.n;
    const unallocated = new Map<string, number>();
    for (const entry of array(data.typed)) {
      const row = exact(entry, ["kind", "estimate"]);
      const kind = identifier(row.kind);
      if (this.#typed.has(kind)) throw new TypeError("Duplicate kind");
      const fit = estimate(row.estimate, bank.length);
      this.#typed.set(kind, fit);
      remaining -= fit.n;
      unallocated.set(kind, fit.n);
    }
    if (remaining !== 0) throw new RangeError("Typed counts must sum to pooled count");
    for (const entry of array(data.local)) {
      const row = exact(entry, ["kind", "source", "estimate"]);
      const kind = identifier(row.kind);
      const id = JSON.stringify([kind, identifier(row.source)]);
      if (!this.#typed.has(kind) || this.#local.has(id)) {
        throw new TypeError("Unknown local parent or duplicate local estimate");
      }
      const fit = estimate(row.estimate, bank.length);
      this.#local.set(id, fit);
      unallocated.set(kind, unallocated.get(kind)! - fit.n);
    }
    if ([...unallocated.values()].some(n => n !== 0)) {
      throw new RangeError("Local counts must sum to the corresponding typed counts");
    }
  }

  /** P(D > age | left < D <= right). Null right means right censoring. */
  conditional(query: SurvivalQuery): number {
    exact(query, ["age_days", "left_days", "right_days", "kind", "source", "known_as_of"]);
    if (instant(query.known_as_of, "known_as_of") < this.#freeze) {
      throw new RangeError("Model was fitted after the knowledge cutoff");
    }
    const kind = identifier(query.kind);
    const source = identifier(query.source);
    const fit = this.#local.get(JSON.stringify([kind, source])) ?? this.#typed.get(kind) ?? this.#pooled;
    const age = nonnegative(query.age_days, "age_days");
    const left = nonnegative(query.left_days, "left_days");
    const right = query.right_days === null ? null : nonnegative(query.right_days, "right_days");
    if (right !== null && right <= left) throw new RangeError("Require left_days < right_days");
    if (age <= left) return 1;
    if (right !== null && age >= right) return 0;
    return conditional(this.#bank, fit.logs, age, left, right);
  }
}

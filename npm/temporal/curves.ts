import {
  Decay, detached, elapsed, Fact, factKey, fields, nonnegative,
  record, ScalarDecay, softBackend, sum, unit,
} from "./runtime";

const milliseconds = { days: 86400000, hours: 3600000, seconds: 1000 };
type Lifetime = number | null;
export interface TTLParams {
  default_ttl: Lifetime;
  ttl?: Readonly<Record<string, Lifetime>> | null;
  time_unit?: keyof typeof milliseconds;
}

/** First representable tick at or after the specified decimal duration.
 * Avoid rounding a fractional millisecond down, even for large intervals.
 */
function ticks(value: unknown, divisor: number): bigint | null {
  if (value === null) return null;
  const [significand, exponent = "0"] = String(nonnegative(value, "TTL")).split("e");
  const [whole, fraction = ""] = significand!.split(".");
  const power = Number(exponent) - fraction.length;
  const numerator = BigInt(whole! + fraction) * BigInt(divisor);
  if (power >= 0) return numerator * 10n ** BigInt(power);
  const denominator = 10n ** BigInt(-power);
  return (numerator + denominator - 1n) / denominator;
}

/** A null lifetime denotes invariance. Zero expires at observation. */
export class TTLDecay extends ScalarDecay {
  readonly #fallback: bigint | null;
  readonly #byType = new Map<string, bigint | null>();

  constructor(params: TTLParams) {
    super();
    fields(record(params, "TTL parameters"), ["default_ttl", "ttl", "time_unit"]);
    const { time_unit = "days", default_ttl, ttl = {} } = params;
    if (typeof time_unit !== "string" || !Object.hasOwn(milliseconds, time_unit)) {
      throw new TypeError("Expected days, hours or seconds");
    }
    const divisor = milliseconds[time_unit];
    this.#fallback = ticks(default_ttl, divisor);
    for (const [key, value] of Object.entries(record(ttl ?? {}, "ttl"))) {
      this.#byType.set(factKey(key), ticks(value, divisor));
    }
  }

  override compute(fact: Fact, queryTime: Date): number {
    if (elapsed(fact, queryTime) < 0) return 0;
    const age = BigInt(queryTime.getTime()) - BigInt(fact.timestamp.getTime());
    const value = this.#byType.get(fact.factType);
    const ttl = value === undefined ? this.#fallback : value;
    return ttl === null || age < ttl ? fact.sourceQuality : 0;
  }
}

export interface EnsembleParams {
  components: readonly Decay[];
  weights: readonly number[];
  weights_by_type?: Readonly<Record<string, readonly number[]>> | null;
}

function normalize(weights: unknown, size: number): number[] {
  if (!Array.isArray(weights) || weights.length !== size) {
    throw new RangeError("Expected one weight per component");
  }
  // Divide first to handle both subnormals and sums larger than MAX_VALUE.
  const numbers = Array.from(weights, x => nonnegative(x, "weight"));
  const scale = numbers.reduce((a, b) => Math.max(a, b), 0);
  if (scale === 0) throw new RangeError("At least one weight must be positive");
  const ratios = numbers.map(x => x / scale);
  const total = sum(ratios);
  return ratios.map(x => x / total);
}

/** A convex mixture of temporal multipliers, with reliability applied at the end. */
export class EnsembleDecay extends ScalarDecay {
  readonly #components: Decay[];
  readonly #weights: number[];
  readonly #byType = new Map<string, number[]>();

  constructor(params: EnsembleParams) {
    super();
    fields(record(params, "ensemble parameters"), ["components", "weights", "weights_by_type"]);
    const { components, weights, weights_by_type = {} } = params;
    if (!Array.isArray(components) || components.length === 0) {
      throw new RangeError("Expected at least one component");
    }
    this.#components = Array.from(components, c => {
      softBackend(c);
      return c;
    });
    this.#weights = normalize(weights, components.length);
    for (const [key, values] of Object.entries(record(weights_by_type ?? {}, "weights_by_type"))) {
      this.#byType.set(factKey(key), normalize(values, components.length));
    }
  }

  weightsFor(factType: string): readonly number[] {
    return [...(this.#byType.get(factKey(factType)) ?? this.#weights)];
  }

  override compute(fact: Fact, queryTime: Date): number {
    if (elapsed(fact, queryTime) < 0 || fact.sourceQuality === 0) return 0;
    const weights = this.#byType.get(fact.factType) ?? this.#weights;
    const terms: number[] = [];
    let low = 1, high = 0;
    for (const [index, component] of this.#components.entries()) {
      const weight = weights[index]!;
      if (weight === 0) continue;
      const score = unit(component.compute(detached(fact, 1), new Date(queryTime)), "component score");
      low = Math.min(low, score);
      high = Math.max(high, score);
      terms.push(weight * score);
    }
    // Preserve the convex hull, including subnormal and identical component scores.
    return fact.sourceQuality * Math.min(high, Math.max(low, sum(terms)));
  }
}

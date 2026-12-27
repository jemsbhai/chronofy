import { Decay, detached, Fact, fields, instant, ScalarDecay, softBackend, unit } from "./runtime";

export interface WindowOptions {
  valid_from: Date;
  valid_to: Date | null;
  known_from: Date;
  known_until?: Date | null;
  withdrawn_at?: Date | null;
}

/** Independent half-open intervals. Store immutable instants instead of mutable Dates. */
export class TemporalWindow {
  readonly #start: number;
  readonly #end: number;
  readonly #seen: number;
  readonly #retired: number;
  readonly #withdrawn: number;

  constructor(options: WindowOptions) {
    fields({ ...options }, ["valid_from", "valid_to", "known_from", "known_until", "withdrawn_at"]);
    this.#start = instant(options.valid_from, "valid_from");
    this.#end = options.valid_to === null ? Infinity : instant(options.valid_to, "valid_to");
    this.#seen = instant(options.known_from, "known_from");
    this.#retired = options.known_until == null ? Infinity :
      instant(options.known_until, "known_until");
    this.#withdrawn = options.withdrawn_at == null ? Infinity :
      instant(options.withdrawn_at, "withdrawn_at");
    if (this.#end <= this.#start || this.#retired <= this.#seen) {
      throw new RangeError("Both temporal windows must have positive duration");
    }
  }

  /** Portable forecasts support UTC calendar years 1 through 9999. */
  assertPortableDates(): void {
    for (const bound of [this.#start, this.#end, this.#seen, this.#retired, this.#withdrawn]) {
      if (bound === Infinity) continue;
      const year = new Date(bound).getUTCFullYear();
      if (year < 1 || year > 9999) throw new RangeError("Window date outside portable range");
    }
  }

  contains(validAt: number, asOf: number): boolean {
    return this.#start <= validAt && validAt < this.#end &&
      this.#seen <= asOf && asOf < this.#retired && asOf < this.#withdrawn;
  }
}

export interface GateOptions {
  valid_at: Date;
  window_for: (fact: Fact) => TemporalWindow;
}

/** Apply once, outside every curve or mixture. queryTime is the knowledge cutoff. */
export class AsOfDecay extends ScalarDecay {
  readonly #decay: Decay;
  readonly #validAt: number;
  readonly #windowFor: GateOptions["window_for"];

  constructor(decay: Decay, options: GateOptions) {
    super();
    softBackend(decay);
    fields({ ...options }, ["valid_at", "window_for"]);
    this.#decay = decay;
    this.#validAt = instant(options.valid_at, "valid_at");
    if (typeof options.window_for !== "function") throw new TypeError("Invalid window_for");
    this.#windowFor = options.window_for;
  }

  isEligible(fact: Fact, queryTime: Date): boolean {
    const cutoff = instant(queryTime, "queryTime");
    const observed = instant(fact.timestamp, "timestamp");
    const published = fact.publicationTimestamp == null ? null :
      instant(fact.publicationTimestamp, "publicationTimestamp");
    const window = this.#windowFor(fact);
    if (!(window instanceof TemporalWindow)) throw new TypeError("Missing TemporalWindow");
    return window.contains(this.#validAt, cutoff) && observed <= cutoff &&
      (published === null || published <= cutoff);
  }

  override compute(fact: Fact, queryTime: Date): number {
    if (!this.isEligible(fact, queryTime)) return 0;
    const q = unit(fact.sourceQuality, "sourceQuality");
    if (q === 0) return 0;
    const score = unit(this.#decay.compute(detached(fact), new Date(queryTime)), "score");
    if (score > q) throw new RangeError("Score exceeds source quality");
    return score;
  }
}

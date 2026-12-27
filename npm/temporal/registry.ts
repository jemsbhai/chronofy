import { parseObject, snapshot } from "./data";
import { EnsembleDecay, EnsembleParams, TTLDecay, TTLParams } from "./curves";
import {
  Decay, DecayFunction, detached, elapsed, Fact, factKey, fields, Params, record, ScalarDecay, softBackend,
  unit, core,
} from "./runtime";

export interface DecaySpec {
  name: string;
  version: number;
  params: Params;
}
/** Closed built-in union for clients that need static parameter checking.
 * DecaySpec remains open for locally registered versions.
 */
type Timed = { time_unit?: TTLParams["time_unit"] };
type ByType = Readonly<Record<string, number>> | null;
type V1<K extends string, P> = { name: K; version: 1; params: P };
export type BuiltinSpec =
  | V1<"ttl", { [K in keyof TTLParams]: TTLParams[K] }>
  | V1<"exponential", Timed & { beta?: ByType; default_beta?: number }>
  | V1<"half_life", Timed & { half_life?: ByType; default_half_life?: number }>
  | V1<"linear", Timed & { rate?: ByType; default_rate?: number }>
  | V1<"power_law", Timed & { exponent?: ByType; default_exponent?: number }>
  | V1<"weibull", Timed & {
      scale?: ByType; shape?: ByType; default_scale?: number; default_shape?: number;
    }>
  | V1<"ensemble", {
      components: readonly BuiltinSpec[];
      weights: readonly number[];
      weights_by_type?: EnsembleParams["weights_by_type"];
    }>;

export interface DecayConfig<T extends DecaySpec = DecaySpec> {
  schema: "chronofy.decay";
  version: 1;
  curve: T;
}

export type Factory = (params: Readonly<Params>) => Decay;
type Resolver = (params: Params, checkOnly: boolean) => Decay;

function unwrap(data: Params): Params {
  fields(data, ["schema", "version", "curve"]);
  if (data.schema !== "chronofy.decay" || data.version !== 1) {
    throw new TypeError("Unknown decay schema or version");
  }
  return record(data.curve, "curve");
}

function key(name: string, version: number): string {
  if (typeof name !== "string" || !/^[a-z][a-z0-9_]{0,63}$/.test(name)) {
    throw new TypeError("Invalid decay name");
  }
  if (!Number.isInteger(version) || version < 1 || version > 2147483647) {
    throw new RangeError("Expected a positive 31-bit integer version");
  }
  return name + "@" + version;
}

function checked(decay: Decay, probe = true): Decay {
  softBackend(decay);
  // Chronofy reuses its probe objects. Never hand them to a local implementation.
  if (probe) core.validateDecayFunction(new class extends DecayFunction {
    override compute(fact: Fact, queryTime: Date): number {
      return decay.compute(detached(fact), new Date(queryTime));
    }
    override computeBatch(facts: readonly Fact[], queryTime: Date): number[] {
      return decay.computeBatch(facts.map(f => detached(f)), new Date(queryTime));
    }
  }());
  const wrapped = new class extends ScalarDecay {
    override compute(fact: Fact, queryTime: Date): number {
      if (elapsed(fact, queryTime) < 0 || fact.sourceQuality === 0) return 0;
      const input = detached(fact, 1);
      return fact.sourceQuality * unit(decay.compute(input, new Date(queryTime)), "score");
    }

    override getBeta(factType: string): number | null {
      return decay.getBeta(factKey(factType));
    }
  }();
  return probe ? core.validateDecayFunction(wrapped) : wrapped;
}

// Translate Python parameter names only at the boundary to Chronofy's legacy JS API.
function legacy(
  ctor: new (options: Params) => Decay,
  maps: readonly string[],
  defaults: Params = {},
): Factory {
  return params => {
    fields(params, ["time_unit", ...maps, ...maps.map(k => "default_" + k)]);
    const result: Params = { ...defaults };
    for (const [name, value] of Object.entries(params)) {
      if (name === "time_unit" && typeof value !== "string") {
        throw new TypeError("Expected a string time unit");
      }
      if (maps.includes(name)) {
        if (value === null) continue;
        Object.keys(record(value, name)).forEach(factKey);
      }
      const jsKey = name.replace(/_([a-z])/g, (_, c: string) => c.toUpperCase());
      result[jsKey] = value;
    }
    return checked(new ctor(result), false);
  };
}

/** No global registrations. Names resolve only within this explicit allowlist. */
export class DecayRegistry {
  readonly #factories = new Map<string, Resolver>();
  readonly #reserved: Set<string>;

  constructor() {
    this.#factories.set("ttl@1", p => new TTLDecay(p as unknown as TTLParams));
    this.#factories.set("ensemble@1", (p, checkOnly) => {
      fields(p, ["components", "weights", "weights_by_type"]);
      if (!Object.hasOwn(p, "weights")) throw new TypeError("Missing ensemble weights");
      const { components } = p;
      if (!Array.isArray(components)) throw new TypeError("Expected component specifications");
      const resolved = components.map(c => this.#resolve(record(c, "component"), checkOnly));
      return new EnsembleDecay({ ...p, components: resolved } as unknown as EnsembleParams);
    });
    this.#factories.set("exponential@1", legacy(core.ExponentialDecay, ["beta"]));
    this.#factories.set("linear@1", legacy(core.LinearDecay, ["rate"]));
    // Match Python's seven-day fallback, without changing npm's standalone one-day default.
    this.#factories.set("half_life@1", legacy(core.HalfLifeDecay, ["half_life"],
      { defaultHalfLife: 7 }));
    this.#factories.set("power_law@1", legacy(core.PowerLawDecay, ["exponent"]));
    this.#factories.set("weibull@1", legacy(core.WeibullDecay, ["scale", "shape"]));
    this.#reserved = new Set(this.names().map(id => id.split("@")[0]!));
  }

  names(): string[] {
    return [...this.#factories.keys()].sort();
  }

  register(name: string, version: number, decay: Decay): void {
    const id = this.#available(name, version);
    const curve = checked(decay);
    this.#factories.set(id, p => {
      fields(p, []);
      return curve;
    });
  }

  registerFunction(name: string, version: number, fn: (fact: Fact, queryTime: Date) => number): void {
    if (typeof fn !== "function") throw new TypeError("Expected local function");
    this.register(name, version, new class extends ScalarDecay {
      override compute(fact: Fact, queryTime: Date): number {
        return fn(detached(fact, 1), new Date(queryTime));
      }
    }());
  }

  registerFactory(name: string, version: number, factory: Factory): void {
    const id = this.#available(name, version);
    if (typeof factory !== "function") throw new TypeError("Expected local factory");
    // A placeholder curve lets the enclosing ensemble validate its dimensions
    // without calling the registered code until the entire declaration passes.
    this.#factories.set(id, (p, checkOnly) =>
      checkOnly ? new TTLDecay({ default_ttl: null }) : checked(factory(p)));
  }

  #available(name: string, version: number): string {
    const id = key(name, version);
    if (this.#reserved.has(name) || this.#factories.has(id)) {
      throw new Error("Reserved or duplicate decay: " + id);
    }
    return id;
  }

  #resolve(spec: Params, checkOnly: boolean): Decay {
    fields(spec, ["name", "version", "params"]);
    const id = key(spec.name as string, spec.version as number);
    const factory = this.#factories.get(id);
    if (!factory) throw new RangeError("Unknown decay: " + id);
    return factory(record(spec.params, "params"), checkOnly);
  }

  #build(spec: Params): Decay {
    this.#resolve(spec, true);
    return this.#resolve(spec, false);
  }

  build(spec: DecaySpec): Decay {
    return this.#build(snapshot(spec));
  }

  /** A deterministic data snapshot. Do not invoke local code during serialization. */
  static canonicalJSON(spec: DecaySpec): string {
    return JSON.stringify(snapshot(spec));
  }

  fromJSON(text: string): Decay {
    return this.#build(parseObject(text));
  }

  #encode(curve: unknown): string {
    const envelope = snapshot({ schema: "chronofy.decay", version: 1, curve });
    this.#resolve(unwrap(envelope), true);
    return JSON.stringify(envelope);
  }

  /** Validate and persist configuration data without executing local plugins. */
  dumpConfig(spec: DecaySpec): string {
    return this.#encode(spec);
  }

  /** Require an explicit envelope before constructing the local implementation. */
  loadConfig(text: string): Decay {
    return this.#build(unwrap(parseObject(text)));
  }

  /** Upgrade a bare declaration or normalize an envelope without instantiation of plugins. */
  migrateConfig(text: string): string {
    const data = parseObject(text);
    return this.#encode(Object.hasOwn(data, "schema") ? unwrap(data) : data);
  }
}

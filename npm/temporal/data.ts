import { identifier, Params, record } from "./runtime";

export const MAX_LENGTH = 65536;

/** Detach, check and order ordinary parsed JSON. This is not a sandbox for JS objects. */
export function snapshot(
  input: unknown, maxLength = MAX_LENGTH, nodes = 4096, maxDepth = 32,
): Params {
  let remaining = nodes;
  function visit(value: unknown, depth: number): unknown {
    if (depth > maxDepth || --remaining < 0) throw new RangeError("Config is too large or nested");
    if (value === null || typeof value === "boolean" || typeof value === "string" ||
        (typeof value === "number" && Number.isFinite(value))) return value;
    if (!Array.isArray(value)) record(value, "config");
    const array = Array.isArray(value);
    if (array && value.length > remaining) throw new RangeError("Config has too many entries");
    const obj = value as object;
    const names = Reflect.ownKeys(obj).filter(k => !(array && k === "length"));
    if (array && names.length !== value.length) throw new TypeError("Expected dense array");
    const copy: Params = Object.create(null);
    for (const name of names) {
      if (typeof name !== "string" || ["__proto__", "prototype", "constructor"].includes(identifier(name))) {
        throw new TypeError("Unexpected config key");
      }
      const property = Object.getOwnPropertyDescriptor(obj, name)!;
      if (!property.enumerable || !("value" in property)) throw new TypeError("Expected JSON data");
      copy[name] = visit(property.value, depth + 1);
    }
    if (array) {
      return Array.from({ length: value.length }, (_, i) => {
        if (!Object.hasOwn(copy, i)) throw new TypeError("Expected dense array");
        return copy[i];
      });
    }
    return Object.fromEntries(Object.keys(copy).sort().map(k => [k, copy[k]]));
  }
  const spec = record(visit(input, 0), "spec");
  if (JSON.stringify(spec).length > maxLength) throw new RangeError("Config too long");
  return spec;
}

/** Track declarations through the versioned grammar independently of key order.
 * A user parameter or fact type named "version" may still hold a fractional value.
 */
interface Frame {
  seen: Set<string>;
  field: string;
  child: number;
  declaration?: Params;
  components?: unknown[];
}

function openObject(parent: Frame | undefined, root: Params): Frame {
  const frame: Frame = { seen: new Set(), field: "", child: 0 };
  if (!parent) {
    frame.declaration = root;
  } else if (parent.declaration === root && parent.field === "curve") {
    frame.declaration = root.curve as Params;
  } else if (parent.declaration?.name === "ensemble" && parent.field === "params") {
    const params = parent.declaration.params as Params;
    if (Array.isArray(params?.components)) frame.components = params.components;
  } else if (parent.components && parent.field === "components") {
    frame.declaration = parent.components[parent.child++] as Params;
  }
  return frame;
}

/** JSON.parse already checked the syntax. Scan decoded object keys separately
 * because JSON.parse keeps only the last occurrence of a duplicate.
 */
export function parseObject(
  text: string, maxLength = MAX_LENGTH, nodes = 4096, maxDepth = 32,
): Params {
  if (typeof text !== "string" || text.length > maxLength) {
    throw new TypeError("Expected a bounded JSON string");
  }
  const parsed = record(JSON.parse(text), "spec");
  const survival = parsed.schema === "chronofy.survival";
  const hazard = parsed.schema === "chronofy.hazard";
  const stack: Frame[] = [];
  for (let i = 0; i < text.length; ++i) {
    if (text[i] === "{") {
      if (stack.length > maxDepth) throw new RangeError("Object too deeply nested");
      stack.push(openObject(stack.at(-1), parsed));
    } else if (text[i] === "}") {
      stack.pop();
    } else if (text[i] === '"') {
      const start = i;
      while (text[++i] !== '"') {
        if (text[i] === "\\") ++i;
      }
      const end = i + 1;
      while (/\s/.test(text[i + 1] ?? "")) ++i;
      if (text[i + 1] !== ":") continue;
      const name = JSON.parse(text.slice(start, end));
      const frame = stack[stack.length - 1]!;
      frame.field = name;
      const seen = frame.seen;
      if (seen.has(name)) throw new TypeError("Duplicate JSON field: " + name);
      seen.add(name);
      // Verify token syntax before the registry can dispatch any local plugin.
      // JSON.parse alone will round 1.0000000000000001 to 1.
      if ((name === "version" && frame.declaration !== undefined) ||
          (hazard && (name === "version" || name === "end_ms")) ||
          (survival && (name === "n" || name === "iterations"))) {
        let j = i + 2;
        while (/\s/.test(text[j] ?? "")) ++j;
        const startNumber = j;
        while (/[\d.eE+-]/.test(text[j] ?? "")) ++j;
        if (!/^-?\d+$/.test(text.slice(startNumber, j))) {
          throw new TypeError("Expected a JSON integer for " + name);
        }
      }
    }
  }
  return snapshot(parsed, maxLength, nodes, maxDepth);
}

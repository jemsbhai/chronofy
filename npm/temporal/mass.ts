import { sum } from "./runtime";

export class NoSupport extends RangeError {
  override name = "NoSupport";
}

// A null term is a true zero-mass component. For an unresolved positive
// contribution, stop instead of silently reweighting the other components.
type Term = { logBase: number; logFactor?: number; conditional: number };
export type Kernel = (age: number, left: number, right: number | null) => Term | null;

export function steps(grid: number[], values: number[]): Kernel {
  function survival(age: number): number {
    // Right-continuous step function, holding the final tail mass.
    let lo = 0, hi = grid.length;
    while (hi - lo > 1) {
      const mid = Math.floor((lo + hi) / 2);
      if (grid[mid]! <= age) lo = mid;
      else hi = mid;
    }
    return values[lo]!;
  }
  return (age, left, right) => {
    // Adjacent stored probabilities can have identical rounded logarithms.
    const end = right === null ? 0 : survival(right);
    const mass = survival(left) - end;
    return mass === 0 ? null :
      { logBase: Math.log(mass), conditional: (survival(age) - end) / mass };
  };
}

export function linear(scale: number): Kernel {
  return (age, left, right) => {
    const end = Math.min(scale, right ?? scale);
    if (end <= left) return null;
    return {
      logBase: logRatio(end - left, scale),
      conditional: Math.max(0, end - age) / (end - left),
    };
  };
}

function logRatio(x: number, y: number): number {
  const ratio = x / y;
  if (ratio >= 0.5 && ratio <= 1.5) return Math.log1p((x - y) / y);
  if (ratio < 1e-300 || !Number.isFinite(ratio)) return Math.log(x) - Math.log(y);
  return Math.log(ratio);
}

// Use both forms of a cumulative hazard increment. The logarithm can stay
// finite for increments smaller than the smallest positive float.
type Increment = { amount: number; log: number };
type Hazard = (a: number, b: number) => Increment;

function logDrop(delta: Increment): number {
  // log(1 - exp(-delta)), using its small-delta asymptote below normal range.
  return delta.amount < 1e-300 ? delta.log : Math.log(-Math.expm1(-delta.amount));
}

/** k * log(1 + (b-a)/(s+a)) without overflowing the sum or ratio. */
function powerDelta(s: number, k: number, a: number, b: number): Increment {
  const width = b - a;
  const denominator = s + a;
  const overflow = !Number.isFinite(denominator);
  const divisor = overflow ? s / 2 + a / 2 : denominator;
  const ratio = overflow ? width / 2 / divisor : width / divisor;
  if (ratio < 1e-300) {
    const log = Math.log(k) + Math.log(width) - Math.log(divisor) - (overflow ? Math.LN2 : 0);
    return { amount: Math.exp(log), log };
  }
  const base = Number.isFinite(ratio) ? Math.log1p(ratio) : Math.log(width) - Math.log(divisor);
  return { amount: k * base, log: Math.log(k) + Math.log(base) };
}

/** (b/s)^k * (1 - (a/b)^k). Avoid subtracting two rounded large hazards. */
function weibullDelta(s: number, k: number, a: number, b: number): Increment {
  if (k === 1) return { amount: (b - a) / s, log: logRatio(b - a, s) };
  const log = k * logRatio(b, s) + (a === 0 ? 0 : logDrop(powerDelta(0, k, a, b)));
  return { amount: Math.exp(log), log };
}

export function continuous(family: "power" | "weibull", scale: number, shape: number): Kernel {
  const increment: Hazard = family === "power"
    ? (a, b) => powerDelta(scale, shape, a, b)
    : (a, b) => weibullDelta(scale, shape, a, b);
  return (age, left, right) => {
    if (family === "weibull" && right !== null) {
      const logRight = increment(0, right).log;
      if (logRight === -Infinity) throw new NoSupport("Unresolved Weibull evidence");
      if (logRight < -37) {
        // H(R) is below half an ulp at 1. Factor it out before computing
        // the interval ratio, otherwise a huge common log can erase both gaps.
        const whole = left === 0 ? 0 : logDrop(powerDelta(0, shape, left, right));
        const tail = logDrop(powerDelta(0, shape, age, right));
        return {
          logBase: logRight, logFactor: whole, conditional: Math.exp(Math.min(0, tail - whole)),
        };
      }
    }
    const before = left === 0 ? 0 : increment(0, left).amount;
    const elapsed = increment(left, age).amount;
    const whole = right === null ? 0 : logDrop(increment(left, right));
    const tail = right === null ? 0 : logDrop(increment(age, right));
    if (![before, whole, tail].every(Number.isFinite) || Number.isNaN(elapsed)) {
      throw new NoSupport("Numerically unresolved continuous interval mass");
    }
    // Cancel H(left) analytically before taking the ratio.
    return { logBase: -before, logFactor: whole, conditional: Math.exp(Math.min(0, tail - whole - elapsed)) };
  };
}

/** Posterior average of component conditional probabilities. Shift the log
 * masses before adding log priors so a shared extreme tail cannot erase them.
 */
export function conditional(
  bank: Kernel[], logs: number[], age: number, left: number, right: number | null,
): number {
  const terms: Term[] = [];
  const priors: number[] = [];
  for (const [i, curve] of bank.entries()) {
    const term = curve(age, left, right);
    if (term !== null) {
      terms.push(term);
      priors.push(logs[i]! + (term.logFactor ?? 0));
    }
  }
  if (!terms.length) throw new NoSupport("No mass for these observations");
  const maximum = Math.max(...terms.map(t => t.logBase));
  const relative = terms.map((t,i) => (t.logBase - maximum) + priors[i]!);
  const peak = Math.max(...relative);
  const weights = relative.map(x => Math.exp(x - peak));
  const numerator = sum(terms.map((t,i) => weights[i]! * t.conditional));
  return Math.min(1, numerator / sum(weights));
}

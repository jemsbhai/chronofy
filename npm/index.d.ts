/** Chronofy CommonJS API, including the compiled temporal policy declarations. */
import type { Decay, Fact } from "./dist/index";
export * from "./dist/index";

type FactOptions = Pick<Fact, "content" | "timestamp"> &
  Partial<Omit<Fact, "content" | "timestamp" | "ageAt">>;

export class TemporalFact implements Fact {
  constructor(options: FactOptions);
  content: string;
  timestamp: Date;
  factType: string;
  sourceQuality: number;
  publicationTimestamp: Date | null;
  source: string | null;
  metadata: Record<string, unknown>;
  ageAt(queryTime: Date): number;
}

export class ReasoningStep {
  constructor(options: { stepIndex: number; content: string; factsUsed?: Fact[] });
  stepIndex: number;
  content: string;
  factsUsed: Fact[];
}
export class ReasoningTrace {
  constructor(options: { steps?: ReasoningStep[]; queryTime?: Date });
  queryTime: Date;
  steps: ReasoningStep[];
  readonly allFacts: Fact[];
}

export abstract class DecayFunction implements Decay {
  abstract compute(fact: Fact, queryTime: Date): number;
  computeBatch(facts: readonly Fact[], queryTime: Date): number[];
  getBeta(factType: string): number | null;
}
type Timed = { timeUnit?: "seconds" | "hours" | "days" };
type ByType = Readonly<Record<string, number>>;
export class ExponentialDecay extends DecayFunction {
  constructor(options?: Timed & { beta?: ByType; defaultBeta?: number });
  compute(fact: Fact, queryTime: Date): number;
  getBeta(factType: string): number;
  halfLife(factType: string): number | null;
  static fromMeanReversionRate(kappa: ByType,
    options?: Timed & { beta?: ByType; defaultBeta?: number }): ExponentialDecay;
}
export class HalfLifeDecay extends DecayFunction {
  constructor(options?: Timed & { halfLife?: ByType; defaultHalfLife?: number });
  compute(fact: Fact, queryTime: Date): number;
  getBeta(factType: string): number;
}
export class LinearDecay extends DecayFunction {
  constructor(options?: Timed & { rate?: ByType; defaultRate?: number });
  compute(fact: Fact, queryTime: Date): number;
  expiryTime(factType: string): number;
}
export class PowerLawDecay extends DecayFunction {
  constructor(options?: Timed & { exponent?: ByType; defaultExponent?: number });
  compute(fact: Fact, queryTime: Date): number;
}
export class WeibullDecay extends DecayFunction {
  constructor(options?: Timed & {
    scale?: ByType; shape?: ByType; defaultScale?: number; defaultShape?: number;
  });
  compute(fact: Fact, queryTime: Date): number;
}

type FilterOptions = { decayFn: Decay; threshold?: number };
export class EpistemicFilter {
  constructor(options: FilterOptions);
  readonly threshold: number;
  filter<F extends Fact>(facts: readonly F[], queryTime: Date): F[];
  partition<F extends Fact>(facts: readonly F[], queryTime: Date): [F[], F[]];
  needsReacquisition(facts: readonly Fact[], queryTime: Date): boolean;
}

interface Verification {
  readonly robustness: number;
  readonly satisfied: boolean;
  readonly stepValidity: readonly number[];
  readonly weakestStepIndex: number | null;
  readonly weakestFact: Fact | null;
  readonly outputConfidenceBound: number;
}
export interface STLResult extends Verification {}
export class STLResult { constructor(options: Verification); }
export class STLVerifier {
  constructor(options: FilterOptions);
  readonly threshold: number;
  stepValidity(step: ReasoningStep, queryTime: Date): number;
  verify(trace: ReasoningTrace): STLResult;
  robustness(trace: ReasoningTrace): number;
}

interface DescriptiveStats {
  readonly min: number;
  readonly max: number;
  readonly mean: number;
  readonly median: number;
  readonly std: number;
  readonly p25: number;
  readonly p75: number;
}
export interface AgeStats extends DescriptiveStats {}
export class AgeStats {
  constructor(options: DescriptiveStats);
  toDict(): DescriptiveStats;
}
export interface ValidityStats extends DescriptiveStats {}
export class ValidityStats {
  constructor(options: DescriptiveStats);
  toDict(): DescriptiveStats;
}
export class CorpusStats {
  constructor(options: { facts: readonly Fact[]; queryTime: Date; decayFn: Decay });
  readonly factCount: number;
  readonly temporalSpanDays: number;
  readonly effectiveDensity: number;
  readonly ageStats: AgeStats | null;
  readonly validityStats: ValidityStats | null;
  stalenessRate(threshold: number): number;
  coverageGaps(minGapDays: number): [Date, Date][];
  summary(): {
    factCount: number; temporalSpanDays: number; effectiveDensity: number;
    ageStats: DescriptiveStats | null; validityStats: DescriptiveStats | null;
  };
}

export abstract class EstimationMethod {
  abstract fit(ages: readonly number[], valid: readonly boolean[]): number;
}
export class MLEBernoulli extends EstimationMethod {
  fit(ages: readonly number[], valid: readonly boolean[]): number;
}
export class MomentMatching extends EstimationMethod {
  fit(ages: readonly number[], valid: readonly boolean[]): number;
}
export class EnsembleMethod extends EstimationMethod {
  constructor(options: { methods: readonly EstimationMethod[]; weights?: readonly number[] | null });
  fit(ages: readonly number[], valid: readonly boolean[]): number;
}
interface Estimate {
  readonly beta: number;
  readonly halfLife: number;
  readonly logLikelihood: number;
  readonly nObs: number;
  readonly nValid: number;
  readonly converged: boolean;
  readonly factType: string;
}
export interface BetaEstimateResult extends Estimate {}
export class BetaEstimateResult {
  constructor(options: Estimate);
  toDict(): Estimate;
}
type Labelled = { facts: readonly Fact[]; labels: readonly boolean[]; queryTime: Date };
export class BetaEstimator {
  constructor(options?: { method?: EstimationMethod | null });
  fit(options: { ages: readonly number[]; valid: readonly boolean[]; factType?: string }): BetaEstimateResult;
  fitCorpus(options: Labelled): Record<string, BetaEstimateResult>;
  toDecay(results: Record<string, BetaEstimateResult>, defaultBeta?: number): ExponentialDecay;
}

export abstract class ScoringStrategy {
  abstract score(similarity: number, validity: number): number;
}
export class MultiplicativeScoring extends ScoringStrategy {
  score(similarity: number, validity: number): number;
}
export class HarmonicScoring extends ScoringStrategy {
  score(similarity: number, validity: number): number;
}
export class WeightedBlendScoring extends ScoringStrategy {
  constructor(alpha: number);
  readonly alpha: number;
  score(similarity: number, validity: number): number;
}
export class PowerScoring extends ScoringStrategy {
  constructor(alpha: number);
  readonly alpha: number;
  score(similarity: number, validity: number): number;
}
interface Score {
  readonly fact: Fact;
  readonly similarity: number;
  readonly validity: number;
  readonly combinedScore: number;
}
export interface ScoredFact extends Score {}
export class ScoredFact { constructor(options: Score); }
export class TemporalScorer {
  constructor(options: { decayFn: Decay; strategy?: ScoringStrategy | null });
  readonly strategy: ScoringStrategy;
  readonly decayFn: Decay;
  scoreFact(fact: Fact, similarity: number, queryTime: Date): ScoredFact;
  scoreFacts(facts: readonly Fact[], similarities: readonly number[], queryTime: Date): ScoredFact[];
  rank(facts: readonly Fact[], similarities: readonly number[], queryTime: Date, topK?: number | null): ScoredFact[];
}

type Metric = "auc_roc" | "brier_score" | "log_loss" | "ranking_correlation";
type Comparison = Readonly<Record<Metric, number> & { name: string }>;
export interface DecayComparisonResult extends Comparison {}
export class DecayComparisonResult {
  constructor(options: Comparison & { decayFn: Decay });
  readonly decayFn: Decay;
  toDict(): Comparison;
}
export class DecayComparison {
  constructor(options: Labelled & { decayFns: Record<string, Decay> });
  compare(): DecayComparisonResult[];
  best(metric?: Metric): DecayComparisonResult;
  summary(): {
    nFacts: number; nValid: number; nDecayFns: number; queryTime: string;
    bestByAuc: string; bestByBrier: string; results: Comparison[];
  };
}
export class PluginValidationError extends Error {}
/** The validator requires an instance of the exported DecayFunction base class. */
export function validateDecayFunction<T extends Decay>(fn: T): T;
/** Supply an instance of EstimationMethod or a subclass. */
export function validateEstimationMethod<T extends EstimationMethod>(method: T): T;
/** Supply an instance of ScoringStrategy or a subclass. */
export function validateScoringStrategy<T extends ScoringStrategy>(strategy: T): T;

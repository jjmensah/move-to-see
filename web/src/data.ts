// ==========================================================
// web/src/data.ts
// ==========================================================
// Types of the files in public/data/, written by the Python scripts
// in scripts/, with the loaders and formatters. Everything physical
// is computed in Python; the browser selects, formats and draws.

import { readScans, type TrialScans } from "./lib/scans";

// ------------------------------------------
// Shared types
// ------------------------------------------
// Condition and controller ids, and vectors in metres.
export type Cond = "C1" | "C2" | "C3" | "C4";
export type Ctrl = "info" | "blind" | "fixed";
export type V2 = [number, number];
export type V3 = [number, number, number];
type Rect = [number, number, number, number]; // xmin, xmax, ymin, ymax

// ------------------------------------------
// Conditions and controllers
// ------------------------------------------
// CTRLS is the order of every recorded triple; SHOWN is the order on
// the page. The names of the controllers are those of the report.
export const CONDS: Cond[] = ["C1", "C2", "C3", "C4"];
export const CTRLS: Ctrl[] = ["info", "blind", "fixed"];
export const SHOWN: Ctrl[] = ["info", "fixed", "blind"];

export const COND_NAME: Record<Cond, string> = { C1: "Clear air", C2: "Fog", C3: "Sunlight", C4: "White box" };
export const COND_DETAIL: Record<Cond, string> = {
  C1: "Black box in clear air",
  C2: "Black box in fog",
  C3: "Black box in full sun",
  C4: "White box in clear air",
};

export const CTRL_LABEL: Record<Ctrl, string> = {
  info: "Information-driven",
  blind: "Physics-blind",
  fixed: "Fixed route",
};
export const CTRL_NOTE: Record<Ctrl, string> = {
  info: "Predicts what its laser would pick up from each spot, then goes to the best one.",
  blind: "Plans the same way, but assumes its laser picks up everything in view.",
  fixed: "Drives one set loop around the yard.",
};

// ------------------------------------------
// World
// ------------------------------------------
// The yard, the fixed route and the four conditions (world.json).
type ConditionInfo = { label: string; rho: number; visibilityM: number; sun: number };

export type World = {
  version: 1;
  arena: Rect;
  boxes: { lo: V3; hi: V3 }[];
  rough: Rect[];
  prior: { lo: V3; hi: V3 };
  targetHalf: V3;
  start: [number, number, number, number];
  fixedRoute: V2[];
  routeClosed: boolean;
  dt: number;
  steps: number;
  toleranceM: number;
  dwellSamples: number;
  conditions: Record<Cond, ConditionInfo>;
  conditionsOrder: Cond[];
};

// ------------------------------------------
// Replay
// ------------------------------------------
// One trial: every controller's states, belief and error (replay/Cx/tt.json).
export type ReplayCtrl = {
  states: [number, number, number][];
  mean: V3[];
  covXY: [number, number, number][];
  error: number[];
  dwellStart: number | null;
  timeScoreS: number;
  goals: (V2 | null)[] | null;
  nDetected: number[];
  nTargetDetected: number[];
};

export type Replay = {
  version: 1;
  condition: Cond;
  trial: number;
  seed: number;
  dt: number;
  qTrue: V3;
  controllers: Record<Ctrl, ReplayCtrl>;
};

// ------------------------------------------
// SensorGrid
// ------------------------------------------
// Detection and range-noise curves over the parameter grid (sensor.json).
export type SensorGrid = {
  version: 1;
  rangeM: number[];
  rho: number[];
  visibilityM: number[];
  sun: number[];
  extinctionPerM: number[];
  reportingWindow: V2;
  curves: { pd: number[]; sigmaM: number[]; r50M: number }[];
};

// ------------------------------------------
// Decisions
// ------------------------------------------
// Three planning steps of fog trial 0 (decisions.json).
export type Candidate = {
  id: number;
  xy: V2;
  heading: number;
  informationNat: number;
  travelS: number;
  scoreNat: number;
  evaluatedByPolicy: boolean;
};

export type Decision = {
  k: number;
  state: [number, number, number, number];
  mean: V3;
  previousId: number | null;
  bestId: number;
  selectedId: number;
  goalKept: boolean;
  candidates: Candidate[];
  particlesXY?: V2[];
  weights?: number[];
  support?: V2[];
};

export type Decisions = {
  version: 1;
  condition: Cond;
  trial: number;
  seed: number;
  controller: Ctrl;
  lambda: number;
  switchMargin: number;
  supportSize: number;
  steps: Decision[];
};

// ------------------------------------------
// Results
// ------------------------------------------
// Paired time scores, summaries and the registered tests (results.json).
type Summary = {
  n: number;
  successCount: number;
  successRate: number;
  successWilson95: V2;
  medianTimeScoreS: number;
  timeScoreCi95: V2;
  meanTimeScoreS: number;
  medianFinalErrorM: number;
  finalErrorCi95: V2;
  maxFinalErrorM: number;
  meanPathLengthM: number;
  noTargetReturnFraction: number;
  fallbackSteps?: number;
  infeasibleSteps?: number;
  meanPlanTimeS?: number;
  meanUpdateTimeS?: number;
};

export type Pair = {
  trial: number;
  timeScoreS: [number, number, number];
  dwellStart: [number | null, number | null, number | null];
  finalErrorM: [number, number, number];
};

export type Comparison = {
  hypothesis: "H1" | "H2";
  condition: Cond;
  against: "fixed" | "blind";
  pRaw: number;
  pHolm: number;
  medianPairedDifferenceS: number;
  differenceCi95: V2;
  infoFaster: number;
  ties: number;
  infoSlower: number;
  infoOnlySuccess?: number;
  otherOnlySuccess?: number;
};

export type Results = {
  version: 1;
  n: number;
  steps: number;
  dt: number;
  paired: Record<Cond, Pair[]>;
  summary: Record<Cond, Record<Ctrl, Summary>>;
  comparisons: Comparison[];
  control: { medianPairedDifferenceS: number; differenceCi95: V2; marginS: number };
  verdicts: { H1: boolean; H2: boolean; H3: boolean };
};

// ------------------------------------------
// Evidence
// ------------------------------------------
// Registered checks, deviations and the test run (evidence.json).
export type Experiment = {
  id: string;
  title: string;
  exploratory: boolean;
  source?: string;
  criteria: { key: string; text: string; supported: boolean }[];
  observations: { label: string; value: number; unit: string; source?: string }[];
  provenance: { seed: number; sourceSha256: string; timestamp: string };
};

export type Evidence = {
  version: 1;
  experiments: Experiment[];
  source?: string;
  deviations: { text: string; source: string }[];
  tests: {
    command: string;
    sourceSha256: string;
    collected: number;
    passed: number | null;
    failed: number | null;
    skipped: number | null;
    deselected: number | null;
    executedAt: string | null;
    statCollected?: number;
    statCommand?: string;
  };
};

// ------------------------------------------
// load
// ------------------------------------------
// Fetches a data file once; a failed request is forgotten so a retry refetches.
const cache = new Map<string, Promise<unknown>>();

export function load<T>(path: string): Promise<T> {
  let p = cache.get(path) as Promise<T> | undefined;
  if (!p) {
    p = fetch(`data/${path}`).then(r => {
      if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
      return r.json() as Promise<T>;
    });
    p.catch(() => cache.delete(path));
    cache.set(path, p);
  }
  return p;
}

// ------------------------------------------
// replayPath
// ------------------------------------------
// Path of one trial's replay file.
const file = (c: Cond, trial: number) => `${c}/${String(trial).padStart(2, "0")}`;
export const replayPath = (c: Cond, trial: number) => `replay/${file(c, trial)}.json`;

// ------------------------------------------
// loadScans
// ------------------------------------------
// Fetches and unpacks one trial's laser returns. Unpacked they take
// about 5 MB, so only the last few trials are kept.
const scanCache = new Map<string, Promise<TrialScans>>();

export function loadScans(c: Cond, trial: number): Promise<TrialScans> {
  const key = file(c, trial);
  let p = scanCache.get(key);
  if (!p) {
    p = fetch(`data/scans/${key}.bin`).then(async r => {
      if (!r.ok || !r.body) throw new Error(`scans/${key}: HTTP ${r.status}`);
      const raw = r.body.pipeThrough(new DecompressionStream("gzip"));
      return readScans(await new Response(raw).arrayBuffer());
    });
    p.catch(() => scanCache.delete(key));
    scanCache.set(key, p);
    if (scanCache.size > 6) scanCache.delete(scanCache.keys().next().value!);
  }
  return p;
}

// ------------------------------------------
// Formatters
// ------------------------------------------
// Seconds and metres for display. Time scores are multiples of
// 0.25 s, so two decimals are exact; lengths switch to mm below 0.1 m.
export const fmtS = (s: number) => `${s < 0 ? "−" : ""}${Number(Math.abs(s).toFixed(2))} s`;

/** Metres with a unit that suits the size: mm below 0.1 m. */
export function fmtM(m: number): string {
  if (m < 0.1) return `${(m * 1000).toFixed(m < 0.01 ? 1 : 0)} mm`;
  return `${m.toFixed(2)} m`;
}

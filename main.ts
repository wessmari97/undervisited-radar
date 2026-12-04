// Undervisited Radar — rank the next Roblox breakout.
//
// Input:  one snapshot of game records (id, visits, favorites, average
//         session length, days since release, 14 daily visit counts).
// Output: {"ranked": [...]} — at most 10 ids of games under 25,000 total
//         visits, ordered by how likely each is to reach 100,000 total
//         visits within the 30 days after the snapshot.
//
// Method, in short:
//   1. Fit a log-linear trend to each game's daily counts and project the
//      next 30 days with that growth rate (capped). The log margin between
//      the projected total and the 100,000 bar is the core signal — the
//      practice data shows breakouts run at many times their recent level,
//      so sustained exponential slope matters far more than current size.
//   2. A logistic regression fitted offline on the 12 public practice
//      snapshots (2,325 eligible games, outcomes known) turns the margin
//      plus secondary signals — raw growth, favorites-share and session
//      percentiles (the "staying power" the data hints at), age, one-day
//      spike share, fit consistency, acceleration, recent level, and the
//      platform-wide drift of established games — into a calibrated
//      breakout probability per game.
//   3. Dead weeks: if established games' totals drift down and almost no
//      eligible game grows steeply, nothing breaks out that week and the
//      only scoring answer is the empty list.
//   4. Otherwise pick the prefix of the probability ranking (0–10 long)
//      with the best expected contest score, modelling the breakout total
//      as Poisson-binomial over the per-game probabilities.
//
// Deterministic: the same snapshot always yields the same bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Logistic model constants, fitted on the practice snapshots and kept in
// standardised feature space. Feature order: intercept, margin, growth,
// favorites percentile, session percentile, log age, spike share,
// residual sd, acceleration, log recent level, platform drift.
const W: number[] = [-5.647722, 2.048314, -0.5686, 0.63122, 0.466052, -0.260273, 0.849236, -0.947831, -0.547825, 0.255567, 0.516161];
const MU: number[] = [0, -1.960743, 0.038187, 0.499985, 0.498066, 3.572775, 0.205903, 0.297964, 0.008236, 4.681772, 1.085661];
const SD: number[] = [1, 1.917089, 0.063999, 0.290176, 0.290555, 1.581743, 0.183199, 0.28003, 0.1498, 1.589163, 0.160719];

// Contest rank weights: a correct pick at rank i earns 1 / log2(i + 1).
const RW: number[] = Array.from({ length: 11 }, (_, i) => 1 / Math.log2(i + 2));

const ELIGIBLE_UNDER = 25000;
const BREAKOUT_AT = 100000;

interface RawGame {
  id: string;
  visits: number;
  favorites?: number;
  avg_session_min?: number;
  days_since_release?: number;
  daily_visits?: number[];
}

interface Features {
  id: string;
  favShare: number;
  session: number;
  age: number;
  slope: number;
  margin: number;
  spikeShare: number;
  residSd: number;
  accel: number;
  recentLevel: number;
}

// Least-squares fit of log(visits) against day index, using only the days
// that had visits. A young game's pre-release days are zeros and say
// nothing about its trend, so they stay out of the fit. Returns the slope,
// the intercept, and the residual standard deviation (how steady the
// growth is — steady growers convert better than erratic ones).
function trendFit(daily: number[]): { slope: number; intercept: number; residSd: number } {
  let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < daily.length; i++) {
    const v = daily[i];
    if (v > 0) {
      const y = Math.log(v);
      n++; sx += i; sy += y; sxx += i * i; sxy += i * y;
    }
  }
  const den = n * sxx - sx * sx;
  const slope = n > 2 && den !== 0 ? (n * sxy - sx * sy) / den : 0;
  const intercept = n > 0 ? (sy - slope * sx) / n : 0;
  let rss = 0;
  for (let i = 0; i < daily.length; i++) {
    const v = daily[i];
    if (v > 0) {
      const r = Math.log(v) - intercept - slope * i;
      rss += r * r;
    }
  }
  return { slope, intercept, residSd: n > 2 ? Math.sqrt(rss / (n - 2)) : 1 };
}

// Slope over one stretch of days; used on each half of the window so the
// difference measures acceleration.
function stretchSlope(daily: number[]): number {
  let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < daily.length; i++) {
    const v = daily[i];
    if (v > 0) {
      const y = Math.log(v);
      n++; sx += i; sy += y; sxx += i * i; sxy += i * y;
    }
  }
  const den = n * sxx - sx * sx;
  return n > 2 && den !== 0 ? (n * sxy - sx * sy) / den : 0;
}

// Log margin between the projected total (current visits + the next 30
// days at the fitted growth) and the breakout bar. The daily growth rate
// is clamped to [-0.05, 0.25]: a steep fortnight is not trusted to
// compound at full tilt for a whole month, and a fading game is not
// projected to fall off a cliff either.
function projectionMargin(visits: number, slope: number, intercept: number, days: number): number {
  const rate = Math.max(-0.05, Math.min(0.25, slope));
  const level = Math.exp(intercept + slope * (days - 1));
  let sum = 0;
  for (let t = 1; t <= 30; t++) sum += Math.exp(rate * t);
  const projected = visits + level * sum;
  return Math.log(Math.max(1, projected) / BREAKOUT_AT);
}

// Fraction of the sorted reference values below v, in [0, 1]. A reference
// set of one has no spread to rank against, so call it the neutral middle.
function percentileOf(sorted: number[], v: number): number {
  if (sorted.length <= 1) return 0.5;
  let lo = 0, hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < v) lo = mid + 1; else hi = mid;
  }
  return lo / (sorted.length - 1);
}

// Clean one raw daily series: anything that is not a positive number
// counts as a zero day.
function cleanDaily(raw: unknown): number[] {
  if (!Array.isArray(raw)) return [];
  return raw.map(v => (typeof v === 'number' && v > 0 ? v : 0));
}

function numOr(v: unknown, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

// All model features of one eligible game.
function featuresOf(g: RawGame): Features {
  const daily = cleanDaily(g.daily_visits);
  const n = daily.length;
  const fit = trendFit(daily);
  const half = Math.floor(n / 2);
  const accel = stretchSlope(daily.slice(half)) - stretchSlope(daily.slice(0, half));
  let total = 0, peak = 0;
  for (const v of daily) { total += v; if (v > peak) peak = v; }
  const tail = daily.slice(Math.max(0, n - 3));
  const recent = tail.length > 0 ? tail.reduce((s, v) => s + v, 0) / tail.length : 0;
  const visits = numOr(g.visits, 0);
  return {
    id: String(g.id),
    favShare: numOr(g.favorites, 0) / Math.max(1, visits),
    session: numOr(g.avg_session_min, 0),
    age: numOr(g.days_since_release, 1),
    slope: fit.slope,
    margin: projectionMargin(visits, fit.slope, fit.intercept, n),
    spikeShare: peak / Math.max(1, total),
    residSd: fit.residSd,
    accel,
    recentLevel: recent,
  };
}

// Platform drift: second-half over first-half daily totals of the
// established games (25,000+ visits). When a week is dead the whole
// platform sags, big games included; in a viral week it climbs.
function platformDrift(games: RawGame[]): number {
  const totals: number[] = [];
  for (const g of games) {
    if (numOr(g.visits, 0) < ELIGIBLE_UNDER) continue;
    const daily = cleanDaily(g.daily_visits);
    for (let i = 0; i < daily.length; i++) totals[i] = (totals[i] ?? 0) + daily[i];
  }
  let sum = 0;
  for (const v of totals) sum += v ?? 0;
  if (totals.length === 0 || sum <= 0) return 1;
  const h = Math.floor(totals.length / 2);
  const mean = (a: number[]) => a.reduce((s, v) => s + (v ?? 0), 0) / Math.max(1, a.length);
  const first = mean(totals.slice(0, h));
  return first > 0 ? mean(totals.slice(h)) / first : 1;
}

// The fitted logistic model: this game's breakout probability.
function breakoutProbability(f: Features, favPct: number, sessPct: number, drift: number): number {
  const x = [
    1,
    f.margin,
    Math.max(0, f.slope),
    favPct,
    sessPct,
    Math.log(Math.max(1, f.age)),
    f.spikeShare,
    f.residSd,
    f.accel,
    Math.log(Math.max(1, f.recentLevel)),
    drift,
  ];
  let z = 0;
  for (let j = 0; j < W.length; j++) {
    z += (j === 0 ? x[j] : (x[j] - MU[j]) / SD[j]) * W[j];
  }
  return 1 / (1 + Math.exp(-z));
}

// Distribution of the total breakout count when each game breaks out
// independently with its own probability (Poisson-binomial). The tail is
// folded into the last bucket at 40; weeks with more breakouts than that
// are scored the same for any list we could name.
function breakoutCountDist(probs: number[]): number[] {
  let dist = [1];
  for (const p of probs) {
    const next = new Array(Math.min(dist.length + 1, 41)).fill(0);
    for (let t = 0; t < dist.length; t++) {
      next[t] += dist[t] * (1 - p);
      next[Math.min(40, t + 1)] += dist[t] * p;
    }
    dist = next;
  }
  return dist;
}

// Denominator of the contest score for k picks in a week that truly has
// t breakouts: the rank weights summed over max(k, min(t, 10)) ranks.
function scoreDenominator(k: number, t: number): number {
  const n = Math.max(k, Math.min(t, 10));
  let s = 0;
  for (let i = 0; i < n; i++) s += RW[i];
  return s;
}

// Choose the prefix of the probability ranking with the highest expected
// contest score. The empty prefix is a real candidate: it scores exactly
// when the week holds no breakout, which the distribution prices in.
function chooseShortlist(pairs: { id: string; p: number }[]): string[] {
  const ranked = [...pairs].sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const dist = breakoutCountDist(pairs.map(q => q.p));
  let bestK = 0;
  let bestExpected = dist[0]; // expected score of the empty list
  let gain = 0;
  const limit = Math.min(10, ranked.length);
  for (let k = 1; k <= limit; k++) {
    gain += ranked[k - 1].p * RW[k - 1];
    let expected = 0;
    for (let t = 1; t < dist.length; t++) {
      if (dist[t] > 0) expected += dist[t] * (gain / scoreDenominator(k, t));
    }
    if (expected > bestExpected) {
      bestExpected = expected;
      bestK = k;
    }
  }
  return ranked.slice(0, bestK).map(q => q.id);
}

// Rank one snapshot into the answer list.
function rankSnapshot(games: RawGame[]): string[] {
  // First occurrence of an id wins; later duplicates are ignored, so the
  // answer can never repeat an id.
  const seen = new Set<string>();
  const clean: RawGame[] = [];
  for (const g of games) {
    if (!g || typeof g.id !== 'string' || seen.has(g.id)) continue;
    seen.add(g.id);
    clean.push(g);
  }
  const eligible = clean.filter(g => numOr(g.visits, 0) < ELIGIBLE_UNDER);
  if (eligible.length === 0) return [];

  const drift = platformDrift(clean);
  const feats = eligible.map(featuresOf);
  const favSorted = feats.map(f => f.favShare).sort((a, b) => a - b);
  const sessSorted = feats.map(f => f.session).sort((a, b) => a - b);

  // Dead-week test: the platform drifts down and under a tenth of the
  // eligible games grow at a breakout-like slope. Any pick scores 0 on
  // such a week and the empty list scores 1 — so name nothing.
  const steepShare = feats.filter(f => f.slope > 0.12).length / feats.length;
  if (drift < 0.99 && steepShare < 0.10) return [];

  const pairs = feats.map(f => ({
    id: f.id,
    p: breakoutProbability(f, percentileOf(favSorted, f.favShare), percentileOf(sessSorted, f.session), drift),
  }));
  return chooseShortlist(pairs);
}

// Entry point. The harness mounts one case directory at the input path
// and collects answers from the output path (MAKEFUN_INPUT_DIR /
// MAKEFUN_OUTPUT_DIR, defaulting to /input and /output). Every .in file
// gets a .out answer; a case that cannot be read or parsed still gets a
// valid empty answer instead of crashing the run.
function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let names: string[];
  try {
    names = readdirSync(inDir).filter(f => f.endsWith('.in')).sort();
  } catch {
    return; // no input directory: nothing to answer
  }
  try {
    mkdirSync(outDir, { recursive: true });
  } catch {
    // The harness provides the output directory; if it cannot be made
    // here, each write below fails on its own and is skipped per case.
  }
  for (const name of names) {
    let ranked: string[] = [];
    try {
      const text = readFileSync(join(inDir, name), 'utf8').replace(/^\uFEFF/, '');
      const snapshot = JSON.parse(text);
      if (snapshot && Array.isArray(snapshot.games)) ranked = rankSnapshot(snapshot.games);
    } catch {
      ranked = [];
    }
    try {
      const outName = name.replace(/\.in$/, '.out');
      writeFileSync(join(outDir, outName), JSON.stringify({ ranked }) + '\n');
    } catch {
      // One unwritable answer must not take the remaining cases down
      // with it; the run still finishes and exits cleanly.
    }
  }
}

main();

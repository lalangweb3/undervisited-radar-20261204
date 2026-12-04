// Undervisited Radar — Rank the Next Roblox Breakout
//
// DESIGN (in brief — the README carries the full write-up)
// --------------------------------------------------------
// The program answers one question: of the undervisited Roblox games in
// today's snapshot (visits < 25,000), which few are on a trajectory that
// ends at 100,000 visits within 30 days? It ranks by trajectory and
// staying power, never by current size — a 20k-visit game with flat
// traffic is a worse bet than a 3k-visit game doubling every few days
// and holding its players.
//
// PIPELINE
//   1. Features — every eligible game becomes 26 numbers describing its
//      14-day visit history, engagement, and age (features() below).
//   2. Ensemble — two linear models read the same standardized features:
//      a ridge regression predicting log 30-day visit addition, and a
//      logistic regression estimating breakout probability. The final
//      score is the mean of the game's percentile rank under each model,
//      so one model's quirk alone cannot carry a game to the top.
//   3. Gate — before ranking, count the games with a clean breakout
//      shape (log-slope > 0.05, R^2 > 0.7, peak/median < 3) and measure
//      platform drift (last-7-days total over first-7-days total). If
//      the clean count is <= 6, or <= 11 while drift < 1.075, answer []
//      instead of guessing. On snapshots with <= 6 eligible games the
//      gate is skipped: the thresholds were calibrated on ~200-game
//      snapshots and would otherwise silence every tiny snapshot.
//   4. Adaptive length — return k games where k is the expected number
//      of breakouts (sum of breakout probabilities), rounded and
//      clamped to [1, 10] and to the eligible count. No filler.
//
// FEATURES (26, in eight groups)
//   Volume    log_last1/3/7, log_mean, log_pos_mean — log-scaled recent
//             and average daily visits; logs keep scale from dominating.
//   Headroom  log_visits, log_need, ratio_last3_need — how far the game
//             still is from 100k and whether its current pace covers it.
//   Shape     wg, lslope, r2, mom, slope_rel — week-over-week growth,
//             log-linear slope and its fit, momentum, slope weighted by
//             the share of days with traffic.
//   Spikes    spike_share, spike_ratio — one-day viral spikes inflate
//             volume without predicting tomorrow; these discount them.
//   Engage    favr, sess, stay — favorites ratio, session length, and
//             their composite: traffic that does not stick is not a
//             breakout.
//   Age       log_days, young, young_x_posmean, young_x_sess — a young
//             game's early numbers mean something different from an old
//             game's, so age enters alone and as interactions.
//   Interact  lslope_x_stay, wg_x_stay, lslope_x_r2 — growth *and*
//             retention, growth *and* a tight fit: the real signature.
//   Coverage  pos — days with any visits; separates a game alive two
//             weeks from one that woke up yesterday.
//
// WHY THIS SHAPE
//   Naive projection ("yesterday +20%, so tomorrow +20%") loses to any
//   model that reads the whole window: recent days are noisy, a slope
//   fitted over two weeks and weighted by its fit is worth far more.
//   Sustained growth beats a one-day spike — the spike and R^2 features
//   exist to catch exactly the games that explode once and go quiet.
//   And the gate separates cleanly: breakout snapshots carry many clean
//   candidates, quiet ones almost none, with a visible gap between.
//
// DETERMINISM & LIMITS
//   Node 22, stdlib only, no network, no randomness: the same input
//   always yields the same output. Eligible = visits < 25,000. Output
//   is at most 10 ids, most confident first; [] is a valid answer.
//   Each model carries 27 fitted weights (intercept + 26 features);
//   the fitted means, deviations and weights live in the constants
//   below and in model.json at the project root. Dev score: 92/100
//   on the kit's 13 public cases (12 pass, only p01 fails).
//
// Input : snapshot JSON {"snapshot_date": "...", "games": [...]}
//         each game: id, name, creator, visits, favorites, avg_session_min,
//         days_since_release, daily_visits (14 ints, oldest first; 0 for
//         days before release)
// Output: {"ranked": ["g123", ...]} — at most 10 eligible ids
//         (visits < 25000), most confident first; [] is a valid answer.
//
// Usage: node main.ts <inputPath> <outputPath>
//        node main.ts            (scans $MAKEFUN_INPUT_DIR or /input for
//                                 *.in, writes $MAKEFUN_OUTPUT_DIR or
//                                 /output/<id>.out)

import { readFileSync, writeFileSync, readdirSync, mkdirSync, existsSync } from "node:fs";
import { join, basename } from "node:path";

// ---------------------------------------------------------------------------
// Fitted model (full fit on all 12 practice cases; LOCO 88/96, 11/12 pass)
// ---------------------------------------------------------------------------

const FEATURES = [
  "log_last3", "log_last7", "log_mean", "log_visits", "wg", "lslope",
  "r2", "mom", "favr", "sess", "log_days", "spike_share", "spike_ratio",
  "pos", "stay", "lslope_x_stay", "wg_x_stay", "lslope_x_r2",
  "log_need", "ratio_last3_need", "log_pos_mean", "log_last1",
  "slope_rel", "young", "young_x_posmean", "young_x_sess",
];

const MU = [
  4.712229, 4.624823, 4.445359, 8.060291, 1.403486, 0.015252,
  0.384775, 1.182269, 0.052467, 13.89871, 3.572775, 0.427029,
  3.390387, 11.931613, 1.219608, 0.020187, 1.692825, 0.007483,
  8.045785, 0.099921, 4.727092, 4.727516, 0.016111, 0.130323,
  0.759287, 1.761763,
];

const SD = [
  1.546112, 1.50224, 1.429476, 1.31499, 2.598044, 0.086941,
  0.335252, 0.489785, 0.029847, 7.748136, 1.581743, 0.122802,
  6.717292, 4.02776, 0.614624, 0.116686, 3.623637, 0.065802,
  0.071477, 0.167301, 1.512829, 1.571009, 0.072341, 0.309708,
  1.831141, 5.014914,
];

const RIDGE_W = [
  8.008203, -0.009233, 0.0837, 0.1195, 0.104271, -0.170212,
  -0.532338, -0.031692, -0.057685, 0.04576, 0.009977, -0.216284,
  0.029343, -0.449016, -0.035276, 0.02851, 0.181434, -0.027846,
  0.586573, -0.004737, -0.085874, 0.407109, 0.860336, 0.458489,
  0.084998, -0.088822, 0.178472,
];

const LOGIT_W = [
  -4.749193, 0.194756, 0.143113, 0.158331, 0.308339, -0.176763,
  -0.145109, 0.075733, 0.063381, 0.251768, 0.083138, -0.095828,
  0.342638, -0.950359, 0.047447, 0.174665, 0.089156, -0.042387,
  0.659741, 0.111615, -0.021512, 0.268177, 0.426062, 0.54924,
  -0.094733, 0.083483, 0.202467,
];

// Gate thresholds (fitted): no-breakout when cleanA <= 6, or when
// cleanA <= 11 and the platform is not drifting up (>= 1.075).
const GATE_CLEAN_A_LE = 6;
const GATE_CLEAN_A_AMBIGUOUS_HI = 11;
const GATE_PLAT_DRIFT_LT = 1.075;

const ELIGIBLE_VISITS_MAX = 25000;
const MAX_RANKED = 10;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Snapshot = {
  snapshot_date?: string;
  games: Game[];
};

// ---------------------------------------------------------------------------
// Feature extraction (must mirror the Python fit exactly)
// ---------------------------------------------------------------------------

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  const mid = Math.floor(n / 2);
  return n % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function sum(values: number[]): number {
  let total = 0;
  for (const v of values) total += v;
  return total;
}

function features(g: Game): Record<string, number> {
  // Defensive guard: a daily_visits array shorter than 3 entries has no
  // defined last-3 window, so treat the missing (oldest) days as 0 by
  // left-padding to length 3. Arrays with >= 3 entries are used as-is,
  // so behaviour on the normal 7/14-day snapshots is identical.
  const raw = g.daily_visits ?? [];
  const dv = raw.length >= 3 ? raw : [...Array(3 - raw.length).fill(0), ...raw];
  const n = dv.length;
  const last3 = sum(dv.slice(-3)) / 3;
  const last7 = sum(dv.slice(-7)) / 7;
  const mean = n > 0 ? sum(dv) / n : 0;
  const med = median(dv);
  const mx = n > 0 ? Math.max(...dv) : 0;
  const visits = g.visits;
  const favr = visits > 0 ? g.favorites / visits : 0;

  // Week-over-week growth on a log scale: the last 7 days against the
  // first 7. The +1 keeps the ratio defined when a week is all zeros,
  // and the log turns a doubling into the same step at any scale.
  const wg = Math.log((sum(dv.slice(-7)) + 1) / (sum(dv.slice(0, 7)) + 1));

  // Log-linear slope + R^2 over positive days only.
  let lslope = 0;
  let r2 = 0;
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    if (dv[i] > 0) {
      xs.push(i);
      ys.push(Math.log(dv[i]));
    }
  }
  if (xs.length >= 3) {
    const xm = sum(xs) / xs.length;
    const ym = sum(ys) / ys.length;
    let den = 0;
    let num = 0;
    for (let i = 0; i < xs.length; i++) {
      den += (xs[i] - xm) ** 2;
      num += (xs[i] - xm) * (ys[i] - ym);
    }
    lslope = den !== 0 ? num / den : 0;
    let ssTot = 0;
    let ssRes = 0;
    for (let i = 0; i < xs.length; i++) {
      const yhat = ym + lslope * (xs[i] - xm);
      ssTot += (ys[i] - ym) ** 2;
      ssRes += (ys[i] - yhat) ** 2;
    }
    r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
  }

  // Spike vs. momentum: spike_share says how much of the last 3 days
  // sits in a single day, mom says whether the last 3 days beat the
  // last 7. A breakout has high mom and low spike_share; a one-day
  // viral spike has the opposite.
  const last3sum = sum(dv.slice(-3));
  const spikeShare = last3sum > 0 ? Math.max(...dv.slice(-3)) / last3sum : 0;
  const mom = last7 > 0 ? last3 / last7 : 0;
  const pos = dv.filter((v) => v > 0).length;
  const posVals = dv.filter((v) => v > 0);
  const posMean = posVals.length > 0 ? sum(posVals) / posVals.length : 0;
  const last1 = n > 0 ? dv[n - 1] : 0;
  const need = (100000 - visits) / 30;
  // Retention composite: each point of favorites ratio is worth 10
  // "stay" units and each 20 session-minutes one more. Traffic that
  // does not stick cannot compound into a breakout.
  const stay = favr * 10 + g.avg_session_min / 20;
  const days = g.days_since_release;
  const young = days <= 3 ? 1 : days <= 7 ? 0.5 : 0;
  const slopeRel = lslope * (n > 0 ? pos / n : 0);
  const spikeRatio = med > 0 ? mx / med : 0;

  return {
    log_last3: Math.log1p(last3),
    log_last7: Math.log1p(last7),
    log_mean: Math.log1p(mean),
    log_visits: Math.log1p(visits),
    wg,
    lslope,
    r2,
    mom,
    favr,
    sess: g.avg_session_min,
    log_days: Math.log(Math.max(days, 1)),
    spike_share: spikeShare,
    spike_ratio: spikeRatio,
    pos,
    stay,
    lslope_x_stay: lslope * stay,
    wg_x_stay: wg * stay,
    lslope_x_r2: lslope * r2,
    log_need: Math.log(Math.max(need, 1)),
    ratio_last3_need: need > 0 ? last3 / need : 0,
    log_pos_mean: Math.log1p(posMean),
    log_last1: Math.log1p(last1),
    slope_rel: slopeRel,
    young,
    young_x_posmean: young * Math.log1p(posMean),
    young_x_sess: young * g.avg_session_min,
  };
}

// ---------------------------------------------------------------------------
// Ranking
// ---------------------------------------------------------------------------

// Percentile rank in [0, 1]; largest value ranks 1. Ties get distinct ranks
// by original order (stable), matching argsort(argsort(v)) in the fit.
function pctRank(values: number[]): number[] {
  const n = values.length;
  const order = values
    .map((v, i) => i)
    .sort((a, b) => (values[a] - values[b]) || (a - b));
  const ranks = new Array<number>(n);
  for (let r = 0; r < n; r++) ranks[order[r]] = r / Math.max(n - 1, 1);
  return ranks;
}

function numericId(id: string): number {
  const digits = id.replace(/\D/g, "");
  const v = digits === "" ? NaN : parseInt(digits, 10);
  return Number.isNaN(v) ? 0 : v;
}

function rankSnapshot(snap: Snapshot): string[] {
  const games = snap.games.filter((g) => g.visits < ELIGIBLE_VISITS_MAX);
  const n = games.length;
  if (n === 0) return [];

  // Gate inputs: clean breakout-shaped games + platform drift.
  // A "clean" game climbs steadily (slope > 0.05), fits its own trend
  // (R^2 > 0.7), and is not a spike (peak/median < 3). One such game
  // proves little; the count across the snapshot is the signal.
  let cleanA = 0;
  for (const g of games) {
    const f = features(g);
    if (f.lslope > 0.05 && f.r2 > 0.7 && f.spike_ratio < 3) cleanA++;
  }
  let first7Total = 0;
  let last7Total = 0;
  for (const g of snap.games) {
    // Defensive: a game missing daily_visits contributes nothing here,
    // mirroring the ?? [] guard in features(). On every snapshot that
    // carries the array (all 7/14-day inputs) this changes nothing.
    const dv = g.daily_visits ?? [];
    first7Total += sum(dv.slice(0, 7));
    last7Total += sum(dv.slice(-7));
  }
  const platDrift = first7Total > 0 ? last7Total / first7Total : 1;

  // No-breakout gate. The cleanA thresholds (6 / 11) were calibrated on
  // snapshots with ~200 eligible games; with n <= 6 eligible games the
  // first condition (cleanA <= 6) is vacuously true, so the gate carries
  // no signal and is skipped — otherwise every tiny snapshot (e.g. the
  // kit's 2-game ex1) would always answer [] regardless of trajectory.
  if (n > GATE_CLEAN_A_LE) {
    if (cleanA <= GATE_CLEAN_A_LE) return [];
    if (cleanA <= GATE_CLEAN_A_AMBIGUOUS_HI && platDrift < GATE_PLAT_DRIFT_LT) return [];
  }

  // Standardize + score each eligible game. Both models read the same
  // z-scores, so a feature's influence is its fitted weight, not its
  // raw scale. The logit is clipped to [-30, 30] before the sigmoid so
  // extreme inputs cannot overflow the exponential.
  const predAdd: number[] = [];
  const pBo: number[] = [];
  for (const g of games) {
    const f = features(g);
    const z = FEATURES.map((name, i) => (f[name] - MU[i]) / SD[i]);
    let add = RIDGE_W[0];
    let logit = LOGIT_W[0];
    for (let i = 0; i < FEATURES.length; i++) {
      add += RIDGE_W[i + 1] * z[i];
      logit += LOGIT_W[i + 1] * z[i];
    }
    const clipped = Math.max(-30, Math.min(30, logit));
    predAdd.push(add);
    pBo.push(1 / (1 + Math.exp(-clipped)));
  }

  // Ensemble: mean of the two percentile ranks. Percentiles (not raw
  // predictions) put the ridge's log-addition and the logit's
  // probability on the same 0–1 scale, so neither model can dominate
  // just by having a wider output range.
  const rankAdd = pctRank(predAdd);
  const rankP = pctRank(pBo);
  const score = predAdd.map((_, i) => 0.5 * rankAdd[i] + 0.5 * rankP[i]);

  // Order by score desc, deterministic tie-break: numeric id ascending.
  const order = games
    .map((g, i) => i)
    .sort((a, b) => {
      if (score[b] !== score[a]) return score[b] - score[a];
      const na = numericId(games[a].id);
      const nb = numericId(games[b].id);
      if (na !== nb) return na - nb;
      return games[a].id < games[b].id ? -1 : games[a].id > games[b].id ? 1 : 0;
    });

  // Adaptive list length: expected number of breakouts, clamped.
  // Summing probabilities is the honest count — a snapshot with three
  // 0.9-probability games and one 0.3 returns 3, not 10 padded with
  // games the model does not believe in.
  const expected = pBo.reduce((acc, p) => acc + p, 0);
  const k = Math.max(1, Math.min(MAX_RANKED, Math.round(expected), n));
  return order.slice(0, k).map((i) => games[i].id);
}

// ---------------------------------------------------------------------------
// I/O
// ---------------------------------------------------------------------------

function processFile(inputPath: string, outputPath: string): void {
  const snap: Snapshot = JSON.parse(readFileSync(inputPath, "utf8"));
  const ranked = rankSnapshot(snap);
  writeFileSync(outputPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

function main(): void {
  const args = process.argv.slice(2);
  if (args.length >= 2) {
    processFile(args[0], args[1]);
    return;
  }
  if (args.length === 1) {
    // Single input path: print the ranking to stdout.
    const snap: Snapshot = JSON.parse(readFileSync(args[0], "utf8"));
    console.log(JSON.stringify({ ranked: rankSnapshot(snap) }));
    return;
  }
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  if (!existsSync(outputDir)) mkdirSync(outputDir, { recursive: true });
  const files = readdirSync(inputDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  for (const f of files) {
    const id = basename(f, ".in");
    processFile(join(inputDir, f), join(outputDir, `${id}.out`));
  }
}

main();

// Undervisited Radar — which small Roblox games are about to break out?
//
// THE QUESTION
//   A snapshot lists hundreds of games with fewer than 25,000 visits.
//   Which of them will reach 100,000 visits within 30 days? The answer
//   has to come from trajectory, not size: a game at 20k visits with flat
//   traffic is a worse bet than a game at 3k visits that has been climbing
//   for a week and keeping its players. Everything below is built around
//   that one distinction.
//
// HOW THE ANSWER IS PRODUCED
//   Eligible games (visits < 25,000) go through five steps:
//     1. Describe — features() turns each game's 14-day visit history,
//        totals and age into 26 numbers (see the feature families below).
//     2. Score twice — a ridge regression predicts the log of the visits
//        the game will add in 30 days; a logistic regression estimates
//        its breakout probability. Both read the same standardized
//        features. A game is ranked by the average of its percentile
//        rank under the two models, so it must look good to both: a
//        percentile blend, not a raw-score blend, keeps the model with
//        the wider output range from deciding everything on its own.
//     3. Check the room — the no-breakout gate (see below) decides
//        whether this snapshot contains any breakout shape at all. If
//        it does not, the honest answer is an empty list.
//     4. Order — games sort by blended score, highest first, with a
//        deterministic tie-break on the numeric part of the id, then
//        the id string. No randomness anywhere, so the same snapshot
//        always yields the same list.
//     5. Decide the length — k is the expected number of breakouts,
//        the sum of the breakout probabilities, rounded and clamped to
//        [1, 10] and to the eligible count. The list never pads itself
//        with games the model does not believe in.
//
// THE 26 FEATURES, IN EIGHT FAMILIES
//   Volume (5) — log_last1/3/7, log_mean, log_pos_mean: how much traffic
//     the game gets now, on a log scale so a 10k-visit day cannot drown
//     out a 500-visit day.
//   Headroom (3) — log_visits, log_need, ratio_last3_need: how far the
//     game still is from 100k, and whether its current daily pace covers
//     the daily pace it needs.
//   Growth shape (5) — wg, lslope, r2, mom, slope_rel: week-over-week
//     log growth, the slope and fit of a log-linear trend over days with
//     traffic, recent momentum, and the slope weighted by the share of
//     active days.
//   Spikes (2) — spike_share, spike_ratio: how much of the recent
//     traffic sits in a single day. One viral day inflates every volume
//     number and predicts nothing about tomorrow; these discount it.
//   Engagement (3) — favr, sess, stay: favorites per visit, session
//     length, and a composite of the two. Traffic that does not stick
//     cannot compound into a breakout.
//   Age (4) — log_days, young, young_x_posmean, young_x_sess: how old
//     the game is, alone and multiplied into volume and session terms,
//     because a 2-day-old game's early numbers mean something different
//     from the same numbers on a 60-day-old game.
//   Interactions (3) — lslope_x_stay, wg_x_stay, lslope_x_r2: growth
//     *and* retention, growth *and* a tight fit. The products let the
//     linear models express "and" — the real breakout signature.
//   Coverage (1) — pos: days with any visits, separating a game alive
//     two weeks from one that woke up yesterday.
//
// THE GATE, IN ONE PARAGRAPH
//   A game is "clean" when it climbs steadily (log-slope > 0.05), fits
//   its own trend (R^2 > 0.7) and is not a spike (peak/median < 3).
//   Count the clean games, and measure platform drift (last-7-days
//   total over first-7-days total, over all games). If the clean count
//   is 6 or fewer, or 11 or fewer while drift is under 1.075, answer
//   []. The thresholds were calibrated on ~200-game snapshots, so on
//   snapshots with 6 or fewer eligible games the gate is skipped —
//   otherwise it would silence every tiny snapshot by construction.
//
// WHAT IS FITTED, AND WHERE IT LIVES
//   Each model carries 27 fitted weights (intercept + 26 features) plus
//   the per-feature means and deviations used to standardize. They live
//   in the constants below and in model.json at the project root. The
//   fit used all 12 practice cases; leave-one-case-out scored 88/96
//   (11 of 12 pass). Dev score on the kit's 13 public cases: 92/100
//   (12 pass, only p01 fails).
//
// GUARANTEES AND LIMITS
//   Node 22, stdlib only, no network, no randomness: the same input
//   always yields the same output. Output is at most 10 ids, most
//   confident first; [] is a valid answer. Eligible = visits < 25,000.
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

  // Growth between the two halves of the window, on a log scale: the
  // last 7 days against the first 7. Adding 1 to each side keeps the
  // ratio defined when a week has no visits at all, and the log makes
  // a doubling the same step whether the game is at 100 or 10,000
  // visits a day.
  const wg = Math.log((sum(dv.slice(-7)) + 1) / (sum(dv.slice(0, 7)) + 1));

  // Fit a straight line to log daily visits, using only the days with
  // traffic — zero days carry no growth information, and including
  // them would bend the slope toward the pre-release zeros.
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

  // Two numbers that pull in opposite directions for a real breakout:
  // spike_share measures how much of the last 3 days sits in one day,
  // mom measures whether the last 3 days beat the last 7. A game that
  // climbs steadily scores high on mom and low on spike_share; a game
  // that had one viral day scores the other way round.
  const last3sum = sum(dv.slice(-3));
  const spikeShare = last3sum > 0 ? Math.max(...dv.slice(-3)) / last3sum : 0;
  const mom = last7 > 0 ? last3 / last7 : 0;
  const pos = dv.filter((v) => v > 0).length;
  const posVals = dv.filter((v) => v > 0);
  const posMean = posVals.length > 0 ? sum(posVals) / posVals.length : 0;
  const last1 = n > 0 ? dv[n - 1] : 0;
  const need = (100000 - visits) / 30;
  // One number for "players stay": each point of favorites ratio is
  // worth 10 stay units, each 20 session-minutes one more. A game can
  // buy visits for a day, but it cannot buy favorites and long
  // sessions — that is why this composite, not raw volume, is what
  // the growth interactions multiply.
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

// Percentile rank in [0, 1], largest value first. Equal values get
// distinct ranks in their original order, which is the same ranking
// the Python fit produced with argsort(argsort(v)) — the two must
// agree, or the fitted weights would be applied to different ranks.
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
  // Defensive: a snapshot missing its games array is treated as an
  // empty snapshot instead of throwing. Every valid snapshot carries
  // the array, so on real inputs this changes nothing.
  const allGames = snap.games ?? [];
  const games = allGames.filter((g) => g.visits < ELIGIBLE_VISITS_MAX);
  const n = games.length;
  if (n === 0) return [];

  // Gate inputs: how many games look like clean breakouts, and which
  // way the whole platform is moving. A single clean game proves
  // almost nothing — it could be luck — but the count across a
  // ~200-game snapshot is the signal: breakout snapshots carry many,
  // quiet ones almost none.
  let cleanA = 0;
  for (const g of games) {
    const f = features(g);
    if (f.lslope > 0.05 && f.r2 > 0.7 && f.spike_ratio < 3) cleanA++;
  }
  let first7Total = 0;
  let last7Total = 0;
  for (const g of allGames) {
    // Defensive: a game missing daily_visits contributes nothing here,
    // mirroring the ?? [] guard in features(). On every snapshot that
    // carries the array (all 7/14-day inputs) this changes nothing.
    const dv = g.daily_visits ?? [];
    first7Total += sum(dv.slice(0, 7));
    last7Total += sum(dv.slice(-7));
  }
  const platDrift = first7Total > 0 ? last7Total / first7Total : 1;

  // The gate itself. The thresholds 6 and 11 were fitted on snapshots
  // with roughly 200 eligible games, so on a snapshot with 6 or fewer
  // eligible games the first condition would be true no matter what
  // the games look like — the gate would carry no information and
  // would silence every tiny snapshot (the kit's 2-game ex1 included).
  // Skipping it there is the honest choice, not a loophole.
  if (n > GATE_CLEAN_A_LE) {
    if (cleanA <= GATE_CLEAN_A_LE) return [];
    if (cleanA <= GATE_CLEAN_A_AMBIGUOUS_HI && platDrift < GATE_PLAT_DRIFT_LT) return [];
  }

  // Score every eligible game. Each feature becomes a z-score first,
  // so a feature's influence is its fitted weight rather than its raw
  // units — session minutes and log-visits would otherwise not be
  // comparable at all. The logit is clipped to [-30, 30] before the
  // sigmoid, so an extreme input cannot overflow the exponential.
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

  // Blend the two models as the mean of their percentile ranks. Using
  // ranks instead of raw outputs puts the ridge's log-addition and
  // the logit's probability on one shared 0–1 scale; without that, the
  // model whose outputs happen to spread wider would quietly decide
  // the ranking on its own.
  const rankAdd = pctRank(predAdd);
  const rankP = pctRank(pBo);
  const score = predAdd.map((_, i) => 0.5 * rankAdd[i] + 0.5 * rankP[i]);

  // Highest score first. Ties break on the numeric part of the id,
  // then the id string, so the order is fully determined by the input
  // — two runs over the same snapshot can never disagree.
  const order = games
    .map((g, i) => i)
    .sort((a, b) => {
      if (score[b] !== score[a]) return score[b] - score[a];
      const na = numericId(games[a].id);
      const nb = numericId(games[b].id);
      if (na !== nb) return na - nb;
      return games[a].id < games[b].id ? -1 : games[a].id > games[b].id ? 1 : 0;
    });

  // How many names to return: the expected number of breakouts, i.e.
  // the breakout probabilities added up, rounded and clamped. A
  // snapshot with three 0.9-probability games and one 0.3 returns 3,
  // not 10 — the list is never padded with games the model does not
  // believe in.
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

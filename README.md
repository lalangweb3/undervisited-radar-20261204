# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://img.shields.io/badge/made%20with-make.fun-8A2BE2)](https://make.fun)
[![Node.js](https://img.shields.io/badge/node-%3E%3D22-green)](https://nodejs.org)

An offline forecaster that looks at a snapshot of undervisited Roblox
games and ranks the ones most likely to break out — to reach 100,000
visits within 30 days of the snapshot. It reads one snapshot, scores
every eligible game, and prints a short ranked list. Nothing leaves the
machine: no network, no randomness, no dependencies beyond the Node.js
standard library, and the same input always produces the same output.

## What it answers

Given today's traffic picture for hundreds of small games, which few are
on a trajectory that actually ends at 100k visits? The program does not
rank by who is biggest today. A game with 20,000 visits and flat traffic
is a worse bet than a game with 3,000 visits that has been doubling every
few days and holding its players. The whole design is built around that
distinction: trajectory and staying power matter, current size does not.

Only games under 25,000 visits are eligible. Anything already bigger is
not "undervisited" any more, and ranking it would waste a slot that a
genuine breakout candidate needs.

## How it works

Four stages, in order:

1. **Feature extraction.** Each eligible game is turned into 26 numbers
   that describe its 14-day visit history, its engagement, and its age
   (see the feature groups below).
2. **Ensemble scoring.** Two fitted linear models read the same 26
   standardized features. One (ridge regression) predicts how many visits
   the game will add over the next 30 days, on a log scale. The other
   (logistic regression) estimates the probability that the game breaks
   out at all. Each game gets the average of its percentile rank under
   the two models, so a game must look good to both models to reach the
   top — a single model's quirk cannot carry it.
3. **No-breakout gate.** Before any ranking happens, the program counts
   how many games show a *clean* breakout shape (rising slope, tight
   fit, no spike) and checks whether the platform as a whole is drifting
   upward. If the snapshot carries no clean signal, the answer is an
   empty list — silence instead of a guess.
4. **Adaptive list length.** The number of games returned is the expected
   number of breakouts: the breakout probabilities of all eligible games
   added up, rounded, and clamped to between 1 and 10. A snapshot with
   one plausible breakout returns one name; a snapshot full of them
   returns up to ten. The list never pads itself with filler.

## The 26 features, grouped

The features are hand-crafted from each game's 14 daily visit counts
(oldest first, `0` for days before release), its totals, and its age.
They fall into eight groups:

**Recent volume (5).** `log_last3`, `log_last7`, `log_mean`,
`log_last1`, `log_pos_mean` — log-scaled averages of the last 1, 3, and
7 days, the whole window, and the mean over days with any traffic at
all. Logs keep a game with 10,000 daily visits from drowning out one
with 500; what matters is the order of magnitude and how it moves.

**Scale and headroom (3).** `log_visits` (total visits so far),
`log_need` (log of the visits still needed to reach 100k, spread over
30 days), and `ratio_last3_need` (recent daily pace divided by the daily
pace required). A game that already needs only a small daily gain to
cross the line is a much shorter bet than one that must grow tenfold.

**Growth shape (5).** `wg` (week-over-week log growth: last 7 days
against the first 7), `lslope` (slope of a log-linear fit over the days
with traffic), `r2` (how tightly that fit explains the history), `mom`
(last-3-day average over last-7-day average), and `slope_rel` (the
slope scaled by the share of days with traffic). Together these say
whether the game is growing, how fast, and how steadily.

**Spike detection (2).** `spike_share` (the biggest of the last 3 days
as a share of those 3 days) and `spike_ratio` (the biggest single day
against the median day). A one-day viral spike inflates every volume
number while saying nothing about tomorrow; these two features let the
models discount it.

**Engagement and retention (3).** `favr` (favorites divided by visits),
`sess` (average session length in minutes), and `stay` (a composite of
the two). Traffic that does not stick is not a breakout: games people
favorite and stay in are the ones whose growth compounds.

**Age (4).** `log_days` (log days since release), `young` (1 if released
within 3 days, 0.5 within a week, else 0), `young_x_posmean`, and
`young_x_sess`. Young games behave differently — a 2-day-old game with
strong early numbers means something else than the same numbers from a
60-day-old game — so age enters both on its own and multiplied into the
volume and session features.

**Interactions (3).** `lslope_x_stay`, `wg_x_stay`, and `lslope_x_r2`.
Growth alone is cheap; growth *combined* with retention, and growth
*combined* with a tight fit, is the actual breakout signature. These
products let the linear models express exactly that "and".

**Coverage (1).** `pos` — the number of days with any visits at all.
It separates a game that has been alive for two weeks from one that
woke up yesterday, even when their recent averages look alike.

Both models standardize every feature with the same fitted means and
standard deviations, then apply their fitted weights (27 weights each:
an intercept plus one per feature). The full fitted numbers live in
`main.ts` next to the code that uses them, and in `model.json` at the
project root.

## The no-breakout gate

A game counts as a *clean* breakout candidate when its log-slope is
clearly positive (above 0.05), its log-linear fit is tight (R² above
0.7), and it is not a spike (peak-to-median ratio below 3). The gate
counts these clean games across the snapshot and also measures
platform drift — total visits in the last 7 days divided by the first
7 days, over all games in the snapshot.

The answer is `[]` when the clean count is 6 or fewer, or when it is
11 or fewer while the platform is not drifting up (drift below 1.075).
The reasoning is deliberately conservative: ranking games in a snapshot
with no real breakout shape in it would only manufacture false
positives. Two edge rules keep the gate honest on small inputs: with
6 or fewer eligible games the gate is skipped entirely, because the
thresholds were calibrated on snapshots with roughly 200 eligible games
and would otherwise silence every tiny snapshot by construction; and a
snapshot with no eligible games at all returns `[]` immediately.

## Input and output

**Input** — a snapshot JSON object:

```json
{
  "snapshot_date": "2026-12-01",
  "games": [
    {
      "id": "g123",
      "name": "Example Game",
      "creator": "someone",
      "visits": 4200,
      "favorites": 310,
      "avg_session_min": 14.5,
      "days_since_release": 9,
      "daily_visits": [0, 0, 12, 30, 55, 80, 120, 150, 210, 260, 340, 410, 520, 640]
    }
  ]
}
```

`daily_visits` holds 14 integers, oldest first, with `0` for days
before release. Shorter arrays are tolerated (missing oldest days are
treated as zero); the usual 7- and 14-day snapshots are unaffected.

**Output** — a JSON object with a single key:

```json
{"ranked": ["g123", "g87"]}
```

At most 10 eligible game ids, most confident first. An empty list is a
valid, meaningful answer: it means the gate found no breakout signal.

## Running it

```bash
# One case: input path + output path
node main.ts <inputPath> <outputPath>

# One case, ranking printed to stdout
node main.ts <inputPath>

# Batch mode (the harness default): scans $MAKEFUN_INPUT_DIR
# (or /input) for *.in files and writes $MAKEFUN_OUTPUT_DIR
# (or /output)/<id>.out for each
node main.ts
```

Node 22 or newer, standard library only. A case of a few hundred games
finishes in well under two seconds.

## Development score

Scored locally with the kit's grader on its 13 public dev cases
(ex1 plus p01–p12). Total: **92 / 100**.

| Case | Score | Case | Score | Case | Score |
| ---- | ----- | ---- | ----- | ---- | ----- |
| ex1  | 1.00  | p05  | 0.60  | p10  | 1.00  |
| p01  | 0.15  | p06  | 0.65  | p11  | 1.00  |
| p02  | 0.49  | p07  | 0.71  | p12  | 1.00  |
| p03  | 0.64  | p08  | 0.93  |      |       |
| p04  | 0.58  | p09  | 0.84  |      |       |

Twelve of the thirteen cases pass outright; only p01 fails. The model
was fitted on all 12 practice cases, and its leave-one-case-out check
came out at 88/96 with 11 of 12 cases passing — the ranking holds up
when a whole case is held out, so the score is not an artifact of
fitting to the cases it is measured on.

## Design insights

Three observations shaped the design more than any single feature:

- **Naive projection fails.** Extrapolating the last few days forward
  — "it grew 20% yesterday, so it will grow 20% tomorrow" — is the
  obvious first model, and it loses to almost any model that looks at
  the shape of the whole window. Recent days are noisy; a slope fitted
  over two weeks of positive days, weighted by how well it fits, is
  worth far more than yesterday's number.
- **Sustained growth beats a one-day spike.** The hardest negatives in
  the practice cases are games that exploded for a day and then went
  quiet. They look like breakouts on every volume feature. The spike
  features plus the R² term exist specifically to catch them: a genuine
  breakout climbs day after day, a spike does not, and the models learn
  to tell the two apart instead of rewarding both.
- **The gate separates cleanly.** The clean-candidate count divides
  breakout snapshots from quiet ones with room to spare — there is a
  visible gap between the two groups, not a knife edge. That is why the
  gate can afford to be strict: returning nothing on a quiet snapshot
  costs little, while ranking noise costs a whole case.

## Competition

Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
— $500, forecasting. Entries close 7 December 2026 at 03:00 WIB
(6 December 2026, 20:00 UTC).

## License

MIT — see [LICENSE](LICENSE).

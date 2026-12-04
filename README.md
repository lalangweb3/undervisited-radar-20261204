# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://img.shields.io/badge/made%20with-make.fun-8A2BE2)](https://make.fun)
[![Node.js](https://img.shields.io/badge/node-%3E%3D22-green)](https://nodejs.org)

A small offline forecaster for Roblox. Hand it a snapshot of games that
almost nobody visits yet, and it hands back the few most likely to cross
100,000 visits within the next 30 days — ordered by confidence, with no
padding and no guessing on quiet days.

## The question it answers

Most small Roblox games stay small. A handful do not, and the ones that
take off rarely look like the biggest games in the snapshot on the day
you look. A game sitting at 20,000 visits with flat traffic is usually a
worse bet than a game at 3,000 visits whose daily numbers have been
climbing for a week and whose players actually stay and favorite it.
This program is built to tell those two apart.

So the ranking is never "who is biggest now". It is "whose trajectory,
if it holds, lands at 100k within a month — and whose players stick
around long enough for the trajectory to hold".

## What goes in, what comes out

**In:** one JSON snapshot.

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

Each game carries its totals (`visits`, `favorites`, `avg_session_min`,
`days_since_release`) and a 14-day visit history, oldest first, with `0`
for days before the game was released. A shorter history is tolerated —
missing early days count as zero — but the usual inputs are 7- or
14-day windows.

**Out:** one JSON object with a single key.

```json
{"ranked": ["g123", "g87"]}
```

At most ten game ids, most confident first. Only games under 25,000
visits can appear: anything bigger has already left "undervisited"
behind, and ranking it would steal a slot from a genuine candidate.
An empty list is a real answer, not an error — it means the snapshot
carried no breakout signal worth naming (see the gate below).

## How the ranking is built

Five steps, always in this order:

1. **Filter.** Drop every game at or above 25,000 visits. If none
   remain, the answer is `[]`.
2. **Describe.** Turn each surviving game into 26 numbers — its recent
   volume, its growth shape, its engagement, its age — from the 14-day
   history and the totals. The full list is in the next section.
3. **Score twice.** Two fitted linear models read the same 26
   standardized features. A ridge regression predicts how many visits
   the game adds over the next 30 days (on a log scale); a logistic
   regression estimates the probability it breaks out at all. A game
   gets the average of its percentile rank under each model, so it has
   to impress both to reach the top. Percentiles, not raw outputs, put
   the two models on the same 0–1 scale — otherwise the model with the
   wider output range would quietly decide everything.
4. **Check the room.** Before any name is returned, the program asks
   whether this snapshot even contains a breakout shape (the gate).
   If not, it answers `[]` instead of ranking noise.
5. **Decide how many names.** The list length is the expected number
   of breakouts — the breakout probabilities of all eligible games
   added together, rounded, clamped to 1–10 and to the eligible count.
   One plausible breakout means a one-name list; a snapshot full of
   them returns up to ten. Nothing is ever added just to fill the list.

Everything is deterministic: Node 22, standard library only, no
network, no randomness. The same snapshot always produces the same
list. A snapshot of a few hundred games finishes in well under two
seconds.

## The 26 features, in eight families

The features are hand-built, not learned end to end. Each family
captures one idea about what a breakout looks like:

| Family | Features | What it captures |
| --- | --- | --- |
| Recent volume (5) | `log_last1`, `log_last3`, `log_last7`, `log_mean`, `log_pos_mean` | How much traffic the game gets now — yesterday, the last 3 and 7 days, the whole window, and the average over days with any traffic. Log-scaled, so a 10,000-visit day does not drown out a 500-visit day; what matters is the order of magnitude and how it moves. |
| Scale and headroom (3) | `log_visits`, `log_need`, `ratio_last3_need` | How far the game still is from 100k. `log_need` is the log of the visits still missing, spread over 30 days; `ratio_last3_need` divides the recent daily pace by the daily pace the game actually needs. A game that only needs a small daily gain is a far shorter bet than one that must grow tenfold. |
| Growth shape (5) | `wg`, `lslope`, `r2`, `mom`, `slope_rel` | Whether the game is growing, how fast, and how steadily. `wg` is week-over-week log growth (last 7 days vs first 7); `lslope` is the slope of a log-linear fit over days with traffic; `r2` says how well that fit explains the history; `mom` compares the last 3 days to the last 7; `slope_rel` scales the slope by the share of days with traffic. |
| Spike detection (2) | `spike_share`, `spike_ratio` | Whether the recent numbers are one lucky day. `spike_share` is the biggest of the last 3 days as a share of those 3 days; `spike_ratio` is the biggest single day against the median day. A viral day inflates every volume feature while saying nothing about tomorrow — these two let the models discount it. |
| Engagement (3) | `favr`, `sess`, `stay` | Whether players stick. `favr` is favorites over visits, `sess` is average session length in minutes, and `stay` blends the two (each point of favorites ratio is worth 10 stay units, each 20 session-minutes one more). Traffic that does not stick cannot compound into a breakout. |
| Age (4) | `log_days`, `young`, `young_x_posmean`, `young_x_sess` | How old the game is, and what its numbers mean at that age. `young` is 1 for games up to 3 days old, 0.5 up to a week, else 0. A 2-day-old game with strong early numbers means something different from the same numbers on a 60-day-old game, so age enters on its own and multiplied into the volume and session features. |
| Interactions (3) | `lslope_x_stay`, `wg_x_stay`, `lslope_x_r2` | Growth *and* something else. Growth alone is cheap; growth combined with retention, and growth combined with a tight fit, is the actual breakout signature. Multiplying the terms lets the linear models express exactly that "and". |
| Coverage (1) | `pos` | How many days had any visits at all. It separates a game alive for two weeks from one that woke up yesterday, even when their recent averages look alike. |

Both models standardize every feature with the same fitted means and
standard deviations, then apply their fitted weights — 27 per model
(an intercept plus one per feature). The numbers live in `main.ts`
next to the code that uses them, and in `model.json` at the project
root, so the whole model can be inspected or re-implemented without
running the program.

## When it says nothing: the no-breakout gate

A game counts as a *clean* breakout candidate when three things are
true at once: its log-slope is clearly positive (above 0.05), its
log-linear fit is tight (R² above 0.7), and it is not a spike
(peak-to-median ratio below 3). The gate counts those clean games
across the snapshot, and also measures platform drift — total visits
in the last 7 days divided by the first 7 days, over all games in
the snapshot.

The answer is `[]` when the clean count is 6 or fewer, or when it is
11 or fewer while the platform is not drifting up (drift below 1.075).
The reasoning is deliberately conservative: ranking games in a
snapshot with no real breakout shape in it would only manufacture
false positives, and saying nothing costs far less than a wrong list.

Two edge rules keep the gate honest on small inputs. With 6 or fewer
eligible games the gate is skipped entirely — the thresholds were
calibrated on snapshots with roughly 200 eligible games, and on a
tiny snapshot the "6 or fewer" condition would be true by
construction, silencing every answer. And a snapshot with no eligible
games at all returns `[]` immediately.

## How to run it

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

Node 22 or newer, standard library only, nothing to install.

## Development score

Scored with the kit's grader on its 13 public dev cases
(ex1 plus p01–p12). Total: **92 / 100** — 12 of the 13 cases pass
outright; only p01 fails.

| Case | Points | Case | Points | Case | Points |
| ---- | ------ | ---- | ------ | ---- | ------ |
| ex1  | 4 / 4  | p05  | 8 / 8  | p10  | 8 / 8  |
| p01  | 0 / 8  | p06  | 8 / 8  | p11  | 8 / 8  |
| p02  | 8 / 8  | p07  | 8 / 8  | p12  | 8 / 8  |
| p03  | 8 / 8  | p08  | 8 / 8  |      |        |
| p04  | 8 / 8  | p09  | 8 / 8  |      |        |

The model was fitted on all 12 practice cases, and a
leave-one-case-out check came out at 88/96 with 11 of 12 cases
passing — the ranking holds up when a whole case is held out, so the
score is not an artifact of fitting to the cases it is measured on.

## Three ideas that shaped the design

- **Yesterday's growth rate is a trap.** Extrapolating the last few
  days forward — "it grew 20% yesterday, so it will grow 20%
  tomorrow" — is the obvious first model, and it loses to almost any
  model that reads the shape of the whole window. Recent days are
  noisy; a slope fitted over two weeks of positive days, weighted by
  how well it fits, is worth far more than yesterday's number.
- **A spike is not a breakout.** The hardest negatives in the
  practice cases are games that exploded for a day and then went
  quiet. They look like breakouts on every volume feature. The spike
  features plus the R² term exist specifically to catch them: a
  genuine breakout climbs day after day, a spike does not, and the
  models learn to tell the two apart instead of rewarding both.
- **Silence is a feature.** The clean-candidate count divides
  breakout snapshots from quiet ones with room to spare — there is a
  visible gap between the two groups, not a knife edge. That is why
  the gate can afford to be strict: returning nothing on a quiet
  snapshot costs little, while ranking noise costs a whole case.

## Competition

Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
— $500 in prizes, forecasting. Entries close 7 December 2026 at
03:00 WIB (6 December 2026, 20:00 UTC).

## License

MIT — see [LICENSE](LICENSE).

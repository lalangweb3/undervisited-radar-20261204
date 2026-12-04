# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://img.shields.io/badge/made%20with-make.fun-8A2BE2)](https://make.fun)
[![Node.js](https://img.shields.io/badge/node-%3E%3D22-green)](https://nodejs.org)

Offline forecaster that ranks undervisited Roblox games by their chance of
breaking out (reaching 100k visits within 30 days).

## How it works

1. **27 trajectory features** per eligible game (`visits < 25,000`): recent
   volume (log last-1/3/7-day and mean visits), log-linear growth slope and
   R² over positive days, week-over-week growth, momentum, favorites ratio,
   session length, spike share/ratio, young-game interactions, and the
   headroom left to 100k visits.
2. **Ensemble**: a ridge regression predicts log 30-day visit addition and
   a logistic regression predicts breakout probability. Each game's final
   score is the mean of its percentile ranks under the two models.
3. **No-breakout gate**: returns `[]` when the snapshot shows no clean
   breakout signal (few games with positive slope, high R², and no spike —
   or a flat platform drift), so the forecaster stays silent instead of
   guessing.
4. **Adaptive list length**: the number of ranked games is the expected
   number of breakouts (sum of breakout probabilities), clamped to 1–10.

The model was fitted on the 12 practice cases (leave-one-case-out:
88/96 points, 11/12 cases passing). Everything runs offline, with the
Node.js standard library only — no network, no randomness, deterministic,
under 2 seconds per case.

## Usage

```bash
# Single case
node main.ts <inputPath> <outputPath>

# Batch mode (harness default): scans $MAKEFUN_INPUT_DIR (or /input)
# for *.in and writes $MAKEFUN_OUTPUT_DIR (or /output)/<id>.out
node main.ts
```

Input is a snapshot JSON (`{"snapshot_date": "...", "games": [...]}`) with
per-game `id`, `visits`, `favorites`, `avg_session_min`,
`days_since_release`, and `daily_visits` (14 integers, oldest first; `0`
for days before release). Output is `{"ranked": ["g123", ...]}` — at most
10 eligible game ids, most confident first; `[]` is a valid answer.

## Bounty

Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500, forecasting).

## License

MIT — see [LICENSE](LICENSE).

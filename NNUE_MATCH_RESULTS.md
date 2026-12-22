# Horizon NNUE Match Results (NNUE 2.0)

Date: December 21, 2026. Branch `freebuff/05bf43e05a2bf3d2b46bc13d` (base
`f81ed3a`). One standard error is `100 * sqrt(p * (1 - p) / n)` percentage
points.

## December 22, 2026 update — harness fixes and small checks

The harness now has 50 distinct opening positions (100 opening-colour pairs),
imports them from `scripts/openings.mjs`, defaults to one unsharded run, clears
the table at each side's first move, and throws on illegal/void games instead
of silently continuing. `scripts/match-summary.mjs` aggregates shards with
pair-aware intervals.

- Classical/classical A/B (post-sacrifice-fix build vs `c3d006a`): 100 games
  at 100 ms, **47.0%** (27-40-33), paired Hoeffding 95% [27.8, 66.2]; 100 games
  at fixed depth 3, **47.0%** (28-38-34), paired normal 95% [40.3, 53.7].
  No strength gain is shown.
- Final small checks: 12 games at 100 ms **45.8%** (3-5-4), 2 games at 250 ms
  **50.0%** (0-2-0), 2 games at 1000 ms **50.0%** (0-2-0), and 4 games against
  Stockfish 19 at 100 ms **12.5%** (0-1-3). These are too small to interpret.
- Bundled NNUE (blend 0.5) vs classical: 3/4 at fixed depth 3 and 1/2 at
  100 ms; pure bundled NNUE: 0/2 at 100 ms. Too small to interpret.
- Pilot models (Horizon depth-3 labels, see `NNUE_TRAINING_REPORT.md`): b1 mix
  and b6 mix each 0/4 at depth 3 and 0/2 at 100 ms vs classical. Rejected.

Classical stays the default; NNUE stays optional. All historical match tables
below remain as recorded, with the caveat that their earlier opening lists
were shorter.

## 1. Match setup

- Harness: `scripts/nnue-match.mjs` + `scripts/nnue-engine-server.mjs`. Each
  side runs in its own engine process with its own transposition table and
  evaluation caches, like two separate engines.
- Openings: paired openings with both colours. The historical December 21 harness had 48
  openings (96 distinct opening-colour pairs). A 48-game match with `SHARDS=2`
  uses openings 0-23 (shard 0: games 0-23, openings 0-11; shard 1: games 24-47,
  openings 12-23), so every 48-game match below marked "distinct" has 48
  different opening-colour pairs. A 96-game match (`GAMES=96 SHARDS=2`) uses
  all 48 openings once per colour with no repeated pair. (An earlier version
  had only 24 openings, so 96 games repeated pairs; that is fixed.)
- Older matches (the baseline and the fixed-depth-7 match) used a 12-opening
  list where shard 1 repeated shard 0's 24 pairs. Those rows say "duplicated".
  Their standard error is optimistic: the effective sample is 24 pairs.
- Controls: `TIME_MS=100` (100 ms per move, no depth cap, normal iterative
  deepening) or fixed depth (`DEPTH=6` or `7`, `TIME_MS=1000000`). Maximum game
  length 140 plies; games that are not finished by then are scored as draws
  ("move cap").
- Candidate model names:
  - **old bundled**: `horizon-nnue-v3-distill-h128` (version 1, hidden 128,
    1 bucket, HCE-distilled labels), the model in `f81ed3a`.
  - **static b6-h32 (pure)**: `horizon-nnue-v4-static-b6-h32`, version 2, 6 king
    buckets, hidden 32, Stockfish 19 static labels. This is now the bundled
    model, with metadata default `blend: 0.5`.
  - **new blend 0.5**: the same model evaluated as
    `0.5 * classical + 0.5 * NNUE`.
  - **residual b6-h32**: network trained on `Stockfish static - classical`,
    evaluated as `classical + 0.75 * residual`.
  - **classical**: the hand-crafted evaluation (engine default).

## 2. Results

| # | Candidate | Opponent | Control | Games | Score | ±1 SE | W-D-L | Candidate depth / nodes / NPS | Opponent depth / nodes / NPS | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | old bundled NNUE | classical | 100 ms | 48 | 13/48 = **27.1%** | ±6.4% | 2-22-24 | 10.72 / 51,002 / - | 11.74 / 118,170 / - | Baseline from `NNUE_AUDIT.md` (f81ed3a runtime, previous round). 12-opening list. |
| 2 | depth-8 labels b6-h48 | classical | fixed depth 6 | 12 | 5/12 = 41.7% | ±14.2% | 2-6-4 | 6 / - / - | 6 / - / - | Exploratory trial; small sample. |
| 3 | static b6-h32 (pure) | classical | fixed depth 7 | 48 | 10/48 = **20.8%** | ±5.9%* | 2-16-30 | 7 / 53,759 / 511k | 7 / 251,982 / 1,030k | *Duplicated opening pairs (24 distinct); with 24 pairs the effective SE is about ±8.3%. Candidate searched far fewer nodes at equal depth, mostly from eval-driven pruning. |
| 4 | residual b6-h32 (0.75) | classical | fixed depth 6 | 48 | 19/48 = **39.6%** | ±7.1% | 8-22-18 | 6 / 19,347 / 535k | 6 / 16,510 / 710k | Distinct 48 pairs (shard 0: 9.5/24, shard 1: 9.5/24). |
| 5 | new blend 0.5 | classical | fixed depth 6 | 48 | 27.5/48 = **57.3%** | ±7.1% | 14-27-7 | 6 / 12.8k / 558k | 6 / 14.7k / 565k | Distinct 48 pairs. Better than classical at equal depth. |
| 6 | new blend 0.5 | classical | 100 ms | 48 | 20.5/48 = **42.7%** | ±7.1% | 4-33-11 | 9.8 / 51.7k / 530k | 11.5 / 95.0k / 977k | Distinct 48 pairs. Slower eval costs ~1.7 plies. |
| 7 | static b6-h32 (pure) | old bundled NNUE | fixed depth 6 | 48 | 15.5/48 = **32.3%** | ±6.8% | 4-23-21 | 6 / 11.5k / 478k | 6 / 15.3k / 404k | Distinct 48 pairs. Old bundled model plays better than the new pure model at equal depth. |
| 8 | new blend 0.5 | old bundled NNUE | 100 ms | 48 | 34.5/48 = **71.9%** | ±6.5% | 22-25-1 | 9.6 / 52.1k / 534k | 8.9 / 38.6k / 395k | Distinct 48 pairs. New NNUE configuration beats old bundled NNUE clearly. |

Match logs and JSON: `.anchors/nnue2/logs/match-*.log` and
`.anchors/nnue2/matches/*.json`.

## 3. What the matches say

1. **Pure static-label NNUE is more accurate on paper but not stronger in
   play.** It has much better RMSE against Stockfish static evaluation on the
   disjoint holdout (205.8 vs 222.0 for the old bundled model, 215.1 for
   classical; see NNUE_TRAINING_REPORT.md), and it is faster than the old
   bundled model, but at equal depth it scored only 20.8% against classical
   (duplicated-opening match) and 32.3% against the old bundled NNUE. A likely
   reason: its improvement is concentrated in large-advantage positions, while
   it is slightly worse than classical in quiet positions (quiet RMSE 120.8 vs
   117.2, MAE 86.1 vs 76.1) and gives up classical's explicit mobility,
   pawn-structure and king-safety terms.
2. **Blending with classical (w = 0.5) is much better.** It is more accurate
   than both components on the disjoint holdout (RMSE 199.6; quiet RMSE 110.0,
   MAE 73.5) and it beat classical 57.3% ±7.1% at fixed depth 6. The gain is
   real at equal depth but modest.
3. **At 100 ms the blend loses to classical (42.7% ±7.1%).** With both
   evaluations on a cache miss, the blend runs at about 0.54x the classical
   nodes per second and reaches about 9.8 plies instead of 11.5. The depth loss
   costs more than the evaluation gain. Classical stays the default.
4. **The new NNUE configuration is a clear improvement over the old bundled
   NNUE.** New blend 0.5 vs old bundled at 100 ms: 71.9% ±6.5% (22-25-1).
   The bundled model is now `horizon-nnue-v4-static-b6-h32` and its metadata
   default blend is 0.5, so enabling NNUE gives this configuration. Pure
   neural evaluation is still available with `setNnueBlend(1)`.
5. **Residual models did not help.** They improved static RMSE and quiet-band
   error, but 1-ply move-choice regret was worse than classical/blends
   (NNUE_TRAINING_REPORT.md section 4) and the fixed-depth-6 match was below
   50%.
6. **Sample sizes are small.** Every 48-game score has about ±7% standard
   error. Scores of 57% and 43% are each about one standard error from 50%.
   The 71.9% result is about 3.4 standard errors above 50% and is decisive
   for the old-vs-new NNUE comparison. A 96+ game 100 ms match between the new
   blend and classical would be needed to settle the small remaining
   difference at real time controls (the harness now has 48 openings, so 96
games give 96 distinct opening-colour pairs).
7. **The accuracy holdout had overlap with training; the match results are
   unaffected.** An audit found 2,203 of 16,456 holdout FENs (13.4%) also
   appeared in the training files. The accuracy tables were re-run on the
   disjoint subset (14,253 positions, 178 games); conclusions do not change.
   Match results use separate engine processes and labels play no role in
   them.

# Horizon NNUE Match Results (NNUE 2.0)

Date: December 21, 2026. Branch `freebuff/05bf43e05a2bf3d2b46bc13d` (base
`f81ed3a`). One standard error is `100 * sqrt(p * (1 - p) / n)` percentage
points.

## 1. Match setup

- Harness: `scripts/nnue-match.mjs` + `scripts/nnue-engine-server.mjs`. Each
  side runs in its own engine process with its own transposition table and
  evaluation caches, like two separate engines.
- Openings: paired openings with both colours. The new harness has 24 openings
  (48 distinct opening-colour pairs); shard 0 plays games 0-23 (openings 0-11)
  and shard 1 plays games 24-47 (openings 12-23). Every 48-game match below
  marked "distinct" therefore has 48 different opening-colour pairs.
- Older matches (the baseline and the fixed-depth-7 match) used a 12-opening
  list where shard 1 repeated shard 0's 24 pairs. Those rows say "duplicated".
  Their standard error is optimistic: the effective sample is 24 pairs.
- Controls: `TIME_MS=100` (100 ms per move, no depth cap, normal iterative
  deepening) or fixed depth (`DEPTH=6` or `7`, `TIME_MS=1000000`). Maximum game
  length 140 plies; games that are not finished by then are scored as draws
  ("move cap").
- Candidate model names:
  - **old bundled**: `hs-nnue-v3-distill-h128` (version 1, hidden 128,
    1 bucket, HCE-distilled labels), the model in `f81ed3a`.
  - **static b6-h32 (pure)**: `hs-nnue-v4-static-b6-h32`, version 2, 6 king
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
| 3 | static b6-h32 (pure) | classical | fixed depth 7 | 48 | 10/48 = **20.8%** | ±6.6%* | 2-16-30 | 7 / 39k avg / ~0.5x | 7 / 190k avg / ~1.0x | *Duplicated opening pairs (24 distinct); true SE about ±10%. Candidate searched far fewer nodes at equal depth, mostly from eval-driven pruning. |
| 4 | residual b6-h32 (0.75) | classical | fixed depth 6 | 48 | 19/48 = **39.6%** | ±7.1% | 8-22-18 | 6 / 13.4k / ~500k | 6 / 15.1k / ~570k | Distinct 48 pairs (shard 0: 9.5/24, shard 1: 9.5/24). |
| 5 | new blend 0.5 | classical | fixed depth 6 | 48 | 27.5/48 = **57.3%** | ±7.1% | 14-27-7 | 6 / 12.8k / 558k | 6 / 14.7k / 565k | Distinct 48 pairs. Better than classical at equal depth. |
| 6 | new blend 0.5 | classical | 100 ms | 48 | 20.5/48 = **42.7%** | ±7.1% | 4-33-11 | 9.8 / 51.7k / 530k | 11.5 / 95.0k / 977k | Distinct 48 pairs. Slower eval costs ~1.7 plies. |
| 7 | static b6-h32 (pure) | old bundled NNUE | fixed depth 6 | 48 | 15.5/48 = **32.3%** | ±6.8% | 4-23-21 | 6 / 11.5k / 478k | 6 / 15.3k / 404k | Distinct 48 pairs. Old bundled model plays better than the new pure model at equal depth. |
| 8 | new blend 0.5 | old bundled NNUE | 100 ms | 48 | 34.5/48 = **71.9%** | ±6.5% | 22-25-1 | 9.6 / 52.1k / 534k | 8.9 / 38.6k / 395k | Distinct 48 pairs. New NNUE configuration beats old bundled NNUE clearly. |

Match logs and JSON: `.anchors/nnue2/logs/match-*.log` and
`.anchors/nnue2/matches/*.json`.

## 3. What the matches say

1. **Pure static-label NNUE is more accurate on paper but not stronger in
   play.** It has much better RMSE against Stockfish static evaluation
   (200.6 vs 220.5 for the old bundled model, 214.3 for classical), and it is
   faster than the old bundled model, but at equal depth it scored only 20.8%
   against classical (duplicated-opening match) and 32.3% against the old
   bundled NNUE. A likely reason: its improvement is concentrated in
   large-advantage positions, while it is slightly worse than classical in
   quiet positions (quiet RMSE 118.3 vs 117.7, MAE 83.9 vs 75.7) and gives up
   classical's explicit mobility, pawn-structure and king-safety terms.
2. **Blending with classical (w = 0.5) is much better.** It is more accurate
   than both components on the holdout (RMSE 196.9) and it beat classical
   57.3% ±7.1% at fixed depth 6. The gain is real at equal depth but modest.
3. **At 100 ms the blend loses to classical (42.7% ±7.1%).** With both
   evaluations on a cache miss, the blend runs at about 0.54x the classical
   nodes per second and reaches about 9.8 plies instead of 11.5. The depth loss
   costs more than the evaluation gain. Classical stays the default.
4. **The new NNUE configuration is a clear improvement over the old bundled
   NNUE.** New blend 0.5 vs old bundled at 100 ms: 71.9% ±6.5% (22-25-1).
   The bundled model is now `hs-nnue-v4-static-b6-h32` and its metadata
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
   difference at real time controls.

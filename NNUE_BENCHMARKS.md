# Horizon NNUE Benchmarks (NNUE 2.0)

Date: December 21, 2026. Branch `freebuff/05bf43e05a2bf3d2b46bc13d` (base
`f81ed3a`). The VM is shared, so absolute numbers move by 5-25% between runs;
use the relative figures and the microbenchmarks. All benchmarks use
`fresh: true` (empty transposition table at each search).

## December 22, 2026 update — accumulator fusion and lazy cache

The current tree replaces per-ply accumulator copying with fused
`nnueMoveAcc` updates plus frame-reference swapping; the NNUE cache is now
allocated lazily. Isolated fixed-depth-6 runs used identical search code and
model weights, only swapping the pre-fusion and fused accumulator paths:

- First paired run (7 rounds, 6 positions, 65,594 nodes): same moves/PVs,
  calls 35,688, fail-highs 28,029; median **363.4 -> 250.4 ms (1.45x)**.
- Final-tree paired rerun (same workload): same nodes/moves/PVs/calls;
  median **260.5 -> 235.4 ms (1.11x)**.
- `bun scripts/nnue-speed.mjs --depth 6 --rounds 5` with final code:
  classical 766.8 ms / 169,490 nodes / 221k NPS; pure bundled NNUE 1,274.2
  ms / 284,685 nodes / 223k NPS. Node counts differ, so the NPS ratio is only
  approximate. Microbench (20,000 make/unmake): 4.8 ms classical vs 10.7 ms
  with NNUE active; cached evaluate 0.6 vs 0.8 ms.

The VM is shared and varies by 5-25%, as the original note says. The reliable
claim is the paired direction with identical search output (1.11x-1.45x), not
an exact universal speed factor. The historical NNUE 2.0 tables below remain
the earlier benchmark record.

## 1. Search speed at fixed depth 8

Four positions (opening, early middlegame, rook endgame, Kiwipete), 3 paired
rounds, `fresh: true`, totals over 12 searches. "Old runtime" is the engine
code from commit `f81ed3a` (extracted to the ignored folder
`.anchors/nnue2/oldrt/`); "new runtime" is the current code. Both runtimes use
the same search parameters. Models:

- old bundled: `horizon-nnue-v3-distill-h128`, version 1, hidden 128, 1 bucket
  (98,432 int8 weights, 131,244 base64 bytes).
- new bundled: `horizon-nnue-v4-static-b6-h32`, version 2, hidden 32, 6 buckets
  (147,488 int8 weights, 196,652 base64 bytes).

Canonical run with the committed `scripts/nnue-speed.mjs` (same command:
`bun scripts/nnue-speed.mjs --depth 8 --rounds 3 --specs
"classical=classical,old-bundled=.anchors/nnue2/model-old-bundled.ts,new-bundled=.anchors/nnue2/model-static-b6-h32.ts"`),
new runtime:

| Runtime | Evaluator | Time | Nodes | NPS | NPS / classical |
| --- | --- | --- | --- | --- | --- |
| new | classical | 1301 ms | 1,619,817 | 1,245k | 1.00 |
| new | old bundled h128 | 3222 ms | 1,637,640 | 508k | 0.41 |
| new | new bundled b6-h32 | 2150 ms | 1,739,691 | 809k | 0.65 |

The relative ratios match Run A (0.41-0.44x and 0.64-0.65x). Run A (new
runtime measured first, then old runtime):

| Runtime | Evaluator | Time | Nodes | NPS | NPS / classical |
| --- | --- | --- | --- | --- | --- |
| new | classical | 1464 ms | 1,619,817 | 1,106k | 1.00 |
| new | old bundled h128 | 3382 ms | 1,637,640 | 484k | 0.44 |
| new | new bundled b6-h32 | 2466 ms | 1,739,691 | 705k | 0.64 |
| old | classical | 1343 ms | 1,619,817 | 1,206k | 1.00 |
| old | old bundled h128 | 3135 ms | 1,637,640 | 522k | 0.43 |
| old | new bundled b6-h32 | 2165 ms | 1,739,691 | 804k | 0.67 |

Run B (old runtime measured first, then new runtime):

| Runtime | Evaluator | Time | Nodes | NPS | NPS / classical |
| --- | --- | --- | --- | --- | --- |
| old | classical | 1616 ms | 1,619,817 | 1,002k | 1.00 |
| old | old bundled h128 | 3743 ms | 1,613,572 | 431k | 0.43 |
| old | new bundled b6-h32 | 2221 ms | 1,739,691 | 783k | 0.78 |
| new | classical | 1785 ms | 1,619,817 | 907k | 1.00 |
| new | old bundled h128 | 3739 ms | 1,637,640 | 438k | 0.48 |
| new | new bundled b6-h32 | 2159 ms | 1,739,691 | 806k | 0.89 |

Notes and limits:

- Node counts are identical between runtimes for the classical and old-bundled
  configurations, so the search trees are unchanged by the runtime rewrite.
  (The one exception is old-runtime old-bundled in run B, which reported
  1,613,572 nodes; old runtime module state can differ between spec switches.)
- **The new bundled model is faster than the old bundled model at the same
  runtime**: about 0.64-0.67x classical NPS vs 0.43x in the clean run A (and
  in the validation run below), roughly 1.4-1.5x faster per node. In run B
  the relative NPS is noisy (classical dropped more than NNUE).
- **The runtime rewrite alone did not show a speed advantage over the old
  runtime in this paired test.** Old and new runtime NPS at the same weights
  overlap within VM noise (old bundled: 431-522k old vs 438-484k new; new
  model: 783-804k old vs 705-806k new). The NNUE cache and smaller undo slots
  are real (microbench below), but search time is dominated by accumulator
  updates in `makeMove`/`unmakeMove`.
- Earlier in this task (separate run, 2 rounds, quiet VM) depth-8 NPS was:
  classical 1,315k, b6-h32 860k (0.65x), residual b6-h32 800k, weighted b6-h32
  787k. In the validation script (depth 9, 2 positions, 2 rounds each):
  classical 649-675k NPS vs pure bundled NNUE 552-595k NPS (0.85-0.88x; that
  includes the first-search warmup and few positions).

## 2. Microbenchmarks (20000 iterations, same process)

| Runtime | Evaluator | make+unmake pair | evaluate (same position repeated) |
| --- | --- | --- | --- |
| new | classical | 3.4 ms | 0.2 ms (classical cache) |
| new | old bundled h128 | 21.3 ms | 0.2 ms |
| new | new bundled b6-h32 | 8.5 ms | 0.2 ms |
| old | classical | 4.1 ms | 0.4 ms |
| old | old bundled h128 | 18.4 ms | 5.5 ms |
| old | new bundled b6-h32 | 8.3 ms | 1.5 ms |

Canonical microbenchmark from `scripts/nnue-speed.mjs` (new runtime, 20000
iterations, same process): classical 3.6 ms make+unmake / 0.4 ms cached
evaluate; old bundled h128 20.6 ms / 0.2 ms; new bundled b6-h32 8.1 ms /
0.2 ms. The repeated-position evaluate is now cached for both classical and
NNUE, so those two 0.2 ms numbers are cache hits and do not measure inference
cost.

- Accumulator maintenance in make/unmake is the main NNUE cost: from 3.4 ms
  (classical) to 8.5 ms (hidden 32) or 21.3 ms (hidden 128) per 20,000
  make/unmake pairs.
- The exact NNUE cache makes repeated evaluations about 7.5x faster for hidden
  32 (0.2 ms vs 1.5 ms per 20,000 calls) and 27x faster for hidden 128 (0.2 ms
  vs 5.5 ms). In real searches most evaluations are positions not seen before,
  so this gain is much smaller at search level.
- The new runtime's manual accumulator copy is not faster than the old
  `subarray`-based copy for hidden 128 (21.3 ms vs 18.4 ms); it avoids
  per-move view allocation but does not beat V8's typed-array `set`. It is kept
  because it is simpler and its cost is equal at hidden 32 (8.5 vs 8.3 ms).

## 3. Speed in 100 ms games

Measured from the match JSON rows (average per game):

| Match | Candidate depth / NPS | Opponent depth / NPS |
| --- | --- | --- |
| New blend 0.5 vs classical, 100 ms | 9.8 / 530k | 11.5 / 977k |
| New blend 0.5 vs old bundled NNUE, 100 ms | 9.6 / 534k | 8.9 / 395k |
| Old bundled NNUE vs classical, 100 ms (baseline) | 10.72 / - | 11.74 / - |

The blend spends time on both evaluations on a cache miss (NNUE 0.65x plus
classical); in games it gets about 0.54x classical NPS and reaches about 1.7
plies less depth. Against the old bundled NNUE, the new blend reaches about
0.7 plies more depth and runs about 1.35x more nodes per second.

## 4. Memory

| Item | Size |
| --- | --- |
| Transposition table (unchanged) | 2^21 entries, about 27 MB |
| Classical evaluation cache (unchanged) | 2^18 entries, 3 MiB |
| NNUE evaluation cache (new) | 2^18 entries, 3 MiB |
| Bundled model weights (new) | 147,488 bytes (196,652 base64 chars) |
| Bundled model weights (old) | 98,432 bytes (131,244 base64 chars) |
| Accumulator undo slots | `MAX_HISTORY * 2 * hidden` int16; 256 KiB at hidden 32 (was 1 MiB at fixed stride 128) |

## 5. Validation

`bun scripts/nnue-validate.mjs --val .anchors/nnue2/data/holdout-static.jsonl
--run-dir .anchors/nnue2/run-static-b6-h32 --out .anchors/nnue2/validate.json`
passes all checks (model metadata/corruption, 512 bucket-geometry cases for
1/6/16/64 buckets including the 1-bucket always-0 contract, runtime-vs-reference
inference on 507 positions with 0 mismatches, incremental accumulators over 210
positions and 360 synthetic bucket-model playout moves with 0 drift,
antisymmetry and colour reversal on 507 positions, cache exactness and clearing,
fallback, integer-vs-float checkpoint delta 0.16 cp, and synthetic version
1/2/3 models with 1/6/16/64 buckets). The validator sets blend to 1 (pure NNUE)
before its evaluation checks and reports agreement with classical on 500
holdout positions: RMSE 137.68 cp, MAE 99.64, bias -9.42, max 673 cp. The
latest validation run measured search speed at depth 9: classical 797k NPS vs
pure bundled NNUE 614k NPS (0.77x; includes warmup, few positions).

## 6. Reproducing accuracy and speed tables

- Accuracy tables (holdout RMSE/MAE/bands/blends) are produced by the
  committed `scripts/nnue-eval.mjs`. It drops every holdout FEN present in the
  `--train` files unless `--allow-overlap` is given and reports dropped/kept
  counts. Example:
  `bun scripts/nnue-eval.mjs --val .anchors/nnue2/data/holdout-static.jsonl
  --train .anchors/nnue2/data/static-s0.jsonl,.anchors/nnue2/data/static-s1.jsonl,.anchors/nnue2/data/distill-sf-s0.jsonl,.anchors/nnue2/data/distill-sf-s1.jsonl,.anchors/nnue2/data/sf-s0.jsonl,.anchors/nnue2/data/sf-s1.jsonl,.anchors/nnue2/data/sf2-s0.jsonl,.anchors/nnue2/data/sf2-s1.jsonl
  --specs "classical=classical,old-bundled=.anchors/nnue2/model-old-bundled.ts,static-b6-h32-w05=.anchors/nnue2/model-static-b6-h32.ts:0.5"`.
  It also writes the clean subset with `--write-clean <path>`.
- Speed tables: `scripts/nnue-speed.mjs` (fixed-depth paired NPS plus optional
  microbenchmark, `--micro 0` to skip).
- Policy test (395 positions, 1-ply SF-static oracle, mean regret): data and
  script are dev tools in `.anchors/nnue2/` (`data/gamepos-sf.jsonl`,
  `policy-test.mjs`); they are not committed. Treat those numbers as
  exploratory, like all accuracy numbers selected on the same holdout.

## 7. Other checks

- `bun run typecheck`: pass.
- `bun run test`: 52/52 pass.
- `bun run verify`: pass (300 games / 20,772 positions vs chess.js,
  0 legal-move/hash/symmetry/unmake errors; 80 NNUE games / 4,738 positions,
  0 accumulator/unmake/value errors).
- `bun run perft`: pass (6,723 restore checks, 0 errors).
- `bun run benchmark`: pass all tactics; opening search depth 13, 1,112,064
  nodes, 756k NPS in 1.47 s (VM load varies; earlier rounds measured
  1.04-1.08M NPS on a quieter VM).

# Horizon NNUE Architecture (NNUE 2.0)

This document describes the NNUE runtime, model format and training pipeline as
implemented on branch `freebuff/05bf43e05a2bf3d2b46bc13d` on top of commit
`f81ed3a`. All code is original Horizon code. No Stockfish source code is used.
Stockfish 19 appears only as an offline numeric teacher and test opponent; its
binary and all data stay in the ignored `.anchors/` folder.

## 1. Overview

```
Board (bitboards + Zobrist)
  |  makeMove / unmakeMove
  |  placePiece / removePiece -> addPieceToAcc (incremental, both perspectives)
  v
Board.acc: Int16Array[2 * hidden]         Board.undoAcc: MAX_HISTORY * 2 * hidden
  |
  v
nnueEvaluate(board)  -- exact 2^18 cache keyed by Zobrist lo/hi --> score (residual cp)
  |
  v
evaluate(board):
    pure NNUE        score
    blend 0<w<1      classical + w * (score - classical)
    residual model   classical + residualScale * w * score
    w = 0 / off      classical
```

- Default evaluation is classical. NNUE runs only when
  `setNnueEnabled(true)` or `searchPosition(fen, { ..., nnue: true })`, and
  only with a valid decoded model.
- Models can be **absolute** (score in centipawns from the side to move) or
  **residual** (metadata `residual: scale > 0`; the network predicts a
  correction added to the classical evaluation).
- `setNnueBlend(w)` sets the mix used while NNUE is active: `w = 1` is pure
  NNUE (or full residual), `w = 0` is pure classical, values between mix
  linearly with symmetric rounding. Each model can carry a recommended
  `blend` in its metadata (default 1); `installNnueModel` applies that value.
  The bundled model has `blend: 0.5`.

## 2. Input features and king buckets

- Piece encoding: type 1..6 (P, N, B, R, Q, K), colour 0 = white, 1 = black.
- One perspective per side. For perspective `p` (0 = white, 1 = black) and
  square `sq`:
  - `rel = sq` for white, `rel = sq ^ 56` for black (rank flip).
  - `feature = (((type - 1) << 1) | (colour ^ p)) * 64 + rel`, range 0..767.
- Own-king bucket (`nnueKingBucket(kingSq, perspective, buckets)`, mirrored in
  `kingBucket` in `scripts/nnue-core.mjs`):
  - 1 bucket (version 1): always 0.
  - 6 buckets (version 2): rank group (own ranks 0-1 = 0, ranks 2-7 = 1) x
    mirrored-file group (`mirrorFile = min(file, 7-file)`; 0-1 = 0, 2 = 1,
    3 = 2) = `rankGroup * 3 + fileGroup`.
  - 16 buckets (version 3): rank group of two ranks (`rel >> 4`, 0..3) x
    mirrored file (0..3).
  - 64 buckets (version 3): exact own-king square `rel`.
- Weight row index = `bucket * 768 + feature`. Row count of the first layer =
  `buckets * 768 * hidden`.
- When a king move changes its own perspective's bucket, `Board` calls
  `refreshPerspective(perspective)` and rebuilds that side's accumulator from
  the current board. `loadFen` rebuilds both accumulators when NNUE is active.
- Dataset mirroring (`mirrorFen`) flips files and swaps castling rights; king
  buckets and features are mirror-symmetric, so augmenting with mirrored FENs
  is exact.

## 3. Network, quantization and inference

- One hidden layer of `hidden` units (8..128; 32 and 48 are the tested sizes),
  clipped ReLU `clamp(x, 0, 2.0)` in float units, one shared output layer
  `w2`, score = `out(stm) - out(enemy)` (antisymmetric).
- Integer inference:
  - `QA = 32` (first-layer scale), `QB = 128` (output scale), `QA*QB = 4096`,
    activation clamp `64` accumulator units (= 2.0), accumulators `Int16`.
  - `out = sum_j w2[j] * (clamp(acc[stm, j]) - clamp(acc[opp, j]))`.
  - `cp = symmetric_round(out * 25 / 1024)`, clamped to ±32000.
  - Quantization error on the trained validation split was < 0.1 cp.
- Accumulator stride is the model's `hidden` (not a fixed 128):
  `acc[0..h)` is white's perspective, `acc[h..2h)` is black's perspective.
  `nnueSlotSize() = 2 * h`. `Board.undoAcc` is allocated as
  `MAX_HISTORY * nnueSlotSize()` and `nnueSaveAcc`/`nnueRestoreAcc` copy only
  the active slot (manual loop, no per-move view allocation).
- A generation counter (`nnueGeneration()`) is bumped by `setNnueEnabled(true)`
  and `installNnueModel`. `Board.accGen` stores the generation an accumulator
  was built for; `makeMove` and `nnueEvaluate` refresh a stale board
  automatically.

## 4. Evaluation cache

- `nnueEvaluate` keeps a direct-mapped exact cache of `2^18` entries (3 MiB:
  two Int32 Zobrist key halves + one Int32 score, `EMPTY = 0x7fffffff`).
  Keys are the board's full Zobrist pair `hashLo`/`hashHi` (piece placement,
  side to move, castling, en-passant file).
- Cached values are raw network outputs (cp). For residual models the
  classical part is added by `evaluate()` after the lookup, so the cache never
  mixes evaluation modes.
- `installNnueModel` clears the NNUE cache. `nnueCacheClear` and
  `nnueCacheHas(board)` exist for tests and tooling.
- The classical evaluation has its own separate `2^18` cache (3 MiB). A hit in
  one cache never satisfies the other; tests check that NNUE evaluation does
  not write the classical cache.
- Changing the blend weight does not clear the cache because the raw network
  score is unchanged.

## 5. Model format and metadata

`src/lib/hs/nnue_weights.ts` exports `NNUE_MODEL_META` and `NNUE_MODEL_B64`.

- Weights: `buckets * 768 * hidden` int8 first-layer weights followed by
  `hidden` int8 output weights, base64 encoded.
- Metadata: required `version` (1, 2 or 3), `hidden`, `checksum` (FNV-1a over
  the raw weight bytes); optional `name`, `buckets` (required as 6 for v2,
  16 or 64 for v3), `residual` (> 0), `blend` (recommended default blend in
  (0, 1]), `teacher`, `description`, `trainedSamples`, `valRmse`,
  `quantization`.
- `decodeNnueModel` validates metadata, version/bucket rules, base64, exact
  byte count and checksum. Any failure disables NNUE and the classical
  evaluation is used (safe fallback).
- `extraMeta` from `nnue-export.mjs` is merged into the metadata so each model
  records its teacher, validation RMSE, trained sample count, quantization
  scheme and residual scale.

## 6. Training pipeline

All scripts run with Bun (`scripts/nnue-*.mjs`, original code):

| Script | Role |
| --- | --- |
| `nnue-core.mjs` | Shared feature extraction (`featuresFromFen`), `kingBucket`, `mirrorFen`, float/integer reference forward passes, quantization, checksum, base64 encode, model + TS module renderer. |
| `nnue-train.mjs` | Loads JSONL `{game, ply, fen, cp}`, drops bad rows and `|cp| > 1500`, exact-FEN dedupe, game-level train/validation split (75/25 by game groups), optional mirror augmentation, full-batch/minibatch Adam with cosine LR, MSE or Huber loss, optional balanced-position sample weights, early stopping with patience, best-checkpoint selection (`--select rmse` or `weighted`), float and integer validation metrics (overall, bias, bias bands <100 / 100-400 / >=400), writes `config.json`, `dataset.json`, `history.jsonl`, `checkpoint.bin`, `checkpoint.json`, `metrics.json`, `val.jsonl`. |
| `nnue-export.mjs` | Quantizes a checkpoint, re-measures integer validation RMSE, adds metadata and writes a model module (`--out`, `--name`, `--residual-scale`). |
| `nnue-validate.mjs` | End-to-end validation: metadata/corruption checks, trainer/runtime agreement, accumulator consistency through castling/en-passant/promotions/null moves/unmake, antisymmetry, colour reversal, fallback, cache behaviour, synthetic v1/v2/v3 (1/6/16/64 bucket) models, bucket geometry on 384 cases, optional float-checkpoint vs int comparison, agreement with classical and fixed-depth speed. |
| `nnue-sf-label.mjs` | Development helper: labels JSONL FENs with Stockfish 19 search (`--depth`/`--nodes`) or Stockfish static evaluation (`--static 1`). Sharding and `--cap`. |
| `nnue-sf-data.mjs` | Development helper: generates positions from Stockfish depth-8 self-play games over 26 openings with random early deviations. |
| `nnue-engine-server.mjs` + `nnue-match.mjs` | Two-process match harness: each side runs in its own process (own TT and caches), paired openings with both colours, fixed time (`TIME_MS`) or fixed depth (`DEPTH`), optional `--model`, `--blend`, JSON + log output. |

Training details:

- Forward pass matches the runtime integer/float inference in `nnue-core.mjs`
  (`forwardFloatFeatures`, `forwardIntFeatures`); `nnue-validate.mjs` checks
  that runtime and trainer agree on sample positions.
- Adam with weight decay option (`--weight-decay`), cosine LR schedule,
  gradient clipping by projection into the int8-representable range derived
  from QA/QB. Defaults: `--epochs 24 --batch 1024 --lr 0.025 --mirror 1
  --patience 4`.
- Labels can be absolute cp or residual cp (`cp_teacher - classical(fen)`);
  residual runs record `--residual-scale` and export model metadata
  `residual: scale` so the runtime adds the classical evaluation.

## 7. Model management

- `src/lib/hs/nnue_weights.ts` holds the single bundled model
  `hs-nnue-v4-static-b6-h32`: version 2, 6 king buckets, hidden 32, 147,488
  int8 weights, 196,652 base64 chars, checksum 3539831071, teacher
  "Stockfish 19 static evaluation (eval command)", trainedSamples 352144,
  `blend: 0.5`. `installNnueModel` can swap models at runtime (tests and
  tooling use it).
- Every exported model carries: name, version, hidden, buckets, checksum,
  teacher, description, trainedSamples, valRmse, quantization, recommended
  blend, and residual scale when applicable.
- Match evidence for the bundle is in `NNUE_MATCH_RESULTS.md`. In short:
  - Pure static-label NNUE did not beat classical (fixed-depth-7 match 20.8%,
    duplicated-opening sample) and lost to the old bundled model at fixed
    depth 6 (32.3%), even though it is more accurate against Stockfish static
    evaluation.
  - The bundled configuration (this model blended 0.5 with classical) beat
    classical 57.3% at fixed depth 6, lost at 100 ms (42.7%) because it is
    slower, and beat the old bundled NNUE 71.9% at 100 ms. Classical stays
    the default evaluation; NNUE is optional.
  - Residual models improved static accuracy on paper but failed move-quality
    and fixed-depth tests.

## 8. Browser / worker compatibility

Everything is plain TypeScript without new dependencies. Arrays are typed
(`Int8Array`, `Int16Array`, `Int32Array`), base64 decoding uses `atob`/`btoa`
(the model bundle is a string), and no Node APIs are used in `src/lib/hs/`.
The training and match scripts are development tools only and are not part of
the browser bundle.

## 9. Tests and verification commands

```
bun run typecheck
bun run test                 # 51 tests
bun run verify               # legal move / state / hash / NNUE accumulator checks
bun run perft                # move generator checks
bun run benchmark
bun scripts/nnue-validate.mjs --val .anchors/nnue2/data/holdout-static.jsonl \
  --run-dir .anchors/nnue2/run-static-b6-h32
```

# Horizon Engine Report — Complete Audit and Next-Level Pass (December 21, 2026)

This report covers a complete audit of the Horizon engine and a controlled
improvement pass. The work is committed on branch `freebuff/05bf43e05a2bf3d2b46bc13d`
on top of commit `c97ac31`, not merged into `main`.

- **Baseline (round-start engine):** commit `c97ac31`. Snapshot for diffing and
  A/B matches: `.anchors/round4/start/` and `.anchors/horizon-baseline` (verified
  identical to the committed engine files).
- **Opponent:** Stockfish 19, official Linux x86-64 binary, used only as an
  external testing opponent in `.anchors/stockfish/`. It is not in the
  repository. No Stockfish code was used.
- **Chess book:** no chess book was attached to the request, and no book,
  PDF, EPUB, PGN collection or similar file was found in the workspace. No
  book knowledge was used. All evaluation ideas tested here are original.
- **Machine and software:** shared Linux VM, 2 vCPUs, 4 GB RAM, Bun 1.3.14,
  Node v24.22.1. The VM is shared and its speed varies by 5-25% depending on
  other load; the final matches and benchmarks ran while it was quiet.

## NNUE 2.0 round (December 21, 2026)

This round reworked the optional NNUE evaluation, its training pipeline, its
validation and its bundled model. It sits on top of the audit round (commit
`f81ed3a`). The work is on branch `freebuff/05bf43e05a2bf3d2b46bc13d` and is not
merged into `main`. Full NNUE reports: [NNUE_AUDIT.md](NNUE_AUDIT.md),
[NNUE_ARCHITECTURE.md](NNUE_ARCHITECTURE.md),
[NNUE_TRAINING_REPORT.md](NNUE_TRAINING_REPORT.md),
[NNUE_BENCHMARKS.md](NNUE_BENCHMARKS.md),
[NNUE_MATCH_RESULTS.md](NNUE_MATCH_RESULTS.md).

| # | Measurement | Result | Uncertainty (1 SE) |
| - | ----------- | ------ | ------------------ |
| 1 | New NNUE blend 0.5 vs old bundled NNUE (100 ms, 48 games) | **34.5/48 = 71.9%**, 22-25-1 | ±6.5% |
| 2 | New NNUE blend 0.5 vs classical (fixed depth 6, 48 games) | **27.5/48 = 57.3%**, 14-27-7 | ±7.1% |
| 3 | New NNUE blend 0.5 vs classical (100 ms, 48 games) | **20.5/48 = 42.7%**, 4-33-11 | ±7.1% |
| 4 | New NNUE pure vs old bundled NNUE (fixed depth 6, 48 games) | **15.5/48 = 32.3%**, 4-23-21 | ±6.8% |
| 5 | Residual NNUE vs classical (fixed depth 6, 48 games) | **19/48 = 39.6%**, 8-22-18 | ±7.1% |
| 6 | Holdout RMSE vs Stockfish 19 static (disjoint subset, 14,253 positions; 2,203 overlapping FENs removed) | **205.8 pure, 199.6 blend 0.5** (blend 0.7 199.4; classical 215.1, old bundled 222.0) | exploratory (holdout also guided model choice) |
| 7 | Speed, new bundled model vs classical (depth 8) | **0.65x NPS** (0.64-0.67x across runs; old bundled 0.41-0.43x) | VM noise 5-25% |
| 8 | Typecheck, tests, verify, perft, benchmark, NNUE validation | **pass**, **52/52**, **pass**, **pass**, **pass**, **pass** | — |

**Audit corrections (after the independent audit of this work).** The
original holdout had exact-FEN overlap with training (2,203 of 16,456 static
positions, 13.4%; 27 of 200 games with more than half their positions in
training) and had also been used to pick the model and blend. Accuracy was
re-measured on the disjoint subset (14,253 positions, 178 games) with the new
committed `scripts/nnue-eval.mjs`; conclusions hold, but accuracy is
"exploratory" evidence, while the match results (which do not use labels) are
the independent evidence. Also fixed: validator agreement numbers in docs
(pure bundled RMSE 137.68, MAE 99.64), two match-table rows (depth-7 pure
nodes/NPS/SE, residual nodes/NPS), `nnueKingBucket(..., 1)` now returns 0 as
documented, trainer validation cap removed (full validation split by default,
`--val-cap N` to cap; old runs used 20,000 samples), match harness extended to
48 openings (96 distinct pairs, so even 96-game runs repeat nothing), and new
`scripts/nnue-eval.mjs` / `scripts/nnue-speed.mjs` make the accuracy and speed
tables reproducible.

What changed:

- **Runtime (`nnue.ts`, `board.ts`, `eval.ts`, tests):** version 3 models
  (16 or 64 own-king buckets; versions 1 and 2 still load), accumulator stride
  equal to hidden size, undo slots `2 * hidden`, exact 2^18 NNUE evaluation
  cache (3 MiB, cleared on install), residual models (`classical + scale *
  network`), model metadata can carry a recommended default `blend`, and
  `nnueStatus()` reports version, buckets, hidden, blend and residual scale.
  Classical stays the default evaluation.
- **Data and training (`nnue-core.mjs`, `nnue-train.mjs`, `nnue-export.mjs`):**
  403,504 Stockfish 19 static-evaluation labels and 368,996 depth-8 search
  labels; mirror augmentation, Huber loss, balanced-position sample weights,
  early stopping, selectable validation metric, band metrics, dataset
  statistics, extra model metadata. New development helpers: Stockfish label
  and data scripts, two-process match server and runner (`nnue-sf-label.mjs`,
  `nnue-sf-data.mjs`, `nnue-engine-server.mjs`, `nnue-match.mjs`).
- **Bundled model:** `horizon-nnue-v4-static-b6-h32` (version 2, 6 king buckets,
  hidden 32, 147,488 int8 weights, 196,652 base64 chars, checksum 3539831071,
  Stockfish 19 static labels, 352,144 training samples, metadata default
  `blend: 0.5`). It replaces `horizon-nnue-v3-distill-h128`.
- **Result:** the new configuration beats the old bundled NNUE clearly
  (71.9%) and beats classical at equal depth (57.3%) because it is more
  accurate against the strong external evaluation. It still loses to
  classical at 100 ms (42.7%) because accumulator updates make it about 0.5x
  as fast and it searches about 1.7 plies less deep. Pure static-label NNUE
  plays worse than the old bundled model at equal depth (32.3%), so the blend
  is the default NNUE configuration. Classical remains the engine default.
- **Checks:** `bun scripts/nnue-validate.mjs --val .anchors/nnue2/data/holdout-static.jsonl --run-dir .anchors/nnue2/run-static-b6-h32`
  passes all checks (512 geometry cases; see NNUE_BENCHMARKS.md);
  `bun run typecheck`, `bun run test` (52/52), `bun run verify`, `bun run perft`
  and `bun run benchmark` pass.

The rest of this report is the earlier audit round and is kept for history.

## 1. Summary

| # | Measurement | Result | Uncertainty (1 SE) |
| - | ----------- | ------ | ------------------ |
| 1 | This build vs `c97ac31` (A/B, 100 ms/move, 96 games) | **48/96 = 50.0%**, 24-48-24 | ±5.1% |
| 2 | This build vs Stockfish 19, strength dial 2900 (250 ms/move, 48 games) | **14.5/48 = 30.2%**, 1-27-20 | ±6.6% |
| 3 | This build vs full-strength Stockfish 19 (250 ms/move, 48 games) | **2.5/48 = 5.2%**, 0-5-43 | ±3.2% |
| 4 | Bundled NNUE vs classical, same engine (100 ms/move, 48 games) | **13/48 = 27.1%**, 2-22-24 | ±6.4% |
| 5 | New NNUE model vs previous NNUE model (100 ms/move, 48 games) | **26.5/48 = 55.2%**, 12-29-7 | ±7.2% |
| 6 | NNUE label error on 17,963 unseen positions (RMSE) | **54.35 cp** (previous model 54.99) | — |
| 7 | Fixed-depth-8 classical speed vs baseline | **1.26-1.35x** warm, **1.06x** cold | — |
| 8 | Benchmark (start position, 1.5 s; 7 tactic checks) | **depth 13-14**, **1.04-1.08M nodes/s** | ±5-10% run-to-run |
| 9 | Typecheck, unit tests, verify, perft, NNUE validation | **pass**, **47/47 tests pass**, **pass**, **pass**, **pass** | — |

What the numbers say:

- **A/B vs `c97ac31`: 50.0% ±5.1% over 96 games.** The kept changes are a
  hashing correctness fix, two exact caches, faster NNUE runtime code and a
  refreshed optional NNUE model. They do not add a new search or classical
  evaluation term, so no playing-strength jump was expected. The match shows
  none, and the measured gain is speed and reliability: in games the new build
  averaged 127,916 nodes/move vs 122,325 (+4.6%) and 12.32 vs 12.22 plies.
- **Vs Stockfish 19, dial 2900: 30.2% ±6.6%.** In the same band as earlier
  rounds (28.1%-32.3%). On the rough assumption that Stockfish's `UCI_Elo`
  dial equals a real rating, this is about -147 Elo below 2900; the dial is
  not an exact rating scale.
- **Vs full-strength Stockfish 19: 5.2% ±3.2%.** All five draws were move-cap
  draws. Stockfish searched to depth 39.7 on average; Horizon to 11.5. Horizon
  does not beat Stockfish. An Elo estimate is not meaningful at this score.
- **NNUE:** the refreshed model generalizes slightly better than the previous
  model (holdout RMSE 54.35 vs 54.99; 48-game model-vs-model match 55.2%
  ±7.2%) and the runtime is faster. It still loses clearly to the classical
  evaluation (27.1% ±6.4%) and is slower, so NNUE stays off by default.
  King-bucket networks were implemented, validated and trained, but overfit
  badly at this data scale (holdout RMSE about 102-104 cp) and are not
  bundled.
- **No measurable strength gain was found this round.** Two evaluation terms
  and two search/data-structure ideas were tested and removed (section 5).
  The engine stays honest: it is a reliable, well-tested engine with a small
  effective speed gain, still far below Stockfish.

## 2. Complete project audit

| Area | Findings | Action |
| ---- | -------- | ------ |
| Board representation / bitboards | Two 32-bit halves per bitboard, precomputed knight/king/pawn/ray tables. Perft matches on all standard positions; verification against chess.js shows 0 move mismatches over 20,772 positions. | No change to representation. |
| Legal move generation | Perft (startpos, Kiwipete, positions 3-6 including castling, ep, promotions) passes; chess.js cross-check passes. | None needed. |
| Make/unmake, castling, ep, promotions | State restore verified at every perft leaf (6,723 checks) and over random games; NNUE undo slots and cache fields restore on unmake. | Insufficient-material cache state added to undo records. |
| **Zobrist hashing** | **Bug:** both 64-bit key halves came from xorshift32 generators that ran in lockstep; xorshift32 is linear over GF(2), so the halves were correlated and the key had only about 32 effective bits. Two real positions were found with the same key. | **Fixed:** counter + non-linear murmur3-style mixer for each half. New unit test with the collision pair and random playouts. |
| Draw detection | Fifty-move, threefold repetition, dead positions; fixed in earlier rounds. `isInsufficientMaterial` was recomputed at every node. | Cached per position; invalidated on capture/promotion, saved/restored on unmake; unit test. |
| Classical evaluation | Tapered bitboard evaluation with material/PST, pawn structure, king attack, mobility, rook files, outposts, bishop pair. Connected passed pawns and rook-behind-passed-pawn terms were added in a probe and tested. | Probe was correct and mirror-symmetric, but scored 46.9% in 48 games: removed. Added exact evaluation cache instead (speed only). |
| **NNUE architecture** | 768 half-relative piece-square inputs, hidden 128, clipped ReLU, int8/int16 integer inference. Old data: 100k distilled positions. | Implemented version 2 king buckets (6 x 768 inputs), validated, trained and compared. King buckets overfit at 100k samples; plain retrained model slightly better on unseen data. |
| NNUE training pipeline | `nnue-core.mjs`, `nnue-data.mjs`, `nnue-train.mjs`, `nnue-export.mjs`, `nnue-validate.mjs`. No bucket support; validate script had no v2 test. | Added bucket support (1 or 6 only), deterministic data generation with unique game ids, synthetic v2 validation, fresh holdout comparison. |
| Inference / accumulator speed | Accumulator save/restore used scalar loops; output layer used two multiplies per hidden unit. | `dst.set`/`subarray` fast path for hidden 128, combined update loops, one multiply per unit. 1.28x faster NNUE at fixed depth with the same weights. |
| Search | Iterative deepening, aspiration windows, PVS, TT, null-move, reverse futility, razoring, futility/LMP, SEE, LMR, killer/history/countermove, check extension, quiescence. | No search change kept. TT static-eval storage rejected; repetition-loop start change rejected. |
| Transposition table | 2^21 entries (~27 MB), shared across moves. New Zobrist keys change replacement/ordering slightly; fixed-depth node counts changed by -2 to +57 nodes per position (total 199,297 -> 199,407, +0.06%) with identical best moves/scores/PVs. | Unchanged size. Static-eval cache in TT measured no gain and was removed. |
| Move ordering / time management | Killer/history/countermove/SEE ordering; `allocateMoveTime` for clock + increment. | No change; tested by existing tests. |
| Opening knowledge | No book. | No book added: none supplied, independent/legal source needed, no evidence at fixed movetime. |
| Endgame knowledge | Tapered endgame eval, passed-pawn king proximity, dead-position rule, basic mates found by search. | No tablebases: large dependency, not practical for the browser build; no measured need shown. |
| Browser Worker architecture | One Web Worker, message protocol tested. NNUE code is plain TypeScript and browser-compatible. | No API change; memory note: eval cache adds 3 MiB. |
| Performance / memory | TT ~27 MB + search scratch ~0.4 MB. Classical eval was ~25% of search time. | Eval cache (3 MiB) + insufficient-material cache. Warm fixed-depth 1.26-1.35x; cold 1.06x; in-game +4.6% nodes/move. |
| Tests / benchmarks | 42 unit tests; verification/perft scripts existed only as uncommitted dev scripts in `.anchors/`. | 46 unit tests; committed `scripts/verify.mjs` and `scripts/perft.mjs`; extended `nnue-validate.mjs`; new matches. |

## 3. Changes kept

**Engine (`src/lib/horizon/`):**

- `board.ts`
  - New `makeRng`: counter plus murmur3-style non-linear mixer. Keys for the
    collision pair now differ; 0 false collisions over deterministic random
    playouts; fixed-depth best moves/scores/PVs identical to baseline on the
    8 benchmark positions (node counts differ slightly from TT replacement;
    see section 7).
  - Cached insufficient-material result (`private insufficient`, undo array
    `undoInsufficient`, invalidated on capture/promotion, reset in
    `loadFen`).
  - NNUE bucket hooks: `addPieceToAcc` gets both king squares; new
    `refreshPerspective(perspective)`; `loadFen` rebuilds accumulators when
    NNUE is active; a king move that changes bucket rebuilds that
    perspective's accumulator.
- `eval.ts`
  - `evaluateClassicalFresh` is the original evaluator; `evaluateClassical`
    uses a direct-mapped 2^18-entry cache (two Int32 keys + Int32 score,
    3 MiB). Exact because the classical score depends only on the position.
  - `evalCacheHas(board)` exported for tests. NNUE results never enter the
    cache (`evaluate()` returns NNUE before the cache path).
- `nnue.ts`
  - Version 2 models: `NNUE_BUCKET_COUNT = 6`, `buckets` field in decoded
    models, `nnueKingBucket(kingSq, perspective)` (rank group x mirrored-file
    group), `nnueFeatureIndex`, `addPieceToPerspective`.
  - `decodeNnueModel` accepts version 1 (buckets = 1) and version 2 (buckets
    must equal 6); expected byte count = `buckets * 768 * hidden + hidden`.
  - Faster `nnueSaveAcc` (`dst.set`), `nnueRestoreAcc` (typed-array subarray
    copy for hidden 128), combined accumulator updates, and output loop
    `out += w2[j] * (a - b)`. `nnueKingBucketChanged(from, to, perspective)`
    encapsulates the bucket-change rule; `board.ts` no longer reads model
    bucket fields directly. `nnueKingBucketChanged(from, to, perspective)`
    encapsulates the bucket-change rule; `board.ts` no longer reads model
    bucket fields directly.
- `nnue_weights.ts`
  - New bundled model `horizon-nnue-v3-distill-h128` (version 1, hidden 128,
    checksum 402487196, 98,432 int8 weights, 131,244 base64 bytes). Generated
    by `scripts/nnue-export.mjs` from `.anchors/nnue-v3/run-b1-h128`.

**Training / validation scripts (`scripts/`):**

- `nnue-core.mjs`: `NNUE_BUCKET_COUNT = 6`, bucket-aware `kingBucket`,
  `featureIndex`, `featuresFromFen(fen, buckets)`, `forwardInt(...,
  buckets)`, `encodeModel({..., buckets})` (version 2 with 6 buckets,
  version 1 with 1 bucket), weights renderer includes buckets.
- `nnue-train.mjs`: `--buckets` flag (1 or 6), bucket feature extraction,
  `P1 = 768 * buckets * hidden`, config/metrics/export carry buckets.
- `nnue-export.mjs`: bucket-aware export and integer re-validation.
- `nnue-validate.mjs`: default val path `.anchors/nnue-v3/run-b1-h128/val.jsonl`;
  new synthetic version 2 test (decode, wrong bucket count rejected, king
  walk across bucket borders, runtime equals reference, accumulators exact,
  202 random-playout moves under the version 2 model); a cross-check that
  runtime and trainer bucket geometry agree on all 128 king-square/perspective
  pairs; speed and agreement checks use the model's buckets.
- `benchmark-engine.mjs`: added a fixed tactical suite (back-rank mate,
  Scholar's mate, queen mate on f7, promote to win, win the hanging rook) next
  to the existing mate-in-one, hanging-queen and opening-search checks.

**Tests and verification:**

- `horizon.test.ts`: NNUE tests updated for version/buckets; new tests:
  "keeps king-bucket accumulators exact when a king crosses a bucket
  boundary" (synthetic 6-bucket, hidden-8 model, king walk, castling,
  loadFen, setPosition, random playouts, unmake, wrong bucket count
  rejection), "uses independent 64-bit Zobrist keys", "returns exact
  classical scores from the evaluation cache", "keeps the cached
  insufficient-material result correct through captures and unmake", "does
  not read or write classical cache entries while NNUE is active". 47 tests
  total (was 42).
- `scripts/perft.mjs` (new, committed): standard perft suite up to depth 4,
  startpos and position 3 to depth 5 with `PERFT_DEEP=1`, make/unmake
  restore checks.
- `scripts/verify.mjs` (new, committed): 300 random games vs chess.js
  (legal moves, hash vs recompute and fresh board, mirror symmetry of
  classical eval, make/unmake), plus 80 random games with NNUE enabled
  (accumulator consistency, null moves, fresh-board value equality).
- `package.json`: added `verify` and `perft` scripts.

## 4. NNUE investigation

**Training data.** Four distillation files, 320 games each (seeds 1-4, game
ids 0-319, 320-639, 640-959, 960-1279; depth 4; labels = classical
evaluation after the position is played), each file took 46-67 s (the first two about 67 s, the last two 46-47 s).
Raw 109,994 samples, 0 bad, 0 outliers; exact-FEN dedupe removed 8,217;
kept 101,777 samples in 1,197 games; game-level split: 91,292 train / 10,485
validation from 120 held-out games.

**Runs** (Adam, cosine LR 0.03, batch 512, seed 1, 24 epochs):

| Run | Buckets | Hidden | Input rows | Weights | Best epoch | Float val RMSE | Int val RMSE | MAE | Bias | Time |
| --- | ------- | ------ | ---------- | ------- | ---------- | -------------- | ------------ | --- | ---- | ---- |
| `run-b1-h128` (bundled) | 1 | 128 | 768 | 98,432 | 23 | 56.25 | **56.32** | 41.87 | -4.53 | 284.9 s |
| `run-b6-h128` | 6 | 128 | 4,608 | 589,952 | 23 | 99.56 | 99.96 | 66.68 | -1.86 | 355.2 s |
| `run-b6-h32` | 6 | 32 | 4,608 | 147,488 | 18 | 100.23 | 100.17 | 70.82 | -4.08 | 22.8 s |

The king-bucket runs show heavy overfitting: training RMSE dropped to about
6-10 cp while validation stayed near 100 cp. With 91k training positions,
each of the 6 buckets receives roughly one sixth of the data while holding
98k (hidden 128) or 24k (hidden 32) first-layer weights. Capacity reduction
did not fix it (hidden 32 scored the same ~100 cp), so the limit is data per
bucket, not raw parameter count. King buckets are rejected at this data
scale; they would need millions of positions or strong regularization.

**Generalization to unseen positions.** Holdout set: 200 new games (seed 77,
start-game 5000, depth 4), 17,963 samples, never used in training or model
selection.

| Model | Holdout RMSE | Holdout MAE | Bias |
| ----- | ------------ | ----------- | ---- |
| `horizon-nnue-v3-distill-h128` (new bundled) | **54.35** | **38.48** | -4.25 |
| `horizon-nnue-v2-distill-h128` (previous bundled) | 54.99 | 39.79 | -4.30 |
| King buckets, hidden 128 | 104.22 | 63.13 | -0.98 |
| King buckets, hidden 32 | 101.88 | 67.05 | -2.99 |

Caveat: the previous model scored 47.72 RMSE on the new run's validation
split because the old training data came from overlapping game seeds and ids.
The holdout above uses a new seed and game-id range, so it is the fair
comparison. The new model improves RMSE by 0.64 cp (about 1.2%) and MAE by
1.31 cp.

**Runtime speed.** Same weights installed in both runtimes (old bundled
weights), fixed depth 8 on 4 positions, 7 paired interleaved rounds:
median 619 -> 483 ms (1.28x), minimum 592 -> 456 ms (1.30x). Node counts
matched on 3 of 4 positions; the fourth differed (49,604 vs 44,564) because
the new Zobrist keys change TT ordering.

**Validation (`bun scripts/nnue-validate.mjs`, all pass):**

- bundled model decodes; corrupted, wrong version, wrong bucket count, wrong
  hidden size, invalid base64 and truncated weights are rejected;
- runtime inference equals the trainer reference on 507 positions (0
  mismatches); accumulators match a full refresh over 210 played positions
  including null moves and unmake (maxDiff 0); antisymmetry 507 tested, 0
  violations; invalid model falls back to classical; bundled model restored;
- bucket geometry matches the trainer reference on all 128 king-square/
  perspective pairs;
- synthetic version 2 model (6 buckets, hidden 8): decodes, wrong bucket
  count rejected, runtime equals reference and accumulators stay exact over
  221 checks including a king walk across bucket borders and 202
  random-playout moves (0 mismatches, 0 drift, 0 value/unmake errors);
- agreement with classical on 500 validation positions: RMSE 60.04, MAE
  45.66, bias -5.48, max 207 cp;
- fixed-depth-9 speed in final validation runs: classical 852k-963k nps,
  NNUE 445k-475k nps (about 0.52-0.55x; VM load varies between runs). The
  saved log run measured 852,053 vs 445,457 nps (0.52x).

**Play matches (100 ms/move, 48 games, 2 shards, same engine on both sides):**

| Match | Score | W-D-L | Candidate depth | Opponent depth | Candidate nodes/move | Opponent nodes/move |
| ----- | ----- | ----- | --------------- | -------------- | -------------------- | ------------------- |
| New NNUE vs classical | 13/48 = 27.1% ±6.4% | 2-22-24 | 10.72 | 11.74 | 51,002 | 118,170 |
| New NNUE vs old NNUE | 26.5/48 = 55.2% ±7.2% | 12-29-7 | 10.27 | 10.25 | 51,179 | 50,825 |

Shards for new-vs-classical: 5.5/24 (0-11-13) and 7.5/24 (2-11-11). Shards
for new-vs-old: 13/24 (5-16-3) and 13.5/24 (7-13-4). The 55.2% model-vs-model
score is 0.7 standard errors above 50%; it agrees with the holdout RMSE but
does not prove a playing-strength difference on its own. Against classical,
the refreshed NNUE is still clearly weaker (27.1%) and gets about 43% of the
classical nodes/move at equal time. Decision: NNUE stays optional and off by
default.

## 5. Rejected experiments

- **Connected passed pawns + rook behind passed pawn** (classical eval
  terms): probes showed the expected score deltas and mirror symmetry, so the
  terms were correct. A 48-game A/B vs baseline scored 22.5/48 = 46.9% ±7.2%
  (11-23-14; shards 11/24 and 11.5/24; ~320 s each). No gain: removed. Code
  kept only in ignored `.anchors/round4/eval-pawn-terms.ts`.
- **Static evaluation stored in the transposition table** (Int16 `evals`
  array, 4 MiB): paired fixed-depth benchmark 1.028x median / 0.988x min
  against no-TT-eval. No gain: removed.
- **Repetition scan starting at distance 4** instead of 2: changed
  fixed-depth search results (2-node difference, likely null-move/repetition
  parity). Reverted to distance 2.
- **King-bucket NNUE models** (hidden 128 and hidden 32): holdout RMSE 104.2
  and 101.9 cp vs 54.3 for the plain model. Not bundled; version 2 support
  stays in the runtime and pipeline for future work with more data.

## 6. Playing-strength measurements

### 6.1 This build vs `c97ac31` (A/B)

Setup: `scripts/ab-arena.mjs`, 100 ms/move budget (the search checks its
deadline every 512 nodes, so actual move times stay within a few ms of the
budget), no depth cap (64), max 160 plies,
both colours, 12 fixed openings (4 games per opening), 96 games (48 per
shard), baseline `.anchors/horizon-baseline` = `c97ac31`, shared TT, repetition
seeded from the game. The second shard repeats the first shard's 24
opening-colour pairs (48 distinct pairs total over 96 games).

| Shard | Score | W-D-L | Avg depth (new/old) | Avg nodes/move (new/old) | Elapsed |
| ----- | ----- | ----- | ------------------- | ------------------------ | ------- |
| 0 | 26.5/48 = 55.2% | 13-27-8 | — | — | 625 s |
| 1 | 21.5/48 = 44.8% | 11-21-16 | — | — | 623 s |
| **Total** | **48/96 = 50.0% ±5.1%** | **24-48-24** | **12.32 / 12.22** | **127,916 / 122,325** | — |

Game endings: 48 by mate, 23 by draw rule/repetition, 25 at the move cap.
The score is exactly 50%: no playing-strength change is shown. The new build
uses 4.6% more nodes per move and reaches 0.10 plies more on average in the
same 100 ms, which matches the measured speed gain. Files:
`.anchors/sf-results/final/ab-final-s0.log`, `-s1.log`, `.json`.

### 6.2 This build vs Stockfish 19, strength dial 2900

Setup: `scripts/sf-arena.mjs`, `SF_ELO=2900`, 250 ms/move budget, Horizon depth cap
12 (script default), max 120 plies, Stockfish Threads = 1, Hash = 16 MB,
48 games (2 shards), same 12 openings.

| Shard | Score | W-D-L | Horizon avg depth | Horizon avg nodes/move | Elapsed |
| ----- | ----- | ----- | ----------------- | ---------------------- | ------- |
| 0 | 8.5/24 = 35.4% | 0-17-7 | 11.6 | 158,721 | 483 s |
| 1 | 6/24 = 25.0% | 1-10-13 | 11.5 | 169,367 | 462 s |
| **Total** | **14.5/48 = 30.2% ±6.6%** | **1-27-20** | **11.5-11.6** | **~164,000** | — |

Stockfish averaged depth 23.0 and 295,991 nodes/move. Game endings: 21
mates, 26 move-cap draws, 1 other draw. Horizon averaged 158-169k nodes per
250 ms, an implied 0.64-0.68M nodes/s (rough indicator; depth cap and time
margin reduce the rate). Files: `.anchors/sf-results/final/sf2900-s0/s1`.

### 6.3 This build vs full-strength Stockfish 19

Setup: same as 6.2 with `SF_UNLIMITED=1` (`UCI_LimitStrength = false`).

| Shard | Score | W-D-L | Horizon avg depth | Horizon avg nodes/move | Elapsed |
| ----- | ----- | ----- | ----------------- | ---------------------- | ------- |
| 0 | 0.5/24 = 2.1% | 0-1-23 | 11.5 | 178,241 | 392 s |
| 1 | 2/24 = 8.3% | 0-4-20 | 11.5 | 171,126 | 367 s |
| **Total** | **2.5/48 = 5.2% ±3.2%** | **0-5-43** | **11.5** | **~175,000** | — |

Stockfish averaged depth 39.7 and 266,111 nodes/move. All five draws were
move-cap draws; Horizon lost the other 43 games. Horizon does not beat
Stockfish. Files: `.anchors/sf-results/final/full-s0/s1`.

### 6.4 NNUE matches

See section 4. New NNUE vs classical: 13/48 = 27.1% ±6.4%. New NNUE vs old
NNUE: 26.5/48 = 55.2% ±7.2%. Files:
`.anchors/sf-results/final/nnue-cls-s0/s1` and `nnue-oldnew-s0/s1`.

### 6.5 Summary of Horizon strength across evaluators

| Evaluator | vs classical (same engine) | vs previous NNUE model | Holdout RMSE vs classical labels |
| --------- | -------------------------- | ---------------------- | -------------------------------- |
| Classical (default) | — | — | 0 (labels) |
| NNUE `horizon-nnue-v3-distill-h128` (bundled) | 27.1% ±6.4% (48 games) | 55.2% ±7.2% (48 games) | 54.35 cp |
| NNUE `horizon-nnue-v2-distill-h128` (previous) | 10.4% (previous round, 48 games) | — | 54.99 cp |
| NNUE king buckets, hidden 128 | not played (eval much worse) | not played | 104.22 cp |
| NNUE king buckets, hidden 32 | not played (eval much worse) | not played | 101.88 cp |

The classical evaluator remains the strongest and fastest option and stays
the default.

## 7. Speed, benchmark and memory

- **Warm fixed-depth benchmark** (`.anchors/round4/fixed-bench.mjs`, depth 8,
  8 positions, 7 paired interleaved rounds, current vs `c97ac31`): baseline
  median 191 ms, min 173 ms; new median 142 ms, min 137 ms; speedup 1.35x
  median, 1.26x minimum. Best move, score and PV identical on 8/8 positions;
  node counts differed slightly on 6/8 (-2 to +57 nodes per position; total
  199,297 vs 199,407, +0.06%) because the new Zobrist keys change TT
  replacement. An earlier run under VM load
  measured 168 -> 144 ms (1.17x median, 1.18x minimum). The cache is warm
  across repeated searches over the same positions here, so this is an upper
  bound for repeated-position workloads.
- **Cold single-search benchmark** (`.anchors/round4/cold-bench.mjs`, one
  fresh process per run, 8 positions, depth 8, 5 paired runs): baseline
  median 280.3 ms, min 270.1 ms; new median 264.6 ms, min 255.3 ms; about
  1.06x faster; nodes 199,297 vs 199,407 (+110 nodes, 0.06%).
- **In-game node rate:** 127,916 vs 122,325 nodes/move (+4.6%) at fixed
  100 ms, average depth 12.32 vs 12.22. This is the most realistic speed
  measure and agrees with the cold benchmark.
- **NNUE runtime:** same weights, depth 8, 4 positions, 7 paired rounds:
  median 619 -> 483 ms (1.28x), minimum 592 -> 456 ms (1.30x).
- **Benchmark** (`bun run benchmark`, quiet VM): all seven tactic checks pass
  (mate in one, hanging queen, back-rank mate, Scholar's mate, queen mate on
  f7, promote to win, win the hanging rook). Opening search (start position,
  1.5 s, MultiPV 3) reached **depth 13-14** in two runs: 1,525,248 nodes at
  1,470 ms (1,037,326 nodes/s, depth 13, lines `g1f3, b1c3, d2d4`) and
  1,581,056 nodes at 1,471 ms (1,075,197 nodes/s, depth 14, lines
  `g1f3, b1c3, e2e3`). Previous round on a noisy VM: depth 13, ~695k nodes/s.
- **Memory:** TT 2^21 entries (~27 MB) unchanged; evaluation cache adds
  3 MiB (2^18 entries: two Int32 keys, one Int32 score); search scratch
  ~0.4 MB; no new dependencies. NNUE model file is unchanged in size
  (131,244 base64 bytes for 98,432 int8 weights).

## 8. Testing and verification (final build)

| Check | Result | Detail |
| ----- | ------ | ------ |
| `bun run typecheck` | **pass** | `tsc --noEmit`, no errors |
| `bun run test` | **pass** | 1 file, **47/47 tests** (was 42), ~0.87 s |
| `bun run benchmark` | **pass** | 7 tactic checks pass; opening search depth 13-14, 1.04-1.08M nps at 1.5 s |
| `bun run perft` (`PERFT_DEEP=1`) | **pass** | 30 PASS, 0 FAIL; 6,723 make/unmake restore checks, 0 errors; 2.7 s |
| `bun run verify` | **pass** | 300 games / 20,772 positions: 0 move mismatches vs chess.js, 0 hash errors, 0 symmetry errors, 0 unmake errors; NNUE pass: 80 games / 4,738 positions, 0 accumulator/unmake/value errors |
| `.anchors/pv-random.mjs` (dev probe) | **pass** | 720 searches, 3,294 PV moves, 0 illegal |
| `bun scripts/nnue-validate.mjs` | **pass** | all checks pass, including bucket geometry on 128 squares and synthetic 6-bucket v2 test with 202 random-playout moves; depth-9 speed 852k-963k nps classical vs 445k-475k nps NNUE (0.52-0.55x) |

The new unit tests directly cover the kept engine changes: Zobrist key
independence and the old collision pair; exact cache vs fresh evaluation and
through unmake; insufficient-material cache invalidation on capture and
unmake; NNUE/classical cache isolation; king-bucket NNUE accumulator rebuild
across bucket borders and castling with a synthetic version 2 model,
including loadFen, setPosition and random playouts. The old NNUE runtime was
checked against the new runtime with identical weights: 0 evaluation
differences over 300 validation FENs.

## 9. Limitations and honest notes

- **No chess book** was supplied or found. The positional ideas tested
  (connected passed pawns, rook behind passed pawn) came from standard chess
  knowledge and were original implementations; they did not pass the match.
- **Match noise:** 48-game matches at 100 ms have about ±7% standard error
  near 50%. The 96-game A/B (±5.1%) shows no playing-strength change. The
  NNUE model-vs-model result (55.2% ±7.2%) is suggestive, not proven; it is
  consistent with the independent holdout RMSE gain.
- **Match structure:** each 48-game match contains 24 distinct
  opening-colour pairs, repeated in the second shard; standard errors are
  slightly optimistic. Stockfish matches use the `HORIZON_DEPTH=12` default cap
  and 250 ms/move; the A/B has no depth cap.
- **VM noise:** nodes per second varies by 5-25% with other load. The final
  benchmark ran on a quiet machine and is not directly comparable with
  earlier noisy-VM numbers (positions, settings and depth caps also differ).
- **Warm vs cold speed:** the fixed-depth warm benchmark overstates the
  evaluation-cache benefit for real games (1.35x warm vs 1.06x cold and
  +4.6% nodes/move in matches). Both numbers are reported for that reason.
- **NNUE remains experimental:** 768 piece-square inputs cannot express
  mobility, king safety and pawn structure well enough; king buckets overfit
  at 100k positions; inference is about half the classical speed. NNUE is
  off by default.
- **No opening book or tablebases** were added. The engine stays offline and
  independent. Reasons: no book supplied; fixed-movetime matches do not
  reward opening books (no clock saved); tablebases are large and add a
  dependency not proven worth it for the browser build.
- **Stockfish's `UCI_Elo` dial** is a strength setting, not a calibrated
  rating scale; the -147 Elo figure is approximate.
- **Horizon does not beat Stockfish.** Known gaps: about 3.5 plies less depth
  at equal time, less accurate evaluation, no multi-threading, no book or
  tablebases, weaker optional NNUE.
- **Not changed:** search heuristics, move ordering, opening play, endgame
  tablebase use, worker API, transposition table size. Experiments with TT
  static-eval storage and a repetition-loop change were removed.

## 10. How to reproduce

Run from the repository root. `.anchors/` is ignored by git; it holds the
baseline copy, Stockfish binary, logs and NNUE data/runs.

```sh
# Checks
bun run typecheck
bun run test
bun run benchmark
PERFT_DEEP=1 bun run perft
bun run verify
bun scripts/nnue-validate.mjs

# A/B: this build vs c97ac31 (48 games per shard, 2 shards = 96 games)
TIME_MS=100 GAMES=96 SHARD=0 SHARDS=2 OUT=.anchors/sf-results/final/ab-final-s0.json bun scripts/ab-arena.mjs
TIME_MS=100 GAMES=96 SHARD=1 SHARDS=2 OUT=.anchors/sf-results/final/ab-final-s1.json bun scripts/ab-arena.mjs

# vs Stockfish 19, strength dial 2900 (and full strength with SF_UNLIMITED=1)
SF_ELO=2900 TIME_MS=250 GAMES=48 SHARD=0 SHARDS=2 OUT=.anchors/sf-results/final/sf2900-s0.json bun scripts/sf-arena.mjs
SF_ELO=2900 TIME_MS=250 GAMES=48 SHARD=1 SHARDS=2 OUT=.anchors/sf-results/final/sf2900-s1.json bun scripts/sf-arena.mjs
SF_UNLIMITED=1 TIME_MS=250 GAMES=48 SHARD=0 SHARDS=2 OUT=.anchors/sf-results/final/full-s0.json bun scripts/sf-arena.mjs
SF_UNLIMITED=1 TIME_MS=250 GAMES=48 SHARD=1 SHARDS=2 OUT=.anchors/sf-results/final/full-s1.json bun scripts/sf-arena.mjs

# NNUE matches (dev helper .anchors/round4/nnue-arena.mjs):
# MODE=nc: new NNUE vs classical; MODE=on: new NNUE vs previous bundled model
TIME_MS=100 GAMES=48 SHARD=0 SHARDS=2 MODE=nc OUT=.anchors/sf-results/final/nnue-cls-s0.json bun .anchors/round4/nnue-arena.mjs
# ... same with SHARD=1, MODE=on for the model-vs-model match.

# NNUE training (all four data files):
bun scripts/nnue-data.mjs --mode distill --games 320 --depth 4 --seed 1 --start-game 0 --out .anchors/nnue-v3/distill-s0.jsonl
# ... seeds 2-4 with --start-game 320/640/960 and distill-s1/s2/s3.jsonl
bun scripts/nnue-train.mjs --data .anchors/nnue-v3/distill-s0.jsonl,.anchors/nnue-v3/distill-s1.jsonl,.anchors/nnue-v3/distill-s2.jsonl,.anchors/nnue-v3/distill-s3.jsonl --hidden 128 --buckets 1 --epochs 24 --batch 512 --lr 0.03 --seed 1 --out-dir .anchors/nnue-v3/run-b1-h128 --name horizon-nnue-v3-distill-h128
bun scripts/nnue-export.mjs --run-dir .anchors/nnue-v3/run-b1-h128 --out src/lib/horizon/nnue_weights.ts --name horizon-nnue-v3-distill-h128
bun scripts/nnue-validate.mjs --val .anchors/nnue-v3/holdout.jsonl
```

Score uncertainty is one standard error: `sqrt(p * (1 - p) / n)` with
`p = score / n`.

## 11. Changes for review

Committed changes on top of `c97ac31` (branch
`freebuff/05bf43e05a2bf3d2b46bc13d`; not merged into `main`):

- Modified: `src/lib/horizon/board.ts`, `src/lib/horizon/eval.ts`, `src/lib/horizon/nnue.ts`,
  `src/lib/horizon/nnue_weights.ts`, `src/lib/horizon/horizon.test.ts`,
  `scripts/nnue-core.mjs`, `scripts/nnue-train.mjs`, `scripts/nnue-export.mjs`,
  `scripts/nnue-validate.mjs`, `scripts/benchmark-engine.mjs`, `package.json`,
  `README.md`, `AGENTS.md`, `REPORT.md`.
- New: `scripts/verify.mjs`, `scripts/perft.mjs`.
- Untouched: `src/lib/horizon/search.ts`, `src/lib/horizon/tables.ts`,
  `src/lib/horizon/time.ts`, `src/lib/horizon/worker.ts`, `src/lib/engine.ts`.

Previous round's report (commit `c97ac31`) is in git history.

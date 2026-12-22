# HORIZON

Horizon is an independent chess program written from scratch in TypeScript, built to pursue strong chess performance through efficient search, evaluation, and continuous testing.

It has its own bitboard board, move rules, position scoring, neural evaluation and search. No Stockfish code is used or copied. All engine code is our own. The goal is to make Horizon as strong as possible and to beat full-strength Stockfish. The engine runs in a browser Web Worker and in Bun for tests and matches.

This repo is for maximum playing strength only. The engine must play like a chess engine, not like a person. Human-like play (move sampling, the Maia model, level windows and slips) belongs to the separate chess-bot app and must not be added here.

## Status

Horizon does not beat full-strength Stockfish yet. Work is in progress.

### December 22, 2026 pass

The latest changes sit on top of `c3d006a`. They fix chess and TT
correctness, add an exact generated KPK draw table, fuse NNUE accumulator
updates, tighten training-data isolation, and add regression tests. No runtime
dependency was added. Classical evaluation remains the default; the bundled
NNUE model is unchanged.

| Change / check | Measured result |
| --- | --- |
| Chess correctness | en passant legality/hash, strict FEN validation, repetition/root draw, fifty-move/null history, stalemate in quiescence, underpromotions |
| TT | full 64-bit key check, halfmove-clock guard, evaluator/blend invalidation, `hashMb` 13/26/52, generation aging |
| NNUE accumulator | fixed-depth-6 paired median **260.5 -> 235.4 ms (1.11x)** with identical nodes, calls and PVs (earlier noisy run 363.4 -> 250.4 ms); 507/507 reference checks |
| Tactics (`bun run tactics`, depth 5) | baseline **13/14**, final **14/14**; 8,303 nodes vs 88,726 baseline |
| Unit/integration tests | **78/78** (2 files; 52 original + 26 new) |
| Perft / verify | deep perft 30 cases + 6,723 restore checks pass; 300 random games / 20,772 positions and 80 NNUE games / 4,738 positions, 0 errors |
| Playing strength | no gain shown: 100-game A/B was 47.0% vs `c3d006a` at 100 ms (pre-final pass) and 47.0% at fixed depth 3; final small checks were 12/2/2 games and are not informative |
| NNUE pilots | two pilot models trained on Horizon depth-3 labels (5,181 dev / 1,636 holdout) had worse RMSE and were rejected; bundled model unchanged |

Full details and all sample sizes are in [REPORT.md](REPORT.md). The older
tables below are retained as history.

### December 21, 2026 (previous round)

Measured with the final build of this round (on top of commit `c97ac31`), 48 or 96 games per match, both colours, 2 shards. The Stockfish matches use Stockfish 19 at 250 ms per move with Horizon's default depth cap of 12 (`HORIZON_DEPTH=12`). The A/B and NNUE matches use 100 ms per move with no depth cap:

| Match | Score | W-D-L | Notes |
| ----- | ----- | ----- | ----- |
| A/B vs commit `c97ac31` (96 games) | **48/96 = 50.0% ±5.1%** | 24-48-24 | avg depth 12.32 vs 12.22; 127,916 vs 122,325 nodes/move |
| Stockfish 19, strength dial 2900 (48 games) | **14.5/48 = 30.2% ±6.6%** | 1-27-20 | Horizon depth 11.5-11.6; about 159-169k nodes/move |
| Full-strength Stockfish 19 (48 games) | **2.5/48 = 5.2% ±3.2%** | 0-5-43 | Horizon depth 11.5; 171-178k nodes/move |
| Old bundled NNUE (`horizon-nnue-v3-distill-h128`) vs classical (100 ms, 48 games) | **13/48 = 27.1% ±6.4%** | 2-22-24 | Audit-round baseline; depth 10.72 vs 11.74 |
| NNUE 2.0 blend 0.5 vs old bundled NNUE (100 ms, 48 games) | **34.5/48 = 71.9% ±6.5%** | 22-25-1 | New bundled model + classical blend; depth 9.6 vs 8.9 |
| NNUE 2.0 blend 0.5 vs classical (fixed depth 6, 48 games) | **27.5/48 = 57.3% ±7.1%** | 14-27-7 | Equal depth; better move choice |
| NNUE 2.0 blend 0.5 vs classical (100 ms, 48 games) | **20.5/48 = 42.7% ±7.1%** | 4-33-11 | Slower eval: depth 9.8 vs 11.5 |
| NNUE 2.0 pure vs old bundled NNUE (fixed depth 6, 48 games) | **15.5/48 = 32.3% ±6.8%** | 4-23-21 | Pure new model plays worse at equal depth |

Uncertainty is one standard error, `sqrt(p * (1 - p) / n)`. The NNUE 2.0 matches used 24 openings (48 distinct opening-colour pairs split across two shards); the harness now has 48 openings (96 distinct pairs). Earlier matches use 12 openings with the second shard repeating the first shard's 24 pairs, so their standard errors are slightly optimistic. The A/B baseline is the engine at commit `c97ac31` (`.anchors/horizon-baseline`). The NNUE 2.0 blend clearly beats the old bundled NNUE, but it is still weaker than classical at 100 ms; classical stays the default and NNUE stays optional.

What the numbers say:

- **A/B vs `c97ac31`:** 50.0% ±5.1% over 96 games. This build contains correctness fixes and exact speedups, not a new search or evaluation term. The match shows no playing-strength change; the gain is reliability and speed (about 5-6% more nodes per move in games).
- **Vs Stockfish 19, dial 2900:** 30.2% ±6.6%, mostly draws. This is in the same band as earlier rounds (28.1%-32.3%). On the rough assumption that Stockfish's `UCI_Elo` setting equals a real rating, this is about -147 Elo below 2900. The dial is not an exact rating scale, so treat that as a rough guide only.
- **Vs full-strength Stockfish 19:** 5.2% ±3.2%; all five draws were move-cap draws. Stockfish searched to depth 39.7 on average (Horizon 11.5). Horizon does not beat Stockfish. An Elo estimate is not meaningful at this score.
- **Benchmark:** `bun run benchmark` passes its tactic checks (including five fixed tactics: three mates, a promotion and winning a hanging rook) and reaches depth 13-14 in 1.5 s at about 1.0-1.1 million nodes/s on this VM (quiet machine; earlier rounds measured depth 13 at about 695k nodes/s on a noisy VM).
- **NNUE 2.0:** the reworked runtime, training pipeline and bundled model are more accurate against Stockfish static evaluation on the disjoint holdout (RMSE 205.8 pure / 199.6 blended vs 215.1 classical and 222.0 old bundled; the holdout also guided model choice, so accuracy is exploratory). The new blend beats the old bundled NNUE 71.9% ±6.5% at 100 ms. Pure new NNUE still loses to classical, and the blend loses to classical at 100 ms (42.7%) because it is slower. Classical stays the default.

Logs: `.anchors/sf-results/final/` (audit round) and `.anchors/nnue2/logs/` + `.anchors/nnue2/matches/` (NNUE 2.0 round). Full reports: [REPORT.md](REPORT.md), [NNUE_AUDIT.md](NNUE_AUDIT.md), [NNUE_ARCHITECTURE.md](NNUE_ARCHITECTURE.md), [NNUE_TRAINING_REPORT.md](NNUE_TRAINING_REPORT.md), [NNUE_BENCHMARKS.md](NNUE_BENCHMARKS.md), [NNUE_MATCH_RESULTS.md](NNUE_MATCH_RESULTS.md).

## NNUE 2.0 round (December 21, 2026)

This round reworked the optional neural evaluation, its training pipeline and its validation. All engine code is original; Stockfish 19 was used offline only as a numeric teacher and test opponent (binary and data in the ignored `.anchors/` folder, never committed or shipped).

- **Runtime:** version 3 models with 16 or 64 own-king buckets (versions 1 and 2 still load), accumulator stride = hidden size, undo slots sized `2 * hidden`, exact 2^18-entry NNUE evaluation cache (3 MiB, cleared on model install), residual model support (`classical + scale * network`), model metadata can carry a recommended default `blend`, and `nnueStatus()` reports version, buckets, hidden, blend and residual scale.
- **Data and training:** 403,504 Stockfish 19 static-evaluation labels and 368,996 depth-8 search labels over 4,755 and 4,027 games. Static labels proved better for this small network. Added mirror augmentation, Huber loss, balanced-position weighting, early stopping with patience, selectable validation metric, dataset statistics, and band metrics (<100 / 100-400 / >=400 cp).
- **Bundled model:** `horizon-nnue-v4-static-b6-h32` (version 2, 6 king buckets, hidden 32, 147,488 int8 weights, 196,652 base64 chars, checksum 3539831071, 352,144 training samples, `blend: 0.5` default). Disjoint-holdout RMSE against Stockfish static (14,253 positions; 2,203 overlapping FENs removed): 205.8 pure, 199.6 at blend 0.5, vs 215.1 classical and 222.0 old bundled. The old bundled model was `horizon-nnue-v3-distill-h128`.
- **Speed:** the new bundled model runs at about 0.65x classical nodes per second (0.64-0.67x across runs; old bundled: 0.41-0.43x). The runtime rewrite alone showed no clear speed advantage over the old runtime in paired tests; the gain comes from hidden 32 and the exact cache (repeated evaluation 7.5x faster in a microbench).
- **Matches:** 48 games, both colours, 24 openings used in these matches (harness now has 48 openings for 96-game runs). New blend 0.5 vs old bundled NNUE at 100 ms: **71.9% ±6.5%** (22-25-1). New blend vs classical: 57.3% ±7.1% at fixed depth 6, 42.7% ±7.1% at 100 ms (depth 9.8 vs 11.5). Pure new model vs classical at fixed depth 7: 20.8% ±5.9% (effective ±8.3% with 24 duplicated pairs); pure new vs old bundled at fixed depth 6: 32.3%. Residual model vs classical at fixed depth 6: 39.6%. NNUE stays optional and classical stays the default.
- **Checks:** 52 unit tests, `bun run typecheck`, `bun run verify`, `bun run perft`, `bun run benchmark`, and `bun scripts/nnue-validate.mjs` all pass. Validation covers metadata/corruption, 512 bucket-geometry cases (1/6/16/64 buckets), runtime-vs-reference inference (507 positions, 0 mismatches), accumulator consistency through castling/en passant/promotions/null moves/unmake, antisymmetry, colour reversal, cache exactness and clearing, fallback, float-vs-int checkpoint (delta 0.16 cp) and synthetic v1/v2/v3 models with 1/6/16/64 buckets.
- **Scripts:** `scripts/nnue-core.mjs`, `nnue-train.mjs`, `nnue-export.mjs`, `nnue-validate.mjs` updated; new `scripts/nnue-eval.mjs` (disjoint-holdout evaluation), `nnue-speed.mjs` (paired speed benchmark), `nnue-sf-label.mjs`, `nnue-sf-data.mjs`, `nnue-engine-server.mjs`, `nnue-match.mjs`.
- **Audit note:** an independent audit found exact-FEN overlap between the original holdout and training (2,203/16,456 static positions, 13.4%) and that the holdout also guided model/blend choice. Final accuracy numbers use the disjoint subset via `scripts/nnue-eval.mjs` and are exploratory; match results are unaffected. The audit also led to fixes: `nnueKingBucket(..., 1)` now returns 0, the trainer evaluates the full validation split by default (`--val-cap 0`; old runs used 20,000 samples), the match harness has 48 openings, and doc numbers for validation agreement and two match rows were corrected.

Details: [NNUE_AUDIT.md](NNUE_AUDIT.md), [NNUE_ARCHITECTURE.md](NNUE_ARCHITECTURE.md), [NNUE_TRAINING_REPORT.md](NNUE_TRAINING_REPORT.md), [NNUE_BENCHMARKS.md](NNUE_BENCHMARKS.md), [NNUE_MATCH_RESULTS.md](NNUE_MATCH_RESULTS.md).

## Audit round: complete audit, hash fix, exact caches, NNUE v2

The task was a complete audit and next-level improvement pass over the engine. No chess book was supplied or found in the workspace, so no book was analysed. Changes were made one at a time and kept only when tests passed and measurements supported them.

Audit findings and fixes that were kept:

- **Zobrist hash had only 32 effective bits (fixed).** `makeRng` used xorshift32 for both halves of the 64-bit key. Xorshift32 is linear over GF(2) and both generators ran in lockstep, so a combination of keys that cancelled in the low half also cancelled in the high half. A real collision was found: `r3k2r/p1ppqpb1/bn2p1p1/3PN3/1p2P1n1/2N4p/PPPBBPPP/R4K1R b kq - 1 2` and `r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/1P1BPN2/P2NQPPP/R1B2RK1 b - - 0 9` had the same 64-bit key. The generator is now a counter passed through a non-linear murmur3-style bit mixer for each half. The collision pair now differs, a unit test checks it plus deterministic random playouts (0 false collisions), and fixed-depth search results are unchanged apart from placement effects from the new keys.
- **Exact classical evaluation cache.** `evaluateClassical` now uses a direct-mapped cache of 2^18 entries (3 MiB: two 32-bit keys and one 32-bit score per entry). The classical score depends only on the position, so cached values are exact; NNUE scores are never cached. `evaluateClassicalFresh` and `evalCacheHas` are exported for tests, and a unit test checks cached versus fresh scores through moves and unmake.
- **Insufficient-material cache.** `isDrawByRule()` recomputed the dead-position test at every node. The result is now cached in `Board` and invalidated only on a capture or promotion, saved and restored through `makeMove`/`unmakeMove`, and reset in `loadFen`. A unit test checks the capture sequence.
- **NNUE version 2 (king buckets) support, faster runtime, refreshed model.** `nnue.ts`, `board.ts` and the training scripts now support 6 own-king buckets (version 1 models still load). Accumulators are rebuilt for a perspective when its king changes bucket; save/restore and inference are faster. The bundled model was retrained (`horizon-nnue-v3-distill-h128`): it generalizes slightly better than the old `horizon-nnue-v2-distill-h128` on 17,963 unseen positions (RMSE 54.35 vs 54.99 cp). See the NNUE section below.
- **Testing system.** Unit tests grew from 42 to 47 (Zobrist keys, eval cache exactness, insufficient-material cache, NNUE/classical cache isolation, synthetic king-bucket accumulator test with king walk, castling, loadFen/setPosition, random playouts and unmake). Two reproducible verification scripts are now committed: `scripts/perft.mjs` (deep perft + make/unmake restore checks) and `scripts/verify.mjs` (random playouts against chess.js, hash consistency, eval mirror symmetry, make/unmake, and NNUE accumulator consistency). `scripts/nnue-validate.mjs` now also validates a synthetic version 2 king-bucket model, checks the bucket geometry against the trainer reference on all 128 king squares, and runs random playouts under the version 2 model. `scripts/benchmark-engine.mjs` gained a fixed tactical suite.
- **Rejected and removed:** connected passed pawns + rook behind passed pawn evaluation terms (48-game A/B: 22.5/48 = 46.9% ±7.2%, W-D-L 11-23-14; reverted); storing static eval in the transposition table (4 MiB; paired benchmark 1.028x median / 0.988x min; reverted); starting the repetition loop at distance 4 (changed fixed-depth search results; reverted); king-bucket networks (much worse validation and holdout error; not bundled).

Speed measurements (fixed depth 8 on 8 positions, current vs `c97ac31` baseline):

- Warm repeated benchmark (`.anchors/round4/fixed-bench.mjs`, 7 paired rounds, eval cache already warm): median 191 -> 142 ms (1.35x), min 173 -> 137 ms (1.26x). Best move, score and PV were identical on all 8 positions; node counts differed slightly on 6 of 8 (-2 to +57 nodes per position, 199,297 -> 199,407 total, +0.06%) because the new Zobrist keys change TT replacement. An earlier run under VM load measured 1.17-1.18x.
- Cold single-search benchmark (one fresh process per run, 8 positions): median 280.3 -> 264.6 ms (about 1.06x), min 270.1 -> 255.3 ms; nodes 199,297 -> 199,407. In games at 100 ms per move the new build averaged 127,916 nodes/move vs 122,325 (+4.6%) and 12.32 vs 12.22 plies. The warm number is higher because repeated searches over the same positions hit the evaluation cache; the cold number and the match agree on about a 5-6% effective gain.
- NNUE runtime with the same weights: median 619 -> 483 ms (1.28x), min 592 -> 456 ms (1.30x) at fixed depth 8 on 4 positions.

Memory: the transposition table is still 2^21 entries (about 27 MB); the evaluation cache adds 3 MiB. No new dependencies or assets were added.

## Neural evaluation (NNUE, optional, off by default)

`src/lib/horizon/nnue.ts` and `nnue_weights.ts` hold an original NNUE-style evaluation. NNUE is optional; classical stays the default.

- **Inputs and versions:** 768 half-relative piece-square inputs per perspective (6 piece types x 2 colours x 64 squares, rank-flipped for the black perspective), one clipped-ReLU hidden layer (up to 128 units, clamp 2.0), shared integer output layer, antisymmetric score `out(stm) - out(enemy)`. Version 1 has 1 own-king bucket; version 2 has 6 own-king buckets; version 3 has 16 or 64 own-king buckets (exact own-king square). The own-king bucket selects the first-layer weights, and a king move that changes bucket rebuilds that perspective's accumulator.
- **Accumulators and cache:** accumulator stride equals the model's hidden size (`Int16Array`, two perspectives); undo slots are `MAX_HISTORY * 2 * hidden`. A monotonic generation counter refreshes stale boards when NNUE is toggled or a model is installed. `nnueEvaluate` keeps a direct-mapped exact 2^18-entry cache (3 MiB) keyed by the full Zobrist pair; it is cleared when a model is installed. The classical cache is separate.
- **Quantization:** int8 weights (QA=32, QB=128), int16 accumulators, integer inference only. Score in cp = symmetric round(out * 25 / 1024), clamped to +-32000.
- **Model file and metadata:** base64 weights + metadata: version, name, hidden, buckets, checksum (FNV-1a), plus optional teacher, description, trainedSamples, valRmse, quantization, residual scale and recommended default `blend` (0 < blend <= 1). `decodeNnueModel` validates metadata, dimensions, base64 and checksum; any failure disables NNUE and the classical evaluation is used. `installNnueModel` applies the model's default blend, overwriting any earlier user-set blend. `setNnueBlend(w)` mixes classical and NNUE: `w = 1` is pure NNUE, `w = 0` is pure classical. Models with `residual > 0` predict a correction added to the classical score: `classical + residual * w * network`.
- **Bundled model `horizon-nnue-v4-static-b6-h32`:** version 2, 6 king buckets, hidden 32, 147,488 int8 weights (196,652 base64 chars, checksum 3539831071), teacher "Stockfish 19 static evaluation (eval command)", 390,870 kept samples (352,144 train / 38,726 val by whole game), best epoch 10, trainer int val RMSE 180.92 on the 20,000-sample validation subset used by the old trainer default, export re-measured val RMSE 178.91 on the full validation split, metadata default `blend: 0.5`. The previous bundled model was `horizon-nnue-v3-distill-h128` (version 1, hidden 128, 98,432 weights, 131,244 base64 chars, checksum 402487196).
- **Accuracy on the disjoint holdout** (14,253 positions from 178 games; 2,203 of 16,456 FENs removed because they also appear in training files; Stockfish 19 static labels; RMSE / MAE in cp). The holdout also guided model and blend choice, so treat these numbers as exploratory:

| Evaluator | Overall RMSE / MAE | Quiet `<150` RMSE / MAE |
| --- | --- | --- |
| Classical HCE | 215.1 / 156.8 | 117.2 / 76.1 |
| Old bundled `horizon-nnue-v3-distill-h128` | 222.0 / 163.8 | 125.1 / 84.2 |
| Static b6-h32, pure (bundled) | 205.8 / 153.9 | 120.8 / 86.1 |
| **Static b6-h32, blend 0.5 (bundled default)** | **199.6 / 147.7** | 110.0 / 73.5 |
| Residual b6-h32, classical + 0.75*residual | 202.9 / 150.0 | 105.8 / 70.1 |
| Weighted b6-h32, pure | 242.9 / 178.0 | 96.1 / 71.9 |

Pure static NNUE is better overall and at large advantages but slightly worse than classical in quiet positions. Blending with classical or training a residual fixes the quiet band. A 1-ply move-choice test against Stockfish static on 395 game positions (uncommitted dev script; exploratory) gave classical mean regret 82.7 cp; blend 0.5 gave 81.1 cp (fewer blunders, 28.1% vs 30.9%); old bundled gave 91.8 cp. Static RMSE alone does not fully predict playing strength.

- **Play matches (two-process harness, both colours):**
  - New blend 0.5 vs old bundled NNUE, 100 ms, 48 games: **34.5/48 = 71.9% ±6.5%** (22-25-1; depth 9.6 vs 8.9; 52k vs 39k nodes/move). Clear win for the new configuration.
  - New blend 0.5 vs classical, fixed depth 6, 48 games: **27.5/48 = 57.3% ±7.1%** (14-27-7). Better at equal depth.
  - New blend 0.5 vs classical, 100 ms, 48 games: **20.5/48 = 42.7% ±7.1%** (4-33-11; depth 9.8 vs 11.5; ~0.54x NPS). Slower evaluation costs about 1.7 plies.
  - Pure new model vs classical, fixed depth 7, 48 games: **10/48 = 20.8% ±5.9%** (2-16-30; duplicated-opening sample, 24 distinct pairs, effective SE about ±8.3%). Pure new model vs old bundled, fixed depth 6, 48 games: **15.5/48 = 32.3% ±6.8%** (4-23-21). Pure static NNUE plays worse than the old bundled model at equal depth.
  - Residual b6-h32 (scale 0.75) vs classical, fixed depth 6, 48 games: **19/48 = 39.6% ±7.1%** (8-22-18).
  - Old bundled NNUE vs classical, 100 ms, 48 games (audit-round baseline): **13/48 = 27.1% ±6.4%** (2-22-24).
  - Conclusion: NNUE 2.0 is a clear improvement over the old bundled NNUE and a good hybrid at equal depth, but it does not beat classical at 100 ms. Classical stays the default; NNUE stays optional.
- **Speed:** fixed depth 8, four positions, 3 rounds, reproduced with `bun scripts/nnue-speed.mjs`. New bundled model runs at about 0.65x classical NPS (0.64-0.67x across runs) vs 0.41-0.43x for the old bundled model (hidden 128). The runtime rewrite alone showed no clear speed gain over the old runtime in paired tests; the NNUE cache speeds repeated evaluation about 7.5x in a microbench. See [NNUE_BENCHMARKS.md](NNUE_BENCHMARKS.md).
- **Validation (`bun scripts/nnue-validate.mjs --val .anchors/nnue2/data/holdout-static.jsonl --run-dir .anchors/nnue2/run-static-b6-h32`):** all checks pass. Runtime inference equals the trainer reference on 507 positions (0 mismatches); accumulators match full refresh over 210 positions and 360 synthetic bucket-model playout moves (maxDiff 0); antisymmetry and colour reversal on 507 positions (0 violations); cache exactness and clearing; corrupted/wrong models rejected and fallback verified; bucket geometry on 512 king-square cases (1/6/16/64 buckets, including the 1-bucket always-0 contract); synthetic models with 1, 6, 16 and 64 buckets; integer-vs-float checkpoint delta 0.16 cp; agreement with classical on 500 holdout positions at pure NNUE: RMSE 137.68, MAE 99.64, bias -9.42, max 673 cp.
- **Independent experiment branch (`arena/dd9725f8-horizon`, PR #7):** `scripts/nnue-arena.mjs` adds an in-process paired match runner (per-side candidate weights via `A_MODEL`/`B_MODEL`, fixed-time or fixed-depth; the transposition table is cleared per search — sharing one TT across different eval functions silently returns the other side's move/score, verified experimentally) and `scripts/nnue-label.mjs` labels generated positions with an external engine (dev-only, numeric labels only). `searchPosition` also accepts `nnueBlend` (classical weight 0..1), translated to the runtime's NNUE-weight blend convention at the search boundary. `NNUE_EXPERIMENTS.md` records a separate 43,319-position experiment series (absolute vs king-bucket features at 42k scale, external-teacher labels, blends, fixed-depth strength/speed decomposition); its conclusions agree with the defaults above — classical stays the default and NNUE remains optional until inference speed closes the remaining depth gap.

Training pipeline (Bun scripts; data, checkpoints and match logs live in ignored `.anchors/`, never committed):

- `scripts/nnue-core.mjs` — shared features (1/6/16/64 king buckets), `kingBucket`, `mirrorFen`, float/integer reference inference, quantization, checksum, encode and model renderer.
- `scripts/nnue-train.mjs` — cleaning, network-equivalent feature dedupe (mirror policy aware), required unique game ids and teacher labels, game-level split, Adam + cosine LR, MSE or Huber loss, mirror augmentation, balanced-position sample weights, early stopping with patience, selectable validation metric, band metrics, checkpoints, teacher/blend metadata, `dataset.json`; evaluates the full validation split by default (`--val-cap N` caps it; old runs used 20,000 samples).
- `scripts/nnue-export.mjs` — quantizes a checkpoint and writes a model module; metadata includes teacher, samples, val RMSE, quantization, optional residual scale and recommended `blend`.
- `scripts/nnue-validate.mjs` — validation, reference agreement, accumulators, cache, fallback, synthetic v1/v2/v3 models, float-vs-int check, speed.
- `scripts/nnue-eval.mjs` — holdout accuracy evaluation; requires development files via `--train`, rejects reused game ids, drops network-equivalent positions, reports dropped/kept counts and evaluates classical/models/blends/residual scales with RMSE/MAE/bias/sign/bands/quiet band.
- `scripts/nnue-speed.mjs` — paired fixed-depth speed benchmark (classical and model specs) with make/unmake microbench.
- `scripts/nnue-sf-label.mjs`, `scripts/nnue-sf-data.mjs` — development helpers for Stockfish-labelled datasets (numeric labels only; Stockfish binary stays in `.anchors/`).
- `scripts/nnue-engine-server.mjs`, `scripts/nnue-match.mjs` — two-process match harness (`CAND`/`OPP` = `classical`, `nnue`, `nnue:<model.ts>`; `TIME_MS` or `DEPTH`; `CAND_BLEND`/`OPP_BLEND`; `GAMES`, `SHARD`, `SHARDS`, `MAX_PLIES`, `OUT`; 50 distinct openings = 100 opening-colour pairs).

## Previous rounds (kept for history)

- Round 3 (commit `c97ac31`, `0480f6a`): correctness fixes (en passant, dead positions, fifty-move vs checkmate, PV tails, clock fallback scores, LMR history slot), clock time management (`time.ts`), exact speedups (check status passed down, shift in king danger, shared search buffers, cached NNUE flag), 42 tests. A/B vs the previous engine: 47.9% and 54.2% (pooled 51.0%); vs Stockfish 19 dial 2900: 32.3% fresh (pooled 30.2%); vs full strength: 6.3% fresh (pooled 5.2%).
- Round 2 (`9917daa`): two evaluation bug fixes (inverted king-attack sign, missing NW/SE king-zone squares), search state fixes, and exact speedups (quiescence SEE pre-filter, faster `isSquareAttacked`, inlined popcount, about 4-5% faster at fixed depth). The bug-fix build scored 62.5% against `9917daa`.
- Earlier rounds: bitboard rewrite, LMR start move, passed-pawn king proximity, NNUE subsystem and training pipeline built and validated. Full history and rejected experiments: `AGENTS.md`.

Tested and removed across rounds: continuation history (50.0%), piece "threats" eval terms (46.9%), losing-capture demotion (pooled 48.4%, 9% slower), LMR coefficient 0.65 -> 0.80 (53.1%), check-preserving futility/LMP pruning (49.0%), transposition table 2^22 entries (45.8%), bulk-mask evaluator rewrite (0.92x speed), king-distance lookup table (0.96x).

## Opening play

There is no opening book. Horizon plays openings from its search and evaluation (piece-square tables, center control, development, king safety). It works fully offline and needs no network or paid service. No book was added because no independent, legally usable book was supplied; a small book has no measured strength evidence here, and fixed-time-per-move matches would not show its main benefit (saving time on the clock). The engine stays small and independent.

## Endgame strength

Endgame knowledge is part of the classical evaluation: endgame piece-square tables (king activity), passed-pawn bonuses with king proximity, and the dead-position rule. The search finds basic mates (K+R vs K, K+Q vs K, K+Q vs K+R tests). There are no endgame tablebases; adding them would be a large dependency and is not proven worth it for the browser build.

## Features

- Bitboard board (64 squares, two 32-bit halves per bitboard), precomputed attack and ray tables, independent 64-bit Zobrist hashing (an ep square is hashed only when a legal en-passant capture exists; counter + non-linear mixer per key half), strict FEN validation, legal move generation, castling, en passant, underpromotion, repetition and draw detection (fifty-move rule, dead positions), make/unmake with full state restore.
- Tapered classical evaluation: material, piece-square tables, passed/doubled/isolated/connected pawns, pawn threats, knight outposts, bishop pair, mobility, rook files and seventh rank, king shield, king-attack units, passed-pawn king proximity, tempo. Exact direct-mapped evaluation cache (2^18 entries); cached insufficient-material test.
- Search: iterative deepening alpha-beta, aspiration windows, principal variation search, MultiPV, a transposition table shared across moves (default 26 MiB, 13 bytes/slot, selectable with `hashMb` 13/26/52; full 64-bit key and halfmove-clock guard), null-move pruning, reverse futility pruning, razoring, futility and late-move pruning, static exchange evaluation, late-move reductions, killer/history/countermove ordering, quiescence search with stalemate guard and transposition table, check extension.
- Time management: fixed time per move or clock time with increment and optional moves-to-go; always returns a completed legal best move.
- Optional NNUE evaluation (off by default): versions 1, 2 (6 king buckets) and 3 (16 or 64 king buckets), fused incremental accumulator frames, lazy exact 2^18 NNUE cache, quantized integer inference, residual models, model metadata with default blend, validated model loading.
- Runs in a browser Web Worker (`src/lib/horizon/worker.ts`; wrapper and types in `src/lib/engine.ts`).

## Files

- `src/lib/horizon/board.ts` — bitboard board, move generation, hash, repetition and draw rules, insufficient-material cache, NNUE accumulator hooks.
- `src/lib/horizon/tables.ts` — material and piece-square tables.
- `src/lib/horizon/eval.ts` — classical position scoring, exact evaluation cache, exact KPK draw probe, NNUE/classical switch.
- `src/lib/horizon/kpk_data.ts` — generated 24 KiB exact KPK draw bitset (built and checked by `scripts/kpk.mjs`).
- `src/lib/horizon/nnue.ts` — NNUE features (1/6/16/64 king buckets), model validation, accumulators, exact cache, integer inference, residual and blend support.
- `src/lib/horizon/nnue_weights.ts` — bundled quantized model `horizon-nnue-v4-static-b6-h32` (generated by the training pipeline).
- `src/lib/horizon/search.ts` — transposition table, static exchange evaluation and search.
- `src/lib/horizon/time.ts` — move-time allocation from a fixed limit or clock + increment.
- `src/lib/horizon/worker.ts` — browser Web Worker entry point.
- `src/lib/horizon/horizon.test.ts` — original engine tests (52, including the Web Worker message protocol, stale-accumulator refresh, rules edge cases, evaluation symmetry, Zobrist keys, eval cache, insufficient-material cache, NNUE/classical cache isolation, king-bucket accumulators, 16-bucket version 3, NNUE cache, residual models, metadata blend and time allocation).
- `src/lib/horizon/regression.test.ts` — 26 regression tests for FEN/EP/repetition, TT key/clock guards, stalemate/underpromotion, KPK, timeout restore, NNUE cache isolation and worker cancellation.
- `src/lib/engine.ts` — worker wrapper and result/option types.
- `scripts/benchmark-engine.mjs` — quick tactical suite (mates, promotion, hanging piece, opening search) and speed check.
- `scripts/verify.mjs` — random playouts vs chess.js (legal moves, hash, eval symmetry, make/unmake) and NNUE accumulator check.
- `scripts/perft.mjs` — deep perft on standard positions with make/unmake restore checks.
- `scripts/kpk.mjs` — builds and verifies the exact KPK draw bitset.
- `scripts/tactics.mjs` — 14-position fixed-depth tactical suite with legal PV verification.
- `scripts/compare-engine.mjs` — paired fixed-depth speed/output comparison of two engine copies.
- `scripts/match-summary.mjs` — shard-combining summary with pair-aware intervals.
- `scripts/openings.mjs` — 50 distinct opening positions shared by the match harnesses.
- `scripts/nnue-check-run.mjs` — verifies a trained run's splits, labels and exported models.
- `scripts/nnue-core.mjs`, `scripts/nnue-data.mjs`, `scripts/nnue-train.mjs`, `scripts/nnue-export.mjs`, `scripts/nnue-validate.mjs` — NNUE training pipeline (1/6/16/64 buckets, mirror, Huber, balanced weights, early stopping).
- `scripts/nnue-eval.mjs`, `scripts/nnue-speed.mjs` — reproducible disjoint-holdout accuracy evaluation and paired speed benchmark.
- `scripts/nnue-sf-label.mjs`, `scripts/nnue-sf-data.mjs`, `scripts/nnue-engine-server.mjs`, `scripts/nnue-match.mjs` — development helpers for Stockfish labels, Stockfish self-play data and two-process NNUE matches.
- `NNUE_AUDIT.md`, `NNUE_ARCHITECTURE.md`, `NNUE_TRAINING_REPORT.md`, `NNUE_BENCHMARKS.md`, `NNUE_MATCH_RESULTS.md` — NNUE 2.0 audit, design, training, speed and match reports.
- `scripts/sf-arena.mjs` — match runner against Stockfish 19 (development only).
- `scripts/ab-arena.mjs` — A/B match runner against a saved engine copy (development only).
- `scripts/snapshot-baseline.sh` — saves the current engine into `.anchors/horizon-baseline/` for an A/B match.
- `REPORT.md` — this round's technical report: audit, changes, NNUE comparison, matches, speed, checks.

## Run

Needs [Bun](https://bun.sh) for the scripts.

```sh
bun install
bun run test          # engine tests (78)
bun run typecheck     # TypeScript check
bun run benchmark     # tactic and speed check
bun run tactics       # 14-position tactical suite
bun run kpk           # verify the generated KPK table
bun run verify        # random-play verification vs chess.js + NNUE accumulators
bun run perft         # deep perft (PERFT_DEEP=1 for depth 5 on startpos and position 3)
bun scripts/nnue-validate.mjs --val .anchors/nnue2/data/holdout-static.jsonl \
  --run-dir .anchors/nnue2/run-static-b6-h32   # NNUE validation checks
```

Search options:

```ts
// Fixed time per move (takes priority over clock fields):
searchPosition(fen, { movetime: 250, depth: 64 });
// Clock time with increment (movetime is optional):
searchPosition(fen, { wtime: 60000, btime: 60000, winc: 100, binc: 100, depth: 64 });
```

## Testing and benchmark methodology

- Unit tests (`src/lib/horizon/horizon.test.ts`) are small, deterministic checks for rules, evaluation terms, search tactics, NNUE state and the worker protocol.
- Perft (`scripts/perft.mjs`): the engine's legal move generator is checked against the standard reference counts: start position, Kiwipete, position 3 (ep/pins), position 4 and its mirror (promotions/castling), position 5, and position 6, up to depth 4, and depth 5 on the start position and position 3 (`PERFT_DEEP=1`). `makeMove`/`unmakeMove` is checked for exact state restore at every leaf (6,723 checks, 0 errors).
- Independent move-generation check (`scripts/verify.mjs`): 300 random games against chess.js (20,772 positions) compare the full legal move lists, the incremental hash against a full recompute and a fresh `Board(fen)`, mirror symmetry of the classical evaluation, and make/unmake state restore. A second pass with NNUE enabled plays 80 random games (4,738 positions) and checks the accumulators against a full refresh and a fresh board.
- Benchmark: a fixed-depth search (node count and best move) or a fixed-time search (depth and nodes per second), plus a fixed tactical suite: mate in one, hanging queen, back-rank mate, Scholar's mate, queen mate on f7, promote to win, win the hanging rook. Because this VM is shared and noisy, speed comparisons use paired interleaved runs that alternate which build goes first, and exact changes must keep the best moves, scores and PVs identical. Warm repeated-position benchmarks overstate the evaluation-cache gain for real games; cold single-search benchmarks and match node counts give the in-game rate.
- Matches: `scripts/ab-arena.mjs` plays paired openings with both colours against a saved snapshot at equal time per move; `scripts/sf-arena.mjs` plays against Stockfish 19 with a fixed time per move. Scores are reported with one standard error and the number of games.

## Strength testing against Stockfish

Stockfish is for testing only. Do not commit, publish or ship it. Keep its binary and all match files in the ignored `.anchors/` folder.

Download Stockfish 19 (Linux x86-64) into `.anchors/stockfish/`:

```sh
mkdir -p .anchors/stockfish .anchors/sf-results
cd .anchors/stockfish
curl -L -o sf.tar.gz https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz
tar xzf sf.tar.gz
cd ../..
```

The match script expects the binary at `.anchors/stockfish/stockfish/stockfish-linux-x86-64-universal` (or set `SF_PATH`).

Match against Stockfish with its strength dial (`SF_UNLIMITED=1` for full strength). Run shards in parallel, then add up the `score` fields in the JSON files:

```sh
SF_ELO=2900 TIME_MS=250 GAMES=48 SHARD=0 SHARDS=2 \
  OUT=.anchors/sf-results/elo2900-s0.json bun scripts/sf-arena.mjs
```

Knobs: `TIME_MS` (time per move, default 500), `HORIZON_MS` (default `TIME_MS`), `HORIZON_DEPTH` (default 64), `HORIZON_MULTIPV` (default 1), `HORIZON_FRESH=1` (empty table every move; otherwise clear at each new game), `MAX_PLIES` (default 120), `SF_ELO`, `SF_UNLIMITED`, `SF_PATH`, `SF_THREADS`, `SF_HASH`, `GAMES`, `SHARD`, `SHARDS`, `OUT`. The runner uses the shared 50-opening list.

A/B match against a saved baseline copy:

```sh
bash scripts/snapshot-baseline.sh
TIME_MS=100 GAMES=48 SHARD=0 SHARDS=2 \
  OUT=.anchors/sf-results/ab-s0.json bun scripts/ab-arena.mjs
```

The printed score is for the current engine. Save the baseline before you change the engine. Knobs: `TIME_MS`, `DEPTH`, `GAMES`, `SHARD`, `SHARDS`, `MAX_PLIES`, `OUT`.

NNUE training example (datasets need Stockfish 19 in `.anchors/stockfish/`; use `scripts/nnue-data.mjs --mode distill` for classical labels without Stockfish):

```sh
# Label JSONL positions with Stockfish 19 static evaluation (numeric labels only)
bun scripts/nnue-sf-label.mjs --in .anchors/nnue2/data/static-s0.jsonl --out .anchors/nnue2/data/static-check.jsonl --static 1
# Train the bundled model (6 king buckets, hidden 32, static labels)
bun scripts/nnue-train.mjs --data .anchors/nnue2/data/static-s0.jsonl,.anchors/nnue2/data/static-s1.jsonl \
  --hidden 32 --buckets 6 --epochs 24 --batch 1024 --lr 0.025 --seed 11 --mirror 1 --patience 4 \
  --teacher "Stockfish 19 static evaluation (eval command)" --out-dir .anchors/nnue2/run-static-b6-h32
# Export with the validated default blend
bun scripts/nnue-export.mjs --run-dir .anchors/nnue2/run-static-b6-h32 \
  --out src/lib/horizon/nnue_weights.ts --name horizon-nnue-v4-static-b6-h32 --blend 0.5
# Two-process match: new blend vs old bundled NNUE at 100 ms per move
CAND=nnue CAND_BLEND=0.5 OPP=nnue:<path-to-old-model.ts> TIME_MS=100 GAMES=48 SHARDS=2 \
  OUT=.anchors/nnue2/matches/example.json bun scripts/nnue-match.mjs
```

Use `--buckets 1`, `6`, `16` or `64` (model versions 1, 2 and 3). `scripts/nnue-validate.mjs` takes `--val` and `--run-dir`; `--out` writes a JSON summary.

## Known limitations

- Horizon is still several plies shallower than full-strength Stockfish and its evaluation is much less accurate. It does not beat Stockfish.
- 48-game matches have about ±7% noise near 50%; most small changes cannot be proven with 48 games. Use 96+ games for small terms.
- No opening book, no endgame tablebases, no search threads (one browser worker, one search thread).
- NNUE is optional and off by default. The bundled model (`horizon-nnue-v4-static-b6-h32`, default blend 0.5 with classical) beats the old bundled NNUE (71.9% at 100 ms) and wins at equal depth against classical (57.3%), but the previous round lost to classical at 100 ms (42.7%) because it was slower. The December 22 pass made accumulator updates 1.11x-1.45x faster in isolated tests; no new strength proof exists yet.
- The transposition table stores a clamped halfmove clock and uses a cached score only when the clock matches, while the deeper fifty-move rule remains an approximation. The fifty-move rule is treated as a draw at halfmove 100 except when the last move is checkmate.
- The deadline check runs every 512 nodes, so a search can overshoot its deadline by a very small amount. The engine still returns its last completed legal move.
- The classical cache (3 MiB) is fixed module memory. The NNUE cache is allocated lazily on first NNUE evaluation (3 MiB). The transposition table defaults to 26 MiB and accepts `hashMb: 13` or `52` for low-memory or larger runs.

## Name and identifiers

The project is called HORIZON (normal text: Horizon). It was renamed from HS Engine, and the complete rename to HORIZON identifiers is done throughout the source, scripts and docs:

- the source folder is `src/lib/horizon/` and the test file is `src/lib/horizon/horizon.test.ts`; the search class is `HorizonSearch` and its options type is `HorizonAnalyzeOptions`;
- NNUE model ids use the `horizon-nnue-*` prefix (bundled model: `horizon-nnue-v4-static-b6-h32`; earlier models: `horizon-nnue-v1-distill-h128`, `horizon-nnue-v2-distill-h128`, `horizon-nnue-v3-distill-h128`) and trainer defaults use the same prefix;
- development harness tags use `HORIZON_*` environment knobs (`HORIZON_MS`, `HORIZON_DEPTH`, `HORIZON_MULTIPV`, `HORIZON_FRESH`), log labels `HORIZON_AVG`, `HORIZON(w)`, `HORIZON(b)`, the `"HORIZON no move"` reason string, and the baseline folder `.anchors/horizon-baseline`.

Backward compatibility, kept deliberately and marked `@deprecated` / legacy in the code:

- `HsSearch` and `HsAnalyzeOptions` remain as deprecated aliases in `src/lib/horizon/search.ts` for existing importers;
- `scripts/sf-arena.mjs` still accepts the legacy `HS_MS`, `HS_DEPTH`, `HS_MULTIPV` and `HS_FRESH` environment knobs when the `HORIZON_*` knob is unset;
- NNUE models exported under the previous `hs-nnue-*` names still decode (the model name is metadata, not covered by the checksum); the loader and the export/training encoder report them under the canonical `horizon-nnue-*` prefix. A unit test covers this.

Local (gitignored) artifacts: if you have pre-rename folders, move them once — this preserves all data: `mv .anchors/hs-baseline .anchors/horizon-baseline` and `mv .anchors/hs-v0 .anchors/horizon-v0`. Old match JSON files in `.anchors/` still use the old `hsMs`/`hsDepth`/`hsColor` keys; new runs write `horizonMs`/`horizonDepth`/`horizonColor`.

Product-facing text, comments, error messages, test suite names, docs and the package name (`horizon`, private) use Horizon.

## Rules for engine work

- All engine code must be our own. Never copy code from Stockfish or other engines.
- Maximum playing strength only. Do not make moves look human. Do not add the Maia model or a human-move layer.
- Change one thing at a time. Measure every change with real games (A/B and/or against Stockfish). Keep logs in `.anchors/`. If a change makes the engine weaker or shows no gain, remove it.
- Do not commit or push unless the user asks.
- Keep the engine able to run in a browser (TypeScript, Web Worker).
- Report scores and sample sizes, not guesses. Write in simple English with short sentences.

## Next steps toward the goal

1. Search depth and quality: Horizon still searches about 3.5 plies less deep than full-strength Stockfish at equal time. Profile after each change and validate search changes with 96+ game A/B matches (single changes only).
2. NNUE: the static-label blend is stronger than classical at equal depth (57.3% in 48 games at fixed depth 6) but loses at 100 ms (42.7%) because accumulator updates make it about half as fast. Next steps: fused or vectorized accumulator updates (WebAssembly SIMD), richer inputs (mobility/threats), more and deeper data, and a 96+ game 100 ms A/B before it can replace classical by default.
3. Evaluation accuracy: test one classical term at a time (for example king safety near open files, passed-pawn support, piece coordination) with 96+ games. Connected passed pawns and rook behind passed pawn were rejected this round (46.9% in 48 games).
4. Search experiments to test with care: candidate pruning/reduction tweaks beyond the ones already rejected, and better move ordering. Keep only changes that win repeated A/B matches.
5. Longer time controls and real clock + increment matches; consider adding the deep perft cases (depth 5 on startpos and position 3) to the default test run.

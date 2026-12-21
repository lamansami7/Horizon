# HORIZON

Horizon is an independent chess program written from scratch in TypeScript, built to pursue strong chess performance through efficient search, evaluation, and continuous testing.

It has its own bitboard board, move rules, position scoring, neural evaluation and search. No Stockfish code is used or copied. All engine code is our own. The goal is to make Horizon as strong as possible and to beat full-strength Stockfish. The engine runs in a browser Web Worker and in Bun for tests and matches.

This repo is for maximum playing strength only. The engine must play like a chess engine, not like a person. Human-like play (move sampling, the Maia model, level windows and slips) belongs to the separate chess-bot app and must not be added here.

## Status

Horizon does not beat full-strength Stockfish yet. Work is in progress.

Measured with the final build of this round (on top of commit `c97ac31`), 48 or 96 games per match, both colours, 2 shards. The Stockfish matches use Stockfish 19 at 250 ms per move with Horizon's default depth cap of 12 (`HS_DEPTH=12`). The A/B and NNUE matches use 100 ms per move with no depth cap:

| Match | Score | W-D-L | Notes |
| ----- | ----- | ----- | ----- |
| A/B vs commit `c97ac31` (96 games) | **48/96 = 50.0% ±5.1%** | 24-48-24 | avg depth 12.32 vs 12.22; 127,916 vs 122,325 nodes/move |
| Stockfish 19, strength dial 2900 (48 games) | **14.5/48 = 30.2% ±6.6%** | 1-27-20 | Horizon depth 11.5-11.6; about 159-169k nodes/move |
| Full-strength Stockfish 19 (48 games) | **2.5/48 = 5.2% ±3.2%** | 0-5-43 | Horizon depth 11.5; 171-178k nodes/move |
| Bundled NNUE vs classical, same engine (48 games) | **13/48 = 27.1% ±6.4%** | 2-22-24 | NNUE depth 10.72, 51k nodes/move |
| New NNUE model vs previous model (48 games) | **26.5/48 = 55.2% ±7.2%** | 12-29-7 | NNUE depth 10.27 vs 10.25 |

Uncertainty is one standard error, `sqrt(p * (1 - p) / n)`. Each 48-game match has 12 openings played twice with each colour (4 games per opening); the second shard repeats the first shard's 24 opening-colour pairs, so the standard errors are slightly optimistic. The A/B baseline is the engine at commit `c97ac31` (`.anchors/hs-baseline`). The fresh NNUE-vs-classical score is better than the 5/48 = 10.4% recorded for the old NNUE last round, but the build, model and VM load differ; NNUE is still far weaker than the classical evaluation and stays off by default.

What the numbers say:

- **A/B vs `c97ac31`:** 50.0% ±5.1% over 96 games. This build contains correctness fixes and exact speedups, not a new search or evaluation term. The match shows no playing-strength change; the gain is reliability and speed (about 5-6% more nodes per move in games).
- **Vs Stockfish 19, dial 2900:** 30.2% ±6.6%, mostly draws. This is in the same band as earlier rounds (28.1%-32.3%). On the rough assumption that Stockfish's `UCI_Elo` setting equals a real rating, this is about -147 Elo below 2900. The dial is not an exact rating scale, so treat that as a rough guide only.
- **Vs full-strength Stockfish 19:** 5.2% ±3.2%; all five draws were move-cap draws. Stockfish searched to depth 39.7 on average (Horizon 11.5). Horizon does not beat Stockfish. An Elo estimate is not meaningful at this score.
- **Benchmark:** `bun run benchmark` passes its tactic checks (including five fixed tactics: three mates, a promotion and winning a hanging rook) and reaches depth 13-14 in 1.5 s at about 1.0-1.1 million nodes/s on this VM (quiet machine; earlier rounds measured depth 13 at about 695k nodes/s on a noisy VM).

Logs: `.anchors/sf-results/final/` (this round) and `.anchors/sf-results/round4/` (previous round's fresh report). Full report with the audit and all checks: [REPORT.md](REPORT.md).

## This round: complete audit, hash fix, exact caches, NNUE v2

The task was a complete audit and next-level improvement pass over the engine. No chess book was supplied or found in the workspace, so no book was analysed. Changes were made one at a time and kept only when tests passed and measurements supported them.

Audit findings and fixes that were kept:

- **Zobrist hash had only 32 effective bits (fixed).** `makeRng` used xorshift32 for both halves of the 64-bit key. Xorshift32 is linear over GF(2) and both generators ran in lockstep, so a combination of keys that cancelled in the low half also cancelled in the high half. A real collision was found: `r3k2r/p1ppqpb1/bn2p1p1/3PN3/1p2P1n1/2N4p/PPPBBPPP/R4K1R b kq - 1 2` and `r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/1P1BPN2/P2NQPPP/R1B2RK1 b - - 0 9` had the same 64-bit key. The generator is now a counter passed through a non-linear murmur3-style bit mixer for each half. The collision pair now differs, a unit test checks it plus deterministic random playouts (0 false collisions), and fixed-depth search results are unchanged apart from placement effects from the new keys.
- **Exact classical evaluation cache.** `evaluateClassical` now uses a direct-mapped cache of 2^18 entries (3 MiB: two 32-bit keys and one 32-bit score per entry). The classical score depends only on the position, so cached values are exact; NNUE scores are never cached. `evaluateClassicalFresh` and `evalCacheHas` are exported for tests, and a unit test checks cached versus fresh scores through moves and unmake.
- **Insufficient-material cache.** `isDrawByRule()` recomputed the dead-position test at every node. The result is now cached in `Board` and invalidated only on a capture or promotion, saved and restored through `makeMove`/`unmakeMove`, and reset in `loadFen`. A unit test checks the capture sequence.
- **NNUE version 2 (king buckets) support, faster runtime, refreshed model.** `nnue.ts`, `board.ts` and the training scripts now support 6 own-king buckets (version 1 models still load). Accumulators are rebuilt for a perspective when its king changes bucket; save/restore and inference are faster. The bundled model was retrained (`hs-nnue-v3-distill-h128`): it generalizes slightly better than the old `hs-nnue-v2-distill-h128` on 17,963 unseen positions (RMSE 54.35 vs 54.99 cp). See the NNUE section below.
- **Testing system.** Unit tests grew from 42 to 47 (Zobrist keys, eval cache exactness, insufficient-material cache, NNUE/classical cache isolation, synthetic king-bucket accumulator test with king walk, castling, loadFen/setPosition, random playouts and unmake). Two reproducible verification scripts are now committed: `scripts/perft.mjs` (deep perft + make/unmake restore checks) and `scripts/verify.mjs` (random playouts against chess.js, hash consistency, eval mirror symmetry, make/unmake, and NNUE accumulator consistency). `scripts/nnue-validate.mjs` now also validates a synthetic version 2 king-bucket model, checks the bucket geometry against the trainer reference on all 128 king squares, and runs random playouts under the version 2 model. `scripts/benchmark-engine.mjs` gained a fixed tactical suite.
- **Rejected and removed:** connected passed pawns + rook behind passed pawn evaluation terms (48-game A/B: 22.5/48 = 46.9% ±7.2%, W-D-L 11-23-14; reverted); storing static eval in the transposition table (4 MiB; paired benchmark 1.028x median / 0.988x min; reverted); starting the repetition loop at distance 4 (changed fixed-depth search results; reverted); king-bucket networks (much worse validation and holdout error; not bundled).

Speed measurements (fixed depth 8 on 8 positions, current vs `c97ac31` baseline):

- Warm repeated benchmark (`.anchors/round4/fixed-bench.mjs`, 7 paired rounds, eval cache already warm): median 191 -> 142 ms (1.35x), min 173 -> 137 ms (1.26x). Best move, score and PV were identical on all 8 positions; node counts differed slightly on 6 of 8 (-2 to +57 nodes per position, 199,297 -> 199,407 total, +0.06%) because the new Zobrist keys change TT replacement. An earlier run under VM load measured 1.17-1.18x.
- Cold single-search benchmark (one fresh process per run, 8 positions): median 280.3 -> 264.6 ms (about 1.06x), min 270.1 -> 255.3 ms; nodes 199,297 -> 199,407. In games at 100 ms per move the new build averaged 127,916 nodes/move vs 122,325 (+4.6%) and 12.32 vs 12.22 plies. The warm number is higher because repeated searches over the same positions hit the evaluation cache; the cold number and the match agree on about a 5-6% effective gain.
- NNUE runtime with the same weights: median 619 -> 483 ms (1.28x), min 592 -> 456 ms (1.30x) at fixed depth 8 on 4 positions.

Memory: the transposition table is still 2^21 entries (about 27 MB); the evaluation cache adds 3 MiB. No new dependencies or assets were added.

## Neural evaluation (NNUE, optional, off by default)

`src/lib/hs/nnue.ts` and `nnue_weights.ts` hold an original NNUE-style evaluation:

- **Version 1 features:** 768 half-relative piece-square inputs per perspective (6 piece types x 2 colours x 64 squares, rank-flipped for the black perspective), one Int16 accumulator per perspective, one clipped-ReLU hidden layer (up to 128 units, clamp 2.0), shared integer output layer, antisymmetric score `out(stm) - out(enemy)`.
- **Version 2 (king buckets):** each perspective's 768 inputs are repeated for 6 own-king buckets (rank group: home two ranks vs further; mirrored-file group: a/h-b/g, c/f, d/e). The own-king bucket selects the weights, so the network can learn king-relative terms. When a king moves to another bucket, that perspective's accumulator is rebuilt. Version 2 models require exactly 6 buckets; version 1 models still load and behave as before. No version 2 model is bundled because they measured much worse (below).
- **Quantization:** int8 weights (QA=32, QB=128), int16 accumulators, integer inference only. Score in cp = round(out * 25 / 1024).
- **Model file:** base64 weights + metadata (version, name, hidden size, optional buckets, FNV-1a checksum). `decodeNnueModel` validates everything and rejects corrupted models; the classical evaluation is the default and always the fallback. Enable with `setNnueEnabled(true)` or `searchPosition(fen, { ..., nnue: true })`.
- **Bundled model `hs-nnue-v3-distill-h128`:** version 1, hidden 128, 98,432 int8 weights (131,244 base64 bytes, checksum 402487196). Trained on distillation data labelled by the classical evaluator: 1,280 games (4 files x 320 games, seeds 1-4, depth 4, game ids offset 0/320/640/960). After cleaning and exact-FEN dedupe: 101,777 rows in 1,197 games; game-level split 91,292 train / 10,485 val from 120 held-out games. Adam + cosine LR (`--buckets 1 --epochs 24 --batch 512 --lr 0.03 --seed 1`), best epoch 23: float val RMSE 56.25, integer val RMSE 56.32 cp, MAE 41.87, bias -4.53.

Generalization comparison on 17,963 samples from 200 unseen games (seed 77, start-game 5000, never used in training):

| Model | Inputs | Val RMSE (own split) | Holdout RMSE | Holdout MAE | Holdout bias |
| ----- | ------ | -------------------- | ------------ | ----------- | ------------ |
| `hs-nnue-v3-distill-h128` (bundled) | 768 x 1 bucket, hidden 128 | 56.32 | **54.35** | **38.48** | -4.25 |
| `hs-nnue-v2-distill-h128` (previous) | 768 x 1 bucket, hidden 128 | 56.98 (old split) | 54.99 | 39.79 | -4.30 |
| King buckets, hidden 128 | 768 x 6 buckets, hidden 128 | 99.96 | 104.22 | 63.13 | -0.98 |
| King buckets, hidden 32 | 768 x 6 buckets, hidden 32 | 100.17 | 101.88 | 67.05 | -2.99 |

Notes on the NNUE experiments:

- **King buckets fail at this data scale.** Both king-bucket models overfit: training RMSE fell to about 6-10 cp while validation stayed near 100 cp. Each of the 6 buckets sees only about one sixth of the 91k training positions. A much larger dataset (millions of positions) and stronger regularization would be needed before this architecture can pay off. They were not bundled.
- **Old model on the new validation split:** the old `hs-nnue-v2` model scored RMSE 47.72 on the new run's validation split. That split is not clean for the old model because the old training data came from games with overlapping seeds and ids. The fresh holdout above (seed 77) is the fair comparison; there the new model is slightly better (54.35 vs 54.99 RMSE).
- **Play matches (100 ms, 48 games, 2 shards, same engine on both sides):** new NNUE vs classical **13/48 = 27.1% ±6.4%** (2-22-24; candidate depth 10.72 vs 11.74, 51,002 vs 118,170 nodes/move). New NNUE vs previous NNUE **26.5/48 = 55.2% ±7.2%** (12-29-7; depths 10.27 vs 10.25). The model-vs-model score is about 0.7 standard errors above 50%; it agrees with the small holdout gain, but the match alone does not prove it. NNUE stays off by default because it is still far weaker than the classical evaluation and slower.
- **Validation (`bun scripts/nnue-validate.mjs`):** all checks pass. Runtime inference equals the trainer reference on 507 positions (0 mismatches); accumulators match full refresh over 210 played positions (maxDiff 0); antisymmetry 507 tested, 0 violations; corrupted/wrong models rejected and fallback verified; bucket geometry matches the trainer reference on all 128 king-square/perspective pairs; the synthetic version 2 model (6 buckets, hidden 8) decodes, matches the reference and keeps exact accumulators over 221 checks including a king walk across bucket borders and 202 random-playout moves (0 drift, 0 value/unmake errors). Agreement with classical on 500 validation positions: RMSE 60.04, MAE 45.66, bias -5.48, max 207 cp. Fixed-depth-9 speed in final validation runs: classical 852k-963k nps, NNUE 445k-475k nps (about 0.52-0.55x; VM load varies between runs).
- **Why no bigger default NNUE yet:** 768 piece-square inputs still cannot express mobility, king safety and pawn structure well enough; label agreement is about 54-60 cp RMSE; king buckets need far more data; inference needs fused updates or WebAssembly to close the speed gap. Keep it off until it wins a 48+ game A/B against the classical evaluation.

Training pipeline (Bun scripts):

- `scripts/nnue-data.mjs` — reproducible data generation (`distill`: labels positions with the classical eval; `selfplay`: labels with engine search scores), seeded openings, game ids, JSONL `{game, ply, fen, cp}`. When several seed files are combined, pass `--start-game` (0, 320, 640, ...) so every game id is unique across files.
- `scripts/nnue-train.mjs` — cleaning, exact-FEN dedupe, game-level split, Adam + cosine LR, weight projection to the int8 range, per-epoch train/val RMSE, checkpoints, metrics, optional export. `--buckets` accepts 1 (version 1) or 6 (version 2 king buckets).
- `scripts/nnue-export.mjs` — quantizes a checkpoint and writes `src/lib/hs/nnue_weights.ts`; re-measures integer val RMSE.
- `scripts/nnue-validate.mjs` — model validation, runtime-vs-reference inference, accumulator consistency, bucket checks, antisymmetry, fallback and speed checks.
- `scripts/nnue-core.mjs` — shared features (version 1 and 6-bucket version 2), reference float/integer inference, quantization and encoding.

Data and runs live in the ignored `.anchors/` folder and are not part of the repository.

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

- Bitboard board (64 squares, two 32-bit halves per bitboard), precomputed attack and ray tables, independent 64-bit Zobrist hashing (an ep square is hashed only when capture is possible; counter + non-linear mixer per key half), legal move generation, castling, en passant, promotion, repetition and draw detection (fifty-move rule, dead positions), make/unmake with full state restore.
- Tapered classical evaluation: material, piece-square tables, passed/doubled/isolated/connected pawns, pawn threats, knight outposts, bishop pair, mobility, rook files and seventh rank, king shield, king-attack units, passed-pawn king proximity, tempo. Exact direct-mapped evaluation cache (2^18 entries); cached insufficient-material test.
- Search: iterative deepening alpha-beta, aspiration windows, principal variation search, MultiPV, a transposition table shared across moves (2^21 entries, about 27 MB), null-move pruning, reverse futility pruning, razoring, futility and late-move pruning, static exchange evaluation, late-move reductions, killer/history/countermove ordering, quiescence search with transposition table, check extension.
- Time management: fixed time per move or clock time with increment and optional moves-to-go; always returns a completed legal best move.
- Optional NNUE evaluation (off by default): version 1 and version 2 (king buckets) model support, incremental accumulators, quantized integer inference, validated model loading.
- Runs in a browser Web Worker (`src/lib/hs/worker.ts`; wrapper and types in `src/lib/engine.ts`).

## Files

- `src/lib/hs/board.ts` — bitboard board, move generation, hash, repetition and draw rules, insufficient-material cache, NNUE accumulator hooks.
- `src/lib/hs/tables.ts` — material and piece-square tables.
- `src/lib/hs/eval.ts` — classical position scoring, exact evaluation cache, NNUE/classical switch.
- `src/lib/hs/nnue.ts` — NNUE features (version 1 and 6-bucket version 2), model validation, accumulators, integer inference.
- `src/lib/hs/nnue_weights.ts` — bundled quantized model `hs-nnue-v3-distill-h128` (generated by the training pipeline).
- `src/lib/hs/search.ts` — transposition table, static exchange evaluation and search.
- `src/lib/hs/time.ts` — move-time allocation from a fixed limit or clock + increment.
- `src/lib/hs/worker.ts` — browser Web Worker entry point.
- `src/lib/hs/hs.test.ts` — engine tests (47, including the Web Worker message protocol, stale-accumulator refresh, rules edge cases, evaluation symmetry, Zobrist keys, eval cache, insufficient-material cache, NNUE/classical cache isolation, king-bucket accumulators and time allocation).
- `src/lib/engine.ts` — worker wrapper and result/option types.
- `scripts/benchmark-engine.mjs` — quick tactical suite (mates, promotion, hanging piece, opening search) and speed check.
- `scripts/verify.mjs` — random playouts vs chess.js (legal moves, hash, eval symmetry, make/unmake) and NNUE accumulator check.
- `scripts/perft.mjs` — deep perft on standard positions with make/unmake restore checks.
- `scripts/nnue-core.mjs`, `scripts/nnue-data.mjs`, `scripts/nnue-train.mjs`, `scripts/nnue-export.mjs`, `scripts/nnue-validate.mjs` — NNUE training pipeline.
- `scripts/sf-arena.mjs` — match runner against Stockfish 19 (development only).
- `scripts/ab-arena.mjs` — A/B match runner against a saved engine copy (development only).
- `scripts/snapshot-baseline.sh` — saves the current engine into `.anchors/hs-baseline/` for an A/B match.
- `REPORT.md` — this round's technical report: audit, changes, NNUE comparison, matches, speed, checks.

## Run

Needs [Bun](https://bun.sh) for the scripts.

```sh
bun install
bun run test          # engine tests (47)
bun run typecheck     # TypeScript check
bun run benchmark     # tactic and speed check
bun run verify        # random-play verification vs chess.js + NNUE accumulators
bun run perft         # deep perft (PERFT_DEEP=1 for depth 5 on startpos and position 3)
bun scripts/nnue-validate.mjs   # NNUE validation checks
```

Search options:

```ts
// Fixed time per move (takes priority over clock fields):
searchPosition(fen, { movetime: 250, depth: 64 });
// Clock time with increment (movetime is optional):
searchPosition(fen, { wtime: 60000, btime: 60000, winc: 100, binc: 100, depth: 64 });
```

## Testing and benchmark methodology

- Unit tests (`src/lib/hs/hs.test.ts`) are small, deterministic checks for rules, evaluation terms, search tactics, NNUE state and the worker protocol.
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

Knobs: `TIME_MS` (time per move, default 500), `HS_MS` (default `TIME_MS`), `HS_DEPTH` (default 12), `HS_MULTIPV` (default 1), `HS_FRESH=1` (empty table every move; default is the shared persistent table), `MAX_PLIES` (default 120), `SF_ELO`, `SF_UNLIMITED`, `SF_PATH`, `SF_THREADS`, `SF_HASH`, `GAMES`, `SHARD`, `SHARDS`, `OUT`.

A/B match against a saved baseline copy:

```sh
bash scripts/snapshot-baseline.sh
TIME_MS=100 GAMES=48 SHARD=0 SHARDS=2 \
  OUT=.anchors/sf-results/ab-s0.json bun scripts/ab-arena.mjs
```

The printed score is for the current engine. Save the baseline before you change the engine. Knobs: `TIME_MS`, `DEPTH`, `GAMES`, `SHARD`, `SHARDS`, `MAX_PLIES`, `OUT`.

NNUE training example:

```sh
bun scripts/nnue-data.mjs --mode distill --games 320 --depth 4 --seed 1 --start-game 0 --out .anchors/nnue-v3/distill-s0.jsonl
bun scripts/nnue-train.mjs --data .anchors/nnue-v3/distill-s0.jsonl --hidden 128 --buckets 1 \
  --epochs 24 --batch 512 --lr 0.03 --seed 1 \
  --out-dir .anchors/nnue-v3/run-b1-h128 --name hs-nnue-v3-distill-h128
bun scripts/nnue-export.mjs --run-dir .anchors/nnue-v3/run-b1-h128 --out src/lib/hs/nnue_weights.ts
bun scripts/nnue-validate.mjs
```

Use `--buckets 6` for a version 2 king-bucket model (data feature extraction and model shapes follow that flag).

## Known limitations

- Horizon is still several plies shallower than full-strength Stockfish and its evaluation is much less accurate. It does not beat Stockfish.
- 48-game matches have about ±7% noise near 50%; most small changes cannot be proven with 48 games. Use 96+ games for small terms.
- No opening book, no endgame tablebases, no search threads (one browser worker, one search thread).
- NNUE is experimental, slower and weaker than the classical evaluation; it stays off by default. Version 2 king buckets are implemented and validated but no king-bucket model is bundled because they overfit at the current data scale.
- The transposition table does not store the halfmove clock (standard approximation), and the fifty-move rule is treated as a draw at halfmove 100 except when the last move is checkmate.
- The deadline check runs every 512 nodes, so a search can overshoot its deadline by a very small amount. The engine still returns its last completed legal move.
- The evaluation cache is 3 MiB of static module memory, allocated even when the engine only uses NNUE.

## Name and identifiers

The project is called HORIZON (normal text: Horizon). It was renamed from HS Engine. The repository is now `lamansami7/Horizon`. The following identifiers keep the old name on purpose, so imports, saved models, match logs and baselines do not break:

- the source folder `src/lib/hs/`, the test file `src/lib/hs/hs.test.ts`, and the search class `HsSearch`;
- NNUE model ids (`hs-nnue-v1-distill-h128`, `hs-nnue-v2-distill-h128`, `hs-nnue-v3-distill-h128`) and the `hs-nnue-*` default trainer model names;
- development-only harness tags: environment knobs `HS_MS`, `HS_DEPTH`, `HS_MULTIPV`, `HS_FRESH`, log labels `HS_AVG`, `HS(w)`, `HS(b)`, the `"HS no move"` reason string, and the baseline folder `.anchors/hs-baseline`.

Product-facing text, comments, error messages, test suite names, docs and the package name use Horizon. The dev harness tags above are the only old labels left in tool output.

## Rules for engine work

- All engine code must be our own. Never copy code from Stockfish or other engines.
- Maximum playing strength only. Do not make moves look human. Do not add the Maia model or a human-move layer.
- Change one thing at a time. Measure every change with real games (A/B and/or against Stockfish). Keep logs in `.anchors/`. If a change makes the engine weaker or shows no gain, remove it.
- Do not commit or push unless the user asks.
- Keep the engine able to run in a browser (TypeScript, Web Worker).
- Report scores and sample sizes, not guesses. Write in simple English with short sentences.

## Next steps toward the goal

1. Search depth and quality: Horizon still searches about 3.5 plies less deep than full-strength Stockfish at equal time. Profile after each change and validate search changes with 96+ game A/B matches (single changes only).
2. NNUE: king buckets need far more training data (millions of positions) or stronger regularization before they pay off. Also needed: more accurate labels (deeper search), fused accumulator updates, and faster inference (WebAssembly) to close the speed gap. Keep it off until it wins a 48+ game A/B against the classical evaluation.
3. Evaluation accuracy: test one classical term at a time (for example king safety near open files, passed-pawn support, piece coordination) with 96+ games. Connected passed pawns and rook behind passed pawn were rejected this round (46.9% in 48 games).
4. Search experiments to test with care: candidate pruning/reduction tweaks beyond the ones already rejected, and better move ordering. Keep only changes that win repeated A/B matches.
5. Longer time controls and real clock + increment matches; consider adding the deep perft cases (depth 5 on startpos and position 3) to the default test run.

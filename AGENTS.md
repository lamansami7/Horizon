# HS Engine — project notes for agents

Goal: make HS Engine as strong as possible and beat the full-strength, latest Stockfish at chess. This repo is for maximum playing strength only. Do not make moves look human. Do not use the Maia model. Use our own engine code only. Do not copy Stockfish code. Human-like play (move sampling, the Maia-2 model, level windows and slips) lives in the separate chess-bot app. Do not add it here.

## Rules

- All engine code must be our own. Never copy code from Stockfish or other engines.
- Stockfish is for testing only. Put its binary and test files in the ignored `.anchors/` folder. Never commit, publish or ship it.
- Do not commit or push unless I ask.
- Change one thing at a time. Measure every change with real games against Stockfish (and an A/B match against the previous engine). Keep logs in `.anchors/`. If a change makes the engine weaker or shows no gain, remove it.
- Be honest about results. Report scores and sample sizes, not guesses.
- Write in simple English with short sentences.
- Keep the engine able to run in a browser (TypeScript, Web Worker).

## Current state

- Engine code: `src/lib/hs/` (`board.ts`, `tables.ts`, `eval.ts`, `nnue.ts`, `nnue_weights.ts`, `search.ts`, `worker.ts`, `hs.test.ts`) and `src/lib/engine.ts` (worker wrapper and types).
- Board: bitboards (64 squares, two 32-bit halves per bitboard), precomputed knight/king/pawn/ray tables, incremental material + piece-square + phase, Zobrist hashing, legal move generation, repetition and draw rules. Perft matches on the standard test positions. `isSquareAttacked` computes one bishop attack set and one rook attack set instead of probing 8 rays.
- Evaluation (`eval.ts` + `tables.ts`): tapered bitboard evaluation with material/PST, passed/doubled/isolated/connected pawns, pawn threats, knight outposts, bishop pair, rook files and seventh rank, mobility, king shield, king-attack units (`units*units/128`, cap 500), passed-pawn king proximity, POP16 popcount. `evaluate(board)` uses NNUE only when it is enabled with a valid model; the classical evaluation is the default and always the fallback.
- NNUE subsystem (`nnue.ts`, `nnue_weights.ts`, optional, off by default):
  - 768 half-relative piece-square inputs per perspective (6 types x 2 colours x 64 squares, rank-flipped for Black), one Int16 accumulator per perspective, one hidden layer (up to 128 units) with clipped ReLU at 2.0, integer output layer shared by both perspectives; score = out(stm) - out(enemy), antisymmetric by construction.
  - Quantization: int8 weights with QA=32, QB=128 (QA*QB = 4096), activation clamp 64 units (2.0), int16 accumulators. Inference is integer only. Score in cp = round(out * 25 / 1024).
  - Model file: base64 weights + metadata (version, name, hidden size, FNV-1a checksum) bundled in `nnue_weights.ts`. `decodeNnueModel` validates version, hidden size, byte count, base64 and checksum; any failure disables NNUE and the classical evaluation is used.
  - Incremental accumulators live in `Board.acc`: `placePiece`/`removePiece` add/subtract weight rows when NNUE is active; `makeMove` saves both accumulators and their generation in an undo slot (lazily allocated Int16Array/Int32Array) and `unmakeMove` restores them. `refreshAcc()` rebuilds from scratch at search start, `checkAcc()` compares incremental vs fresh. A generation counter (`nnueGeneration()`, bumped by `setNnueEnabled(true)` and `installNnueModel`) is stored in `Board.accGen`; `nnueEvaluate` and `makeMove` refresh a stale board automatically, so toggling NNUE or swapping a model can never read stale accumulators.
  - Enable with `setNnueEnabled(true)` or `searchPosition(fen, { ..., nnue: true })`; default is classical.
  - Bundled model `hs-nnue-v1-distill-h128`: hidden 128, 98,432 int8 weights (base64 ~131 KB), trained on fresh distillation data (game-level split, 91,493 train / 10,287 val positions): float val RMSE 58.41 cp, integer val RMSE 58.43 cp, MAE 42.45, bias -4.25. Size comparison on the same split: H=128 58.41 cp, H=96 58.97 cp; an H=64 run reached 68.38 cp float (its int export saturated under the old QA=64 scale, fixed by QA=32/QB=128).
  - Training-approach comparison: self-play search labels (`--mode selfplay`, 160 games at depth 7, 13,933 samples, game-level split 12,585 train / 1,312 val) reached only H=64 222.54 cp / H=128 227.23 cp integer val RMSE (runs `run-sp-h64`, `run-sp-h128`). Distillation is far better at this data scale; self-play labels need much more data and depth.
  - NNUE vs classical A/B (ab14, 100 ms, 48 games): **7/48 = 14.6% ±5.1%** (3-8-37). Average depth ~7.5-10.4 vs ~8.9-12.7. Fixed-depth-9 speed: 395k nps (NNUE) vs 653k nps (classical). It is slower and much weaker, so it stays off by default.
  - Validation (`bun scripts/nnue-validate.mjs`): all checks pass. Runtime inference equals the trainer reference on 507 positions (0 mismatches); accumulators match full refresh over 210 played positions incl. null moves and unmake (maxDiff 0); antisymmetry 507 tested, 0 violations; corrupted models rejected; fallback verified. Agreement of the model with classical on 500 val positions: RMSE 54.66, MAE 39.83, bias -7.92, max 226 cp.
- Training pipeline (`scripts/nnue-*.mjs`, Bun):
  - `nnue-core.mjs`: feature extraction from FEN, float and integer reference inference, quantization, FNV-1a checksum, base64 encode, weights module renderer.
  - `nnue-data.mjs`: reproducible data generation (`--mode distill` labels positions with the classical eval; `--mode selfplay` uses HS Engine search scores at a fixed depth); seeded opening randomisation, game ids, JSONL `{game, ply, fen, cp}`. Fresh distillation data: `.anchors/nnue-v2/distill-s0..s3.jsonl` (109,837 rows, 1,280 games, seeds 1-4).
  - `nnue-train.mjs`: cleaning (bad rows, |cp| > 1500 outliers), exact-FEN dedupe, train/val split grouped by game id (no game in both splits; legacy files without game ids split in contiguous chunks of 64), Adam with cosine LR, weight projection into the int8-representable range derived from QA/QB, per-epoch train/val RMSE and MSE loss log (`history.jsonl`), checkpoints (`checkpoint.bin`/`.json`), `metrics.json`, optional export. Its integer validation uses the shared `forwardIntFeatures` reference from `nnue-core.mjs`.
  - `nnue-export.mjs`: quantizes a checkpoint and writes `src/lib/hs/nnue_weights.ts`, re-measuring integer val RMSE.
  - `nnue-validate.mjs`: model validation, inference/accumulator/symmetry/fallback/speed checks.
- Search: iterative deepening alpha-beta, aspiration windows, PVS, MultiPV, shared transposition table (2^21 entries, about 27 MB), null-move pruning, reverse futility, razoring, late-move pruning, futility pruning, SEE capture pruning, LMR (starts at the third legal move, table `floor(0.8 + ln(d)*ln(m)*0.65)`), killer/history/countermove ordering, quiescence with TT and SEE, check evasions, check extension. Quiescence skips SEE when the attacker is worth no more than the victim (`isLosingCaptureQ`, exact shortcut) and the SEE prune test itself is unchanged.
- Strength, Stockfish 19, 250 ms/move, 48 games (24 per shard, both colours):
  - Full-strength Stockfish: **3.5/48 = 7.3% ±3.7%** (0 wins, 7 draws, 41 losses; before this task: 1.0/48 = 2.1%). HS Engine does not beat Stockfish yet.
  - Strength dial 2900: **14.5/48 = 30.2% ±6.6%** (1 win, 27 draws, 20 losses; before: 14/48 = 29.2%).
  - Files: `.anchors/sf-results/fin-full-s0/s1.json`, `.anchors/sf-results/fin-2900-s0/s1.json`; earlier runs `cur-full-s0`, `cur-2900-s0`, `base-full-s0`.
- A/B matches vs the original engine (100 ms/move, 48 games, both colours, `.anchors/ab*-s0/s1.json`):
  - Bitboard rewrite before tuning (ab1): 22/48 = 45.8% ±7.2%.
  - Stronger king-attack term (ab5): 24.5/48 = 51.0%.
  - LMR starts at third legal move (ab6): 29/48 = 60.4%.
  - Passed-pawn king proximity (ab8): 26.5/48 = 55.2%.
  - Final engine of the previous task (ab10): 24/48 = 50.0% ±7.2% (10-28-10).
- This task (all changes are uncommitted in the working tree):
  - Exact speed changes kept: quiescence SEE pre-filter, `isSquareAttacked` rewrite, inlined `pop2`. Fixed-depth node counts are identical to the task-start engine (bench-both: 475,020 nodes total), and an equivalence script over 2,000 positions (256,000 attack checks, evals, legal move lists, hashes) found 0 differences. Paired interleaved fixed-depth benchmark (min of 3 runs, current vs saved baseline): 1.04-1.05x faster. bench-both total 691 ms vs 900 ms on this noisy VM.
  - A/B of final engine vs task-start engine (ab16, 100 ms, 48 games): 20.5/48 = 42.7% ±7.1% (5-31-12). Because fixed-depth search is identical, this is noise; average depth and nodes were nearly equal.
  - Tested and removed: continuation history (ab11: 24/48 = 50.0% ±7.2%); piece "threats" eval terms (ab12: 22.5/48 = 46.9% ±7.2%); losing-capture demotion in move ordering (ab13: 26.5/48 = 55.2% ±7.2%, then final A/B ab15: 20/48 = 41.7% ±7.1%, pooled 46.5/96 = 48.4% ±5.1%, and about 9% slower node rate -> removed).
  - NNUE subsystem + pipeline built and validated (see above); NNUE stays optional and off by default.
- Tried and removed before this task:
  - Small neural evaluation (768 half-relative PSQ inputs, 64 hidden units, Int32 accumulators): trained on 15k self-play search-labelled positions it lost 0/48 (label sign bug); after the label fix an A/B run was interrupted after 19 losing games. Distilled from the classical eval on 105k positions (50.6 cp RMSE) it scored 11.5/48 = 24.0%. Code was removed then; the new NNUE subsystem replaces it with a validated implementation.
  - Transposition table 2^22 entries (ab7): 22/48 = 45.8%, no gain; reverted to 2^21.
- Note: the material and piece-square table numbers in `src/lib/hs/tables.ts` are the same values the repo's original `eval.ts` already contained before this work; they were moved into a separate module, not written or tuned here.
- Checks: `bun run typecheck`, `bun run test` (28 engine tests, including the Web Worker message protocol and stale-accumulator refresh), `bun run benchmark`, `bun .anchors/perft.mjs` (deep perft), `bun scripts/nnue-validate.mjs`.
- Match harness: `scripts/sf-arena.mjs` (Stockfish 19, strength dial or full strength) and `scripts/ab-arena.mjs` (A/B against a copy saved with `scripts/snapshot-baseline.sh`). NNUE A/B helper: `.anchors/nnue-arena.mjs`.
- Stockfish 19 is not in the repo. Download it into `.anchors/stockfish/` (see README) before running a Stockfish match.
- Engine snapshots for diffing: `.anchors/hs-v0` (original), `.anchors/step1-engine` ... `.anchors/step8-engine`, `.anchors/v0-baseline`, `.anchors/task-start` (engine at the start of this task). `.anchors/hs-baseline` holds the task-start engine (A/B baseline).

## Next steps

1. The engine is about 4-5 plies shallower than full-strength Stockfish and its evaluation is far less accurate. Closing this needs much more than small tuning.
2. NNUE: 768 half-relative PSQ features cannot express king safety well (58 cp RMSE). A stronger design needs king-relative features (king buckets), more self-play search-labelled data, and faster accumulator updates (fused move updates or WASM). Keep it off until it beats the classical eval in a 48-game A/B.
3. Classical eval: test one term at a time; 48-game A/B noise is about ±7.2%, so use 96+ games for small terms.
4. Speed work: profile after each change; `evaluate` is still about 26% of search time.

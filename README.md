# HORIZON

Horizon is an independent chess program written from scratch in TypeScript, built to pursue strong chess performance through efficient search, evaluation, and continuous testing.

It has its own bitboard board, move rules, position scoring, neural evaluation and search. No Stockfish code is used or copied. All engine code is our own. The goal is to make Horizon as strong as possible and to beat full-strength Stockfish. The engine runs in a browser Web Worker and in Bun for tests and matches.

This repo is for maximum playing strength only. The engine must play like a chess engine, not like a person. Human-like play (move sampling, the Maia model, level windows and slips) belongs to the separate chess-bot app and must not be added here.

## Status

Horizon does not beat full-strength Stockfish yet. Work is in progress.

Latest measurements against Stockfish 19 at 250 ms per move, 48 games per level (both colours):

| Opponent | Latest score (this round) | Previous round | Before this task |
| -------- | ------------------------- | -------------- | ---------------- |
| Full-strength Stockfish 19 | 4/48 = 8.3% (±4.0%), 0-8-40 | 3.5/48 = 7.3% (±3.7%), 0-7-41 | 1.0/48 = 2.1% |
| Stockfish 19, strength dial 2900 | 15/48 = 31.3% (±6.7%), 1-28-19 | 14.5/48 = 30.2% (±6.6%), 1-27-20 | 14/48 = 29.2% |

Both Stockfish scores are within noise of the previous round. In the 250 ms matches Horizon averaged depth 11.4-11.5 and 152-166k nodes per move; Stockfish averaged depth 38.7 at full strength and 25.4 at the 2900 level. It still does not beat Stockfish.

Earlier 16-game sets (before tuning): 46.9% vs dial 2500, 25.0% vs dial 2900, 6.3% vs dial 3190, 0.5/8 vs full strength.

Latest round (evaluation bug fixes and search state fixes; uncommitted on top of `9917daa`):

- A/B of the final engine against the engine at the start of this round (commit `9917daa`, 100 ms per move, 48 games, paired openings): **30/48 = 62.5% (±7.0%, 18 wins, 24 draws, 6 losses)**. Average search depth was nearly equal (about 12.3 plies for the new engine and 12.4 for the old one), so the gain comes from better decisions, not speed.
- Fixed two evaluation bugs that came in with the bitboard rewrite:
  - King-attack danger had the wrong sign: the side to move's own attackers were counted against it and the opponent's attackers were added to its score. It now adds `kingDanger(attW)` and subtracts `kingDanger(attB)`. In many positions the old code rewarded attacks against itself.
  - The king-zone offset tables (`KING_DX`/`KING_DY`) listed NE and SW twice and never listed NW and SE, so 2 of the 8 king-zone squares were ignored. The zone now covers the full 3x3 around the king.
  - On 54,919 sampled positions the fixed and old evaluations differ by more than 30 cp in 6.34% of cases (max 482 cp) and flip sign in 596 cases. Mirror symmetry holds (only ±1 cp rounding differences).
- Search state fixes: `evalStack[0]` is now set to the root evaluation, so the improving flag at ply 2 compares with the real root score instead of 0; `moveStack[ply]` is cleared before a null move, so the null-move child cannot reuse a stale previous move for countermove lookup/storage.
- Tests: 33 (was 28). New tests cover the full 3x3 king zone, the sign of the king-attack term (both colours), mate in one, a knight fork, promotion, a pawn endgame and K+R vs K mate.
- NNUE model refreshed on labels from the fixed evaluator (see the NNUE section); it stays off by default because it still loses to the classical evaluation.
- Tested and rejected this round: LMR coefficient 0.65 to 0.80 (25.5/48 = 53.1% ±7.2%, no clear gain; reverted); a bulk-mask rewrite of the pawn/king evaluator with identical output on 109,837 positions (0.92x the speed of the current evaluator) and a king-distance lookup table alone (0.96x); both removed.

Previous round (committed as `9917daa`), A/B match of that final engine against the engine at the start of the previous task (100 ms per move, 48 games, paired openings): 20.5/48 = 42.7% (±7.1%, 5 wins, 31 draws, 12 losses). The search was identical at fixed depth (same 475,020 nodes in the fixed-depth bench, 0 differences in 256,000 attack checks and 2,000 position comparisons), so that result is match noise. The gain of that round was speed: the exact changes (quiescence SEE pre-filter, faster `isSquareAttacked`, inlined popcount) run about 4-5% faster in a paired fixed-depth benchmark.

The previous task's engine scored 24/48 = 50.0% against the original engine (then called HS Engine). Steps measured along the way (100 ms per move, 48 games, vs the original engine unless noted):

- Bitboard rewrite, before tuning: 22/48 = 45.8%.
- Stronger king-attack term: 24.5/48 = 51.0%.
- Late-move reductions start at the third legal move: 29/48 = 60.4%.
- Passed-pawn king proximity: 26.5/48 = 55.2%.
- LMR coefficient 0.65 vs the previous step: 25.5/48 = 53.1% (±7.2%).
- Previous task's final engine vs original engine: 24/48 = 50.0% (±7.2%).

Tested in this task and removed (no gain or weaker):

- Continuation history for quiet-move ordering: 24/48 = 50.0% (±7.2%).
- Piece "threats" evaluation terms: 22.5/48 = 46.9% (±7.2%).
- Demoting losing captures below quiet moves: 26.5/48 = 55.2%, then 20/48 = 41.7% in the final A/B (pooled 48.4% ±5.1%) and about 9% slower node rate.

## Neural evaluation (NNUE, optional, off by default)

`src/lib/hs/nnue.ts` and `nnue_weights.ts` hold an original NNUE-style evaluation:

- 768 half-relative piece-square inputs per perspective, one Int16 accumulator per perspective, one clipped-ReLU hidden layer (up to 128 units), shared integer output layer, antisymmetric score `out(stm) - out(enemy)`.
- Quantized: int8 weights (QA=32, QB=128), int16 accumulators, integer inference only. Score in cp = round(out * 25 / 1024).
- Incremental accumulators in `Board.acc`: updated on `placePiece`/`removePiece`, saved on `makeMove` (with a model generation tag), restored on `unmakeMove`; `refreshAcc()`/`checkAcc()` for rebuild and verification. A generation counter bumps on enable/model swap; `nnueEvaluate` and `makeMove` refresh a stale board automatically.
- Versioned model: base64 weights + metadata (version, name, hidden size, FNV-1a checksum). `decodeNnueModel` validates everything and rejects corrupted models; the classical evaluation is the default and always the fallback. Enable with `setNnueEnabled(true)` or `searchPosition(fen, { ..., nnue: true })`.
- Bundled model `hs-nnue-v2-distill-h128` (hidden 128, 98,432 int8 weights, 131,244 bytes base64, checksum 2548388364): trained on fresh distillation data labelled by the fixed evaluator (109,353 rows from 1,280 games, seeds 1-4, unique game ids 0..1279; after dedupe 100,836 rows in 1,200 games; game-level split 90,607 train / 10,229 val from 120 held-out games). Best epoch 23 of 30: validation RMSE 56.98 cp integer (56.87 cp float), MAE 41.76 cp, bias -4.65 cp. The first bundled model (`hs-nnue-v1-distill-h128`) was trained on labels from the old, buggy evaluator: integer val RMSE 58.43 cp, MAE 42.45, bias -4.25 on its own 10,287-position split. H=96 on the v1 split: 58.97 cp. Training-approach comparison: self-play search labels (160 games, depth 7, 13,933 samples) reached only 222.5 cp (H=64) / 227.2 cp (H=128) on their game-level validation split; distillation wins at this data scale.
- The shipped NNUE v2 model vs classical (same fixed evaluator, 48 games, 100 ms): 5/48 = 10.4% (±4.4%, 1-8-39). An earlier v2 run before the game-id fix scored 5.5/48 (0-11-37). The first NNUE model scored 7/48 = 14.6% (3-8-37) against the old classical evaluation. Agreement of the refreshed model with the fixed classical evaluation on 500 validation positions: RMSE 55.77 cp, MAE 40.86, bias -2.40, max 226 (the first model on its own sample: RMSE 54.66, MAE 39.83, bias -7.92, max 226; the samples differ). It is still slower and much weaker in play: fixed-depth-9 speed in validation was 0.56-0.71x the classical speed (about 390k vs 690k nps in the earlier run; the last run on a busy VM measured 216k vs 304k). It stays off by default.

Training pipeline (Bun scripts):

- `scripts/nnue-data.mjs` — reproducible data generation (`distill`: labels positions with the classical eval; `selfplay`: labels with engine search scores), seeded openings, game ids, JSONL `{game, ply, fen, cp}`. When several seed files are combined, pass `--start-game` (0, 320, 640, ...) so every game has a unique id across files; the validation split holds out whole game ids.
- `scripts/nnue-train.mjs` — cleaning, exact-FEN dedupe, split grouped by game id, Adam + cosine LR, weight projection to the int8 range, per-epoch train/val RMSE log, checkpoints, metrics, optional export.
- `scripts/nnue-export.mjs` — quantizes a checkpoint and writes `src/lib/hs/nnue_weights.ts`.
- `scripts/nnue-validate.mjs` — model validation, runtime-vs-reference inference, accumulator consistency, antisymmetry, fallback and speed checks (all pass).
- `scripts/nnue-core.mjs` — shared features, reference float/integer inference, quantization and encoding.

Data and runs live in the ignored `.anchors/` folder: `.anchors/nnue-v2/` holds the first dataset (109,837 rows from 1,280 games, seeds 1-4, old evaluator labels) and its runs; `.anchors/nnue-v2-fix/` holds the refreshed dataset (109,353 rows from 1,280 games, seeds 1-4, fixed evaluator labels) and the `run-h128` run used for the bundled model.

## Features

- Bitboard board (64 squares, two 32-bit halves per bitboard), precomputed attack and ray tables, Zobrist hashing, legal move generation, castling, en passant, promotion, repetition and draw detection.
- Tapered classical evaluation: material, piece-square tables, passed/doubled/isolated/connected pawns, pawn threats, knight outposts, rook files and seventh rank, bishop pair, mobility, king shield, king attack, passed-pawn king proximity.
- Search: iterative deepening alpha-beta, aspiration windows, principal variation search, MultiPV, a transposition table shared across moves (2^21 entries, about 27 MB), null-move pruning, reverse futility pruning, razoring, futility and late-move pruning, static exchange evaluation, late-move reductions, killer/history/countermove ordering, quiescence search with transposition table, check extension.
- Runs in a browser Web Worker (`src/lib/hs/worker.ts`; wrapper and types in `src/lib/engine.ts`).

## Files

- `src/lib/hs/board.ts` — bitboard board, move generation, hash, repetition and draw rules, NNUE accumulator hooks.
- `src/lib/hs/tables.ts` — material and piece-square tables.
- `src/lib/hs/eval.ts` — classical position scoring and NNUE/classical switch.
- `src/lib/hs/nnue.ts` — NNUE features, model validation, accumulators, integer inference.
- `src/lib/hs/nnue_weights.ts` — bundled quantized model (generated by the training pipeline).
- `src/lib/hs/search.ts` — transposition table, static exchange evaluation and search.
- `src/lib/hs/worker.ts` — browser Web Worker entry point.
- `src/lib/hs/hs.test.ts` — engine tests (33, including the Web Worker message protocol and stale-accumulator refresh).
- `src/lib/engine.ts` — worker wrapper and result types.
- `scripts/benchmark-engine.mjs` — quick tactic and speed check.
- `scripts/nnue-core.mjs`, `scripts/nnue-data.mjs`, `scripts/nnue-train.mjs`, `scripts/nnue-export.mjs`, `scripts/nnue-validate.mjs` — NNUE training pipeline.
- `scripts/sf-arena.mjs` — match runner against Stockfish 19 (development only).
- `scripts/ab-arena.mjs` — A/B match runner against a saved engine copy (development only).
- `scripts/snapshot-baseline.sh` — saves the current engine into `.anchors/hs-baseline/` for an A/B match.

## Run

Needs [Bun](https://bun.sh) for the scripts.

```sh
bun install
bun run test          # engine tests
bun run typecheck     # TypeScript check
bun run benchmark     # tactic and speed check
bun scripts/nnue-validate.mjs   # NNUE validation checks
```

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
bun scripts/nnue-data.mjs --mode distill --games 320 --depth 4 --seed 1 --out .anchors/nnue-v2/distill-s0.jsonl
bun scripts/nnue-train.mjs --data .anchors/nnue-v2/distill-s0.jsonl --hidden 128 --epochs 30 --batch 512 --lr 0.03 --seed 1 \
  --out-dir .anchors/nnue-v2/run-h128 --name hs-nnue-v1-distill-h128
bun scripts/nnue-export.mjs --run-dir .anchors/nnue-v2/run-h128 --out src/lib/hs/nnue_weights.ts
bun scripts/nnue-validate.mjs
```

## Name and identifiers

Horizon was previously called HS Engine. The following identifiers keep the old name on purpose, so imports, saved models, match logs and baselines do not break:

- the GitHub repository URL (`lamansami7/hs-engine`) and local clone folder names;
- the source folder `src/lib/hs/`, the test file `src/lib/hs/hs.test.ts`, and the search class `HsSearch`;
- NNUE model ids (`hs-nnue-v1-distill-h128`, `hs-nnue-v2-distill-h128`) and the `hs-nnue-*` default trainer model names;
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

1. Push search depth: cheaper evaluation (about 25% of search time), cheaper attack helpers, or incremental eval terms. The two simple evaluator rewrites tried this round were both slower, so this needs a different approach.
2. Test search and evaluation changes one at a time with 48+ game A/B matches against the previous engine and keep only clear wins (48-game noise is about ±7%; small terms need 96+ games).
3. NNUE: king-relative features (king buckets), more self-play search-labelled data at higher depth, and faster accumulator updates (fused move updates or WASM). Keep it off until it wins A/B matches.

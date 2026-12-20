# HS Engine

HS Engine is an original chess engine written from scratch in TypeScript. It has its own board, move rules, position scoring, neural evaluation and search. The goal of this repo is to make it as strong as possible and beat the full-strength Stockfish. No Stockfish code is used or copied. All engine code is our own.

This repo is for maximum playing strength only. The engine must play like a chess engine, not like a person. Human-like play (move sampling, the Maia model, level windows and slips) belongs to the separate chess-bot app and must not be added here.

## Status

HS Engine does not beat full-strength Stockfish yet. Work is in progress.

Latest measurements against Stockfish 19 at 250 ms per move, 48 games per level (both colours):

| Opponent | Latest score | Before this task |
| -------- | ------------ | ---------------- |
| Full-strength Stockfish 19 | 3.5/48 = 7.3% (±3.7%), 0-7-41 | 1.0/48 = 2.1% |
| Stockfish 19, strength dial 2900 | 14.5/48 = 30.2% (±6.6%), 1-27-20 | 14/48 = 29.2% |

Earlier 16-game sets (before tuning): 46.9% vs dial 2500, 25.0% vs dial 2900, 6.3% vs dial 3190, 0.5/8 vs full strength.

A/B match of the final engine against the engine at the start of this task (100 ms per move, 48 games, paired openings): 20.5/48 = 42.7% (±7.1%, 5 wins, 31 draws, 12 losses). The search is identical at fixed depth (same 475,020 nodes in the fixed-depth bench, 0 differences in 256,000 attack checks and 2,000 position comparisons), so this is match noise. The real gain of this task is speed: the exact changes (quiescence SEE pre-filter, faster `isSquareAttacked`, inlined popcount) run about 4-5% faster in a paired fixed-depth benchmark.

The previous task's engine scored 24/48 = 50.0% against the original HS Engine. Steps measured along the way (100 ms per move, 48 games, vs the original engine unless noted):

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
- Bundled model `hs-nnue-v1-distill-h128` (hidden 128, 98,432 int8 weights, ~131 KB base64): validation RMSE 58.43 cp (float 58.41 cp), MAE 42.45 cp, bias -4.25 cp on a 10,287-position game-level split. H=96 on the same split: 58.97 cp. Training-approach comparison: self-play search labels (160 games, depth 7, 13,933 samples) reached only 222.5 cp (H=64) / 227.2 cp (H=128) on their game-level validation split; distillation wins at this data scale.
- NNUE vs classical A/B (48 games, 100 ms): 7/48 = 14.6% (±5.1%, 3-8-37). Average depth ~7.5-10.4 vs ~8.9-12.7. Fixed-depth-9 speed: 374-395k nps vs ~650k classical. It is slower and much weaker, so it stays off by default.

Training pipeline (Bun scripts):

- `scripts/nnue-data.mjs` — reproducible data generation (`distill`: labels positions with the classical eval; `selfplay`: labels with engine search scores), seeded openings, game ids, JSONL `{game, ply, fen, cp}`.
- `scripts/nnue-train.mjs` — cleaning, exact-FEN dedupe, split grouped by game id, Adam + cosine LR, weight projection to the int8 range, per-epoch train/val RMSE log, checkpoints, metrics, optional export.
- `scripts/nnue-export.mjs` — quantizes a checkpoint and writes `src/lib/hs/nnue_weights.ts`.
- `scripts/nnue-validate.mjs` — model validation, runtime-vs-reference inference, accumulator consistency, antisymmetry, fallback and speed checks (all pass).
- `scripts/nnue-core.mjs` — shared features, reference float/integer inference, quantization and encoding.

Data and runs live in the ignored `.anchors/nnue-v2/` folder (109,837 fresh distillation rows from 1,280 games, seeds 1-4).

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
- `src/lib/hs/hs.test.ts` — engine tests (28, including the Web Worker message protocol and stale-accumulator refresh).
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

## Rules for engine work

- All engine code must be our own. Never copy code from Stockfish or other engines.
- Maximum playing strength only. Do not make moves look human. Do not add the Maia model or a human-move layer.
- Change one thing at a time. Measure every change with real games (A/B and/or against Stockfish). Keep logs in `.anchors/`. If a change makes the engine weaker or shows no gain, remove it.
- Do not commit or push unless the user asks.
- Keep the engine able to run in a browser (TypeScript, Web Worker).
- Report scores and sample sizes, not guesses. Write in simple English with short sentences.

## Next steps toward the goal

1. Push search depth: cheaper evaluation (still about 26% of search time), cheaper attack helpers, or incremental eval terms.
2. Test search and evaluation changes one at a time with 48+ game A/B matches against the previous engine and keep only clear wins (48-game noise is about ±7.2%).
3. NNUE: king-relative features (king buckets), more self-play search-labelled data, and faster accumulator updates (fused move updates or WASM). Keep it off until it wins A/B matches.

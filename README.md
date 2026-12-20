# HS Engine

HS Engine is an original chess engine written from scratch in TypeScript. It has its own board, move rules, position scoring and search. The goal of this repo is to make it as strong as possible and beat the full-strength Stockfish. No Stockfish code is used or copied. All engine code is our own.

This repo is for maximum playing strength only. The engine must play like a chess engine, not like a person. Human-like play (move sampling, the Maia model, level windows and slips) belongs to the separate chess-bot app and must not be added here.

## Status

HS Engine does not beat full-strength Stockfish yet. Work is in progress.

Latest measurements against Stockfish 19 at 250 ms per move, 48 games per level (both colours):

| Opponent | Score | W-D-L |
| -------- | ----- | ----- |
| Full-strength Stockfish 19 | 1.0/48 = 2.1% (±2.1%) | 0-2-46 |
| Stockfish 19, strength dial 2900 | 14/48 = 29.2% (±6.6%) | 0-28-20 |

Earlier 16-game sets (before the latest tuning): 46.9% vs dial 2500, 25.0% vs dial 2900, 6.3% vs dial 3190, 0.5/8 vs full strength.

Direct match of the current engine against the original HS Engine (100 ms per move, 48 games, paired openings): 24/48 = 50.0% (±7.2%, 10 wins, 28 draws, 10 losses). The rewrite and tuning are level with the original engine within the error bars.

Steps measured along the way (100 ms per move, 48 games, vs the original engine unless noted):

- Bitboard rewrite, before tuning: 22/48 = 45.8%.
- Stronger king-attack term: 24.5/48 = 51.0%.
- Late-move reductions start at the third legal move: 29/48 = 60.4%.
- Passed-pawn king proximity: 26.5/48 = 55.2%.
- LMR coefficient 0.65 vs the previous step: 25.5/48 = 53.1% (±7.2%).
- Final engine vs original engine: 24/48 = 50.0% (±7.2%).

Tried and removed:

- A small neural evaluation (own design, 768 piece-square inputs, 64 hidden units, incremental accumulators). Trained on 15k self-play positions it lost 0/48 to the original engine; after a label fix an A/B run was cut short after 19 losing games. With 105k positions distilled from the classical eval (50.6 cp RMSE) it scored 11.5/48 = 24.0% vs the original engine, much weaker. All neural code was removed.
- Transposition table of 2^22 entries: 22/48 = 45.8%, no gain. Reverted to 2^21 (about 27 MB).

## Features

- Bitboard board (64 squares, two 32-bit halves per bitboard), precomputed attack and ray tables, Zobrist hashing, legal move generation, castling, en passant, promotion, repetition and draw detection.
- Tapered evaluation: material, piece-square tables, passed/doubled/isolated/connected pawns, pawn threats, knight outposts, rook files and seventh rank, bishop pair, mobility, king shield, king attack, passed-pawn king proximity.
- Search: iterative deepening alpha-beta, aspiration windows, principal variation search, MultiPV, a transposition table shared across moves (2^21 entries, about 27 MB), null-move pruning, reverse futility pruning, razoring, futility and late-move pruning, static exchange evaluation, late-move reductions, killer/history/countermove ordering, quiescence search with transposition table, check extension.
- Runs in a browser Web Worker (`src/lib/hs/worker.ts`; wrapper and types in `src/lib/engine.ts`).

## Files

- `src/lib/hs/board.ts` — bitboard board, move generation, hash, repetition and draw rules.
- `src/lib/hs/tables.ts` — material and piece-square tables.
- `src/lib/hs/eval.ts` — position scoring.
- `src/lib/hs/search.ts` — transposition table, static exchange evaluation and search.
- `src/lib/hs/worker.ts` — browser Web Worker entry point.
- `src/lib/hs/hs.test.ts` — engine tests.
- `src/lib/engine.ts` — worker wrapper and result types.
- `scripts/benchmark-engine.mjs` — quick tactic and speed check.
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

## Rules for engine work

- All engine code must be our own. Never copy code from Stockfish or other engines.
- Maximum playing strength only. Do not make moves look human. Do not add the Maia model or a human-move layer.
- Change one thing at a time. Measure every change with real games (A/B and/or against Stockfish). Keep logs in `.anchors/`. If a change makes the engine weaker, remove it.
- Do not commit or push unless the user asks.
- Keep the engine able to run in a browser (TypeScript, Web Worker).
- Report scores and sample sizes, not guesses. Write in simple English with short sentences.

## Next steps toward the goal

1. Push search depth: cheaper evaluation (it is about 30% of search time) and cheaper attack helpers, or incremental eval terms.
2. Test search and evaluation changes one at a time with 48+ game A/B matches against the previous engine and keep only clear wins.
3. A real neural evaluation needs much more data and a larger, faster network than the small experiment tried here.

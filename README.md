# HS Engine

HS Engine is an original chess engine written from scratch in TypeScript. It has its own board, move rules, position scoring and search. The goal of this repo is to make it as strong as possible and beat the full-strength Stockfish. No Stockfish code is used or copied. All engine code is our own.

This repo is for maximum playing strength only. The engine must play like a chess engine, not like a person. Human-like play (move sampling, the Maia model, level windows and slips) belongs to the separate chess-bot app and must not be added here.

## Status

HS Engine does not beat full-strength Stockfish yet. Work is in progress.

Latest measurements against Stockfish 19 at 250 ms per move (16 games per level: 8 openings, both colours):

| Opponent | Previous engine | Current engine |
| -------- | --------------- | -------------- |
| Stockfish 19, strength dial 2500 | 43.8% (W-D-L 3-8-5) | 46.9% (1-13-2) |
| Stockfish 19, strength dial 2900 | 31.3% (0-10-6) | 25.0% (0-8-8) |
| Stockfish 19, strength dial 3190 | 18.8% (0-6-10) | 6.3% (0-2-14) |
| Full-strength Stockfish 19 | 1/8 (0 wins, 2 move-cap draws, 6 losses) | 0.5/8 (0 wins, 1 move-cap draw, 7 losses) |

A 16-game set has a standard error of about 12 percentage points, so these small matches cannot show a clear gain. The Stockfish strength dial is also calibrated for slower games, so treat the table as a rough guide.

Direct matches between engine versions (100 ms per move, paired openings) show the gain more clearly:

- Step 1 (new search, shared transposition table, static exchange evaluation, faster evaluation) vs the previous engine: 22.5/32 = 70.3% (16 wins, 13 draws, 3 losses).
- Step 2 (extra position terms and a history penalty for moves that fail low) vs step 1: 25/48 = 52.1% (17-16-15). A small, uncertain gain.
- Current engine (both steps) vs the previous engine: 31.5/48 = 65.6% (21 wins, 21 draws, 6 losses). About +115 Elo (estimate).

At the same 250 ms clock the current engine searches about 1.2 plies deeper than the previous engine.

## Features

- 0x88 board, Zobrist hashing, legal move generation, castling, en passant, promotion, repetition and draw detection.
- Tapered evaluation: material, piece-square tables, passed and connected pawns, pawn threats, knight outposts, rook on the seventh rank, bishop pair, king shield, mobility.
- Search: iterative deepening alpha-beta, principal variation search, MultiPV, a transposition table shared across moves (about 20 MB), null-move pruning, reverse futility pruning, razoring, late-move reductions and pruning, static exchange evaluation, killer/history/countermove ordering, quiescence search.
- Runs in a browser Web Worker (`src/lib/hs/worker.ts`; wrapper and types in `src/lib/engine.ts`).

## Files

- `src/lib/hs/board.ts` — board, move generation, hash, repetition and draw rules.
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
SF_ELO=2500 TIME_MS=250 GAMES=16 SHARD=0 SHARDS=4 \
  OUT=.anchors/sf-results/elo2500-s0.json bun scripts/sf-arena.mjs
```

Knobs: `TIME_MS` (time per move, default 500), `HS_MS` (default `TIME_MS`), `HS_DEPTH` (default 12), `HS_MULTIPV` (default 1), `HS_FRESH=1` (empty table every move; default is the shared persistent table), `MAX_PLIES` (default 120), `SF_ELO`, `SF_UNLIMITED`, `SF_PATH`, `SF_THREADS`, `SF_HASH`, `GAMES`, `SHARD`, `SHARDS`, `OUT`.

A/B match against a saved baseline copy:

```sh
bash scripts/snapshot-baseline.sh
TIME_MS=100 GAMES=48 SHARD=0 SHARDS=4 \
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

1. Run larger samples against Stockfish (48 or more games per level) to measure the current engine with smaller error bars.
2. Build a small neural-network evaluation trained on our own data (like Stockfish's NNUE). Hand-tuned evaluation alone will not close the gap to full-strength Stockfish.
3. Make the search faster and deeper (move generation, pruning, time management).

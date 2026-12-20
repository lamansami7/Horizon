# HS Engine — project notes for agents

Goal: make HS Engine as strong as possible and beat the full-strength, latest Stockfish at chess. This repo is for maximum playing strength only. Do not make moves look human. Do not use the Maia model. Use our own engine code only. Do not copy Stockfish code. Human-like play (move sampling, the Maia-2 model, level windows and slips) lives in the separate chess-bot app. Do not add it here.

## Rules

- All engine code must be our own. Never copy code from Stockfish or other engines.
- Stockfish is for testing only. Put its binary and test files in the ignored `.anchors/` folder. Never commit, publish or ship it.
- Do not commit or push unless I ask.
- Change one thing at a time. Measure every change with real games against Stockfish (and an A/B match against the previous engine). Keep logs in `.anchors/`. If a change makes the engine weaker, remove it.
- Be honest about results. Report scores and sample sizes, not guesses.
- Write in simple English with short sentences.
- Keep the engine able to run in a browser (TypeScript, Web Worker).

## Current state

- Engine code: `src/lib/hs/` (`board.ts`, `eval.ts`, `search.ts`, `worker.ts`, `hs.test.ts`) and `src/lib/engine.ts` (worker wrapper and types).
- Strength (250 ms per move, Stockfish 19, 16 games per level): 46.9% vs dial 2500, 25.0% vs dial 2900, 6.3% vs dial 3190, 0.5/8 vs full-strength Stockfish (0 wins, 1 move-cap draw, 7 losses). It does not beat Stockfish yet.
- Direct match against the previous HS Engine (100 ms per move, 48 games): 65.6% (21 wins, 21 draws, 6 losses).
- Checks: `bun run test` (15 engine tests), `bun run typecheck`, `bun run benchmark`.
- Match harness: `scripts/sf-arena.mjs` (Stockfish 19, strength dial or full strength) and `scripts/ab-arena.mjs` (A/B against a copy saved with `scripts/snapshot-baseline.sh`).
- Stockfish 19 is not in the repo. Download it into `.anchors/stockfish/` (see README) before running a Stockfish match.

## Next steps

1. Run larger samples against Stockfish (48 or more games per level) to measure the current engine better.
2. Improve the evaluation, ideally with a small neural network trained on our own data.
3. Improve search speed and depth (move generation, pruning, time management).

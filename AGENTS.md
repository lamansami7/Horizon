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

- Engine code: `src/lib/hs/` (`board.ts`, `tables.ts`, `eval.ts`, `search.ts`, `worker.ts`, `hs.test.ts`) and `src/lib/engine.ts` (worker wrapper and types).
- Board: bitboards (64 squares, two 32-bit halves per bitboard), precomputed knight/king/pawn/ray tables, incremental material + piece-square + phase, Zobrist hashing, legal move generation, repetition and draw rules. Perft matches on the standard test positions.
- Evaluation (`eval.ts` + `tables.ts`): tapered bitboard evaluation with material/PST, passed/doubled/isolated/connected pawns, pawn threats, knight outposts, bishop pair, rook files and seventh rank, mobility, king shield, king-attack units (`units*units/128`, cap 500), passed-pawn king proximity, POP16 popcount.
- Search: iterative deepening alpha-beta, aspiration windows, PVS, MultiPV, shared transposition table (2^21 entries, about 27 MB), null-move pruning, reverse futility, razoring, late-move pruning, futility pruning, SEE capture pruning, LMR (starts at the third legal move, table `floor(0.8 + ln(d)*ln(m)*0.65)`), killer/history/countermove ordering, quiescence with TT and SEE, check evasions, check extension.
- Strength, Stockfish 19, 250 ms/move, 48 games (24 per shard, both colours):
  - Full-strength Stockfish: **1.0/48 = 2.1% ±2.1%** (0 wins, 2 draws, 46 losses; 2 move-cap draws, 46 mate losses). Same as the baseline (2/48). HS Engine does not beat Stockfish yet.
  - Strength dial 2900: **14/48 = 29.2% ±6.6%** (0 wins, 28 draws, 20 losses). Earlier 16-game set was 25.0%.
  - Files: `.anchors/sf-results/cur-full-s0/1.json`, `.anchors/sf-results/cur-2900-s0/1.json`. Baseline full-strength run: `.anchors/sf-results/base-full-s0/1.json`.
- A/B matches vs the original engine (100 ms/move, 48 games, both colours, `.anchors/ab*-s0/s1.json`):
  - Bitboard rewrite before tuning (ab1): 22/48 = 45.8% ±7.2%.
  - Stronger king-attack term (ab5): 24.5/48 = 51.0%.
  - LMR starts at third legal move (ab6): 29/48 = 60.4%.
  - Passed-pawn king proximity (ab8): 26.5/48 = 55.2%.
  - Final engine (includes POP16 popcount and LMR coefficient 0.65, ab10): **24/48 = 50.0% ±7.2%** (10 wins, 28 draws, 10 losses). This is level with the original engine within error bars.
  - Direct test of LMR coefficient 0.65 vs the previous step (ab9): 25.5/48 = 53.1% ±7.2%.
- Tried and removed (weaker or no gain):
  - Own neural evaluation ("NNUE" style, 768 half-relative piece-square inputs, 64 hidden clipped-ReLU units, incremental Int32 accumulators, Int8 weights). Trained on 15k self-play positions labeled by depth-8/9 HS Engine searches: lost 0/48 to the original engine (a label sign bug). After the label fix and retrain, an A/B run was interrupted by a runner restart after only 19 logged games (all losses, `.anchors/ab3-s*.log`). Retrained on the classical eval (distillation, 105k positions, 50.6 cp RMSE): 11.5/48 = 24.0% vs the original engine. Eval was 50 cp away from classical but still much weaker in games. All neural code and scripts were removed.
  - Transposition table 2^22 entries (ab7): 22/48 = 45.8% vs original, no gain; reverted to 2^21.
- Note: the material and piece-square table numbers in `src/lib/hs/tables.ts` are the same values the repo's original `eval.ts` already contained before this work; they were moved into a separate module, not written or tuned here. Re-tuning them from our own matches is a possible future step.
- Checks: `bun run typecheck`, `bun run test` (15 engine tests), `bun run benchmark`, `bun .anchors/perft.mjs` (deep perft).
- Match harness: `scripts/sf-arena.mjs` (Stockfish 19, strength dial or full strength) and `scripts/ab-arena.mjs` (A/B against a copy saved with `scripts/snapshot-baseline.sh`).
- Stockfish 19 is not in the repo. Download it into `.anchors/stockfish/` (see README) before running a Stockfish match.
- Engine snapshots for diffing: `.anchors/hs-v0` (original), `.anchors/step1-engine` ... `.anchors/step6-engine`, `.anchors/v0-baseline`.

## Next steps

1. The engine is about 4-5 plies shallower than full-strength Stockfish and its evaluation is far less accurate. Closing this needs much more than small tuning.
2. A real neural evaluation requires far more training data (hundreds of thousands to millions of positions) and a larger network plus a fast incremental implementation; the small 15k-position experiment was not enough. Keep the classical eval as the safe base until a neural net clearly wins an A/B match.
3. Speed work: `evaluate` is about 30% of search time and slider attack helpers another 8%. Incremental eval terms or cheaper attack generation would add depth.
4. Search tuning: test changes one at a time against the previous engine saved with `scripts/snapshot-baseline.sh`, 48+ games, and keep only clear wins.
